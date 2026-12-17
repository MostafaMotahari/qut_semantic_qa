"""
Background tasks — registered on the TaskIQ broker.

The worker process imports this module so all tasks are discovered.
The bot process imports it only to call `.kiq()` on tasks.
"""

from __future__ import annotations

import html
import json
import logging
import re
import time
from typing import Any
import uuid

from aiogram import Bot
from aiogram.types import InputRichMessage, Message as TgMessage
from redis.asyncio import Redis
from taskiq import Context, TaskiqDepends, TaskiqEvents, TaskiqState
from tortoise import Tortoise

from app.core.broker import broker, flush_task_progress, publish_task_progress
from app.core.config import settings
from app.core.database import close_db, init_db
from app.keyboards.main import clarification_keyboard
from app.messages import NO_EVIDENCE, SEARCH_ERROR
from app.models.conversation import MessageRole
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.query_log_repo import QueryLogRepository
from app.services.qa_pipeline import run_qa_pipeline
from app.services.rag import PipelineTracer
from app.services.telegram_rich import (
    build_pipeline_rich_message,
    build_simple_rich_message,
    extract_followup_candidates,
)

logger = logging.getLogger(__name__)

CLARIFY_KEY_PREFIX = "qa_clarify:"
CLARIFY_TTL_SECONDS = 900
RESULT_ACTION_PREFIX = "qa_action:"
RESULT_ACTION_TTL_SECONDS = 86400


def _split_text(text: str, max_chars: int = 3800) -> list[str]:
    """Split long text into safe chunks for Telegram delivery, preserving paragraph boundaries."""
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break

        split_idx = remaining.rfind("\n\n", 0, max_chars)
        if split_idx == -1:
            split_idx = remaining.rfind("\n", 0, max_chars)
        if split_idx == -1:
            split_idx = remaining.rfind(" ", 0, max_chars)
        if split_idx == -1:
            split_idx = max_chars

        chunk = remaining[:split_idx].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_idx:].strip()

    return chunks or [text]


def _markdown_to_telegram_html(text: str) -> str:
    """
    Convert markdown-formatted LLM response (blockquotes with '>', bold with '*')
    into Telegram-compliant HTML so blockquotes render natively as Telegram quote cards.
    """
    lines = text.split("\n")
    out_lines: list[str] = []
    quote_buf: list[str] = []

    def _flush_quote() -> None:
        nonlocal quote_buf
        if quote_buf:
            content = "\n".join(quote_buf)
            out_lines.append(f"<blockquote>{content}</blockquote>")
            quote_buf = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith(">"):
            quote_content = stripped[1:].strip()
            quote_buf.append(html.escape(quote_content))
        else:
            if quote_buf:
                _flush_quote()
            out_lines.append(html.escape(line))

    if quote_buf:
        _flush_quote()

    result = "\n".join(out_lines)
    result = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", result)
    result = re.sub(r"\*(.+?)\*", r"<b>\1</b>", result)
    result = re.sub(r"`(.+?)`", r"<code>\1</code>", result)
    return result


async def _send_safe(bot: Bot, chat_id: int, text: str) -> TgMessage:
    """Send message with Telegram HTML rich formatting, falling back to Markdown or plain text."""
    try:
        html_text = _markdown_to_telegram_html(text)
        return await bot.send_message(chat_id, html_text, parse_mode="HTML")
    except Exception:
        pass
    try:
        return await bot.send_message(chat_id, text, parse_mode="Markdown")
    except Exception:
        pass
    return await bot.send_message(chat_id, text, parse_mode=None)


async def _send_rich_safe(
    bot: Bot,
    chat_id: int,
    rich_message: InputRichMessage,
    fallback_text: str,
) -> tuple[TgMessage | None, int]:
    """
    Deliver a TG-13 `InputRichMessage` via `bot.send_rich_message`, gracefully
    falling back to chunked `send_message` if Rich Message delivery fails.
    Returns `(last_sent_message, chunk_count)`.
    """
    if hasattr(bot, "send_rich_message"):
        try:
            sent = await bot.send_rich_message(chat_id, rich_message=rich_message)
            return sent, 1
        except Exception as exc:
            logger.warning("send_rich_message failed for chat_id=%s, falling back to send_message: %r", chat_id, exc)

    chunks = _split_text(fallback_text, max_chars=3800)
    sent = None
    for chunk in chunks:
        sent = await _send_safe(bot, chat_id, chunk)
    return sent, len(chunks)


async def _load_recent_history(conv_id: uuid.UUID, max_turns: int = 6) -> list[dict[str, Any]]:
    """
    Extract recent visible user/assistant turns plus resolved entity IDs from system
    retrieval logs so the Query Planner can resolve follow-up references.
    """
    msgs = await ConversationRepository.get_full_history(conv_id)
    turns: list[dict[str, Any]] = []
    latest_entities: list[dict[str, Any]] = []

    for m in msgs:
        if m.role == MessageRole.SYSTEM and isinstance(m.meta, dict):
            ents = m.meta.get("resolved_entities")
            if isinstance(ents, list) and ents:
                latest_entities = ents
        elif m.is_visible and m.role in (MessageRole.USER, MessageRole.ASSISTANT):
            turns.append(
                {
                    "role": m.role,
                    "text": (m.content or "")[:350],
                    "resolved_entities": latest_entities if m.role == MessageRole.ASSISTANT else [],
                }
            )
            if m.role == MessageRole.ASSISTANT:
                latest_entities = []

    # Exclude the just-saved current user message at the end if identical to latest turn
    if turns and turns[-1]["role"] == MessageRole.USER:
        turns = turns[:-1]

    if not turns and latest_entities:
        return [{"role": "system", "text": "", "resolved_entities": latest_entities}]
    return turns[-max_turns:]


async def _store_pending_clarification(payload: dict[str, Any]) -> str:
    token = uuid.uuid4().hex[:10]
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        await redis.set(
            f"{CLARIFY_KEY_PREFIX}{token}",
            json.dumps(payload, ensure_ascii=False),
            ex=CLARIFY_TTL_SECONDS,
        )
    finally:
        await redis.aclose()
    return token


async def _store_result_actions(payload: dict[str, Any]) -> str | None:
    """Persist quick follow-up action metadata in Redis for TG-13 in-message buttons."""
    token = uuid.uuid4().hex[:10]
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        await redis.set(
            f"{RESULT_ACTION_PREFIX}{token}",
            json.dumps(payload, ensure_ascii=False),
            ex=RESULT_ACTION_TTL_SECONDS,
        )
        return token
    except Exception as exc:
        logger.warning("Failed to store result action token in Redis: %r", exc)
        return None
    finally:
        await redis.aclose()


# ── Broker lifecycle hooks ────────────────────────────────────────────────────

@broker.on_event(TaskiqEvents.WORKER_STARTUP)
async def on_worker_startup(state: TaskiqState) -> None:
    """Initialise shared resources once per worker process."""
    if not Tortoise._inited:
        await init_db()
    state["bot"] = Bot(token=settings.bot_token)
    logger.info("Worker started, DB and Bot initialised.")


@broker.on_event(TaskiqEvents.WORKER_SHUTDOWN)
async def on_worker_shutdown(state: TaskiqState) -> None:
    bot: Bot | None = state.get("bot")
    if bot:
        await bot.session.close()
    if Tortoise._inited:
        await close_db()
    logger.info("Worker shut down cleanly.")


# ── Tasks ─────────────────────────────────────────────────────────────────────

@broker.task
async def process_question(
    chat_id: int,
    question: str,
    task_id: str,
    conversation_id: str,
    override_plan_json: str | None = None,
    selected_entity_ids: list[int] | None = None,
    clarification_choices: list[list[int]] | None = None,
    context: Context = TaskiqDepends(),
) -> dict[str, Any]:
    """
    Main Claim-Graph QA pipeline task.
    Streams live step flow & bottleneck telemetry to TaskIQ Dashboard and returns
    a full waterfall timing breakdown in `Task result`.
    """
    bot: Bot | None = broker.state.get("bot")
    if bot is None:
        bot = Bot(token=settings.bot_token)
        broker.state["bot"] = bot

    if not Tortoise._inited:
        await init_db()

    dashboard_task_id = (
        context.message.task_id
        if isinstance(context, Context)
        else task_id
    )
    tracer = PipelineTracer(
        on_update=lambda labels: publish_task_progress(dashboard_task_id, labels)
    )
    conv_id = uuid.UUID(conversation_id)

    try:
        await tracer.start_step("0_load_history", {"query_chars": len(question)})
        history = await _load_recent_history(conv_id)
        override_plan = json.loads(override_plan_json) if override_plan_json else None
        await tracer.end_step(
            "0_load_history",
            details={
                "history_turns": len(history),
                "has_override_plan": override_plan is not None,
            },
        )

        result = await run_qa_pipeline(
            query=question,
            conversation_history=history,
            override_plan=override_plan,
            selected_entity_ids=selected_entity_ids,
            clarification_choices=clarification_choices,
            tracer=tracer,
        )

        if not result.get("success"):
            error_msg = result.get("error", "خطای ناشناخته")
            raise RuntimeError(f"Pipeline error: {error_msg}")

        # Interactive Ambiguity Pause
        if result.get("needs_clarification") and result.get("ambiguous_groups"):
            await tracer.start_step("6_send_clarification_ui")
            groups = result["ambiguous_groups"]
            first_group = groups[0]
            token = await _store_pending_clarification(
                {
                    "chat_id": chat_id,
                    "question": question,
                    "task_id": task_id,
                    "conversation_id": conversation_id,
                    "plan": result["plan"],
                    "ambiguous_groups": groups,
                    "choices": [],
                }
            )
            mention = first_group.get("mention") or "این نام"
            prompt_msg = (
                f"برای «<b>{html.escape(str(mention))}</b>» چند گزینه پیدا کردم. "
                "کدوم رو توی آرشیو بررسی کنم؟"
            )
            await bot.send_message(
                chat_id,
                prompt_msg,
                parse_mode="HTML",
                reply_markup=clarification_keyboard(token, first_group),
            )
            await tracer.end_step(
                "6_send_clarification_ui",
                details={"mention": mention, "candidates": len(first_group.get("candidates") or [])},
            )
            publish_task_progress(
                dashboard_task_id,
                tracer.to_dashboard_labels(final_status="awaiting_clarification"),
            )
            await flush_task_progress(dashboard_task_id)

            flow_summary = tracer.to_result_payload()
            logger.info("Awaiting interactive clarification task_id=%s token=%s", task_id, token)
            return {
                "status": "clarification_needed",
                "task_id": task_id,
                "dashboard_task_id": dashboard_task_id,
                "token": token,
                "bottleneck": flow_summary.get("bottleneck"),
                "timing_waterfall_ms": flow_summary.get("timing_waterfall_ms"),
                "steps": flow_summary.get("steps"),
                "plan": result["plan"],
            }

        claims_kept = result.get("total_claims_kept", 0)
        fallback_count = result.get("fallback_count", 0)
        answer = (result.get("answer") or "").strip()
        generation_error = result.get("generation_error")
        plan = result.get("plan", {})
        context_text = result.get("context_text", "")

        await tracer.start_step("6_db_save_and_telegram")
        t_deliv = time.monotonic()

        if result.get("intake_bypassed"):
            await ConversationRepository.add_system_message(
                conv_id,
                content=answer,
                meta={
                    "type": "intake_direct",
                    "task_id": task_id,
                    "dashboard_task_id": dashboard_task_id,
                    "intake_decision": result.get("intake_decision"),
                    "plan": plan,
                    "flow_summary": tracer.to_result_payload(),
                },
            )
        else:
            await ConversationRepository.add_system_message(
                conv_id,
                content=context_text or answer,
                meta={
                    "type": "retrieval_context",
                    "task_id": task_id,
                    "dashboard_task_id": dashboard_task_id,
                    "plan": plan,
                    "planner_diagnostics": result.get("step2_plan", {}).get("diagnostics", {}),
                    "resolved_entities": result.get("resolved_entities", []),
                    "total_claims_kept": claims_kept,
                    "fallback_count": fallback_count,
                    "flow_summary": tracer.to_result_payload(),
                },
            )

        final_text = answer or (SEARCH_ERROR if claims_kept or fallback_count else NO_EVIDENCE)

        await ConversationRepository.add_message(
            conv_id,
            role=MessageRole.ASSISTANT,
            content=final_text,
        )

        action_token = None
        if not result.get("intake_bypassed"):
            action_token = await _store_result_actions(
                {
                    "chat_id": chat_id,
                    "conversation_id": conversation_id,
                    "candidates": extract_followup_candidates(result, limit=3),
                }
            )
        if result.get("intake_bypassed") or result.get("is_out_of_scope"):
            rich_msg = build_simple_rich_message(final_text, action_token=action_token)
        else:
            rich_msg = build_pipeline_rich_message(
                final_text,
                result,
                action_token=action_token,
            )

        sent, chunk_count = await _send_rich_safe(
            bot,
            chat_id,
            rich_msg,
            fallback_text=final_text,
        )

        if sent:
            await QueryLogRepository.mark_done(task_id, sent.message_id)

        await tracer.end_step(
            "6_db_save_and_telegram",
            elapsed_ms=round((time.monotonic() - t_deliv) * 1000.0, 2),
            details={"telegram_chunks": chunk_count, "rich_message": True, "delivered": bool(sent)},
        )

        final_label = "completed_with_warnings" if generation_error else "completed"
        publish_task_progress(
            dashboard_task_id,
            tracer.to_dashboard_labels(final_status=final_label),
        )
        await flush_task_progress(dashboard_task_id)

        flow_summary = tracer.to_result_payload()
        total_elapsed = flow_summary["total_elapsed_ms"]

        logger.info(
            "Pipeline done task_id=%s mode=%s source=%s claims=%d elapsed=%.0fms bottleneck=%s",
            task_id,
            plan.get("mode"),
            plan.get("planner_source"),
            claims_kept,
            total_elapsed,
            (flow_summary.get("bottleneck") or {}).get("step"),
        )

        return {
            "status": final_label,
            "task_id": task_id,
            "dashboard_task_id": dashboard_task_id,
            "query": question,
            "intake_bypassed": bool(result.get("intake_bypassed")),
            "intake_decision": result.get("intake_decision"),
            "mode": plan.get("mode"),
            "planner_source": plan.get("planner_source"),
            "total_claims_kept": claims_kept,
            "fallback_count": fallback_count,
            "total_elapsed_ms": total_elapsed,
            "bottleneck": flow_summary.get("bottleneck"),
            "timing_waterfall_ms": flow_summary.get("timing_waterfall_ms"),
            "steps": flow_summary.get("steps"),
            "plan_summary": {
                "rewritten_query": plan.get("rewritten_query"),
                "is_followup": plan.get("is_followup"),
                "sub_queries": [
                    {
                        "id": sq.get("sub_query_id"),
                        "label": sq.get("label"),
                        "target_entity_type": sq.get("target_entity_type"),
                    }
                    for sq in plan.get("sub_queries", [])
                ],
                "resolved_entities": result.get("resolved_entities", []),
            },
            "error": generation_error,
            "generation_error": generation_error,
        }

    except Exception as exc:
        logger.exception("process_question failed for chat_id=%s", chat_id)
        await tracer.fail_active_or_step(repr(exc))
        publish_task_progress(
            dashboard_task_id,
            tracer.to_dashboard_labels(final_status="failed"),
        )
        await flush_task_progress(dashboard_task_id)
        await QueryLogRepository.mark_error(task_id)
        await bot.send_message(
            chat_id,
            SEARCH_ERROR,
        )
        raise exc
