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
from typing import Any
import uuid

from aiogram import Bot
from aiogram.types import Message as TgMessage
from redis.asyncio import Redis
from taskiq import TaskiqEvents, TaskiqState
from tortoise import Tortoise

from app.core.broker import broker
from app.core.config import settings
from app.core.database import close_db, init_db
from app.keyboards.main import clarification_keyboard
from app.models.conversation import MessageRole
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.query_log_repo import QueryLogRepository
from app.services.qa_pipeline import run_qa_pipeline

logger = logging.getLogger(__name__)

CLARIFY_KEY_PREFIX = "qa_clarify:"
CLARIFY_TTL_SECONDS = 900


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
) -> dict[str, Any]:
    """
    Main Claim-Graph QA pipeline task.
    Runs Catalog Grounding -> Query Planner -> Claim-Graph Execution -> Answer Generation,
    with interactive Telegram button disambiguation when `mode == "clarification_needed"`.
    """
    bot: Bot | None = broker.state.get("bot")
    if bot is None:
        bot = Bot(token=settings.bot_token)
        broker.state["bot"] = bot

    if not Tortoise._inited:
        await init_db()

    conv_id = uuid.UUID(conversation_id)

    try:
        history = await _load_recent_history(conv_id)
        override_plan = json.loads(override_plan_json) if override_plan_json else None

        result = await run_qa_pipeline(
            query=question,
            conversation_history=history,
            override_plan=override_plan,
            selected_entity_ids=selected_entity_ids,
            clarification_choices=clarification_choices,
        )

        if not result.get("success"):
            error_msg = result.get("error", "خطای ناشناخته")
            logger.error("Pipeline failed: %s", error_msg)
            await QueryLogRepository.mark_error(task_id)
            await bot.send_message(chat_id, f"⚠️ خطا در پردازش سؤال: {error_msg}")
            raise RuntimeError(f"Pipeline error: {error_msg}")

        # Interactive Ambiguity Pause
        if result.get("needs_clarification") and result.get("ambiguous_groups"):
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
                f"🤔 برای عبارت «<b>{html.escape(str(mention))}</b>» چند مورد مشابه در آرشیو پیدا شد.\n"
                f"دقیقاً منظورتون کدومه؟"
            )
            await bot.send_message(
                chat_id,
                prompt_msg,
                parse_mode="HTML",
                reply_markup=clarification_keyboard(token, first_group),
            )
            logger.info("Awaiting interactive clarification task_id=%s token=%s", task_id, token)
            return {
                "status": "clarification_needed",
                "task_id": task_id,
                "token": token,
                "plan": result["plan"],
            }

        total_elapsed = result["total_elapsed_ms"]
        claims_kept = result.get("total_claims_kept", 0)
        fallback_count = result.get("fallback_count", 0)
        answer = (result.get("answer") or "").strip()
        generation_error = result.get("generation_error")
        plan = result.get("plan", {})
        context_text = result.get("context_text", "")

        await ConversationRepository.add_system_message(
            conv_id,
            content=context_text or answer,
            meta={
                "type": "retrieval_context",
                "task_id": task_id,
                "plan": plan,
                "planner_diagnostics": result.get("step2_plan", {}).get("diagnostics", {}),
                "resolved_entities": result.get("resolved_entities", []),
                "total_claims_kept": claims_kept,
                "fallback_count": fallback_count,
                "total_elapsed_ms": total_elapsed,
                "step1_elapsed_ms": result.get("step1_grounding", {}).get("elapsed_ms", 0),
                "step2_elapsed_ms": result.get("step2_plan", {}).get("elapsed_ms", 0),
                "step3_elapsed_ms": result.get("step3_execution", {}).get("elapsed_ms", 0),
                "step5_elapsed_ms": result.get("step5_generation", {}).get("elapsed_ms", 0),
            },
        )

        if result.get("is_out_of_scope") or claims_kept > 0 or fallback_count > 0:
            final_text = answer or "متأسفانه پاسخی برای این سؤال یافت نشد."
        else:
            final_text = (
                f"{answer}\n\n"
                f"می‌توانید سؤالتان را با جزئیات یا نام دقیق‌تری مطرح کنید."
            )

        await ConversationRepository.add_message(
            conv_id,
            role=MessageRole.ASSISTANT,
            content=final_text,
        )

        chunks = _split_text(final_text, max_chars=3800)
        sent = None
        for chunk in chunks:
            sent = await _send_safe(bot, chat_id, chunk)

        if sent:
            await QueryLogRepository.mark_done(task_id, sent.message_id)

        logger.info(
            "Pipeline done task_id=%s mode=%s source=%s claims=%d elapsed=%.0fms",
            task_id,
            plan.get("mode"),
            plan.get("planner_source"),
            claims_kept,
            total_elapsed,
        )

        return {
            "status": "completed",
            "task_id": task_id,
            "query": question,
            "mode": plan.get("mode"),
            "planner_source": plan.get("planner_source"),
            "total_claims_kept": claims_kept,
            "total_elapsed_ms": total_elapsed,
            "generation_error": generation_error,
        }

    except Exception as exc:
        logger.exception("process_question failed for chat_id=%s", chat_id)
        await QueryLogRepository.mark_error(task_id)
        await bot.send_message(
            chat_id,
            "⚠️ مشکلی در پردازش سؤالتان پیش آمد. لطفاً دوباره تلاش کنید.",
        )
        raise exc
