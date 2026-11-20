"""
Background tasks — registered on the TaskIQ broker.

The worker process imports this module so all tasks are discovered.
The bot process imports it only to call `.kiq()` on tasks.
"""

import html
import json
import logging
import re
from typing import Any
import uuid

from aiogram import Bot
from aiogram.types import Message as TgMessage
from taskiq import TaskiqEvents, TaskiqState
from tortoise import Tortoise

from app.core.broker import broker
from app.core.config import settings
from app.core.database import init_db, close_db
from app.models.conversation import MessageRole
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.query_log_repo import QueryLogRepository
from app.services.qa_pipeline import run_qa_pipeline

logger = logging.getLogger(__name__)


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

    def _flush_quote():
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
    """Send message with Telegram HTML rich formatting (native blockquotes), falling back to Markdown or plain text."""
    # 1. Attempt Telegram rich HTML (renders native blockquotes and bold tags)
    try:
        html_text = _markdown_to_telegram_html(text)
        return await bot.send_message(chat_id, html_text, parse_mode="HTML")
    except Exception:
        pass

    # 2. Attempt standard Markdown
    try:
        return await bot.send_message(chat_id, text, parse_mode="Markdown")
    except Exception:
        pass

    # 3. Plain text fallback
    return await bot.send_message(chat_id, text, parse_mode=None)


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
) -> dict[str, Any]:
    """
    Main QA pipeline task.
    Runs in a worker: embeds the query, searches the vector DB,
    reconstructs threads, prunes with the decider model, generates
    an answer via IbnSina chat model, and delivers the response to the user.
    """
    # Ensure Bot is available (self-healing fallback)
    bot: Bot | None = broker.state.get("bot")
    if bot is None:
        bot = Bot(token=settings.bot_token)
        broker.state["bot"] = bot

    # Ensure DB is initialized (self-healing fallback)
    if not Tortoise._inited:
        await init_db()

    conv_id = uuid.UUID(conversation_id)

    try:
        # Run the full retrieval + pruning pipeline.
        result = await run_qa_pipeline(query=question)

        if not result["success"]:
            error_msg = result.get("error", "خطای ناشناخته")
            logger.error("Pipeline failed at step %s: %s", result.get("error_step"), error_msg)
            await QueryLogRepository.mark_error(task_id)
            await bot.send_message(chat_id, f"⚠️ خطا در پردازش سؤال: {error_msg}")
            raise RuntimeError(f"Pipeline error at step {result.get('error_step')}: {error_msg}")

        kept_count = result["final_kept_count"]
        pruned_count = result.get("final_pruned_count", 0)
        total_elapsed = result["total_elapsed_ms"]
        answer = result.get("answer", "")
        generation_error = result.get("generation_error")

        if generation_error:
            logger.warning(
                "Pipeline completed with generation error for task_id=%s: %s",
                task_id, generation_error,
            )
        else:
            logger.info(
                "Pipeline done for task_id=%s: kept=%d pruned=%d elapsed=%.0fms",
                task_id, kept_count, pruned_count, total_elapsed,
            )

        # Kept threads from decider pruning
        kept_threads = result["step4_decider"].get("kept_threads", [])

        if kept_threads:
            # 1. Store kept conversation threads as retrieval context
            context_parts: list[str] = []
            for entry in kept_threads:
                thread = entry["thread"]
                decision = entry["decision"]
                header = (
                    f"[ریشه #{thread['root_id']} | "
                    f"{thread['message_count']} پیام | "
                    f"شباهت: {thread['best_similarity']} | "
                    f"اطمینان: {decision.get('confidence', 0):.0%}]"
                )
                context_parts.append(f"{header}\n{thread['combined_text']}")

            context_text = "\n\n---\n\n".join(context_parts)

            await ConversationRepository.add_system_message(
                conv_id,
                content=context_text,
                meta={
                    "type": "retrieval_context",
                    "task_id": task_id,
                    "kept_count": kept_count,
                    "pruned_count": pruned_count,
                    "total_elapsed_ms": total_elapsed,
                    "step1_elapsed_ms": result["step1_embedding"]["elapsed_ms"],
                    "step2_elapsed_ms": result["step2_search"]["elapsed_ms"],
                    "step3_elapsed_ms": result["step3_threads"]["elapsed_ms"],
                    "step4_elapsed_ms": result["step4_decider"]["elapsed_ms"],
                    "step5_elapsed_ms": result.get("step5_generation", {}).get("elapsed_ms", 0),
                },
            )

            # 2. Final message for user: pure AI answer (pruning results excluded)
            final_text = answer.strip() if answer else "متأسفانه پاسخی برای این سؤال یافت نشد."

            # Store assistant message in conversation
            await ConversationRepository.add_message(
                conv_id,
                role=MessageRole.ASSISTANT,
                content=final_text,
            )

            # Deliver response (split across messages if exceeding Telegram single-message limits)
            chunks = _split_text(final_text, max_chars=3800)
            sent = None
            for chunk in chunks:
                sent = await _send_safe(bot, chat_id, chunk)

            if sent:
                await QueryLogRepository.mark_done(task_id, sent.message_id)

        else:
            # No relevant threads found
            no_result_text = result.get("answer") or "متأسفانه گفتگوی مرتبطی درباره این پرسش در آرشیو پیدا نشد."
            await ConversationRepository.add_system_message(
                conv_id,
                content=no_result_text,
                meta={
                    "type": "retrieval_context",
                    "task_id": task_id,
                    "kept_count": 0,
                    "pruned_count": pruned_count,
                    "total_elapsed_ms": total_elapsed,
                },
            )

            await ConversationRepository.add_message(
                conv_id,
                role=MessageRole.ASSISTANT,
                content=no_result_text,
            )

            sent = await _send_safe(
                bot,
                chat_id,
                f"{no_result_text}\n\n"
                f"می‌توانید سؤالتان را با کلمات یا نام‌های دیگری مطرح کنید.",
            )
            await QueryLogRepository.mark_done(task_id, sent.message_id)

        step1 = result.get("step1_embedding", {})
        step2 = result.get("step2_search", {})
        step3 = result.get("step3_threads", {})
        step4 = result.get("step4_decider", {})
        step5 = result.get("step5_generation", {})

        return {
            "status": "completed",
            "task_id": task_id,
            "query": question,
            "kept_count": kept_count,
            "pruned_count": pruned_count,
            "total_elapsed_ms": total_elapsed,
            "error": generation_error,
            "errors": [generation_error] if generation_error else [],
            "generation_error": generation_error,
            "step_times_ms": {
                "step1_embedding": step1.get("elapsed_ms", 0),
                "step2_search": step2.get("elapsed_ms", 0),
                "step3_threads": step3.get("elapsed_ms", 0),
                "step4_decider": step4.get("elapsed_ms", 0),
                "step5_generation": step5.get("elapsed_ms", 0),
            },
            "step5_generation": step5,
        }

    except Exception as exc:
        logger.exception("process_question failed for chat_id=%s", chat_id)
        await QueryLogRepository.mark_error(task_id)
        await bot.send_message(
            chat_id,
            "⚠️ مشکلی در پردازش سؤالتان پیش آمد. لطفاً دوباره تلاش کنید.",
        )
        raise exc
