"""
Background tasks — registered on the TaskIQ broker.

The worker process imports this module so all tasks are discovered.
The bot process imports it only to call `.kiq()` on tasks.
"""

import logging

from aiogram import Bot

from app.core.broker import broker
from app.core.config import settings
from app.core.database import init_db, close_db
from app.repositories.query_log_repo import QueryLogRepository

logger = logging.getLogger(__name__)


# ── Broker lifecycle hooks ────────────────────────────────────────────────────

@broker.on_event("startup")
async def on_worker_startup(state: dict) -> None:  # type: ignore[type-arg]
    """Initialise shared resources once per worker process."""
    await init_db()
    state["bot"] = Bot(token=settings.bot_token)
    logger.info("Worker started, DB and Bot initialised.")


@broker.on_event("shutdown")
async def on_worker_shutdown(state: dict) -> None:  # type: ignore[type-arg]
    bot: Bot = state["bot"]
    await bot.session.close()
    await close_db()
    logger.info("Worker shut down cleanly.")


# ── Tasks ─────────────────────────────────────────────────────────────────────

@broker.task
async def process_question(chat_id: int, question: str, task_id: str) -> None:
    """
    Main QA pipeline task.
    Runs in a worker; calls the backend API, formats the answer,
    and sends it back to the user via the Bot instance.
    """
    import aiohttp

    bot: Bot = broker.state["bot"]

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{settings.backend_api_url}/api/query",
                json={"question": question},
                timeout=aiohttp.ClientTimeout(total=60),
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()

        answer: str = data.get("answer", "No answer returned.")
        sent = await bot.send_message(chat_id, f"💬 *Answer:*\n\n{answer}", parse_mode="Markdown")
        await QueryLogRepository.mark_done(task_id, sent.message_id)

    except Exception as exc:
        logger.exception("process_question failed for chat_id=%s", chat_id)
        await QueryLogRepository.mark_error(task_id)
        await bot.send_message(
            chat_id,
            "⚠️ Something went wrong while processing your question. Please try again.",
        )
        raise exc
