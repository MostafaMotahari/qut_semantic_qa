"""
Bot process entry-point.

Starts the TaskIQ broker (in non-worker mode so it can `.kiq()` tasks)
then runs aiogram polling.
"""

import asyncio
import logging

from aiogram import Bot

from app.bot import create_bot, create_dispatcher
from app.core.broker import broker
from app.core.database import close_db, init_db
from app.core.logging import setup_logging

logger = logging.getLogger(__name__)


async def main() -> None:
    setup_logging()

    # DB
    await init_db()

    # Broker — bot-side startup (not full worker, just enables .kiq())
    await broker.startup()

    bot: Bot = create_bot()
    dp = create_dispatcher()

    logger.info("Starting polling…")
    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        logger.info("Shutting down…")
        await broker.shutdown()
        await bot.session.close()
        await close_db()


if __name__ == "__main__":
    asyncio.run(main())
