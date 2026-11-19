"""
Bot application factory — builds and configures the Dispatcher.
"""

from aiogram import Bot, Dispatcher
from aiogram.fsm.storage.redis import RedisStorage
from redis.asyncio import Redis

from app.core.config import settings
from app.handlers import common, conversation, question
from app.middlewares.logging import LoggingMiddleware
from app.middlewares.user_upsert import UserUpsertMiddleware


def create_bot() -> Bot:
    return Bot(token=settings.bot_token)


def create_dispatcher() -> Dispatcher:
    redis = Redis.from_url(settings.redis_url)
    storage = RedisStorage(redis=redis)
    dp = Dispatcher(storage=storage)

    # ── Global middlewares (order matters: outer → inner) ─────────────────
    dp.update.outer_middleware(LoggingMiddleware())
    dp.update.middleware(UserUpsertMiddleware())

    # ── Routers ───────────────────────────────────────────────────────────
    dp.include_router(common.router)
    dp.include_router(conversation.router)
    dp.include_router(question.router)

    return dp
