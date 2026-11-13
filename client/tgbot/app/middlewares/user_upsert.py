"""
Middleware: upsert the Telegram user in the bot DB on every incoming update.
"""

import logging
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import TelegramObject, User

from app.repositories.user_repo import UserRepository

logger = logging.getLogger(__name__)


class UserUpsertMiddleware(BaseMiddleware):
    """
    Runs before every handler.
    Creates or silently updates the TgBotUser record so handlers
    can always assume the user exists in the DB.
    """

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        tg_user: User | None = data.get("event_from_user")
        if tg_user:
            db_user, _ = await UserRepository.get_or_create(
                user_id=tg_user.id,
                username=tg_user.username,
                full_name=tg_user.full_name,
                language_code=tg_user.language_code,
            )
            data["db_user"] = db_user
        return await handler(event, data)
