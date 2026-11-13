"""
TgBotUser repository — thin async data-access layer.
"""

import logging

from app.models.user import TgBotUser

logger = logging.getLogger(__name__)


class UserRepository:
    @staticmethod
    async def get_or_create(
        user_id: int,
        username: str | None,
        full_name: str | None,
        language_code: str | None,
    ) -> tuple[TgBotUser, bool]:
        """
        Upsert a Telegram user.
        Returns (instance, created).
        """
        user, created = await TgBotUser.get_or_create(
            id=user_id,
            defaults={
                "username": username,
                "full_name": full_name,
                "language_code": language_code,
            },
        )
        if not created:
            # Refresh mutable fields silently
            updated = False
            if user.username != username:
                user.username = username
                updated = True
            if user.full_name != full_name:
                user.full_name = full_name
                updated = True
            if updated:
                await user.save(update_fields=["username", "full_name", "updated_at"])
        return user, created

    @staticmethod
    async def get_by_id(user_id: int) -> TgBotUser | None:
        return await TgBotUser.get_or_none(id=user_id)
