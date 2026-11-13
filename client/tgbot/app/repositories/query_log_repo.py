"""
QueryLog repository.
"""

import uuid
from datetime import datetime, timezone

from app.models.query_log import QueryLog
from app.models.user import TgBotUser


class QueryLogRepository:
    @staticmethod
    async def create(user: TgBotUser, question: str, task_id: str) -> QueryLog:
        return await QueryLog.create(
            id=uuid.uuid4(),
            user=user,
            question_text=question,
            task_id=task_id,
            status="pending",
        )

    @staticmethod
    async def mark_done(task_id: str, message_id: int | None = None) -> None:
        await QueryLog.filter(task_id=task_id).update(
            status="done",
            result_message_id=message_id,
            finished_at=datetime.now(timezone.utc),
        )

    @staticmethod
    async def mark_error(task_id: str) -> None:
        await QueryLog.filter(task_id=task_id).update(
            status="error",
            finished_at=datetime.now(timezone.utc),
        )
