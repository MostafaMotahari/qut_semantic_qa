"""
QueryLog — persists every question the bot receives and its result status.
Useful for analytics, debugging, and replay.
"""

from tortoise import fields
from tortoise.models import Model


class QueryLog(Model):
    id = fields.UUIDField(primary_key=True)
    user = fields.ForeignKey("tgbot.TgBotUser", related_name="queries", on_delete=fields.CASCADE)
    question_text = fields.TextField()
    task_id = fields.CharField(max_length=255, null=True, index=True)  # taskiq task id
    status = fields.CharField(max_length=32, default="pending")        # pending | done | error
    result_message_id = fields.BigIntField(null=True)                  # Telegram message id of reply
    created_at = fields.DatetimeField(auto_now_add=True)
    finished_at = fields.DatetimeField(null=True)

    class Meta:
        app = "tgbot"
        table = "query_log"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"QueryLog(id={self.id}, status={self.status!r})"
