"""
TgBotUser — mirrors a Telegram user who has interacted with the bot.
Kept separate from the semantic-QA 'User' model (different DB).
"""

from tortoise import fields
from tortoise.models import Model


class TgBotUser(Model):
    id = fields.BigIntField(primary_key=True)         # Telegram user_id
    username = fields.CharField(max_length=255, null=True)
    full_name = fields.CharField(max_length=512, null=True)
    language_code = fields.CharField(max_length=16, null=True)
    is_active = fields.BooleanField(default=True)
    active_conversation_id = fields.UUIDField(null=True)
    created_at = fields.DatetimeField(auto_now_add=True)
    updated_at = fields.DatetimeField(auto_now=True)

    class Meta:
        app = "tgbot"
        table = "tgbot_user"

    def __str__(self) -> str:
        return f"TgBotUser(id={self.id}, username={self.username!r})"
