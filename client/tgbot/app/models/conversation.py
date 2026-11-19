"""
Conversation & Message models — chatbot-style conversation history.

Each TgBotUser can have many Conversations.  Each Conversation contains an
ordered sequence of Messages whose ``role`` indicates who produced the text
(user, assistant, or system).  System messages are hidden from the end-user
but participate in the AI prompt.
"""

import uuid

from tortoise import fields
from tortoise.models import Model


class Conversation(Model):
    id = fields.UUIDField(primary_key=True, default=uuid.uuid4)
    user = fields.ForeignKeyField(
        "tgbot.TgBotUser",
        related_name="conversations",
        on_delete=fields.CASCADE,
    )
    title = fields.CharField(max_length=512, null=True)
    is_active = fields.BooleanField(default=True)
    is_current = fields.BooleanField(default=True, index=True)
    created_at = fields.DatetimeField(auto_now_add=True)
    updated_at = fields.DatetimeField(auto_now=True)

    class Meta:
        app = "tgbot"
        table = "conversation"
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        return f"Conversation(id={self.id}, title={self.title!r})"


class MessageRole:
    """String constants for Message.role — avoids magic strings elsewhere."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

    ALL = (USER, ASSISTANT, SYSTEM)


class Message(Model):
    id = fields.UUIDField(primary_key=True, default=uuid.uuid4)
    conversation = fields.ForeignKeyField(
        "tgbot.Conversation",
        related_name="messages",
        on_delete=fields.CASCADE,
    )
    role = fields.CharField(max_length=16)          # user | assistant | system
    content = fields.TextField()
    order = fields.IntField()                       # explicit ordering index
    is_visible = fields.BooleanField(default=True)  # False for hidden system messages
    meta = fields.JSONField(null=True)              # optional metadata (tokens, model, etc.)
    created_at = fields.DatetimeField(auto_now_add=True)

    class Meta:
        app = "tgbot"
        table = "conversation_message"
        ordering = ["order"]

    def __str__(self) -> str:
        preview = (self.content[:40] + "…") if len(self.content) > 40 else self.content
        return f"Message(id={self.id}, role={self.role!r}, preview={preview!r})"
