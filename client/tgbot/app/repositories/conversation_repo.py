"""
Conversation repository — CRUD operations for conversations and messages.
"""

import uuid
from datetime import datetime, timezone

from tortoise.expressions import F

from app.models.conversation import Conversation, Message, MessageRole
from app.models.user import TgBotUser


class ConversationRepository:
    # ── Conversation CRUD ────────────────────────────────────────────────────

    @classmethod
    async def create(
        cls,
        user: TgBotUser,
        title: str | None = None,
        *,
        set_as_current: bool = True,
    ) -> Conversation:
        """Start a new conversation for *user* and optionally set it as active."""
        if set_as_current:
            await Conversation.filter(user_id=user.id, is_current=True).update(is_current=False)

        conv = await Conversation.create(
            id=uuid.uuid4(),
            user=user,
            title=title,
            is_current=set_as_current,
        )

        if set_as_current:
            user.active_conversation_id = conv.id
            await user.save(update_fields=["active_conversation_id", "updated_at"])

        return conv

    @classmethod
    async def set_active(
        cls,
        user: TgBotUser,
        conversation_id: uuid.UUID,
    ) -> Conversation | None:
        """Set an existing conversation as the active/current conversation for *user*."""
        conv = await Conversation.get_or_none(id=conversation_id, user_id=user.id, is_active=True)
        if not conv:
            return None
        await Conversation.filter(user_id=user.id, is_current=True).update(is_current=False)
        conv.is_current = True
        await conv.save(update_fields=["is_current", "updated_at"])
        user.active_conversation_id = conv.id
        await user.save(update_fields=["active_conversation_id", "updated_at"])
        return conv

    @staticmethod
    async def get_active_for_user(user_id: int) -> Conversation | None:
        """Return the user's active conversation, with robust fallback."""
        user = await TgBotUser.get_or_none(id=user_id)
        if user and user.active_conversation_id:
            conv = await Conversation.get_or_none(
                id=user.active_conversation_id,
                user_id=user_id,
                is_active=True,
            )
            if conv:
                return conv

        conv = await Conversation.filter(
            user_id=user_id,
            is_current=True,
            is_active=True,
        ).first()
        if conv:
            return conv

        return await Conversation.filter(
            user_id=user_id,
            is_active=True,
        ).order_by("-updated_at").first()

    @staticmethod
    async def get_by_id(conversation_id: uuid.UUID) -> Conversation | None:
        return await Conversation.get_or_none(id=conversation_id)

    @staticmethod
    async def get_by_id_for_user(
        conversation_id: uuid.UUID,
        user_id: int,
    ) -> Conversation | None:
        """Return a conversation only if it belongs to *user_id*."""
        return await Conversation.get_or_none(id=conversation_id, user_id=user_id)

    @staticmethod
    async def list_for_user(
        user_id: int,
        *,
        only_active: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Conversation]:
        qs = Conversation.filter(user_id=user_id)
        if only_active:
            qs = qs.filter(is_active=True)
        return await qs.offset(offset).limit(limit)

    @staticmethod
    async def update_title(
        conversation_id: uuid.UUID,
        title: str,
    ) -> None:
        await Conversation.filter(id=conversation_id).update(title=title)

    @staticmethod
    async def deactivate(conversation_id: uuid.UUID) -> None:
        """Soft-delete: marks the conversation as inactive."""
        await Conversation.filter(id=conversation_id).update(is_active=False)

    @staticmethod
    async def delete(conversation_id: uuid.UUID) -> None:
        """Hard-delete: removes conversation and cascades to messages."""
        await Conversation.filter(id=conversation_id).delete()

    @staticmethod
    async def touch(conversation_id: uuid.UUID) -> None:
        """Bump updated_at so the conversation sorts to the top."""
        await Conversation.filter(id=conversation_id).update(
            updated_at=datetime.now(timezone.utc),
        )

    # ── Message CRUD ─────────────────────────────────────────────────────────

    @staticmethod
    async def _next_order(conversation_id: uuid.UUID) -> int:
        """Return the next order index for a conversation."""
        last = (
            await Message.filter(conversation_id=conversation_id)
            .order_by("-order")
            .first()
        )
        return (last.order + 1) if last else 0

    @classmethod
    async def add_message(
        cls,
        conversation_id: uuid.UUID,
        role: str,
        content: str,
        *,
        is_visible: bool = True,
        meta: dict | None = None,
    ) -> Message:
        """Append a message to a conversation and bump its updated_at."""
        if role not in MessageRole.ALL:
            raise ValueError(f"Invalid role {role!r}; must be one of {MessageRole.ALL}")

        order = await cls._next_order(conversation_id)

        msg = await Message.create(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            role=role,
            content=content,
            order=order,
            is_visible=is_visible,
            meta=meta,
        )

        # Bump conversation so it appears at the top of the list.
        await cls.touch(conversation_id)
        return msg

    @classmethod
    async def add_system_message(
        cls,
        conversation_id: uuid.UUID,
        content: str,
        *,
        meta: dict | None = None,
    ) -> Message:
        """Convenience: append a hidden system message."""
        return await cls.add_message(
            conversation_id,
            role=MessageRole.SYSTEM,
            content=content,
            is_visible=False,
            meta=meta,
        )

    @staticmethod
    async def get_messages(
        conversation_id: uuid.UUID,
        *,
        include_hidden: bool = False,
        limit: int | None = None,
    ) -> list[Message]:
        """Return messages in order.  Excludes hidden (system) messages by default."""
        qs = Message.filter(conversation_id=conversation_id)
        if not include_hidden:
            qs = qs.filter(is_visible=True)
        if limit is not None:
            qs = qs.limit(limit)
        return await qs.order_by("order")

    @staticmethod
    async def get_full_history(
        conversation_id: uuid.UUID,
    ) -> list[Message]:
        """Return *all* messages (including system) in order — used to build
        the AI prompt."""
        return await (
            Message.filter(conversation_id=conversation_id).order_by("order")
        )

    @staticmethod
    async def delete_message(message_id: uuid.UUID) -> None:
        await Message.filter(id=message_id).delete()

    @staticmethod
    async def update_message_content(
        message_id: uuid.UUID,
        content: str,
    ) -> None:
        await Message.filter(id=message_id).update(content=content)

    @staticmethod
    async def count_messages(conversation_id: uuid.UUID) -> int:
        return await Message.filter(conversation_id=conversation_id).count()
