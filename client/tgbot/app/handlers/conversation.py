"""
Conversation management handler — /newchat command.
"""

import logging

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import Message

from app.keyboards.main import main_menu
from app.models.user import TgBotUser
from app.repositories.conversation_repo import ConversationRepository

logger = logging.getLogger(__name__)
router = Router(name="conversation")


@router.message(F.text == "🆕 گفتگوی جدید")
@router.message(Command("newchat"))
async def new_chat(message: Message, db_user: TgBotUser) -> None:
    """Create a fresh conversation and set it as the user's active one."""
    conv = await ConversationRepository.create(user=db_user, title="گفتگوی جدید")

    await message.answer(
        "🆕 گفتگوی جدید آغاز شد.\n"
        "پیام‌های بعدی شما در این گفتگو ثبت خواهند شد.\n\n"
        "سؤالتان را بپرسید 👇",
        reply_markup=main_menu(),
    )
    logger.info("New conversation %s for user_id=%s", conv.id, db_user.id)
