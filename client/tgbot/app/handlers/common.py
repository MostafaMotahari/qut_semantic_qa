"""
/start and /help command handlers.
"""

import logging

from aiogram import F, Router
from aiogram.filters import CommandStart, Command
from aiogram.types import Message

from app.keyboards.main import main_menu
from app.models.user import TgBotUser
from app.repositories.conversation_repo import ConversationRepository

logger = logging.getLogger(__name__)
router = Router(name="common")


@router.message(CommandStart())
async def cmd_start(message: Message, db_user: TgBotUser) -> None:
    # Ensure the user has an active conversation on first start.
    if not db_user.active_conversation_id:
        await ConversationRepository.create(user=db_user, title="گفتگوی اول")

    await message.answer(
        f"👋 سلام {db_user.full_name or 'کاربر'}!\n\n"
        "من ربات *جستجوی معنایی QUT* هستم. هر سؤالی از آرشیو گفتگوها دارید از من بپرسید.",
        parse_mode="Markdown",
        reply_markup=main_menu(),
    )


@router.message(F.text == "ℹ️ راهنما")
@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "*دستورات موجود:*\n"
        "/start — شروع مجدد ربات\n"
        "/ask — پرسیدن سؤال\n"
        "/newchat — شروع گفتگوی جدید\n"
        "/help — نمایش این پیام",
        parse_mode="Markdown",
    )
