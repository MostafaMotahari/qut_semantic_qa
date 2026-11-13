"""
/start and /help command handlers.
"""

import logging

from aiogram import Router
from aiogram.filters import CommandStart, Command
from aiogram.types import Message

from app.keyboards.main import main_menu
from app.models.user import TgBotUser

logger = logging.getLogger(__name__)
router = Router(name="common")


@router.message(CommandStart())
async def cmd_start(message: Message, db_user: TgBotUser) -> None:
    await message.answer(
        f"👋 Hello, {db_user.full_name or 'there'}!\n\n"
        "I'm the *QUT Semantic QA* bot. Ask me anything about the conversation archive.",
        parse_mode="Markdown",
        reply_markup=main_menu(),
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "*Available commands:*\n"
        "/start — restart the bot\n"
        "/ask — ask a question\n"
        "/help — show this message",
        parse_mode="Markdown",
    )
