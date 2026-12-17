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
        "سلام! 👋 اینجا می‌تونی توی گفت‌وگوهای دانشجوهای صنعتی قم دنبال جواب بگردی. "
        "سؤالت رو همون‌جوری بنویس که توی گروه می‌پرسی.\n\n"
        "مثلاً «بچه‌ها برای انتخاب استاد ریاضی یک چه پیشنهادی داشتن؟»",
        reply_markup=main_menu(),
    )


@router.message(F.text == "ℹ️ راهنما")
@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "سؤالت رو همین‌جا بفرست. اگه دربارهٔ کلاس خاصی می‌پرسی، اسم درس و استاد رو هم بنویس. "
        "جواب‌ها از تجربه‌هایی میان که دانشجوها توی گروه تعریف کردن.\n\n"
        "برای ادامه، می‌تونی بپرسی «دربارهٔ امتحانش چی گفتن؟» "
        "اگه موضوعت عوض شده، با /newchat یه گفت‌وگوی تازه باز کن.\n\n"
        "/ask — پرسیدن سؤال\n"
        "/start — برگشتن به منوی اصلی\n"
        "/help — دیدن راهنما",
    )
