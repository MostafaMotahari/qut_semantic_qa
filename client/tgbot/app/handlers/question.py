"""
Question flow handler — receives the user's question, persists it in the
active Conversation, and enqueues the QA pipeline task.
"""

import logging
import uuid

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from app.core.broker import broker
from app.keyboards.main import cancel, main_menu
from app.models.user import TgBotUser
from app.models.conversation import MessageRole
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.query_log_repo import QueryLogRepository
from app.states.question import QuestionFlow
from app.tasks.qa_tasks import process_question

logger = logging.getLogger(__name__)
router = Router(name="question")


async def _ensure_active_conversation(db_user: TgBotUser) -> uuid.UUID:
    """Make sure the user has an active conversation; create one if not."""
    conv = await ConversationRepository.get_active_for_user(db_user.id)
    if conv:
        return conv.id

    conv = await ConversationRepository.create(user=db_user, title="گفتگوی اول")
    return conv.id


@router.message(F.text == "🔍 پرسیدن سؤال")
@router.message(Command("ask"))
async def ask_start(message: Message, state: FSMContext) -> None:
    await state.set_state(QuestionFlow.waiting_for_question)
    await message.answer(
        "✏️ سؤالتان را بنویسید:",
        reply_markup=cancel(),
    )


@router.message(QuestionFlow.waiting_for_question, F.text)
@router.message(F.text & ~F.text.startswith("/") & ~F.text.in_({"🔍 پرسیدن سؤال", "🆕 گفتگوی جدید", "ℹ️ راهنما"}))
async def receive_question(message: Message, state: FSMContext, db_user: TgBotUser) -> None:
    question = message.text.strip()
    await state.clear()

    task_id = str(uuid.uuid4())

    # Ensure the user has an active conversation.
    conv_id = await _ensure_active_conversation(db_user)

    # Persist user message in the conversation.
    await ConversationRepository.add_message(
        conv_id,
        role=MessageRole.USER,
        content=question,
    )

    # Persist to query log before enqueuing so the record always exists.
    await QueryLogRepository.create(
        user=db_user,
        question=question,
        task_id=task_id,
    )

    # Kick off async task — returns immediately.
    await process_question.kiq(
        chat_id=message.chat.id,
        question=question,
        task_id=task_id,
        conversation_id=str(conv_id),
    )

    await message.answer(
        "🔍 متوجه شدم! در حال جستجو در آرشیو هستم — به‌زودی جواب می‌دم…",
        reply_markup=main_menu(),
    )
    logger.info("Enqueued task_id=%s for user_id=%s conv=%s", task_id, db_user.id, conv_id)


@router.callback_query(F.data == "cancel")
async def cancel_question(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    await callback.message.edit_reply_markup(reply_markup=None)  # type: ignore[union-attr]
    await callback.answer("لغو شد.")
    await callback.message.answer("❌ لغو شد.", reply_markup=main_menu())  # type: ignore[union-attr]
