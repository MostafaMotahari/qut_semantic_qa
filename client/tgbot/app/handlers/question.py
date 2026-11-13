"""
Question flow handler — receives the user's question and enqueues the QA task.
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
from app.repositories.query_log_repo import QueryLogRepository
from app.states.question import QuestionFlow
from app.tasks.qa_tasks import process_question

logger = logging.getLogger(__name__)
router = Router(name="question")


@router.message(F.text == "🔍 Ask a question")
@router.message(Command("ask"))
async def ask_start(message: Message, state: FSMContext) -> None:
    await state.set_state(QuestionFlow.waiting_for_question)
    await message.answer(
        "✏️ Type your question:",
        reply_markup=cancel(),
    )


@router.message(QuestionFlow.waiting_for_question, F.text)
async def receive_question(message: Message, state: FSMContext, db_user: TgBotUser) -> None:
    question = message.text.strip()
    await state.clear()

    task_id = str(uuid.uuid4())

    # Persist to DB before enqueuing so the record always exists when the
    # worker tries to update it.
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
    )

    await message.answer(
        "🔍 Got it! I'm searching the archive — I'll reply shortly…",
        reply_markup=main_menu(),
    )
    logger.info("Enqueued task_id=%s for user_id=%s", task_id, db_user.id)


@router.callback_query(F.data == "cancel")
async def cancel_question(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    await callback.message.edit_reply_markup(reply_markup=None)  # type: ignore[union-attr]
    await callback.answer("Cancelled.")
    await callback.message.answer("❌ Cancelled.", reply_markup=main_menu())  # type: ignore[union-attr]
