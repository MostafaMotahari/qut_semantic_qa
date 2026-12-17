"""
Question flow handler — receives the user's question, persists it in the
active Conversation, handles interactive disambiguation callbacks, and enqueues QA tasks.
"""

from __future__ import annotations

import html
import json
import logging
import uuid

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from redis.asyncio import Redis

from app.core.config import settings
from app.keyboards.main import cancel, clarification_keyboard, main_menu
from app.messages import ASK_PROMPT, EXPIRED_CHOICE, INVALID_CHOICE, NEW_CHAT
from app.models.conversation import MessageRole
from app.models.user import TgBotUser
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.query_log_repo import QueryLogRepository
from app.services.rag import quick_intake_precheck
from app.states.question import QuestionFlow
from app.tasks.qa_tasks import (
    CLARIFY_KEY_PREFIX,
    CLARIFY_TTL_SECONDS,
    RESULT_ACTION_PREFIX,
    process_question,
)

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
        ASK_PROMPT,
        reply_markup=cancel(),
    )


@router.message(QuestionFlow.waiting_for_question, F.text)
@router.message(F.text & ~F.text.startswith("/") & ~F.text.in_({"🔍 پرسیدن سؤال", "🆕 گفتگوی جدید", "ℹ️ راهنما"}))
async def receive_question(message: Message, state: FSMContext, db_user: TgBotUser) -> None:
    question = message.text.strip()
    was_waiting = (await state.get_state()) == QuestionFlow.waiting_for_question
    await state.clear()

    task_id = str(uuid.uuid4())
    conv_id = await _ensure_active_conversation(db_user)

    await ConversationRepository.add_message(
        conv_id,
        role=MessageRole.USER,
        content=question,
    )

    await QueryLogRepository.create(
        user=db_user,
        question=question,
        task_id=task_id,
    )

    await process_question.kicker().with_task_id(task_id).kiq(
        chat_id=message.chat.id,
        question=question,
        task_id=task_id,
        conversation_id=str(conv_id),
    )

    fast_intake = quick_intake_precheck(question) if settings.enable_intake_gate else None
    if fast_intake is not None and not fast_intake.requires_pipeline:
        try:
            await message.bot.send_chat_action(message.chat.id, "typing")
        except Exception:
            pass
        if was_waiting:
            await message.answer(
                "متوجه شدم! الان جواب می‌دم…",
                reply_markup=main_menu(),
            )
    else:
        await message.answer(
            "🔍 متوجه شدم! در حال بررسی پیام شما هستم — به‌زودی جواب می‌دم…",
            reply_markup=main_menu(),
        )
    logger.info("Enqueued task_id=%s for user_id=%s conv=%s", task_id, db_user.id, conv_id)


@router.callback_query(F.data.startswith("cl:"))
async def resolve_clarification_callback(callback: CallbackQuery) -> None:
    """Handle user taps on interactive homonym disambiguation inline buttons."""
    parts = (callback.data or "").split(":", 2)
    if len(parts) != 3:
        await callback.answer(INVALID_CHOICE, show_alert=True)
        return
    _, token, choice = parts
    redis_key = f"{CLARIFY_KEY_PREFIX}{token}"

    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        raw = await redis.get(redis_key)
        if not raw:
            await callback.answer(EXPIRED_CHOICE, show_alert=True)
            if callback.message:
                await callback.message.edit_reply_markup(reply_markup=None)
            return

        payload = json.loads(raw)
        groups: list[dict] = payload.get("ambiguous_groups") or []
        choices: list[list[int]] = payload.get("choices") or []

        if choice == "cancel":
            await redis.delete(redis_key)
            await QueryLogRepository.mark_done(payload["task_id"])
            await callback.answer()
            if callback.message:
                await callback.message.edit_text("جست‌وجو رو متوقف کردم. هر وقت خواستی، یه سؤال تازه بفرست.")
            return

        if not groups:
            await redis.delete(redis_key)
            await callback.answer("انتخابت قبلاً ثبت شده.")
            return

        current_group = groups.pop(0)
        candidates = current_group.get("candidates") or []

        if choice == "all":
            picked_ids = [int(c["entity_id"]) for c in candidates if c.get("entity_id") is not None]
            picked_label = "همهٔ گزینه‌ها"
        else:
            try:
                idx = int(choice)
                picked = candidates[idx]
            except (ValueError, IndexError):
                await callback.answer(INVALID_CHOICE, show_alert=True)
                return
            picked_ids = [int(picked["entity_id"])]
            picked_label = str(picked.get("canonical_name") or "گزینه انتخابی")

        choices.append(picked_ids)
        payload["ambiguous_groups"] = groups
        payload["choices"] = choices

        if groups:
            # Another ambiguous mention remains in the same query -> ask the next one
            await redis.set(redis_key, json.dumps(payload, ensure_ascii=False), ex=CLARIFY_TTL_SECONDS)
            next_group = groups[0]
            next_mention = next_group.get("mention") or "این نام"
            await callback.answer()
            if callback.message:
                await callback.message.edit_text(
                    f"انتخابت رو ثبت کردم («<b>{html.escape(picked_label)}</b>»).\n\n"
                    f"برای «<b>{html.escape(str(next_mention))}</b>» هم چند گزینه پیدا کردم. منظورت کدومه؟",
                    parse_mode="HTML",
                    reply_markup=clarification_keyboard(token, next_group),
                )
            return

        await redis.delete(redis_key)
    finally:
        await redis.aclose()

    await callback.answer()
    if callback.message:
        await callback.message.edit_text(
            f"دارم پیام‌های مربوط به «<b>{html.escape(picked_label)}</b>» رو می‌خونم…",
            parse_mode="HTML",
        )

    await process_question.kiq(
        chat_id=int(payload["chat_id"]),
        question=str(payload["question"]),
        task_id=str(payload["task_id"]),
        conversation_id=str(payload["conversation_id"]),
        override_plan_json=json.dumps(payload["plan"], ensure_ascii=False),
        clarification_choices=choices,
    )


@router.callback_query(F.data.startswith("rf:"))
async def handle_result_action_callback(
    callback: CallbackQuery,
    state: FSMContext,
    db_user: TgBotUser,
) -> None:
    """Handle taps on TG-13 in-message action buttons inside pipeline result messages."""
    parts = (callback.data or "").split(":", 3)
    if len(parts) < 3:
        await callback.answer(INVALID_CHOICE, show_alert=True)
        return

    token = parts[1]
    action = parts[2]

    if action == "ask":
        await state.set_state(QuestionFlow.waiting_for_question)
        await callback.answer()
        if callback.message:
            await callback.message.answer(
                ASK_PROMPT,
                reply_markup=cancel(),
            )
        return

    if action == "new":
        await state.clear()
        await ConversationRepository.create(user=db_user, title="گفتگوی جدید")
        await callback.answer()
        if callback.message:
            await callback.message.answer(
                NEW_CHAT,
                reply_markup=main_menu(),
            )
        return

    if action == "c" and len(parts) == 4:
        redis = Redis.from_url(settings.redis_url, decode_responses=True)
        try:
            raw = await redis.get(f"{RESULT_ACTION_PREFIX}{token}")
        finally:
            await redis.aclose()

        if not raw:
            await callback.answer(EXPIRED_CHOICE, show_alert=True)
            return

        payload = json.loads(raw)
        candidates: list[dict] = payload.get("candidates") or []
        try:
            idx = int(parts[3])
            cand = candidates[idx]
        except (ValueError, IndexError):
            await callback.answer(INVALID_CHOICE, show_alert=True)
            return

        name = str(cand.get("canonical_name") or "").strip()
        entity_id = cand.get("entity_id")
        if not name or entity_id is None:
            await callback.answer(INVALID_CHOICE, show_alert=True)
            return

        followup_q = f"بچه‌ها دربارهٔ «{name}» چه نکات مثبت و منفی گفتن؟ چند نمونه از حرف‌هاشون رو هم بیار."
        task_id = str(uuid.uuid4())
        conv_id = await _ensure_active_conversation(db_user)

        await ConversationRepository.add_message(
            conv_id,
            role=MessageRole.USER,
            content=followup_q,
        )
        await QueryLogRepository.create(
            user=db_user,
            question=followup_q,
            task_id=task_id,
        )

        chat_id = callback.message.chat.id if callback.message else int(payload["chat_id"])
        await process_question.kicker().with_task_id(task_id).kiq(
            chat_id=chat_id,
            question=followup_q,
            task_id=task_id,
            conversation_id=str(conv_id),
            selected_entity_ids=[int(entity_id)],
        )

        await callback.answer()
        if callback.message:
            await callback.message.answer(
                f"دارم دنبال تجربه‌های بیشتری دربارهٔ «<b>{html.escape(name)}</b>» می‌گردم…",
                parse_mode="HTML",
            )
        return

    await callback.answer(INVALID_CHOICE, show_alert=True)


@router.callback_query(F.data == "cancel")
async def cancel_question(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    await callback.message.edit_reply_markup(reply_markup=None)  # type: ignore[union-attr]
    await callback.answer()
    await callback.message.answer("باشه. هر وقت آماده بودی، سؤالت رو همین‌جا بنویس.", reply_markup=main_menu())  # type: ignore[union-attr]
