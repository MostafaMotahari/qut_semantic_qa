"""
Unit tests for Jalali date conversion (display-only, non-DB) and Telegram TG-13
Rich Message rendering (`sendRichMessage` / `InputRichMessage` / buttons).

Run with:
    .venv/bin/python -m unittest client/tgbot/tests/test_telegram_rich_and_jalali.py -v
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("BOT_TOKEN", "123456:test-token")

TGBOT_DIR = Path(__file__).resolve().parents[1]
if str(TGBOT_DIR) not in sys.path:
    sys.path.insert(0, str(TGBOT_DIR))

from aiogram.types import InputRichMessage

from app.services.rag.claim_executor import (
    DiscoveredCandidateSummary,
    ExecutedClaim,
    ExecutionResult,
    SourceMessageQuote,
    SubQueryExecutionResult,
    _format_date,
)
from app.services.rag.context_builder import format_claim_context
from app.services.rag.engine import serialize_execution
from app.services.rag.jalali import (
    format_jalali_date,
    format_jalali_pretty,
    gregorian_to_jalali,
)
from app.services.rag.planner_schemas import QueryPlan
from app.services.telegram_rich import (
    MAX_COPY_TEXT_CHARS,
    MAX_RICH_CHARS,
    build_pipeline_rich_message,
    build_simple_rich_message,
    markdown_to_rich_html,
)
from app.tasks.qa_tasks import _send_rich_safe


class TestJalaliConversion(unittest.TestCase):
    def test_known_gregorian_to_jalali_dates(self) -> None:
        self.assertEqual(gregorian_to_jalali(2026, 2, 10), (1404, 11, 21))
        self.assertEqual(gregorian_to_jalali(2026, 3, 20), (1404, 12, 29))
        self.assertEqual(gregorian_to_jalali(2026, 3, 21), (1405, 1, 1))
        self.assertEqual(gregorian_to_jalali(2025, 3, 20), (1403, 12, 30))
        self.assertEqual(gregorian_to_jalali(2026, 12, 17), (1405, 9, 26))

    def test_tehran_timezone_crossover_and_idempotency(self) -> None:
        # 21:00 UTC on 2026-03-20 is 00:30 on 2026-03-21 in Tehran -> 1405/01/01
        utc_dt = datetime(2026, 3, 20, 21, 0, tzinfo=timezone.utc)
        self.assertEqual(format_jalali_date(utc_dt), "1405/01/01")
        self.assertEqual(format_jalali_date(date(2026, 2, 10)), "1404/11/21")
        self.assertEqual(format_jalali_date("2026-02-10"), "1404/11/21")
        # Already-Jalali inputs must stay unchanged
        self.assertEqual(format_jalali_date("1404/11/21"), "1404/11/21")
        self.assertEqual(format_jalali_date("۱۴۰۴/۱۱/۲۱"), "1404/11/21")
        self.assertEqual(format_jalali_date(None), "-")
        self.assertEqual(format_jalali_pretty("2026-02-10"), "۲۱ بهمن ۱۴۰۴")

    def test_context_and_serialization_emit_jalali_dates(self) -> None:
        claim = ExecutedClaim(
            claim_id=1,
            conversation_id=10,
            claim_text="تدریس عالی و منظم است.",
            claim_type="experience",
            sentiment="positive",
            evidence_basis=None,
            entity_confidence=0.95,
            topic_confidence=0.9,
            vector_similarity=0.88,
            lexical_score=0.7,
            recency_score=0.9,
            reaction_score=0.5,
            final_score=0.9,
            cooccurrence_rung=1,
            latest_date=datetime(2026, 2, 10, 12, 0, tzinfo=timezone.utc),
            net_reactions=3,
            matched_topics=["teaching_quality"],
            source_quotes=[
                SourceMessageQuote(
                    message_id=99,
                    date_str=_format_date(datetime(2026, 2, 10, 12, 0, tzinfo=timezone.utc)),
                    sender_name="سارا",
                    text="خیلی باحوصله درس میدن",
                )
            ],
        )
        exec_res = ExecutionResult(
            subquery_results=[
                SubQueryExecutionResult(
                    sub_query_id="sq_1",
                    label="بررسی استاد",
                    mode="discovery",
                    discovered_candidates=[
                        DiscoveredCandidateSummary(
                            entity_id=5,
                            canonical_name="استاد رضایی",
                            entity_type="professor",
                            description=None,
                            total_claims=4,
                            pos_count=3,
                            neg_count=0,
                            neu_count=1,
                            mix_count=0,
                            latest_date_str=_format_date(date(2026, 2, 10)),
                            bayesian_score=0.85,
                            claims=[claim],
                        )
                    ],
                )
            ],
            total_claims_kept=1,
        )
        plan = QueryPlan(mode="entity_discovery", rewritten_query="ریاضی یک با کی بردارم؟")
        ctx = format_claim_context(plan, exec_res)
        self.assertIn("1404/11/21", ctx)
        self.assertNotIn("2026-02-10", ctx)

        serialized = serialize_execution(exec_res)
        ser_claim = serialized["subquery_results"][0]["discovered_candidates"][0]["claims"][0]
        self.assertEqual(ser_claim["latest_date"], "1404/11/21")
        self.assertEqual(ser_claim["source_quotes"][0]["date"], "1404/11/21")


class TestTelegramRichFormatting(unittest.TestCase):
    def test_markdown_to_rich_html_elements(self) -> None:
        md = (
            "سلام بچه‌ها!\n\n"
            "### نقاط قوت\n"
            "- ==تدریس بسیار روان== و قابل فهم\n"
            "- نمره‌دهی **منصفانه** و *دقیق*\n\n"
            "*زهرا (1404/11/21):*\n"
            "> با رضایی بردار، خیلی عالی و باحوصله درس میده <script>alert(1)</script>\n\n"
            "| معیار | امتیاز |\n"
            "|:------|------:|\n"
            "| تدریس | عالی |\n\n"
            "📌 **جمع‌بندی:**\n"
            "برای ریاضی یک گزینه اول استاد رضایی است."
        )
        rich = markdown_to_rich_html(md)
        self.assertIn("<h3>نقاط قوت</h3>", rich)
        self.assertIn("<ul><li><mark>تدریس بسیار روان</mark> و قابل فهم</li>", rich)
        self.assertIn("<b>منصفانه</b>", rich)
        self.assertIn("<b>دقیق</b>", rich)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rich)
        self.assertNotIn("<script>", rich)
        self.assertIn("<cite>👤 زهرا (1404/11/21)</cite>", rich)
        self.assertIn("<table bordered striped compact>", rich)
        self.assertIn("<h3>📌 جمع‌بندی</h3>", rich)
        self.assertIn("<aside>برای ریاضی یک گزینه اول استاد رضایی است.</aside>", rich)

    def test_build_pipeline_rich_message_with_table_quotes_and_buttons(self) -> None:
        result = {
            "total_claims_kept": 4,
            "fallback_count": 0,
            "total_elapsed_ms": 1450.0,
            "plan": {"unmatched_entity_mentions": ["استاد ناشناس"]},
            "resolved_entities": [
                {"entity_id": 10, "canonical_name": "استاد رضایی", "entity_type": "professor"},
                {"entity_id": 11, "canonical_name": "استاد کریمی", "entity_type": "professor"},
            ],
            "step3_execution": {
                "subquery_results": [
                    {
                        "sub_query_id": "sq_1",
                        "label": "انتخاب استاد ریاضی یک",
                        "mode": "discovery",
                        "warnings": ["تعداد نظرات برای یک کاندیدا محدود است."],
                        "claims": [],
                        "discovered_candidates": [
                            {
                                "entity_id": 10,
                                "canonical_name": "استاد رضایی",
                                "total_claims": 10,
                                "pos_count": 8,
                                "neg_count": 1,
                                "mix_count": 1,
                                "latest_date": "1404/11/21",
                                "claims": [
                                    {
                                        "source_quotes": [
                                            {
                                                "message_id": 501,
                                                "date": "1404/11/21",
                                                "sender_name": "زهرا",
                                                "text": "با رضایی بردار، خیلی عالی و باحوصله درس میده",
                                                "like_reactions": 4,
                                                "dislike_reactions": 0,
                                                "heart_reactions": 1,
                                            }
                                        ]
                                    }
                                ],
                            },
                            {
                                "entity_id": 11,
                                "canonical_name": "استاد کریمی",
                                "total_claims": 6,
                                "pos_count": 4,
                                "neg_count": 1,
                                "mix_count": 1,
                                "latest_date": "2026-03-21",
                                "claims": [],
                            },
                        ],
                    }
                ]
            },
        }
        answer = "بر اساس نظرات دانشجویان هر دو استاد خوب هستند.\n\n📌 **جمع‌بندی:** استاد رضایی پیشنهاد می‌شود."
        msg = build_pipeline_rich_message(answer, result, action_token="tok12345")

        self.assertIsInstance(msg, InputRichMessage)
        self.assertTrue(msg.is_rtl)
        self.assertIsNotNone(msg.html)
        html_out = msg.html or ""

        self.assertLessEqual(len(html_out), MAX_RICH_CHARS)
        self.assertIn("<table bordered striped compact>", html_out)
        self.assertIn("۱۴۰۴/۱۱/۲۱", html_out)
        self.assertIn("۱۴۰۵/۰۱/۰۱", html_out)
        self.assertNotIn("2026-03-21", html_out)
        self.assertIn("<details><summary>📚 نقل‌قول‌های مستند دانشجویان", html_out)
        self.assertIn("۲۱ بهمن ۱۴۰۴ (۱۴۰۴/۱۱/۲۱)", html_out)
        self.assertIn("<blockquote expandable>", html_out)
        self.assertIn("<details><summary>⚠️ نکات پوشش و دقت داده‌ها</summary>", html_out)
        self.assertIn("<footer>", html_out)
        self.assertIn("<tg-button-row", html_out)
        self.assertIn('data="rf:tok12345:c:0"', html_out)
        self.assertIn('type="copy_text"', html_out)
        self.assertIn('data="rf:tok12345:ask"', html_out)
        self.assertIn('data="rf:tok12345:new"', html_out)

        # Ensure copy_text stays within Telegram's 1..256 char limit and has no style="link"
        copy_m = re.search(r'<tg-button([^>]*)type="copy_text"([^>]*)>', html_out)
        self.assertIsNotNone(copy_m)
        copy_attrs = (copy_m.group(1) + copy_m.group(2)) if copy_m else ""
        self.assertNotIn('style="link"', copy_attrs)
        text_m = re.search(r'text="([^"]*)"', copy_attrs)
        self.assertIsNotNone(text_m)
        self.assertLessEqual(len(text_m.group(1)), MAX_COPY_TEXT_CHARS)

    def test_build_simple_rich_message(self) -> None:
        msg = build_simple_rich_message("سلام! 👋 چطور می‌تونم کمکت کنم؟", action_token="abc")
        self.assertTrue(msg.is_rtl)
        self.assertIn("سلام!", msg.html or "")
        self.assertIn('data="rf:abc:ask"', msg.html or "")


class TestRichSendFallback(unittest.IsolatedAsyncioTestCase):
    async def test_send_rich_safe_uses_send_rich_message_and_falls_back(self) -> None:
        bot = MagicMock()
        sentinel = MagicMock()
        sentinel.message_id = 777
        bot.send_rich_message = AsyncMock(return_value=sentinel)
        bot.send_message = AsyncMock()

        rich_msg = InputRichMessage(html="<p>تست</p>", is_rtl=True)
        sent, chunks = await _send_rich_safe(bot, 12345, rich_msg, "تست")
        self.assertIs(sent, sentinel)
        self.assertEqual(chunks, 1)
        bot.send_rich_message.assert_awaited_once_with(12345, rich_message=rich_msg)
        bot.send_message.assert_not_called()

        # Now simulate send_rich_message failure -> graceful fallback to send_message
        bot2 = MagicMock()
        fallback_msg = MagicMock()
        fallback_msg.message_id = 888
        bot2.send_rich_message = AsyncMock(side_effect=RuntimeError("API rejected rich html"))
        bot2.send_message = AsyncMock(return_value=fallback_msg)

        sent2, chunks2 = await _send_rich_safe(bot2, 12345, rich_msg, "متن جایگزین")
        self.assertIs(sent2, fallback_msg)
        self.assertEqual(chunks2, 1)
        bot2.send_message.assert_awaited()


class TestResultActionCallbacks(unittest.IsolatedAsyncioTestCase):
    async def test_candidate_followup_callback_enqueues_selected_entity(self) -> None:
        from app.handlers.question import handle_result_action_callback

        callback = MagicMock()
        callback.data = "rf:tok99:c:0"
        callback.answer = AsyncMock()
        callback.message = MagicMock()
        callback.message.chat.id = 4242
        callback.message.answer = AsyncMock()

        state = MagicMock()
        state.set_state = AsyncMock()
        state.clear = AsyncMock()

        db_user = MagicMock()
        db_user.id = 7

        fake_redis = MagicMock()
        fake_redis.get = AsyncMock(
            return_value=json.dumps(
                {
                    "chat_id": 4242,
                    "conversation_id": "00000000-0000-0000-0000-000000000001",
                    "candidates": [
                        {"entity_id": 10, "canonical_name": "استاد رضایی", "entity_type": "professor"}
                    ],
                },
                ensure_ascii=False,
            )
        )
        fake_redis.aclose = AsyncMock()

        kicker_mock = MagicMock()
        kicker_mock.with_task_id.return_value = kicker_mock
        kicker_mock.kiq = AsyncMock()

        with (
            patch("app.handlers.question.Redis.from_url", return_value=fake_redis),
            patch("app.handlers.question._ensure_active_conversation", AsyncMock(return_value="conv-uuid")),
            patch("app.handlers.question.ConversationRepository.add_message", AsyncMock()),
            patch("app.handlers.question.QueryLogRepository.create", AsyncMock()),
            patch("app.handlers.question.process_question.kicker", return_value=kicker_mock),
        ):
            await handle_result_action_callback(callback, state, db_user)

        kicker_mock.kiq.assert_awaited_once()
        call_kwargs = kicker_mock.kiq.await_args.kwargs
        self.assertEqual(call_kwargs["selected_entity_ids"], [10])
        self.assertIn("استاد رضایی", call_kwargs["question"])
        callback.answer.assert_awaited()
        callback.message.answer.assert_awaited()
