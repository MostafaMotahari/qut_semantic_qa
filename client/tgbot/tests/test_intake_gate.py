"""
Unit and bypass integration tests for Stage 0B Pre-Pipeline Intake Gate.

Run with:
    .venv/bin/python -m unittest client/tgbot/tests/test_intake_gate.py -v
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("BOT_TOKEN", "123456:test-token")

TGBOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
for p in (str(TGBOT_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.services import qa_pipeline  # noqa: E402
from app.services.rag.flow_tracer import PipelineTracer  # noqa: E402
from app.services.rag.intake_gate import (  # noqa: E402
    classify_message_intake,
    quick_intake_precheck,
)
from app.services.rag.planner_schemas import PipelineConfig  # noqa: E402
from pipeline import workflow as backend_workflow  # noqa: E402


class _FakeHttpResponse:
    def __init__(self, status: int, body: dict | str) -> None:
        self.status = status
        self._raw = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)

    async def __aenter__(self) -> _FakeHttpResponse:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False

    async def text(self) -> str:
        return self._raw

    async def json(self) -> dict:
        return json.loads(self._raw)


class _ScriptedSession:
    """Minimal scripted aiohttp.ClientSession replacement capturing outbound POST requests."""

    def __init__(self, responder) -> None:
        self.responder = responder
        self.calls: list[dict] = []

    async def __aenter__(self) -> _ScriptedSession:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False

    def post(self, url: str, *, json: dict, headers: dict, timeout=None):  # type: ignore[override]
        self.calls.append({"url": url, "json": json, "headers": headers})
        return self.responder(url, json, headers, len(self.calls))


class TestQuickIntakePrecheck(unittest.TestCase):
    def test_catches_pure_greetings_and_thanks(self) -> None:
        for text in ("سلام", "خسته نباشید", "مرسی ممنون", "Hello", "ok thanks"):
            dec = quick_intake_precheck(text)
            self.assertIsNotNone(dec, f"Expected fast match for {text!r}")
            assert dec is not None
            self.assertEqual(dec.intent, "greeting")
            self.assertFalse(dec.requires_pipeline)
            self.assertEqual(dec.source, "fast_regex")

    def test_catches_gibberish_empty_and_promo_url_spam(self) -> None:
        for text in ("", "   ", "???", "aaaaa", "کککککک", "عضو شو https://t.me/promo_ads"):
            dec = quick_intake_precheck(text)
            self.assertIsNotNone(dec, f"Expected spam fast match for {text!r}")
            assert dec is not None
            self.assertEqual(dec.intent, "spam")
            self.assertFalse(dec.requires_pipeline)

    def test_never_swallows_mixed_greeting_or_academic_link(self) -> None:
        self.assertIsNone(quick_intake_precheck("سلام دکتر فرنام چطوره؟"))
        self.assertIsNone(quick_intake_precheck("لینک گروه درس استاد https://t.me/qut_course"))
        self.assertIsNone(quick_intake_precheck("پایتخت فرانسه کجاست؟"))
        self.assertIsNone(quick_intake_precheck("امتحانش سخته؟"))


class TestClassifyMessageIntake(unittest.IsolatedAsyncioTestCase):
    async def test_chat_llm_classifies_unrelated_with_schema_400_retry(self) -> None:
        def responder(url, payload, headers, idx):
            if idx == 1:
                return _FakeHttpResponse(400, "json_schema not supported")
            return _FakeHttpResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "intent": "unrelated",
                                        "confidence": 0.94,
                                        "reason": "General geography trivia",
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        session = _ScriptedSession(responder)
        cfg = PipelineConfig(
            planner_url="http://llm-proxy:8000/v1/chat/completions",
            planner_model="gemini-2.5-flash",
            intake_gate_mode="chat",
        )
        dec = await classify_message_intake(session, "پایتخت فرانسه کجاست؟", cfg)  # type: ignore[arg-type]

        self.assertEqual(len(session.calls), 2)
        self.assertEqual(session.calls[0]["json"]["response_format"]["type"], "json_schema")
        self.assertEqual(session.calls[1]["json"]["response_format"]["type"], "json_object")
        self.assertEqual(dec.intent, "unrelated")
        self.assertFalse(dec.requires_pipeline)
        self.assertEqual(dec.source, "intake_llm")
        self.assertAlmostEqual(dec.confidence, 0.94, places=2)

    async def test_decider_systemone_and_gemini_decision_1_with_history(self) -> None:
        # 1) SystemOne /v1/systemone -> unrelated
        def sysone_resp(url, payload, headers, idx):
            return _FakeHttpResponse(
                200,
                {
                    "answers": {
                        "message_intent": {
                            "choice": "unrelated",
                            "probabilities": {"unrelated": 0.91, "needs_rag": 0.09},
                            "reason": "Cooking recipe request",
                        }
                    }
                },
            )

        s1 = _ScriptedSession(sysone_resp)
        cfg_sys = PipelineConfig(
            decider_url="http://llm-proxy:8000/v1/systemone",
            decider_model="jev",
            intake_gate_mode="decider",
        )
        dec1 = await classify_message_intake(s1, "طرز تهیه قورمه سبزی", cfg_sys)  # type: ignore[arg-type]
        self.assertEqual(s1.calls[0]["url"], "http://llm-proxy:8000/v1/systemone")
        self.assertIn("state", s1.calls[0]["json"])
        self.assertEqual(dec1.intent, "unrelated")
        self.assertFalse(dec1.requires_pipeline)
        self.assertEqual(dec1.source, "intake_decider")

        # 2) gemini-decision-1 /v1beta/decisions -> history-aware follow-up stays needs_rag
        def gdec_resp(url, payload, headers, idx):
            return _FakeHttpResponse(
                200,
                {
                    "answers": {
                        "message_intent": {
                            "choice": "needs_rag",
                            "confidence": 0.96,
                            "reason": "Follow-up about previously discussed professor",
                        }
                    }
                },
            )

        s2 = _ScriptedSession(gdec_resp)
        cfg_dec = PipelineConfig(
            intake_gate_mode="auto",
            intake_gate_url="http://llm-proxy:8000/v1beta/decisions",
            intake_gate_model="gemini-decision-1",
        )
        history = [
            {"role": "user", "text": "دکتر فرنام چطوره؟"},
            {
                "role": "assistant",
                "text": "بچه‌ها از تدریسشون راضی بودن.",
                "resolved_entities": [{"canonical_name": "دکتر فرنام"}],
            },
        ]
        dec2 = await classify_message_intake(
            s2,  # type: ignore[arg-type]
            "امتحانش سخته؟",
            cfg_dec,
            conversation_history=history,
        )
        self.assertEqual(s2.calls[0]["url"], "http://llm-proxy:8000/v1beta/decisions")
        self.assertIn("input", s2.calls[0]["json"])
        self.assertIn("دکتر فرنام", s2.calls[0]["json"]["input"])
        self.assertEqual(dec2.intent, "needs_rag")
        self.assertTrue(dec2.requires_pipeline)

    async def test_low_confidence_and_http_error_fail_open_to_needs_rag(self) -> None:
        # Low confidence (< 0.70) must fail open to RAG
        s_low = _ScriptedSession(
            lambda u, p, h, i: _FakeHttpResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "intent": "unrelated",
                                        "confidence": 0.52,
                                        "reason": "Ambiguous short phrase",
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        )
        cfg = PipelineConfig(intake_gate_mode="chat")
        dec_low = await classify_message_intake(s_low, "یه سوال داشتم", cfg)  # type: ignore[arg-type]
        self.assertEqual(dec_low.intent, "needs_rag")
        self.assertTrue(dec_low.requires_pipeline)
        self.assertEqual(dec_low.source, "intake_llm_low_conf_fail_open")

        # HTTP 500 error must fail open to RAG
        s_err = _ScriptedSession(lambda u, p, h, i: _FakeHttpResponse(500, "upstream down"))
        dec_err = await classify_message_intake(s_err, "یه سوال داشتم", cfg)  # type: ignore[arg-type]
        self.assertEqual(dec_err.intent, "needs_rag")
        self.assertTrue(dec_err.requires_pipeline)
        self.assertEqual(dec_err.source, "fail_open")
        self.assertIsNotNone(dec_err.error)

        # Disabled config skips external call entirely
        cfg_off = PipelineConfig(enable_intake_gate=False)
        dec_off = await classify_message_intake(s_err, "سلام", cfg_off)  # type: ignore[arg-type]
        self.assertTrue(dec_off.requires_pipeline)
        self.assertEqual(dec_off.source, "disabled")


class TestPipelineBypassIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_run_qa_pipeline_greeting_and_unrelated_skip_rag_completely(self) -> None:
        # Test A: Pure greeting skips classifier HTTP call AND RAG, invokes Chat LLM directly
        def responder_a(url, payload, headers, idx):
            return _FakeHttpResponse(
                200,
                {
                    "model": "gemini-2.5-flash",
                    "choices": [{"message": {"content": "سلام! در خدمتتون هستم، دربارهٔ دانشگاه صنعتی قم بپرس."}}],
                },
            )

        session_a = _ScriptedSession(responder_a)
        tracer_a = PipelineTracer()
        with (
            patch("app.services.qa_pipeline.aiohttp.ClientSession", return_value=session_a),
            patch("app.services.qa_pipeline.run_claim_rag") as mock_rag,
            patch("app.services.qa_pipeline.Tortoise.get_connection") as mock_conn,
            patch("app.services.qa_pipeline.get_catalog_index") as mock_cat,
        ):
            res = await qa_pipeline.run_qa_pipeline("سلام", tracer=tracer_a)

        mock_rag.assert_not_called()
        mock_conn.assert_not_called()
        mock_cat.assert_not_called()
        self.assertTrue(res["success"])
        self.assertTrue(res["intake_bypassed"])
        self.assertTrue(res["is_out_of_scope"])
        self.assertEqual(res["intake_decision"]["intent"], "greeting")
        self.assertEqual(res["intake_decision"]["source"], "fast_regex")
        self.assertEqual(res["answer"], "سلام! در خدمتتون هستم، دربارهٔ دانشگاه صنعتی قم بپرس.")
        self.assertEqual(len(session_a.calls), 1)  # ONLY direct chat reply called
        steps_a = [s["step"] for s in tracer_a.to_result_payload()["steps"]]
        self.assertEqual(steps_a, ["0b_intake_gate", "5_direct_llm_answer"])
        self.assertEqual(tracer_a.mode_label, "direct_llm (greeting)")

        # Test B: Unrelated question -> 1st call Intake LLM (`unrelated`), 2nd call Direct Chat LLM
        def responder_b(url, payload, headers, idx):
            if idx == 1:
                return _FakeHttpResponse(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "intent": "unrelated",
                                            "confidence": 0.97,
                                            "reason": "Capital city trivia",
                                        }
                                    )
                                }
                            }
                        ]
                    },
                )
            return _FakeHttpResponse(
                200,
                {
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": "پایتخت فرانسه شهر پاریس است."}}],
                },
            )

        session_b = _ScriptedSession(responder_b)
        tracer_b = PipelineTracer()
        with (
            patch("app.services.qa_pipeline.aiohttp.ClientSession", return_value=session_b),
            patch("app.services.qa_pipeline.run_claim_rag") as mock_rag,
            patch("app.services.qa_pipeline.Tortoise.get_connection") as mock_conn,
        ):
            res_b = await qa_pipeline.run_qa_pipeline("پایتخت فرانسه کجاست؟", tracer=tracer_b)

        mock_rag.assert_not_called()
        mock_conn.assert_not_called()
        self.assertTrue(res_b["intake_bypassed"])
        self.assertEqual(res_b["plan"]["intent"], "unrelated")
        self.assertEqual(res_b["answer"], "پایتخت فرانسه شهر پاریس است.")
        self.assertEqual(tracer_b.mode_label, "direct_llm (unrelated)")

    async def test_run_qa_pipeline_direct_llm_failure_falls_back_gracefully(self) -> None:
        session_err = _ScriptedSession(lambda u, p, h, i: _FakeHttpResponse(503, "chat offline"))
        tracer = PipelineTracer()
        with (
            patch("app.services.qa_pipeline.aiohttp.ClientSession", return_value=session_err),
            patch("app.services.qa_pipeline.run_claim_rag") as mock_rag,
        ):
            res = await qa_pipeline.run_qa_pipeline("سلام", tracer=tracer)

        mock_rag.assert_not_called()
        self.assertTrue(res["success"])
        self.assertTrue(res["intake_bypassed"])
        self.assertIsNotNone(res["generation_error"])
        self.assertIn("سلام", res["answer"])

    async def test_clarification_resume_skips_intake_and_runs_rag(self) -> None:
        session = _ScriptedSession(lambda u, p, h, i: _FakeHttpResponse(500, "unused"))
        tracer = PipelineTracer()
        fake_rag_out = {
            "success": True,
            "is_out_of_scope": False,
            "needs_clarification": False,
            "ambiguous_groups": [],
            "resolved_entities": [{"id": 10, "canonical_name": "دکتر فرنام"}],
            "total_claims_kept": 0,
            "fallback_count": 0,
            "context_text": "",
            "plan": {"mode": "direct_lookup", "planner_source": "user_resolved", "sub_queries": []},
        }
        with (
            patch("app.services.qa_pipeline.aiohttp.ClientSession", return_value=session),
            patch("app.services.qa_pipeline.Tortoise.get_connection", return_value=MagicMock()),
            patch("app.services.qa_pipeline.get_catalog_index", return_value=MagicMock()),
            patch("app.services.qa_pipeline.run_claim_rag", return_value=fake_rag_out) as mock_rag,
        ):
            res = await qa_pipeline.run_qa_pipeline(
                "فرنام چطوره؟",
                selected_entity_ids=[10],
                tracer=tracer,
            )

        mock_rag.assert_awaited_once()
        self.assertFalse(res["intake_bypassed"])
        steps = {s["step"]: s for s in tracer.to_result_payload()["steps"]}
        self.assertEqual(steps["0b_intake_gate"]["status"], "skipped")
        self.assertEqual(len(session.calls), 0)

    async def test_backend_workflow_bypasses_rag_and_db_on_non_rag(self) -> None:
        session = _ScriptedSession(
            lambda u, p, h, i: _FakeHttpResponse(
                200,
                {"model": "general", "choices": [{"message": {"content": "سلام عزیز! چطور می‌تونم کمکت کنم؟"}}]},
            )
        )
        with (
            patch("pipeline.workflow.aiohttp.ClientSession", return_value=session),
            patch("pipeline.workflow.run_claim_rag") as mock_rag,
            patch("pipeline.workflow.Tortoise.get_connection") as mock_conn,
        ):
            out = await backend_workflow.run_complete_workflow("سلام")

        mock_rag.assert_not_called()
        mock_conn.assert_not_called()
        self.assertTrue(out["success"])
        self.assertTrue(out["intake_bypassed"])
        self.assertEqual(out["intake_decision"]["intent"], "greeting")
        self.assertEqual(out["answer"], "سلام عزیز! چطور می‌تونم کمکت کنم؟")


if __name__ == "__main__":
    unittest.main()
