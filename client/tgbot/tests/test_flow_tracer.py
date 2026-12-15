"""
Unit and integration tests for TaskIQ Dashboard live flow tracing and bottleneck tracking.

Run with:
    .venv/bin/python -m unittest client/tgbot/tests/test_flow_tracer.py -v
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

import aiohttp
from taskiq import TaskiqMessage, TaskiqResult
import zapros

os.environ.setdefault("BOT_TOKEN", "123456:test-token")

TGBOT_DIR = Path(__file__).resolve().parents[1]
if str(TGBOT_DIR) not in sys.path:
    sys.path.insert(0, str(TGBOT_DIR))

from app.core.broker import PipelineDashboardMiddleware
from app.services.rag.catalog_linker import CatalogIndex
from app.services.rag.engine import run_claim_rag
from app.services.rag.flow_tracer import PipelineTracer
from app.services.rag.planner_schemas import PipelineConfig


def _minimal_catalog() -> CatalogIndex:
    catalog = CatalogIndex(ttl_sec=3600)
    entities = [
        {"id": 1, "canonical_name": "ریاضی یک", "entity_type": "course", "description": "ریاضی پایه", "claim_count": 15},
        {"id": 10, "canonical_name": "دکتر فیروزی", "entity_type": "professor", "description": "استاد برق", "claim_count": 20},
    ]
    topics = [
        {"id": 1, "name": "teaching_quality", "description": "کیفیت تدریس", "parent_id": None, "claim_count": 30},
        {"id": 5, "name": "grading_fairness", "description": "نمره‌دهی استاد", "parent_id": None, "claim_count": 25},
    ]
    catalog.load_from_records(entities, topics)
    return catalog


class _FakeZaprosResp:
    status = 200
    status_code = 200
    is_success = True
    is_error = False

    def raise_for_status(self) -> None:
        return None


class TestPipelineTracer(unittest.IsolatedAsyncioTestCase):
    async def test_step_lifecycle_bottleneck_and_payloads(self) -> None:
        emitted: list[dict] = []

        async def on_update(labels: dict) -> None:
            emitted.append(labels)

        tracer = PipelineTracer(on_update=on_update)
        tracer.mode_label = "direct_lookup"

        await tracer.start_step("1a_catalog_load", {"cache_hit": True})
        await asyncio.sleep(0.005)
        await tracer.end_step("1a_catalog_load", details={"entities": 2})

        await tracer.start_step("2_query_planner")
        await asyncio.sleep(0.025)
        await tracer.end_step("2_query_planner", details={"llm_called": True})

        await tracer.skip_step("3c_borderline_decider", "disabled")

        bottleneck = tracer.get_bottleneck()
        self.assertIsNotNone(bottleneck)
        assert bottleneck is not None
        self.assertEqual(bottleneck["step"], "2_query_planner")
        self.assertGreater(bottleneck["elapsed_ms"], 10.0)
        self.assertGreater(bottleneck["share_pct"], 50.0)
        self.assertEqual(bottleneck["details"], {"llm_called": True})

        # Ensure live updates were emitted on start, end, and skip
        self.assertEqual(len(emitted), 5)
        self.assertTrue(emitted[0]["current_step"].startswith("1a_catalog_load [running"))

        labels = tracer.to_dashboard_labels(final_status="completed")
        self.assertEqual(labels["current_step"], "completed")
        self.assertEqual(labels["mode"], "direct_lookup")
        self.assertIn("2_query_planner", labels["bottleneck"])
        self.assertEqual(len(labels["flow"]), 3)
        self.assertEqual(labels["flow"][0]["details"], {"cache_hit": True, "entities": 2})
        self.assertEqual(labels["flow"][2]["status"], "skipped")
        self.assertEqual(labels["flow"][2]["details"], {"skip_reason": "disabled"})

        payload = tracer.to_result_payload()
        self.assertEqual(payload["bottleneck"]["step"], "2_query_planner")
        self.assertEqual(
            set(payload["timing_waterfall_ms"].keys()),
            {"1a_catalog_load", "2_query_planner", "3c_borderline_decider"},
        )
        self.assertGreaterEqual(payload["total_elapsed_ms"], bottleneck["elapsed_ms"])
        self.assertLessEqual(sum(s["share_pct"] for s in payload["steps"]), 100.5)

    async def test_fail_active_or_step_and_resilient_callback(self) -> None:
        def exploding_callback(_labels: dict) -> None:
            raise RuntimeError("dashboard hiccup")

        tracer = PipelineTracer(on_update=exploding_callback)
        await tracer.start_step("3b_claim_graph_sql")
        await asyncio.sleep(0.005)
        await tracer.fail_active_or_step("db timeout", details={"sub_queries": 2})

        payload = tracer.to_result_payload()
        self.assertEqual(len(payload["steps"]), 1)
        self.assertEqual(payload["steps"][0]["status"], "failed")
        self.assertEqual(payload["steps"][0]["details"]["error"], "db timeout")
        self.assertEqual(payload["steps"][0]["details"]["sub_queries"], 2)


class TestPipelineDashboardMiddleware(unittest.IsolatedAsyncioTestCase):
    async def test_progress_preserves_started_at_flushes_and_blocks_late_updates(self) -> None:
        posted_requests: list[tuple[str, dict, dict]] = []

        async def fake_post(client_self, url, *, headers=None, json=None, **kwargs):
            posted_requests.append((str(url), dict(json or {}), dict(headers or {})))
            return _FakeZaprosResp()

        mw = PipelineDashboardMiddleware(url="http://taskiq-dashboard:8000", api_token="secret", timeout=2.0)

        async def _close_mw() -> None:
            await mw.shutdown()

        self.addAsyncCleanup(_close_mw)

        msg = TaskiqMessage(
            task_id="task-flow-1",
            task_name="app.tasks.qa_tasks:process_question",
            labels={"origin": "tgbot"},
            labels_types={},
            args=[],
            kwargs={},
        )

        with patch.object(zapros.AsyncClient, "post", new=fake_post):
            await mw.pre_execute(msg)
            await asyncio.sleep(0.01)

            mw.publish_progress("task-flow-1", {"current_step": "2_query_planner [running 12ms]", "mode": "adaptive"})
            await mw.flush_progress("task-flow-1")

            res = TaskiqResult(
                is_err=False,
                log=None,
                return_value={"status": "completed"},
                execution_time=0.5,
                labels={},
                error=None,
            )
            await mw.post_execute(msg, res)
            await mw.shutdown()

            # Late progress update after completion must be dropped
            count_before_late = len(posted_requests)
            mw.publish_progress("task-flow-1", {"current_step": "should_be_ignored"})
            await mw.flush_progress("task-flow-1")
            await asyncio.sleep(0.01)

        self.assertEqual(len(posted_requests), count_before_late)
        started_calls = [(u, p, h) for u, p, h in posted_requests if u.endswith("/started")]
        executed_calls = [(u, p, h) for u, p, h in posted_requests if u.endswith("/executed")]

        self.assertGreaterEqual(len(started_calls), 2)
        self.assertEqual(len(executed_calls), 1)

        initial_started_at = started_calls[0][1].get("startedAt")
        self.assertTrue(initial_started_at)
        progress_payload = started_calls[-1][1]
        self.assertEqual(progress_payload.get("startedAt"), initial_started_at)
        self.assertEqual(progress_payload["labels"]["origin"], "tgbot")
        self.assertEqual(progress_payload["labels"]["current_step"], "2_query_planner [running 12ms]")
        self.assertEqual(progress_payload["labels"]["mode"], "adaptive")
        self.assertEqual(started_calls[-1][2].get("access-token"), "secret")


class TestRunClaimRagTracerIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_run_claim_rag_traces_all_retrieval_steps(self) -> None:
        catalog = _minimal_catalog()
        cfg = PipelineConfig(
            planner_mode="adaptive",
            ambiguity_mode="interactive",
            use_decider_on_borderline=False,
        )

        class FakeConn:
            async def execute_query_dict(self, sql: str, params=None):
                if "HAVING COUNT(DISTINCT cec.entity_id)" in sql or "WHERE cec.entity_id = $1" in sql:
                    return [{"claim_id": 101, "avg_conf": 0.94}]
                if "FROM conversationclaim AS cc" in sql and "WHERE cc.id = ANY" in sql:
                    return [
                        {
                            "claim_id": 101,
                            "conversation_id": 55,
                            "claim_text": "تدریس دکتر فیروزی بسیار منظم و عالی است",
                            "claim_type": "experience",
                            "evidence_basis": "طبق پیام [1]",
                            "sentiment": "positive",
                            "vector_sim": 0.88,
                            "topic_ids": [1],
                            "topic_confs": [0.9],
                            "topic_names": ["teaching_quality"],
                            "entity_names": ["دکتر فیروزی"],
                            "latest_date": None,
                            "sum_likes": 5,
                            "sum_dislikes": 0,
                            "sum_hearts": 2,
                        }
                    ]
                if "FROM conversation_claim_source_message AS ccsm" in sql:
                    return [
                        {
                            "claim_id": 101,
                            "message_id": 901,
                            "date": None,
                            "text": "تدریس دکتر فیروزی واقعا منظم و عالیه",
                            "normalized_text": "تدریس دکتر فیروزی واقعا منظم و عالیه",
                            "sender_name": "سارا",
                            "forwarded_from": None,
                            "like_reactions": 5,
                            "dislike_reactions": 0,
                            "heart_reactions": 2,
                        }
                    ]
                return []

        tracer = PipelineTracer()
        async with aiohttp.ClientSession() as session:
            with patch("app.services.rag.embed_client.EmbedClient.embed_query", new=AsyncMock(return_value=[0.1, 0.2])):
                with patch("app.services.rag.embed_client.EmbedClient.embed_texts", new=AsyncMock(return_value=[[0.1, 0.2]])):
                    result = await run_claim_rag(
                        FakeConn(),
                        session,
                        "کیفیت تدریس دکتر فیروزی چطوره؟",
                        cfg,
                        catalog=catalog,
                        tracer=tracer,
                    )

        self.assertFalse(result["needs_clarification"])
        self.assertFalse(result["is_out_of_scope"])
        self.assertGreaterEqual(result["total_claims_kept"], 1)
        self.assertIn("تدریس دکتر فیروزی", result["context_text"])

        payload = tracer.to_result_payload()
        step_map = {s["step"]: s for s in payload["steps"]}
        expected_steps = [
            "1a_catalog_load",
            "1b_query_embed_and_ground",
            "2_query_planner",
            "3a_subquery_embed",
            "3b_claim_graph_sql",
            "3c_borderline_decider",
            "3d_quote_hydration",
            "4_context_builder",
        ]
        for name in expected_steps:
            self.assertIn(name, step_map, f"Missing traced step {name}")

        self.assertEqual(step_map["1a_catalog_load"]["status"], "done")
        self.assertTrue(step_map["1a_catalog_load"]["details"]["cache_hit"])
        self.assertEqual(step_map["2_query_planner"]["status"], "done")
        self.assertEqual(step_map["3b_claim_graph_sql"]["status"], "done")
        self.assertEqual(step_map["3c_borderline_decider"]["status"], "skipped")
        self.assertEqual(step_map["3d_quote_hydration"]["status"], "done")
        self.assertEqual(step_map["4_context_builder"]["status"], "done")
        self.assertIsNotNone(payload["bottleneck"])
        self.assertNotEqual(payload["bottleneck"]["step"], "3c_borderline_decider")

    async def test_run_claim_rag_traces_out_of_scope_cleanly(self) -> None:
        catalog = _minimal_catalog()
        cfg = PipelineConfig(planner_mode="adaptive", ambiguity_mode="interactive", use_decider_on_borderline=False)

        class EmptyConn:
            async def execute_query_dict(self, sql: str, params=None):
                return []

        tracer = PipelineTracer()
        async with aiohttp.ClientSession() as session:
            with patch("app.services.rag.embed_client.EmbedClient.embed_query", new=AsyncMock(return_value=[])):
                result = await run_claim_rag(EmptyConn(), session, "سلام", cfg, catalog=catalog, tracer=tracer)

        self.assertTrue(result["is_out_of_scope"])
        labels = tracer.to_dashboard_labels(final_status="out_of_scope")
        self.assertEqual(labels["current_step"], "out_of_scope")
        self.assertEqual(labels["mode"], "out_of_scope (fast_path)")
        self.assertTrue(labels["flow"])


if __name__ == "__main__":
    unittest.main()
