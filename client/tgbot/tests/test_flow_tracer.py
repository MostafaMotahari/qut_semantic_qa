"""
Unit and integration tests for TaskIQ Dashboard live flow tracing and bottleneck tracking.

Run with:
    .venv/bin/python -m unittest client/tgbot/tests/test_flow_tracer.py -v
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import sys
import tempfile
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
from app.services.rag.catalog_linker import CatalogIndex, ground_query_candidates
from app.services.rag.claim_executor import execute_query_plan
from app.services.rag.embed_client import EmbedClient
from app.services.rag.engine import run_claim_rag
from app.services.rag.flow_tracer import PipelineTracer
from app.services.rag.planner_schemas import (
    PipelineConfig,
    QueryPlan,
    ResolvedEntityRef,
    SubQuerySpec,
)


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


class TestSqlStrictParamBinding(unittest.IsolatedAsyncioTestCase):
    async def test_all_sql_queries_bind_contiguous_parameters_with_no_gaps(self) -> None:
        """Catch asyncpg IndeterminateDatatypeError when optional clauses like excluded_entities are empty."""
        catalog = _minimal_catalog()
        cfg = PipelineConfig(use_decider_on_borderline=False)

        class StrictParamConn:
            def __init__(self) -> None:
                self.queries: list[tuple[str, list]] = []

            async def execute_query_dict(self, sql: str, params=None):
                p_list = list(params or [])
                used_idxs = {int(m) for m in re.findall(r"\$(\d+)", sql)}
                expected_idxs = set(range(1, len(p_list) + 1))
                if used_idxs != expected_idxs:
                    raise AssertionError(
                        f"Parameter mismatch! SQL uses {sorted(used_idxs)} but params count={len(p_list)} "
                        f"({expected_idxs}). SQL snippet:\n{sql[:400]}"
                    )
                self.queries.append((sql, p_list))

                if "FROM conversationentityclaim AS cec_anchor" in sql and "GROUP BY target.id" in sql:
                    return [
                        {
                            "entity_id": 10,
                            "canonical_name": "دکتر فیروزی",
                            "entity_type": "professor",
                            "description": "استاد برق",
                            "total_claims": 3,
                            "pos_cnt": 2,
                            "neg_cnt": 1,
                            "neu_cnt": 0,
                            "mix_cnt": 0,
                            "latest_date": None,
                        }
                    ]
                if "FROM conversationentity AS target" in sql and "GROUP BY target.id" in sql:
                    return [
                        {
                            "entity_id": 10,
                            "canonical_name": "دکتر فیروزی",
                            "entity_type": "professor",
                            "description": "استاد برق",
                            "total_claims": 2,
                            "pos_cnt": 2,
                            "neg_cnt": 0,
                            "neu_cnt": 0,
                            "mix_cnt": 0,
                            "latest_date": None,
                        }
                    ]
                if "HAVING COUNT(DISTINCT cec.entity_id)" in sql:
                    # Force Rung 2 + Rung 3 paths to also run and get validated!
                    return []
                if "WHERE cec.entity_id =" in sql:
                    return [{"claim_id": 101, "avg_conf": 0.9}]
                if "FROM conversationclaim AS cc" in sql and "WHERE cc.id = ANY" in sql:
                    return [
                        {
                            "claim_id": 101,
                            "conversation_id": 1,
                            "claim_text": "تدریسش عالیه",
                            "claim_type": "experience",
                            "evidence_basis": None,
                            "sentiment": "positive",
                            "vector_sim": 0.8,
                            "topic_ids": [1],
                            "topic_confs": [0.9],
                            "topic_names": ["teaching_quality"],
                            "entity_names": ["دکتر فیروزی"],
                            "latest_date": None,
                            "sum_likes": 2,
                            "sum_dislikes": 0,
                            "sum_hearts": 1,
                        }
                    ]
                return []

        conn = StrictParamConn()
        async with aiohttp.ClientSession() as session:
            # 1. Anchor entity_discovery with empty excluded_entities & empty date_after
            plan_anchor_disc = QueryPlan(
                mode="entity_discovery",
                rewritten_query="برای ریاضی یک کدوم استاد رو بردارم؟",
                sub_queries=[
                    SubQuerySpec(
                        sub_query_id="sq_1",
                        label="کشف استاد",
                        required_entities=[
                            ResolvedEntityRef(entity_id=1, canonical_name="ریاضی یک", entity_type="course", role="anchor")
                        ],
                        excluded_entities=[],
                        exclude_claim_types=[],  # Also test empty exclude_claim_types!
                        target_entity_type="professor",
                        semantic_query="بهترین استاد ریاضی یک",
                    )
                ],
            )
            res1 = await execute_query_plan(conn, session, plan_anchor_disc, catalog, cfg, embed_client=None)
            self.assertEqual(len(res1.subquery_results), 1)

            # 2. Open entity_discovery with empty anchor_ids, empty topics, empty excluded
            plan_open_disc = QueryPlan(
                mode="entity_discovery",
                rewritten_query="بهترین اساتید کیان؟",
                sub_queries=[
                    SubQuerySpec(
                        sub_query_id="sq_1",
                        label="کشف عمومی",
                        required_entities=[],
                        excluded_entities=[],
                        exclude_claim_types=["question"],
                        target_entity_type="professor",
                        topics=[],
                        semantic_query="بهترین اساتید",
                    )
                ],
            )
            res2 = await execute_query_plan(conn, session, plan_open_disc, catalog, cfg, embed_client=None)
            self.assertEqual(len(res2.subquery_results), 1)
            self.assertGreater(len(conn.queries), 4)


class TestPlannerSchemaResilience(unittest.TestCase):
    def test_clamps_out_of_range_llm_fields(self) -> None:
        raw = {
            "mode": "entity_discovery",
            "rewritten_query": "استاد خوب برای ریاضی",
            "is_followup": False,
            "sub_queries": [
                {
                    "sub_query_id": "sq_1",
                    "label": "ریاضی",
                    "required_entities": [
                        {
                            "entity_id": 1,
                            "canonical_name": "ریاضی یک",
                            "entity_type": "course",
                            "role": "invalid_role",
                            "match_confidence": 1.7,
                        }
                    ],
                    "optional_entities": [],
                    "excluded_entities": [],
                    "target_entity_type": "professor",
                    "topics": [{"topic_id": 1, "topic_name": "teaching_quality", "expand_children": True, "weight": 8.0}],
                    "sentiment_constraints": [],
                    "preferred_claim_types": ["experience", "made_up_type"],
                    "exclude_claim_types": ["question"],
                    "semantic_query": "استاد ریاضی",
                    "lexical_keywords": [],
                    "recency_mode": "recent",
                    "date_after_iso": None,
                    "quota_claims": 50,
                }
            ],
            "ambiguous_groups": [],
            "unmatched_entity_mentions": [],
            "synthesis_instructions": "",
            "planner_reason": "test clamp",
        }
        plan = QueryPlan.model_validate(raw)
        sq = plan.sub_queries[0]
        self.assertEqual(sq.quota_claims, 20)
        self.assertEqual(sq.required_entities[0].match_confidence, 1.0)
        self.assertEqual(sq.required_entities[0].role, "subject")
        self.assertEqual(sq.topics[0].weight, 2.0)
        self.assertEqual(sq.preferred_claim_types, ["experience"])
        self.assertEqual(sq.recency_mode, "prefer_recent")


class TestPersistentCatalogAndFastScoring(unittest.IsolatedAsyncioTestCase):
    async def test_disk_cache_persists_across_catalog_instances(self) -> None:
        class DbConn:
            async def execute_query_dict(self, sql: str, params=None):
                if "FROM conversationentity" in sql:
                    return [
                        {"id": 1, "canonical_name": "ریاضی یک", "entity_type": "course", "description": "درس پایه", "claim_count": 5},
                        {"id": 2, "canonical_name": "دکتر فرنام", "entity_type": "professor", "description": "استاد ریاضی", "claim_count": 7},
                    ]
                if "FROM conversationtopic" in sql:
                    return [
                        {"id": 1, "name": "teaching_quality", "description": "کیفیت تدریس", "parent_id": None, "claim_count": 4},
                    ]
                return []

        with tempfile.TemporaryDirectory() as tmpdir:
            embed_calls = 0

            async def fake_embed_texts(self_client, texts, *, is_query, on_batch_done=None):
                nonlocal embed_calls
                embed_calls += 1
                vecs = [[0.5, 0.5] for _ in texts]
                if on_batch_done is not None:
                    res = on_batch_done(0, len(texts), vecs)
                    if asyncio.iscoroutine(res):
                        await res
                return vecs

            async with aiohttp.ClientSession() as session:
                embed_client = EmbedClient(session, "http://diba-embed:8080/v1/embeddings")
                with patch.object(EmbedClient, "embed_texts", new=fake_embed_texts):
                    cat1 = CatalogIndex(ttl_sec=1800, cache_dir=tmpdir)
                    stats1 = await cat1.ensure_loaded(DbConn(), embed_client)
                    self.assertEqual(stats1["embedded_entities_count"], 2)
                    self.assertEqual(stats1["embedded_topics_count"], 1)
                    self.assertEqual(embed_calls, 2)
                    self.assertTrue((Path(tmpdir) / "entities_vectors.json").exists())
                    self.assertTrue((Path(tmpdir) / "topics_vectors.json").exists())

                    # Fresh CatalogIndex pointing at the persistent volume dir reloads without calling embed_texts!
                    cat2 = CatalogIndex(ttl_sec=1800, cache_dir=tmpdir)
                    stats2 = await cat2.ensure_loaded(DbConn(), embed_client)
                    self.assertEqual(stats2["embedded_entities_count"], 0)
                    self.assertEqual(stats2["embedded_topics_count"], 0)
                    self.assertEqual(stats2["disk_hits_entities"], 2)
                    self.assertEqual(stats2["disk_hits_topics"], 1)
                    self.assertEqual(embed_calls, 2)

    async def test_fast_grounding_on_large_catalog_keeps_fuzzy_and_exact_accuracy(self) -> None:
        cat = CatalogIndex(ttl_sec=3600)
        entities = [
            {
                "id": i,
                "canonical_name": f"استاد آزمایشی {i}" if i != 5000 else "دکتر معادلات فرنام",
                "entity_type": "professor",
                "description": f"توضیح {i}",
                "claim_count": (i % 10) + 1,
                "embedding": [0.1, 0.2, 0.3],
            }
            for i in range(1, 2001)
        ]
        topics = [
            {"id": j, "name": f"topic_{j}", "description": f"موضوع {j}", "parent_id": None, "claim_count": 2, "embedding": [0.1, 0.2, 0.3]}
            for j in range(1, 501)
        ]
        # Target slightly noisy mention of catalog entity id=1500
        entities[1499]["canonical_name"] = "معادلات فرنام"
        cat.load_from_records(entities, topics)

        grounding = await ground_query_candidates("معادلت فرنام چطوره؟", cat, query_vec=[0.1, 0.2, 0.3])
        self.assertTrue(grounding.candidate_entities)
        top_ids = {m.entity.id for m in grounding.candidate_entities[:5]}
        self.assertIn(1500, top_ids)
        self.assertLess(grounding.scoring_ms, 500.0)


class TestEmbedClientBisection(unittest.IsolatedAsyncioTestCase):
    async def test_bisects_failing_batch_without_redundant_404_probe(self) -> None:
        called_inputs: list[tuple[str, list[str]]] = []

        class FakeResp:
            def __init__(self, status: int, body: dict | str) -> None:
                self.status = status
                self._body = body

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def json(self):
                return self._body

            async def text(self):
                return str(self._body)

        def fake_post(session_self, url, json=None, headers=None, timeout=None):
            inputs = list((json or {}).get("input") or [])
            called_inputs.append((str(url), inputs))
            if len(inputs) > 2:
                return FakeResp(500, "exceeds ubatch size")
            return FakeResp(200, {"data": [{"index": idx, "embedding": [1.0, 0.0]} for idx in range(len(inputs))]})

        async with aiohttp.ClientSession() as session:
            client = EmbedClient(session, "http://diba-embed:8080/v1/embeddings", batch_size=8, timeout_sec=10.0)
            with patch.object(aiohttp.ClientSession, "post", new=fake_post):
                vecs = await client.embed_texts([f"doc {i}" for i in range(6)], is_query=False)

        self.assertEqual(len(vecs), 6)
        # Never probed /v1/embedding when /v1/embeddings returned 500 (only failed once at 6, then split cleanly 3 -> 1+2, 3 -> 1+2)
        self.assertTrue(all(url.endswith("/v1/embeddings") for url, _ in called_inputs))


if __name__ == "__main__":
    unittest.main()
