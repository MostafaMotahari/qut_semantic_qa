"""
Comprehensive unit & integration tests for the Hybrid Neuro-Symbolic Query Planner
and Claim-Graph Execution Engine.

Run with:
    .venv/bin/python -m unittest discover -s client/tgbot/tests -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

TGBOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = TGBOT_DIR.parent / "backend"
if str(TGBOT_DIR) not in sys.path:
    sys.path.insert(0, str(TGBOT_DIR))

from app.services.rag.catalog_linker import CatalogIndex, ground_query_candidates
from app.services.rag.claim_executor import (
    DiscoveredCandidateSummary,
    ExecutedClaim,
    ExecutionResult,
    SourceMessageQuote,
    SubQueryExecutionResult,
    _cluster_similar_claims,
    _diversify_discovery_claims,
    _verify_borderline_with_decider,
    execute_query_plan,
)
from app.services.rag.context_builder import format_claim_context
from app.services.rag.engine import run_claim_rag
from app.services.rag.persian_norm import (
    fuzzy_ratio,
    normalize_digits_and_numbers,
    normalize_lookup_key,
    strip_academic_prefixes,
)
from app.services.rag.planner_schemas import (
    PLANNER_JSON_SCHEMA,
    PipelineConfig,
    QueryPlan,
    ResolvedEntityRef,
    SubQuerySpec,
    TopicIntent,
)
from app.services.rag.query_planner import (
    analyze_complexity_signals,
    apply_clarification_selection,
    build_query_plan,
    validate_and_normalize_plan,
)


def _sample_catalog() -> CatalogIndex:
    catalog = CatalogIndex(ttl_sec=3600)
    entities = [
        {"id": 1, "canonical_name": "ریاضی یک", "entity_type": "course", "description": "درس ریاضی عمومی ۱", "claim_count": 25},
        {"id": 2, "canonical_name": "ریاضی دو", "entity_type": "course", "description": "درس ریاضی عمومی ۲", "claim_count": 14},
        {"id": 3, "canonical_name": "ریاضی مهندسی", "entity_type": "course", "description": "درس تخصصی ریاضی", "claim_count": 10},
        {"id": 4, "canonical_name": "فیزیک یک", "entity_type": "course", "description": "فیزیک پایه ۱", "claim_count": 18},
        {"id": 5, "canonical_name": "مدار منطقی", "entity_type": "course", "description": "مدار منطقی برق و کامپیوتر", "claim_count": 22},
        {"id": 10, "canonical_name": "دکتر فیروزی", "entity_type": "professor", "description": "استاد دانشکده برق", "claim_count": 30},
        {"id": 11, "canonical_name": "دکتر علی محمدی", "entity_type": "professor", "description": "استاد گروه کامپیوتر", "claim_count": 16},
        {"id": 12, "canonical_name": "دکتر رضا محمدی", "entity_type": "professor", "description": "استاد گروه ریاضی", "claim_count": 12},
        {"id": 13, "canonical_name": "استاد رضایی", "entity_type": "professor", "description": "استاد ریاضی و پایه", "claim_count": 20},
        {"id": 14, "canonical_name": "استاد احمدی", "entity_type": "professor", "description": "استاد فیزیک", "claim_count": 15},
        {"id": 20, "canonical_name": "دانشکده برق", "entity_type": "department", "description": "دانشکده مهندسی برق", "claim_count": 40},
        {"id": 21, "canonical_name": "سامانه گلستان", "entity_type": "system", "description": "پرتال آموزش دانشگاه", "claim_count": 35},
    ]
    topics = [
        {"id": 1, "name": "teaching_quality", "description": "کیفیت تدریس استاد در کلاس", "parent_id": None, "claim_count": 45},
        {"id": 2, "name": "exams", "description": "مباحث کلی امتحانات", "parent_id": None, "claim_count": 15},
        {"id": 3, "name": "exam_difficulty", "description": "سختی امتحان و سبک سوالات", "parent_id": 2, "claim_count": 40},
        {"id": 4, "name": "midterm_format", "description": "سبک امتحان میان‌ترم", "parent_id": 2, "claim_count": 12},
        {"id": 5, "name": "grading_fairness", "description": "نمره‌دهی و ارفاق استاد", "parent_id": None, "claim_count": 38},
        {"id": 6, "name": "professor_strictness", "description": "سخت‌گیری اخلاقی و انضباطی استاد", "parent_id": None, "claim_count": 28},
        {"id": 7, "name": "attendance_policy", "description": "قوانین حضور و غیاب در کلاس", "parent_id": None, "claim_count": 20},
        {"id": 8, "name": "project_requirements", "description": "پروژه و تکالیف عملی درس", "parent_id": None, "claim_count": 18},
        {"id": 9, "name": "add_drop_registration", "description": "قوانین حذف و اضافه و انتخاب واحد", "parent_id": None, "claim_count": 32},
        {"id": 10, "name": "golestan_system", "description": "عملکرد سامانه گلستان", "parent_id": None, "claim_count": 25},
    ]
    catalog.load_from_records(entities, topics)
    return catalog


class PersianNormalizationTests(unittest.TestCase):
    def test_digits_and_persian_number_words_canonicalize(self) -> None:
        self.assertEqual(normalize_lookup_key("ریاضی ۱"), "ریاضی 1")
        self.assertEqual(normalize_lookup_key("ریاضی یک"), "ریاضی 1")
        self.assertEqual(normalize_lookup_key("ریاضی 1"), "ریاضی 1")
        self.assertEqual(normalize_digits_and_numbers("تكنیك يک"), "تکنیک 1")

    def test_academic_prefix_stripping(self) -> None:
        self.assertEqual(strip_academic_prefixes("دکتر فیروزی"), "فیروزی")
        self.assertEqual(strip_academic_prefixes("درس مدار منطقی"), "مدار منطقی")

    def test_fuzzy_ratio(self) -> None:
        self.assertGreater(fuzzy_ratio("مدار منطقی", "مدار منطقي"), 95.0)
        self.assertLess(fuzzy_ratio("مدار منطقی", "حذف اضطراری"), 50.0)


class CatalogGroundingAndAmbiguityTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_course_number_avoids_false_ambiguity(self) -> None:
        catalog = _sample_catalog()
        grounding = await ground_query_candidates("برای درس ریاضی یک کدوم رو بردارم؟", catalog)
        self.assertTrue(grounding.candidate_entities)
        self.assertEqual(grounding.candidate_entities[0].entity.canonical_name, "ریاضی یک")
        self.assertEqual(grounding.ambiguous_groups, [])

    async def test_homonym_surname_triggers_ambiguity_group(self) -> None:
        catalog = _sample_catalog()
        grounding = await ground_query_candidates("درباره دکتر محمدی چی میگن؟", catalog)
        self.assertEqual(len(grounding.ambiguous_groups), 1)
        grp = grounding.ambiguous_groups[0]
        self.assertEqual(grp.mention, "محمدی")
        names = {c.canonical_name for c in grp.candidates}
        self.assertEqual(names, {"دکتر علی محمدی", "دکتر رضا محمدی"})

    async def test_full_name_resolves_homonym_cleanly(self) -> None:
        catalog = _sample_catalog()
        grounding = await ground_query_candidates("درباره دکتر علی محمدی چی میگن؟", catalog)
        self.assertEqual(grounding.candidate_entities[0].entity.canonical_name, "دکتر علی محمدی")
        self.assertEqual(grounding.ambiguous_groups, [])

    async def test_topic_tree_expansion(self) -> None:
        catalog = _sample_catalog()
        expanded = catalog.expand_topic_ids([2])  # exams -> exam_difficulty, midterm_format
        self.assertEqual(set(expanded), {2, 3, 4})


class ComplexityRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_simple_single_entity_uses_fast_path(self) -> None:
        catalog = _sample_catalog()
        grounding = await ground_query_candidates("امتحان مدار منطقی دکتر فیروزی سخته؟", catalog)
        assessment = analyze_complexity_signals("امتحان مدار منطقی دکتر فیروزی سخته؟", grounding)
        self.assertFalse(assessment.use_llm, f"Unexpected triggers: {assessment.triggers}")

    async def test_discovery_query_triggers_llm_planner(self) -> None:
        catalog = _sample_catalog()
        q = "برای درس ریاضی یک کدوم رو بردارم؟"
        grounding = await ground_query_candidates(q, catalog)
        assessment = analyze_complexity_signals(q, grounding)
        self.assertTrue(assessment.use_llm)
        self.assertIn("discovery_cue", assessment.triggers)

    async def test_followup_negation_temporal_and_multi_entity_triggers(self) -> None:
        catalog = _sample_catalog()
        q_multi = "ریاضی ۱ رو با رضایی بردارم و فیزیک ۱ با احمدی، امتحانشون چطوره؟"
        g_multi = await ground_query_candidates(q_multi, catalog)
        a_multi = analyze_complexity_signals(q_multi, g_multi)
        self.assertTrue(a_multi.use_llm)

        q_follow = "اولی امتحانش سخته؟"
        g_follow = await ground_query_candidates(q_follow, catalog)
        a_follow = analyze_complexity_signals(
            q_follow,
            g_follow,
            conversation_history=[{"role": "user", "text": "برای ریاضی یک کدوم رو بردارم؟"}],
        )
        self.assertTrue(a_follow.use_llm)
        self.assertIn("followup_or_anaphora", a_follow.triggers)

        q_neg = "استادهایی که پروژه سنگین نمیدن"
        g_neg = await ground_query_candidates(q_neg, catalog)
        a_neg = analyze_complexity_signals(q_neg, g_neg)
        self.assertIn("negation_or_exclusion", a_neg.triggers)

        q_temp = "جدیداً سامانه گلستان هنگ میکنه؟"
        g_temp = await ground_query_candidates(q_temp, catalog)
        a_temp = analyze_complexity_signals(q_temp, g_temp)
        self.assertIn("temporal_constraint", a_temp.triggers)


class QueryPlannerExecutionAndValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_schema_has_no_refs_and_is_strict(self) -> None:
        dumped = json.dumps(PLANNER_JSON_SCHEMA)
        self.assertNotIn("$defs", dumped)
        self.assertNotIn("$ref", dumped)

    async def test_heuristic_fallback_handles_discovery_example(self) -> None:
        catalog = _sample_catalog()
        q = "برای درس ریاضی یک کدوم رو بردارم؟"
        grounding = await ground_query_candidates(q, catalog)
        cfg = PipelineConfig(planner_mode="deterministic_only")
        import aiohttp

        async with aiohttp.ClientSession() as session:
            plan, diag = await build_query_plan(session, q, grounding, catalog, cfg)

        self.assertEqual(plan.mode, "entity_discovery")
        self.assertEqual(plan.planner_source, "heuristic_fallback")
        self.assertFalse(diag["llm_called"])
        self.assertEqual(len(plan.sub_queries), 1)
        sq = plan.sub_queries[0]
        self.assertEqual(sq.target_entity_type, "professor")
        self.assertEqual(sq.required_entities[0].canonical_name, "ریاضی یک")
        topic_slugs = {t.topic_name for t in sq.topics}
        self.assertTrue(
            {"teaching_quality", "grading_fairness", "exam_difficulty", "professor_strictness"} <= topic_slugs
        )

    async def test_llm_planner_multi_subquery_and_hallucinated_id_recovery(self) -> None:
        catalog = _sample_catalog()
        q = "ریاضی ۱ با رضایی و فیزیک ۱ با احمدی، امتحانشون چطوره؟"
        grounding = await ground_query_candidates(q, catalog)
        cfg = PipelineConfig(planner_mode="adaptive", planner_model="gemini-2.5-flash")

        # Simulate Gemini returning wrong entity_id=99999 for استاد رضایی + unknown ghost entity
        fake_llm_plan = QueryPlan(
            mode="multi_subquery",
            rewritten_query=q,
            sub_queries=[
                SubQuerySpec(
                    sub_query_id="sq_1",
                    label="ریاضی ۱ با رضایی",
                    required_entities=[
                        ResolvedEntityRef(entity_id=99999, canonical_name="استاد رضایی", entity_type="professor", role="subject", match_confidence=0.95),
                        ResolvedEntityRef(entity_id=None, canonical_name="ریاضی یک", entity_type="course", role="anchor", match_confidence=0.95),
                        ResolvedEntityRef(entity_id=77777, canonical_name="استاد خیالی", entity_type="professor", role="subject", match_confidence=0.8),
                    ],
                    topics=[TopicIntent(topic_id=None, topic_name="exam_difficulty")],
                    semantic_query="سختی امتحان استاد رضایی در درس ریاضی یک",
                ),
                SubQuerySpec(
                    sub_query_id="sq_2",
                    label="فیزیک ۱ با احمدی",
                    required_entities=[
                        ResolvedEntityRef(entity_id=14, canonical_name="استاد احمدی", entity_type="professor", role="subject", match_confidence=0.95),
                        ResolvedEntityRef(entity_id=4, canonical_name="فیزیک یک", entity_type="course", role="anchor", match_confidence=0.95),
                    ],
                    topics=[TopicIntent(topic_id=3, topic_name="exam_difficulty")],
                    semantic_query="سختی امتحان استاد احمدی در درس فیزیک یک",
                ),
            ],
            planner_source="llm_planner",
        )

        import aiohttp

        async with aiohttp.ClientSession() as session:
            with patch("app.services.rag.query_planner._call_llm_planner", new=AsyncMock(return_value=fake_llm_plan)):
                plan, diag = await build_query_plan(session, q, grounding, catalog, cfg)

        self.assertTrue(diag["llm_called"])
        self.assertEqual(plan.mode, "multi_subquery")
        self.assertEqual(len(plan.sub_queries), 2)
        sq1_ids = {r.entity_id for r in plan.sub_queries[0].required_entities}
        # Hallucinated 99999 was recovered by canonical_name -> 13; ریاضی یک -> 1
        self.assertEqual(sq1_ids, {13, 1})
        self.assertIn("استاد خیالی", plan.unmatched_entity_mentions)
        self.assertEqual(plan.sub_queries[0].topics[0].topic_id, 3)

    async def test_interactive_clarification_single_all_and_sequential_multi_group(self) -> None:
        catalog = _sample_catalog()
        cfg = PipelineConfig(ambiguity_mode="interactive", planner_mode="deterministic_only")
        q = "درباره دکتر محمدی چی میگن؟"
        grounding = await ground_query_candidates(q, catalog)
        import aiohttp

        async with aiohttp.ClientSession() as session:
            plan, _ = await build_query_plan(session, q, grounding, catalog, cfg)

        self.assertEqual(plan.mode, "clarification_needed")
        self.assertEqual(len(plan.ambiguous_groups), 1)

        # 1. Pick single professor
        resolved_single = apply_clarification_selection(plan, 0, [11], catalog, cfg)
        self.assertEqual(resolved_single.mode, "direct_lookup")
        self.assertEqual(resolved_single.sub_queries[0].required_entities[0].entity_id, 11)

        # 2. Pick "all"
        resolved_all = apply_clarification_selection(plan, 0, [11, 12], catalog, cfg)
        self.assertEqual(resolved_all.mode, "multi_subquery")
        self.assertEqual(len(resolved_all.sub_queries), 2)

        # 3. Sequential 2-group disambiguation (e.g., professor + course)
        two_group_plan = plan.model_copy(deep=True)
        two_group_plan.ambiguous_groups.append(
            grounding.ambiguous_groups[0].model_copy(
                update={
                    "mention": "ریاضی",
                    "candidates": [
                        ResolvedEntityRef(entity_id=1, canonical_name="ریاضی یک", entity_type="course", match_confidence=0.9),
                        ResolvedEntityRef(entity_id=2, canonical_name="ریاضی دو", entity_type="course", match_confidence=0.85),
                    ],
                }
            )
        )
        step1 = apply_clarification_selection(two_group_plan, 0, [11], catalog, cfg)
        self.assertEqual(step1.mode, "clarification_needed")
        self.assertEqual(len(step1.ambiguous_groups), 1)
        step2 = apply_clarification_selection(step1, 0, [1], catalog, cfg)
        self.assertEqual(step2.mode, "direct_lookup")
        bound_ids = {r.entity_id for r in step2.sub_queries[0].required_entities}
        self.assertEqual(bound_ids, {1, 11})

    async def test_validator_promotes_unhandled_ambiguity_in_interactive_mode(self) -> None:
        catalog = _sample_catalog()
        cfg = PipelineConfig(ambiguity_mode="interactive")
        grounding = await ground_query_candidates("دکتر محمدی چطوره؟", catalog)
        # Simulate LLM returning empty ambiguous_groups & wrong/empty required_entities
        raw = QueryPlan(mode="topic_only", rewritten_query="دکتر محمدی چطوره؟", sub_queries=[])
        validated = validate_and_normalize_plan(raw, catalog, grounding, cfg)
        self.assertEqual(validated.mode, "clarification_needed")
        self.assertEqual(len(validated.ambiguous_groups), 1)


class ExecutorClusteringAndContextTests(unittest.IsolatedAsyncioTestCase):
    def test_claim_clustering_and_diversification(self) -> None:
        c1 = ExecutedClaim(
            claim_id=1, conversation_id=10,
            claim_text="امتحان پایان ترم دکتر فیروزی در مدار منطقی بسیار سخت است",
            claim_type="experience", sentiment="negative", evidence_basis=None,
            entity_confidence=0.95, topic_confidence=0.9, vector_similarity=0.85,
            lexical_score=0.5, recency_score=0.9, reaction_score=0.5,
            final_score=0.92, cooccurrence_rung=1, latest_date=None, net_reactions=4,
            matched_topics=["exam_difficulty"],
        )
        c2 = ExecutedClaim(
            claim_id=2, conversation_id=11,
            claim_text="امتحان پایان‌ترم مدار منطقی با دکتر فیروزی واقعا سخت است",
            claim_type="opinion", sentiment="negative", evidence_basis=None,
            entity_confidence=0.9, topic_confidence=0.88, vector_similarity=0.83,
            lexical_score=0.5, recency_score=0.8, reaction_score=0.2,
            final_score=0.85, cooccurrence_rung=1, latest_date=None, net_reactions=1,
            matched_topics=["exam_difficulty"],
        )
        c3 = ExecutedClaim(
            claim_id=3, conversation_id=12,
            claim_text="تدریس دکتر فیروزی در مدار منطقی بسیار مفهومی و عالی است",
            claim_type="opinion", sentiment="positive", evidence_basis=None,
            entity_confidence=0.95, topic_confidence=0.9, vector_similarity=0.82,
            lexical_score=0.5, recency_score=0.9, reaction_score=0.7,
            final_score=0.84, cooccurrence_rung=1, latest_date=None, net_reactions=6,
            matched_topics=["teaching_quality"],
        )

        clustered = _cluster_similar_claims([c1, c2, c3], max_keep=5)
        self.assertEqual(len(clustered), 2)
        self.assertEqual(clustered[0].support_count, 2)

        diverse = _diversify_discovery_claims([c1, c3], limit=2)
        self.assertEqual(len(diverse), 2)

    def test_context_builder_formats_discovery_scorecard_and_quotes(self) -> None:
        plan = QueryPlan(
            mode="entity_discovery",
            rewritten_query="برای درس ریاضی یک کدوم رو بردارم؟",
            synthesis_instructions="اساتید را مقایسه کن.",
        )
        claim = ExecutedClaim(
            claim_id=101,
            conversation_id=55,
            claim_text="تدریس استاد رضایی در ریاضی یک خیلی روان و قابل فهم است.",
            claim_type="experience",
            sentiment="positive",
            evidence_basis=None,
            entity_confidence=0.96,
            topic_confidence=0.92,
            vector_similarity=0.88,
            lexical_score=0.7,
            recency_score=0.9,
            reaction_score=0.6,
            final_score=0.91,
            cooccurrence_rung=1,
            latest_date=None,
            net_reactions=5,
            matched_topics=["teaching_quality"],
            source_quotes=[
                SourceMessageQuote(
                    message_id=9001,
                    date_str="2026-02-10",
                    sender_name="زهرا",
                    text="با رضایی بردار، خیلی عالی و باحوصله درس میده",
                )
            ],
        )
        exec_res = ExecutionResult(
            subquery_results=[
                SubQueryExecutionResult(
                    sub_query_id="sq_1",
                    label="انتخاب استاد برای ریاضی یک",
                    mode="discovery",
                    discovered_candidates=[
                        DiscoveredCandidateSummary(
                            entity_id=13,
                            canonical_name="استاد رضایی",
                            entity_type="professor",
                            description="استاد ریاضی",
                            total_claims=10,
                            pos_count=8,
                            neg_count=1,
                            neu_count=1,
                            mix_count=0,
                            latest_date_str="2026-02-10",
                            bayesian_score=0.84,
                            claims=[claim],
                        )
                    ],
                )
            ],
            total_claims_kept=1,
        )
        ctx = format_claim_context(plan, exec_res)
        self.assertIn("جدول مقایسه سریع کاندیداهای یافت‌شده", ctx)
        self.assertIn("استاد رضایی", ctx)
        self.assertIn("با رضایی بردار، خیلی عالی و باحوصله درس میده", ctx)
        self.assertIn("مثبت: 8 | منفی: 1", ctx)

    async def test_execute_query_plan_discovery_with_mock_db(self) -> None:
        catalog = _sample_catalog()
        cfg = PipelineConfig(use_decider_on_borderline=False)
        plan = QueryPlan(
            mode="entity_discovery",
            rewritten_query="برای درس ریاضی یک کدوم رو بردارم؟",
            sub_queries=[
                SubQuerySpec(
                    sub_query_id="sq_1",
                    label="کشف استاد برای ریاضی یک",
                    required_entities=[ResolvedEntityRef(entity_id=1, canonical_name="ریاضی یک", entity_type="course", role="anchor")],
                    target_entity_type="professor",
                    topics=[TopicIntent(topic_id=1, topic_name="teaching_quality")],
                    semantic_query="اساتید درس ریاضی یک",
                )
            ],
        )

        class FakeConn:
            async def execute_query_dict(self, sql: str, params=None):
                if "FROM conversationentityclaim AS cec_anchor" in sql and "GROUP BY target.id" in sql:
                    return [
                        {
                            "entity_id": 13,
                            "canonical_name": "استاد رضایی",
                            "entity_type": "professor",
                            "description": "استاد ریاضی",
                            "total_claims": 7,
                            "pos_cnt": 6,
                            "neg_cnt": 1,
                            "neu_cnt": 0,
                            "mix_cnt": 0,
                            "latest_date": None,
                        },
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
                        },
                    ]
                if "HAVING COUNT(DISTINCT cec.entity_id)" in sql:
                    return [{"claim_id": 501, "avg_conf": 0.95}]
                if "FROM conversationclaim AS cc" in sql and "WHERE cc.id = ANY" in sql:
                    return [
                        {
                            "claim_id": 501,
                            "conversation_id": 88,
                            "claim_text": "تدریس این استاد بسیار عالی است",
                            "claim_type": "experience",
                            "evidence_basis": "طبق پیام [1]",
                            "sentiment": "positive",
                            "vector_sim": 0.85,
                            "topic_ids": [1],
                            "topic_confs": [0.92],
                            "topic_names": ["teaching_quality"],
                            "entity_names": ["استاد رضایی", "ریاضی یک"],
                            "latest_date": None,
                            "sum_likes": 4,
                            "sum_dislikes": 0,
                            "sum_hearts": 2,
                        }
                    ]
                if "FROM conversation_claim_source_message AS ccsm" in sql:
                    return [
                        {
                            "claim_id": 501,
                            "message_id": 700,
                            "date": None,
                            "text": "تدریسش عالیه حتما بردارید",
                            "normalized_text": "تدریسش عالیه حتما بردارید",
                            "sender_name": "مهدی",
                            "forwarded_from": None,
                            "like_reactions": 4,
                            "dislike_reactions": 0,
                            "heart_reactions": 2,
                        }
                    ]
                return []

        import aiohttp

        async with aiohttp.ClientSession() as session:
            exec_res = await execute_query_plan(
                FakeConn(),
                session,
                plan,
                catalog,
                cfg,
                embed_client=None,
                base_query_vector=[0.1, 0.2],
            )

        self.assertEqual(len(exec_res.subquery_results), 1)
        disc = exec_res.subquery_results[0].discovered_candidates
        self.assertEqual(len(disc), 2)
        self.assertEqual(disc[0].canonical_name, "استاد رضایی")
        self.assertEqual(disc[0].claims[0].source_quotes[0].text, "تدریسش عالیه حتما بردارید")

    async def test_run_claim_rag_end_to_end_interactive_and_oos(self) -> None:
        catalog = _sample_catalog()
        cfg = PipelineConfig(
            planner_mode="adaptive",
            ambiguity_mode="interactive",
            use_decider_on_borderline=False,
        )

        class EmptyConn:
            async def execute_query_dict(self, sql: str, params=None):
                return []

        import aiohttp

        async with aiohttp.ClientSession() as session:
            # 1. Greeting -> out_of_scope fast exit
            with patch("app.services.rag.embed_client.EmbedClient.embed_query", new=AsyncMock(return_value=[])):
                res_oos = await run_claim_rag(EmptyConn(), session, "سلام", cfg, catalog=catalog)
            self.assertTrue(res_oos["is_out_of_scope"])
            self.assertEqual(res_oos["plan"]["mode"], "out_of_scope")

            # 2. Ambiguous query -> pauses with needs_clarification=True
            with patch("app.services.rag.embed_client.EmbedClient.embed_query", new=AsyncMock(return_value=[])):
                with patch("app.services.rag.query_planner._call_llm_planner", side_effect=RuntimeError("offline")):
                    res_clarify = await run_claim_rag(
                        EmptyConn(), session, "درباره دکتر محمدی چی میگن؟", cfg, catalog=catalog
                    )
            self.assertTrue(res_clarify["needs_clarification"])
            self.assertEqual(len(res_clarify["ambiguous_groups"]), 1)

            # 3. Resuming with user's choice executes direct_lookup without re-prompting
            override = QueryPlan.model_validate(res_clarify["plan"])
            with patch("app.services.rag.embed_client.EmbedClient.embed_query", new=AsyncMock(return_value=[])):
                with patch("app.services.rag.embed_client.EmbedClient.embed_texts", new=AsyncMock(return_value=[[]])):
                    res_resumed = await run_claim_rag(
                        EmptyConn(),
                        session,
                        "درباره دکتر محمدی چی میگن؟",
                        cfg,
                        catalog=catalog,
                        override_plan=override,
                        clarification_choices=[[11]],
                    )
            self.assertFalse(res_resumed["needs_clarification"])
            self.assertEqual(res_resumed["plan"]["mode"], "direct_lookup")
            self.assertEqual(res_resumed["plan"]["sub_queries"][0]["required_entities"][0]["entity_id"], 11)

    async def test_rung_3_fallback_emits_mismatch_warning(self) -> None:
        catalog = _sample_catalog()
        cfg = PipelineConfig(use_decider_on_borderline=False)
        plan = QueryPlan(
            mode="direct_lookup",
            rewritten_query="امتحان فیزیک یک دکتر فیروزی چطوره؟",
            sub_queries=[
                SubQuerySpec(
                    sub_query_id="sq_1",
                    label="دکتر فیروزی + فیزیک یک",
                    required_entities=[
                        ResolvedEntityRef(entity_id=10, canonical_name="دکتر فیروزی", entity_type="professor", role="subject"),
                        ResolvedEntityRef(entity_id=4, canonical_name="فیزیک یک", entity_type="course", role="anchor"),
                    ],
                    semantic_query="امتحان فیزیک یک دکتر فیروزی",
                )
            ],
        )

        class Rung3Conn:
            async def execute_query_dict(self, sql: str, params=None):
                # Rung 1 (HAVING COUNT) and Rung 2 (EXISTS cc2) return empty; Rung 3 returns 1 general claim
                if "HAVING COUNT(DISTINCT cec.entity_id)" in sql or "cc2.conversation_id = cc.conversation_id" in sql:
                    return []
                if "WHERE cec.entity_id = $1" in sql:
                    return [{"claim_id": 801, "avg_conf": 0.9}]
                if "FROM conversationclaim AS cc" in sql and "WHERE cc.id = ANY" in sql:
                    return [
                        {
                            "claim_id": 801,
                            "conversation_id": 44,
                            "claim_text": "امتحانات دکتر فیروزی عموماً مفهومی است.",
                            "claim_type": "opinion",
                            "evidence_basis": None,
                            "sentiment": "neutral",
                            "vector_sim": 0.72,
                            "topic_ids": [3],
                            "topic_confs": [0.85],
                            "topic_names": ["exam_difficulty"],
                            "entity_names": ["دکتر فیروزی"],
                            "latest_date": None,
                            "sum_likes": 1,
                            "sum_dislikes": 0,
                            "sum_hearts": 0,
                        }
                    ]
                return []

        import aiohttp

        async with aiohttp.ClientSession() as session:
            exec_res = await execute_query_plan(
                Rung3Conn(), session, plan, catalog, cfg, embed_client=None
            )

        self.assertEqual(exec_res.subquery_results[0].rung_used, 3)
        self.assertTrue(exec_res.subquery_results[0].warnings)
        ctx = format_claim_context(plan, exec_res)
        self.assertIn("نکته دقت و تطابق", ctx)

    async def test_borderline_decider_prunes_via_proxy_systemone_and_chat(self) -> None:
        c_keep = ExecutedClaim(
            claim_id=1, conversation_id=1, claim_text="ادعای مرتبط",
            claim_type="opinion", sentiment="positive", evidence_basis=None,
            entity_confidence=0.65, topic_confidence=0.8, vector_similarity=0.8,
            lexical_score=0.5, recency_score=0.8, reaction_score=0.2,
            final_score=0.75, cooccurrence_rung=2, latest_date=None, net_reactions=1,
        )
        c_prune = ExecutedClaim(
            claim_id=2, conversation_id=2, claim_text="ادعای استاد دیگر",
            claim_type="opinion", sentiment="negative", evidence_basis=None,
            entity_confidence=0.65, topic_confidence=0.8, vector_similarity=0.8,
            lexical_score=0.5, recency_score=0.8, reaction_score=0.2,
            final_score=0.74, cooccurrence_rung=3, latest_date=None, net_reactions=1,
        )

        class _FakeResp:
            def __init__(self, payload: dict):
                self.status = 200
                self._payload = payload

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def json(self):
                return self._payload

        import aiohttp

        # 1. Routed via llm-proxy /v1/systemone
        cfg_sysone = PipelineConfig(decider_url="http://llm-proxy:8000/v1/systemone", decider_model="gemini-decider")
        posted_urls: list[str] = []

        def fake_post_sysone(url, json=None, headers=None, timeout=None):
            posted_urls.append(url)
            is_prune = "استاد دیگر" in str((json or {}).get("state"))
            choice = "no" if is_prune else "yes"
            return _FakeResp({"answers": {"relevance_decision": {"choice": choice, "probabilities": {choice: 0.92}}}})

        async with aiohttp.ClientSession() as session:
            with patch.object(session, "post", side_effect=fake_post_sysone):
                kept, checked, pruned = await _verify_borderline_with_decider(
                    session, "دکتر فیروزی", [c_keep, c_prune], cfg_sysone
                )
        self.assertEqual(posted_urls[0], "http://llm-proxy:8000/v1/systemone")
        self.assertEqual((checked, pruned), (2, 1))
        self.assertEqual([c.claim_id for c in kept], [1])

        # 2. Routed via llm-proxy /v1/chat/completions
        cfg_chat = PipelineConfig(decider_url="http://llm-proxy:8000/v1/chat/completions", decider_model="openrouter-jev")
        posted_urls.clear()

        def fake_post_chat(url, json=None, headers=None, timeout=None):
            posted_urls.append(url)
            content_str = str((json or {}).get("messages", [])[-1].get("content"))
            rel = "false" if "استاد دیگر" in content_str else "true"
            return _FakeResp({"choices": [{"message": {"content": f'{{"is_relevant": {rel}, "confidence": 0.91}}'}}]})

        async with aiohttp.ClientSession() as session:
            with patch.object(session, "post", side_effect=fake_post_chat):
                kept2, checked2, pruned2 = await _verify_borderline_with_decider(
                    session, "دکتر فیروزی", [c_keep, c_prune], cfg_chat
                )
        self.assertEqual(posted_urls[0], "http://llm-proxy:8000/v1/chat/completions")
        self.assertEqual((checked2, pruned2), (2, 1))
        self.assertEqual([c.claim_id for c in kept2], [1])


if __name__ == "__main__":
    unittest.main()
