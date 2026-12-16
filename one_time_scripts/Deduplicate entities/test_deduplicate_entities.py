"""
Comprehensive unit and transactional merge/rollback tests for Entity Deduplication.

Run with:
    .venv/bin/python -m unittest discover -s "one_time_scripts/Deduplicate entities" -v
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import aiohttp

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deduplicate_entities import (
    _build_global_surname_index,
    _pick_chat_model,
    _pick_decider_model,
    apply_merges_with_backup,
    build_stage2_candidate_blocks,
    build_tier1_auto_safe_clusters,
    consolidate_final_clusters,
    rollback_from_backup,
    verify_and_prune_blocks,
    write_review_report,
)
from persian_entity_norm import normalize_lookup_key, parse_person_name
from verifiers import (
    DeciderPruner,
    EntityNode,
    LLMClusterVerifier,
    select_winner_node,
)


def _node(
    eid: int,
    name: str,
    etype: str | None,
    claim_ids: list[int],
    *,
    desc: str | None = None,
    samples: list[str] | None = None,
) -> EntityNode:
    return EntityNode(
        id=eid,
        canonical_name=name,
        entity_type=etype,
        description=desc,
        claim_count=len(claim_ids),
        claim_ids=frozenset(claim_ids),
        sample_claims=samples or [f"نظر دانشجو درباره {name}"],
        member_ids=[eid],
        member_snapshots=[
            {
                "id": eid,
                "canonical_name": name,
                "entity_type": etype,
                "description": desc,
                "claim_count": len(claim_ids),
            }
        ],
    )


class TestPersianEntityNormalizationAndGuards(unittest.TestCase):
    def test_winner_strictly_prefers_higher_claim_count(self) -> None:
        nodes = [
            _node(1, "دکتر فرنام", "professor", [1, 2]),
            _node(2, "خانم فرنام", "professor", [3, 4, 5, 6, 7]),
            _node(3, "استاد فرنام", "person", [8]),
        ]
        winner, name, etype, _ = select_winner_node(nodes)
        self.assertEqual(winner.id, 2)
        self.assertEqual(name, "خانم فرنام")
        self.assertEqual(etype, "professor")

    def test_tier1_merges_safe_farnam_and_courses_while_protecting_homonyms_gender_labs(self) -> None:
        raw_nodes = {
            # Safe professor cluster + bare 'فرنام' typed as 'other' (held for Stage 2/3)
            1: _node(1, "دکتر فرنام", "professor", [10, 11, 12, 13]),
            2: _node(2, "خانم فرنام", "professor", [14, 15]),
            3: _node(3, "استاد فرنام", "person", [16]),
            4: _node(4, "فرنام", "other", [17]),
            # Course with same surname -> MUST NEVER merge with دکتر فرنام
            5: _node(5, "معادلات فرنام", "course", [18, 19, 20]),
            # Multi-person surname collision (محمدی) -> MUST NOT auto-merge دکتر محمدی into Ali or Reza!
            6: _node(6, "دکتر علی محمدی", "professor", [21, 22]),
            7: _node(7, "دکتر رضا محمدی", "professor", [23, 24]),
            8: _node(8, "دکتر محمدی", "professor", [25, 26]),
            # Gender conflict -> MUST NEVER merge
            9: _node(9, "آقای رضایی", "professor", [27]),
            10: _node(10, "خانم رضایی", "professor", [28]),
            # Course normalization equivalence vs numbered & lab separation
            11: _node(11, "ریاضی یک", "course", [29, 30, 31]),
            12: _node(12, "درس ریاضی ۱", "course", [32]),
            13: _node(13, "ریاضی ۲", "course", [33, 34]),
            14: _node(14, "فیزیک ۱", "course", [35, 36]),
            15: _node(15, "آزمایشگاه فیزیک ۱", "course", [37, 38]),
            # Facility prefix separation
            16: _node(16, "سایت برق", "location", [39]),
            17: _node(17, "دانشکده برق", "department", [40]),
        }

        surnames = _build_global_surname_index(raw_nodes)
        tier1, stage2 = build_tier1_auto_safe_clusters(raw_nodes, surnames)

        tier1_id_sets = [set(c.all_entity_ids) for c in tier1]
        self.assertIn({1, 2, 3}, tier1_id_sets)
        self.assertIn({11, 12}, tier1_id_sets)

        for id_set in tier1_id_sets:
            # Guards verified:
            self.assertFalse({6, 8}.issubset(id_set))
            self.assertFalse({7, 8}.issubset(id_set))
            self.assertFalse({9, 10}.issubset(id_set))
            self.assertFalse({11, 13}.issubset(id_set))
            self.assertFalse({14, 15}.issubset(id_set))
            self.assertFalse({16, 17}.issubset(id_set))
            self.assertFalse({1, 5}.issubset(id_set))

        # Bare 'فرنام' (other) stayed in stage2 alongside collapsed virtual 'دکتر فرنام' (#1)
        self.assertIn(1, stage2)
        self.assertIn(4, stage2)
        blocks = build_stage2_candidate_blocks(stage2, surnames)
        farnam_blocks = [b for b in blocks if {n.id for n in b.nodes} >= {1, 4}]
        self.assertEqual(len(farnam_blocks), 1)
        # Course #5 (معادلات فرنام) was NOT pulled into professor #1 block
        self.assertNotIn(5, {n.id for n in farnam_blocks[0].nodes})


class TestHybridVerificationAndPruning(unittest.IsolatedAsyncioTestCase):
    async def test_llm_verify_and_gemini_decision_1_pruning(self) -> None:
        raw_nodes = {
            1: _node(1, "دکتر فرنام", "professor", [10, 11, 12, 13], samples=["تدریس دکتر فرنام در معادلات خوبه"]),
            2: _node(2, "خانم فرنام", "professor", [14, 15], samples=["خانم فرنام خیلی منظم درس میده"]),
            3: _node(3, "استاد فرنام", "person", [16], samples=["استاد فرنام حضور غیاب داره"]),
            4: _node(4, "فرنام", "other", [17], samples=["فرنام نمره اش خوبه"]),
            99: _node(99, "فانام", "other", [18], samples=["ساختمان قدیم فانام"]),
        }
        surnames = _build_global_surname_index(raw_nodes)
        tier1, stage2 = build_tier1_auto_safe_clusters(raw_nodes, surnames)

        # Force block containing #1 (virtual {1,2,3}), #4 (فرنام), #99 (noisy outlier)
        blocks = build_stage2_candidate_blocks(stage2, surnames, fuzzy_threshold=70.0)
        self.assertTrue(blocks)

        class _FakeResp:
            def __init__(self, status: int, data: dict) -> None:
                self.status = status
                self._data = data

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def text(self) -> str:
                return json.dumps(self._data, ensure_ascii=False)

            async def json(self) -> dict:
                return self._data

        def fake_post(session_self, url, json=None, headers=None, timeout=None):
            if str(url).endswith("/chat/completions"):
                return _FakeResp(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": {
                                        "merge_groups": [
                                            {
                                                "member_ids": [1, 4, 99],
                                                "confidence": 0.88,
                                                "reason": "هر سه مشابهند ولی نیاز به تایید قطعی دارند.",
                                            }
                                        ],
                                        "notes": "checked",
                                    }
                                }
                            }
                        ]
                    },
                )
            # /v1beta/decisions or /v1/systemone (`gemini-decision-1` `noul` response)
            input_txt = str((json or {}).get("input") or (json or {}).get("state") or "")
            if "فانام" in input_txt:
                return _FakeResp(200, {"answers": {"same_entity": {"noul": 0.12, "confidence": 0.88}}})
            return _FakeResp(200, {"answers": {"same_entity": {"noul": 0.96, "confidence": 0.96}}})

        async with aiohttp.ClientSession() as session:
            llm = LLMClusterVerifier(session, "http://llm-proxy:8000/v1/chat/completions", model="gemini-2.5-flash")
            decider = DeciderPruner(
                session,
                "http://llm-proxy:8000/v1beta/decisions",
                model="gemini-decision-1",
                question_type="noul",
            )
            with patch.object(aiohttp.ClientSession, "post", new=fake_post):
                s3, skipped = await verify_and_prune_blocks(
                    blocks,
                    llm_verifier=llm,
                    decider_pruner=decider,
                    min_confidence=0.90,
                )

        final = consolidate_final_clusters(tier1, s3)
        self.assertEqual(len(final), 1)
        merged = final[0]
        # Winner must be #1 (highest claim count across Tier1 = 7 claims vs #4 = 1 claim)
        self.assertEqual(merged.winner_node.id, 1)
        self.assertEqual(merged.canonical_name, "دکتر فرنام")
        # {1, 2, 3, 4} all merged, while noisy 'فانام' (#99) was pruned by gemini-decision-1!
        self.assertEqual(set(merged.all_entity_ids), {1, 2, 3, 4})
        self.assertNotIn(99, merged.all_entity_ids)
        self.assertTrue(any(n.get("outcome") == "decider_pruned" and n.get("entity_id") == 99 for n in skipped))

    async def test_decider_only_prunes_and_confirms_without_chat_llm(self) -> None:
        """Verify decider-only mode (e.g. OpenRouter Jev or Gemini Decision 1 via /v1/systemone `choice`)."""
        n_win = _node(10, "دکتر فرنام", "professor", [1, 2, 3, 4, 5], samples=["دکتر فرنام عالی درس میده"])
        n_bare = _node(11, "فرنام", "other", [6], samples=["فرنام خیلی باسواده"])
        n_course_noisy = _node(12, "معادلات فرنام", "other", [7, 8], samples=["کتاب معادلات فرنام سخته"])
        nodes = {10: n_win, 11: n_bare, 12: n_course_noisy}

        surnames = _build_global_surname_index(nodes)
        blocks = build_stage2_candidate_blocks(nodes, surnames)
        self.assertTrue(blocks)

        class _FakeChoiceResp:
            def __init__(self, data: dict) -> None:
                self.status = 200
                self._data = data

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def json(self) -> dict:
                return self._data

        def fake_choice_post(session_self, url, json=None, headers=None, timeout=None):
            txt = str((json or {}).get("state") or "")
            if "معادلات فرنام" in txt:
                return _FakeChoiceResp(
                    {"answers": {"same_entity": {"choice": "no", "probabilities": {"yes": 0.08, "no": 0.92}, "confidence": 0.92}}}
                )
            return _FakeChoiceResp(
                {"answers": {"same_entity": {"choice": "yes", "probabilities": {"yes": 0.95, "no": 0.05}, "confidence": 0.95}}}
            )

        async with aiohttp.ClientSession() as session:
            decider = DeciderPruner(
                session,
                "http://llm-proxy:8000/v1/systemone",
                model="openrouter/jev-decider",
                question_type="choice",
            )
            with patch.object(aiohttp.ClientSession, "post", new=fake_choice_post):
                approved, skipped = await verify_and_prune_blocks(
                    blocks,
                    llm_verifier=None,
                    decider_pruner=decider,
                    min_confidence=0.90,
                )

        self.assertEqual(len(approved), 1)
        self.assertEqual(approved[0].source, "decider_only")
        self.assertEqual(set(approved[0].all_entity_ids), {10, 11})
        self.assertNotIn(12, approved[0].all_entity_ids)
        self.assertTrue(any(n.get("entity_id") == 12 and n.get("outcome") == "decider_pruned" for n in skipped))

    async def test_llm_404_falls_back_to_decider_instead_of_dropping_blocks(self) -> None:
        """If chat LLM returns HTTP 404 (unregistered model), Stage 3 must fall back to DeciderPruner."""
        self.assertEqual(
            _pick_chat_model("auto", ["general", "gemini-decision-1", "gemini-3.1-flash-lite", "mizan"]),
            "gemini-3.1-flash-lite",
        )
        self.assertEqual(
            _pick_decider_model("auto", ["general", "gemini-3.1-flash-lite", "gemini-decision-1"]),
            "gemini-decision-1",
        )

        n1 = _node(1, "دکتر فرنام", "professor", [1, 2, 3, 4], samples=["دکتر فرنام عالیه"])
        n2 = _node(2, "فرنام", "other", [5], samples=["فرنام امتحانش خوبه"])
        nodes = {1: n1, 2: n2}
        surnames = _build_global_surname_index(nodes)
        blocks = build_stage2_candidate_blocks(nodes, surnames)
        self.assertEqual(len(blocks), 1)

        class _Resp:
            def __init__(self, status: int, payload: dict) -> None:
                self.status = status
                self._payload = payload
                self.headers = {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def text(self) -> str:
                return json.dumps(self._payload, ensure_ascii=False)

            async def json(self) -> dict:
                return self._payload

        def fake_post(session_self, url, json=None, headers=None, timeout=None):
            if str(url).endswith("/chat/completions"):
                return _Resp(404, {"detail": "Model 'gemini-2.5-flash' not found"})
            return _Resp(200, {"answers": {"same_entity": {"choice": "yes", "probabilities": {"yes": 0.94, "no": 0.06}, "confidence": 0.94}}})

        stats: dict = {}
        async with aiohttp.ClientSession() as session:
            llm = LLMClusterVerifier(session, "http://llm-proxy:8000/v1/chat/completions", model="gemini-2.5-flash")
            dec = DeciderPruner(session, "http://llm-proxy:8000/v1/systemone", model="gemini-decision-1")
            with patch.object(aiohttp.ClientSession, "post", new=fake_post):
                approved, _skipped = await verify_and_prune_blocks(
                    blocks,
                    llm_verifier=llm,
                    decider_pruner=dec,
                    min_confidence=0.90,
                    stats_out=stats,
                )

        self.assertEqual(stats["llm_errors"], 1)
        self.assertEqual(stats["decider_calls"], 1)
        self.assertEqual(stats["decider_succeeded"], 1)
        self.assertEqual(len(approved), 1)
        self.assertEqual(approved[0].source, "decider_only")
        self.assertEqual(set(approved[0].all_entity_ids), {1, 2})


class _FakeDbPool:
    """In-memory PostgreSQL constraint simulator enforcing UNIQUE(entity_id, claim_id) & ON DELETE CASCADE."""

    def __init__(self, entities: dict[int, dict], edges: list[dict]) -> None:
        self.entities = {k: dict(v) for k, v in entities.items()}
        self.edges = [dict(e) for e in edges]

    def acquire(self):
        pool = self

        class _Tx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _Conn:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def transaction(self):
                return _Tx()

            def _check_params(self, sql: str, args: tuple):
                used = {int(m) for m in re.findall(r"\$(\d+)", sql)}
                if used and used != set(range(1, len(args) + 1)):
                    raise AssertionError(f"SQL param gap: used={used} args={len(args)}")

            async def fetch(self, sql: str, *args):
                self._check_params(sql, args)
                s = " ".join(sql.split())
                if s.startswith("SELECT") and "FROM conversationentity WHERE id = ANY" in s:
                    ids = set(args[0])
                    return [dict(v) for k, v in sorted(pool.entities.items()) if k in ids]
                if s.startswith("SELECT") and "FROM conversationentityclaim WHERE entity_id = ANY" in s:
                    ids = set(args[0])
                    return [dict(e) for e in sorted(pool.edges, key=lambda x: x["id"]) if e["entity_id"] in ids]
                if "INSERT INTO conversationentityclaim (entity_id, claim_id, confidence)" in s:
                    wid = int(args[0])
                    all_ids = set(args[1])
                    grouped: dict[int, float] = {}
                    for e in pool.edges:
                        if e["entity_id"] in all_ids:
                            cid = int(e["claim_id"])
                            conf = float(e["confidence"] if e["confidence"] is not None else 0.8)
                            grouped[cid] = max(grouped.get(cid, 0.0), conf)
                    for cid, best_c in grouped.items():
                        existing = next((x for x in pool.edges if x["entity_id"] == wid and x["claim_id"] == cid), None)
                        if existing is not None:
                            existing["confidence"] = max(float(existing["confidence"] or 0.0), best_c)
                        else:
                            next_id = max((x["id"] for x in pool.edges), default=0) + 1
                            pool.edges.append({"id": next_id, "entity_id": wid, "claim_id": cid, "confidence": best_c})
                    return [{"claim_id": cid} for cid in grouped]
                if "DELETE FROM conversationentity WHERE id = ANY" in s:
                    losers = set(args[0])
                    deleted = [{"id": eid} for eid in sorted(losers) if eid in pool.entities]
                    for eid in losers:
                        pool.entities.pop(eid, None)
                    pool.edges = [e for e in pool.edges if e["entity_id"] not in losers]
                    return deleted
                return []

            async def fetchrow(self, sql: str, *args):
                self._check_params(sql, args)
                if "SELECT id FROM conversationentity" in sql:
                    cname, etype, wid = args[0], args[1], int(args[2])
                    for k, v in pool.entities.items():
                        if k != wid and v["canonical_name"] == cname and (v["entity_type"] or "") == (etype or ""):
                            return {"id": k}
                return None

            async def execute(self, sql: str, *args):
                self._check_params(sql, args)
                s = " ".join(sql.split())
                if "UPDATE conversationentity SET canonical_name" in s:
                    wid = int(args[3])
                    pool.entities[wid]["canonical_name"] = args[0]
                    pool.entities[wid]["entity_type"] = args[1]
                    pool.entities[wid]["description"] = args[2]
                elif "INSERT INTO conversationentity (id, canonical_name" in s:
                    eid = int(args[0])
                    pool.entities[eid] = {
                        "id": eid,
                        "canonical_name": args[1],
                        "entity_type": args[2],
                        "description": args[3],
                    }
                elif "DELETE FROM conversationentityclaim WHERE entity_id = ANY" in s:
                    touched = set(args[0])
                    pool.edges = [e for e in pool.edges if e["entity_id"] not in touched]
                elif "INSERT INTO conversationentityclaim (entity_id, claim_id, confidence) VALUES" in s:
                    wid, cid, conf = int(args[0]), int(args[1]), args[2]
                    pool.edges = [e for e in pool.edges if not (e["entity_id"] == wid and e["claim_id"] == cid)]
                    next_id = max((x["id"] for x in pool.edges), default=0) + 1
                    pool.edges.append({"id": next_id, "entity_id": wid, "claim_id": cid, "confidence": conf})

        return _Conn()


class TestTransactionalMergeAndRollback(unittest.IsolatedAsyncioTestCase):
    async def test_apply_reconciles_overlapping_claims_and_rollback_restores_exact_state(self) -> None:
        init_entities = {
            1: {"id": 1, "canonical_name": "دکتر فرنام", "entity_type": "professor", "description": "استاد ریاضی"},
            2: {"id": 2, "canonical_name": "خانم فرنام", "entity_type": "professor", "description": None},
            3: {"id": 3, "canonical_name": "استاد فرنام", "entity_type": "person", "description": None},
            4: {"id": 4, "canonical_name": "فرنام", "entity_type": "other", "description": None},
        }
        # Claim 100 overlaps between winner #1 (conf=0.70) and loser #2 (conf=0.95) -> merged conf must become 0.95!
        init_edges = [
            {"id": 10, "entity_id": 1, "claim_id": 100, "confidence": 0.70},
            {"id": 11, "entity_id": 1, "claim_id": 101, "confidence": 0.85},
            {"id": 12, "entity_id": 1, "claim_id": 102, "confidence": 0.80},
            {"id": 13, "entity_id": 2, "claim_id": 100, "confidence": 0.95},
            {"id": 14, "entity_id": 2, "claim_id": 103, "confidence": 0.90},
            {"id": 15, "entity_id": 3, "claim_id": 104, "confidence": 0.88},
            {"id": 16, "entity_id": 4, "claim_id": 105, "confidence": 0.91},
        ]
        pool = _FakeDbPool(init_entities, init_edges)

        nodes = [
            _node(1, "دکتر فرنام", "professor", [100, 101, 102], desc="استاد ریاضی"),
            _node(2, "خانم فرنام", "professor", [100, 103]),
            _node(3, "استاد فرنام", "person", [104]),
            _node(4, "فرنام", "other", [105]),
        ]
        from verifiers import MergeCluster

        cluster = MergeCluster(
            member_nodes=nodes,
            winner_node=nodes[0],
            canonical_name="دکتر فرنام",
            entity_type="professor",
            merged_description="استاد ریاضی",
            confidence=0.97,
            source="llm_and_decider",
            reason="same professor",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            bpath = Path(tmpdir) / "backup.json"
            rpath = Path(tmpdir) / "report.md"

            stats = await apply_merges_with_backup(pool, [cluster], backup_path=bpath)
            self.assertEqual(stats["merged_clusters"], 1)
            self.assertEqual(stats["deleted_entities"], 3)
            self.assertEqual(list(pool.entities.keys()), [1])

            winner_edges = {e["claim_id"]: e["confidence"] for e in pool.edges}
            self.assertEqual(set(winner_edges.keys()), {100, 101, 102, 103, 104, 105})
            self.assertAlmostEqual(winner_edges[100], 0.95, places=3)

            write_review_report(
                rpath,
                total_before=4,
                clusters=[cluster],
                skipped_notes=[],
                applied=True,
                apply_stats=stats,
            )
            self.assertIn("دکتر فرنام", rpath.read_text(encoding="utf-8"))

            # Rollback must restore all 4 entities and all 7 exact edges/confidences
            rb = await rollback_from_backup(pool, bpath)
            self.assertEqual(rb["restored_entities"], 4)
            self.assertEqual(rb["restored_edges"], 7)
            self.assertEqual(set(pool.entities.keys()), {1, 2, 3, 4})
            restored_100 = next(e["confidence"] for e in pool.edges if e["entity_id"] == 1 and e["claim_id"] == 100)
            self.assertAlmostEqual(restored_100, 0.70, places=3)


if __name__ == "__main__":
    unittest.main()
