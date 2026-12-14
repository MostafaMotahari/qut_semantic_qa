"""
Unit tests for `embed_claims.py`.

Run with:
    .venv/bin/python -m unittest discover -s "one_time_scripts/Embed conversation claims" -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import aiohttp  # noqa: E402
from embed_claims import (  # noqa: E402
    EXPECTED_DIM,
    DibaEmbedBackfillClient,
    bulk_update_claim_embeddings,
    l2_normalize_rows,
    normalize_dsn,
    run_backfill,
    vector_to_pgvector,
)


class EmbedClaimsUnitTests(unittest.IsolatedAsyncioTestCase):
    def test_helpers(self) -> None:
        self.assertEqual(
            normalize_dsn("asyncpg://postgres:postgres@postgres:5432/datasets"),
            "postgresql://postgres:postgres@postgres:5432/datasets",
        )
        raw = [[3.0] + [0.0] * (EXPECTED_DIM - 1)]
        normed = l2_normalize_rows(raw)
        self.assertAlmostEqual(normed[0][0], 1.0, places=5)
        vec_norm = math.sqrt(sum(x * x for x in normed[0]))
        self.assertAlmostEqual(vec_norm, 1.0, places=5)
        lit = vector_to_pgvector(normed[0])
        self.assertTrue(lit.startswith("[1,0,"))

    async def test_embed_passages_splits_failing_batch_into_singletons(self) -> None:
        calls: list[list[str]] = []

        class _FakeResp:
            def __init__(self, status: int, body: dict):
                self.status = status
                self._body = body

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def text(self):
                return json.dumps(self._body)

        def fake_post(url, json=None, timeout=None):
            inputs = list((json or {}).get("input") or [])
            calls.append(inputs)
            if len(inputs) > 1:
                return _FakeResp(400, {"error": "batch overflow"})
            return _FakeResp(
                200,
                {
                    "data": [
                        {
                            "index": 0,
                            "embedding": [2.0] + [0.0] * (EXPECTED_DIM - 1),
                        }
                    ]
                },
            )

        async with aiohttp.ClientSession() as session:
            client = DibaEmbedBackfillClient(
                session,
                "http://diba-embed:8080/v1/embeddings",
                batch_size=4,
                concurrency=1,
            )
            with patch.object(session, "post", side_effect=fake_post):
                vecs = await client.embed_passages(["ادعای اول", "ادعای دوم"])

        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), EXPECTED_DIM)
        self.assertAlmostEqual(vecs[0][0], 1.0, places=5)
        self.assertEqual(calls[0], ["ادعای اول", "ادعای دوم"])

    async def test_bulk_update_and_run_backfill_resumable(self) -> None:
        updated_batches: list[tuple[str, tuple]] = []

        class _FakeTx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class _FakeConn:
            def __init__(self, state: dict):
                self.state = state

            def transaction(self):
                return _FakeTx()

            async def fetchval(self, sql: str):
                if "embedding IS NULL" in sql:
                    return sum(1 for r in self.state["rows"] if r["embedding"] is None)
                return len(self.state["rows"])

            async def fetch(self, sql: str, last_id: int, limit: int):
                pending = [
                    r for r in self.state["rows"]
                    if r["id"] > last_id and (not self.state["only_null"] or r["embedding"] is None)
                ]
                return pending[:limit]

            async def execute(self, sql: str, *params):
                updated_batches.append((sql, params))
                if "UPDATE conversationclaim" in sql:
                    for i in range(0, len(params), 2):
                        cid = int(params[i])
                        vec_lit = params[i + 1]
                        for r in self.state["rows"]:
                            if r["id"] == cid:
                                r["embedding"] = vec_lit

        class _FakeAcquire:
            def __init__(self, state: dict):
                self.state = state

            async def __aenter__(self):
                return _FakeConn(self.state)

            async def __aexit__(self, *args):
                return False

        class _FakePool:
            def __init__(self, state: dict):
                self.state = state

            def acquire(self):
                return _FakeAcquire(self.state)

            async def close(self):
                return None

        db_state = {
            "only_null": True,
            "rows": [
                {"id": 1, "claim_text": "ادعای ۱", "embedding": None},
                {"id": 2, "claim_text": "ادعای ۲", "embedding": "[already]"},
                {"id": 3, "claim_text": "ادعای ۳", "embedding": None},
            ],
        }

        async def _fake_create_pool(*args, **kwargs):
            return _FakePool(db_state)

        class _FakeGetResp:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class _FakePostResp:
            def __init__(self, n: int):
                self.status = 200
                self.n = n

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def text(self):
                return json.dumps(
                    {
                        "data": [
                            {"index": i, "embedding": [1.0] + [0.0] * (EXPECTED_DIM - 1)}
                            for i in range(self.n)
                        ]
                    }
                )

        with (
            patch("embed_claims.asyncpg.create_pool", side_effect=_fake_create_pool),
            patch("aiohttp.ClientSession.get", return_value=_FakeGetResp()),
            patch("aiohttp.ClientSession.post", side_effect=lambda url, json=None, timeout=None: _FakePostResp(len((json or {}).get("input") or []))),
        ):
            res = await run_backfill(
                database_url="postgresql://postgres:postgres@postgres:5432/datasets",
                diba_embed_url="http://diba-embed:8080/v1/embeddings",
                embed_batch_size=2,
                db_batch_size=10,
                concurrency=1,
                force=False,
                limit=None,
                dry_run=False,
                create_indexes=True,
            )

        self.assertEqual(res["processed"], 2)
        self.assertEqual(db_state["rows"][1]["embedding"], "[already]")
        self.assertIsNotNone(db_state["rows"][0]["embedding"])
        self.assertIsNotNone(db_state["rows"][2]["embedding"])
        # Verify bulk_update + 4 index statements ran
        self.assertTrue(any("UPDATE conversationclaim" in sql for sql, _ in updated_batches))
        self.assertTrue(any("idx_conversationclaim_embedding_hnsw" in sql for sql, _ in updated_batches))

        # Direct bulk_update_claim_embeddings sanity check
        await bulk_update_claim_embeddings(_FakeConn(db_state), [(1, [0.5] * EXPECTED_DIM)])


if __name__ == "__main__":
    unittest.main()
