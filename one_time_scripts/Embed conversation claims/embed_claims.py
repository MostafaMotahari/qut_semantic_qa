"""
Populate `conversationclaim.embedding` from `conversationclaim.claim_text`
using the `diba-embed` service (`http://diba-embed:8080/v1/embeddings`) over
the shared `infra` Docker network.

Note: `claim_text` rows are document passages, so they are embedded WITHOUT
`DIBA_QUERY_PREFIX` (per `client/docs/backend/README.md`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import aiohttp
import asyncpg

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

SCRIPT_DIR = Path(__file__).resolve().parent
if load_dotenv is not None and (SCRIPT_DIR / ".env").exists():
    load_dotenv(dotenv_path=SCRIPT_DIR / ".env", override=False)

EXPECTED_DIM = 1024
DEFAULT_DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@postgres:5432/datasets",
)
DEFAULT_DIBA_EMBED_URL = os.getenv(
    "DIBA_EMBED_URL",
    "http://diba-embed:8080/v1/embeddings",
)
DEFAULT_EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))
DEFAULT_DB_BATCH_SIZE = int(os.getenv("DB_BATCH_SIZE", "256"))
DEFAULT_CONCURRENCY = int(os.getenv("EMBED_CONCURRENCY", "2"))
DEFAULT_TIMEOUT_SEC = float(os.getenv("EMBED_TIMEOUT_SEC", "120"))
DEFAULT_MAX_CHARS = int(os.getenv("MAX_CLAIM_CHARS", "3000"))

INDEX_SQL_STATEMENTS = (
    """
    CREATE INDEX IF NOT EXISTS idx_conversationclaim_embedding_hnsw
        ON conversationclaim
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cec_entity_conf_claim
        ON conversationentityclaim (entity_id, confidence, claim_id);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cec_claim_entity_conf
        ON conversationentityclaim (claim_id, entity_id, confidence);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ctc_topic_conf_claim
        ON conversationtopicclaim (topic_id, confidence, claim_id);
    """,
)


def normalize_dsn(dsn: str) -> str:
    """Normalize asyncpg connection string (`asyncpg://` -> `postgresql://`)."""
    cleaned = dsn.strip()
    if cleaned.startswith("asyncpg://"):
        return "postgresql://" + cleaned.removeprefix("asyncpg://")
    return cleaned


def resolve_embeddings_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if url.endswith("/v1/embeddings") or url.endswith("/v1/embedding"):
        return url
    if url.endswith("/v1"):
        return f"{url}/embeddings"
    return f"{url}/v1/embeddings"


def l2_normalize_rows(rows: list[list[float]]) -> list[list[float]]:
    """L2-normalize a 2D `(N, D)` embedding batch safely (uses NumPy when available)."""
    if not rows:
        return []
    if np is not None:
        arr = np.asarray(rows, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != EXPECTED_DIM:
            raise ValueError(f"Expected shape (N, {EXPECTED_DIM}), got {arr.shape}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (arr / norms).tolist()

    out: list[list[float]] = []
    for vec in rows:
        if len(vec) != EXPECTED_DIM:
            raise ValueError(f"Expected {EXPECTED_DIM} dims, got {len(vec)}")
        norm = math.sqrt(sum(float(v) * float(v) for v in vec))
        denom = norm if norm > 1e-12 else 1.0
        out.append([float(v) / denom for v in vec])
    return out


def vector_to_pgvector(vec: list[float]) -> str:
    """Format a 1D embedding vector into pgvector text literal `[x1,x2,...]`."""
    return "[" + ",".join(f"{float(v):.8g}" for v in vec) + "]"


class DibaEmbedBackfillClient:
    """Async HTTP client for `diba-embed` (`llama.cpp:server /v1/embeddings`)."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        endpoint_url: str,
        *,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        concurrency: int = DEFAULT_CONCURRENCY,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> None:
        self.session = session
        self.endpoint_url = resolve_embeddings_url(endpoint_url)
        self.health_url = self.endpoint_url.rsplit("/v1/", 1)[0] + "/health"
        self.batch_size = max(1, batch_size)
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)
        self.max_chars = max(200, max_chars)

    async def wait_ready(self, max_wait_sec: float = 240.0) -> None:
        """Poll `diba-embed` `/health` until the model is loaded and ready."""
        deadline = asyncio.get_running_loop().time() + max_wait_sec
        last_err = ""
        while asyncio.get_running_loop().time() < deadline:
            try:
                async with self.session.get(
                    self.health_url,
                    timeout=aiohttp.ClientTimeout(total=5.0),
                ) as resp:
                    if resp.status == 200:
                        return
                    last_err = f"HTTP {resp.status}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(2.0)
        raise RuntimeError(
            f"diba-embed at {self.health_url} did not become healthy within {max_wait_sec:.0f}s ({last_err})"
        )

    async def _post_embeddings(self, texts: list[str]) -> list[list[float]]:
        payload = {"input": texts}
        last_err: Exception | None = None

        for attempt in range(1, 4):
            try:
                async with self.semaphore:
                    async with self.session.post(
                        self.endpoint_url,
                        json=payload,
                        timeout=self.timeout,
                    ) as resp:
                        body_text = await resp.text()
                        if resp.status == 200:
                            data = json.loads(body_text)
                            rows = data.get("data") or []
                            if len(rows) != len(texts):
                                raise ValueError(
                                    f"Expected {len(texts)} embeddings, got {len(rows)}"
                                )
                            if rows and "index" in rows[0]:
                                rows = sorted(rows, key=lambda r: int(r["index"]))
                            raw_vecs = [[float(x) for x in r["embedding"]] for r in rows]
                            return l2_normalize_rows(raw_vecs)

                        if resp.status in (502, 503, 504) and attempt < 3:
                            await asyncio.sleep(1.5 * attempt)
                            continue
                        raise RuntimeError(f"Diba-Embed HTTP {resp.status}: {body_text[:300]}")
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    await asyncio.sleep(1.5 * attempt)

        assert last_err is not None
        raise last_err

    async def _embed_chunk_with_fallback(self, texts: list[str]) -> list[list[float]]:
        clipped = [t[: self.max_chars] for t in texts]
        try:
            return await self._post_embeddings(clipped)
        except Exception:
            if len(clipped) <= 1:
                shorter = [t[:800] for t in clipped]
                if shorter != clipped:
                    return await self._post_embeddings(shorter)
                raise

        # Split failing batch into single items so one long/weird string won't fail the batch
        single_vecs: list[list[float]] = []
        for t in clipped:
            try:
                single_vecs.extend(await self._post_embeddings([t]))
            except Exception:
                single_vecs.extend(await self._post_embeddings([t[:800]]))
        return single_vecs

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed document passages concurrently in `batch_size` slices."""
        if not texts:
            return []

        slices = [
            texts[i : i + self.batch_size]
            for i in range(0, len(texts), self.batch_size)
        ]
        results = await asyncio.gather(
            *[self._embed_chunk_with_fallback(s) for s in slices]
        )
        merged: list[list[float]] = []
        for chunk in results:
            merged.extend(chunk)
        return merged


async def fetch_claim_batch(
    conn: Any,
    *,
    last_id: int,
    limit: int,
    force: bool,
) -> list[dict[str, Any]]:
    """Fetch next keyset batch of claims ordered by `id ASC`."""
    where_null = "" if force else "AND embedding IS NULL"
    rows = await conn.fetch(
        f"""
        SELECT id, claim_text
        FROM conversationclaim
        WHERE id > $1
          AND claim_text IS NOT NULL
          AND BTRIM(claim_text) <> ''
          {where_null}
        ORDER BY id ASC
        LIMIT $2;
        """,
        last_id,
        limit,
    )
    return [{"id": int(r["id"]), "claim_text": str(r["claim_text"]).strip()} for r in rows]


async def bulk_update_claim_embeddings(
    conn: Any,
    items: list[tuple[int, list[float]]],
) -> None:
    """Persist `(claim_id, embedding)` pairs in one transactional VALUES update."""
    if not items:
        return
    values: list[str] = []
    params: list[Any] = []
    for claim_id, vec in items:
        p1 = len(params) + 1
        p2 = p1 + 1
        values.append(f"(${p1}::int, ${p2}::vector)")
        params.extend([claim_id, vector_to_pgvector(vec)])

    sql = f"""
        UPDATE conversationclaim AS cc
        SET embedding = v.embedding
        FROM (
            VALUES {", ".join(values)}
        ) AS v(id, embedding)
        WHERE cc.id = v.id;
    """
    await conn.execute(sql, *params)


async def create_claim_indexes(pool: asyncpg.Pool) -> None:
    """Create HNSW vector & graph join indexes on `conversationclaim` tables."""
    print("Creating HNSW & composite indexes on PostgreSQL...")
    async with pool.acquire() as conn:
        for stmt in INDEX_SQL_STATEMENTS:
            await conn.execute(stmt)
    print("Indexes created/verified successfully.")


async def run_backfill(
    *,
    database_url: str,
    diba_embed_url: str,
    embed_batch_size: int,
    db_batch_size: int,
    concurrency: int,
    force: bool,
    limit: int | None,
    dry_run: bool,
    create_indexes: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    pool = await asyncpg.create_pool(dsn=normalize_dsn(database_url), min_size=1, max_size=4)

    try:
        async with pool.acquire() as conn:
            total_claims = int(await conn.fetchval("SELECT COUNT(*) FROM conversationclaim;"))
            pending_claims = int(
                await conn.fetchval(
                    "SELECT COUNT(*) FROM conversationclaim WHERE claim_text IS NOT NULL AND BTRIM(claim_text) <> ''"
                    + ("" if force else " AND embedding IS NULL")
                    + ";"
                )
            )
            target_total = min(pending_claims, limit) if limit else pending_claims
            print(
                f"ConversationClaim total={total_claims:,} | target_to_embed={target_total:,} "
                f"(force={force}, dry_run={dry_run})"
            )

        if target_total == 0:
            if create_indexes and not dry_run:
                await create_claim_indexes(pool)
            return {"processed": 0, "target_total": 0, "elapsed_sec": 0.0}

        processed = 0
        last_id = 0

        async with aiohttp.ClientSession() as session:
            embed_client = DibaEmbedBackfillClient(
                session,
                diba_embed_url,
                batch_size=embed_batch_size,
                concurrency=concurrency,
            )
            print(f"Waiting for diba-embed at {embed_client.health_url}...")
            await embed_client.wait_ready()
            print("diba-embed is ready. Starting embedding backfill...")

            while True:
                remaining = (limit - processed) if limit is not None else db_batch_size
                if remaining <= 0:
                    break
                fetch_n = min(db_batch_size, remaining)

                async with pool.acquire() as conn:
                    rows = await fetch_claim_batch(
                        conn, last_id=last_id, limit=fetch_n, force=force
                    )

                if not rows:
                    break

                last_id = rows[-1]["id"]
                texts = [r["claim_text"] for r in rows]
                vectors = await embed_client.embed_passages(texts)

                if not dry_run:
                    pairs = [(r["id"], vec) for r, vec in zip(rows, vectors)]
                    async with pool.acquire() as conn:
                        async with conn.transaction():
                            await bulk_update_claim_embeddings(conn, pairs)

                processed += len(rows)
                elapsed = max(0.001, time.monotonic() - t0)
                rate = processed / elapsed
                eta_sec = (target_total - processed) / rate if rate > 0 and target_total > processed else 0.0
                pct = (processed / target_total) * 100.0 if target_total > 0 else 100.0
                print(
                    f"[{pct:5.1f}%] Embedded {processed:,}/{target_total:,} claims "
                    f"(last_id={last_id}, {rate:.1f} claims/s, ETA={eta_sec:.0f}s)"
                    + (" [DRY-RUN]" if dry_run else "")
                )

        if create_indexes and not dry_run:
            await create_claim_indexes(pool)

        total_elapsed = round(time.monotonic() - t0, 2)
        print(f"Completed: {processed:,} claims processed in {total_elapsed}s.")
        return {
            "processed": processed,
            "target_total": target_total,
            "elapsed_sec": total_elapsed,
        }
    finally:
        await pool.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Populate `conversationclaim.embedding` via `diba-embed` container."
    )
    parser.add_argument("--database-url", type=str, default=DEFAULT_DATABASE_URL)
    parser.add_argument("--diba-embed-url", type=str, default=DEFAULT_DIBA_EMBED_URL)
    parser.add_argument("--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE)
    parser.add_argument("--db-batch-size", type=int, default=DEFAULT_DB_BATCH_SIZE)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--force", action="store_true", help="Re-embed all claims, including non-NULL rows.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N claims.")
    parser.add_argument("--dry-run", action="store_true", help="Compute embeddings without writing to DB.")
    parser.add_argument(
        "--create-indexes",
        action="store_true",
        help="Create HNSW and composite entity/topic indexes after populating embeddings.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(
        run_backfill(
            database_url=args.database_url,
            diba_embed_url=args.diba_embed_url,
            embed_batch_size=args.embed_batch_size,
            db_batch_size=args.db_batch_size,
            concurrency=args.concurrency,
            force=args.force,
            limit=args.limit,
            dry_run=args.dry_run,
            create_indexes=args.create_indexes,
        )
    )


if __name__ == "__main__":
    main()
