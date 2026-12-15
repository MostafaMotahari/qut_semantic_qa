"""
Async client for Diba-Embed (`/v1/embeddings`) with asymmetric query prefixing
and pure-Python / NumPy L2 normalization.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from typing import Any, Callable

import aiohttp

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

DIBA_QUERY_PREFIX = "Instruct: Given a query, retrieve passages that answer it\nQuery: "


def l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalize a single float vector safely."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [float(v) for v in vec]
    return [float(v) / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity for two L2-normalized (or unnormalized) vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    if np is not None:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        return float(np.dot(va, vb) / denom) if denom > 1e-12 else 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 1e-12 and nb > 1e-12 else 0.0


def _build_embed_endpoints(base_url: str) -> list[str]:
    clean = base_url.rstrip("/")
    if clean.endswith("/v1/embeddings"):
        prefix = clean[: -len("/v1/embeddings")]
        return [clean, f"{prefix}/v1/embedding"]
    if clean.endswith("/v1/embedding"):
        prefix = clean[: -len("/v1/embedding")]
        return [clean, f"{prefix}/v1/embeddings"]
    if clean.endswith("/v1"):
        return [f"{clean}/embeddings", f"{clean}/embedding"]
    return [f"{clean}/v1/embeddings", f"{clean}/v1/embedding", clean]


def _build_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        key = api_key.strip()
        headers["Authorization"] = key if key.startswith("Bearer ") else f"Bearer {key}"
        headers["X-API-Key"] = key.removeprefix("Bearer ").strip()
    return headers


class EmbedClient:
    """Async HTTP client for `diba-embed` supporting single queries and batch docs."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        endpoint_url: str,
        *,
        api_key: str | None = None,
        batch_size: int = 8,
        timeout_sec: float = 120.0,
    ) -> None:
        self.session = session
        self.endpoints = _build_embed_endpoints(endpoint_url)
        self.headers = _build_headers(api_key)
        self.batch_size = max(1, batch_size)
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)

    async def embed_texts(
        self,
        texts: list[str],
        *,
        is_query: bool,
        on_batch_done: Callable[[int, int, list[list[float]]], Any] | None = None,
    ) -> list[list[float]]:
        """Embed a list of texts, applying `DIBA_QUERY_PREFIX` when `is_query=True`."""
        if not texts:
            return []
        formatted = [(DIBA_QUERY_PREFIX + t if is_query else t) for t in texts]
        vectors: list[list[float]] = []
        total = len(formatted)

        for start in range(0, total, self.batch_size):
            batch = formatted[start : start + self.batch_size]
            batch_vecs = await self._embed_batch_with_fallback(batch)
            vectors.extend(batch_vecs)
            if on_batch_done is not None:
                res = on_batch_done(start, start + len(batch), batch_vecs)
                if inspect.isawaitable(res):
                    await res
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        """Embed one search query with `DIBA_QUERY_PREFIX`."""
        vecs = await self.embed_texts([query], is_query=True)
        return vecs[0] if vecs else []

    async def _embed_batch_with_fallback(self, batch: list[str]) -> list[list[float]]:
        try:
            return await self._post_embeddings(batch)
        except Exception:
            if len(batch) <= 1:
                clipped = [t[:450] for t in batch]
                if clipped != batch:
                    return await self._post_embeddings(clipped)
                raise

        # Bisect failing batches first (e.g. 8 -> 4 -> 2 -> 1) instead of jumping straight to 1-by-1
        if len(batch) > 2:
            mid = len(batch) // 2
            left = await self._embed_batch_with_fallback(batch[:mid])
            right = await self._embed_batch_with_fallback(batch[mid:])
            return left + right

        out: list[list[float]] = []
        for item in batch:
            try:
                out.extend(await self._post_embeddings([item]))
            except Exception:
                out.extend(await self._post_embeddings([item[:450]]))
        return out

    async def _post_embeddings(self, inputs: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"input": inputs}
        last_err: Exception | None = None
        max_attempts = 1 if len(inputs) > 1 else 2

        for endpoint in self.endpoints:
            hit_404 = False
            for attempt in range(1, max_attempts + 1):
                try:
                    async with self.session.post(
                        endpoint,
                        json=payload,
                        headers=self.headers,
                        timeout=self.timeout,
                    ) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            rows = data.get("data") or []
                            if len(rows) != len(inputs):
                                raise ValueError(
                                    f"Expected {len(inputs)} embeddings, got {len(rows)}"
                                )
                            if rows and "index" in rows[0]:
                                rows = sorted(rows, key=lambda r: int(r["index"]))
                            return [l2_normalize(r["embedding"]) for r in rows]
                        if resp.status == 404:
                            last_err = RuntimeError(f"HTTP 404 on {endpoint}")
                            hit_404 = True
                            break
                        body = await resp.text()
                        if resp.status in (502, 503, 504) and attempt < max_attempts:
                            await asyncio.sleep(0.75)
                            continue
                        raise RuntimeError(f"HTTP {resp.status} from {endpoint}: {body[:250]}")
                except Exception as exc:
                    last_err = exc
                    if attempt < max_attempts:
                        await asyncio.sleep(0.5)
            # Only probe alternate endpoint paths (/v1/embedding) when /v1/embeddings returned 404
            if not hit_404:
                break

        assert last_err is not None
        raise last_err
