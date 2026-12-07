"""
Top-N entity retrieval using remote ParsBERT NER (CPU), RapidFuzz lexical matching,
and local Diba-Embed HTTP service (`http://diba-embed:8080/v1/embeddings`).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
from rapidfuzz import fuzz as rf_fuzz
from rapidfuzz import process as rf_process

from prompt_spec import normalize_lookup_key

DIBA_QUERY_PREFIX = "Instruct: Given a query, retrieve passages that answer it\nQuery: "
TURN_HEADER_RE = re.compile(r"^\[[^\]]+\]:\s*", flags=re.MULTILINE)
HASHTAG_RE = re.compile(r"#([\w\u200c]+)")


def clean_for_ner(text: str) -> str:
    """Strip `[turn | timestamp | sender]:` headers before NER and query construction."""
    return TURN_HEADER_RE.sub("", text).strip()


def head_tail_text(text: str, max_chars: int) -> str:
    """Keep head + tail of long conversation text within a character budget."""
    if len(text) <= max_chars:
        return text
    half = max(1, (max_chars - 24) // 2)
    return text[:half] + "\n...[truncated]...\n" + text[-half:]


def format_entity_doc(entity: dict[str, Any]) -> str:
    """Format a ConversationEntity dict for Diba-Embed passage vectorization."""
    name = str(entity.get("canonical_name") or "").strip()
    etype = str(entity.get("entity_type") or "").strip()
    desc = str(entity.get("description") or "").strip()
    head = f"{name} ({etype})" if etype else name
    doc = f"{head}: {desc}" if desc else head
    return doc[:800]


def _doc_hash(doc: str) -> str:
    return hashlib.sha1(doc.encode("utf-8")).hexdigest()[:16]


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(np.float32)
    arr = arr.astype(np.float32, copy=False)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


def resolve_embeddings_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if url.endswith("/v1/embeddings") or url.endswith("/v1/embedding"):
        return url
    if url.endswith("/v1"):
        return f"{url}/embeddings"
    return f"{url}/v1/embeddings"


def resolve_ner_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if url.endswith("/extract") or url.endswith("/v1/ner"):
        return url
    return f"{url}/extract"


class NerClient:
    """Async HTTP client for the CPU ParsBERT NER microservice."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        endpoint_url: str,
        *,
        concurrency: int = 2,
        timeout_sec: float = 60.0,
        required: bool = False,
    ) -> None:
        self.session = session
        self.endpoint_url = resolve_ner_url(endpoint_url)
        self.health_url = self.endpoint_url.rsplit("/", 1)[0] + "/health"
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)
        self.required = required

    async def wait_ready(self, max_wait_sec: float = 180.0) -> None:
        """Wait until the NER service reports healthy."""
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
            f"NER service at {self.health_url} did not become healthy within {max_wait_sec}s ({last_err})"
        )

    async def extract_spans(self, cleaned_text: str) -> list[str]:
        """Extract deduplicated entity spans and hashtags from cleaned conversation text."""
        if not cleaned_text:
            return []

        payload = {"text": cleaned_text}
        last_err: Exception | None = None

        for attempt in range(1, 4):
            try:
                async with self.semaphore:
                    async with self.session.post(
                        self.endpoint_url,
                        json=payload,
                        timeout=self.timeout,
                    ) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            spans = data.get("spans") or []
                            return [str(s) for s in spans if s]
                        body = await resp.text()
                        if resp.status in (502, 503, 504) and attempt < 3:
                            await asyncio.sleep(1.0 * attempt)
                            continue
                        raise RuntimeError(f"NER HTTP {resp.status}: {body[:300]}")
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    await asyncio.sleep(1.0 * attempt)

        if self.required and last_err is not None:
            raise last_err

        print(f"[WARNING] NER request failed ({last_err}); falling back to hashtags + Diba-Embed.")
        seen: set[str] = set()
        fallback: list[str] = []
        for ht in HASHTAG_RE.findall(cleaned_text):
            ht_clean = ht.replace("_", " ").replace("\u200c", " ").strip()
            nk = normalize_lookup_key(ht_clean)
            if len(nk) >= 2 and nk not in seen:
                seen.add(nk)
                fallback.append(ht_clean)
        return fallback


class DibaEmbedClient:
    """Async HTTP client for `diba-embed` (`llama.cpp:server /v1/embeddings`)."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        endpoint_url: str,
        *,
        batch_size: int = 16,
        concurrency: int = 2,
        timeout_sec: float = 120.0,
    ) -> None:
        self.session = session
        self.endpoint_url = resolve_embeddings_url(endpoint_url)
        self.base_url = self.endpoint_url.rsplit("/v1/", 1)[0]
        self.batch_size = max(1, batch_size)
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)

    async def wait_ready(self, max_wait_sec: float = 180.0) -> None:
        """Wait until `diba-embed` accepts an embedding request."""
        deadline = asyncio.get_running_loop().time() + max_wait_sec
        last_err = ""
        while asyncio.get_running_loop().time() < deadline:
            try:
                async with self.session.get(
                    f"{self.base_url}/health",
                    timeout=aiohttp.ClientTimeout(total=5.0),
                ) as resp:
                    if resp.status == 200:
                        return
                    last_err = f"health HTTP {resp.status}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(2.0)
        raise RuntimeError(
            f"Diba-Embed at {self.base_url} did not become healthy within {max_wait_sec}s ({last_err})"
        )

    async def _post_embeddings(self, texts: list[str]) -> np.ndarray:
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
                            import json

                            data = json.loads(body_text)
                            rows = data.get("data") or []
                            if len(rows) != len(texts):
                                raise ValueError(
                                    f"Expected {len(texts)} embeddings, got {len(rows)}"
                                )
                            if rows and "index" in rows[0]:
                                rows = sorted(rows, key=lambda r: int(r["index"]))
                            vecs = np.asarray(
                                [r["embedding"] for r in rows],
                                dtype=np.float32,
                            )
                            return _l2_normalize(vecs)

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

    async def _embed_batch_with_fallback(self, texts: list[str]) -> np.ndarray:
        try:
            return await self._post_embeddings(texts)
        except Exception:
            if len(texts) <= 1:
                # Last-resort shorter clip if a single long string overflowed llama.cpp batch
                shortened = [t[:400] for t in texts]
                if shortened != texts:
                    return await self._post_embeddings(shortened)
                raise

        # Split failing batch into individual items
        single_vecs: list[np.ndarray] = []
        for t in texts:
            try:
                single_vecs.append(await self._post_embeddings([t]))
            except Exception:
                single_vecs.append(await self._post_embeddings([t[:400]]))
        return np.vstack(single_vecs)

    async def embed_texts(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        if not texts:
            return np.empty((0, 1024), dtype=np.float32)

        inputs = [(DIBA_QUERY_PREFIX + t if is_query else t) for t in texts]
        chunks: list[np.ndarray] = []
        for i in range(0, len(inputs), self.batch_size):
            batch = inputs[i : i + self.batch_size]
            chunks.append(await self._embed_batch_with_fallback(batch))
        return np.vstack(chunks) if len(chunks) > 1 else chunks[0]

    async def embed_docs(self, docs: list[str]) -> np.ndarray:
        return await self.embed_texts(docs, is_query=False)

    async def embed_queries(self, queries: list[str]) -> np.ndarray:
        return await self.embed_texts(queries, is_query=True)


class EntityVectorIndex:
    """
    Async-safe in-memory entity catalog + L2-normalized Diba-Embed vector matrix
    with optional `.npz` disk cache so container restarts only embed new entities.
    """

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path
        self.lock = asyncio.Lock()
        self.entities: list[dict[str, Any]] = []
        self.entity_ids: set[int] = set()
        self.norm_names: list[str] = []
        self.doc_hashes: list[str] = []
        self.matrix: np.ndarray = np.empty((0, 1024), dtype=np.float32)
        self._dirty_adds = 0

    def _load_disk_cache(self) -> dict[int, tuple[str, np.ndarray]]:
        if not self.cache_path or not self.cache_path.exists():
            return {}
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                ids = data["ids"]
                hashes = data["hashes"]
                vectors = data["vectors"]
            cached: dict[int, tuple[str, np.ndarray]] = {}
            for eid, h, vec in zip(ids.tolist(), hashes.tolist(), vectors):
                cached[int(eid)] = (str(h), vec.astype(np.float32))
            return cached
        except Exception as exc:
            print(f"[WARNING] Ignoring unreadable embedding cache {self.cache_path}: {exc}")
            return {}

    def save_disk_cache(self) -> None:
        if not self.cache_path or not self.entities or self.matrix.size == 0:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_name(f".{self.cache_path.name}.{os.getpid()}.tmp.npz")
        ids_arr = np.asarray([int(e["id"]) for e in self.entities], dtype=np.int64)
        hashes_arr = np.asarray(self.doc_hashes)
        try:
            with open(tmp_path, "wb") as fh:
                np.savez(fh, ids=ids_arr, hashes=hashes_arr, vectors=self.matrix)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.cache_path)
            self._dirty_adds = 0
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    async def initialize(
        self,
        entities: list[dict[str, Any]],
        embed_client: DibaEmbedClient,
    ) -> None:
        """Load initial entities, reuse disk cache where valid, and embed missing rows."""
        cached = self._load_disk_cache()
        ordered_entities = sorted(entities, key=lambda e: int(e["id"]))

        docs: list[str] = []
        hashes: list[str] = []
        missing_indices: list[int] = []
        missing_docs: list[str] = []
        vectors_out: list[np.ndarray | None] = []

        for idx, ent in enumerate(ordered_entities):
            eid = int(ent["id"])
            doc = format_entity_doc(ent)
            dh = _doc_hash(doc)
            docs.append(doc)
            hashes.append(dh)
            hit = cached.get(eid)
            if hit is not None and hit[0] == dh and hit[1].ndim == 1:
                vectors_out.append(hit[1])
            else:
                vectors_out.append(None)
                missing_indices.append(idx)
                missing_docs.append(doc)

        if missing_docs:
            print(
                f"Embedding {len(missing_docs):,} / {len(ordered_entities):,} entities "
                f"via Diba-Embed (cache hits={len(ordered_entities) - len(missing_docs):,})..."
            )
            new_vecs = await embed_client.embed_docs(missing_docs)
            for idx, vec in zip(missing_indices, new_vecs):
                vectors_out[idx] = vec
        elif ordered_entities:
            print(
                f"Loaded all {len(ordered_entities):,} entity embeddings from cache "
                f"({self.cache_path})."
            )

        async with self.lock:
            self.entities = [dict(e) for e in ordered_entities]
            self.entity_ids = {int(e["id"]) for e in ordered_entities}
            self.norm_names = [
                normalize_lookup_key(str(e.get("canonical_name") or ""))
                for e in ordered_entities
            ]
            self.doc_hashes = hashes
            if vectors_out:
                stacked = np.vstack([v for v in vectors_out if v is not None]).astype(np.float32)
                self.matrix = _l2_normalize(stacked)
            else:
                self.matrix = np.empty((0, 1024), dtype=np.float32)

            if missing_docs:
                self.save_disk_cache()

    async def add_entities(
        self,
        new_entities: list[dict[str, Any]],
        embed_client: DibaEmbedClient,
    ) -> None:
        """Embed newly created entities and append them to the live vector index."""
        if not new_entities:
            return

        async with self.lock:
            to_embed = [e for e in new_entities if int(e["id"]) not in self.entity_ids]
        if not to_embed:
            return

        docs = [format_entity_doc(e) for e in to_embed]
        hashes = [_doc_hash(d) for d in docs]
        new_vecs = await embed_client.embed_docs(docs)

        async with self.lock:
            actually_new: list[tuple[dict[str, Any], str, np.ndarray]] = []
            for ent, dh, vec in zip(to_embed, hashes, new_vecs):
                eid = int(ent["id"])
                if eid not in self.entity_ids:
                    actually_new.append((dict(ent), dh, vec))
            if not actually_new:
                return

            add_vecs = np.vstack([item[2] for item in actually_new]).astype(np.float32)
            for ent, dh, _ in actually_new:
                self.entity_ids.add(int(ent["id"]))
                self.entities.append(ent)
                self.norm_names.append(
                    normalize_lookup_key(str(ent.get("canonical_name") or ""))
                )
                self.doc_hashes.append(dh)

            if self.matrix.size == 0:
                self.matrix = _l2_normalize(add_vecs)
            else:
                self.matrix = np.vstack([self.matrix, _l2_normalize(add_vecs)])

            self._dirty_adds += len(actually_new)
            if self._dirty_adds >= 25:
                self.save_disk_cache()

    async def retrieve_top_n(
        self,
        conv_text: str,
        top_n: int,
        ner_client: NerClient,
        embed_client: DibaEmbedClient,
    ) -> tuple[list[dict[str, Any]], bool, list[str]]:
        """
        Retrieve Top-N candidate entities for `conv_text` using:
          1. ParsBERT NER spans + RapidFuzz + exact normalized substring matching
          2. Diba-Embed cosine similarity (head/tail transcript + NER spans)
        Returns `(ranked_entities, used_full_catalog, ner_spans)`.
        """
        async with self.lock:
            ents_snap = list(self.entities)
            norms_snap = list(self.norm_names)
            matrix_snap = self.matrix

        if top_n <= 0:
            return [], False, []
        if len(ents_snap) <= top_n:
            return ents_snap, True, []

        cleaned = clean_for_ner(conv_text)
        ner_spans = await ner_client.extract_spans(cleaned)
        n = len(ents_snap)

        # 1. Exact substring + RapidFuzz lexical score
        lex = np.zeros(n, dtype=np.float32)
        norm_conv = normalize_lookup_key(cleaned)
        for idx, nk in enumerate(norms_snap):
            if len(nk) >= 3 and nk in norm_conv:
                lex[idx] = 1.0

        for sp in ner_spans[:20]:
            nsp = normalize_lookup_key(sp)
            if len(nsp) < 2:
                continue
            for _match_str, score, idx in rf_process.extract(
                nsp,
                norms_snap,
                scorer=rf_fuzz.WRatio,
                score_cutoff=72.0,
                limit=10,
            ):
                s01 = float(score) / 100.0
                if s01 > lex[idx]:
                    lex[idx] = s01

        # 2. Diba-Embed semantic retrieval
        queries = [head_tail_text(cleaned or conv_text, 1200)]
        if ner_spans:
            queries.append(" ، ".join(ner_spans[:25]))
        q_vecs = await embed_client.embed_queries(queries)

        if matrix_snap.shape[0] == n and q_vecs.shape[0] > 0:
            sims = np.clip((q_vecs @ matrix_snap.T).max(axis=0), 0.0, 1.0)
        else:
            sims = np.zeros(n, dtype=np.float32)

        # 3. Fusion ranking (exact match boost + semantic/lexical blend)
        exact_boost = np.where(lex >= 0.99, 0.25, 0.0)
        combined = 0.55 * sims + 0.45 * lex + exact_boost
        top_k = min(top_n, n)
        top_indices = np.argpartition(combined, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(combined[top_indices])[::-1]]

        return [ents_snap[int(i)] for i in top_indices], False, ner_spans
