"""
In-memory grounded catalog index & hybrid pre-linker for `ConversationEntity`
and `ConversationTopic`.

Provides sub-25ms Persian normalization, n-gram/token/fuzzy lexical matching,
Diba-Embed semantic scoring, topic tree expansion, and homonym ambiguity detection.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

from .embed_client import EmbedClient, cosine_similarity, l2_normalize
from .persian_norm import (
    QUERY_STOPWORDS,
    extract_query_ngrams,
    fuzzy_ratio,
    normalize_lookup_key,
    normalize_persian_text,
    normalize_topic_slug,
    significant_tokens,
    strip_academic_prefixes,
)
from .planner_schemas import AmbiguousGroup, ResolvedEntityRef

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


@dataclass(slots=True)
class CatalogEntityItem:
    id: int
    canonical_name: str
    entity_type: str | None
    description: str | None
    claim_count: int
    norm_name: str
    stem_name: str
    stem_tokens: tuple[str, ...]
    doc_hash: str
    stem_bigrams: frozenset[str] = field(default_factory=frozenset)
    embedding: list[float] | None = None


@dataclass(slots=True)
class CatalogTopicItem:
    id: int
    name: str
    description: str | None
    parent_id: int | None
    claim_count: int
    slug_words: str
    norm_desc: str
    doc_hash: str
    embedding: list[float] | None = None


@dataclass(slots=True)
class CandidateEntityMatch:
    entity: CatalogEntityItem
    lexical_score: float
    semantic_score: float
    combined_score: float
    matched_tokens: tuple[str, ...] = ()
    exact_span_hit: bool = False


@dataclass(slots=True)
class CandidateTopicMatch:
    topic: CatalogTopicItem
    lexical_score: float
    semantic_score: float
    combined_score: float


@dataclass(slots=True)
class GroundingResult:
    """Grounded entity and topic candidates extracted for a query."""

    query: str
    query_vector: list[float]
    candidate_entities: list[CandidateEntityMatch] = field(default_factory=list)
    candidate_topics: list[CandidateTopicMatch] = field(default_factory=list)
    ambiguous_groups: list[AmbiguousGroup] = field(default_factory=list)
    query_embed_ms: float = 0.0
    scoring_ms: float = 0.0
    elapsed_ms: float = 0.0

    @property
    def max_entity_score(self) -> float:
        return self.candidate_entities[0].combined_score if self.candidate_entities else 0.0

    @property
    def max_topic_score(self) -> float:
        return self.candidate_topics[0].combined_score if self.candidate_topics else 0.0


def _hash_doc(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _format_entity_doc(canonical_name: str, entity_type: str | None, description: str | None) -> str:
    head = f"{canonical_name} ({entity_type})" if entity_type else canonical_name
    return (f"{head}: {description}" if description else head)[:600]


def _format_topic_doc(name: str, description: str | None) -> str:
    readable = name.replace("_", " ")
    return (f"{readable}: {description}" if description else readable)[:600]


class CatalogIndex:
    """
    Async-safe TTL-cached catalog of `ConversationEntity` and `ConversationTopic`
    with optional disk-persisted Diba-Embed vectors.
    """

    def __init__(
        self,
        *,
        ttl_sec: int = 1800,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.ttl_sec = max(60, ttl_sec)
        resolved_dir = cache_dir or os.getenv("CATALOG_CACHE_DIR") or "/tmp/qut_rag_catalog_cache"
        self.cache_dir = Path(resolved_dir)
        self._lock = asyncio.Lock()
        self._loaded_at: float = 0.0

        self.entities: list[CatalogEntityItem] = []
        self.entities_by_id: dict[int, CatalogEntityItem] = {}
        self.entities_by_key: dict[str, list[CatalogEntityItem]] = {}

        self.topics: list[CatalogTopicItem] = []
        self.topics_by_id: dict[int, CatalogTopicItem] = {}
        self.topics_by_slug: dict[str, CatalogTopicItem] = {}
        self.topic_children: dict[int, list[int]] = {}

        self._entity_matrix: Any = None
        self._topic_matrix: Any = None
        self.last_load_stats: dict[str, Any] = {}

    @property
    def is_stale(self) -> bool:
        return (time.monotonic() - self._loaded_at) >= self.ttl_sec or not self._loaded_at

    def load_from_records(
        self,
        entity_rows: list[dict[str, Any]],
        topic_rows: list[dict[str, Any]],
        *,
        entity_embeddings: dict[int, list[float]] | None = None,
        topic_embeddings: dict[int, list[float]] | None = None,
    ) -> None:
        """Populate catalog in-memory structures directly from row dicts (useful for DB & tests)."""
        ent_items: list[CatalogEntityItem] = []
        ent_by_id: dict[int, CatalogEntityItem] = {}
        ent_by_key: dict[str, list[CatalogEntityItem]] = {}

        for row in entity_rows:
            eid = int(row["id"])
            cname = normalize_persian_text(str(row.get("canonical_name") or ""))
            if not cname:
                continue
            etype = (str(row.get("entity_type") or "").strip().lower()) or None
            desc = normalize_persian_text(row.get("description")) or None
            ccount = int(row.get("claim_count") or 0)
            norm_name = normalize_lookup_key(cname)
            stem_name = strip_academic_prefixes(cname)
            stem_toks = tuple(t for t in stem_name.split(" ") if len(t) >= 2 or t.isdigit())
            doc_str = _format_entity_doc(cname, etype, desc)
            emb = entity_embeddings.get(eid) if entity_embeddings else row.get("embedding")
            item = CatalogEntityItem(
                id=eid,
                canonical_name=cname,
                entity_type=etype,
                description=desc,
                claim_count=ccount,
                norm_name=norm_name,
                stem_name=stem_name,
                stem_tokens=stem_toks,
                doc_hash=_hash_doc(doc_str),
                stem_bigrams=frozenset(stem_name[i : i + 2] for i in range(max(0, len(stem_name) - 1))),
                embedding=l2_normalize(emb) if emb else None,
            )
            ent_items.append(item)
            ent_by_id[eid] = item
            for k in {norm_name, stem_name}:
                if k:
                    ent_by_key.setdefault(k, []).append(item)

        top_items: list[CatalogTopicItem] = []
        top_by_id: dict[int, CatalogTopicItem] = {}
        top_by_slug: dict[str, CatalogTopicItem] = {}
        children: dict[int, list[int]] = {}

        for row in topic_rows:
            tid = int(row["id"])
            slug = normalize_topic_slug(str(row.get("name") or ""))
            if not slug:
                continue
            desc = normalize_persian_text(row.get("description")) or None
            parent_id = int(row["parent_id"]) if row.get("parent_id") is not None else None
            ccount = int(row.get("claim_count") or 0)
            doc_str = _format_topic_doc(slug, desc)
            emb = topic_embeddings.get(tid) if topic_embeddings else row.get("embedding")
            t_item = CatalogTopicItem(
                id=tid,
                name=slug,
                description=desc,
                parent_id=parent_id,
                claim_count=ccount,
                slug_words=slug.replace("_", " "),
                norm_desc=normalize_lookup_key(desc),
                doc_hash=_hash_doc(doc_str),
                embedding=l2_normalize(emb) if emb else None,
            )
            top_items.append(t_item)
            top_by_id[tid] = t_item
            top_by_slug[slug] = t_item
            if parent_id is not None and parent_id != tid:
                children.setdefault(parent_id, []).append(tid)

        self.entities = ent_items
        self.entities_by_id = ent_by_id
        self.entities_by_key = ent_by_key
        self.topics = top_items
        self.topics_by_id = top_by_id
        self.topics_by_slug = top_by_slug
        self.topic_children = children
        self._rebuild_matrices()
        self._loaded_at = time.monotonic()

    def _rebuild_matrices(self) -> None:
        if np is None:
            self._entity_matrix = None
            self._topic_matrix = None
            return
        if self.entities and all(e.embedding for e in self.entities):
            self._entity_matrix = np.asarray([e.embedding for e in self.entities], dtype=np.float32)
        else:
            self._entity_matrix = None

        if self.topics and all(t.embedding for t in self.topics):
            self._topic_matrix = np.asarray([t.embedding for t in self.topics], dtype=np.float32)
        else:
            self._topic_matrix = None

    def _load_disk_vectors(self, kind: str) -> dict[int, tuple[str, list[float]]]:
        path = self.cache_dir / f"{kind}_vectors.json"
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            out: dict[int, tuple[str, list[float]]] = {}
            for k, v in raw.items():
                out[int(k)] = (str(v["h"]), [float(x) for x in v["v"]])
            return out
        except Exception:
            return {}

    def _save_disk_vectors(self, kind: str, items: list[CatalogEntityItem] | list[CatalogTopicItem]) -> None:
        self._save_disk_vectors_raw(
            kind,
            {it.id: (it.doc_hash, it.embedding) for it in items if it.embedding is not None},
        )

    def _save_disk_vectors_raw(self, kind: str, entries: dict[int, tuple[str, list[float]]]) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                str(eid): {"h": dh, "v": vec}
                for eid, (dh, vec) in entries.items()
                if vec is not None
            }
            tmp = self.cache_dir / f".{kind}_vectors.{os.getpid()}.tmp"
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, self.cache_dir / f"{kind}_vectors.json")
        except Exception:
            pass

    async def _acquire_embed_file_lock(self) -> int | None:
        """Acquire advisory cross-process file lock so worker forks share one cold embed pass."""
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            lock_path = self.cache_dir / ".catalog_embed.lock"

            def _lock() -> int:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
                fcntl.flock(fd, fcntl.LOCK_EX)
                return fd

            return await asyncio.to_thread(_lock)
        except Exception:
            return None

    @staticmethod
    def _release_embed_file_lock(fd: int | None) -> None:
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            os.close(fd)
        except Exception:
            pass

    async def ensure_loaded(
        self,
        conn: Any,
        embed_client: EmbedClient | None = None,
        *,
        force_refresh: bool = False,
        on_progress: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """Load entities & topics from PostgreSQL if empty or stale, embedding missing items."""
        if not force_refresh and not self.is_stale:
            stats = {
                "cache_hit": True,
                "db_load_ms": 0.0,
                "embed_missing_ms": 0.0,
                "embedded_entities_count": 0,
                "embedded_topics_count": 0,
                "total_entities": len(self.entities),
                "total_topics": len(self.topics),
            }
            self.last_load_stats = stats
            return stats

        async with self._lock:
            if not force_refresh and not self.is_stale:
                stats = {
                    "cache_hit": True,
                    "db_load_ms": 0.0,
                    "embed_missing_ms": 0.0,
                    "embedded_entities_count": 0,
                    "embedded_topics_count": 0,
                    "total_entities": len(self.entities),
                    "total_topics": len(self.topics),
                }
                self.last_load_stats = stats
                return stats

            t_db = time.monotonic()

            entity_rows = await conn.execute_query_dict(
                """
                SELECT
                    ce.id,
                    ce.canonical_name,
                    ce.entity_type,
                    ce.description,
                    COUNT(cec.id)::int AS claim_count
                FROM conversationentity AS ce
                LEFT JOIN conversationentityclaim AS cec ON cec.entity_id = ce.id
                GROUP BY ce.id, ce.canonical_name, ce.entity_type, ce.description
                ORDER BY ce.id ASC;
                """
            )
            topic_rows = await conn.execute_query_dict(
                """
                SELECT
                    ct.id,
                    ct.name,
                    ct.description,
                    ct.parent_id,
                    COUNT(ctc.id)::int AS claim_count
                FROM conversationtopic AS ct
                LEFT JOIN conversationtopicclaim AS ctc ON ctc.topic_id = ct.id
                GROUP BY ct.id, ct.name, ct.description, ct.parent_id
                ORDER BY ct.id ASC;
                """
            )

            def _partition_cached() -> tuple[
                dict[int, str],
                dict[int, list[float]],
                list[tuple[int, str, str]],
                dict[int, str],
                dict[int, list[float]],
                list[tuple[int, str, str]],
            ]:
                c_ent = self._load_disk_vectors("entities")
                c_top = self._load_disk_vectors("topics")
                e_hashes: dict[int, str] = {}
                e_vecs: dict[int, list[float]] = {}
                m_ent: list[tuple[int, str, str]] = []
                for row in entity_rows:
                    eid = int(row["id"])
                    cname = normalize_persian_text(str(row.get("canonical_name") or ""))
                    if not cname:
                        continue
                    etype = (str(row.get("entity_type") or "").strip().lower()) or None
                    desc = normalize_persian_text(row.get("description")) or None
                    doc = _format_entity_doc(cname, etype, desc)
                    dh = _hash_doc(doc)
                    e_hashes[eid] = dh
                    hit = c_ent.get(eid)
                    if hit and hit[0] == dh:
                        e_vecs[eid] = hit[1]
                    else:
                        m_ent.append((eid, dh, doc))

                t_hashes: dict[int, str] = {}
                t_vecs: dict[int, list[float]] = {}
                m_top: list[tuple[int, str, str]] = []
                for row in topic_rows:
                    tid = int(row["id"])
                    slug = normalize_topic_slug(str(row.get("name") or ""))
                    if not slug:
                        continue
                    desc = normalize_persian_text(row.get("description")) or None
                    doc = _format_topic_doc(slug, desc)
                    dh = _hash_doc(doc)
                    t_hashes[tid] = dh
                    hit = c_top.get(tid)
                    if hit and hit[0] == dh:
                        t_vecs[tid] = hit[1]
                    else:
                        m_top.append((tid, dh, doc))

                return e_hashes, e_vecs, m_ent, t_hashes, t_vecs, m_top

            ent_hashes, ent_vecs, missing_ent, top_hashes, top_vecs, missing_top = _partition_cached()

            db_load_ms = round((time.monotonic() - t_db) * 1000.0, 2)
            t_emb = time.monotonic()
            embedded_ent_cnt = 0
            embedded_top_cnt = 0

            if embed_client is not None and (missing_ent or missing_top):
                lock_fd = await self._acquire_embed_file_lock()
                try:
                    # Re-check disk cache after acquiring lock in case another worker just populated it
                    ent_hashes, ent_vecs, missing_ent, top_hashes, top_vecs, missing_top = _partition_cached()

                    async def _emit_prog(stage: str, done: int, total: int) -> None:
                        if on_progress is None:
                            return
                        info = {
                            "stage": stage,
                            "done": done,
                            "total": total,
                            "total_entities": len(entity_rows),
                            "total_topics": len(topic_rows),
                            "cache_dir": str(self.cache_dir),
                        }
                        res = on_progress(info)
                        if inspect.isawaitable(res):
                            await res

                    if missing_ent:
                        last_saved_idx = 0
                        total_m_ent = len(missing_ent)

                        async def _on_ent_batch(start: int, end: int, vecs_slice: list[list[float]]) -> None:
                            nonlocal last_saved_idx, embedded_ent_cnt
                            for (eid, _dh, _doc), vec in zip(missing_ent[start:end], vecs_slice):
                                ent_vecs[eid] = vec
                            embedded_ent_cnt = end
                            if (end - last_saved_idx) >= 64 or end == total_m_ent:
                                self._save_disk_vectors_raw(
                                    "entities",
                                    {k: (ent_hashes[k], v) for k, v in ent_vecs.items() if k in ent_hashes},
                                )
                                last_saved_idx = end
                            await _emit_prog("entities", end, total_m_ent)

                        await _emit_prog("entities", 0, total_m_ent)
                        try:
                            await embed_client.embed_texts(
                                [doc for _, _, doc in missing_ent],
                                is_query=False,
                                on_batch_done=_on_ent_batch,
                            )
                        except Exception:
                            if ent_vecs:
                                self._save_disk_vectors_raw(
                                    "entities",
                                    {k: (ent_hashes[k], v) for k, v in ent_vecs.items() if k in ent_hashes},
                                )

                    if missing_top:
                        last_saved_top = 0
                        total_m_top = len(missing_top)

                        async def _on_top_batch(start: int, end: int, vecs_slice: list[list[float]]) -> None:
                            nonlocal last_saved_top, embedded_top_cnt
                            for (tid, _dh, _doc), vec in zip(missing_top[start:end], vecs_slice):
                                top_vecs[tid] = vec
                            embedded_top_cnt = end
                            if (end - last_saved_top) >= 64 or end == total_m_top:
                                self._save_disk_vectors_raw(
                                    "topics",
                                    {k: (top_hashes[k], v) for k, v in top_vecs.items() if k in top_hashes},
                                )
                                last_saved_top = end
                            await _emit_prog("topics", end, total_m_top)

                        await _emit_prog("topics", 0, total_m_top)
                        try:
                            await embed_client.embed_texts(
                                [doc for _, _, doc in missing_top],
                                is_query=False,
                                on_batch_done=_on_top_batch,
                            )
                        except Exception:
                            if top_vecs:
                                self._save_disk_vectors_raw(
                                    "topics",
                                    {k: (top_hashes[k], v) for k, v in top_vecs.items() if k in top_hashes},
                                )
                finally:
                    self._release_embed_file_lock(lock_fd)

            embed_missing_ms = round((time.monotonic() - t_emb) * 1000.0, 2)
            self.load_from_records(
                entity_rows,
                topic_rows,
                entity_embeddings=ent_vecs,
                topic_embeddings=top_vecs,
            )

            stats = {
                "cache_hit": False,
                "db_load_ms": db_load_ms,
                "embed_missing_ms": embed_missing_ms,
                "disk_hits_entities": len(entity_rows) - len(missing_ent),
                "disk_hits_topics": len(topic_rows) - len(missing_top),
                "embedded_entities_count": embedded_ent_cnt,
                "embedded_topics_count": embedded_top_cnt,
                "total_entities": len(self.entities),
                "total_topics": len(self.topics),
                "cache_dir": str(self.cache_dir),
            }
            self.last_load_stats = stats
            return stats

    def expand_topic_ids(self, root_topic_ids: list[int]) -> list[int]:
        """Return BFS closure over `parent_id` child topics preserving order."""
        seen: set[int] = set()
        queue = list(root_topic_ids)
        ordered: list[int] = []
        while queue:
            tid = queue.pop(0)
            if tid in seen or tid not in self.topics_by_id:
                continue
            seen.add(tid)
            ordered.append(tid)
            queue.extend(self.topic_children.get(tid, []))
        return ordered

    def resolve_entity_ref(
        self,
        *,
        entity_id: int | None,
        canonical_name: str,
        entity_type: str | None = None,
    ) -> CatalogEntityItem | None:
        """Resolve an entity ID or canonical/stem name back to a live catalog item."""
        if entity_id is not None and entity_id in self.entities_by_id:
            return self.entities_by_id[entity_id]

        for key in (normalize_lookup_key(canonical_name), strip_academic_prefixes(canonical_name)):
            if not key:
                continue
            candidates = self.entities_by_key.get(key) or []
            if len(candidates) == 1:
                return candidates[0]
            if candidates and entity_type:
                typed = [c for c in candidates if c.entity_type == entity_type.lower()]
                if len(typed) == 1:
                    return typed[0]
                if typed:
                    return max(typed, key=lambda c: c.claim_count)
            if candidates:
                return max(candidates, key=lambda c: c.claim_count)
        return None

    def resolve_topic_ref(
        self,
        *,
        topic_id: int | None,
        topic_name: str,
    ) -> CatalogTopicItem | None:
        """Resolve a topic ID or slug back to a live catalog topic."""
        if topic_id is not None and topic_id in self.topics_by_id:
            return self.topics_by_id[topic_id]
        slug = normalize_topic_slug(topic_name)
        return self.topics_by_slug.get(slug)

    def _score_entity_vectors(self, query_vec: list[float]) -> dict[int, float]:
        if not query_vec or not self.entities:
            return {}
        if self._entity_matrix is not None and np is not None:
            q = np.asarray(query_vec, dtype=np.float32)
            sims = np.clip(self._entity_matrix @ q, 0.0, 1.0).tolist()
            return {e.id: s for e, s in zip(self.entities, sims)}
        return {
            e.id: max(0.0, cosine_similarity(query_vec, e.embedding))
            for e in self.entities
            if e.embedding is not None
        }

    def _score_entity_vectors_seq(self, query_vec: list[float]) -> list[float] | None:
        if not query_vec or not self.entities:
            return None
        if self._entity_matrix is not None and np is not None:
            q = np.asarray(query_vec, dtype=np.float32)
            return np.clip(self._entity_matrix @ q, 0.0, 1.0).tolist()
        return [
            max(0.0, cosine_similarity(query_vec, e.embedding)) if e.embedding is not None else 0.0
            for e in self.entities
        ]

    def _score_topic_vectors(self, query_vec: list[float]) -> dict[int, float]:
        if not query_vec or not self.topics:
            return {}
        if self._topic_matrix is not None and np is not None:
            q = np.asarray(query_vec, dtype=np.float32)
            sims = np.clip(self._topic_matrix @ q, 0.0, 1.0).tolist()
            return {t.id: s for t, s in zip(self.topics, sims)}
        return {
            t.id: max(0.0, cosine_similarity(query_vec, t.embedding))
            for t in self.topics
            if t.embedding is not None
        }

    def _score_topic_vectors_seq(self, query_vec: list[float]) -> list[float] | None:
        if not query_vec or not self.topics:
            return None
        if self._topic_matrix is not None and np is not None:
            q = np.asarray(query_vec, dtype=np.float32)
            return np.clip(self._topic_matrix @ q, 0.0, 1.0).tolist()
        return [
            max(0.0, cosine_similarity(query_vec, t.embedding)) if t.embedding is not None else 0.0
            for t in self.topics
        ]


def _has_word_boundary_match(haystack: str, needle: str) -> bool:
    """Equivalent to `re.search(rf'(?<!\\w){re.escape(needle)}(?!\\w)', haystack)` without regex overhead."""
    if not needle or needle not in haystack:
        return False
    n_len = len(needle)
    h_len = len(haystack)
    pos = 0
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            return False
        left_ok = idx == 0 or not (haystack[idx - 1].isalnum() or haystack[idx - 1] == "_")
        right_idx = idx + n_len
        right_ok = right_idx == h_len or not (haystack[right_idx].isalnum() or haystack[right_idx] == "_")
        if left_ok and right_ok:
            return True
        pos = idx + 1


def _score_entity_lexical(
    entity: CatalogEntityItem,
    norm_q: str,
    stem_q: str,
    ngrams: list[str],
    q_tokens: list[str],
    *,
    ngram_set: frozenset[str] | None = None,
    ngram_meta: list[tuple[str, int, frozenset[str]]] | None = None,
    q_tok_set: frozenset[str] | None = None,
) -> tuple[float, tuple[str, ...], bool]:
    """Compute lexical match score [0..1], matched tokens, and exact-span status."""
    best = 0.0
    exact_span = False

    if entity.norm_name and len(entity.norm_name) >= 2 and entity.norm_name in norm_q:
        if _has_word_boundary_match(norm_q, entity.norm_name):
            best = 1.0
            exact_span = True

    if best < 1.0 and entity.stem_name and len(entity.stem_name) >= 2 and entity.stem_name in stem_q:
        if _has_word_boundary_match(stem_q, entity.stem_name):
            best = max(best, 0.96)
            exact_span = True

    if best < 1.0:
        nset = ngram_set if ngram_set is not None else frozenset(ngrams)
        if entity.norm_name in nset or entity.stem_name in nset:
            best = 1.0
            exact_span = True

    tok_set = q_tok_set if q_tok_set is not None else frozenset(q_tokens)
    matched: tuple[str, ...] = ()
    if entity.stem_tokens and tok_set and any(t in tok_set for t in entity.stem_tokens):
        ent_toks = set(entity.stem_tokens)
        matched = tuple(t for t in q_tokens if t in ent_toks)
        # Coverage over entity's distinguishing words + penalty if entity has extra unseen words
        ent_cov = len(matched) / len(ent_toks)
        token_score = 0.72 + 0.20 * ent_cov
        if len(entity.stem_tokens) == len(matched):
            token_score = max(token_score, 0.95)
            exact_span = True
        best = max(best, token_score)

    if best < 0.92 and entity.stem_name:
        stem_name = entity.stem_name
        stem_len = len(stem_name)
        stem_bg = entity.stem_bigrams
        if not stem_bg and stem_len >= 2:
            stem_bg = frozenset(stem_name[i : i + 2] for i in range(stem_len - 1))
        meta = (
            ngram_meta
            if ngram_meta is not None
            else [(s, len(s), frozenset(s[i : i + 2] for i in range(max(0, len(s) - 1)))) for s in ngrams]
        )
        for span, span_len, span_bg in meta:
            # Exact lower bound: ratio >= 76% requires min_len >= 0.61 * max_len
            if span_len < stem_len:
                if span_len * 100 < 61 * stem_len:
                    continue
                min_len = span_len
            else:
                if stem_len * 100 < 61 * span_len:
                    continue
                min_len = stem_len
            if min_len >= 3 and span_bg and stem_bg:
                need_bg = max(1, (min_len // 3) - 1)
                if len(span_bg & stem_bg) < need_bg:
                    continue
            r = fuzzy_ratio(span, stem_name, normalized=True)
            if r >= 76.0:
                best = max(best, min(0.92, (r / 100.0) * 0.93))

    return round(best, 4), matched, exact_span


def _detect_ambiguous_groups(
    matches: list[CandidateEntityMatch],
    q_tokens: list[str],
) -> list[AmbiguousGroup]:
    """
    Detect genuine homonym / partial-name ambiguity (e.g. 'محمدی' matching multiple
    professors, or 'ریاضی' matching ریاضی 1 & ریاضی 2 without a disambiguating token).
    """
    groups: list[AmbiguousGroup] = []
    seen_sets: set[frozenset[int]] = set()

    # 1. Token-stem homonym check (e.g. surname or course base word matching >= 2 entities)
    for tok in q_tokens:
        if len(tok) < 3 or tok in QUERY_STOPWORDS:
            continue
        contenders = [
            m
            for m in matches
            if tok in m.entity.stem_tokens
            and m.combined_score >= 0.50
            and m.entity.claim_count >= 1
        ]
        if len(contenders) < 2:
            continue

        # Group by entity_type so a course and professor sharing a word aren't conflated
        by_type: dict[str, list[CandidateEntityMatch]] = {}
        for m in contenders:
            by_type.setdefault(m.entity.entity_type or "other", []).append(m)

        for _etype, typed in by_type.items():
            if len(typed) < 2:
                continue
            typed.sort(key=lambda m: (m.combined_score, m.entity.claim_count), reverse=True)
            top1, top2 = typed[0], typed[1]

            # If top1 matched an exact full span (e.g. user wrote "دکتر علی محمدی" or "ریاضی 1")
            # and top2 did NOT match all those tokens, top1 is unambiguous.
            if top1.exact_span_hit and not top2.exact_span_hit:
                continue
            if len(top1.matched_tokens) > len(top2.matched_tokens):
                continue
            if (top1.combined_score - top2.combined_score) >= 0.16 and top1.lexical_score >= 0.92:
                continue

            close = [
                m
                for m in typed[:6]
                if (top1.combined_score - m.combined_score) <= 0.18
            ]
            if len(close) >= 2:
                id_set = frozenset(m.entity.id for m in close)
                if id_set not in seen_sets:
                    seen_sets.add(id_set)
                    groups.append(
                        AmbiguousGroup(
                            mention=tok,
                            candidates=[
                                ResolvedEntityRef(
                                    entity_id=m.entity.id,
                                    canonical_name=m.entity.canonical_name,
                                    entity_type=m.entity.entity_type,
                                    role="subject",
                                    match_confidence=round(min(1.0, m.combined_score), 3),
                                )
                                for m in close
                            ],
                        )
                    )

    return groups


async def ground_query_candidates(
    query: str,
    catalog: CatalogIndex,
    *,
    embed_client: EmbedClient | None = None,
    query_vec: list[float] | None = None,
    history_entity_ids: list[int] | None = None,
    top_entities: int = 30,
    top_topics: int = 40,
) -> GroundingResult:
    """
    Pre-link user query against the grounded `CatalogIndex` using lexical n-grams,
    fuzzy similarity, and Diba-Embed cosine similarity.
    """
    t0 = time.monotonic()
    norm_q = normalize_lookup_key(query)
    stem_q = strip_academic_prefixes(query)
    ngrams = extract_query_ngrams(query, min_n=1, max_n=4)
    q_tokens = significant_tokens(query, min_len=2)

    t_emb = time.monotonic()
    q_vec = list(query_vec or [])
    if not q_vec and embed_client is not None:
        try:
            q_vec = await embed_client.embed_query(query)
        except Exception:
            q_vec = []
    query_embed_ms = round((time.monotonic() - t_emb) * 1000.0, 2)
    t_score = time.monotonic()

    ent_sims = catalog._score_entity_vectors_seq(q_vec) if q_vec else None
    top_sims = catalog._score_topic_vectors_seq(q_vec) if q_vec else None
    has_ent_vecs = ent_sims is not None and any(s > 0.0 for s in ent_sims)
    has_top_vecs = top_sims is not None and any(s > 0.0 for s in top_sims)
    history_set = set(history_entity_ids or [])

    ngram_set = frozenset(ngrams)
    ngram_meta = [(s, len(s), frozenset(s[i : i + 2] for i in range(max(0, len(s) - 1)))) for s in ngrams]
    q_tok_set = frozenset(q_tokens)
    long_q_tokens = [tok for tok in q_tokens if len(tok) >= 3]

    entity_matches: list[CandidateEntityMatch] = []
    for idx, ent in enumerate(catalog.entities):
        lex, matched_toks, exact_span = _score_entity_lexical(
            ent,
            norm_q,
            stem_q,
            ngrams,
            q_tokens,
            ngram_set=ngram_set,
            ngram_meta=ngram_meta,
            q_tok_set=q_tok_set,
        )
        sem = ent_sims[idx] if ent_sims is not None else 0.0
        exact_boost = 0.14 if exact_span else 0.0
        hist_boost = 0.08 if ent.id in history_set else 0.0
        if has_ent_vecs:
            combined = min(1.0, 0.58 * lex + 0.42 * sem + exact_boost + hist_boost)
        else:
            combined = min(1.0, lex + exact_boost + hist_boost)

        if combined >= 0.30 or ent.id in history_set:
            entity_matches.append(
                CandidateEntityMatch(
                    entity=ent,
                    lexical_score=lex,
                    semantic_score=round(sem, 4),
                    combined_score=round(combined, 4),
                    matched_tokens=matched_toks,
                    exact_span_hit=exact_span,
                )
            )

    entity_matches.sort(
        key=lambda m: (m.combined_score, m.lexical_score, m.entity.claim_count),
        reverse=True,
    )
    ambiguous_groups = _detect_ambiguous_groups(entity_matches[:50], q_tokens)

    scored_topics: list[tuple[float, int, int, float, float]] = []
    for idx, top in enumerate(catalog.topics):
        lex = 0.0
        if top.norm_desc:
            hits = sum(1 for t in q_tokens if t in top.norm_desc)
            if hits:
                lex = min(0.90, 0.45 + 0.20 * hits)
        if long_q_tokens and any(tok in top.slug_words for tok in long_q_tokens):
            lex = max(lex, 0.65)
        sem = top_sims[idx] if top_sims is not None else 0.0
        combined = min(1.0, (0.35 * lex + 0.65 * sem) if has_top_vecs else lex)
        scored_topics.append((round(combined, 4), top.claim_count, idx, round(lex, 4), round(sem, 4)))

    scored_topics.sort(key=lambda item: (item[0], item[1]), reverse=True)
    topic_matches = [
        CandidateTopicMatch(
            topic=catalog.topics[idx],
            lexical_score=lex_s,
            semantic_score=sem_s,
            combined_score=comb_s,
        )
        for comb_s, _cc, idx, lex_s, sem_s in scored_topics[:top_topics]
    ]

    return GroundingResult(
        query=query,
        query_vector=q_vec,
        candidate_entities=entity_matches[:top_entities],
        candidate_topics=topic_matches,
        ambiguous_groups=ambiguous_groups,
        query_embed_ms=query_embed_ms,
        scoring_ms=round((time.monotonic() - t_score) * 1000.0, 2),
        elapsed_ms=round((time.monotonic() - t0) * 1000, 2),
    )
