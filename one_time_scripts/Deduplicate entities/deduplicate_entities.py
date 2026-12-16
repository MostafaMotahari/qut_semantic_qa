"""
Database-wide `ConversationEntity` Deduplication & Merging Engine.

Pipeline:
  Stage 0: Load `conversationentity`, `conversationentityclaim`, and top sample claims from PostgreSQL
  Stage 1: Type-safe deterministic normalization & unambiguous clustering (`Tier 1 Auto-Safe`)
  Stage 2: Multi-signal blocking (surname/stem, character trigrams, RapidFuzz, optional Diba-Embed cosine)
  Stage 3: Structured LLM Verification (`/v1/chat/completions` e.g. Gemini) and/or
           Calibrated Decider Pruning (`/v1/systemone` or `/v1beta/decisions` e.g. `gemini-decision-1`, `jev`, `mizan`)
  Stage 4: Pre-merge JSON backup + atomic PostgreSQL edge reconciliation (`MAX(confidence)`) & `--rollback`
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

if load_dotenv is not None and (SCRIPT_DIR / ".env").exists():
    load_dotenv(dotenv_path=SCRIPT_DIR / ".env", override=False)

from persian_entity_norm import (  # noqa: E402
    PERSON_TYPES,
    STRICT_PERSON_TYPES,
    char_trigrams,
    entity_type_priority,
    extract_facility_prefix,
    extract_numbers,
    fuzzy_similarity,
    normalize_entity_type,
    normalize_lookup_key,
    normalize_persian_text,
    parse_person_name,
    safe_type_aware_stem,
    strip_course_prefixes,
    types_compatible,
)
from verifiers import (  # noqa: E402
    DeciderPruner,
    EntityNode,
    LLMClusterVerifier,
    MergeCluster,
    select_winner_node,
)

DEFAULT_DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@postgres:5432/datasets",
)
DEFAULT_LLM_URL = os.getenv("LLM_URL", "http://llm-proxy:8000/v1/chat/completions")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "auto")
DEFAULT_DECIDER_URL = os.getenv("DECIDER_URL", "http://llm-proxy:8000/v1/systemone")
DEFAULT_DECIDER_MODEL = os.getenv("DECIDER_MODEL", "auto")
DEFAULT_DECIDER_QUESTION_TYPE = os.getenv("DECIDER_QUESTION_TYPE", "choice")
DEFAULT_MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.90"))
DEFAULT_RUNS_DIR = os.getenv("RUNS_DIR", str(SCRIPT_DIR / "runs"))


def normalize_dsn(dsn: str) -> str:
    cleaned = dsn.strip()
    if cleaned.startswith("asyncpg://"):
        return "postgresql://" + cleaned.removeprefix("asyncpg://")
    return cleaned


class _UnionFind:
    def __init__(self, keys: list[int]) -> None:
        self.parent = {k: k for k in keys}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


@dataclass(slots=True)
class CandidateBlock:
    nodes: list[EntityNode]
    reasons: list[str] = field(default_factory=list)


async def load_entity_graph(conn: Any) -> dict[int, EntityNode]:
    """Load all `ConversationEntity` rows with claim counts, claim ID sets, and top sample claims."""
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
    edge_rows = await conn.execute_query_dict(
        """
        SELECT entity_id, claim_id
        FROM conversationentityclaim;
        """
    )
    sample_rows = await conn.execute_query_dict(
        """
        WITH ranked AS (
            SELECT
                cec.entity_id,
                cc.claim_text,
                ROW_NUMBER() OVER (
                    PARTITION BY cec.entity_id
                    ORDER BY COALESCE(cec.confidence, 0.8) DESC, cc.id DESC
                ) AS rn
            FROM conversationentityclaim AS cec
            JOIN conversationclaim AS cc ON cc.id = cec.claim_id
        )
        SELECT entity_id, claim_text
        FROM ranked
        WHERE rn <= 3
        ORDER BY entity_id ASC, rn ASC;
        """
    )

    claims_by_eid: dict[int, set[int]] = defaultdict(set)
    for er in edge_rows:
        claims_by_eid[int(er["entity_id"])].add(int(er["claim_id"]))

    samples_by_eid: dict[int, list[str]] = defaultdict(list)
    for sr in sample_rows:
        txt = str(sr.get("claim_text") or "").strip()
        if txt:
            samples_by_eid[int(sr["entity_id"])].append(txt)

    nodes: dict[int, EntityNode] = {}
    for row in entity_rows:
        eid = int(row["id"])
        cname = str(row.get("canonical_name") or "").strip()
        if not cname:
            continue
        etype = normalize_entity_type(row.get("entity_type"))
        desc = (str(row.get("description")).strip() if row.get("description") is not None else None) or None
        ccount = max(int(row.get("claim_count") or 0), len(claims_by_eid.get(eid, ())))
        snap = {
            "id": eid,
            "canonical_name": cname,
            "entity_type": etype,
            "description": desc,
            "claim_count": ccount,
        }
        nodes[eid] = EntityNode(
            id=eid,
            canonical_name=cname,
            entity_type=etype,
            description=desc,
            claim_count=ccount,
            claim_ids=frozenset(claims_by_eid.get(eid, ())),
            sample_claims=samples_by_eid.get(eid, []),
            member_ids=[eid],
            member_snapshots=[snap],
        )

    return nodes


def _build_global_surname_index(nodes: dict[int, EntityNode]) -> dict[str, set[str]]:
    """Map single last-token surname -> distinct multi-token core names (for homonym collision guard)."""
    surname_full_names: dict[str, set[str]] = defaultdict(set)
    for node in nodes.values():
        if normalize_entity_type(node.entity_type) not in PERSON_TYPES:
            continue
        psig = parse_person_name(node.canonical_name)
        if len(psig.core_tokens) >= 2 and psig.last_token and len(psig.last_token) >= 2:
            surname_full_names[psig.last_token].add(psig.core_str)
    return surname_full_names


def _is_pair_structurally_safe(a: EntityNode, b: EntityNode, *, strict_tier1: bool) -> bool:
    """Fast structural safety check blocking clear false-merge pairs (numbers, gender, labs, types)."""
    if not types_compatible(a.entity_type, b.entity_type):
        return False

    # Never merge entities with conflicting numbers (e.g. ریاضی 1 vs ریاضی 2)
    nums_a = extract_numbers(a.canonical_name)
    nums_b = extract_numbers(b.canonical_name)
    if nums_a != nums_b:
        return False

    # Never strip/collapse distinct facility prefixes (آزمایشگاه X vs X; سایت برق vs دانشکده برق)
    pref_a = extract_facility_prefix(a.canonical_name)
    pref_b = extract_facility_prefix(b.canonical_name)
    if pref_a != pref_b:
        return False

    ta = normalize_entity_type(a.entity_type)
    tb = normalize_entity_type(b.entity_type)
    if ta in PERSON_TYPES and tb in PERSON_TYPES:
        pa = parse_person_name(a.canonical_name)
        pb = parse_person_name(b.canonical_name)
        # Never merge conflicting male/female honorifics (آقای رضایی vs خانم رضایی)
        if pa.gender != "neutral" and pb.gender != "neutral" and pa.gender != pb.gender:
            return False
        # Never merge two multi-token names with different first names (علی محمدی vs رضا محمدی)
        if len(pa.core_tokens) >= 2 and len(pb.core_tokens) >= 2 and pa.core_str != pb.core_str:
            # Allow minor fuzzy typos only outside Tier 1
            if strict_tier1:
                return False
            if fuzzy_similarity(pa.core_str, pb.core_str) < 82.0:
                return False

    return True


def build_tier1_auto_safe_clusters(
    nodes: dict[int, EntityNode],
    surname_full_names: dict[str, set[str]],
) -> tuple[list[MergeCluster], dict[int, EntityNode]]:
    """
    Identify 100%-safe deterministic merges (`Tier 1 Auto-Safe`) and return:
      `(tier1_merge_clusters, remaining_virtual_nodes_for_stage2)`.
    Each Tier-1 cluster collapses into a single virtual `EntityNode` so Stage 2/3 can
    seamlessly attach gray-zone variants (e.g. bare `فرنام (other)`) to `{دکتر فرنام, خانم فرنام, استاد فرنام}`.
    """
    uf = _UnionFind(list(nodes.keys()))
    merge_reasons: dict[tuple[int, int], str] = {}

    def _try_union_bucket(bucket: list[EntityNode], reason: str) -> None:
        if len(bucket) < 2:
            return
        anchor = max(bucket, key=lambda n: (n.claim_count, entity_type_priority(n.entity_type), -n.id))
        for cand in bucket:
            if cand.id == anchor.id:
                continue
            if _is_pair_structurally_safe(anchor, cand, strict_tier1=True):
                uf.union(anchor.id, cand.id)
                merge_reasons[(min(anchor.id, cand.id), max(anchor.id, cand.id))] = reason

    # Rule 1: Exact normalized key (handles Arabic/Persian chars, digits ۱/یک/1, punctuation, ZWNJ)
    by_exact_norm: dict[str, list[EntityNode]] = defaultdict(list)
    for n in nodes.values():
        nk = normalize_lookup_key(n.canonical_name)
        if nk:
            by_exact_norm[nk].append(n)
    for nk, grp in by_exact_norm.items():
        if len(grp) < 2:
            continue
        # Sub-partition by mutually compatible types (never force course + professor together)
        typed_subgroups: list[list[EntityNode]] = []
        for item in grp:
            placed = False
            for sg in typed_subgroups:
                if all(_is_pair_structurally_safe(item, prev, strict_tier1=True) for prev in sg):
                    sg.append(item)
                    placed = True
                    break
            if not placed:
                typed_subgroups.append([item])
        for sg in typed_subgroups:
            _try_union_bucket(sg, f"exact_normalized_key:{nk}")

    # Rule 2: Exact course prefix equivalence (`درس ریاضی 1` == `ریاضی 1`)
    by_course_stem: dict[str, list[EntityNode]] = defaultdict(list)
    for n in nodes.values():
        nt = normalize_entity_type(n.entity_type)
        if nt == "course" or (nt in ("other", None) and n.canonical_name.startswith(("درس ", "کلاس "))):
            cs = strip_course_prefixes(n.canonical_name)
            if len(cs) >= 2:
                by_course_stem[cs].append(n)
    for cs, grp in by_course_stem.items():
        _try_union_bucket(grp, f"course_prefix_stem:{cs}")

    # Rule 3: Unambiguous person honorific + same surname (`خانم فرنام`, `دکتر فرنام`, `استاد فرنام`, `فرنام`)
    # Guarded carefully against multi-person surname collisions (محمدی) and bare un-typed words (`other`).
    by_person_core: dict[str, list[EntityNode]] = defaultdict(list)
    for n in nodes.values():
        nt = normalize_entity_type(n.entity_type)
        if nt not in PERSON_TYPES:
            continue
        psig = parse_person_name(n.canonical_name)
        if not psig.core_str or len(psig.core_str) < 2:
            continue
        # Strictly require either explicit person type (professor/person/staff) OR explicit person honorific title!
        # Bare `فرنام` tagged as `other`/None routes to Stage 2/3 verification with claim context.
        if nt in STRICT_PERSON_TYPES or psig.has_title:
            by_person_core[psig.core_str].append(n)

    for core, grp in by_person_core.items():
        if len(grp) < 2:
            continue
        # If single surname token and >= 2 distinct full names share this surname globally -> skip auto-merge!
        core_toks = core.split(" ")
        if len(core_toks) == 1 and len(surname_full_names.get(core, ())) >= 2:
            continue

        # Partition by gender so آقا vs خانم stay strictly separated
        subgroups: list[list[EntityNode]] = []
        for item in sorted(grp, key=lambda x: (-x.claim_count, x.id)):
            placed = False
            for sg in subgroups:
                if all(_is_pair_structurally_safe(item, prev, strict_tier1=True) for prev in sg):
                    sg.append(item)
                    placed = True
                    break
            if not placed:
                subgroups.append([item])
        for sg in subgroups:
            _try_union_bucket(sg, f"unambiguous_person_core:{core}")

    # Group connected Tier-1 components
    comps: dict[int, list[EntityNode]] = defaultdict(list)
    for eid, node in nodes.items():
        comps[uf.find(eid)].append(node)

    tier1_clusters: list[MergeCluster] = []
    stage2_nodes: dict[int, EntityNode] = {}

    for root_id, members in comps.items():
        if len(members) == 1:
            n = members[0]
            stage2_nodes[n.id] = n
            continue

        winner, w_name, w_type, w_desc = select_winner_node(members)
        union_cids: set[int] = set()
        combined_samples: list[str] = []
        seen_samples: set[str] = set()
        snaps: list[dict[str, Any]] = []
        for m in sorted(members, key=lambda x: (-x.claim_count, x.id)):
            union_cids.update(m.claim_ids)
            snaps.extend(m.member_snapshots)
            for s in m.sample_claims:
                if s not in seen_samples and len(combined_samples) < 5:
                    seen_samples.add(s)
                    combined_samples.append(s)

        tier1_clusters.append(
            MergeCluster(
                member_nodes=members,
                winner_node=winner,
                canonical_name=w_name,
                entity_type=w_type,
                merged_description=w_desc,
                confidence=1.0,
                source="tier1_auto_safe",
                reason="Deterministic Persian/academic canonical normalization & unambiguous honorific match.",
            )
        )

        # Collapse into virtual node for Stage 2 so gray-zone singletons can attach to the whole cluster!
        stage2_nodes[winner.id] = EntityNode(
            id=winner.id,
            canonical_name=w_name,
            entity_type=w_type,
            description=w_desc,
            claim_count=max(winner.claim_count, len(union_cids)),
            claim_ids=frozenset(union_cids),
            sample_claims=combined_samples,
            member_ids=[m.id for m in members],
            member_snapshots=snaps,
        )

    return tier1_clusters, stage2_nodes


def build_stage2_candidate_blocks(
    stage2_nodes: dict[int, EntityNode],
    surname_full_names: dict[str, set[str]],
    *,
    fuzzy_threshold: float = 84.0,
    embed_vectors: dict[int, list[float]] | None = None,
    embed_cosine_threshold: float = 0.88,
    max_block_size: int = 15,
) -> list[CandidateBlock]:
    """
    Fast O(N)-indexed candidate blocking across remaining `EntityNode`s to catch:
      - Bare `other`/None names vs titled professors (`فرنام` vs `دکتر فرنام`)
      - Monosemic full-name vs surname (`مریم فرنام` vs `دکتر فرنام`)
      - Ambiguous surname clusters needing claim inspection (`دکتر محمدی` vs `استاد محمدی` when Ali/Reza exist)
      - Typos, ZWNJ/spacing differences, and near-identical semantic variants
    """
    node_list = list(stage2_nodes.values())
    if len(node_list) < 2:
        return []

    stems: dict[int, str] = {}
    trigram_idx: dict[str, list[int]] = defaultdict(list)
    token_idx: dict[str, list[int]] = defaultdict(list)
    person_surname_idx: dict[str, list[int]] = defaultdict(list)

    for n in node_list:
        st = safe_type_aware_stem(n.canonical_name, n.entity_type) or normalize_lookup_key(n.canonical_name)
        stems[n.id] = st
        if not st:
            continue
        for tg in char_trigrams(st):
            trigram_idx[tg].append(n.id)
        for tok in st.split(" "):
            if len(tok) >= 2:
                token_idx[tok].append(n.id)
        nt = normalize_entity_type(n.entity_type)
        if nt in PERSON_TYPES:
            psig = parse_person_name(n.canonical_name)
            if psig.last_token and len(psig.last_token) >= 2:
                person_surname_idx[psig.last_token].append(n.id)

    candidate_pairs: dict[tuple[int, int], tuple[float, str]] = {}

    def _record_pair(id_a: int, id_b: int, score: float, reason: str) -> None:
        if id_a == id_b:
            return
        na, nb = stage2_nodes[id_a], stage2_nodes[id_b]
        if not _is_pair_structurally_safe(na, nb, strict_tier1=False):
            return
        key = (min(id_a, id_b), max(id_a, id_b))
        prev = candidate_pairs.get(key)
        if prev is None or score > prev[0]:
            candidate_pairs[key] = (score, reason)

    # 1. Person surname / bare-vs-titled blocking
    for surname, id_bucket in person_surname_idx.items():
        if len(id_bucket) < 2 or len(id_bucket) > 25:
            continue
        for i in range(len(id_bucket)):
            for j in range(i + 1, len(id_bucket)):
                ia, ib = id_bucket[i], id_bucket[j]
                pa = parse_person_name(stage2_nodes[ia].canonical_name)
                pb = parse_person_name(stage2_nodes[ib].canonical_name)
                # Avoid pairing an ambiguous 1-token surname straight into one specific full name if >=2 brothers exist
                if len(surname_full_names.get(surname, ())) >= 2 and (pa.is_single_surname != pb.is_single_surname):
                    continue
                _record_pair(ia, ib, 92.0, f"shared_person_surname:{surname}")

    # 2. Stem token & trigram inverted-index fuzzy blocking
    for n in node_list:
        st = stems[n.id]
        if len(st) < 3:
            continue
        candidate_ids: set[int] = set()
        for tok in st.split(" "):
            if len(tok) >= 2:
                ids_for_tok = token_idx.get(tok, ())
                if len(ids_for_tok) <= 40:
                    candidate_ids.update(ids_for_tok)
        tg_counts: dict[int, int] = defaultdict(int)
        for tg in char_trigrams(st):
            ids_for_tg = trigram_idx.get(tg, ())
            if len(ids_for_tg) <= 80:
                for oid in ids_for_tg:
                    tg_counts[oid] += 1
        min_tg = 1 if len(st) <= 6 else 2
        for oid, cnt in tg_counts.items():
            if cnt >= min_tg:
                candidate_ids.add(oid)

        for oid in candidate_ids:
            if oid <= n.id:
                continue
            ost = stems[oid]
            if not ost:
                continue
            sim = fuzzy_similarity(st, ost, normalized=True)
            if sim >= fuzzy_threshold:
                _record_pair(n.id, oid, sim, f"fuzzy_stem:{sim:.1f}")

    # 3. Optional Diba-Embed semantic blocking (catches English/Finglish aliases like گلستان vs golestan)
    if embed_vectors and np is not None:
        vec_nodes = [n for n in node_list if n.id in embed_vectors]
        if len(vec_nodes) >= 2:
            mat = np.asarray([embed_vectors[n.id] for n in vec_nodes], dtype=np.float32)
            norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
            mat = mat / norms
            # Chunked matrix dot product so even 7,300x7,300 stays tiny in RAM
            chunk = 512
            for start in range(0, len(vec_nodes), chunk):
                sub = mat[start : start + chunk]
                sims = sub @ mat.T
                rows_idx, cols_idx = np.where(sims >= embed_cosine_threshold)
                for r_off, c_idx in zip(rows_idx.tolist(), cols_idx.tolist()):
                    r_idx = start + r_off
                    if c_idx <= r_idx:
                        continue
                    id_a = vec_nodes[r_idx].id
                    id_b = vec_nodes[c_idx].id
                    score = float(sims[r_off, c_idx]) * 100.0
                    _record_pair(id_a, id_b, score, f"embed_cosine:{score:.1f}")

    if not candidate_pairs:
        return []

    # Build bounded connected components sorted by strongest edges first
    sorted_edges = sorted(candidate_pairs.items(), key=lambda kv: kv[1][0], reverse=True)
    parent: dict[int, int] = {}
    comp_members: dict[int, set[int]] = {}
    comp_reasons: dict[int, list[str]] = {}

    def _ensure(x: int) -> int:
        if x not in parent:
            parent[x] = x
            comp_members[x] = {x}
            comp_reasons[x] = []
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (id_a, id_b), (_score, reason) in sorted_edges:
        ra = _ensure(id_a)
        rb = _ensure(id_b)
        if ra == rb:
            if reason not in comp_reasons[ra]:
                comp_reasons[ra].append(reason)
            continue
        if len(comp_members[ra]) + len(comp_members[rb]) > max_block_size:
            continue
        if rb < ra:
            ra, rb = rb, ra
        parent[rb] = ra
        comp_members[ra].update(comp_members.pop(rb))
        merged_r = comp_reasons.pop(rb)
        for r in merged_r + [reason]:
            if r not in comp_reasons[ra]:
                comp_reasons[ra].append(r)

    blocks: list[CandidateBlock] = []
    for root_id, m_ids in sorted(comp_members.items()):
        if len(m_ids) < 2:
            continue
        b_nodes = [stage2_nodes[eid] for eid in sorted(m_ids)]
        blocks.append(CandidateBlock(nodes=b_nodes, reasons=comp_reasons.get(root_id, [])))
    return blocks


async def _discover_models(session: aiohttp.ClientSession, endpoint_url: str, api_key: str | None) -> list[str]:
    """Query `/v1/models` on `llm-proxy` (best-effort) so auto/missing model mistakes fail loudly upfront."""
    clean = endpoint_url.strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1/systemone", "/systemone", "/v1beta/decisions", "/v1/decisions", "/decisions", "/v1beta", "/v1"):
        if clean.endswith(suffix):
            base = clean[: -len(suffix)].rstrip("/")
            break
    else:
        base = clean
    models_url = f"{base}/v1/models"
    headers = {}
    if api_key and api_key.strip():
        k = api_key.strip()
        headers["Authorization"] = k if k.startswith("Bearer ") else f"Bearer {k}"
    try:
        async with session.get(models_url, headers=headers, timeout=aiohttp.ClientTimeout(total=5.0)) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()
            rows = data.get("data") or []
            return [str(r["id"]).strip() for r in rows if isinstance(r, dict) and r.get("id")]
    except Exception:
        return []


def _pick_chat_model(requested: str, available: list[str]) -> str | None:
    req = (requested or "").strip()
    if not available:
        return "gemini-2.5-flash" if req.lower() == "auto" else (req or None)

    avail_map = {m.lower(): m for m in available}
    non_special = [
        m for m in available
        if m.lower() != "general"
        and "decision" not in m.lower()
        and "embed" not in m.lower()
        and "mizan" not in m.lower()
    ]

    if req.lower() != "auto":
        if req.lower() in avail_map:
            return avail_map[req.lower()]
        print(
            f"[WARNING] Requested LLM model '{req}' was NOT found on llm-proxy (available: {available}).",
            flush=True,
        )
        # Fall through cleanly to pick an available chat model rather than failing 500x with HTTP 404

    for pref in ("gemini-2.5-flash", "gemini-4-hydrogen", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"):
        if pref in avail_map:
            return avail_map[pref]
    for m in non_special:
        if "gemini" in m.lower():
            return m
    if non_special:
        return non_special[0]
    return avail_map.get("general")


def _pick_decider_model(requested: str, available: list[str]) -> str | None:
    req = (requested or "").strip()
    if not available:
        return "general" if req.lower() == "auto" else (req or None)

    avail_map = {m.lower(): m for m in available}
    if req.lower() != "auto":
        if req.lower() in avail_map:
            return avail_map[req.lower()]
        print(
            f"[WARNING] Requested DECIDER model '{req}' was NOT found on llm-proxy (available: {available}).",
            flush=True,
        )

    for pref in ("gemini-decision-2", "gemini-decision-1"):
        if pref in avail_map:
            return avail_map[pref]
    for m in available:
        if "decision" in m.lower() or "jev" in m.lower() or "mizan" in m.lower():
            return m
    return avail_map.get("general") or (available[0] if available else None)


async def verify_and_prune_blocks(
    blocks: list[CandidateBlock],
    *,
    llm_verifier: LLMClusterVerifier | None,
    decider_pruner: DeciderPruner | None,
    min_confidence: float,
    stats_out: dict[str, Any] | None = None,
) -> tuple[list[MergeCluster], list[dict[str, Any]]]:
    """
    Execute Stage 3 across candidate blocks using LLM verification (`LLMClusterVerifier`)
    and/or calibrated Decider pruning (`DeciderPruner` via Gemini Decision 1 / Jev / Mizan).
    If `LLMClusterVerifier` fails on a block (or hits repeated 404s) and `decider_pruner`
    is configured, falls back seamlessly to `decider_pruner` instead of silently dropping blocks.
    Returns `(approved_clusters, skipped_or_pruned_reports)`.
    """
    approved: list[MergeCluster] = []
    skipped_notes: list[dict[str, Any]] = []
    total_blocks = len(blocks)
    processed = 0
    llm_disabled_404 = False

    async def _run_decider_only(block: CandidateBlock) -> None:
        assert decider_pruner is not None
        kept, dec_conf, pruned = await decider_pruner.prune_cluster(
            block.nodes, min_confidence=min_confidence
        )
        if pruned:
            skipped_notes.extend({"outcome": "decider_pruned", **p} for p in pruned)
        if len(kept) >= 2 and dec_conf >= min_confidence:
            winner, w_name, w_type, w_desc = select_winner_node(kept)
            approved.append(
                MergeCluster(
                    member_nodes=kept,
                    winner_node=winner,
                    canonical_name=w_name,
                    entity_type=w_type,
                    merged_description=w_desc,
                    confidence=dec_conf,
                    source="decider_only",
                    reason=f"Decider confirmed all kept members (min prob_yes={dec_conf:.3f}).",
                    pruned_notes=pruned,
                )
            )

    async def _process_block(block: CandidateBlock) -> None:
        nonlocal processed, llm_disabled_404
        try:
            use_llm = llm_verifier is not None and not llm_disabled_404
            if use_llm:
                assert llm_verifier is not None
                if llm_verifier.not_found_count >= 3 and llm_verifier.succeeded == 0:
                    if not llm_disabled_404:
                        llm_disabled_404 = True
                        print(
                            f"[WARNING] LLM model '{llm_verifier.model}' returned 404 repeatedly; "
                            f"switching remaining Stage 3 blocks to Decider fallback.",
                            flush=True,
                        )
                    use_llm = False

            if use_llm:
                assert llm_verifier is not None
                proposed, llm_failed = await llm_verifier.verify_block_with_status(
                    block.nodes, block_reasons=block.reasons
                )
                if llm_failed:
                    if decider_pruner is not None:
                        await _run_decider_only(block)
                    else:
                        skipped_notes.append(
                            {
                                "block_entities": [n.canonical_name for n in block.nodes],
                                "reasons": block.reasons,
                                "outcome": "llm_error_no_decider_fallback",
                            }
                        )
                    return

                if not proposed:
                    skipped_notes.append(
                        {
                            "block_entities": [n.canonical_name for n in block.nodes],
                            "reasons": block.reasons,
                            "outcome": "llm_keep_separate",
                        }
                    )
                    return

                for sub_nodes, llm_conf, llm_reason in proposed:
                    if decider_pruner is not None:
                        if llm_conf < 0.70:
                            skipped_notes.append(
                                {
                                    "block_entities": [n.canonical_name for n in sub_nodes],
                                    "outcome": f"llm_low_conf:{llm_conf:.2f}",
                                    "reason": llm_reason,
                                }
                            )
                            continue
                        kept, dec_conf, pruned = await decider_pruner.prune_cluster(
                            sub_nodes, min_confidence=min_confidence
                        )
                        if pruned:
                            skipped_notes.extend({"outcome": "decider_pruned", **p} for p in pruned)
                        if len(kept) < 2:
                            continue
                        winner, w_name, w_type, w_desc = select_winner_node(kept)
                        combined_conf = round(min(llm_conf, dec_conf), 4)
                        approved.append(
                            MergeCluster(
                                member_nodes=kept,
                                winner_node=winner,
                                canonical_name=w_name,
                                entity_type=w_type,
                                merged_description=w_desc,
                                confidence=max(combined_conf, dec_conf) if llm_conf >= min_confidence else combined_conf,
                                source="llm_and_decider",
                                reason=llm_reason,
                                pruned_notes=pruned,
                            )
                        )
                    else:
                        if llm_conf < min_confidence:
                            skipped_notes.append(
                                {
                                    "block_entities": [n.canonical_name for n in sub_nodes],
                                    "outcome": f"llm_below_threshold:{llm_conf:.2f}",
                                    "reason": llm_reason,
                                }
                            )
                            continue
                        winner, w_name, w_type, w_desc = select_winner_node(sub_nodes)
                        approved.append(
                            MergeCluster(
                                member_nodes=sub_nodes,
                                winner_node=winner,
                                canonical_name=w_name,
                                entity_type=w_type,
                                merged_description=w_desc,
                                confidence=round(llm_conf, 4),
                                source="llm_verified",
                                reason=llm_reason,
                            )
                        )
            elif decider_pruner is not None:
                await _run_decider_only(block)
            else:
                skipped_notes.append(
                    {
                        "block_entities": [n.canonical_name for n in block.nodes],
                        "reasons": block.reasons,
                        "outcome": "unverified_no_verifier_configured",
                    }
                )
        finally:
            processed += 1
            if total_blocks >= 25 and (processed % 25 == 0 or processed == total_blocks):
                l_ok = llm_verifier.succeeded if llm_verifier else 0
                l_err = llm_verifier.errors if llm_verifier else 0
                d_ok = decider_pruner.succeeded if decider_pruner else 0
                d_err = decider_pruner.errors if decider_pruner else 0
                print(
                    f"[Stage 3] {processed}/{total_blocks} blocks | "
                    f"llm_ok={l_ok} llm_err={l_err} | decider_ok={d_ok} decider_err={d_err} | "
                    f"clusters={len(approved)}",
                    flush=True,
                )

    await asyncio.gather(*[_process_block(b) for b in blocks])

    if stats_out is not None:
        stats_out.update(
            {
                "blocks_total": total_blocks,
                "llm_calls": llm_verifier.calls if llm_verifier else 0,
                "llm_succeeded": llm_verifier.succeeded if llm_verifier else 0,
                "llm_errors": llm_verifier.errors if llm_verifier else 0,
                "llm_error_samples": list(llm_verifier.error_samples) if llm_verifier else [],
                "decider_calls": decider_pruner.calls if decider_pruner else 0,
                "decider_succeeded": decider_pruner.succeeded if decider_pruner else 0,
                "decider_errors": decider_pruner.errors if decider_pruner else 0,
                "decider_error_samples": list(decider_pruner.error_samples) if decider_pruner else [],
                "stage3_approved_clusters": len(approved),
            }
        )

    return approved, skipped_notes


def consolidate_final_clusters(
    tier1_clusters: list[MergeCluster],
    stage3_clusters: list[MergeCluster],
) -> list[MergeCluster]:
    """
    Combine Tier-1 auto-safe clusters and Stage-3 verified clusters without duplicate merges:
    if a Tier-1 cluster's virtual winner was absorbed by a Stage-3 cluster, emit one unified
    cluster containing all underlying DB entity IDs under the Stage-3 winner.
    """
    tier1_by_winner: dict[int, MergeCluster] = {c.winner_node.id: c for c in tier1_clusters}
    absorbed_tier1_winners: set[int] = set()
    final_list: list[MergeCluster] = []

    for c3 in stage3_clusters:
        expanded_members: list[EntityNode] = []
        seen_eids: set[int] = set()
        for mn in c3.member_nodes:
            if mn.id in tier1_by_winner and len(mn.member_ids) > 1:
                absorbed_tier1_winners.add(mn.id)
                for orig_n in tier1_by_winner[mn.id].member_nodes:
                    if orig_n.id not in seen_eids:
                        seen_eids.add(orig_n.id)
                        expanded_members.append(orig_n)
            else:
                if mn.id not in seen_eids:
                    seen_eids.add(mn.id)
                    expanded_members.append(mn)
        winner, w_name, w_type, w_desc = select_winner_node(expanded_members)
        final_list.append(
            MergeCluster(
                member_nodes=expanded_members,
                winner_node=winner,
                canonical_name=w_name,
                entity_type=w_type,
                merged_description=w_desc,
                confidence=c3.confidence,
                source=c3.source,
                reason=c3.reason,
                pruned_notes=c3.pruned_notes,
            )
        )

    for wid, c1 in tier1_by_winner.items():
        if wid not in absorbed_tier1_winners:
            final_list.append(c1)

    return sorted(final_list, key=lambda c: (-sum(m.claim_count for m in c.member_nodes), c.winner_node.id))


async def apply_merges_with_backup(
    pool: Any,
    clusters: list[MergeCluster],
    *,
    backup_path: Path,
) -> dict[str, Any]:
    """
    Snapshot all touched `conversationentity` and `conversationentityclaim` rows to `backup_path`,
    then execute each cluster merge inside its own atomic PostgreSQL transaction.
    """
    if not clusters:
        return {"merged_clusters": 0, "deleted_entities": 0, "edges_relinked": 0}

    all_touched_ids = sorted({eid for c in clusters for eid in c.all_entity_ids})

    async with pool.acquire() as conn:
        ent_snaps = await conn.fetch(
            """
            SELECT id, canonical_name, entity_type, description
            FROM conversationentity
            WHERE id = ANY($1::int[])
            ORDER BY id ASC;
            """,
            all_touched_ids,
        )
        edge_snaps = await conn.fetch(
            """
            SELECT id, entity_id, claim_id, confidence
            FROM conversationentityclaim
            WHERE entity_id = ANY($1::int[])
            ORDER BY id ASC;
            """,
            all_touched_ids,
        )

        backup_payload = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "clusters": [
                {
                    "winner_id": c.winner_node.id,
                    "loser_ids": c.loser_entity_ids,
                    "target_canonical_name": c.canonical_name,
                    "target_entity_type": c.entity_type,
                    "target_description": c.merged_description,
                    "source": c.source,
                    "confidence": c.confidence,
                    "reason": c.reason,
                }
                for c in clusters
            ],
            "entities": [dict(r) for r in ent_snaps],
            "entity_claims": [dict(r) for r in edge_snaps],
        }
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_backup = backup_path.with_suffix(".json.tmp")
        tmp_backup.write_text(json.dumps(backup_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_backup, backup_path)

        merged_clusters = 0
        deleted_entities = 0
        edges_relinked = 0

        for c in clusters:
            all_ids = c.all_entity_ids
            losers = c.loser_entity_ids
            wid = c.winner_node.id
            if not losers:
                continue

            async with conn.transaction():
                # 1. Reconcile all claims onto `wid` taking MAX(confidence), respecting UNIQUE(entity_id, claim_id)
                reconcile_rows = await conn.fetch(
                    """
                    INSERT INTO conversationentityclaim (entity_id, claim_id, confidence)
                    SELECT $1::int, claim_id, MAX(COALESCE(confidence, 0.8))
                    FROM conversationentityclaim
                    WHERE entity_id = ANY($2::int[])
                    GROUP BY claim_id
                    ON CONFLICT (entity_id, claim_id)
                    DO UPDATE SET confidence = GREATEST(
                        COALESCE(conversationentityclaim.confidence, 0.0),
                        COALESCE(EXCLUDED.confidence, 0.0)
                    )
                    RETURNING claim_id;
                    """,
                    wid,
                    all_ids,
                )
                edges_relinked += len(reconcile_rows)

                # 2. Delete redundant entity rows (cascades stale loser edges)
                del_res = await conn.fetch(
                    """
                    DELETE FROM conversationentity
                    WHERE id = ANY($1::int[])
                    RETURNING id;
                    """,
                    losers,
                )
                deleted_entities += len(del_res)

                # 3. Update winner metadata safely (guard UNIQUE(canonical_name, entity_type))
                conflict = await conn.fetchrow(
                    """
                    SELECT id FROM conversationentity
                    WHERE canonical_name = $1::varchar
                      AND COALESCE(entity_type, '') = COALESCE($2::varchar, '')
                      AND id <> $3::int
                    LIMIT 1;
                    """,
                    c.canonical_name,
                    c.entity_type,
                    wid,
                )
                if conflict is None:
                    await conn.execute(
                        """
                        UPDATE conversationentity
                        SET canonical_name = $1::varchar,
                            entity_type = $2::varchar,
                            description = $3::text
                        WHERE id = $4::int;
                        """,
                        c.canonical_name,
                        c.entity_type,
                        c.merged_description,
                        wid,
                    )
                elif c.merged_description:
                    await conn.execute(
                        """
                        UPDATE conversationentity
                        SET description = $1::text
                        WHERE id = $2::int;
                        """,
                        c.merged_description,
                        wid,
                    )

                merged_clusters += 1

    return {
        "merged_clusters": merged_clusters,
        "deleted_entities": deleted_entities,
        "edges_relinked": edges_relinked,
        "backup_path": str(backup_path),
    }


async def rollback_from_backup(pool: Any, backup_path: Path) -> dict[str, int]:
    """Restore `conversationentity` and `conversationentityclaim` exactly as recorded in `backup_path`."""
    raw = json.loads(backup_path.read_text(encoding="utf-8"))
    entities: list[dict[str, Any]] = raw.get("entities") or []
    edges: list[dict[str, Any]] = raw.get("entity_claims") or []
    if not entities:
        return {"restored_entities": 0, "restored_edges": 0}

    touched_eids = [int(e["id"]) for e in entities]

    async with pool.acquire() as conn:
        async with conn.transaction():
            # Restore original entity rows with their exact original IDs
            for e in entities:
                await conn.execute(
                    """
                    INSERT INTO conversationentity (id, canonical_name, entity_type, description)
                    VALUES ($1::int, $2::varchar, $3::varchar, $4::text)
                    ON CONFLICT (id)
                    DO UPDATE SET canonical_name = EXCLUDED.canonical_name,
                                  entity_type = EXCLUDED.entity_type,
                                  description = EXCLUDED.description;
                    """,
                    int(e["id"]),
                    e["canonical_name"],
                    e.get("entity_type"),
                    e.get("description"),
                )

            # Remove merged edges on touched entities, then restore exact original edges
            await conn.execute(
                "DELETE FROM conversationentityclaim WHERE entity_id = ANY($1::int[]);",
                touched_eids,
            )
            for edge in edges:
                await conn.execute(
                    """
                    INSERT INTO conversationentityclaim (entity_id, claim_id, confidence)
                    VALUES ($1::int, $2::int, $3::float8)
                    ON CONFLICT (entity_id, claim_id)
                    DO UPDATE SET confidence = EXCLUDED.confidence;
                    """,
                    int(edge["entity_id"]),
                    int(edge["claim_id"]),
                    edge.get("confidence"),
                )

            await conn.execute(
                """
                SELECT setval(
                    pg_get_serial_sequence('conversationentity', 'id'),
                    GREATEST(COALESCE((SELECT MAX(id) FROM conversationentity), 1), 1)
                );
                """
            )

    return {"restored_entities": len(entities), "restored_edges": len(edges)}


def write_review_report(
    report_path: Path,
    *,
    total_before: int,
    clusters: list[MergeCluster],
    skipped_notes: list[dict[str, Any]],
    applied: bool,
    apply_stats: dict[str, Any] | None = None,
) -> None:
    deleted_total = sum(len(c.loser_entity_ids) for c in clusters)
    lines: list[str] = [
        "# ConversationEntity Deduplication Report",
        "",
        f"- **Timestamp (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Mode:** {'APPLIED' if applied else 'DRY-RUN'}",
        f"- **Entities Before:** {total_before}",
        f"- **Approved Merge Clusters:** {len(clusters)}",
        f"- **Duplicate Rows Consolidated:** {deleted_total}",
        f"- **Expected Entities After:** {total_before - deleted_total}",
    ]
    if apply_stats:
        lines.append(f"- **Backup File:** `{apply_stats.get('backup_path', '')}`")
    lines.append("")
    lines.append("## Approved Merge Clusters")
    lines.append("")
    for idx, c in enumerate(clusters[:500], 1):
        losers_str = ", ".join(
            f"`{n.canonical_name}` (#{n.id}, {n.entity_type}, claims={n.claim_count})"
            for n in sorted(c.member_nodes, key=lambda x: (-x.claim_count, x.id))
            if n.id != c.winner_node.id
        )
        lines.append(
            f"{idx}. **Winner:** `{c.canonical_name}` (#{c.winner_node.id}, {c.entity_type}, "
            f"claims={c.winner_node.claim_count}) ← Merged: {losers_str} "
            f"| `{c.source}` (conf={c.confidence:.2f}) — {c.reason}"
        )

    if skipped_notes:
        lines.append("")
        lines.append(f"## Kept Separate / Pruned ({len(skipped_notes)} items, showing first 150)")
        lines.append("")
        for note in skipped_notes[:150]:
            lines.append(f"- `{json.dumps(note, ensure_ascii=False)}`")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


async def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    dsn = normalize_dsn(args.database_url)
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Asyncpg wrapper compatible with `execute_query_dict`
    pool = await asyncpg.create_pool(dsn=dsn, min_size=1, max_size=4)

    class _PoolConnAdapter:
        async def execute_query_dict(self, sql: str, params=None):
            async with pool.acquire() as c:
                rows = await c.fetch(sql, *(params or []))
                return [dict(r) for r in rows]

    try:
        if args.rollback:
            res = await rollback_from_backup(pool, Path(args.rollback))
            print(f"Rollback completed: {res}")
            return res

        t0 = time.monotonic()
        print("Loading ConversationEntity graph & sample claims from PostgreSQL...")
        nodes = await load_entity_graph(_PoolConnAdapter())
        total_before = len(nodes)
        print(f"Loaded {total_before} entities.")

        surname_index = _build_global_surname_index(nodes)
        tier1_clusters, stage2_nodes = build_tier1_auto_safe_clusters(nodes, surname_index)
        print(
            f"Stage 1 (Auto-Safe): {len(tier1_clusters)} clusters "
            f"({sum(len(c.loser_entity_ids) for c in tier1_clusters)} rows), "
            f"{len(stage2_nodes)} virtual nodes remaining for Stage 2."
        )

        # Optionally read precomputed vectors from mounted catalog cache if present
        embed_vectors: dict[int, list[float]] | None = None
        if args.catalog_cache_json and Path(args.catalog_cache_json).exists():
            try:
                raw_vec = json.loads(Path(args.catalog_cache_json).read_text(encoding="utf-8"))
                embed_vectors = {int(k): v["v"] for k, v in raw_vec.items() if isinstance(v, dict) and "v" in v}
                print(f"Loaded {len(embed_vectors)} cached entity vectors for semantic blocking.")
            except Exception:
                embed_vectors = None

        blocks = build_stage2_candidate_blocks(
            stage2_nodes,
            surname_index,
            fuzzy_threshold=args.fuzzy_threshold,
            embed_vectors=embed_vectors,
            embed_cosine_threshold=args.embed_threshold,
        )
        print(f"Stage 2 Blocking: {len(blocks)} candidate blocks for Stage 3 verification.")

        llm_verifier = None
        decider_pruner = None
        approved_stage3: list[MergeCluster] = []
        skipped_notes: list[dict[str, Any]] = []
        stage3_stats: dict[str, Any] = {}

        async with aiohttp.ClientSession() as session:
            avail_llm_models = (
                await _discover_models(session, args.llm_url, args.llm_api_key)
                if (not args.decider_only and args.llm_url)
                else []
            )
            avail_dec_models = (
                await _discover_models(session, args.decider_url, args.decider_api_key)
                if (not args.no_decider and args.decider_url)
                else []
            )
            all_seen = avail_llm_models or avail_dec_models
            if all_seen:
                print(f"[Preflight] Available proxy models: {all_seen}", flush=True)

            if not args.decider_only and args.llm_url and args.llm_model:
                resolved_llm = _pick_chat_model(args.llm_model, avail_llm_models)
                if resolved_llm:
                    llm_verifier = LLMClusterVerifier(
                        session,
                        args.llm_url,
                        model=resolved_llm,
                        api_key=args.llm_api_key,
                    )
                    print(f"[Preflight] LLM Verifier enabled: {llm_verifier.url} (model={resolved_llm})", flush=True)
                else:
                    print("[Preflight] No suitable chat model found for LLM Verifier; relying on DeciderPruner.", flush=True)

            if not args.no_decider and args.decider_url:
                resolved_dec = _pick_decider_model(args.decider_model, avail_dec_models)
                if resolved_dec:
                    decider_pruner = DeciderPruner(
                        session,
                        args.decider_url,
                        model=resolved_dec,
                        api_key=args.decider_api_key,
                        question_type=args.decider_question_type,
                    )
                    print(
                        f"[Preflight] Decider Pruner enabled: {decider_pruner.url} "
                        f"(model={resolved_dec}, type={decider_pruner.question_type})",
                        flush=True,
                    )

            if blocks:
                approved_stage3, skipped_notes = await verify_and_prune_blocks(
                    blocks,
                    llm_verifier=llm_verifier,
                    decider_pruner=decider_pruner,
                    min_confidence=args.min_confidence,
                    stats_out=stage3_stats,
                )
                print(f"[Stage 3 Summary] {json.dumps(stage3_stats, ensure_ascii=False)}", flush=True)

        final_clusters = consolidate_final_clusters(tier1_clusters, approved_stage3)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        report_path = runs_dir / f"review_report_{ts}.md"
        backup_path = runs_dir / f"backup_{ts}.json"

        apply_stats: dict[str, Any] | None = None
        if not args.dry_run and final_clusters:
            print(
                f"Applying {len(final_clusters)} high-confidence clusters "
                f"(saving rollback backup to {backup_path})..."
            )
            apply_stats = await apply_merges_with_backup(pool, final_clusters, backup_path=backup_path)
            print(f"Apply completed: {apply_stats}")
        else:
            print("Dry-run active (or 0 clusters found): database was NOT modified.")

        write_review_report(
            report_path,
            total_before=total_before,
            clusters=final_clusters,
            skipped_notes=skipped_notes,
            applied=bool(not args.dry_run and final_clusters),
            apply_stats=apply_stats,
        )
        elapsed = time.monotonic() - t0
        summary = {
            "entities_before": total_before,
            "clusters_total": len(final_clusters),
            "duplicates_consolidated": sum(len(c.loser_entity_ids) for c in final_clusters),
            "entities_after": total_before - sum(len(c.loser_entity_ids) for c in final_clusters),
            "report_path": str(report_path),
            "elapsed_sec": round(elapsed, 2),
            "stage3_stats": stage3_stats,
            **(apply_stats or {}),
        }
        print(f"Summary ({elapsed:.1f}s): {json.dumps(summary, ensure_ascii=False)}")
        if apply_stats:
            print(
                "\n[NEXT] Refresh tgbot's catalog vector cache so old entity IDs are cleared:\n"
                "  docker exec tgbot-worker rm -f /app/.cache/qut_rag_catalog/entities_vectors.json\n"
                "  docker compose -f client/tgbot/docker-compose.yaml restart tgbot tgbot-worker"
            )
        return summary
    finally:
        await pool.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="High-confidence database-wide ConversationEntity deduplicator.")
    p.add_argument("--database-url", default=DEFAULT_DATABASE_URL)
    p.add_argument("--llm-url", default=DEFAULT_LLM_URL)
    p.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    p.add_argument("--llm-api-key", default=os.getenv("LLM_API_KEY"))
    p.add_argument("--decider-url", default=DEFAULT_DECIDER_URL)
    p.add_argument("--decider-model", default=DEFAULT_DECIDER_MODEL)
    p.add_argument("--decider-api-key", default=os.getenv("DECIDER_API_KEY"))
    p.add_argument("--decider-question-type", default=DEFAULT_DECIDER_QUESTION_TYPE)
    p.add_argument("--decider-only", action="store_true", help="Skip chat LLM verifier and verify clusters with decider model only.")
    p.add_argument("--no-decider", action="store_true", help="Skip binary decider pruning step.")
    p.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE)
    p.add_argument("--fuzzy-threshold", type=float, default=float(os.getenv("FUZZY_THRESHOLD", "84.0")))
    p.add_argument("--embed-threshold", type=float, default=float(os.getenv("EMBED_THRESHOLD", "0.88")))
    p.add_argument("--catalog-cache-json", default=os.getenv("CATALOG_CACHE_JSON", ""))
    p.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    p.add_argument("--dry-run", action="store_true", help="Plan and write review report without modifying Postgres.")
    p.add_argument("--rollback", default="", help="Path to backup_<timestamp>.json to undo a merge run.")
    return p.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(run_pipeline(parse_args()))
