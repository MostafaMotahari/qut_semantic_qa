"""
Claim-Graph Execution Engine & Precision Reranker:
  - Recursive topic tree expansion (`ConversationTopic.parent_id`)
  - 3-Rung Co-occurrence Ladder (Claim Intersection -> Conversation Bridge -> Labeled Split)
  - 2-Hop Graph Discovery + Bayesian Scorecard + Stratified Per-Candidate Sampling
  - Composite Precision Scoring (entity, topic, vector, lexical, recency, reactions, type fit)
  - Near-duplicate claim clustering & verbatim `source_messages` hydration
  - Optional surgical Mizan-Decider verification on borderline claims
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import re
import time
from typing import Any

import aiohttp

from .catalog_linker import CatalogIndex
from .embed_client import EmbedClient
from .flow_tracer import PipelineTracer
from .persian_norm import normalize_lookup_key, significant_tokens
from .planner_schemas import PipelineConfig, QueryPlan, RecencyMode, SubQuerySpec


@dataclass(slots=True)
class SourceMessageQuote:
    message_id: int
    date_str: str
    sender_name: str
    text: str
    like_reactions: int = 0
    dislike_reactions: int = 0
    heart_reactions: int = 0


@dataclass(slots=True)
class ExecutedClaim:
    claim_id: int
    conversation_id: int
    claim_text: str
    claim_type: str | None
    sentiment: str | None
    evidence_basis: str | None
    entity_confidence: float
    topic_confidence: float
    vector_similarity: float
    lexical_score: float
    recency_score: float
    reaction_score: float
    final_score: float
    cooccurrence_rung: int
    latest_date: datetime | None
    net_reactions: int
    matched_topics: list[str] = field(default_factory=list)
    matched_entities: list[str] = field(default_factory=list)
    support_count: int = 1
    source_quotes: list[SourceMessageQuote] = field(default_factory=list)
    decider_verdict: str | None = None


@dataclass(slots=True)
class DiscoveredCandidateSummary:
    entity_id: int
    canonical_name: str
    entity_type: str | None
    description: str | None
    total_claims: int
    pos_count: int
    neg_count: int
    neu_count: int
    mix_count: int
    latest_date_str: str
    bayesian_score: float
    constraint_penalty: float = 0.0
    claims: list[ExecutedClaim] = field(default_factory=list)


@dataclass(slots=True)
class SubQueryExecutionResult:
    sub_query_id: str
    label: str
    mode: str
    claims: list[ExecutedClaim] = field(default_factory=list)
    discovered_candidates: list[DiscoveredCandidateSummary] = field(default_factory=list)
    rung_used: int = 1
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ExecutionResult:
    subquery_results: list[SubQueryExecutionResult] = field(default_factory=list)
    fallback_threads: list[dict[str, Any]] = field(default_factory=list)
    total_claims_kept: int = 0
    decider_checked: int = 0
    decider_pruned: int = 0
    elapsed_ms: float = 0.0


def _fmt_vector(vec: list[float]) -> str:
    return "[" + ",".join(map(str, vec)) + "]"


def _format_date(val: Any) -> str:
    if val is None:
        return "-"
    if hasattr(val, "strftime"):
        return val.strftime("%Y-%m-%d")
    return str(val)[:10]


def _recency_decay(latest_dt: datetime | None, recency_mode: RecencyMode, now: datetime) -> float:
    if latest_dt is None:
        return 0.35
    dt = latest_dt if latest_dt.tzinfo is not None else latest_dt.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    age_months = age_days / 30.4
    if recency_mode == "strict_recent":
        tau = 6.0
    elif recency_mode == "prefer_recent":
        tau = 12.0
    elif recency_mode == "historical":
        return 0.75
    else:
        tau = 24.0
    return math.exp(-age_months / tau)


def _compute_composite_score(
    row: dict[str, Any],
    sq: SubQuerySpec,
    expanded_topic_weights: dict[int, float],
    cooccurrence_rung: int,
    now: datetime,
) -> ExecutedClaim:
    ent_conf = float(row.get("entity_conf") or 0.0)
    vec_sim = max(0.0, float(row.get("vector_sim") or 0.0))

    # Topic alignment score
    topic_ids = row.get("topic_ids") or []
    topic_confs = row.get("topic_confs") or []
    topic_names = row.get("topic_names") or []
    best_top_score = 0.0
    matched_topics: list[str] = []
    for tid, tconf, tname in zip(topic_ids, topic_confs, topic_names):
        if tid is None:
            continue
        tid_int = int(tid)
        conf_val = float(tconf or 0.0)
        if tid_int in expanded_topic_weights:
            w = expanded_topic_weights[tid_int]
            best_top_score = max(best_top_score, min(1.0, conf_val * min(1.2, w)))
        if tname:
            matched_topics.append(str(tname))

    # Lexical keyword overlap on claim_text
    claim_text = str(row.get("claim_text") or "")
    norm_claim = normalize_lookup_key(claim_text)
    kw_hits = 0
    for kw in sq.lexical_keywords:
        nk = normalize_lookup_key(kw)
        if nk and nk in norm_claim:
            kw_hits += 1
    lex_score = min(1.0, kw_hits / max(1, min(4, len(sq.lexical_keywords)))) if sq.lexical_keywords else 0.0

    latest_dt = row.get("latest_date")
    rec_score = _recency_decay(latest_dt, sq.recency_mode, now)

    likes = int(row.get("sum_likes") or 0)
    hearts = int(row.get("sum_hearts") or 0)
    dislikes = int(row.get("sum_dislikes") or 0)
    net_rx = max(0, int(likes + 1.5 * hearts - dislikes))
    rx_score = min(1.0, math.log1p(net_rx) / 3.0)

    ctype = (row.get("claim_type") or "").strip().lower() or None
    type_bonus = 0.0
    if ctype and sq.preferred_claim_types:
        if ctype in sq.preferred_claim_types[:2]:
            type_bonus = 0.08
        elif ctype in sq.preferred_claim_types:
            type_bonus = 0.03
    if ctype == "rumor" and "fact" in sq.preferred_claim_types[:2]:
        type_bonus -= 0.12

    rung_bonus = 0.16 if cooccurrence_rung == 1 and sq.required_entities else (0.06 if cooccurrence_rung == 2 else 0.0)
    rec_weight = 0.20 if sq.recency_mode == "strict_recent" else (0.14 if sq.recency_mode == "prefer_recent" else 0.09)

    final = (
        0.26 * ent_conf
        + 0.22 * best_top_score
        + 0.24 * vec_sim
        + 0.10 * lex_score
        + rec_weight * rec_score
        + 0.06 * rx_score
        + type_bonus
        + rung_bonus
    )

    return ExecutedClaim(
        claim_id=int(row["claim_id"]),
        conversation_id=int(row["conversation_id"]),
        claim_text=claim_text,
        claim_type=ctype,
        sentiment=(row.get("sentiment") or "").strip().lower() or None,
        evidence_basis=row.get("evidence_basis"),
        entity_confidence=round(ent_conf, 3),
        topic_confidence=round(best_top_score, 3),
        vector_similarity=round(vec_sim, 4),
        lexical_score=round(lex_score, 3),
        recency_score=round(rec_score, 3),
        reaction_score=round(rx_score, 3),
        final_score=round(final, 4),
        cooccurrence_rung=cooccurrence_rung,
        latest_date=latest_dt,
        net_reactions=net_rx,
        matched_topics=matched_topics,
        matched_entities=[str(n) for n in (row.get("entity_names") or []) if n],
    )


def _cluster_similar_claims(claims: list[ExecutedClaim], max_keep: int) -> list[ExecutedClaim]:
    """
    Merge near-duplicate claims (same sentiment + high token overlap) so repeated
    student opinions become a consensus count instead of wasting context slots.
    """
    if len(claims) <= 1:
        return claims[:max_keep]

    kept: list[ExecutedClaim] = []
    kept_tokens: list[set[str]] = []

    for cand in claims:
        c_toks = set(significant_tokens(cand.claim_text, min_len=2))
        merged = False
        if len(c_toks) >= 3:
            for rep, r_toks in zip(kept, kept_tokens):
                if cand.sentiment == rep.sentiment and r_toks:
                    inter = len(c_toks & r_toks)
                    union = len(c_toks | r_toks)
                    jaccard = inter / union if union else 0.0
                    if jaccard >= 0.72:
                        rep.support_count += 1
                        merged = True
                        break
        if not merged:
            kept.append(cand)
            kept_tokens.append(c_toks)
            if len(kept) >= max_keep:
                break
    return kept


def _diversify_discovery_claims(claims: list[ExecutedClaim], limit: int) -> list[ExecutedClaim]:
    """Select up to `limit` claims per discovered candidate covering distinct topics & sentiments."""
    if len(claims) <= limit:
        return claims
    selected: list[ExecutedClaim] = []
    seen_topics: set[str] = set()
    seen_sentiments: set[str] = set()

    # Pass 1: maximize topic + sentiment diversity
    for c in claims:
        primary_topic = c.matched_topics[0] if c.matched_topics else ""
        sent = c.sentiment or "neutral"
        if (primary_topic and primary_topic not in seen_topics) or sent not in seen_sentiments:
            selected.append(c)
            if primary_topic:
                seen_topics.add(primary_topic)
            seen_sentiments.add(sent)
            if len(selected) >= limit:
                return selected

    selected_ids = {c.claim_id for c in selected}
    for c in claims:
        if c.claim_id not in selected_ids:
            selected.append(c)
            if len(selected) >= limit:
                break
    return selected


def _expand_topics_for_subquery(sq: SubQuerySpec, catalog: CatalogIndex) -> dict[int, float]:
    weights: dict[int, float] = {}
    for t in sq.topics:
        if t.topic_id is None:
            continue
        weights[t.topic_id] = max(weights.get(t.topic_id, 0.0), t.weight)
        if t.expand_children:
            for child_id in catalog.expand_topic_ids([t.topic_id]):
                child_w = t.weight if child_id == t.topic_id else t.weight * 0.88
                weights[child_id] = max(weights.get(child_id, 0.0), child_w)
    return weights


async def _fetch_claims_by_ids_enriched(
    conn: Any,
    claim_ids: list[int],
    query_vec_str: str | None,
    *,
    entity_conf_map: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    if not claim_ids:
        return []
    if query_vec_str:
        sim_expr = "CASE WHEN cc.embedding IS NOT NULL THEN 1 - (cc.embedding <=> $2::vector) ELSE 0.0 END"
        params: list[Any] = [claim_ids, query_vec_str]
    else:
        sim_expr = "0.0"
        params = [claim_ids]

    sql = f"""
        SELECT
            cc.id AS claim_id,
            cc.conversation_id,
            cc.claim_text,
            cc.claim_type,
            cc.evidence_basis,
            cc.sentiment,
            {sim_expr} AS vector_sim,
            COALESCE(top_agg.topic_ids, ARRAY[]::int[]) AS topic_ids,
            COALESCE(top_agg.topic_confs, ARRAY[]::float8[]) AS topic_confs,
            COALESCE(top_agg.topic_names, ARRAY[]::text[]) AS topic_names,
            COALESCE(ent_agg.entity_names, ARRAY[]::text[]) AS entity_names,
            msg_agg.latest_date,
            COALESCE(msg_agg.sum_likes, 0)::int AS sum_likes,
            COALESCE(msg_agg.sum_dislikes, 0)::int AS sum_dislikes,
            COALESCE(msg_agg.sum_hearts, 0)::int AS sum_hearts
        FROM conversationclaim AS cc
        LEFT JOIN LATERAL (
            SELECT
                ARRAY_AGG(ctc.topic_id) AS topic_ids,
                ARRAY_AGG(ctc.confidence) AS topic_confs,
                ARRAY_AGG(ct.name) AS topic_names
            FROM conversationtopicclaim AS ctc
            JOIN conversationtopic AS ct ON ct.id = ctc.topic_id
            WHERE ctc.claim_id = cc.id
        ) AS top_agg ON TRUE
        LEFT JOIN LATERAL (
            SELECT ARRAY_AGG(ce.canonical_name ORDER BY cec.confidence DESC NULLS LAST) AS entity_names
            FROM conversationentityclaim AS cec
            JOIN conversationentity AS ce ON ce.id = cec.entity_id
            WHERE cec.claim_id = cc.id
        ) AS ent_agg ON TRUE
        LEFT JOIN LATERAL (
            SELECT
                MAX(m.date) AS latest_date,
                SUM(m.like_reactions) AS sum_likes,
                SUM(m.dislike_reactions) AS sum_dislikes,
                SUM(m.heart_reactions) AS sum_hearts
            FROM conversation_claim_source_message AS ccsm
            JOIN message AS m ON m.id = ccsm.message_id
            WHERE ccsm.claim_id = cc.id
        ) AS msg_agg ON TRUE
        WHERE cc.id = ANY($1::int[]);
    """
    rows = await conn.execute_query_dict(sql, params)
    if entity_conf_map:
        for r in rows:
            r["entity_conf"] = entity_conf_map.get(int(r["claim_id"]), 0.75)
    return rows


async def _query_rung_claim_ids(
    conn: Any,
    req_entity_ids: list[int],
    excluded_entity_ids: list[int],
    exclude_claim_types: list[str],
    *,
    min_confidence: float = 0.60,
    date_after: datetime | None = None,
    rung: int = 1,
    limit: int = 60,
) -> dict[int, float]:
    """Return `{claim_id: avg_entity_confidence}` for Rung 1, 2, or 3."""
    params: list[Any] = []

    def _bind(val: Any) -> int:
        params.append(val)
        return len(params)

    if rung == 1:
        p_ent = _bind(req_entity_ids)
        p_conf = _bind(min_confidence)
        p_sec = None
    elif rung == 2:
        p_ent = _bind(req_entity_ids[0])
        p_conf = _bind(min_confidence)
        p_sec = _bind(req_entity_ids[1:])
    else:
        p_ent = _bind(req_entity_ids[0])
        p_conf = _bind(min_confidence)
        p_sec = None

    excl_entity_clause = ""
    if excluded_entity_ids:
        p_excl = _bind(excluded_entity_ids)
        excl_entity_clause = f"""
            AND NOT EXISTS (
                SELECT 1 FROM conversationentityclaim ex
                WHERE ex.claim_id = cc.id AND ex.entity_id = ANY(${p_excl}::int[])
            )
        """

    excl_type_clause = ""
    if exclude_claim_types:
        p_type = _bind(exclude_claim_types)
        excl_type_clause = f"AND (cc.claim_type IS NULL OR cc.claim_type <> ALL(${p_type}::text[]))"

    date_clause = ""
    if date_after is not None:
        p_date = _bind(date_after)
        date_clause = f"""
            AND EXISTS (
                SELECT 1
                FROM conversation_claim_source_message ccsm_d
                JOIN message m_d ON m_d.id = ccsm_d.message_id
                WHERE ccsm_d.claim_id = cc.id AND m_d.date >= ${p_date}::timestamptz
            )
        """

    p_limit = _bind(limit)

    if rung == 1:
        sql = f"""
            SELECT
                cc.id AS claim_id,
                AVG(COALESCE(cec.confidence, 0.8)) AS avg_conf
            FROM conversationclaim AS cc
            JOIN conversationentityclaim AS cec ON cec.claim_id = cc.id
            WHERE cec.entity_id = ANY(${p_ent}::int[])
              AND COALESCE(cec.confidence, 0.8) >= ${p_conf}::float8
              {excl_entity_clause}
              {excl_type_clause}
              {date_clause}
            GROUP BY cc.id
            HAVING COUNT(DISTINCT cec.entity_id) = {len(req_entity_ids)}
            ORDER BY AVG(COALESCE(cec.confidence, 0.8)) DESC, cc.id DESC
            LIMIT ${p_limit}::int;
        """
    elif rung == 2:
        # Claims with primary entity whose conversation_id also contains secondary entity(ies)
        sql = f"""
            SELECT
                cc.id AS claim_id,
                COALESCE(cec.confidence, 0.75) AS avg_conf
            FROM conversationclaim AS cc
            JOIN conversationentityclaim AS cec ON cec.claim_id = cc.id
            WHERE cec.entity_id = ${p_ent}::int
              AND COALESCE(cec.confidence, 0.75) >= ${p_conf}::float8
              AND EXISTS (
                  SELECT 1
                  FROM conversationclaim cc2
                  JOIN conversationentityclaim cec2 ON cec2.claim_id = cc2.id
                  WHERE cc2.conversation_id = cc.conversation_id
                    AND cec2.entity_id = ANY(${p_sec}::int[])
                    AND COALESCE(cec2.confidence, 0.75) >= ${p_conf}::float8
              )
              {excl_entity_clause}
              {excl_type_clause}
              {date_clause}
            ORDER BY COALESCE(cec.confidence, 0.75) DESC, cc.id DESC
            LIMIT ${p_limit}::int;
        """
    else:
        # Rung 3: fallback to primary entity alone
        sql = f"""
            SELECT
                cc.id AS claim_id,
                COALESCE(cec.confidence, 0.75) AS avg_conf
            FROM conversationclaim AS cc
            JOIN conversationentityclaim AS cec ON cec.claim_id = cc.id
            WHERE cec.entity_id = ${p_ent}::int
              AND COALESCE(cec.confidence, 0.75) >= ${p_conf}::float8
              {excl_entity_clause}
              {excl_type_clause}
              {date_clause}
            ORDER BY COALESCE(cec.confidence, 0.75) DESC, cc.id DESC
            LIMIT ${p_limit}::int;
        """

    rows = await conn.execute_query_dict(sql, params)
    return {int(r["claim_id"]): float(r["avg_conf"]) for r in rows}


async def _query_topic_and_vector_claim_ids(
    conn: Any,
    sq: SubQuerySpec,
    expanded_topic_ids: list[int],
    excluded_entity_ids: list[int],
    query_vec_str: str | None,
    *,
    date_after: datetime | None = None,
) -> dict[int, float]:
    """Hybrid candidate fetch for topic-only / unconstrained sub-queries."""
    claim_confs: dict[int, float] = {}
    excl_types = list(sq.exclude_claim_types or [])

    def _common_filters(base_idx: int, params: list[Any]) -> str:
        clauses: list[str] = []
        if excluded_entity_ids:
            params.append(excluded_entity_ids)
            clauses.append(
                f"NOT EXISTS (SELECT 1 FROM conversationentityclaim ex WHERE ex.claim_id = cc.id AND ex.entity_id = ANY(${len(params)}::int[]))"
            )
        if excl_types:
            params.append(excl_types)
            clauses.append(
                f"(cc.claim_type IS NULL OR cc.claim_type <> ALL(${len(params)}::text[]))"
            )
        if date_after is not None:
            params.append(date_after)
            clauses.append(
                f"EXISTS (SELECT 1 FROM conversation_claim_source_message ccsm_d JOIN message m_d ON m_d.id = ccsm_d.message_id WHERE ccsm_d.claim_id = cc.id AND m_d.date >= ${len(params)}::timestamptz)"
            )
        return (" AND " + " AND ".join(clauses)) if clauses else ""

    # 1. Topic graph match
    if expanded_topic_ids:
        params: list[Any] = [expanded_topic_ids]
        extra = _common_filters(2, params)
        rows = await conn.execute_query_dict(
            f"""
            SELECT cc.id AS claim_id
            FROM conversationclaim AS cc
            JOIN conversationtopicclaim AS ctc ON ctc.claim_id = cc.id
            WHERE ctc.topic_id = ANY($1::int[])
              AND COALESCE(ctc.confidence, 0.7) >= 0.55
              {extra}
            GROUP BY cc.id
            ORDER BY MAX(COALESCE(ctc.confidence, 0.7)) DESC, cc.id DESC
            LIMIT 45;
            """,
            params,
        )
        for r in rows:
            claim_confs[int(r["claim_id"])] = 0.75

    # 2. Claim vector search (HNSW)
    if query_vec_str:
        params_v: list[Any] = [query_vec_str]
        extra_v = _common_filters(2, params_v)
        rows_v = await conn.execute_query_dict(
            f"""
            SELECT cc.id AS claim_id
            FROM conversationclaim AS cc
            WHERE cc.embedding IS NOT NULL
              {extra_v}
            ORDER BY cc.embedding <=> $1::vector ASC
            LIMIT 40;
            """,
            params_v,
        )
        for r in rows_v:
            claim_confs.setdefault(int(r["claim_id"]), 0.65)

    # 3. Lexical ILIKE keyword hits
    clean_kws = [kw.strip() for kw in sq.lexical_keywords if len(kw.strip()) >= 2][:4]
    if clean_kws:
        params_k: list[Any] = [f"%{kw}%" for kw in clean_kws]
        like_ors = " OR ".join(f"cc.claim_text ILIKE ${i}::text" for i in range(1, len(clean_kws) + 1))
        extra_k = _common_filters(len(params_k) + 1, params_k)
        rows_k = await conn.execute_query_dict(
            f"""
            SELECT cc.id AS claim_id
            FROM conversationclaim AS cc
            WHERE ({like_ors})
              {extra_k}
            ORDER BY cc.id DESC
            LIMIT 25;
            """,
            params_k,
        )
        for r in rows_k:
            claim_confs.setdefault(int(r["claim_id"]), 0.68)

    return claim_confs


async def _execute_standard_subquery(
    conn: Any,
    sq: SubQuerySpec,
    catalog: CatalogIndex,
    query_vec_str: str | None,
    now: datetime,
) -> SubQueryExecutionResult:
    warnings: list[str] = []
    req_ids = [r.entity_id for r in sq.required_entities if r.entity_id is not None]
    # Order primary subject before anchor if Rung 3 relaxes
    subject_first = [r.entity_id for r in sq.required_entities if r.entity_id is not None and r.role != "anchor"]
    anchor_only = [r.entity_id for r in sq.required_entities if r.entity_id is not None and r.role == "anchor"]
    ordered_req_ids = subject_first + anchor_only if subject_first else req_ids

    exc_ids = [r.entity_id for r in sq.excluded_entities if r.entity_id is not None]
    excl_types = list(sq.exclude_claim_types or [])
    expanded_weights = _expand_topics_for_subquery(sq, catalog)
    expanded_topic_ids = list(expanded_weights.keys())

    date_after: datetime | None = None
    if sq.date_after_iso:
        try:
            date_after = datetime.fromisoformat(sq.date_after_iso).replace(tzinfo=timezone.utc)
        except ValueError:
            date_after = None

    rung_used = 1
    claim_conf_map: dict[int, float] = {}

    if ordered_req_ids:
        claim_conf_map = await _query_rung_claim_ids(
            conn, ordered_req_ids, exc_ids, excl_types, min_confidence=0.60, date_after=date_after, rung=1
        )
        if not claim_conf_map:
            claim_conf_map = await _query_rung_claim_ids(
                conn, ordered_req_ids, exc_ids, excl_types, min_confidence=0.35, date_after=date_after, rung=1
            )

        if len(claim_conf_map) < 2 and len(ordered_req_ids) >= 2:
            r2 = await _query_rung_claim_ids(
                conn, ordered_req_ids, exc_ids, excl_types, min_confidence=0.50, date_after=date_after, rung=2
            )
            if r2:
                for cid, conf in r2.items():
                    claim_conf_map.setdefault(cid, conf * 0.90)
                if not claim_conf_map or len(claim_conf_map) == len(r2):
                    rung_used = 2

        if not claim_conf_map and len(ordered_req_ids) >= 2:
            r3 = await _query_rung_claim_ids(
                conn, ordered_req_ids, exc_ids, excl_types, min_confidence=0.50, date_after=date_after, rung=3
            )
            if r3:
                claim_conf_map = r3
                rung_used = 3
                warnings.append(
                    f"مورد «{sq.label}» ترکیب مستقیمی بین موجودیت‌های هم‌زمان نداشت؛ نظرات کلی‌تر نمایش داده شد."
                )

        # Relax strict date cutoff gracefully if zero claims matched recent window
        if not claim_conf_map and date_after is not None:
            claim_conf_map = await _query_rung_claim_ids(
                conn, ordered_req_ids, exc_ids, excl_types, min_confidence=0.45, date_after=None, rung=1
            )
            if claim_conf_map:
                warnings.append("در بازه زمانی جدید ادعایی یافت نشد؛ ادعاهای قدیمی‌تر آرشیو بازیابی شدند.")
    else:
        claim_conf_map = await _query_topic_and_vector_claim_ids(
            conn, sq, expanded_topic_ids, exc_ids, query_vec_str, date_after=date_after
        )
        if not claim_conf_map and date_after is not None:
            claim_conf_map = await _query_topic_and_vector_claim_ids(
                conn, sq, expanded_topic_ids, exc_ids, query_vec_str, date_after=None
            )
            if claim_conf_map:
                warnings.append("در بازه زمانی جدید ادعایی یافت نشد؛ ادعاهای قدیمی‌تر آرشیو بازیابی شدند.")

    if not claim_conf_map:
        return SubQueryExecutionResult(
            sub_query_id=sq.sub_query_id,
            label=sq.label,
            mode="standard",
            rung_used=rung_used,
            warnings=warnings,
        )

    rows = await _fetch_claims_by_ids_enriched(
        conn, list(claim_conf_map.keys()), query_vec_str, entity_conf_map=claim_conf_map
    )
    scored = [
        _compute_composite_score(row, sq, expanded_weights, rung_used, now)
        for row in rows
    ]
    scored.sort(key=lambda c: c.final_score, reverse=True)
    clustered = _cluster_similar_claims(scored, sq.quota_claims)

    return SubQueryExecutionResult(
        sub_query_id=sq.sub_query_id,
        label=sq.label,
        mode="standard",
        claims=clustered,
        rung_used=rung_used,
        warnings=warnings,
    )


async def _execute_discovery_subquery(
    conn: Any,
    sq: SubQuerySpec,
    catalog: CatalogIndex,
    config: PipelineConfig,
    query_vec_str: str | None,
    now: datetime,
) -> SubQueryExecutionResult:
    """
    2-Hop Graph Discovery + Bayesian Scorecard + Stratified Per-Candidate Quota.
    Handles queries like 'برای درس ریاضی یک کدوم رو بردارم؟' and multi-hop attribute discovery.
    """
    warnings: list[str] = []
    anchor_ids = [r.entity_id for r in sq.required_entities if r.entity_id is not None]
    exc_ids = [r.entity_id for r in sq.excluded_entities if r.entity_id is not None]
    target_type = (sq.target_entity_type or "professor").strip().lower()
    expanded_weights = _expand_topics_for_subquery(sq, catalog)
    expanded_topic_ids = list(expanded_weights.keys())
    excl_types = list(sq.exclude_claim_types or [])

    cand_rows: list[dict[str, Any]] = []
    if anchor_ids:
        # 2-Hop Claim-Level Discovery (bind every optional parameter contiguously)
        params: list[Any] = [anchor_ids, target_type]
        excl_cand_clause = ""
        if exc_ids:
            params.append(exc_ids)
            excl_cand_clause = f"AND NOT (target.id = ANY(${len(params)}::int[]))"
        excl_type_clause_1 = ""
        excl_type_clause_2 = ""
        if excl_types:
            params.append(excl_types)
            p_exct = len(params)
            excl_type_clause_1 = f"AND (cc.claim_type IS NULL OR cc.claim_type <> ALL(${p_exct}::text[]))"
            excl_type_clause_2 = f"AND (cc2.claim_type IS NULL OR cc2.claim_type <> ALL(${p_exct}::text[]))"

        cand_rows = await conn.execute_query_dict(
            f"""
            SELECT
                target.id AS entity_id,
                target.canonical_name,
                target.entity_type,
                target.description,
                COUNT(DISTINCT cc.id)::int AS total_claims,
                COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'positive')::int AS pos_cnt,
                COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'negative')::int AS neg_cnt,
                COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'neutral')::int AS neu_cnt,
                COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'mixed')::int AS mix_cnt,
                MAX(m.date) AS latest_date
            FROM conversationentityclaim AS cec_anchor
            JOIN conversationclaim AS cc ON cc.id = cec_anchor.claim_id
            JOIN conversationentityclaim AS cec_target ON cec_target.claim_id = cc.id
            JOIN conversationentity AS target ON target.id = cec_target.entity_id
            LEFT JOIN conversation_claim_source_message AS ccsm ON ccsm.claim_id = cc.id
            LEFT JOIN message AS m ON m.id = ccsm.message_id
            WHERE cec_anchor.entity_id = ANY($1::int[])
              AND COALESCE(cec_anchor.confidence, 0.8) >= 0.60
              AND COALESCE(cec_target.confidence, 0.8) >= 0.60
              AND target.entity_type = $2::text
              AND NOT (target.id = ANY($1::int[]))
              {excl_cand_clause}
              {excl_type_clause_1}
            GROUP BY target.id, target.canonical_name, target.entity_type, target.description
            ORDER BY total_claims DESC, latest_date DESC NULLS LAST
            LIMIT 25;
            """,
            params,
        )

        # Conversation-level 2-hop bridge if claim-level yielded fewer than 2 candidates
        if len(cand_rows) < 2:
            bridge_rows = await conn.execute_query_dict(
                f"""
                SELECT
                    target.id AS entity_id,
                    target.canonical_name,
                    target.entity_type,
                    target.description,
                    COUNT(DISTINCT cc2.id)::int AS total_claims,
                    COUNT(DISTINCT cc2.id) FILTER (WHERE cc2.sentiment = 'positive')::int AS pos_cnt,
                    COUNT(DISTINCT cc2.id) FILTER (WHERE cc2.sentiment = 'negative')::int AS neg_cnt,
                    COUNT(DISTINCT cc2.id) FILTER (WHERE cc2.sentiment = 'neutral')::int AS neu_cnt,
                    COUNT(DISTINCT cc2.id) FILTER (WHERE cc2.sentiment = 'mixed')::int AS mix_cnt,
                    MAX(m.date) AS latest_date
                FROM conversationentityclaim AS cec_anchor
                JOIN conversationclaim AS cc1 ON cc1.id = cec_anchor.claim_id
                JOIN conversationclaim AS cc2 ON cc2.conversation_id = cc1.conversation_id
                JOIN conversationentityclaim AS cec_target ON cec_target.claim_id = cc2.id
                JOIN conversationentity AS target ON target.id = cec_target.entity_id
                LEFT JOIN conversation_claim_source_message AS ccsm ON ccsm.claim_id = cc2.id
                LEFT JOIN message AS m ON m.id = ccsm.message_id
                WHERE cec_anchor.entity_id = ANY($1::int[])
                  AND target.entity_type = $2::text
                  AND NOT (target.id = ANY($1::int[]))
                  {excl_cand_clause}
                  {excl_type_clause_2}
                GROUP BY target.id, target.canonical_name, target.entity_type, target.description
                ORDER BY total_claims DESC, latest_date DESC NULLS LAST
                LIMIT 25;
                """,
                params,
            )
            seen_eids = {int(r["entity_id"]) for r in cand_rows}
            for br in bridge_rows:
                if int(br["entity_id"]) not in seen_eids:
                    cand_rows.append(br)
                    seen_eids.add(int(br["entity_id"]))
    else:
        # Topic-driven open discovery (no anchor entity; contiguous $1..$k params)
        params_t: list[Any] = [target_type]
        topic_join = ""
        if expanded_topic_ids:
            params_t.append(expanded_topic_ids)
            topic_join = (
                f"JOIN conversationtopicclaim AS ctc ON ctc.claim_id = cc.id AND ctc.topic_id = ANY(${len(params_t)}::int[])"
            )
        excl_open_clause = ""
        if exc_ids:
            params_t.append(exc_ids)
            excl_open_clause = f"AND NOT (target.id = ANY(${len(params_t)}::int[]))"
        excl_open_type_clause = ""
        if excl_types:
            params_t.append(excl_types)
            excl_open_type_clause = f"AND (cc.claim_type IS NULL OR cc.claim_type <> ALL(${len(params_t)}::text[]))"

        cand_rows = await conn.execute_query_dict(
            f"""
            SELECT
                target.id AS entity_id,
                target.canonical_name,
                target.entity_type,
                target.description,
                COUNT(DISTINCT cc.id)::int AS total_claims,
                COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'positive')::int AS pos_cnt,
                COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'negative')::int AS neg_cnt,
                COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'neutral')::int AS neu_cnt,
                COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'mixed')::int AS mix_cnt,
                MAX(m.date) AS latest_date
            FROM conversationentity AS target
            JOIN conversationentityclaim AS cec ON cec.entity_id = target.id
            JOIN conversationclaim AS cc ON cc.id = cec.claim_id
            {topic_join}
            LEFT JOIN conversation_claim_source_message AS ccsm ON ccsm.claim_id = cc.id
            LEFT JOIN message AS m ON m.id = ccsm.message_id
            WHERE target.entity_type = $1::text
              AND COALESCE(cec.confidence, 0.8) >= 0.65
              {excl_open_clause}
              {excl_open_type_clause}
            GROUP BY target.id, target.canonical_name, target.entity_type, target.description
            ORDER BY total_claims DESC, latest_date DESC NULLS LAST
            LIMIT 25;
            """,
            params_t,
        )

    if not cand_rows:
        # Fall back to standard sub-query if no target entities were discovered
        std = await _execute_standard_subquery(conn, sq, catalog, query_vec_str, now)
        std.warnings.append(f"موجودیتی از نوع {target_type} برای مقایسه مستقیم یافت نشد.")
        return std

    # Apply sentiment_constraints penalty per candidate when requested (e.g., "پروژه سنگین نده")
    cand_ids = [int(r["entity_id"]) for r in cand_rows]
    constraint_penalties: dict[int, float] = {eid: 0.0 for eid in cand_ids}
    if sq.sentiment_constraints:
        for sc in sq.sentiment_constraints:
            sc_topic = catalog.resolve_topic_ref(topic_id=None, topic_name=sc.topic_name) if sc.topic_name else None
            sc_tids = catalog.expand_topic_ids([sc_topic.id]) if sc_topic else []
            if not sc_tids:
                continue
            sc_rows = await conn.execute_query_dict(
                """
                SELECT
                    cec.entity_id,
                    COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'negative')::int AS neg_cnt,
                    COUNT(DISTINCT cc.id) FILTER (WHERE cc.sentiment = 'positive')::int AS pos_cnt
                FROM conversationentityclaim AS cec
                JOIN conversationclaim AS cc ON cc.id = cec.claim_id
                JOIN conversationtopicclaim AS ctc ON ctc.claim_id = cc.id
                WHERE cec.entity_id = ANY($1::int[])
                  AND ctc.topic_id = ANY($2::int[])
                  AND COALESCE(ctc.confidence, 0.7) >= 0.60
                GROUP BY cec.entity_id;
                """,
                [cand_ids, sc_tids],
            )
            for sr in sc_rows:
                eid = int(sr["entity_id"])
                neg_c = int(sr["neg_cnt"] or 0)
                pos_c = int(sr["pos_cnt"] or 0)
                if sc.desired_sentiment == "not_negative" and neg_c > pos_c:
                    constraint_penalties[eid] += min(0.6, 0.25 * (neg_c - pos_c))
                elif sc.desired_sentiment == "positive" and pos_c == 0 and neg_c > 0:
                    constraint_penalties[eid] += 0.35

    # Bayesian-smoothed ranking across discovered candidates
    summaries: list[DiscoveredCandidateSummary] = []
    for r in cand_rows:
        eid = int(r["entity_id"])
        pos = int(r["pos_cnt"] or 0)
        neg = int(r["neg_cnt"] or 0)
        neu = int(r["neu_cnt"] or 0)
        mix = int(r["mix_cnt"] or 0)
        tot = int(r["total_claims"] or 0)
        # Bayesian positive ratio + volume log boost + recency + constraint penalty
        pos_rate = (pos + 0.5 * mix + 1.2) / (pos + neg + mix + 2.4)
        vol_boost = min(1.0, math.log1p(tot) / 3.2)
        rec = _recency_decay(r.get("latest_date"), sq.recency_mode, now)
        penalty = constraint_penalties.get(eid, 0.0)
        bayes_score = max(0.0, 0.55 * pos_rate + 0.25 * vol_boost + 0.20 * rec - penalty)

        summaries.append(
            DiscoveredCandidateSummary(
                entity_id=eid,
                canonical_name=str(r["canonical_name"]),
                entity_type=r.get("entity_type"),
                description=r.get("description"),
                total_claims=tot,
                pos_count=pos,
                neg_count=neg,
                neu_count=neu,
                mix_count=mix,
                latest_date_str=_format_date(r.get("latest_date")),
                bayesian_score=round(bayes_score, 4),
                constraint_penalty=round(penalty, 3),
            )
        )

    summaries.sort(key=lambda s: (s.bayesian_score, s.total_claims), reverse=True)
    top_candidates = summaries[: config.max_discovery_candidates]

    # Stratified sampling: fetch top claims per discovered candidate independently
    async def _sample_for_candidate(cand: DiscoveredCandidateSummary) -> None:
        req_pair = [cand.entity_id, *anchor_ids] if anchor_ids else [cand.entity_id]
        cmap = await _query_rung_claim_ids(
            conn, req_pair, exc_ids, excl_types, min_confidence=0.55, rung=1, limit=25
        )
        rung_used = 1
        if not cmap and anchor_ids:
            cmap = await _query_rung_claim_ids(
                conn, req_pair, exc_ids, excl_types, min_confidence=0.45, rung=2, limit=25
            )
            rung_used = 2
        if not cmap:
            cmap = await _query_rung_claim_ids(
                conn, [cand.entity_id], exc_ids, excl_types, min_confidence=0.55, rung=3, limit=20
            )
            rung_used = 3

        rows = await _fetch_claims_by_ids_enriched(
            conn, list(cmap.keys()), query_vec_str, entity_conf_map=cmap
        )
        scored = [
            _compute_composite_score(row, sq, expanded_weights, rung_used, now)
            for row in rows
        ]
        scored.sort(key=lambda c: c.final_score, reverse=True)
        clustered = _cluster_similar_claims(scored, max_keep=config.claims_per_discovery_candidate * 2)
        cand.claims = _diversify_discovery_claims(clustered, config.claims_per_discovery_candidate)

    await asyncio.gather(*[_sample_for_candidate(c) for c in top_candidates])
    top_candidates = [c for c in top_candidates if c.claims]

    return SubQueryExecutionResult(
        sub_query_id=sq.sub_query_id,
        label=sq.label,
        mode="discovery",
        discovered_candidates=top_candidates,
        warnings=warnings,
    )


async def _hydrate_source_messages(
    conn: Any,
    claims: list[ExecutedClaim],
    *,
    max_quotes_per_claim: int = 2,
) -> None:
    """Batch-fetch verbatim `Message` rows via `conversation_claim_source_message`."""
    claim_ids = sorted({c.claim_id for c in claims})
    if not claim_ids:
        return
    rows = await conn.execute_query_dict(
        """
        SELECT
            ccsm.claim_id,
            m.id AS message_id,
            m.date,
            m.text,
            m.normalized_text,
            u.title AS sender_name,
            m.forwarded_from,
            m.like_reactions,
            m.dislike_reactions,
            m.heart_reactions
        FROM conversation_claim_source_message AS ccsm
        JOIN message AS m ON m.id = ccsm.message_id
        LEFT JOIN "user" AS u ON u.id = m.user_id
        WHERE ccsm.claim_id = ANY($1::int[])
        ORDER BY
            (m.like_reactions + m.heart_reactions - m.dislike_reactions) DESC,
            m.date ASC;
        """,
        [claim_ids],
    )
    quotes_by_claim: dict[int, list[SourceMessageQuote]] = {}
    for r in rows:
        cid = int(r["claim_id"])
        bucket = quotes_by_claim.setdefault(cid, [])
        if len(bucket) >= max_quotes_per_claim:
            continue
        raw_txt = (r.get("text") or r.get("normalized_text") or "").strip()
        if not raw_txt:
            continue
        bucket.append(
            SourceMessageQuote(
                message_id=int(r["message_id"]),
                date_str=_format_date(r.get("date")),
                sender_name=str(r.get("sender_name") or r.get("forwarded_from") or "دانشجو"),
                text=raw_txt,
                like_reactions=int(r.get("like_reactions") or 0),
                dislike_reactions=int(r.get("dislike_reactions") or 0),
                heart_reactions=int(r.get("heart_reactions") or 0),
            )
        )

    for c in claims:
        c.source_quotes = quotes_by_claim.get(c.claim_id, [])


def _parse_decider_verdict(data: dict[str, Any], *, is_chat_completions: bool) -> tuple[bool, float]:
    """Return `(is_relevant, confidence)` from either `/v1/systemone` or `/v1/chat/completions`."""
    if is_chat_completions:
        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict) and msg.get("content") is not None:
                content = str(msg["content"]).strip()
        if not content:
            return True, 0.5
        cleaned = re.sub(r"^```(?:json)?\s*\n?(.*?)\n?```$", r"\1", content, flags=re.DOTALL | re.IGNORECASE).strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            s, e = cleaned.find("{"), cleaned.rfind("}")
            parsed = json.loads(cleaned[s : e + 1]) if s != -1 and e > s else {}
        if isinstance(parsed, dict):
            if "is_relevant" in parsed:
                rel = bool(parsed["is_relevant"])
                conf = float(parsed.get("confidence") or 0.9)
                return rel, conf
            choice = str(parsed.get("choice") or "").strip().lower()
            conf = float(parsed.get("confidence") or 0.9)
            if choice in ("no", "irrelevant", "false", "0"):
                return False, conf
        return True, 0.5

    container = data.get("answers") or data.get("questions") or data.get("data") or data
    qd = (
        container.get("relevance_decision") or container.get("decision") or {}
        if isinstance(container, dict)
        else {}
    )
    if not qd and isinstance(container, dict):
        for val in container.values():
            if isinstance(val, dict):
                qd = val
                break
    choice = str(qd.get("choice") or "").strip().lower()
    probs = qd.get("probabilities") or {}
    if choice in ("no", "irrelevant", "false", "0"):
        p_no = float(probs.get("no", qd.get("confidence", 0.9))) if isinstance(probs, dict) else float(qd.get("confidence", 0.9))
        return False, p_no
    return True, float(qd.get("confidence") or 0.9)


async def _verify_borderline_with_decider(
    session: aiohttp.ClientSession,
    query: str,
    claims: list[ExecutedClaim],
    config: PipelineConfig,
) -> tuple[list[ExecutedClaim], int, int]:
    """
    Surgically check Rung 2/3 or low-confidence claims via `llm-proxy`
    (`/v1/systemone` routed to Gemini, OpenRouter Jev, Mizan, or OpenJev, OR direct
    `/v1/chat/completions`). Fails open on network/quota errors.
    """
    borderline = [
        c for c in claims if c.cooccurrence_rung >= 2 or c.entity_confidence < 0.75
    ]
    if not borderline or not config.decider_url:
        return claims, 0, 0

    raw_url = config.decider_url.rstrip("/")
    is_chat = raw_url.endswith("/chat/completions")
    if is_chat:
        url = raw_url
    elif raw_url.endswith("/v1/systemone") or raw_url.endswith("/systemone"):
        url = raw_url
    elif raw_url.endswith("/v1"):
        url = f"{raw_url}/systemone"
    else:
        url = f"{raw_url}/v1/systemone"

    headers = {"Content-Type": "application/json"}
    if config.decider_api_key and config.decider_api_key.strip():
        k = config.decider_api_key.strip()
        headers["Authorization"] = k if k.startswith("Bearer ") else f"Bearer {k}"
        headers["X-API-Key"] = k.removeprefix("Bearer ").strip()

    sem = asyncio.Semaphore(4)
    checked = 0
    pruned_ids: set[int] = set()
    effective_model = (config.decider_model or "general").strip()

    async def _check_one(c: ExecutedClaim) -> None:
        nonlocal checked
        snippet = c.claim_text
        if c.evidence_basis:
            snippet += f"\nشواهد: {c.evidence_basis}"

        if is_chat:
            payload: dict[str, Any] = {
                "model": effective_model,
                "temperature": 0.0,
                "max_tokens": 180,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a strict relevance decider. Return ONLY JSON: "
                            '{"is_relevant": true|false, "confidence": 0.0..1.0, "reason": "..."}. '
                            "Return false if the claim refers to a different professor, course, or topic."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"پرسش کاربر: {query}\n\nادعا:\n{snippet}",
                    },
                ],
            }
        else:
            payload = {
                "model": effective_model,
                "state": {"user_query": query, "conversation": snippet},
                "questions": {
                    "relevance_decision": {
                        "type": "choice",
                        "instructions": (
                            "آیا این ادعا مستقیماً به همان شخص، درس یا موضوع پرسیده‌شده در سؤال کاربر مربوط است؟ "
                            "اگر نام استاد یا درس متفاوت یا نامربوط است، no بزنید."
                        ),
                        "criteria": {
                            "yes": "مرتبط و دقیقاً مطابق با موجودیت و پرسش کاربر است.",
                            "no": "نامرتبط است یا درباره شخص/درس دیگری است.",
                        },
                    }
                },
            }

        async with sem:
            try:
                async with session.post(
                    url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=15.0)
                ) as resp:
                    if resp.status != 200:
                        return
                    data = await resp.json()
                    checked += 1
                    is_rel, conf = _parse_decider_verdict(data, is_chat_completions=is_chat)
                    if not is_rel and conf >= 0.65:
                        c.decider_verdict = "PRUNED"
                        pruned_ids.add(c.claim_id)
                    else:
                        c.decider_verdict = "KEPT"
            except Exception:
                return

    await asyncio.gather(*[_check_one(c) for c in borderline[:12]])
    kept = [c for c in claims if c.claim_id not in pruned_ids]
    return kept, checked, len(pruned_ids)


# Backward-compatible alias
_verify_borderline_with_mizan = _verify_borderline_with_decider


async def _fallback_raw_message_search(
    conn: Any,
    query: str,
    query_vec_str: str | None,
    unmatched_mentions: list[str],
) -> list[dict[str, Any]]:
    """
    Targeted fallback ONLY when claim search returned zero hits AND the query named
    an entity missing from `conversationentity`.
    """
    rows: list[dict[str, Any]] = []
    if unmatched_mentions:
        clean_terms = [f"%{t.strip()}%" for t in unmatched_mentions if len(t.strip()) >= 2][:3]
        if clean_terms:
            like_sql = " OR ".join(
                f"COALESCE(m.text, m.normalized_text, '') ILIKE ${i}::text"
                for i in range(1, len(clean_terms) + 1)
            )
            rows = await conn.execute_query_dict(
                f"""
                SELECT
                    m.id, m.date, m.text, m.normalized_text, m.reply_root_id,
                    u.title AS sender_name, m.forwarded_from
                FROM message AS m
                LEFT JOIN "user" AS u ON u.id = m.user_id
                WHERE ({like_sql})
                ORDER BY m.date DESC
                LIMIT 10;
                """,
                clean_terms,
            )

    if not rows and query_vec_str:
        rows = await conn.execute_query_dict(
            """
            SELECT
                m.id, m.date, m.text, m.normalized_text, m.reply_root_id,
                u.title AS sender_name, m.forwarded_from,
                1 - (m.embedding <=> $1::vector) AS similarity
            FROM message AS m
            LEFT JOIN "user" AS u ON u.id = m.user_id
            WHERE m.embedding IS NOT NULL
            ORDER BY m.embedding <=> $1::vector ASC
            LIMIT 5;
            """,
            [query_vec_str],
        )

    out: list[dict[str, Any]] = []
    for r in rows:
        txt = (r.get("text") or r.get("normalized_text") or "").strip()
        if not txt:
            continue
        out.append(
            {
                "id": int(r["id"]),
                "date": _format_date(r.get("date")),
                "sender_name": str(r.get("sender_name") or r.get("forwarded_from") or "دانشجو"),
                "text": txt,
                "reply_root_id": r.get("reply_root_id"),
                "similarity": round(float(r.get("similarity") or 0.0), 4),
            }
        )
    return out


async def execute_query_plan(
    conn: Any,
    session: aiohttp.ClientSession,
    plan: QueryPlan,
    catalog: CatalogIndex,
    config: PipelineConfig,
    *,
    embed_client: EmbedClient | None = None,
    base_query_vector: list[float] | None = None,
    tracer: PipelineTracer | None = None,
) -> ExecutionResult:
    """Execute all `SubQuerySpec`s in a `QueryPlan` concurrently, hydrate quotes, and optionally verify."""
    t0 = time.monotonic()
    if plan.mode in ("out_of_scope", "clarification_needed") or not plan.sub_queries:
        return ExecutionResult(elapsed_ms=round((time.monotonic() - t0) * 1000, 2))

    # Step 3a: Batch-embed sub-query semantic queries (reusing base_query_vector when unchanged)
    if tracer is not None:
        await tracer.start_step("3a_subquery_embed", {"sub_queries": len(plan.sub_queries)})

    subquery_vecs: list[list[float]] = [[] for _ in plan.sub_queries]
    reused_count = 0
    embedded_count = 0
    if embed_client is not None:
        to_embed_idx: list[int] = []
        to_embed_texts: list[str] = []
        for idx, sq in enumerate(plan.sub_queries):
            if base_query_vector and sq.semantic_query == plan.rewritten_query:
                subquery_vecs[idx] = base_query_vector
                reused_count += 1
            else:
                to_embed_idx.append(idx)
                to_embed_texts.append(sq.semantic_query)
        if to_embed_texts:
            try:
                vecs = await embed_client.embed_texts(to_embed_texts, is_query=True)
                for idx, v in zip(to_embed_idx, vecs):
                    subquery_vecs[idx] = v
                embedded_count = len(vecs)
            except Exception:
                for idx in to_embed_idx:
                    subquery_vecs[idx] = base_query_vector or []
    elif base_query_vector:
        subquery_vecs = [base_query_vector for _ in plan.sub_queries]
        reused_count = len(plan.sub_queries)

    if tracer is not None:
        if embedded_count == 0 and reused_count == len(plan.sub_queries):
            await tracer.skip_step(
                "3a_subquery_embed",
                "reused base query vector",
                {"reused": reused_count},
            )
        else:
            await tracer.end_step(
                "3a_subquery_embed",
                details={"embedded": embedded_count, "reused": reused_count},
            )

    # Step 3b: Graph / Vector / Discovery SQL & composite reranking
    now = datetime.now(timezone.utc)
    is_discovery = plan.mode in ("entity_discovery", "multi_hop_discovery")
    if tracer is not None:
        await tracer.start_step(
            "3b_claim_graph_sql",
            {"sub_queries": len(plan.sub_queries), "is_discovery": is_discovery},
        )

    async def _run_sq(sq: SubQuerySpec, vec: list[float]) -> tuple[SubQueryExecutionResult, float]:
        t_sq = time.monotonic()
        vec_str = _fmt_vector(vec) if vec else None
        if is_discovery or sq.target_entity_type:
            res = await _execute_discovery_subquery(conn, sq, catalog, config, vec_str, now)
        else:
            res = await _execute_standard_subquery(conn, sq, catalog, vec_str, now)
        return res, round((time.monotonic() - t_sq) * 1000.0, 2)

    paired_results = await asyncio.gather(
        *[_run_sq(sq, vec) for sq, vec in zip(plan.sub_queries, subquery_vecs)]
    )
    results = [item[0] for item in paired_results]
    sq_timings = [
        {
            "id": res.sub_query_id,
            "mode": res.mode,
            "rung": res.rung_used,
            "claims": len(res.claims),
            "discovered": len(res.discovered_candidates),
            "ms": sq_ms,
        }
        for res, sq_ms in paired_results
    ]

    all_claims: list[ExecutedClaim] = []
    for res in results:
        all_claims.extend(res.claims)
        for cand in res.discovered_candidates:
            all_claims.extend(cand.claims)

    if tracer is not None:
        await tracer.end_step(
            "3b_claim_graph_sql",
            details={"candidates_found": len(all_claims), "subqueries": sq_timings},
        )

    # Step 3c: Optional borderline decider pruning via llm-proxy
    decider_checked = 0
    decider_pruned = 0
    borderline_cnt = sum(
        1 for c in all_claims if c.cooccurrence_rung >= 2 or c.entity_confidence < 0.75
    )
    if config.use_decider_on_borderline and all_claims and borderline_cnt > 0:
        if tracer is not None:
            await tracer.start_step(
                "3c_borderline_decider",
                {
                    "borderline_claims": borderline_cnt,
                    "decider_url": config.decider_url,
                    "decider_model": config.decider_model,
                },
            )
        kept_claims, decider_checked, decider_pruned = await _verify_borderline_with_decider(
            session, plan.rewritten_query, all_claims, config
        )
        kept_ids = {c.claim_id for c in kept_claims}
        for res in results:
            res.claims = [c for c in res.claims if c.claim_id in kept_ids]
            for cand in res.discovered_candidates:
                cand.claims = [c for c in cand.claims if c.claim_id in kept_ids]
            res.discovered_candidates = [c for c in res.discovered_candidates if c.claims]
        all_claims = kept_claims
        if tracer is not None:
            await tracer.end_step(
                "3c_borderline_decider",
                details={"checked": decider_checked, "pruned": decider_pruned},
            )
    elif tracer is not None:
        reason = (
            "disabled"
            if not config.use_decider_on_borderline
            else ("no claims" if not all_claims else "all claims Rung 1 high-confidence")
        )
        await tracer.skip_step("3c_borderline_decider", reason)

    # Step 3d: Hydrate verbatim student quotes (+ fallback raw search if empty)
    if tracer is not None:
        await tracer.start_step("3d_quote_hydration", {"claims_to_hydrate": len(all_claims)})

    await _hydrate_source_messages(conn, all_claims, max_quotes_per_claim=2)

    fallback_threads: list[dict[str, Any]] = []
    if not all_claims and (plan.unmatched_entity_mentions or plan.mode != "out_of_scope"):
        vec_str = _fmt_vector(base_query_vector) if base_query_vector else None
        fallback_threads = await _fallback_raw_message_search(
            conn, plan.rewritten_query, vec_str, plan.unmatched_entity_mentions
        )

    if tracer is not None:
        await tracer.end_step(
            "3d_quote_hydration",
            details={
                "claims_hydrated": len(all_claims),
                "quotes_attached": sum(len(c.source_quotes) for c in all_claims),
                "fallback_threads": len(fallback_threads),
            },
        )

    return ExecutionResult(
        subquery_results=list(results),
        fallback_threads=fallback_threads,
        total_claims_kept=len(all_claims),
        decider_checked=decider_checked,
        decider_pruned=decider_pruned,
        elapsed_ms=round((time.monotonic() - t0) * 1000, 2),
    )
