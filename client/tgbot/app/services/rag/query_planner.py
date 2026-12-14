"""
Hybrid Neuro-Symbolic Query Planner:
  1. Adaptive Complexity & Uncertainty Router (Fast Path vs Gemini LLM Planner)
  2. Structured JSON Query Decomposition via Gemini (`llm-proxy`)
  3. Heuristic Fallback Planner (429 / offline safety)
  4. Deterministic Plan Validator & Interactive Clarification Resolver
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from typing import Any

import aiohttp

from .catalog_linker import (
    CatalogEntityItem,
    CatalogIndex,
    CandidateEntityMatch,
    GroundingResult,
)
from .persian_norm import (
    normalize_lookup_key,
    normalize_persian_text,
    normalize_topic_slug,
    significant_tokens,
)
from .planner_schemas import (
    AmbiguousGroup,
    PipelineConfig,
    QueryPlan,
    RecencyMode,
    ResolvedEntityRef,
    SentimentConstraint,
    SubQuerySpec,
    TopicIntent,
    build_planner_response_format,
)

CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)

GREETING_ONLY_RE = re.compile(
    r"^(?:سلام|درود|خسته\s*نباشید|صبح\s*بخیر|شب\s*بخیر|عصر\s*بخیر|مرسی|ممنون|سپاس|تشکر|خداحافظ|بای|تست|test)[\s!؟?.،]*$",
    re.IGNORECASE,
)

DISCOVERY_CUE_RE = re.compile(
    r"(?:کدوم|کدام|کی\s*بهتر|کیو\s*بردار|کی\s*رو\s*بردار|چی\s*بردار|پیشنهاد|معرفی|"
    r"بهترین|بدترین|راحت[\u200c\s]*ترین|سخت[\u200c\s]*ترین|خوباش|خوب[\u200c\s]*هاش|"
    r"چیا\s*ارائه|چه\s*استاد|چه\s*اساتید|چه\s*درسی|کی[\u200c\s]*ها|کیا\b|اساتید\s)",
    re.IGNORECASE,
)

COMPARISON_CUE_RE = re.compile(
    r"(?:\bبین\b|مقایسه|نسبت\s*به|تفاوت|فرقشون|کدومشون|کدامیک|هر\s*دو|هر\s*کدوم|هم\s+.+\s+هم|\bیا\b)",
    re.IGNORECASE,
)

FOLLOWUP_CUE_RE = re.compile(
    r"(?:\bاون\b|\bاونی\b|\bاین\s+(?:استاد|درس|موضوع)\b|\bایشان\b|\bاولی\b|\bدومی\b|\bسومی\b|"
    r"\bقبلی\b|\bهمون\b|\bپس\s|\bحالا\b|امتحانش|نمر[ه|ه‌]ش|نمره\s*اش|اخلاقش|تدریسش|"
    r"منابعش|حضور\s*غیابش|پروژ[ه|ه‌]ش|پروژه\s*اش|استادش|شرایطش|کدومشون)",
    re.IGNORECASE,
)

NEGATION_CUE_RE = re.compile(
    r"(?:نباش(?:ه|د|ند|ن)?|نمی[\u200c\s]*د(?:ه|هد|ند|ن)|نمید(?:ه|هد|ند|ن)|"
    r"ندار(?:ه|د|ند|ن)|نمی[\u200c\s]*گیر(?:ه|د|ند|ن)|نمی[\u200c\s]*کن(?:ه|د|ند|ن)|"
    r"غیر\s*از|غیراز|به\s*جز|بجز|بدون\s|سخت[\u200c\s]*گیر\s*ن|نیست(?:ند|ن)?\b|\bنه\b)",
    re.IGNORECASE,
)

TEMPORAL_CUE_RE = re.compile(
    r"(?:جدیداً|جدیدا|\bجدید\b|امسال|این\s*ترم|ترم\s*(?:پیش|قبل|جدید)|الان|فعلاً|فعلا|"
    r"تغییر\s*کرد|عوض\s*شد|هنوز\s*هم|پارسال|140[0-9]|۱۴۰[۰-۹])",
    re.IGNORECASE,
)

ACADEMIC_ENTITY_CUE_RE = re.compile(
    r"(?:دکتر|استاد|مهندس|درس|آزمایشگاه|\bآز\b|دانشکده|گروه|سامانه|ساختمان|سایت)",
    re.IGNORECASE,
)

POLICY_RULE_CUE_RE = re.compile(
    r"(?:قانون|قوانین|شرایط|مقررات|مهلت|زمان|ساعت|تاریخ|فرآیند|فرایند|چجوری|چطوری|چگونه|پیش[\u200c\s]*نیاز)",
    re.IGNORECASE,
)

DEFAULT_EVAL_TOPICS = (
    "teaching_quality",
    "grading_fairness",
    "exam_difficulty",
    "professor_strictness",
)

TOPIC_KEYWORD_HINTS: dict[str, tuple[str, ...]] = {
    "teaching_quality": ("تدریس", "درس دادن", "توضیح", "مفهومی", "سواد", "کلاس"),
    "exam_difficulty": ("امتحان", "پایان ترم", "میان‌ترم", "میان ترم", "سوالات", "سخت"),
    "grading_fairness": ("نمره", "ارفاق", "پاس", "افتادن", "تصحیح"),
    "professor_strictness": ("سخت‌گیر", "سخت گیر", "گیر میده", "اخلاق", "سختگیری"),
    "attendance_policy": ("حضور", "غیاب", "حذفی", "غیبت"),
    "homework_workload": ("تمرین", "تکلیف", "هوم‌ورک"),
    "project_requirements": ("پروژه", "ارائه", "سمینار"),
    "course_resources": ("جزوه", "کتاب", "منبع", "منابع", "اسلاید", "رفرنس"),
    "ta_support": ("حل تمرین", "تی‌ای", "دستیار"),
    "add_drop_registration": ("حذف", "اضافه", "انتخاب واحد", "ظرفیت"),
    "golestan_system": ("گلستان", "سامانه"),
}


@dataclass(slots=True)
class ComplexityAssessment:
    """Output of the Complexity & Uncertainty Router."""

    use_llm: bool
    triggers: list[str] = field(default_factory=list)
    is_greeting_only: bool = False


def analyze_complexity_signals(
    query: str,
    grounding: GroundingResult,
    conversation_history: list[dict[str, Any]] | None = None,
) -> ComplexityAssessment:
    """Inspect query syntax, grounding confidence, and history to route Fast Path vs Gemini."""
    cleaned = normalize_persian_text(query)
    if not cleaned or GREETING_ONLY_RE.match(cleaned):
        return ComplexityAssessment(use_llm=False, triggers=["greeting_only"], is_greeting_only=True)

    triggers: list[str] = []
    history = conversation_history or []
    word_count = len(cleaned.split())

    if DISCOVERY_CUE_RE.search(cleaned):
        triggers.append("discovery_cue")
    if COMPARISON_CUE_RE.search(cleaned):
        triggers.append("comparison_or_multi_clause")
    if history and (word_count <= 7 or FOLLOWUP_CUE_RE.search(cleaned)):
        triggers.append("followup_or_anaphora")
    elif not history and FOLLOWUP_CUE_RE.search(cleaned) and ("کدومشون" in cleaned or "اولی" in cleaned):
        triggers.append("comparison_reference")
    if NEGATION_CUE_RE.search(cleaned):
        triggers.append("negation_or_exclusion")
    if TEMPORAL_CUE_RE.search(cleaned):
        triggers.append("temporal_constraint")
    if grounding.ambiguous_groups:
        triggers.append("entity_ambiguity")

    # Multiple high-confidence distinct entities of the same type or >= 3 entities overall
    strong_entities = [m for m in grounding.candidate_entities if m.combined_score >= 0.72]
    if len(strong_entities) >= 3:
        triggers.append("multi_entity_3plus")
    elif len(strong_entities) == 2:
        t0, t1 = strong_entities[0].entity.entity_type, strong_entities[1].entity.entity_type
        if t0 == t1:
            triggers.append("multi_entity_same_type")

    # Uncertain match or academic clue word with weak grounding
    top_ent = grounding.candidate_entities[0] if grounding.candidate_entities else None
    if top_ent and 0.48 <= top_ent.combined_score < 0.86 and not top_ent.exact_span_hit:
        triggers.append("uncertain_entity_score")
    if ACADEMIC_ENTITY_CUE_RE.search(cleaned) and (not top_ent or top_ent.combined_score < 0.82):
        triggers.append("academic_cue_low_match")

    if grounding.max_entity_score < 0.45 and grounding.max_topic_score < 0.42:
        triggers.append("low_catalog_signal")

    return ComplexityAssessment(use_llm=bool(triggers), triggers=triggers)


def _infer_keyword_topics(query: str, catalog: CatalogIndex) -> list[TopicIntent]:
    """Deterministically map explicit Persian topic cues onto canonical `ConversationTopic`s."""
    norm_q = normalize_lookup_key(query)
    matched: list[TopicIntent] = []
    seen: set[str] = set()
    for slug, keywords in TOPIC_KEYWORD_HINTS.items():
        if any(kw in norm_q for kw in keywords):
            top = catalog.resolve_topic_ref(topic_id=None, topic_name=slug)
            if top and top.name not in seen:
                seen.add(top.name)
                matched.append(TopicIntent(topic_id=top.id, topic_name=top.name, expand_children=True, weight=1.2))
    return matched


def _infer_recency_mode(query: str) -> RecencyMode:
    if re.search(r"(?:جدیداً|جدیدا|امسال|این\s*ترم|الان|تغییر\s*کرد|عوض\s*شد)", query):
        return "strict_recent"
    if TEMPORAL_CUE_RE.search(query):
        return "prefer_recent"
    return "normal"


def _infer_claim_types(query: str) -> list[str]:
    if POLICY_RULE_CUE_RE.search(query):
        return ["fact", "announcement", "experience", "warning", "recommendation"]
    return ["fact", "experience", "opinion", "recommendation", "warning", "announcement"]


def _build_fast_path_plan(
    query: str,
    grounding: GroundingResult,
    catalog: CatalogIndex,
    config: PipelineConfig,
) -> QueryPlan:
    """Build deterministic `QueryPlan` for straightforward single-entity or pure-topic queries."""
    cleaned = normalize_persian_text(query)
    if GREETING_ONLY_RE.match(cleaned):
        return QueryPlan(
            mode="out_of_scope",
            rewritten_query=cleaned,
            planner_source="fast_path",
            planner_reason="Greeting or non-question message.",
        )

    strong = [m for m in grounding.candidate_entities if m.combined_score >= 0.80]
    topics = _infer_keyword_topics(cleaned, catalog)
    for tm in grounding.candidate_topics[:3]:
        if tm.combined_score >= 0.65 and all(t.topic_name != tm.topic.name for t in topics):
            topics.append(
                TopicIntent(
                    topic_id=tm.topic.id,
                    topic_name=tm.topic.name,
                    expand_children=True,
                    weight=round(max(0.6, tm.combined_score), 2),
                )
            )

    keywords = significant_tokens(cleaned, min_len=2)[:8]
    preferred_types = _infer_claim_types(cleaned)

    if strong:
        selected = strong[:2]
        refs = [
            ResolvedEntityRef(
                entity_id=m.entity.id,
                canonical_name=m.entity.canonical_name,
                entity_type=m.entity.entity_type,
                role="subject",
                match_confidence=round(m.combined_score, 3),
            )
            for m in selected
        ]
        label = " + ".join(r.canonical_name for r in refs)
        return QueryPlan(
            mode="direct_lookup",
            rewritten_query=cleaned,
            sub_queries=[
                SubQuerySpec(
                    sub_query_id="sq_1",
                    label=label,
                    required_entities=refs,
                    topics=topics[:4],
                    preferred_claim_types=preferred_types,
                    exclude_claim_types=["question"],
                    semantic_query=cleaned,
                    lexical_keywords=keywords,
                    recency_mode=_infer_recency_mode(cleaned),
                    quota_claims=config.default_claims_per_subquery,
                )
            ],
            planner_source="fast_path",
            planner_reason=f"Unambiguous direct entity match ({label}).",
        )

    return QueryPlan(
        mode="topic_only",
        rewritten_query=cleaned,
        sub_queries=[
            SubQuerySpec(
                sub_query_id="sq_1",
                label="جستجوی موضوعی",
                topics=topics[:5],
                preferred_claim_types=preferred_types,
                exclude_claim_types=["question"],
                semantic_query=cleaned,
                lexical_keywords=keywords,
                recency_mode=_infer_recency_mode(cleaned),
                quota_claims=max(10, config.default_claims_per_subquery),
            )
        ],
        planner_source="fast_path",
        planner_reason="Clear topic-only query with no entity anchor.",
    )


def _infer_target_type_from_query(query: str, anchor: CatalogEntityItem | None) -> str:
    if re.search(r"(?:کتاب|جزوه|منبع|رفرنس)", query):
        return "other"
    if re.search(r"(?:آزمایشگاه|\bآز\b|سلف|خوابگاه|سایت|ساختمان|سالن)", query):
        return "location"
    if re.search(r"(?:درس|دروس|اختیاری|واحد)", query) and (not anchor or anchor.entity_type != "course"):
        return "course"
    if anchor and anchor.entity_type == "course":
        return "professor"
    if re.search(r"(?:استاد|اساتید|دکتر|کیو|کی رو|کی بهتر|بردارم)", query):
        return "professor"
    return "professor"


def _build_heuristic_plan(
    query: str,
    grounding: GroundingResult,
    catalog: CatalogIndex,
    config: PipelineConfig,
    *,
    reason: str = "Heuristic fallback planner.",
) -> QueryPlan:
    """Deterministic fallback handling discovery, ambiguity, comparisons, and topic queries."""
    cleaned = normalize_persian_text(query)
    if GREETING_ONLY_RE.match(cleaned):
        return QueryPlan(
            mode="out_of_scope",
            rewritten_query=cleaned,
            planner_source="heuristic_fallback",
            planner_reason="Greeting message.",
        )

    if grounding.ambiguous_groups and config.ambiguity_mode == "interactive":
        return QueryPlan(
            mode="clarification_needed",
            rewritten_query=cleaned,
            ambiguous_groups=grounding.ambiguous_groups,
            planner_source="heuristic_fallback",
            planner_reason="Ambiguous entity match requires user clarification.",
        )

    topics = _infer_keyword_topics(cleaned, catalog)
    for tm in grounding.candidate_topics[:4]:
        if tm.combined_score >= 0.55 and all(t.topic_name != tm.topic.name for t in topics):
            topics.append(
                TopicIntent(
                    topic_id=tm.topic.id,
                    topic_name=tm.topic.name,
                    expand_children=True,
                    weight=round(max(0.5, tm.combined_score), 2),
                )
            )

    strong = [m for m in grounding.candidate_entities if m.combined_score >= 0.65]
    recency = _infer_recency_mode(cleaned)
    preferred_types = _infer_claim_types(cleaned)
    keywords = significant_tokens(cleaned, min_len=2)[:8]

    # Discovery mode: e.g. "برای درس ریاضی یک کدوم رو بردارم؟"
    if DISCOVERY_CUE_RE.search(cleaned):
        anchor_match = strong[0] if strong else None
        anchor_item = anchor_match.entity if anchor_match else None
        target_type = _infer_target_type_from_query(cleaned, anchor_item)

        eval_topics = list(topics)
        if target_type == "professor":
            for slug in DEFAULT_EVAL_TOPICS:
                t_obj = catalog.resolve_topic_ref(topic_id=None, topic_name=slug)
                if t_obj and all(t.topic_name != t_obj.name for t in eval_topics):
                    eval_topics.append(TopicIntent(topic_id=t_obj.id, topic_name=t_obj.name, expand_children=True, weight=1.0))

        req = (
            [
                ResolvedEntityRef(
                    entity_id=anchor_item.id,
                    canonical_name=anchor_item.canonical_name,
                    entity_type=anchor_item.entity_type,
                    role="anchor",
                    match_confidence=round(anchor_match.combined_score, 3),
                )
            ]
            if anchor_item and anchor_match
            else []
        )
        label = (
            f"کشف {target_type} برای {anchor_item.canonical_name}"
            if anchor_item
            else f"کشف و مقایسه ({target_type})"
        )
        return QueryPlan(
            mode="entity_discovery",
            rewritten_query=cleaned,
            sub_queries=[
                SubQuerySpec(
                    sub_query_id="sq_1",
                    label=label,
                    required_entities=req,
                    target_entity_type=target_type,
                    topics=eval_topics[:6],
                    preferred_claim_types=["experience", "opinion", "recommendation", "warning", "fact"],
                    exclude_claim_types=["question"],
                    semantic_query=cleaned,
                    lexical_keywords=keywords,
                    recency_mode=recency,
                    quota_claims=config.default_claims_per_subquery,
                )
            ],
            synthesis_instructions="کاندیداهای یافت‌شده را بر اساس نظرات دانشجویان مقایسه و نقاط قوت/ضعف هر کدام را بیان کن.",
            planner_source="heuristic_fallback",
            planner_reason=reason,
        )

    # Multi-entity comparison (e.g., 2+ entities of same type)
    if len(strong) >= 2 and (
        COMPARISON_CUE_RE.search(cleaned)
        or strong[0].entity.entity_type == strong[1].entity.entity_type
    ):
        sub_queries: list[SubQuerySpec] = []
        # If there's 1 course + 2 professors, bind the course to each professor!
        courses = [m for m in strong if m.entity.entity_type == "course"]
        profs = [m for m in strong if m.entity.entity_type == "professor"]
        if len(courses) == 1 and len(profs) >= 2:
            c_ref = ResolvedEntityRef(
                entity_id=courses[0].entity.id,
                canonical_name=courses[0].entity.canonical_name,
                entity_type="course",
                role="anchor",
                match_confidence=round(courses[0].combined_score, 3),
            )
            for idx, pm in enumerate(profs[: config.max_subqueries], 1):
                p_ref = ResolvedEntityRef(
                    entity_id=pm.entity.id,
                    canonical_name=pm.entity.canonical_name,
                    entity_type="professor",
                    role="compared",
                    match_confidence=round(pm.combined_score, 3),
                )
                sub_queries.append(
                    SubQuerySpec(
                        sub_query_id=f"sq_{idx}",
                        label=f"{pm.entity.canonical_name} — {courses[0].entity.canonical_name}",
                        required_entities=[p_ref, c_ref],
                        topics=topics[:5],
                        preferred_claim_types=preferred_types,
                        exclude_claim_types=["question"],
                        semantic_query=f"{pm.entity.canonical_name} برای درس {courses[0].entity.canonical_name}: {cleaned}",
                        lexical_keywords=keywords,
                        recency_mode=recency,
                        quota_claims=6,
                    )
                )
        else:
            for idx, m in enumerate(strong[: config.max_subqueries], 1):
                ref = ResolvedEntityRef(
                    entity_id=m.entity.id,
                    canonical_name=m.entity.canonical_name,
                    entity_type=m.entity.entity_type,
                    role="compared",
                    match_confidence=round(m.combined_score, 3),
                )
                sub_queries.append(
                    SubQuerySpec(
                        sub_query_id=f"sq_{idx}",
                        label=m.entity.canonical_name,
                        required_entities=[ref],
                        topics=topics[:5],
                        preferred_claim_types=preferred_types,
                        exclude_claim_types=["question"],
                        semantic_query=f"{m.entity.canonical_name}: {cleaned}",
                        lexical_keywords=keywords,
                        recency_mode=recency,
                        quota_claims=6,
                    )
                )

        return QueryPlan(
            mode="multi_subquery",
            rewritten_query=cleaned,
            sub_queries=sub_queries,
            synthesis_instructions="هر مورد را جداگانه بررسی و با یکدیگر مقایسه کن.",
            planner_source="heuristic_fallback",
            planner_reason=reason,
        )

    if strong:
        refs = [
            ResolvedEntityRef(
                entity_id=m.entity.id,
                canonical_name=m.entity.canonical_name,
                entity_type=m.entity.entity_type,
                role="subject",
                match_confidence=round(m.combined_score, 3),
            )
            for m in strong[:2]
        ]
        return QueryPlan(
            mode="direct_lookup",
            rewritten_query=cleaned,
            sub_queries=[
                SubQuerySpec(
                    sub_query_id="sq_1",
                    label=" + ".join(r.canonical_name for r in refs),
                    required_entities=refs,
                    topics=topics[:5],
                    preferred_claim_types=preferred_types,
                    exclude_claim_types=["question"],
                    semantic_query=cleaned,
                    lexical_keywords=keywords,
                    recency_mode=recency,
                    quota_claims=config.default_claims_per_subquery,
                )
            ],
            planner_source="heuristic_fallback",
            planner_reason=reason,
        )

    if grounding.max_entity_score < 0.42 and grounding.max_topic_score < 0.35 and ACADEMIC_ENTITY_CUE_RE.search(cleaned):
        return QueryPlan(
            mode="direct_lookup",
            rewritten_query=cleaned,
            unmatched_entity_mentions=keywords[:3],
            sub_queries=[
                SubQuerySpec(
                    sub_query_id="sq_1",
                    label="جستجوی آزاد",
                    topics=topics[:5],
                    preferred_claim_types=preferred_types,
                    exclude_claim_types=["question"],
                    semantic_query=cleaned,
                    lexical_keywords=keywords,
                    recency_mode=recency,
                    quota_claims=config.default_claims_per_subquery,
                )
            ],
            planner_source="heuristic_fallback",
            planner_reason=reason,
        )

    return QueryPlan(
        mode="topic_only",
        rewritten_query=cleaned,
        sub_queries=[
            SubQuerySpec(
                sub_query_id="sq_1",
                label="جستجوی موضوعی",
                topics=topics[:5],
                preferred_claim_types=preferred_types,
                exclude_claim_types=["question"],
                semantic_query=cleaned,
                lexical_keywords=keywords,
                recency_mode=recency,
                quota_claims=max(10, config.default_claims_per_subquery),
            )
        ],
        planner_source="heuristic_fallback",
        planner_reason=reason,
    )


PLANNER_SYSTEM_PROMPT = """You are the Query Planner for QUT Semantic QA (Qom University of Technology / دانشگاه صنعتی قم student Telegram knowledge-graph RAG).

Your job is to convert the user's informal Persian question (plus optional recent conversation turns) into a **precise, structured `QueryPlan` JSON** grounded strictly in the provided `candidate_entities` and `topic_taxonomy` from PostgreSQL.

## Input Object
You receive JSON with:
- `current_date`: Today's ISO date (for resolving relative time words like "امسال", "ترم پیش", "جدیداً").
- `user_query`: The user's latest message.
- `recent_conversation`: Optional recent turns (`role`, `text`, `resolved_entities`) for coreference resolution.
- `candidate_entities`: Pre-matched PostgreSQL `ConversationEntity` rows (`id`, `canonical_name`, `entity_type`, `description`, `claim_count`, `match_score`).
- `pre_detected_ambiguities`: Candidate homonym clusters already flagged by lexical matching.
- `topic_taxonomy`: Canonical PostgreSQL `ConversationTopic` slugs (`id`, `name`, `description`, `parent_id`).
- `ambiguity_mode`: `"interactive"` (prefer `clarification_needed` when user must pick) or `"partition"`.

## Critical Planning Rules

1. **Ground Strictly to Catalog IDs (NEVER invent IDs):**
   - Only set `entity_id` to an `id` from `candidate_entities` (or `recent_conversation` resolved entities).
   - Only set `topic_id` and `topic_name` to slugs from `topic_taxonomy`.
   - If the user explicitly names a professor/course/system that does NOT exist in `candidate_entities` (e.g. a brand new professor), put its name in `unmatched_entity_mentions` and do NOT force a wrong catalog entity!

2. **Choose the Exact `mode`:**
   - `"direct_lookup"`: Query asks about 1 specific entity (e.g., a professor) or 1 bound entity pair (e.g., a specific professor teaching a specific course), optionally filtered by topics.
   - `"topic_only"`: Query has 0 concrete entity anchors (e.g., general policies, cafeteria food, dormitory rules, emergency drop rules, registration dates).
   - `"entity_discovery"`: Query names an anchor entity (or topic) and asks to discover/recommend/compare **unknown entities** of a `target_entity_type`.
     - **CRITICAL PATTERN** — e.g. `"برای درس ریاضی یک کدوم رو بردارم؟"` or `"بهترین استاد مدار کیه؟"`:
       - `required_entities`: `[ریاضی یک (role="anchor")]`
       - `target_entity_type`: `"professor"`
       - `topics`: infer implicit evaluation topics (`teaching_quality`, `grading_fairness`, `exam_difficulty`, `professor_strictness`)
       - `preferred_claim_types`: `["experience", "opinion", "recommendation", "warning", "fact"]`
   - `"multi_subquery"`: Query asks about **multiple entities, multiple pairs, or explicit head-to-head comparisons** (e.g. *"ریاضی ۱ با رضایی و فیزیک ۱ با احمدی چطوره؟"* or *"بین دکتر فیروزی و دکتر کریمی برای مدار منطقی کدوم بهتره؟"*).
     - **ALWAYS decompose into separate `SubQuerySpec`s (`sq_1`, `sq_2`, ...)** with `required_entities` strictly bound per pair so neither entity starves or pollutes the other!
   - `"multi_hop_discovery"`: Query needs graph traversal across relationships + attribute/sentiment filters (e.g. *"استادهای دانشکده برق که پروژه سنگین نمیدن و خوب درس میدن کیا هستن؟"*).
     - Set `required_entities` to the anchor (`دانشکده برق`), `target_entity_type="professor"`, `topics=["teaching_quality", "project_requirements", "homework_workload"]`, and `sentiment_constraints=[{"topic_name": "project_requirements", "desired_sentiment": "not_negative"}]`.
   - `"clarification_needed"`: When `ambiguity_mode == "interactive"` AND a user mention (e.g. *"دکتر محمدی"* or *"ریاضی"*) plausibly matches 2+ distinct entities of the same `entity_type` in `candidate_entities` without a distinguishing first name/number in the query OR `recent_conversation`. Populate `ambiguous_groups` with those candidates and leave `sub_queries` empty (or put candidate context).
   - `"out_of_scope"`: Pure greetings/thanks or questions completely unrelated to QUT university/students/courses/campus life.

3. **Resolve Multi-Turn Follow-ups (`is_followup`):**
   - If `user_query` uses pronouns/ellipsis (*"امتحانش سخته؟"*, *"اولی بهتره یا دومی؟"*, *"پس حضورغیابش چی؟"*), resolve them using `recent_conversation` into a fully explicit `rewritten_query` and bind the concrete `entity_id`s.

4. **Negations, Exclusions & Temporal Filters:**
   - Exclusions (*"غیر از دکتر X"*, *"به جز..."*): put excluded entities into `excluded_entities` (`role="excluded"`).
   - Negative attribute filters (*"پروژه سنگین نده"*, *"سخت‌گیر نباشه"*): add `sentiment_constraints` with `desired_sentiment="not_negative"` on the matching topic.
   - Temporal cues (*"جدیداً"*, *"امسال"*, *"ترم پیش"*): set `recency_mode` to `"strict_recent"` or `"prefer_recent"` and optionally `date_after_iso` (YYYY-MM-DD).

5. **Claim Types & Declarative `semantic_query`:**
   - For factual rules/procedures/deadlines: `preferred_claim_types = ["fact", "announcement", "warning", "experience"]`.
   - For professor/course reviews: `preferred_claim_types = ["experience", "opinion", "recommendation", "warning", "fact"]`.
   - Always put `"question"` in `exclude_claim_types` unless the user literally asks what questions students ask.
   - Write each `sub_queries[i].semantic_query` as a clean declarative Persian phrase describing the target information (matching how extracted claims are phrased), NOT a raw question word like *"کدوم رو بردارم؟"*.

## Worked Examples (Abbreviated)

### Example 1: Anchor + Implicit Target Discovery
Query: `"برای درس ریاضی یک کدوم رو بردارم؟"`
Candidate entities include `{id: 14, canonical_name: "ریاضی یک", entity_type: "course"}`.
Output:
- `mode`: `"entity_discovery"`
- `sub_queries`: `[{sub_query_id: "sq_1", label: "انتخاب استاد برای ریاضی یک", required_entities: [{entity_id: 14, canonical_name: "ریاضی یک", entity_type: "course", role: "anchor", match_confidence: 0.99}], target_entity_type: "professor", topics: [teaching_quality, grading_fairness, exam_difficulty, professor_strictness], semantic_query: "تجربه و پیشنهاد دانشجویان درباره کیفیت تدریس، نمره‌دهی و سختی امتحان اساتید درس ریاضی یک", ...}]`

### Example 2: Multi-Entity Paired Comparison
Query: `"اگه ریاضی ۱ رو با رضایی بردارم و فیزیک ۱ رو با احمدی، امتحان و حضورغیابشون چطوره؟"`
Output:
- `mode`: `"multi_subquery"`
- `sub_queries`:
  - `sq_1`: `required_entities=[ریاضی یک, استاد رضایی]`, `topics=[exam_difficulty, attendance_policy]`, `semantic_query="سختی امتحان و سیاست حضور و غیاب استاد رضایی در درس ریاضی یک"`
  - `sq_2`: `required_entities=[فیزیک یک, استاد احمدی]`, `topics=[exam_difficulty, attendance_policy]`, `semantic_query="سختی امتحان و سیاست حضور و غیاب استاد احمدی در درس فیزیک یک"`

Return ONLY valid JSON matching the schema."""


def _strip_and_parse_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    m = CODE_FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError("Planner output JSON is not an object")
    return parsed


def _build_llm_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        key = api_key.strip()
        headers["Authorization"] = key if key.startswith("Bearer ") else f"Bearer {key}"
        headers["X-API-Key"] = key.removeprefix("Bearer ").strip()
    return headers


def _serialize_planner_input(
    query: str,
    grounding: GroundingResult,
    catalog: CatalogIndex,
    config: PipelineConfig,
    conversation_history: list[dict[str, Any]] | None,
) -> str:
    topics_pool = (
        catalog.topics
        if len(catalog.topics) <= 120
        else [m.topic for m in grounding.candidate_topics[:60]]
    )
    payload = {
        "current_date": time.strftime("%Y-%m-%d"),
        "ambiguity_mode": config.ambiguity_mode,
        "user_query": query,
        "recent_conversation": (conversation_history or [])[-6:],
        "candidate_entities": [
            {
                "id": m.entity.id,
                "canonical_name": m.entity.canonical_name,
                "entity_type": m.entity.entity_type,
                "description": (m.entity.description or "")[:160],
                "claim_count": m.entity.claim_count,
                "match_score": m.combined_score,
            }
            for m in grounding.candidate_entities
        ],
        "pre_detected_ambiguities": [
            {
                "mention": g.mention,
                "candidates": [c.model_dump() for c in g.candidates],
            }
            for g in grounding.ambiguous_groups
        ],
        "topic_taxonomy": [
            {
                "id": t.id,
                "name": t.name,
                "description": (t.description or "")[:140],
                "parent_id": t.parent_id,
            }
            for t in topics_pool
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


async def _call_llm_planner(
    session: aiohttp.ClientSession,
    query: str,
    grounding: GroundingResult,
    catalog: CatalogIndex,
    config: PipelineConfig,
    conversation_history: list[dict[str, Any]] | None,
) -> QueryPlan:
    user_content = _serialize_planner_input(
        query, grounding, catalog, config, conversation_history
    )
    url = config.planner_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if url.endswith("/v1"):
            url = f"{url}/chat/completions"
        elif url.endswith("/openai"):
            url = f"{url}/v1/chat/completions"
        else:
            url = f"{url}/v1/chat/completions"

    headers = _build_llm_headers(config.planner_api_key)
    base_payload: dict[str, Any] = {
        "model": config.planner_model,
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": 2048,
        "response_format": build_planner_response_format(),
    }

    timeout = aiohttp.ClientTimeout(total=config.planner_timeout_sec)
    last_err: Exception | None = None

    for attempt_mode in ("json_schema", "json_object"):
        payload = dict(base_payload)
        if attempt_mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        try:
            async with session.post(url, json=payload, headers=headers, timeout=timeout) as resp:
                text = await resp.text()
                if resp.status == 200:
                    resp_json = json.loads(text)
                    choices = resp_json.get("choices") or []
                    msg = choices[0].get("message") if choices else {}
                    content = msg.get("content") if isinstance(msg, dict) else None
                    if not content:
                        raise ValueError("Empty content from planner LLM")
                    parsed = content if isinstance(content, dict) else _strip_and_parse_json(str(content))
                    parsed["planner_source"] = "llm_planner"
                    return QueryPlan.model_validate(parsed)

                if resp.status == 400 and attempt_mode == "json_schema":
                    last_err = RuntimeError(f"HTTP 400 (json_schema rejected): {text[:250]}")
                    continue
                raise RuntimeError(f"Planner HTTP {resp.status}: {text[:300]}")
        except Exception as exc:
            last_err = exc
            if attempt_mode == "json_schema" and "400" in str(exc):
                continue
            break

    assert last_err is not None
    raise last_err


def _partition_ambiguous_group(
    plan: QueryPlan,
    group: AmbiguousGroup,
    catalog: CatalogIndex,
    config: PipelineConfig,
) -> QueryPlan:
    """Convert an ambiguous group into separate partitioned sub-queries (for non-interactive mode)."""
    sub_queries: list[SubQuerySpec] = []
    base_topics = plan.sub_queries[0].topics if plan.sub_queries else []
    base_kw = plan.sub_queries[0].lexical_keywords if plan.sub_queries else significant_tokens(plan.rewritten_query)[:6]
    for idx, cand in enumerate(group.candidates[: config.max_subqueries], 1):
        resolved = catalog.resolve_entity_ref(
            entity_id=cand.entity_id,
            canonical_name=cand.canonical_name,
            entity_type=cand.entity_type,
        )
        if not resolved:
            continue
        sub_queries.append(
            SubQuerySpec(
                sub_query_id=f"sq_{idx}",
                label=f"{resolved.canonical_name} ({resolved.entity_type or 'مورد'})",
                required_entities=[
                    ResolvedEntityRef(
                        entity_id=resolved.id,
                        canonical_name=resolved.canonical_name,
                        entity_type=resolved.entity_type,
                        role="compared",
                        match_confidence=cand.match_confidence,
                    )
                ],
                topics=base_topics,
                semantic_query=f"{resolved.canonical_name}: {plan.rewritten_query}",
                lexical_keywords=base_kw,
                quota_claims=6,
            )
        )
    if sub_queries:
        plan.mode = "multi_subquery"
        plan.sub_queries = sub_queries
        plan.ambiguous_groups = []
        plan.synthesis_instructions = (
            plan.synthesis_instructions
            or "هر یک از موارد هم‌نام را در بخش جداگانه معرفی و جمع‌بندی کن."
        )
    return plan


def validate_and_normalize_plan(
    plan: QueryPlan,
    catalog: CatalogIndex,
    grounding: GroundingResult,
    config: PipelineConfig,
    *,
    selected_entity_ids: list[int] | None = None,
) -> QueryPlan:
    """
    Deterministically validate LLM-generated IDs/slugs against `CatalogIndex`, enforce
    safety bounds, and apply interactive/partition ambiguity rules.
    """
    unmatched = list(plan.unmatched_entity_mentions)
    seen_unmatched = {normalize_lookup_key(u) for u in unmatched}

    def _ground_ref_list(refs: list[ResolvedEntityRef]) -> list[ResolvedEntityRef]:
        out: list[ResolvedEntityRef] = []
        seen_ids: set[int] = set()
        for ref in refs:
            item = catalog.resolve_entity_ref(
                entity_id=ref.entity_id,
                canonical_name=ref.canonical_name,
                entity_type=ref.entity_type,
            )
            if item is None:
                nk = normalize_lookup_key(ref.canonical_name)
                if nk and nk not in seen_unmatched:
                    seen_unmatched.add(nk)
                    unmatched.append(ref.canonical_name)
                continue
            if item.id in seen_ids:
                continue
            seen_ids.add(item.id)
            out.append(
                ResolvedEntityRef(
                    entity_id=item.id,
                    canonical_name=item.canonical_name,
                    entity_type=item.entity_type,
                    role=ref.role,
                    match_confidence=ref.match_confidence,
                )
            )
        return out

    validated_subqueries: list[SubQuerySpec] = []
    for idx, sq in enumerate(plan.sub_queries[: config.max_subqueries], 1):
        req = _ground_ref_list(sq.required_entities)
        opt = _ground_ref_list(sq.optional_entities)
        exc = _ground_ref_list(sq.excluded_entities)
        exc_ids = {e.entity_id for e in exc if e.entity_id is not None}
        req = [e for e in req if e.entity_id not in exc_ids]
        opt = [e for e in opt if e.entity_id not in exc_ids]

        grounded_topics: list[TopicIntent] = []
        seen_tids: set[int] = set()
        for t in sq.topics:
            t_item = catalog.resolve_topic_ref(topic_id=t.topic_id, topic_name=t.topic_name)
            if t_item is None or t_item.id in seen_tids:
                continue
            seen_tids.add(t_item.id)
            grounded_topics.append(
                TopicIntent(
                    topic_id=t_item.id,
                    topic_name=t_item.name,
                    expand_children=t.expand_children,
                    weight=t.weight,
                )
            )

        # Ensure discovery queries targeting professors always carry core evaluation topics
        if plan.mode in ("entity_discovery", "multi_hop_discovery") and sq.target_entity_type == "professor" and not grounded_topics:
            for slug in DEFAULT_EVAL_TOPICS:
                t_item = catalog.resolve_topic_ref(topic_id=None, topic_name=slug)
                if t_item and t_item.id not in seen_tids:
                    seen_tids.add(t_item.id)
                    grounded_topics.append(
                        TopicIntent(topic_id=t_item.id, topic_name=t_item.name, expand_children=True, weight=1.0)
                    )

        sq_id = sq.sub_query_id or f"sq_{idx}"
        validated_subqueries.append(
            SubQuerySpec(
                sub_query_id=sq_id,
                label=sq.label,
                required_entities=req,
                optional_entities=opt,
                excluded_entities=exc,
                target_entity_type=(sq.target_entity_type or "").strip().lower() or None,
                topics=grounded_topics,
                sentiment_constraints=sq.sentiment_constraints,
                preferred_claim_types=sq.preferred_claim_types or ["fact", "experience", "opinion", "recommendation", "warning", "announcement"],
                exclude_claim_types=sq.exclude_claim_types if sq.exclude_claim_types is not None else ["question"],
                semantic_query=sq.semantic_query or plan.rewritten_query,
                lexical_keywords=sq.lexical_keywords or significant_tokens(sq.semantic_query)[:8],
                recency_mode=sq.recency_mode,
                date_after_iso=sq.date_after_iso,
                quota_claims=max(2, min(20, int(sq.quota_claims))),
            )
        )

    validated_groups: list[AmbiguousGroup] = []
    for grp in plan.ambiguous_groups:
        cands = _ground_ref_list(grp.candidates)
        if len(cands) >= 2:
            validated_groups.append(AmbiguousGroup(mention=grp.mention, candidates=cands[:6]))

    plan.sub_queries = validated_subqueries
    plan.ambiguous_groups = validated_groups
    plan.unmatched_entity_mentions = unmatched

    # If user explicitly supplied selected entity IDs (interactive resolution), bypass clarification
    if selected_entity_ids:
        return apply_clarification_selection(plan, 0, selected_entity_ids, catalog, config)

    # Interactive ambiguity promotion guard: if grounding caught an unresolved ambiguity
    # and the plan didn't already disambiguate to one specific candidate via history/context
    if (
        not plan.is_followup
        and plan.mode not in ("out_of_scope", "clarification_needed")
        and grounding.ambiguous_groups
        and not validated_groups
    ):
        planned_ids = {
            r.entity_id
            for sq in plan.sub_queries
            for r in sq.required_entities
            if r.entity_id is not None
        }
        # Only promote if the plan ended up picking one of the ambiguous candidates without
        # a distinguishing token or if no required entity was bound
        for g in grounding.ambiguous_groups:
            g_ids = {c.entity_id for c in g.candidates if c.entity_id is not None}
            if not planned_ids or len(planned_ids & g_ids) >= 2:
                plan.ambiguous_groups = grounding.ambiguous_groups
                break

    if plan.ambiguous_groups:
        if config.ambiguity_mode == "interactive":
            plan.mode = "clarification_needed"
        else:
            plan = _partition_ambiguous_group(plan, plan.ambiguous_groups[0], catalog, config)

    if plan.mode not in ("out_of_scope", "clarification_needed") and not plan.sub_queries:
        # Guarantee at least one executable sub-query if planner omitted it
        plan.sub_queries = [
            SubQuerySpec(
                sub_query_id="sq_1",
                label="جستجوی اصلی",
                semantic_query=plan.rewritten_query,
                lexical_keywords=significant_tokens(plan.rewritten_query)[:8],
                quota_claims=config.default_claims_per_subquery,
            )
        ]

    return plan


def apply_clarification_selection(
    plan: QueryPlan,
    group_index: int,
    selected_entity_ids: list[int],
    catalog: CatalogIndex,
    config: PipelineConfig,
) -> QueryPlan:
    """
    Apply user's interactive disambiguation selection (1 specific entity or all candidates)
    into `plan`, advancing to the next ambiguous group or finalizing `mode` for execution.
    """
    updated = plan.model_copy(deep=True)
    updated.planner_source = "user_resolved"

    chosen_refs: list[ResolvedEntityRef] = []
    for eid in selected_entity_ids:
        item = catalog.entities_by_id.get(int(eid))
        if item:
            chosen_refs.append(
                ResolvedEntityRef(
                    entity_id=item.id,
                    canonical_name=item.canonical_name,
                    entity_type=item.entity_type,
                    role="subject",
                    match_confidence=1.0,
                )
            )

    if not chosen_refs and 0 <= group_index < len(updated.ambiguous_groups):
        chosen_refs = list(updated.ambiguous_groups[group_index].candidates[: config.max_subqueries])

    popped_ids: set[int] = set()
    if 0 <= group_index < len(updated.ambiguous_groups):
        popped = updated.ambiguous_groups.pop(group_index)
        popped_ids = {c.entity_id for c in popped.candidates if c.entity_id is not None}

    remaining_ambig_ids = {
        c.entity_id
        for g in updated.ambiguous_groups
        for c in g.candidates
        if c.entity_id is not None
    }

    # Preserve already-bound non-ambiguous entities across sequential group resolutions
    base_topics = updated.sub_queries[0].topics if updated.sub_queries else _infer_keyword_topics(updated.rewritten_query, catalog)
    base_kw = significant_tokens(updated.rewritten_query)[:8]
    recency = updated.sub_queries[0].recency_mode if updated.sub_queries else _infer_recency_mode(updated.rewritten_query)
    pref_types = updated.sub_queries[0].preferred_claim_types if updated.sub_queries else _infer_claim_types(updated.rewritten_query)
    existing_anchor_refs = (
        [
            r
            for r in updated.sub_queries[0].required_entities
            if r.entity_id not in popped_ids
            and r.entity_id not in remaining_ambig_ids
            and r.entity_id not in {c.entity_id for c in chosen_refs}
        ]
        if updated.sub_queries
        else []
    )
    target_type = updated.sub_queries[0].target_entity_type if updated.sub_queries else None

    if len(chosen_refs) == 1:
        chosen = chosen_refs[0]
        if len(updated.sub_queries) > 1:
            # Attach the newly resolved singleton onto each existing partitioned sub-query
            for sq in updated.sub_queries:
                sq_ids = {r.entity_id for r in sq.required_entities}
                if chosen.entity_id not in sq_ids:
                    sq.required_entities.append(chosen)
                    sq.label = f"{sq.label} + {chosen.canonical_name}"
                    sq.semantic_query = f"{chosen.canonical_name}: {sq.semantic_query}"
            next_mode = "multi_subquery"
        else:
            is_discovery = bool(target_type) or (
                chosen.entity_type == "course" and bool(DISCOVERY_CUE_RE.search(updated.rewritten_query))
            )
            if is_discovery:
                chosen.role = "anchor"
                inferred_target = target_type or "professor"
                if not base_topics and inferred_target == "professor":
                    for slug in DEFAULT_EVAL_TOPICS:
                        t_item = catalog.resolve_topic_ref(topic_id=None, topic_name=slug)
                        if t_item:
                            base_topics.append(TopicIntent(topic_id=t_item.id, topic_name=t_item.name, expand_children=True, weight=1.0))
                updated.sub_queries = [
                    SubQuerySpec(
                        sub_query_id="sq_1",
                        label=f"کشف {inferred_target} برای {chosen.canonical_name}",
                        required_entities=[chosen, *existing_anchor_refs],
                        target_entity_type=inferred_target,
                        topics=base_topics,
                        preferred_claim_types=["experience", "opinion", "recommendation", "warning", "fact"],
                        exclude_claim_types=["question"],
                        semantic_query=f"{chosen.canonical_name}: {updated.rewritten_query}",
                        lexical_keywords=base_kw,
                        recency_mode=recency,
                        quota_claims=config.default_claims_per_subquery,
                    )
                ]
                next_mode = "entity_discovery"
            else:
                updated.sub_queries = [
                    SubQuerySpec(
                        sub_query_id="sq_1",
                        label=" + ".join([chosen.canonical_name, *(a.canonical_name for a in existing_anchor_refs)]),
                        required_entities=[chosen, *existing_anchor_refs],
                        topics=base_topics,
                        preferred_claim_types=pref_types,
                        exclude_claim_types=["question"],
                        semantic_query=f"{chosen.canonical_name}: {updated.rewritten_query}",
                        lexical_keywords=base_kw,
                        recency_mode=recency,
                        quota_claims=config.default_claims_per_subquery,
                    )
                ]
                next_mode = "direct_lookup"
    else:
        updated.sub_queries = [
            SubQuerySpec(
                sub_query_id=f"sq_{idx}",
                label=" + ".join([ref.canonical_name, *(a.canonical_name for a in existing_anchor_refs)]),
                required_entities=[ref, *existing_anchor_refs],
                topics=base_topics,
                preferred_claim_types=pref_types,
                exclude_claim_types=["question"],
                semantic_query=f"{ref.canonical_name}: {updated.rewritten_query}",
                lexical_keywords=base_kw,
                recency_mode=recency,
                quota_claims=6,
            )
            for idx, ref in enumerate(chosen_refs[: config.max_subqueries], 1)
        ]
        next_mode = "multi_subquery"

    if updated.ambiguous_groups and config.ambiguity_mode == "interactive":
        updated.mode = "clarification_needed"
    else:
        updated.mode = next_mode
    return updated


async def build_query_plan(
    session: aiohttp.ClientSession,
    query: str,
    grounding: GroundingResult,
    catalog: CatalogIndex,
    config: PipelineConfig,
    *,
    conversation_history: list[dict[str, Any]] | None = None,
    selected_entity_ids: list[int] | None = None,
) -> tuple[QueryPlan, dict[str, Any]]:
    """
    Build, validate, and return `(QueryPlan, planner_diagnostics)`.
    Routes simple unambiguous queries via Fast Path (~20ms) and complex/uncertain
    queries through Gemini (`llm-proxy`) with deterministic fallback on errors.
    """
    t0 = time.monotonic()
    assessment = analyze_complexity_signals(query, grounding, conversation_history)

    if config.planner_mode == "deterministic_only":
        plan = _build_heuristic_plan(
            query, grounding, catalog, config, reason="planner_mode=deterministic_only"
        )
        validated = validate_and_normalize_plan(
            plan, catalog, grounding, config, selected_entity_ids=selected_entity_ids
        )
        return validated, {
            "triggers": assessment.triggers,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
            "llm_called": False,
        }

    if config.planner_mode == "adaptive" and not assessment.use_llm:
        plan = _build_fast_path_plan(query, grounding, catalog, config)
        validated = validate_and_normalize_plan(
            plan, catalog, grounding, config, selected_entity_ids=selected_entity_ids
        )
        return validated, {
            "triggers": assessment.triggers,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
            "llm_called": False,
        }

    # Complex / uncertain / always_llm path -> call Gemini Query Planner
    llm_error: str | None = None
    try:
        raw_plan = await _call_llm_planner(
            session, query, grounding, catalog, config, conversation_history
        )
        validated = validate_and_normalize_plan(
            raw_plan, catalog, grounding, config, selected_entity_ids=selected_entity_ids
        )
        return validated, {
            "triggers": assessment.triggers,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
            "llm_called": True,
            "planner_model": config.planner_model,
        }
    except Exception as exc:
        llm_error = str(exc)

    # Graceful heuristic fallback if Gemini / llm-proxy hits 429 or times out
    fallback = _build_heuristic_plan(
        query,
        grounding,
        catalog,
        config,
        reason=f"LLM planner failed ({llm_error}); degraded cleanly to heuristic planner.",
    )
    validated = validate_and_normalize_plan(
        fallback, catalog, grounding, config, selected_entity_ids=selected_entity_ids
    )
    return validated, {
        "triggers": assessment.triggers,
        "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
        "llm_called": True,
        "llm_error": llm_error,
        "planner_model": config.planner_model,
    }
