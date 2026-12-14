"""
Strict Pydantic data contracts, JSON Schema, and configuration for the
Hybrid Neuro-Symbolic Query Planner and Claim-Graph Execution Engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .persian_norm import normalize_persian_text, normalize_topic_slug

QueryMode = Literal[
    "direct_lookup",
    "topic_only",
    "entity_discovery",
    "multi_subquery",
    "multi_hop_discovery",
    "clarification_needed",
    "out_of_scope",
]

RecencyMode = Literal["normal", "prefer_recent", "strict_recent", "historical"]

PlannerSource = Literal["fast_path", "llm_planner", "heuristic_fallback", "user_resolved"]

PlannerMode = Literal["adaptive", "always_llm", "deterministic_only"]

AmbiguityMode = Literal["interactive", "partition"]

EntityRole = Literal["anchor", "subject", "compared", "excluded"]

ClaimType = Literal[
    "fact",
    "opinion",
    "experience",
    "recommendation",
    "warning",
    "question",
    "rumor",
    "announcement",
    "other",
]

DesiredSentiment = Literal["positive", "negative", "neutral", "mixed", "not_negative"]


@dataclass(slots=True)
class PipelineConfig:
    """Dependency-injected runtime configuration shared across tgbot and backend."""

    diba_embed_url: str = "http://diba-embed:8080/v1/embeddings"
    diba_embed_api_key: str | None = None

    planner_url: str = "http://llm-proxy:8000/v1/chat/completions"
    planner_model: str = "gemini-2.5-flash"
    planner_api_key: str | None = None
    planner_mode: PlannerMode = "adaptive"
    planner_timeout_sec: float = 25.0

    decider_url: str = "http://llm-proxy:8000/v1/systemone"
    decider_model: str | None = "general"
    decider_api_key: str | None = None
    use_decider_on_borderline: bool = True

    chat_url: str = "http://llm-proxy:8000/v1/chat/completions"
    chat_model: str = "general"
    chat_api_key: str | None = None

    ambiguity_mode: AmbiguityMode = "interactive"
    catalog_refresh_ttl_sec: int = 1800
    max_subqueries: int = 6
    default_claims_per_subquery: int = 8
    max_discovery_candidates: int = 8
    claims_per_discovery_candidate: int = 4
    db_connection_name: str = "ai_data"


class ResolvedEntityRef(BaseModel):
    """Reference to a grounded entity from `conversationentity`."""

    entity_id: int | None = None
    canonical_name: str = Field(..., min_length=1, max_length=512)
    entity_type: str | None = Field(default=None, max_length=128)
    role: EntityRole = "subject"
    match_confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @field_validator("canonical_name")
    @classmethod
    def _clean_name(cls, v: str) -> str:
        return normalize_persian_text(v)[:512] or v.strip()[:512]


class TopicIntent(BaseModel):
    """Target topic slug with optional hierarchical tree expansion."""

    topic_id: int | None = None
    topic_name: str = Field(..., min_length=1, max_length=512)
    expand_children: bool = True
    weight: float = Field(default=1.0, ge=0.0, le=2.0)

    @field_validator("topic_name")
    @classmethod
    def _clean_slug(cls, v: str) -> str:
        slug = normalize_topic_slug(v)
        return slug or v.strip()[:512]


class SentimentConstraint(BaseModel):
    """Constraint filtering or ranking candidates by sentiment on a topic."""

    topic_name: str | None = None
    desired_sentiment: DesiredSentiment = "positive"

    @field_validator("topic_name")
    @classmethod
    def _clean_topic(cls, v: str | None) -> str | None:
        if v is None:
            return None
        slug = normalize_topic_slug(v)
        return slug or None


class SubQuerySpec(BaseModel):
    """Atomic retrieval sub-query executed independently with a protected quota."""

    sub_query_id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=256)
    required_entities: list[ResolvedEntityRef] = Field(default_factory=list)
    optional_entities: list[ResolvedEntityRef] = Field(default_factory=list)
    excluded_entities: list[ResolvedEntityRef] = Field(default_factory=list)
    target_entity_type: str | None = Field(default=None, max_length=128)
    topics: list[TopicIntent] = Field(default_factory=list)
    sentiment_constraints: list[SentimentConstraint] = Field(default_factory=list)
    preferred_claim_types: list[ClaimType] = Field(
        default_factory=lambda: ["fact", "experience", "opinion", "recommendation", "warning", "announcement"]
    )
    exclude_claim_types: list[ClaimType] = Field(default_factory=lambda: ["question"])
    semantic_query: str = Field(..., min_length=1, max_length=1000)
    lexical_keywords: list[str] = Field(default_factory=list)
    recency_mode: RecencyMode = "normal"
    date_after_iso: str | None = None
    quota_claims: int = Field(default=8, ge=2, le=20)


class AmbiguousGroup(BaseModel):
    """Set of competing catalog entities sharing an ambiguous mention in the query."""

    mention: str = Field(..., min_length=1, max_length=256)
    candidates: list[ResolvedEntityRef] = Field(default_factory=list)


class QueryPlan(BaseModel):
    """Complete execution plan produced by the Query Planner."""

    mode: QueryMode
    rewritten_query: str = Field(..., min_length=1, max_length=1200)
    is_followup: bool = False
    sub_queries: list[SubQuerySpec] = Field(default_factory=list)
    ambiguous_groups: list[AmbiguousGroup] = Field(default_factory=list)
    unmatched_entity_mentions: list[str] = Field(default_factory=list)
    synthesis_instructions: str = ""
    planner_source: PlannerSource = "llm_planner"
    planner_reason: str = ""


# Flat OpenAI-strict JSON Schema (no $defs/$ref) for maximum compatibility with
# Gemini via llm-proxy, OpenAI, and OpenAI-compatible servers.
_ENTITY_REF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["entity_id", "canonical_name", "entity_type", "role", "match_confidence"],
    "properties": {
        "entity_id": {"type": ["integer", "null"]},
        "canonical_name": {"type": "string"},
        "entity_type": {"type": ["string", "null"]},
        "role": {"type": "string", "enum": ["anchor", "subject", "compared", "excluded"]},
        "match_confidence": {"type": "number"},
    },
}

PLANNER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "mode",
        "rewritten_query",
        "is_followup",
        "sub_queries",
        "ambiguous_groups",
        "unmatched_entity_mentions",
        "synthesis_instructions",
        "planner_reason",
    ],
    "properties": {
        "mode": {
            "type": "string",
            "enum": [
                "direct_lookup",
                "topic_only",
                "entity_discovery",
                "multi_subquery",
                "multi_hop_discovery",
                "clarification_needed",
                "out_of_scope",
            ],
        },
        "rewritten_query": {"type": "string"},
        "is_followup": {"type": "boolean"},
        "sub_queries": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "sub_query_id",
                    "label",
                    "required_entities",
                    "optional_entities",
                    "excluded_entities",
                    "target_entity_type",
                    "topics",
                    "sentiment_constraints",
                    "preferred_claim_types",
                    "exclude_claim_types",
                    "semantic_query",
                    "lexical_keywords",
                    "recency_mode",
                    "date_after_iso",
                    "quota_claims",
                ],
                "properties": {
                    "sub_query_id": {"type": "string"},
                    "label": {"type": "string"},
                    "required_entities": {"type": "array", "items": _ENTITY_REF_SCHEMA},
                    "optional_entities": {"type": "array", "items": _ENTITY_REF_SCHEMA},
                    "excluded_entities": {"type": "array", "items": _ENTITY_REF_SCHEMA},
                    "target_entity_type": {"type": ["string", "null"]},
                    "topics": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["topic_id", "topic_name", "expand_children", "weight"],
                            "properties": {
                                "topic_id": {"type": ["integer", "null"]},
                                "topic_name": {"type": "string"},
                                "expand_children": {"type": "boolean"},
                                "weight": {"type": "number"},
                            },
                        },
                    },
                    "sentiment_constraints": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["topic_name", "desired_sentiment"],
                            "properties": {
                                "topic_name": {"type": ["string", "null"]},
                                "desired_sentiment": {
                                    "type": "string",
                                    "enum": ["positive", "negative", "neutral", "mixed", "not_negative"],
                                },
                            },
                        },
                    },
                    "preferred_claim_types": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "fact", "opinion", "experience", "recommendation",
                                "warning", "question", "rumor", "announcement", "other",
                            ],
                        },
                    },
                    "exclude_claim_types": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "fact", "opinion", "experience", "recommendation",
                                "warning", "question", "rumor", "announcement", "other",
                            ],
                        },
                    },
                    "semantic_query": {"type": "string"},
                    "lexical_keywords": {"type": "array", "items": {"type": "string"}},
                    "recency_mode": {
                        "type": "string",
                        "enum": ["normal", "prefer_recent", "strict_recent", "historical"],
                    },
                    "date_after_iso": {"type": ["string", "null"]},
                    "quota_claims": {"type": "integer"},
                },
            },
        },
        "ambiguous_groups": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["mention", "candidates"],
                "properties": {
                    "mention": {"type": "string"},
                    "candidates": {"type": "array", "items": _ENTITY_REF_SCHEMA},
                },
            },
        },
        "unmatched_entity_mentions": {"type": "array", "items": {"type": "string"}},
        "synthesis_instructions": {"type": "string"},
        "planner_reason": {"type": "string"},
    },
}


def build_planner_response_format() -> dict[str, Any]:
    """Return strict OpenAI `response_format` dictionary for the Query Planner LLM."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "qut_query_plan",
            "strict": True,
            "schema": PLANNER_JSON_SCHEMA,
        },
    }
