"""
Shared Hybrid Neuro-Symbolic Query Planner & Claim-Graph RAG package.

Can be imported by both `client/tgbot` (`app.services.rag`) and `client/backend`
(`rag` via sys.path) without pulling Telegram-bot-specific config or `BOT_TOKEN`.
"""

from .catalog_linker import (
    CatalogEntityItem,
    CatalogIndex,
    CatalogTopicItem,
    CandidateEntityMatch,
    CandidateTopicMatch,
    GroundingResult,
    ground_query_candidates,
)
from .claim_executor import (
    DiscoveredCandidateSummary,
    ExecutedClaim,
    ExecutionResult,
    SourceMessageQuote,
    SubQueryExecutionResult,
    execute_query_plan,
)
from .context_builder import format_claim_context
from .embed_client import DIBA_QUERY_PREFIX, EmbedClient
from .engine import extract_resolved_entities, run_claim_rag, serialize_execution
from .flow_tracer import PipelineTracer, StepRecord
from .intake_gate import (
    DIRECT_SYSTEM_PROMPT,
    IntakeDecision,
    IntakeIntent,
    classify_message_intake,
    fallback_direct_reply,
    generate_direct_llm_reply,
    post_chat_completion,
    quick_intake_precheck,
)
from .jalali import (
    format_jalali_date,
    format_jalali_pretty,
    gregorian_to_jalali,
    to_persian_digits,
)
from .persian_norm import (
    fuzzy_ratio,
    normalize_digits_and_numbers,
    normalize_lookup_key,
    normalize_persian_text,
    normalize_topic_slug,
    significant_tokens,
    strip_academic_prefixes,
)
from .planner_schemas import (
    AmbiguousGroup,
    AmbiguityMode,
    IntakeGateMode,
    PipelineConfig,
    PlannerMode,
    PlannerSource,
    QueryMode,
    QueryPlan,
    RecencyMode,
    ResolvedEntityRef,
    SentimentConstraint,
    SubQuerySpec,
    TopicIntent,
)
from .query_planner import (
    ComplexityAssessment,
    analyze_complexity_signals,
    apply_clarification_selection,
    build_query_plan,
    validate_and_normalize_plan,
)

__all__ = [
    "AmbiguityMode",
    "AmbiguousGroup",
    "CandidateEntityMatch",
    "CandidateTopicMatch",
    "CatalogEntityItem",
    "CatalogIndex",
    "CatalogTopicItem",
    "ComplexityAssessment",
    "DIBA_QUERY_PREFIX",
    "DIRECT_SYSTEM_PROMPT",
    "DiscoveredCandidateSummary",
    "EmbedClient",
    "ExecutedClaim",
    "ExecutionResult",
    "GroundingResult",
    "IntakeDecision",
    "IntakeGateMode",
    "IntakeIntent",
    "PipelineConfig",
    "PipelineTracer",
    "PlannerMode",
    "PlannerSource",
    "QueryMode",
    "QueryPlan",
    "RecencyMode",
    "ResolvedEntityRef",
    "SentimentConstraint",
    "SourceMessageQuote",
    "StepRecord",
    "SubQueryExecutionResult",
    "SubQuerySpec",
    "TopicIntent",
    "analyze_complexity_signals",
    "apply_clarification_selection",
    "build_query_plan",
    "classify_message_intake",
    "execute_query_plan",
    "extract_resolved_entities",
    "fallback_direct_reply",
    "format_claim_context",
    "format_jalali_date",
    "format_jalali_pretty",
    "fuzzy_ratio",
    "generate_direct_llm_reply",
    "gregorian_to_jalali",
    "ground_query_candidates",
    "normalize_digits_and_numbers",
    "normalize_lookup_key",
    "normalize_persian_text",
    "normalize_topic_slug",
    "post_chat_completion",
    "quick_intake_precheck",
    "run_claim_rag",
    "serialize_execution",
    "significant_tokens",
    "strip_academic_prefixes",
    "to_persian_digits",
    "validate_and_normalize_plan",
]
