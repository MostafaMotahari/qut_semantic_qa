"""
Claim-Graph & Query Planner workflow for QUT Semantic QA backend & Web UI.

Delegates directly to the shared `rag` engine (`client/tgbot/app/services/rag`)
with zero code duplication:
  1. Grounded Catalog Pre-Linking (`CatalogIndex` + Diba-Embed + RapidFuzz)
  2. Adaptive Hybrid Query Planner (Fast Path vs Gemini 2.5 Flash)
  3. Claim-Graph Execution, Reranking & Verbatim Source Hydration
  4. Structured Sectioned Context Formatting (or interactive clarification prompt)
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import aiohttp
from tortoise import Tortoise

# Import shared `rag` package cleanly without triggering tgbot `BOT_TOKEN` settings
SERVICES_DIR = Path(__file__).resolve().parents[2] / "tgbot" / "app" / "services"
if str(SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICES_DIR))

from rag import (  # noqa: E402
    CatalogIndex,
    IntakeDecision,
    PipelineConfig,
    QueryPlan,
    classify_message_intake,
    fallback_direct_reply,
    generate_direct_llm_reply,
    run_claim_rag,
)

DEFAULT_DIBA_EMBED_URL = os.getenv("DIBA_EMBED_URL", "http://127.0.0.1:8080/v1/embeddings")
DEFAULT_PLANNER_URL = os.getenv(
    "PLANNER_URL",
    os.getenv("CHAT_URL", "http://127.0.0.1:8200/v1/chat/completions"),
)
DEFAULT_PLANNER_MODEL = os.getenv("PLANNER_MODEL", "gemini-2.5-flash")
DEFAULT_PLANNER_MODE = os.getenv("PLANNER_MODE", "adaptive")
DEFAULT_CHAT_URL = os.getenv("CHAT_URL", DEFAULT_PLANNER_URL)
DEFAULT_CHAT_MODEL = os.getenv("CHAT_MODEL", "general")
DEFAULT_ENABLE_INTAKE_GATE = os.getenv("ENABLE_INTAKE_GATE", "true").strip().lower() not in (
    "0",
    "false",
    "no",
)
DEFAULT_INTAKE_GATE_MODE = os.getenv("INTAKE_GATE_MODE", "auto").strip().lower()
if DEFAULT_INTAKE_GATE_MODE not in ("auto", "chat", "decider"):
    DEFAULT_INTAKE_GATE_MODE = "auto"
DEFAULT_INTAKE_GATE_URL = (os.getenv("INTAKE_GATE_URL") or "").strip() or None
DEFAULT_INTAKE_GATE_MODEL = (os.getenv("INTAKE_GATE_MODEL") or "").strip() or None
DEFAULT_INTAKE_GATE_API_KEY = (os.getenv("INTAKE_GATE_API_KEY") or "").strip() or None
DEFAULT_DECIDER_URL = os.getenv(
    "DECIDER_URL",
    "http://127.0.0.1:8200/v1/systemone",
)
DEFAULT_DECIDER_MODEL = os.getenv(
    "DECIDER_MODEL",
    os.getenv("DECIDER_MODEL_NAME", os.getenv("MIZAN_DECIDER_MODEL", os.getenv("MIZAN_MODEL", "general"))),
)
DEFAULT_API_KEY = os.getenv("API_KEY", "")
DEFAULT_BASE_URL = os.getenv("COLAB_URL", DEFAULT_DIBA_EMBED_URL)

_BACKEND_CATALOG_CACHE: CatalogIndex | None = None


def get_backend_catalog_index(ttl_sec: int = 1800) -> CatalogIndex:
    global _BACKEND_CATALOG_CACHE
    cache_dir = os.getenv("CATALOG_CACHE_DIR") or "/tmp/qut_rag_catalog_cache"
    if _BACKEND_CATALOG_CACHE is None or _BACKEND_CATALOG_CACHE.ttl_sec != ttl_sec:
        _BACKEND_CATALOG_CACHE = CatalogIndex(ttl_sec=ttl_sec, cache_dir=cache_dir)
    return _BACKEND_CATALOG_CACHE


def build_request_headers(api_key: str | None = None) -> dict[str, str]:
    """Construct HTTP headers including Authorization/X-API-Key when provided."""
    headers = {"Content-Type": "application/json"}
    key = (api_key or DEFAULT_API_KEY or "").strip()
    if key:
        headers["X-API-Key"] = key
        headers["Authorization"] = key if key.startswith("Bearer ") else f"Bearer {key}"
    return headers


def _resolve_urls(base_url: str | None, decider_url: str | None = None) -> tuple[str, str]:
    """Resolve Diba-Embed and Decider (`llm-proxy`) URLs cleanly."""
    raw = (base_url or "").strip().rstrip("/")
    resolved_decider = (decider_url or DEFAULT_DECIDER_URL).strip()
    if not raw or "your-random-subdomain" in raw:
        return DEFAULT_DIBA_EMBED_URL, resolved_decider
    if raw.endswith("/v1/embeddings") or raw.endswith("/v1/embedding"):
        return raw, resolved_decider
    return f"{raw}/v1/embeddings", resolved_decider


async def run_complete_workflow(
    query: str,
    base_url: str | None = None,
    top_n: int = 8,
    api_key: str | None = None,
    decider_model: str | None = None,
    *,
    decider_url: str | None = None,
    planner_url: str | None = None,
    planner_model: str | None = None,
    planner_mode: str | None = None,
    planner_api_key: str | None = None,
    chat_url: str | None = None,
    chat_model: str | None = None,
    chat_api_key: str | None = None,
    enable_intake_gate: bool | None = None,
    ambiguity_mode: str = "interactive",
    override_plan: dict[str, Any] | None = None,
    selected_entity_ids: list[int] | None = None,
    conversation_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Full end-to-end execution of the Claim-Graph & Query Planner workflow:
      0b. Stage 0B Pre-Pipeline Intake Gate (direct LLM bypass for greeting / spam / unrelated)
      1. Grounded Catalog Pre-Linking
      2. Adaptive Hybrid Query Planner (Fast Path vs Gemini 2.5 Flash)
      3. Multi-Strategy Claim-Graph Retrieval & Hydration
      4. Structured Sectioned Context Formatting
    """
    embed_url, resolved_decider_url = _resolve_urls(base_url, decider_url)
    effective_key = (api_key or DEFAULT_API_KEY or "").strip() or None
    effective_mode = (planner_mode or DEFAULT_PLANNER_MODE).strip().lower()
    if effective_mode not in ("adaptive", "always_llm", "deterministic_only"):
        effective_mode = "adaptive"

    config = PipelineConfig(
        diba_embed_url=embed_url,
        diba_embed_api_key=effective_key,
        planner_url=(planner_url or DEFAULT_PLANNER_URL).strip(),
        planner_model=(planner_model or DEFAULT_PLANNER_MODEL).strip(),
        planner_api_key=(planner_api_key or effective_key),
        planner_mode=effective_mode,  # type: ignore[arg-type]
        decider_url=resolved_decider_url,
        decider_model=(decider_model or DEFAULT_DECIDER_MODEL or "general").strip() or None,
        decider_api_key=effective_key,
        chat_url=(chat_url or DEFAULT_CHAT_URL).strip(),
        chat_model=(chat_model or DEFAULT_CHAT_MODEL or "general").strip(),
        chat_api_key=(chat_api_key or effective_key),
        enable_intake_gate=(
            DEFAULT_ENABLE_INTAKE_GATE if enable_intake_gate is None else enable_intake_gate
        ),
        intake_gate_mode=DEFAULT_INTAKE_GATE_MODE,  # type: ignore[arg-type]
        intake_gate_url=DEFAULT_INTAKE_GATE_URL,
        intake_gate_model=DEFAULT_INTAKE_GATE_MODEL,
        intake_gate_api_key=DEFAULT_INTAKE_GATE_API_KEY,
        ambiguity_mode="interactive" if ambiguity_mode == "interactive" else "partition",
        default_claims_per_subquery=max(4, int(top_n)),
        db_connection_name="default",
    )

    parsed_override = QueryPlan.model_validate(override_plan) if override_plan else None
    is_resuming_clarification = bool(parsed_override is not None or selected_entity_ids)

    intake_decision: IntakeDecision | None = None
    async with aiohttp.ClientSession() as session:
        if config.enable_intake_gate and not is_resuming_clarification:
            intake_decision = await classify_message_intake(
                session,
                query,
                config,
                conversation_history=conversation_history,
            )
            if not intake_decision.requires_pipeline:
                step5 = await generate_direct_llm_reply(
                    session,
                    query,
                    config,
                    intent=intake_decision.intent,
                    conversation_history=conversation_history,
                )
                if not step5.get("success"):
                    step5["answer"] = fallback_direct_reply(intake_decision.intent)
                return {
                    "success": True,
                    "query": query,
                    "intake_bypassed": True,
                    "intake_decision": intake_decision.to_dict(),
                    "is_out_of_scope": True,
                    "needs_clarification": False,
                    "ambiguous_groups": [],
                    "resolved_entities": [],
                    "total_claims_kept": 0,
                    "fallback_count": 0,
                    "context_text": "",
                    "execution": None,
                    "plan": {
                        "mode": "out_of_scope",
                        "planner_source": intake_decision.source,
                        "intent": intake_decision.intent,
                        "rewritten_query": query,
                        "sub_queries": [],
                    },
                    "step5_generation": step5,
                    "answer": step5.get("answer", ""),
                    "embed_url": embed_url,
                    "planner_url": config.planner_url,
                    "planner_model": config.planner_model,
                }

        conn = Tortoise.get_connection("default")
        catalog = get_backend_catalog_index(config.catalog_refresh_ttl_sec)
        result = await run_claim_rag(
            conn,
            session,
            query,
            config,
            catalog=catalog,
            conversation_history=conversation_history,
            override_plan=parsed_override,
            selected_entity_ids=selected_entity_ids,
        )

    result["intake_bypassed"] = False
    result["intake_decision"] = intake_decision.to_dict() if intake_decision is not None else None
    result["embed_url"] = embed_url
    result["planner_url"] = config.planner_url
    result["planner_model"] = config.planner_model
    return result
