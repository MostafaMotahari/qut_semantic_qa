"""
Shared end-to-end orchestration for the Claim-Graph + Query Planner retrieval stages:
  1. Grounded Catalog Pre-Linking (`CatalogIndex` + Diba-Embed + RapidFuzz)
  2. Hybrid Neuro-Symbolic Query Planning (Fast Path vs Gemini LLM Planner)
  3. Claim-Graph Execution, Reranking & Verbatim Source Hydration
  4. Structured Sectioned Context Formatting

Both `client/tgbot` and `client/backend` call `run_claim_rag(...)` as a single source of truth.
"""

from __future__ import annotations

import time
from typing import Any

import aiohttp

from .catalog_linker import CatalogIndex, GroundingResult, ground_query_candidates
from .claim_executor import ExecutedClaim, ExecutionResult, execute_query_plan
from .context_builder import format_claim_context
from .embed_client import EmbedClient
from .flow_tracer import PipelineTracer
from .jalali import format_jalali_date
from .planner_schemas import PipelineConfig, QueryPlan
from .query_planner import apply_clarification_selection, build_query_plan


def _serialize_claim(c: ExecutedClaim) -> dict[str, Any]:
    return {
        "claim_id": c.claim_id,
        "conversation_id": c.conversation_id,
        "claim_text": c.claim_text,
        "claim_type": c.claim_type,
        "sentiment": c.sentiment,
        "evidence_basis": c.evidence_basis,
        "entity_confidence": c.entity_confidence,
        "topic_confidence": c.topic_confidence,
        "vector_similarity": c.vector_similarity,
        "lexical_score": c.lexical_score,
        "recency_score": c.recency_score,
        "reaction_score": c.reaction_score,
        "final_score": c.final_score,
        "cooccurrence_rung": c.cooccurrence_rung,
        "latest_date": format_jalali_date(c.latest_date) if c.latest_date is not None else None,
        "net_reactions": c.net_reactions,
        "matched_topics": c.matched_topics,
        "matched_entities": c.matched_entities,
        "support_count": c.support_count,
        "decider_verdict": c.decider_verdict,
        "source_quotes": [
            {
                "message_id": q.message_id,
                "date": format_jalali_date(q.date_str),
                "sender_name": q.sender_name,
                "text": q.text,
                "like_reactions": q.like_reactions,
                "dislike_reactions": q.dislike_reactions,
                "heart_reactions": q.heart_reactions,
            }
            for q in c.source_quotes
        ],
    }


def serialize_execution(exec_res: ExecutionResult) -> dict[str, Any]:
    return {
        "total_claims_kept": exec_res.total_claims_kept,
        "decider_checked": exec_res.decider_checked,
        "decider_pruned": exec_res.decider_pruned,
        "elapsed_ms": exec_res.elapsed_ms,
        "fallback_threads": exec_res.fallback_threads,
        "subquery_results": [
            {
                "sub_query_id": sq.sub_query_id,
                "label": sq.label,
                "mode": sq.mode,
                "rung_used": sq.rung_used,
                "warnings": sq.warnings,
                "claims": [_serialize_claim(c) for c in sq.claims],
                "discovered_candidates": [
                    {
                        "entity_id": cand.entity_id,
                        "canonical_name": cand.canonical_name,
                        "entity_type": cand.entity_type,
                        "description": cand.description,
                        "total_claims": cand.total_claims,
                        "pos_count": cand.pos_count,
                        "neg_count": cand.neg_count,
                        "neu_count": cand.neu_count,
                        "mix_count": cand.mix_count,
                        "latest_date": format_jalali_date(cand.latest_date_str),
                        "bayesian_score": cand.bayesian_score,
                        "constraint_penalty": cand.constraint_penalty,
                        "claims": [_serialize_claim(c) for c in cand.claims],
                    }
                    for cand in sq.discovered_candidates
                ],
            }
            for sq in exec_res.subquery_results
        ],
    }


def extract_resolved_entities(plan: QueryPlan, exec_res: ExecutionResult | None = None) -> list[dict[str, Any]]:
    """Collect grounded entities from a plan & discovery results for follow-up history."""
    seen: set[int] = set()
    out: list[dict[str, Any]] = []
    for sq in plan.sub_queries:
        for ref in sq.required_entities + sq.optional_entities:
            if ref.entity_id is not None and ref.entity_id not in seen:
                seen.add(ref.entity_id)
                out.append(
                    {
                        "entity_id": ref.entity_id,
                        "canonical_name": ref.canonical_name,
                        "entity_type": ref.entity_type,
                    }
                )
    if exec_res is not None:
        for sq_res in exec_res.subquery_results:
            for cand in sq_res.discovered_candidates[:5]:
                if cand.entity_id not in seen:
                    seen.add(cand.entity_id)
                    out.append(
                        {
                            "entity_id": cand.entity_id,
                            "canonical_name": cand.canonical_name,
                            "entity_type": cand.entity_type,
                        }
                    )
    return out


def _collect_history_entity_ids(conversation_history: list[dict[str, Any]] | None) -> list[int]:
    ids: list[int] = []
    for turn in conversation_history or []:
        for ent in turn.get("resolved_entities") or []:
            eid = ent.get("entity_id")
            if eid is not None and eid not in ids:
                ids.append(int(eid))
    return ids


async def run_claim_rag(
    conn: Any,
    session: aiohttp.ClientSession,
    query: str,
    config: PipelineConfig,
    *,
    catalog: CatalogIndex | None = None,
    conversation_history: list[dict[str, Any]] | None = None,
    override_plan: QueryPlan | None = None,
    selected_entity_ids: list[int] | None = None,
    clarification_choices: list[list[int]] | None = None,
    tracer: PipelineTracer | None = None,
) -> dict[str, Any]:
    """
    Execute the complete Claim-Graph retrieval pipeline:
      1. Load/refresh `CatalogIndex` and ground candidate entities & topics
      2. Run Adaptive Query Planner (Fast Path or Gemini) unless `override_plan` is supplied
      3. Return early on `clarification_needed` (interactive) or `out_of_scope`
      4. Execute sub-queries & discovery graphs, rerank, hydrate quotes, and build context
    """
    total_t0 = time.monotonic()
    active_catalog = catalog or CatalogIndex(ttl_sec=config.catalog_refresh_ttl_sec)
    embed_client = EmbedClient(
        session,
        config.diba_embed_url,
        api_key=config.diba_embed_api_key,
    )

    # Step 1a: Load / refresh entity & topic catalog
    if tracer is not None:
        await tracer.start_step(
            "1a_catalog_load",
            {"diba_embed_url": config.diba_embed_url, "cache_dir": str(active_catalog.cache_dir)},
        )

        async def _on_catalog_progress(info: dict[str, Any]) -> None:
            await tracer.update_step_details("1a_catalog_load", info)

        load_stats = await active_catalog.ensure_loaded(
            conn, embed_client, on_progress=_on_catalog_progress
        )
        await tracer.end_step("1a_catalog_load", details=load_stats)
    else:
        load_stats = await active_catalog.ensure_loaded(conn, embed_client)

    history_eids = _collect_history_entity_ids(conversation_history)

    # Step 1b: Query embedding + catalog candidate grounding
    if tracer is not None:
        await tracer.start_step("1b_query_embed_and_ground")

    if override_plan is not None:
        t1 = time.monotonic()
        t_emb = time.monotonic()
        q_vec = (
            await embed_client.embed_query(override_plan.rewritten_query)
            if override_plan.mode not in ("out_of_scope", "clarification_needed")
            else []
        )
        q_emb_ms = round((time.monotonic() - t_emb) * 1000.0, 2)
        grounding = GroundingResult(
            query=override_plan.rewritten_query,
            query_vector=q_vec,
            query_embed_ms=q_emb_ms,
            elapsed_ms=round((time.monotonic() - t1) * 1000, 2),
        )
        if tracer is not None:
            await tracer.end_step(
                "1b_query_embed_and_ground",
                details={"query_embed_ms": q_emb_ms, "mode": "override_plan"},
            )

        if tracer is not None:
            await tracer.start_step("2_query_planner", {"source": "user_resolved"})
        plan = override_plan
        if clarification_choices:
            for choice_ids in clarification_choices:
                plan = apply_clarification_selection(
                    plan, 0, choice_ids, active_catalog, config
                )
        elif selected_entity_ids:
            plan = apply_clarification_selection(
                plan, 0, selected_entity_ids, active_catalog, config
            )
        if plan.mode not in ("out_of_scope", "clarification_needed") and not grounding.query_vector:
            grounding.query_vector = await embed_client.embed_query(plan.rewritten_query)
        planner_diag = {
            "triggers": ["override_plan"],
            "elapsed_ms": 0.0,
            "llm_called": False,
        }
        if tracer is not None:
            tracer.mode_label = f"{plan.mode} ({plan.planner_source})"
            await tracer.end_step(
                "2_query_planner",
                details={
                    "mode": plan.mode,
                    "source": plan.planner_source,
                    "sub_queries": len(plan.sub_queries),
                },
            )
    else:
        grounding = await ground_query_candidates(
            query,
            active_catalog,
            embed_client=embed_client,
            history_entity_ids=history_eids,
        )
        if tracer is not None:
            top_ent = grounding.candidate_entities[0].entity.canonical_name if grounding.candidate_entities else None
            top_score = grounding.candidate_entities[0].combined_score if grounding.candidate_entities else 0.0
            await tracer.end_step(
                "1b_query_embed_and_ground",
                details={
                    "query_embed_ms": grounding.query_embed_ms,
                    "scoring_ms": grounding.scoring_ms,
                    "candidates": len(grounding.candidate_entities),
                    "top_entity": top_ent,
                    "top_score": top_score,
                    "ambiguities": len(grounding.ambiguous_groups),
                },
            )

        if tracer is not None:
            await tracer.start_step(
                "2_query_planner",
                {"planner_mode": config.planner_mode, "planner_model": config.planner_model},
            )
        plan, planner_diag = await build_query_plan(
            session,
            query,
            grounding,
            active_catalog,
            config,
            conversation_history=conversation_history,
            selected_entity_ids=selected_entity_ids,
        )
        if tracer is not None:
            tracer.mode_label = f"{plan.mode} ({plan.planner_source})"
            await tracer.end_step(
                "2_query_planner",
                details={
                    "mode": plan.mode,
                    "source": plan.planner_source,
                    "llm_called": planner_diag.get("llm_called", False),
                    "planner_model": planner_diag.get("planner_model"),
                    "triggers": planner_diag.get("triggers", []),
                    "sub_queries": len(plan.sub_queries),
                    "llm_error": planner_diag.get("llm_error"),
                },
            )

    step1_info = {
        "elapsed_ms": grounding.elapsed_ms,
        "catalog_entities": len(active_catalog.entities),
        "catalog_topics": len(active_catalog.topics),
        "candidate_entities": [
            {
                "id": m.entity.id,
                "canonical_name": m.entity.canonical_name,
                "entity_type": m.entity.entity_type,
                "claim_count": m.entity.claim_count,
                "lexical_score": m.lexical_score,
                "semantic_score": m.semantic_score,
                "combined_score": m.combined_score,
            }
            for m in grounding.candidate_entities[:12]
        ],
        "candidate_topics": [
            {
                "id": t.topic.id,
                "name": t.topic.name,
                "combined_score": t.combined_score,
            }
            for t in grounding.candidate_topics[:10]
        ],
        "pre_detected_ambiguities": [g.model_dump() for g in grounding.ambiguous_groups],
    }
    step2_info = {
        "plan": plan.model_dump(),
        "diagnostics": planner_diag,
        "elapsed_ms": planner_diag.get("elapsed_ms", 0.0),
    }

    # Interactive Ambiguity Pause
    if plan.mode == "clarification_needed":
        return {
            "success": True,
            "query": query,
            "needs_clarification": True,
            "is_out_of_scope": False,
            "plan": plan.model_dump(),
            "ambiguous_groups": [g.model_dump() for g in plan.ambiguous_groups],
            "step1_grounding": step1_info,
            "step2_plan": step2_info,
            "step3_execution": {"total_claims_kept": 0, "subquery_results": [], "elapsed_ms": 0.0},
            "step4_context": {"context_text": "", "elapsed_ms": 0.0},
            "context_text": "",
            "total_claims_kept": 0,
            "resolved_entities": [],
            "total_elapsed_ms": round((time.monotonic() - total_t0) * 1000, 2),
        }

    # Out-of-Scope Fast Exit
    if plan.mode == "out_of_scope":
        return {
            "success": True,
            "query": query,
            "needs_clarification": False,
            "is_out_of_scope": True,
            "plan": plan.model_dump(),
            "ambiguous_groups": [],
            "step1_grounding": step1_info,
            "step2_plan": step2_info,
            "step3_execution": {"total_claims_kept": 0, "subquery_results": [], "elapsed_ms": 0.0},
            "step4_context": {"context_text": "", "elapsed_ms": 0.0},
            "context_text": "",
            "total_claims_kept": 0,
            "resolved_entities": [],
            "total_elapsed_ms": round((time.monotonic() - total_t0) * 1000, 2),
        }

    # Step 3: Execute Claim-Graph Retrieval & Hydration
    exec_res = await execute_query_plan(
        conn,
        session,
        plan,
        active_catalog,
        config,
        embed_client=embed_client,
        base_query_vector=grounding.query_vector,
        tracer=tracer,
    )

    # Step 4: Format Grounded Context
    if tracer is not None:
        await tracer.start_step("4_context_builder")
    t4 = time.monotonic()
    context_text = format_claim_context(plan, exec_res)
    step4_elapsed = round((time.monotonic() - t4) * 1000, 2)
    if tracer is not None:
        await tracer.end_step(
            "4_context_builder",
            elapsed_ms=step4_elapsed,
            details={"char_count": len(context_text), "claims_kept": exec_res.total_claims_kept},
        )

    return {
        "success": True,
        "query": query,
        "needs_clarification": False,
        "is_out_of_scope": False,
        "plan": plan.model_dump(),
        "ambiguous_groups": [],
        "step1_grounding": step1_info,
        "step2_plan": step2_info,
        "step3_execution": serialize_execution(exec_res),
        "step4_context": {
            "context_text": context_text,
            "char_count": len(context_text),
            "elapsed_ms": step4_elapsed,
        },
        "context_text": context_text,
        "total_claims_kept": exec_res.total_claims_kept,
        "fallback_count": len(exec_res.fallback_threads),
        "resolved_entities": extract_resolved_entities(plan, exec_res),
        "total_elapsed_ms": round((time.monotonic() - total_t0) * 1000, 2),
    }
