#!/usr/bin/env python3
"""
Interactive Claim-Graph & Query Planner CLI for PostgreSQL.
1. Grounds query against `ConversationEntity` & `ConversationTopic` catalogs
2. Runs Adaptive Query Planner (Fast Path vs Gemini 2.5 Flash)
3. Executes Sub-Queries / 2-Hop Graph Discovery & Hydrates Verbatim Quotes
4. Optionally handles interactive disambiguation directly in the terminal

Usage:
    python client/backend/pipeline/semantic_search.py
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import TORTOISE_ORM  # noqa: E402
from tortoise import Tortoise  # noqa: E402

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None

from pipeline.workflow import (  # noqa: E402
    DEFAULT_DIBA_EMBED_URL,
    DEFAULT_PLANNER_MODEL,
    DEFAULT_PLANNER_URL,
    run_complete_workflow,
)


def print_step_results(result: dict) -> None:
    """Display step-by-step Claim-Graph & Query Planner output cleanly."""
    if not result.get("success"):
        err = result.get("error", "Unknown error")
        if HAS_RICH and console:
            console.print(f"[bold red]Pipeline Error:[/bold red] {err}")
        else:
            print(f"Pipeline Error: {err}")
        return

    s1 = result["step1_grounding"]
    s2 = result["step2_plan"]
    s3 = result["step3_execution"]
    plan = s2["plan"]
    diag = s2.get("diagnostics", {})

    if HAS_RICH and console:
        console.print(
            Panel(
                f"Entities in catalog: [cyan]{s1['catalog_entities']}[/cyan] | "
                f"Topics: [cyan]{s1['catalog_topics']}[/cyan] | "
                f"Elapsed: [green]{s1['elapsed_ms']}ms[/green]\n"
                + "\n".join(
                    f"• {e['canonical_name']} ({e['entity_type']}) — score={e['combined_score']}"
                    for e in s1.get("candidate_entities", [])[:6]
                ),
                title="[bold green]Step 1: Catalog Grounding[/bold green]",
                border_style="green",
            )
        )

        console.print(
            Panel(
                f"[bold]Mode:[/bold] [magenta]{plan['mode']}[/magenta] | "
                f"[bold]Source:[/bold] [cyan]{plan['planner_source']}[/cyan] | "
                f"[bold]LLM Called:[/bold] {diag.get('llm_called')} | "
                f"[bold]Triggers:[/bold] {', '.join(diag.get('triggers') or ['none'])}\n"
                f"[bold]Rewritten:[/bold] {plan['rewritten_query']}\n"
                f"[bold]Sub-queries:[/bold] {len(plan.get('sub_queries', []))} | "
                f"[bold]Reason:[/bold] {plan.get('planner_reason', '-')}",
                title="[bold magenta]Step 2: Query Planner[/bold magenta]",
                border_style="magenta",
            )
        )

        for sq_res in s3.get("subquery_results", []):
            if sq_res["mode"] == "discovery":
                t = Table(title=f"Discovery: {sq_res['label']}", show_lines=True)
                t.add_column("Entity")
                t.add_column("Total")
                t.add_column("+ / - / ~")
                t.add_column("Latest")
                t.add_column("Score")
                for c in sq_res.get("discovered_candidates", []):
                    t.add_row(
                        c["canonical_name"],
                        str(c["total_claims"]),
                        f"{c['pos_count']} / {c['neg_count']} / {c['mix_count']}",
                        c["latest_date"],
                        str(c["bayesian_score"]),
                    )
                console.print(t)
            else:
                t = Table(title=f"Claims ({sq_res['label']} | Rung {sq_res['rung_used']})", show_lines=True)
                t.add_column("Score")
                t.add_column("Type/Sent")
                t.add_column("Claim")
                for c in sq_res.get("claims", []):
                    t.add_row(
                        f"{c['final_score']:.3f}",
                        f"{c['claim_type']} / {c['sentiment']}",
                        c["claim_text"],
                    )
                console.print(t)

        if result.get("context_text"):
            console.print(
                Panel(
                    result["context_text"],
                    title=f"[bold blue]Step 4: Grounded Context ({result['total_claims_kept']} claims, {result['total_elapsed_ms']}ms)[/bold blue]",
                    border_style="blue",
                )
            )
    else:
        print(f"\n=== Mode: {plan['mode']} | Source: {plan['planner_source']} ===")
        print(f"Rewritten: {plan['rewritten_query']}")
        print(result.get("context_text", ""))


async def _run_with_interactive_cli(
    query: str,
    *,
    embed_url: str,
    planner_url: str,
    planner_model: str,
    planner_mode: str,
    top_n: int,
    api_key: str,
) -> dict:
    result = await run_complete_workflow(
        query,
        base_url=embed_url,
        top_n=top_n,
        api_key=api_key,
        planner_url=planner_url,
        planner_model=planner_model,
        planner_mode=planner_mode,
        ambiguity_mode="interactive",
    )

    while result.get("needs_clarification") and result.get("ambiguous_groups"):
        grp = result["ambiguous_groups"][0]
        print(f"\nAmbiguous mention '{grp['mention']}'. Pick an option:")
        cands = grp.get("candidates", [])
        for idx, c in enumerate(cands, 1):
            print(f"  [{idx}] {c['canonical_name']} ({c.get('entity_type')})")
        print("  [a] All of the above")
        raw = input("Choice: ").strip().lower()
        if raw == "a":
            picked = [int(c["entity_id"]) for c in cands if c.get("entity_id") is not None]
        elif raw.isdigit() and 1 <= int(raw) <= len(cands):
            picked = [int(cands[int(raw) - 1]["entity_id"])]
        else:
            break

        result = await run_complete_workflow(
            query,
            base_url=embed_url,
            top_n=top_n,
            api_key=api_key,
            planner_url=planner_url,
            planner_model=planner_model,
            planner_mode=planner_mode,
            ambiguity_mode="interactive",
            override_plan=result["plan"],
            selected_entity_ids=picked,
        )

    return result


async def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Claim-Graph & Query Planner CLI")
    parser.add_argument("--url", type=str, default=DEFAULT_DIBA_EMBED_URL, help="Diba-Embed URL")
    parser.add_argument("--planner-url", type=str, default=DEFAULT_PLANNER_URL, help="Planner LLM URL")
    parser.add_argument("--planner-model", type=str, default=DEFAULT_PLANNER_MODEL, help="Planner model")
    parser.add_argument("--planner-mode", type=str, default="adaptive", help="adaptive | always_llm | deterministic_only")
    parser.add_argument("--api-key", type=str, default=os.getenv("API_KEY", ""), help="Optional API key")
    parser.add_argument("--top-n", type=int, default=8, help="Default claims quota per sub-query")
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit")
    args = parser.parse_args()

    await Tortoise.init(TORTOISE_ORM)
    try:
        if args.query:
            res = await _run_with_interactive_cli(
                args.query,
                embed_url=args.url,
                planner_url=args.planner_url,
                planner_model=args.planner_model,
                planner_mode=args.planner_mode,
                top_n=args.top_n,
                api_key=args.api_key,
            )
            print_step_results(res)
        else:
            print("QUT Claim-Graph RAG CLI (type 'q' to exit)")
            while True:
                q = input("\n📝 Query: ").strip()
                if not q:
                    continue
                if q.lower() in ("q", "quit", "exit"):
                    break
                res = await _run_with_interactive_cli(
                    q,
                    embed_url=args.url,
                    planner_url=args.planner_url,
                    planner_model=args.planner_model,
                    planner_mode=args.planner_mode,
                    top_n=args.top_n,
                    api_key=args.api_key,
                )
                print_step_results(res)
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting...")
