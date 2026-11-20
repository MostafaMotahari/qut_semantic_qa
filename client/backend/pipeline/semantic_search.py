#!/usr/bin/env python3
"""
Interactive Semantic Search & Pruning Pipeline in PostgreSQL.
1. Calls embedding endpoint (/v1/embeddings or /v1/embedding)
2. Searches PostgreSQL via pgvector HNSW cosine distance
3. Reconstructs conversation threads by reply_root_id
4. Prunes conversations using /v1/systemone decider model (with strict name verification)

Usage:
    python client/backend/pipeline/semantic_search.py
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import List

# Ensure client/backend is on the Python path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import TORTOISE_ORM
from tortoise import Tortoise

# Optional rich library for enhanced terminal tables
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None

from pipeline.workflow import (
    DEFAULT_BASE_URL,
    run_complete_workflow,
)

# ==============================================================================
# Configuration: Edit your Colab / Cloudflare URL & API Key here
# (You can also pass --url / --api-key or set COLAB_URL / API_KEY env vars)
# ==============================================================================
COLAB_URL = DEFAULT_BASE_URL
API_KEY = os.getenv("API_KEY", "")
# ==============================================================================


def resolve_endpoint_url(cli_url: str = None) -> str:
    """Determine the active Colab URL from CLI, environment, or prompt."""
    if cli_url:
        return cli_url.strip()

    url = os.getenv("COLAB_URL", COLAB_URL).strip()

    if "your-random-subdomain" in url:
        msg = (
            "[bold yellow]Notice:[/bold yellow] COLAB_URL is set to the default placeholder.\n"
            "Please paste your active Google Colab / Cloudflare URL below\n"
            "(or edit [cyan]COLAB_URL[/cyan] in this script directly)."
        )
        if HAS_RICH and console:
            console.print(Panel(msg, title="Colab Endpoint Setup", border_style="yellow"))
        else:
            print("\n--- Colab Endpoint Setup ---")
            print("COLAB_URL is currently set to placeholder.")

        entered = input("\nEnter Colab URL: ").strip()
        if entered:
            url = entered

    return url


def print_step_results(result: dict):
    """Print full workflow results in readable terminal format."""
    if not result.get("success"):
        err = result.get("error", "Unknown error")
        if HAS_RICH and console:
            console.print(f"[bold red]Pipeline Error:[/bold red] {err}")
        else:
            print(f"Pipeline Error: {err}")
        return

    s1 = result["step1_embedding"]
    s2 = result["step2_search"]
    s3 = result["step3_threads"]
    s4 = result["step4_decider"]

    if HAS_RICH and console:
        # Step 1
        console.print(
            Panel(
                f"[bold]Endpoint:[/bold] [cyan]{s1['endpoint_used']}[/cyan]\n"
                f"[bold]Dimension:[/bold] {s1['dimension']} floats | [bold]Latency:[/bold] {s1['elapsed_ms']}ms\n"
                f"[dim]Preview: {s1.get('preview')}[/dim]",
                title="[bold green]Step 1: Query Embedding[/bold green]",
                border_style="green",
            )
        )

        # Step 2: Hits table
        table = Table(
            title=f"Step 2: Semantic DB Hits ({s2['count']} results in {s2['elapsed_ms']}ms)",
            show_header=True,
            header_style="bold cyan",
            border_style="blue",
            show_lines=True,
        )
        table.add_column("#", justify="center", width=3)
        table.add_column("Score", justify="right")
        table.add_column("ID", justify="right", style="magenta")
        table.add_column("Date", justify="center", style="cyan")
        table.add_column("Sender", style="green")
        table.add_column("Reply Root", justify="center", style="yellow")
        table.add_column("Message Text", style="white", overflow="fold")

        for idx, h in enumerate(s2["hits"], 1):
            score = h["similarity"]
            sc_color = "bold green" if score >= 0.75 else ("yellow" if score >= 0.5 else "red")
            table.add_row(
                str(idx),
                f"[{sc_color}]{score:.4f}[/{sc_color}]",
                str(h["id"]),
                h["date"],
                h["sender_name"],
                str(h["reply_root_id"] or "-"),
                h["text"],
            )
        console.print(table)

        # Step 3: Threads summary
        console.print(
            Panel(
                f"Reconstructed [bold cyan]{s3['thread_count']}[/bold cyan] conversation threads from the {s2['count']} hits.\n"
                + "\n".join([f"• Thread #{t['root_id']} ({t['message_count']} messages, best score: {t['best_similarity']})" for t in s3["threads"]]),
                title="[bold blue]Step 3: Conversation Thread Reconstruction[/bold blue]",
                border_style="blue",
            )
        )

        # Step 4: Decider / Pruning results
        console.print(
            Panel(
                f"Evaluated [bold]{s4['total_evaluated']}[/bold] conversations with /v1/systemone:\n"
                f"[bold green]✔ Kept: {s4['kept_count']}[/bold green] | [bold red]✘ Pruned: {s4['pruned_count']}[/bold red] ({s4['elapsed_ms']}ms)",
                title="[bold magenta]Step 4: Decider Pruning (/v1/systemone)[/bold magenta]",
                border_style="magenta",
            )
        )

        for d in s4["decisions"]:
            status_text = "[bold green]KEPT[/bold green]" if d["is_relevant"] else "[bold red]PRUNED[/bold red]"
            console.print(f"  • Thread #{d['root_id']}: {status_text} (conf: {d['confidence']*100:.0f}%) - {d['reason']}")

        # Step 5: Final kept conversation texts
        if s4["kept_threads"]:
            console.print("\n[bold green]=== Final Relevant Conversations ===[/bold green]")
            for k in s4["kept_threads"]:
                t = k["thread"]
                console.print(
                    Panel(
                        t["combined_text"],
                        title=f"Thread #{t['root_id']} ({t['message_count']} messages, score: {t['best_similarity']})",
                        border_style="green",
                    )
                )
        else:
            console.print("\n[yellow]No conversations kept after decider pruning (all were pruned).[/yellow]")

    else:
        # Plain text output
        print(f"\n--- Step 1: Query Embedding ---")
        print(f"Dimension: {s1['dimension']} | Latency: {s1['elapsed_ms']}ms")

        print(f"\n--- Step 2: Semantic DB Hits ({s2['count']}) ---")
        for idx, h in enumerate(s2["hits"], 1):
            print(f"[{idx}] Score: {h['similarity']:.4f} | ID: #{h['id']} | Root: #{h['reply_root_id']} | Text: {h['text'][:60]}")

        print(f"\n--- Step 3: Thread Reconstruction ---")
        print(f"Reconstructed {s3['thread_count']} conversation threads.")

        print(f"\n--- Step 4: Decider Pruning ---")
        print(f"Kept: {s4['kept_count']} | Pruned: {s4['pruned_count']}")
        for d in s4["decisions"]:
            verdict = "KEPT" if d["is_relevant"] else "PRUNED"
            print(f"Thread #{d['root_id']}: {verdict} - {d['reason']}")


async def interactive_loop(colab_url: str, default_n: int = 5, api_key: str = "", decider_model: Optional[str] = None):
    """Main interactive prompt loop."""
    print()
    key_display = f"{api_key[:6]}..." if len(api_key) > 6 else (api_key or "None")
    model_display = decider_model or "default"
    if HAS_RICH and console:
        console.print(
            Panel(
                f"[bold green]Connected to PostgreSQL Database[/bold green]\n"
                f"[bold]Base URL:[/bold] [cyan]{colab_url}[/cyan]\n"
                f"[bold]X-API-Key:[/bold] [yellow]{key_display}[/yellow]\n"
                f"[bold]Decider Model:[/bold] [magenta]{model_display}[/magenta]\n\n"
                f"• Enter your search query in Persian or English.\n"
                f"• Type [bold red]q[/bold red] or [bold red]exit[/bold red] to quit.\n"
                f"[dim]Tip: You can also use the Web UI at http://localhost:8000[/dim]",
                title="QUT Semantic QA - Interactive Search & Pruning Pipeline",
                border_style="green",
            )
        )
    else:
        print("=== QUT Semantic QA - Pipeline ===")
        print(f"Base URL: {colab_url} | API Key: {key_display} | Decider Model: {model_display}")
        print("Type 'q' or 'exit' to quit.\n")

    current_n = default_n

    while True:
        try:
            query = input("\n📝 Enter question / query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break

        if not query:
            continue

        if query.lower() in ("q", "quit", "exit"):
            print("Goodbye!")
            break

        n_input = input(f"Top N candidate messages [default {current_n}]: ").strip()
        if n_input.isdigit() and int(n_input) > 0:
            current_n = int(n_input)

        try:
            if HAS_RICH and console:
                with console.status("[bold cyan]Running complete workflow (Embedding -> DB Search -> Threads -> Decider)..."):
                    result = await run_complete_workflow(query, colab_url, top_n=current_n, api_key=api_key, decider_model=decider_model)
            else:
                print("Running complete workflow...")
                result = await run_complete_workflow(query, colab_url, top_n=current_n, api_key=api_key, decider_model=decider_model)

            print_step_results(result)

        except Exception as e:
            if HAS_RICH and console:
                console.print(f"[bold red]Error:[/bold red] {e}")
            else:
                print(f"Error: {e}")


async def main():
    parser = argparse.ArgumentParser(
        description="Interactive Semantic Search & Pruning Pipeline in PostgreSQL using Diba-Embed & SystemOne."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Google Colab / Cloudflare Base URL for embedding and decider endpoints.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for X-API-Key authentication header.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Default number of candidate messages to retrieve (default: 5).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single search query non-interactively and exit.",
    )
    parser.add_argument(
        "--decider-model",
        type=str,
        default=os.getenv("DECIDER_MODEL", os.getenv("DECIDER_MODEL_NAME", os.getenv("MIZAN_DECIDER_MODEL", os.getenv("MIZAN_MODEL", None)))),
        help="Decider model name (e.g. for external endpoints).",
    )

    args = parser.parse_args()
    colab_url = resolve_endpoint_url(args.url)
    api_key = (args.api_key or API_KEY).strip()
    decider_model = (args.decider_model or "").strip() or None

    await Tortoise.init(TORTOISE_ORM)

    try:
        if args.query:
            result = await run_complete_workflow(args.query, colab_url, top_n=args.top_n, api_key=api_key, decider_model=decider_model)
            print_step_results(result)
        else:
            await interactive_loop(colab_url, default_n=args.top_n, api_key=api_key, decider_model=decider_model)
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting...")
