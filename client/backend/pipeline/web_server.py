#!/usr/bin/env python3
"""
Web Server for QUT Semantic QA Workflow.
Serves the interactive web UI and API endpoints for the Claim-Graph & Query Planner
pipeline (Catalog Grounding -> Query Planner -> Claim-Graph Execution -> Context).

Usage:
    python client/backend/pipeline/web_server.py [--host 0.0.0.0] [--port 8000]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import aiohttp
from aiohttp import web
from tortoise import Tortoise

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import TORTOISE_ORM  # noqa: E402
from pipeline.workflow import (  # noqa: E402
    DEFAULT_API_KEY,
    DEFAULT_DECIDER_URL,
    DEFAULT_DIBA_EMBED_URL,
    DEFAULT_PLANNER_MODEL,
    DEFAULT_PLANNER_URL,
    build_request_headers,
    run_complete_workflow,
)

FRONTEND_FILE = PROJECT_ROOT / "client" / "frontend" / "index.html"


async def handle_index(request: web.Request) -> web.Response:
    """Serve the frontend single-page web UI."""
    if FRONTEND_FILE.exists():
        return web.FileResponse(FRONTEND_FILE)
    return web.Response(text="Frontend file not found", status=404)


async def handle_pipeline(request: web.Request) -> web.Response:
    """Execute the Claim-Graph & Query Planner pipeline and return step-by-step results."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"success": False, "error": "Invalid JSON body"}, status=400)

    query = (body.get("query") or "").strip()
    if not query:
        return web.json_response({"success": False, "error": "Query cannot be empty"}, status=400)

    base_url = (body.get("base_url") or DEFAULT_DIBA_EMBED_URL).strip()
    api_key = (body.get("api_key") or DEFAULT_API_KEY).strip()
    top_n = int(body.get("top_n") or 8)
    decider_url = (body.get("decider_url") or DEFAULT_DECIDER_URL).strip()
    decider_model = body.get("decider_model") or body.get("model") or None
    planner_url = (body.get("planner_url") or DEFAULT_PLANNER_URL).strip()
    planner_model = (body.get("planner_model") or DEFAULT_PLANNER_MODEL).strip()
    planner_mode = (body.get("planner_mode") or "adaptive").strip()
    ambiguity_mode = (body.get("ambiguity_mode") or "interactive").strip()
    override_plan = body.get("override_plan")
    selected_entity_ids = body.get("selected_entity_ids")
    conversation_history = body.get("conversation_history")

    try:
        result = await run_complete_workflow(
            query=query,
            base_url=base_url,
            top_n=top_n,
            api_key=api_key,
            decider_model=decider_model,
            decider_url=decider_url,
            planner_url=planner_url,
            planner_model=planner_model,
            planner_mode=planner_mode,
            ambiguity_mode=ambiguity_mode,
            override_plan=override_plan,
            selected_entity_ids=selected_entity_ids,
            conversation_history=conversation_history,
        )
        return web.json_response(result)
    except Exception as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=500)


async def handle_check_connection(request: web.Request) -> web.Response:
    """Check connectivity to embedding, planner LLM, and optional systemone endpoints."""
    try:
        body = await request.json()
    except Exception:
        body = {}

    raw_base = (body.get("base_url") or DEFAULT_DIBA_EMBED_URL).strip().rstrip("/")
    planner_url = (body.get("planner_url") or DEFAULT_PLANNER_URL).strip().rstrip("/")
    api_key = (body.get("api_key") or DEFAULT_API_KEY).strip()

    if "your-random-subdomain" in raw_base:
        raw_base = DEFAULT_DIBA_EMBED_URL.rstrip("/")

    embed_ep = (
        raw_base
        if (raw_base.endswith("/v1/embeddings") or raw_base.endswith("/v1/embedding"))
        else f"{raw_base}/v1/embeddings"
    )
    sysone_ep = (body.get("decider_url") or DEFAULT_DECIDER_URL).strip().rstrip("/")

    embedding_ok = False
    planner_ok = False
    systemone_ok = False
    details: dict[str, object] = {}
    headers = build_request_headers(api_key)

    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(
                embed_ep,
                json={"input": "تست", "normalize": True},
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=5.0),
            ) as resp:
                embedding_ok = resp.status == 200
                details["embedding_status"] = resp.status
                details["embedding_endpoint"] = embed_ep
        except Exception as exc:
            details["embedding_error"] = str(exc)

        try:
            models_url = (
                planner_url[: -len("/chat/completions")] + "/models"
                if planner_url.endswith("/chat/completions")
                else f"{planner_url}/v1/models"
            )
            async with session.get(
                models_url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=5.0),
            ) as resp:
                planner_ok = resp.status in (200, 401, 403)
                details["planner_status"] = resp.status
                details["planner_endpoint"] = planner_url
        except Exception as exc:
            details["planner_error"] = str(exc)

        try:
            async with session.post(
                sysone_ep,
                json={
                    "state": {"user_query": "تست", "conversation": "تست"},
                    "questions": {
                        "check": {
                            "type": "choice",
                            "instructions": "آیا مرتبط است؟",
                            "criteria": {"yes": "بله", "no": "خیر"},
                        }
                    },
                },
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=5.0),
            ) as resp:
                systemone_ok = resp.status in (200, 422)
                details["systemone_status"] = resp.status
        except Exception as exc:
            details["systemone_error"] = str(exc)

    return web.json_response(
        {
            "embedding_ok": embedding_ok,
            "planner_ok": planner_ok,
            "systemone_ok": systemone_ok,
            "details": details,
        }
    )


async def handle_health(request: web.Request) -> web.Response:
    """Health check endpoint."""
    return web.json_response(
        {
            "status": "ok",
            "database": "connected",
            "diba_embed_url": DEFAULT_DIBA_EMBED_URL,
            "planner_url": DEFAULT_PLANNER_URL,
            "planner_model": DEFAULT_PLANNER_MODEL,
            "api_key_configured": bool(DEFAULT_API_KEY),
        }
    )


async def on_startup(app: web.Application) -> None:
    print("Connecting to PostgreSQL database...")
    await Tortoise.init(TORTOISE_ORM)
    print("Database connected successfully.")


async def on_cleanup(app: web.Application) -> None:
    print("Closing database connections...")
    await Tortoise.close_connections()
    print("Database disconnected.")


def create_app() -> web.Application:
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", handle_index)
    app.router.add_post("/api/pipeline", handle_pipeline)
    app.router.add_post("/api/check_connection", handle_check_connection)
    app.router.add_get("/api/health", handle_health)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="QUT Semantic QA Web UI Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    args = parser.parse_args()

    app = create_app()
    print("\n=======================================================")
    print("  QUT Semantic QA Web UI running at:")
    print(f"  http://localhost:{args.port}  (or http://127.0.0.1:{args.port})")
    print("=======================================================\n")
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
