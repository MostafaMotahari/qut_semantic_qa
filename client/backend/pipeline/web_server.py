#!/usr/bin/env python3
"""
Web Server for QUT Semantic QA Workflow.
Serves interactive web UI and API endpoints for query embedding,
vector database search, conversation thread reconstruction, and decider pruning.

Usage:
    python client/backend/pipeline/web_server.py [--host 0.0.0.0] [--port 8000]
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from aiohttp import web
import aiohttp

# Ensure client/backend is on the Python path
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import TORTOISE_ORM
from tortoise import Tortoise

from pipeline.workflow import (
    DEFAULT_BASE_URL,
    DEFAULT_API_KEY,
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
    """Execute end-to-end pipeline and return detailed step-by-step results."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"success": False, "error": "Invalid JSON body"}, status=400)

    query = (body.get("query") or "").strip()
    if not query:
        return web.json_response({"success": False, "error": "Query cannot be empty"}, status=400)

    base_url = (body.get("base_url") or DEFAULT_BASE_URL).strip()
    api_key = (body.get("api_key") or DEFAULT_API_KEY).strip()
    top_n = int(body.get("top_n") or 5)
    decider_model = body.get("decider_model") or body.get("model") or None

    try:
        result = await run_complete_workflow(
            query=query,
            base_url=base_url,
            top_n=top_n,
            api_key=api_key,
            decider_model=decider_model,
        )
        return web.json_response(result)
    except Exception as e:
        return web.json_response({"success": False, "error": str(e)}, status=500)


async def handle_check_connection(request: web.Request) -> web.Response:
    """Check connectivity to embedding and systemone endpoints using optional API key."""
    try:
        body = await request.json()
    except Exception:
        body = {}

    base_url = (body.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
    api_key = (body.get("api_key") or DEFAULT_API_KEY).strip()

    if "your-random-subdomain" in base_url or not base_url:
        return web.json_response({
            "embedding_ok": False,
            "systemone_ok": False,
            "message": "Base URL is currently set to placeholder",
        })

    embedding_ok = False
    systemone_ok = False
    details = {}
    headers = build_request_headers(api_key)

    async with aiohttp.ClientSession() as session:
        # Check embeddings
        for ep in [f"{base_url}/v1/embeddings", f"{base_url}/v1/embedding"]:
            try:
                async with session.post(
                    ep,
                    json={"input": "تست", "input_type": "query", "normalize": True},
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=5.0),
                ) as resp:
                    if resp.status == 200:
                        embedding_ok = True
                        details["embedding_endpoint"] = ep
                        break
                    else:
                        details["embedding_status"] = resp.status
            except Exception as e:
                details["embedding_error"] = str(e)

        # Check systemone
        try:
            async with session.post(
                f"{base_url}/v1/systemone",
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
                if resp.status in (200, 422):  # 200 is success, 422 indicates endpoint is active
                    systemone_ok = True
                details["systemone_status"] = resp.status
        except Exception as e:
            details["systemone_error"] = str(e)

    return web.json_response({
        "embedding_ok": embedding_ok,
        "systemone_ok": systemone_ok,
        "details": details,
    })


async def handle_health(request: web.Request) -> web.Response:
    """Health check endpoint."""
    return web.json_response({
        "status": "ok",
        "database": "connected",
        "default_base_url": DEFAULT_BASE_URL,
        "api_key_configured": bool(DEFAULT_API_KEY),
    })


async def on_startup(app: web.Application):
    """Initialize Tortoise database connection pool."""
    print("Connecting to PostgreSQL database...")
    await Tortoise.init(TORTOISE_ORM)
    print("Database connected successfully.")


async def on_cleanup(app: web.Application):
    """Close Tortoise database connections on app shutdown."""
    print("Closing database connections...")
    await Tortoise.close_connections()
    print("Database disconnected.")


def create_app() -> web.Application:
    """Factory for the aiohttp web application."""
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    app.router.add_get("/", handle_index)
    app.router.add_post("/api/pipeline", handle_pipeline)
    app.router.add_post("/api/check_connection", handle_check_connection)
    app.router.add_get("/api/health", handle_health)

    return app


def main():
    parser = argparse.ArgumentParser(description="QUT Semantic QA Web UI Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    args = parser.parse_args()

    app = create_app()
    print(f"\n=======================================================")
    print(f"  QUT Semantic QA Web UI running at:")
    print(f"  http://localhost:{args.port}  (or http://127.0.0.1:{args.port})")
    print(f"=======================================================\n")
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
