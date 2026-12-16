import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from app.models import ProviderSection
from app.proxy_service import handle_proxy_request

router = APIRouter(tags=["openai-compatible-proxy"])


@router.post("/chat/completions")
@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    """Forward chat completion requests to the resolved provider section."""
    body: dict[str, Any] = await request.json()
    return await handle_proxy_request(
        endpoint="/v1/chat/completions",
        body=body,
    )


@router.post("/completions")
@router.post("/v1/completions")
async def completions(request: Request) -> Response:
    """Forward legacy completion requests to the resolved provider section."""
    body: dict[str, Any] = await request.json()
    return await handle_proxy_request(
        endpoint="/v1/completions",
        body=body,
    )


@router.post("/embeddings")
@router.post("/v1/embeddings")
async def embeddings(request: Request) -> Response:
    """Forward embedding requests to the resolved provider section."""
    body: dict[str, Any] = await request.json()
    return await handle_proxy_request(
        endpoint="/v1/embeddings",
        body=body,
    )


@router.post("/systemone")
@router.post("/v1/systemone")
async def systemone(request: Request) -> Response:
    """Route SystemOne choice/score decider requests to Gemini Decision, Mizan, OpenRouter, or OpenJev."""
    body: dict[str, Any] = await request.json()
    return await handle_proxy_request(
        endpoint="/v1/systemone",
        body=body,
    )


@router.post("/decisions")
@router.post("/v1/decisions")
@router.post("/v1beta/decisions")
async def gemini_decisions(request: Request) -> Response:
    """Route Google Decisions API (`gemini-decision-1` / `gemini-decision-2`) or translate cleanly."""
    body: dict[str, Any] = await request.json()
    return await handle_proxy_request(
        endpoint="/v1beta/decisions",
        body=body,
    )


@router.get("/models")
@router.get("/v1/models")
async def list_models() -> JSONResponse:
    """List available models in standard OpenAI format.

    Always includes the synthetic 'general' model which rotates across sections,
    plus every unique active model registered in the provider sections.
    """
    sections = await ProviderSection.filter(is_active=True).order_by("priority", "name")

    current_timestamp = int(time.time())
    models_data: list[dict[str, Any]] = [
        {
            "id": "general",
            "object": "model",
            "created": current_timestamp,
            "owned_by": "llm-proxy",
            "permission": [],
            "root": "general",
            "parent": None,
        }
    ]

    seen_models: set[str] = set()
    for s in sections:
        model_name = s.model.strip()
        if model_name.lower() not in seen_models and model_name.lower() != "general":
            seen_models.add(model_name.lower())
            models_data.append({
                "id": model_name,
                "object": "model",
                "created": int(s.created_at.timestamp() if s.created_at else current_timestamp),
                "owned_by": s.name,
                "permission": [],
                "root": model_name,
                "parent": None,
            })

    return JSONResponse(content={"object": "list", "data": models_data})
