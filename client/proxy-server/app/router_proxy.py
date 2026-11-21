import time
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import ProviderSection
from app.proxy_service import handle_proxy_request

router = APIRouter(tags=["openai-compatible-proxy"])


@router.post("/chat/completions")
@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Forward chat completion requests to the resolved provider section."""
    body: dict[str, Any] = await request.json()
    return await handle_proxy_request(
        endpoint="/v1/chat/completions",
        body=body,
        db=db,
    )


@router.post("/completions")
@router.post("/v1/completions")
async def completions(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Forward legacy completion requests to the resolved provider section."""
    body: dict[str, Any] = await request.json()
    return await handle_proxy_request(
        endpoint="/v1/completions",
        body=body,
        db=db,
    )


@router.post("/embeddings")
@router.post("/v1/embeddings")
async def embeddings(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Forward embedding requests to the resolved provider section."""
    body: dict[str, Any] = await request.json()
    return await handle_proxy_request(
        endpoint="/v1/embeddings",
        body=body,
        db=db,
    )


@router.get("/models")
@router.get("/v1/models")
async def list_models(
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """List available models in standard OpenAI format.

    Always includes the synthetic 'general' model which rotates across sections,
    plus every unique active model registered in the provider sections.
    """
    stmt = (
        select(ProviderSection)
        .where(ProviderSection.is_active.is_(True))
        .order_by(ProviderSection.priority.asc(), ProviderSection.name.asc())
    )
    result = await db.execute(stmt)
    sections = result.scalars().all()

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
