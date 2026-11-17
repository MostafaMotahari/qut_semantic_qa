"""
Data-migration backend — FastAPI service.

Provides one chunked-ingest endpoint per model table.
Every request must carry the auth token in the `Authorization: Bearer <token>` header.
The expected token is read from the `AUTH_TOKEN` env var.
"""

from __future__ import annotations

import os
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from db import close_pool, get_pool
from ingest import (
    upsert_contacts,
    upsert_message_relations,
    upsert_messages,
    upsert_users,
)
from schemas import (
    ContactChunk,
    MessageChunk,
    MessageRelationChunk,
    UserChunk,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("data-migration")

AUTH_TOKEN: str = os.environ.get("AUTH_TOKEN", "")


# ── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not AUTH_TOKEN:
        logger.warning("AUTH_TOKEN is empty – every request will be rejected!")
    pool = await get_pool()
    logger.info("Connected to database (pool size %s)", pool.get_size())
    yield
    await close_pool()
    logger.info("Database pool closed")


app = FastAPI(
    title="Data Migration API",
    description="Chunked bulk-ingest endpoints for migrating data into the QUT Semantic QA database.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Auth dependency ──────────────────────────────────────────────────────────

async def verify_token(request: Request) -> None:
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token",
        )
    token = auth.removeprefix("Bearer ").strip()
    if token != AUTH_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid auth token",
        )


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest/users", dependencies=[Depends(verify_token)])
async def ingest_users(chunk: UserChunk):
    pool = await get_pool()
    n = await upsert_users(pool, chunk.rows)
    logger.info("Ingested %d user rows", n)
    return {"ingested": n}


@app.post("/ingest/messages", dependencies=[Depends(verify_token)])
async def ingest_messages(chunk: MessageChunk):
    pool = await get_pool()
    n = await upsert_messages(pool, chunk.rows)
    logger.info("Ingested %d message rows", n)
    return {"ingested": n}


@app.post("/ingest/contacts", dependencies=[Depends(verify_token)])
async def ingest_contacts(chunk: ContactChunk):
    pool = await get_pool()
    n = await upsert_contacts(pool, chunk.rows)
    logger.info("Ingested %d contact rows", n)
    return {"ingested": n}


@app.post("/ingest/message-relations", dependencies=[Depends(verify_token)])
async def ingest_message_relations(chunk: MessageRelationChunk):
    pool = await get_pool()
    n = await upsert_message_relations(pool, chunk.rows)
    logger.info("Ingested %d messagerelation rows", n)
    return {"ingested": n}


@app.post("/ingest/reset-sequences", dependencies=[Depends(verify_token)])
async def reset_sequences():
    """
    After bulk migration, reset Postgres sequences to match the max IDs
    so that future ORM-generated inserts don't collide.
    """
    pool = await get_pool()
    queries = [
        """SELECT setval('user_id_seq',         COALESCE((SELECT MAX(id) FROM "user"), 1));""",
        """SELECT setval('message_id_seq',       COALESCE((SELECT MAX(id) FROM message), 1));""",
        """SELECT setval('contact_id_seq',       COALESCE((SELECT MAX(id) FROM contact), 1));""",
        """SELECT setval('messagerelation_id_seq', COALESCE((SELECT MAX(id) FROM messagerelation), 1));""",
    ]
    async with pool.acquire() as conn:
        for q in queries:
            await conn.execute(q)
    logger.info("All sequences reset to current max IDs")
    return {"status": "sequences_reset"}
