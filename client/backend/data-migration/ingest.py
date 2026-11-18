"""
Bulk-upsert helpers – one per model.

Each function:
  1. Accepts a list of Pydantic rows.
  2. Builds a single multi-row INSERT ... ON CONFLICT DO UPDATE so the
     migration is idempotent (re-sending a chunk overwrites with the
     latest values).
  3. Runs inside a transaction for atomicity.

Vectors are sent as text `[0.1,0.2,...]` and cast in SQL to `vector`.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import asyncpg

from schemas import (
    ContactRow,
    MessageRelationRow,
    MessageRow,
    UserRow,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _vec_to_text(v: list[float] | None) -> str | None:
    if v is None:
        return None
    return "[" + ",".join(map(str, v)) + "]"


def _json_dump(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, str):
        v = v.strip()
        return v if v else None
    return json.dumps(v)


# ── User ─────────────────────────────────────────────────────────────────────

async def upsert_users(pool: "asyncpg.Pool", rows: list[UserRow]) -> int:
    if not rows:
        return 0
    sql = """
        INSERT INTO "user" (id, title, from_id)
        SELECT
            u.id, u.title, u.from_id
        FROM unnest($1::int[], $2::varchar(512)[], $3::varchar(512)[])
            AS u(id, title, from_id)
        ON CONFLICT (id) DO UPDATE
            SET title   = EXCLUDED.title,
                from_id = EXCLUDED.from_id;
    """
    ids = [r.id for r in rows]
    titles = [r.title for r in rows]
    from_ids = [r.from_id for r in rows]
    async with pool.acquire() as conn:
        await conn.execute(sql, ids, titles, from_ids)
    return len(rows)


# ── Message ──────────────────────────────────────────────────────────────────

async def upsert_messages(pool: "asyncpg.Pool", rows: list[MessageRow]) -> int:
    if not rows:
        return 0

    # asyncpg doesn't natively handle vector, so we insert row-by-row in a
    # batch via executemany, using raw SQL cast.  For large chunks this is
    # still fast inside a single transaction.
    sql = """
        INSERT INTO message (
            id, msg_type, date, date_unixtime,
            edited, edited_unixtime,
            text, text_entities, normalized_text, embedding,
            forwarded_from, forwarded_from_id,
            like_reactions, dislike_reactions, heart_reactions,
            poll,
            reply_to_message_id, user_id, reply_root_id
        ) VALUES (
            $1, $2, $3, $4,
            $5, $6,
            $7, $8::jsonb, $9, $10::vector,
            $11, $12,
            $13, $14, $15,
            $16::jsonb,
            $17, $18, $19
        )
        ON CONFLICT (id) DO UPDATE SET
            msg_type            = EXCLUDED.msg_type,
            date                = EXCLUDED.date,
            date_unixtime       = EXCLUDED.date_unixtime,
            edited              = EXCLUDED.edited,
            edited_unixtime     = EXCLUDED.edited_unixtime,
            text                = EXCLUDED.text,
            text_entities       = EXCLUDED.text_entities,
            normalized_text     = EXCLUDED.normalized_text,
            embedding           = EXCLUDED.embedding,
            forwarded_from      = EXCLUDED.forwarded_from,
            forwarded_from_id   = EXCLUDED.forwarded_from_id,
            like_reactions      = EXCLUDED.like_reactions,
            dislike_reactions    = EXCLUDED.dislike_reactions,
            heart_reactions     = EXCLUDED.heart_reactions,
            poll                = EXCLUDED.poll,
            reply_to_message_id = EXCLUDED.reply_to_message_id,
            user_id             = EXCLUDED.user_id,
            reply_root_id       = EXCLUDED.reply_root_id;
    """

    args = [
        (
            r.id,
            r.msg_type,
            r.date,
            r.date_unixtime,
            r.edited,
            r.edited_unixtime,
            r.text,
            _json_dump(r.text_entities),
            r.normalized_text,
            _vec_to_text(r.embedding),
            r.forwarded_from,
            r.forwarded_from_id,
            r.like_reactions,
            r.dislike_reactions,
            r.heart_reactions,
            _json_dump(r.poll),
            r.reply_to_message_id,
            r.user_id,
            r.reply_root_id,
        )
        for r in rows
    ]

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.executemany(sql, args)
    return len(rows)


# ── Contact ──────────────────────────────────────────────────────────────────

async def upsert_contacts(pool: "asyncpg.Pool", rows: list[ContactRow]) -> int:
    if not rows:
        return 0
    sql = """
        INSERT INTO contact (id, first_name, last_name, phone_number, message_id)
        SELECT
            c.id, c.first_name, c.last_name, c.phone_number, c.message_id
        FROM unnest(
            $1::int[],
            $2::varchar(512)[],
            $3::varchar(512)[],
            $4::varchar(512)[],
            $5::int[]
        ) AS c(id, first_name, last_name, phone_number, message_id)
        ON CONFLICT (id) DO UPDATE
            SET first_name    = EXCLUDED.first_name,
                last_name     = EXCLUDED.last_name,
                phone_number  = EXCLUDED.phone_number,
                message_id    = EXCLUDED.message_id;
    """
    async with pool.acquire() as conn:
        await conn.execute(
            sql,
            [r.id for r in rows],
            [r.first_name for r in rows],
            [r.last_name for r in rows],
            [r.phone_number for r in rows],
            [r.message_id for r in rows],
        )
    return len(rows)


# ── MessageRelation ──────────────────────────────────────────────────────────

async def upsert_message_relations(
    pool: "asyncpg.Pool",
    rows: list[MessageRelationRow],
) -> int:
    if not rows:
        return 0
    sql = """
        INSERT INTO messagerelation (
            id, source_id, target_id,
            semantic_score, temporal_score, topic_score
        )
        SELECT
            r.id, r.source_id, r.target_id,
            r.semantic_score, r.temporal_score, r.topic_score
        FROM unnest(
            $1::bigint[],
            $2::int[],
            $3::int[],
            $4::float8[],
            $5::float8[],
            $6::float8[]
        ) AS r(id, source_id, target_id, semantic_score, temporal_score, topic_score)
        ON CONFLICT (id) DO UPDATE
            SET source_id       = EXCLUDED.source_id,
                target_id       = EXCLUDED.target_id,
                semantic_score  = EXCLUDED.semantic_score,
                temporal_score  = EXCLUDED.temporal_score,
                topic_score     = EXCLUDED.topic_score;
    """
    async with pool.acquire() as conn:
        await conn.execute(
            sql,
            [r.id for r in rows],
            [r.source_id for r in rows],
            [r.target_id for r in rows],
            [r.semantic_score for r in rows],
            [r.temporal_score for r in rows],
            [r.topic_score for r in rows],
        )
    return len(rows)
