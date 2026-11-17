"""
Pydantic schemas matching the exact DB column layout.
Every field mirrors the Postgres column name, type, and nullability.
"""

from datetime import datetime
from pydantic import BaseModel


# ── User ─────────────────────────────────────────────────────────────────────
class UserRow(BaseModel):
    id: int
    title: str | None = None
    from_id: str


class UserChunk(BaseModel):
    rows: list[UserRow]


# ── Message ──────────────────────────────────────────────────────────────────
class MessageRow(BaseModel):
    id: int
    msg_type: str
    date: datetime
    date_unixtime: str
    edited: datetime | None = None
    edited_unixtime: str | None = None
    text: str | None = None
    text_entities: dict | list | None = None
    normalized_text: str | None = None
    embedding: list[float] | None = None
    forwarded_from: str | None = None
    forwarded_from_id: str | None = None
    like_reactions: int = 0
    dislike_reactions: int = 0
    heart_reactions: int = 0
    poll: dict | list | None = None
    reply_to_message_id: int | None = None
    user_id: int | None = None
    reply_root_id: int | None = None


class MessageChunk(BaseModel):
    rows: list[MessageRow]


# ── Contact ──────────────────────────────────────────────────────────────────
class ContactRow(BaseModel):
    id: int
    first_name: str | None = None
    last_name: str | None = None
    phone_number: str | None = None
    message_id: int | None = None


class ContactChunk(BaseModel):
    rows: list[ContactRow]


# ── MessageRelation ──────────────────────────────────────────────────────────
class MessageRelationRow(BaseModel):
    id: int
    source_id: int
    target_id: int
    semantic_score: float | None = None
    temporal_score: float | None = None
    topic_score: float | None = None


class MessageRelationChunk(BaseModel):
    rows: list[MessageRelationRow]
