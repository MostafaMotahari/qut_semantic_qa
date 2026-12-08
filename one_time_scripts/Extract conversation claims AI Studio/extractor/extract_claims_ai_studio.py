"""
Extract conversation claims, entities, and topics using:
  1. Local CPU ParsBERT NER (`http://parsbert-ner:8000/extract`) + RapidFuzz
  2. Local CPU Diba-Embed (`http://diba-embed:8080/v1/embeddings`) for Top-N entity retrieval
  3. Google AI Studio Gemma 4 26B (`gemma-4-26b-a4b-it`) via OpenAI-compatible API
  4. PostgreSQL (Tortoise ORM) + Redis / crash-safe atomic checkpoint

Designed to run inside a Docker container on the `infra` network with configurable
high concurrency, RPM/TPM pacing, daily RPD budget tracking, and zero Mizan pruning.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import signal
import sys
from typing import Any, Literal, Protocol

import aiohttp
from pydantic import BaseModel, Field, field_validator
from tortoise import Tortoise
from tortoise.transactions import in_transaction

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

try:
    import redis.asyncio as aioredis
except ImportError:  # pragma: no cover
    aioredis = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2] if len(SCRIPT_DIR.parents) >= 3 else SCRIPT_DIR
BACKEND_DIR = PROJECT_ROOT / "client" / "backend"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models import (  # noqa: E402
    ConversationClaim,
    ConversationEntity,
    ConversationEntityClaim,
    ConversationTopic,
    ConversationTopicClaim,
    Message,
)
from prompt_spec import (  # noqa: E402
    EXTRACTION_JSON_SCHEMA,
    MIN_CONVERSATION_CHARS,
    SYSTEM_PROMPT,
    build_turn_map_and_blocks,
    clamp_confidence,
    compute_effective_prompt_limit,
    estimate_payload_tokens,
    extract_json_dict_from_completion,
    map_source_turns_to_message_ids,
    normalize_lookup_key,
    normalize_persian_text,
    normalize_topic_slug,
)
from rate_limiter import (  # noqa: E402
    GlobalCooldown,
    RequestBudget,
    SlidingWindowRateLimiter,
    classify_api_error,
    parse_retry_after,
)
from retrieval import (  # noqa: E402
    DibaEmbedClient,
    EntityVectorIndex,
    NerClient,
)


def _load_default_env_files(explicit_env_file: str | None = None) -> None:
    """Load optional `.env` files without overriding already-set environment variables."""
    if load_dotenv is None:
        return
    if explicit_env_file:
        load_dotenv(dotenv_path=explicit_env_file, override=True)
        return
    for candidate in (
        SCRIPT_DIR / ".env",
        SCRIPT_DIR.parent / ".env",
        BACKEND_DIR / ".env",
        PROJECT_ROOT / ".env",
    ):
        if candidate.exists():
            load_dotenv(dotenv_path=candidate, override=False)


def _preparse_env_file(argv: list[str] | None = None) -> str | None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env-file", type=str, default=None)
    known, _ = pre.parse_known_args(argv)
    return known.env_file


_load_default_env_files(_preparse_env_file())


# ============================================================
# Configuration (CLI Flags > Env / .env > Defaults)
# ============================================================

DEFAULT_PROXY_URL = "http://llm-proxy:8000/v1/chat/completions"
API_URL = os.getenv(
    "OPENAI_API_URL",
    os.getenv("OPENAI_BASE_URL", DEFAULT_PROXY_URL),
)
API_KEY = os.getenv("GEMINI_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("OPENAI_MODEL", "gemma-4-26b-a4b-it")
AUTH_HEADER_MODE = os.getenv("OPENAI_AUTH_HEADER", "bearer")  # bearer | x-api-key | both
REASONING_EFFORT = os.getenv("EXTRACTION_REASONING_EFFORT", "").strip()

DEFAULT_CONCURRENCY = int(os.getenv("EXTRACTION_CONCURRENCY", "16"))
DEFAULT_BATCH_SIZE = int(os.getenv("EXTRACTION_BATCH_SIZE", "50"))
DEFAULT_TEMPERATURE = float(os.getenv("EXTRACTION_TEMPERATURE", "0.1"))
DEFAULT_MAX_TOKENS = int(os.getenv("EXTRACTION_MAX_TOKENS", "3072"))
DEFAULT_RESPONSE_FORMAT = os.getenv("EXTRACTION_RESPONSE_FORMAT", "auto")

DEFAULT_RPM_LIMIT = int(os.getenv("EXTRACTION_RPM_LIMIT", "0"))
DEFAULT_TPM_LIMIT = int(os.getenv("EXTRACTION_TPM_LIMIT", "0"))
DEFAULT_MAX_REQUESTS = int(os.getenv("EXTRACTION_MAX_REQUESTS", "0"))
DEFAULT_SLEEP_ON_QUOTA_SECONDS = int(os.getenv("EXTRACTION_SLEEP_ON_QUOTA_SECONDS", "0"))

_ENV_MAX_CONTEXT = os.getenv("EXTRACTION_MAX_CONTEXT_WINDOW", "16000").strip()
DEFAULT_MAX_CONTEXT_WINDOW: int | None = (
    int(_ENV_MAX_CONTEXT) if _ENV_MAX_CONTEXT and int(_ENV_MAX_CONTEXT) > 0 else None
)
_ENV_RESERVE_OUTPUT = os.getenv("EXTRACTION_RESERVE_OUTPUT_TOKENS", "").strip()
DEFAULT_RESERVE_OUTPUT_TOKENS: int | None = int(_ENV_RESERVE_OUTPUT) if _ENV_RESERVE_OUTPUT else None
DEFAULT_CONTEXT_HEADROOM_RATIO = float(os.getenv("EXTRACTION_CONTEXT_HEADROOM_RATIO", "0.15"))

DEFAULT_TOP_N_ENTITIES = int(os.getenv("TOP_N_ENTITIES", "40"))
DEFAULT_NER_SERVICE_URL = os.getenv("NER_SERVICE_URL", "http://parsbert-ner:8000/extract")
DEFAULT_DIBA_EMBED_URL = os.getenv("DIBA_EMBED_URL", "http://diba-embed:8080/v1/embeddings")
DEFAULT_DIBA_EMBED_BATCH_SIZE = int(os.getenv("DIBA_EMBED_BATCH_SIZE", "16"))
DEFAULT_LOCAL_RETRIEVAL_CONCURRENCY = int(os.getenv("LOCAL_RETRIEVAL_CONCURRENCY", "2"))

DEFAULT_DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@postgres:5432/datasets",
)
DEFAULT_STATE_BACKEND = os.getenv("EXTRACTION_STATE_BACKEND", "auto")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
REDIS_PREFIX = os.getenv("REDIS_PREFIX", "qut_claim_extraction")

STATE_DIR = Path(os.getenv("EXTRACTION_STATE_DIR", str(SCRIPT_DIR / "state")))
DEFAULT_CHECKPOINT_FILE = os.getenv(
    "EXTRACTION_CHECKPOINT_FILE",
    str(STATE_DIR / "extraction_checkpoint.json"),
)
DEFAULT_JOURNAL_FILE = os.getenv(
    "EXTRACTION_JOURNAL_FILE",
    str(STATE_DIR / "extraction_journal.jsonl"),
)
DEFAULT_EMBED_CACHE_FILE = os.getenv(
    "ENTITY_EMBED_CACHE_FILE",
    str(STATE_DIR / "entity_embeddings_cache.npz"),
)
DEFAULT_CHECKPOINT_EVERY = int(os.getenv("EXTRACTION_CHECKPOINT_EVERY", "25"))

REQUEST_TIMEOUT = int(os.getenv("EXTRACTION_TIMEOUT", "180"))
MAX_API_RETRIES = int(os.getenv("EXTRACTION_MAX_RETRIES", "3"))
RATE_LIMIT_MAX_RETRIES = int(os.getenv("EXTRACTION_RATE_LIMIT_RETRIES", "20"))
RETRY_DELAY = float(os.getenv("EXTRACTION_RETRY_DELAY", "2.0"))
PROGRESS_EVERY = 25
PRINT_API_ERRORS = True


# ============================================================
# Structured Output Models (Pydantic)
# ============================================================

SentimentLabel = Literal["positive", "negative", "neutral", "mixed"]
ClaimTypeLabel = Literal[
    "fact",
    "opinion",
    "experience",
    "recommendation",
    "warning",
    "question",
    "rumor",
    "announcement",
    "other",
]


class ExtractedEntity(BaseModel):
    canonical_name: str = Field(..., min_length=1, max_length=512)
    entity_type: str | None = Field(default=None, max_length=128)
    description: str | None = None

    @field_validator("canonical_name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        cleaned = (normalize_persian_text(v) or "").strip()
        if not cleaned:
            raise ValueError("canonical_name must not be empty")
        return cleaned[:512]

    @field_validator("entity_type")
    @classmethod
    def _clean_type(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lower()
        return cleaned[:128] if cleaned else None


class ExtractedTopic(BaseModel):
    name: str = Field(..., min_length=1, max_length=512)
    description: str | None = None
    parent_topic_id: int | None = None
    parent_topic_name: str | None = Field(default=None, max_length=512)

    @field_validator("name")
    @classmethod
    def _normalize_slug(cls, v: str) -> str:
        slug = normalize_topic_slug(v)
        if not slug:
            raise ValueError("topic name must not be empty")
        return slug

    @field_validator("parent_topic_name")
    @classmethod
    def _normalize_parent_slug(cls, v: str | None) -> str | None:
        if v is None:
            return None
        slug = normalize_topic_slug(v)
        return slug if slug else None


class ClaimEntityRef(BaseModel):
    existing_entity_id: int | None = None
    canonical_name: str = Field(..., min_length=1, max_length=512)
    entity_type: str | None = Field(default=None, max_length=128)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("canonical_name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        cleaned = (normalize_persian_text(v) or "").strip()
        if not cleaned:
            raise ValueError("entity canonical_name must not be empty")
        return cleaned[:512]

    @field_validator("entity_type")
    @classmethod
    def _clean_type(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lower()
        return cleaned[:128] if cleaned else None

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_conf(cls, v: Any) -> float:
        return max(0.0, min(1.0, float(v)))


class ClaimTopicRef(BaseModel):
    existing_topic_id: int | None = None
    topic_name: str = Field(..., min_length=1, max_length=512)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("topic_name")
    @classmethod
    def _normalize_slug(cls, v: str) -> str:
        slug = normalize_topic_slug(v)
        if not slug:
            raise ValueError("topic_name must not be empty")
        return slug

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_conf(cls, v: Any) -> float:
        return max(0.0, min(1.0, float(v)))


class ExtractedClaim(BaseModel):
    claim_text: str = Field(..., min_length=1)
    claim_type: ClaimTypeLabel = "other"
    evidence_basis: str | None = None
    sentiment: SentimentLabel = "neutral"
    source_turns: list[int] = Field(default_factory=list)
    entities: list[ClaimEntityRef] = Field(default_factory=list)
    topics: list[ClaimTopicRef] = Field(default_factory=list)

    @field_validator("claim_text")
    @classmethod
    def _strip_claim(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("claim_text must not be empty")
        return cleaned

    @field_validator("claim_type", mode="before")
    @classmethod
    def _normalize_claim_type(cls, v: Any) -> str:
        allowed = {
            "fact",
            "opinion",
            "experience",
            "recommendation",
            "warning",
            "question",
            "rumor",
            "announcement",
            "other",
        }
        val = str(v or "other").strip().lower()
        return val if val in allowed else "other"

    @field_validator("sentiment", mode="before")
    @classmethod
    def _normalize_sentiment(cls, v: Any) -> str:
        allowed = {"positive", "negative", "neutral", "mixed"}
        val = str(v or "neutral").strip().lower()
        return val if val in allowed else "neutral"

    @field_validator("source_turns", mode="before")
    @classmethod
    def _normalize_source_turns(cls, v: Any) -> list[int]:
        if not isinstance(v, list):
            return []
        cleaned: list[int] = []
        seen: set[int] = set()
        for item in v:
            try:
                turn = int(item)
            except (TypeError, ValueError):
                continue
            if turn > 0 and turn not in seen:
                seen.add(turn)
                cleaned.append(turn)
        return cleaned


class ConversationExtractionResult(BaseModel):
    new_entities: list[ExtractedEntity] = Field(default_factory=list)
    new_topics: list[ExtractedTopic] = Field(default_factory=list)
    claims: list[ExtractedClaim] = Field(default_factory=list)


# ============================================================
# In-Memory Entity & Topic Catalog Cache
# ============================================================

@dataclass
class CatalogCache:
    """Async-safe cache mirroring `ConversationEntity` and `ConversationTopic`."""

    entities_by_id: dict[int, dict[str, Any]] = field(default_factory=dict)
    entities_by_key: dict[tuple[str, str], int] = field(default_factory=dict)
    entities_by_name: dict[str, list[int]] = field(default_factory=dict)

    topics_by_id: dict[int, dict[str, Any]] = field(default_factory=dict)
    topics_by_name: dict[str, int] = field(default_factory=dict)

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def add_entity(self, entity_dict: dict[str, Any]) -> None:
        eid = int(entity_dict["id"])
        name_key = normalize_lookup_key(entity_dict["canonical_name"])
        type_key = normalize_lookup_key(entity_dict.get("entity_type"))

        self.entities_by_id[eid] = entity_dict
        self.entities_by_key[(name_key, type_key)] = eid
        ids_for_name = self.entities_by_name.setdefault(name_key, [])
        if eid not in ids_for_name:
            ids_for_name.append(eid)

    def add_topic(self, topic_dict: dict[str, Any]) -> None:
        tid = int(topic_dict["id"])
        name_key = normalize_topic_slug(topic_dict["name"])

        self.topics_by_id[tid] = topic_dict
        self.topics_by_name[name_key] = tid

    def snapshot_topics(self) -> list[dict[str, Any]]:
        return [
            {
                "id": t["id"],
                "name": t["name"],
                "description": t.get("description"),
                "parent_id": t.get("parent_id"),
            }
            for t in self.topics_by_id.values()
        ]


async def load_catalog_cache() -> CatalogCache:
    """Load the complete `ConversationEntity` and `ConversationTopic` tables into memory."""
    cache = CatalogCache()
    entities = await ConversationEntity.all().order_by("id").values(
        "id", "canonical_name", "entity_type", "description"
    )
    for row in entities:
        cache.add_entity(dict(row))

    topics = await ConversationTopic.all().order_by("id").values(
        "id", "name", "description", "parent_id"
    )
    for row in topics:
        cache.add_topic(dict(row))

    return cache


# ============================================================
# Non-Sequential Progress Stores (Redis + Atomic File Checkpoint)
# ============================================================

RunOutcomeStatus = Literal[
    "completed",
    "skipped",
    "deferred",
    "failed",
    "rate_limited",
]


def _empty_totals() -> dict[str, int]:
    return {
        "succeeded": 0,
        "skipped": 0,
        "deferred": 0,
        "failed": 0,
        "rate_limited": 0,
        "claims": 0,
        "new_entities": 0,
        "new_topics": 0,
        "entity_links": 0,
        "topic_links": 0,
        "source_message_links": 0,
    }


class ProgressStore(Protocol):
    description: str

    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    async def filter_processed_ids(self, conv_ids: list[int]) -> set[int]: ...
    async def get_failed_ids(self) -> list[int]: ...
    async def get_summary(self) -> dict[str, int]: ...
    async def record_outcome(
        self,
        *,
        conversation_id: int,
        status: RunOutcomeStatus,
        stats: dict[str, int],
        error: str | None = None,
        estimated_tokens: int | None = None,
    ) -> None: ...
    async def flush(self) -> None: ...


@dataclass
class CheckpointManager:
    """File-based progress store with atomic JSON checkpoints and JSONL recovery."""

    checkpoint_path: Path
    journal_path: Path
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY
    description: str = ""

    completed_ids: set[int] = field(default_factory=set)
    skipped_ids: set[int] = field(default_factory=set)
    deferred_ids: dict[int, int] = field(default_factory=dict)
    failed_ids: set[int] = field(default_factory=set)
    last_conversation_id: int = 0
    totals: dict[str, int] = field(default_factory=_empty_totals)

    _pending_saves: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self) -> None:
        if not self.description:
            self.description = f"file ({self.checkpoint_path})"

    @property
    def backup_path(self) -> Path:
        return Path(f"{self.checkpoint_path}.bak")

    @property
    def temp_path(self) -> Path:
        return Path(f"{self.checkpoint_path}.tmp")

    def _apply_payload(self, data: dict[str, Any]) -> None:
        self.completed_ids = {int(x) for x in data.get("completed_ids", [])}
        self.skipped_ids = {int(x) for x in data.get("skipped_ids", [])}
        raw_deferred = data.get("deferred_ids") or {}
        self.deferred_ids = {int(k): int(v) for k, v in raw_deferred.items()}
        self.failed_ids = {int(x) for x in data.get("failed_ids", [])}
        self.last_conversation_id = int(data.get("last_conversation_id", 0) or 0)
        loaded_totals = data.get("totals") or {}
        base = _empty_totals()
        for key in base:
            base[key] = int(loaded_totals.get(key, 0) or 0)
        self.totals = base

    def _try_load_json_file(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Checkpoint root is not a JSON object")
            self._apply_payload(data)
            return True
        except Exception as exc:
            print(f"[WARNING] Could not load checkpoint {path}: {exc}")
            return False

    def _replay_journal(self) -> int:
        if not self.journal_path.exists():
            return 0
        replayed = 0
        corrupted = 0
        with self.journal_path.open("r", encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                    cid = int(event["conversation_id"])
                    status = event["status"]
                except Exception:
                    corrupted += 1
                    print(f"[WARNING] Ignoring corrupted journal line #{line_num} in {self.journal_path}")
                    continue

                if cid > self.last_conversation_id:
                    self.last_conversation_id = cid

                if status == "completed":
                    self.completed_ids.add(cid)
                    self.failed_ids.discard(cid)
                    self.deferred_ids.pop(cid, None)
                elif status == "skipped":
                    self.skipped_ids.add(cid)
                    self.failed_ids.discard(cid)
                    self.deferred_ids.pop(cid, None)
                elif status == "deferred":
                    if cid not in self.completed_ids and cid not in self.skipped_ids:
                        self.deferred_ids[cid] = int(event.get("estimated_tokens") or 0)
                elif status == "failed":
                    if cid not in self.completed_ids and cid not in self.skipped_ids:
                        self.failed_ids.add(cid)
                replayed += 1

        if corrupted:
            print(f"[RECOVERY] Skipped {corrupted} corrupted journal line(s); replayed {replayed}.")
        return replayed

    async def initialize(self) -> None:
        loaded_primary = self._try_load_json_file(self.checkpoint_path)
        if not loaded_primary and self.backup_path.exists():
            print(f"[RECOVERY] Falling back to backup checkpoint: {self.backup_path}")
            self._try_load_json_file(self.backup_path)
        self._replay_journal()

    async def close(self) -> None:
        await self.flush()

    def _append_journal_line(self, event: dict[str, Any]) -> None:
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def save_atomic(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "last_conversation_id": self.last_conversation_id,
            "completed_ids": sorted(self.completed_ids),
            "skipped_ids": sorted(self.skipped_ids),
            "deferred_ids": {str(k): v for k, v in sorted(self.deferred_ids.items())},
            "failed_ids": sorted(self.failed_ids),
            "totals": self.totals,
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        with self.temp_path.open("w", encoding="utf-8") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        if self.checkpoint_path.exists():
            try:
                os.replace(self.checkpoint_path, self.backup_path)
            except OSError:
                pass
        os.replace(self.temp_path, self.checkpoint_path)
        self._pending_saves = 0

    async def filter_processed_ids(self, conv_ids: list[int]) -> set[int]:
        return {
            cid
            for cid in conv_ids
            if cid in self.completed_ids or cid in self.skipped_ids
        }

    async def get_failed_ids(self) -> list[int]:
        return sorted(self.failed_ids)

    async def get_summary(self) -> dict[str, int]:
        return {
            "completed": len(self.completed_ids),
            "skipped": len(self.skipped_ids),
            "deferred": len(self.deferred_ids),
            "failed": len(self.failed_ids),
        }

    async def flush(self) -> None:
        async with self.lock:
            self.save_atomic()

    async def record_outcome(
        self,
        *,
        conversation_id: int,
        status: RunOutcomeStatus,
        stats: dict[str, int],
        error: str | None = None,
        estimated_tokens: int | None = None,
    ) -> None:
        if status == "rate_limited":
            # Never mark quota/rate-limited conversations as failed or completed
            return

        async with self.lock:
            if conversation_id > self.last_conversation_id:
                self.last_conversation_id = conversation_id

            if status == "completed":
                self.completed_ids.add(conversation_id)
                self.failed_ids.discard(conversation_id)
                self.deferred_ids.pop(conversation_id, None)
                self.totals["succeeded"] += 1
            elif status == "skipped":
                self.skipped_ids.add(conversation_id)
                self.failed_ids.discard(conversation_id)
                self.deferred_ids.pop(conversation_id, None)
                self.totals["succeeded"] += 1
                self.totals["skipped"] += 1
            elif status == "deferred":
                if conversation_id not in self.completed_ids and conversation_id not in self.skipped_ids:
                    self.deferred_ids[conversation_id] = int(estimated_tokens or 0)
                    self.failed_ids.discard(conversation_id)
                self.totals["deferred"] += 1
            else:
                if conversation_id not in self.completed_ids and conversation_id not in self.skipped_ids:
                    self.failed_ids.add(conversation_id)
                self.totals["failed"] += 1

            for key in (
                "claims",
                "new_entities",
                "new_topics",
                "entity_links",
                "topic_links",
                "source_message_links",
            ):
                self.totals[key] += stats.get(key, 0)

            event: dict[str, Any] = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "conversation_id": conversation_id,
                "status": status,
                "stats": stats,
            }
            if estimated_tokens is not None:
                event["estimated_tokens"] = estimated_tokens
            if error:
                event["error"] = error
            self._append_journal_line(event)

            self._pending_saves += 1
            if self._pending_saves >= max(1, self.checkpoint_every):
                self.save_atomic()


class RedisProgressStore:
    """Redis-backed progress store sharing keys cleanly with `extract_claims.py`."""

    def __init__(self, redis_url: str, prefix: str = REDIS_PREFIX) -> None:
        if aioredis is None:
            raise RuntimeError("`redis` package is not installed.")
        self.redis_url = redis_url
        self.prefix = prefix.rstrip(":")
        self.description = f"redis ({redis_url}, prefix={self.prefix})"
        self.client = aioredis.from_url(redis_url, decode_responses=True)

    @property
    def processed_key(self) -> str:
        return f"{self.prefix}:processed_ids"

    @property
    def skipped_key(self) -> str:
        return f"{self.prefix}:skipped_empty_ids"

    @property
    def failed_key(self) -> str:
        return f"{self.prefix}:failed_ids"

    @property
    def failed_errors_key(self) -> str:
        return f"{self.prefix}:failed_errors"

    @property
    def deferred_key(self) -> str:
        return f"{self.prefix}:deferred_context"

    @property
    def stats_key(self) -> str:
        return f"{self.prefix}:stats"

    async def initialize(self) -> None:
        await self.client.ping()

    async def close(self) -> None:
        await self.client.aclose()

    async def flush(self) -> None:
        return None

    async def filter_processed_ids(self, conv_ids: list[int]) -> set[int]:
        if not conv_ids:
            return set()
        str_ids = [str(cid) for cid in conv_ids]
        flags = await self.client.smismember(self.processed_key, str_ids)
        return {cid for cid, present in zip(conv_ids, flags) if present}

    async def get_failed_ids(self) -> list[int]:
        members = await self.client.smembers(self.failed_key)
        return sorted(int(m) for m in members)

    async def get_summary(self) -> dict[str, int]:
        pipe = self.client.pipeline(transaction=False)
        pipe.scard(self.processed_key)
        pipe.scard(self.skipped_key)
        pipe.hlen(self.deferred_key)
        pipe.scard(self.failed_key)
        processed_total, skipped, deferred, failed = await pipe.execute()
        completed = max(0, int(processed_total) - int(skipped))
        return {
            "completed": completed,
            "skipped": int(skipped),
            "deferred": int(deferred),
            "failed": int(failed),
        }

    async def record_outcome(
        self,
        *,
        conversation_id: int,
        status: RunOutcomeStatus,
        stats: dict[str, int],
        error: str | None = None,
        estimated_tokens: int | None = None,
    ) -> None:
        if status == "rate_limited":
            return

        cid_str = str(conversation_id)
        pipe = self.client.pipeline(transaction=True)

        if status == "completed":
            pipe.sadd(self.processed_key, cid_str)
            pipe.srem(self.failed_key, cid_str)
            pipe.hdel(self.failed_errors_key, cid_str)
            pipe.hdel(self.deferred_key, cid_str)
            pipe.hincrby(self.stats_key, "succeeded", 1)
        elif status == "skipped":
            pipe.sadd(self.processed_key, cid_str)
            pipe.sadd(self.skipped_key, cid_str)
            pipe.srem(self.failed_key, cid_str)
            pipe.hdel(self.failed_errors_key, cid_str)
            pipe.hdel(self.deferred_key, cid_str)
            pipe.hincrby(self.stats_key, "succeeded", 1)
            pipe.hincrby(self.stats_key, "skipped", 1)
        elif status == "deferred":
            pipe.srem(self.failed_key, cid_str)
            pipe.hdel(self.failed_errors_key, cid_str)
            pipe.hset(
                self.deferred_key,
                cid_str,
                str(estimated_tokens) if estimated_tokens is not None else "server_overflow",
            )
            pipe.hincrby(self.stats_key, "deferred", 1)
        else:
            pipe.sadd(self.failed_key, cid_str)
            if error:
                pipe.hset(self.failed_errors_key, cid_str, error[:1000])
            pipe.hincrby(self.stats_key, "failed", 1)

        for key in (
            "claims",
            "new_entities",
            "new_topics",
            "entity_links",
            "topic_links",
            "source_message_links",
        ):
            val = int(stats.get(key, 0) or 0)
            if val:
                pipe.hincrby(self.stats_key, key, val)

        await pipe.execute()


class CompositeProgressStore:
    def __init__(self, primary: RedisProgressStore, secondary: CheckpointManager) -> None:
        self.primary = primary
        self.secondary = secondary
        self.description = f"{primary.description} + {secondary.description}"

    async def initialize(self) -> None:
        await self.primary.initialize()
        await self.secondary.initialize()

    async def close(self) -> None:
        await self.secondary.close()
        await self.primary.close()

    async def filter_processed_ids(self, conv_ids: list[int]) -> set[int]:
        return (await self.primary.filter_processed_ids(conv_ids)) | (
            await self.secondary.filter_processed_ids(conv_ids)
        )

    async def get_failed_ids(self) -> list[int]:
        return sorted(
            set(await self.primary.get_failed_ids())
            | set(await self.secondary.get_failed_ids())
        )

    async def get_summary(self) -> dict[str, int]:
        return await self.primary.get_summary()

    async def flush(self) -> None:
        await self.primary.flush()
        await self.secondary.flush()

    async def record_outcome(
        self,
        *,
        conversation_id: int,
        status: RunOutcomeStatus,
        stats: dict[str, int],
        error: str | None = None,
        estimated_tokens: int | None = None,
    ) -> None:
        await self.primary.record_outcome(
            conversation_id=conversation_id,
            status=status,
            stats=stats,
            error=error,
            estimated_tokens=estimated_tokens,
        )
        await self.secondary.record_outcome(
            conversation_id=conversation_id,
            status=status,
            stats=stats,
            error=error,
            estimated_tokens=estimated_tokens,
        )


async def create_progress_store(args: argparse.Namespace) -> ProgressStore:
    backend = args.state_backend
    file_store = CheckpointManager(
        checkpoint_path=Path(args.checkpoint_file),
        journal_path=Path(args.journal_file),
        checkpoint_every=args.checkpoint_every,
    )

    if backend == "file":
        await file_store.initialize()
        return file_store

    if backend == "redis":
        redis_store = RedisProgressStore(args.redis_url, args.redis_prefix)
        await redis_store.initialize()
        return redis_store

    if backend == "both":
        redis_store = RedisProgressStore(args.redis_url, args.redis_prefix)
        composite = CompositeProgressStore(redis_store, file_store)
        await composite.initialize()
        return composite

    if aioredis is not None:
        redis_store = RedisProgressStore(args.redis_url, args.redis_prefix)
        try:
            await redis_store.initialize()
            return redis_store
        except Exception as exc:
            print(f"[WARNING] Redis unavailable at {args.redis_url} ({exc}); falling back to file.")
            await redis_store.close()

    await file_store.initialize()
    return file_store


# ============================================================
# Prompt Construction & AI Studio API Client
# ============================================================

@dataclass
class ResponseFormatState:
    requested_mode: str  # auto | json_schema | json_object | none
    schema_supported: bool = True
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def current_mode(self) -> str:
        if self.requested_mode in ("json_object", "none"):
            return self.requested_mode
        async with self.lock:
            return "json_schema" if self.schema_supported else "json_object"

    async def mark_schema_unsupported(self) -> None:
        async with self.lock:
            if self.schema_supported:
                self.schema_supported = False
                print(
                    "[INFO] Endpoint rejected strict `json_schema`; "
                    "switching automatically to `json_object` + Pydantic validation."
                )


def build_model_input_dict(
    conversation_id: int,
    conversation_text: str,
    selected_entities: list[dict[str, Any]],
    topics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build structured input JSON with Top-N entities sorted by ID ascending."""
    sorted_entities = sorted(
        (
            {
                "id": e["id"],
                "canonical_name": e["canonical_name"],
                "entity_type": e.get("entity_type"),
                "description": e.get("description"),
            }
            for e in selected_entities
        ),
        key=lambda e: int(e["id"]),
    )
    return {
        "existing_topics": topics,
        "existing_entities": sorted_entities,
        "conversation_id": int(conversation_id),
        "conversation_text": conversation_text,
    }


def resolve_chat_completions_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith(("/v1", "/openai")):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def build_chat_payload(
    *,
    model: str,
    user_input: dict[str, Any],
    temperature: float,
    max_tokens: int,
    response_format_mode: str,
    reasoning_effort: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(user_input, ensure_ascii=False, indent=2),
            },
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    if response_format_mode == "json_schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "conversation_claim_extraction",
                "strict": True,
                "schema": EXTRACTION_JSON_SCHEMA,
            },
        }
    elif response_format_mode == "json_object":
        payload["response_format"] = {"type": "json_object"}

    return payload


async def call_llm_extract(
    session: aiohttp.ClientSession,
    endpoint_url: str,
    payload: dict[str, Any],
    verbose: bool = False,
) -> tuple[ConversationExtractionResult | None, str | None, str | None, float | None]:
    """
    Call `/v1/chat/completions` and validate JSON output.

    Returns `(result, error_type, error_message, retry_after_sec)`.
    """
    if verbose:
        print("\n--- [DEBUG] LLM Request Payload ---")
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    try:
        async with session.post(endpoint_url, json=payload) as response:
            body_text = await response.text()
            retry_after = parse_retry_after(response.headers)

            if response.status != 200:
                err_type = classify_api_error(response.status, body_text)
                err = f"HTTP {response.status}: {body_text[:500]}"
                if PRINT_API_ERRORS:
                    print(f"[{err_type.upper()}] {err}")
                return None, err_type, err, retry_after

            response_json: dict[str, Any] = json.loads(body_text)
            if verbose:
                print("\n--- [DEBUG] Raw LLM Response ---")
                print(json.dumps(response_json, ensure_ascii=False, indent=2))

            choices = response_json.get("choices") or []
            finish_reason = (
                choices[0].get("finish_reason")
                if choices and isinstance(choices[0], dict)
                else None
            )

            try:
                parsed_dict = extract_json_dict_from_completion(response_json)
                validated = ConversationExtractionResult.model_validate(parsed_dict)
                return validated, None, None, None
            except Exception as parse_exc:
                if finish_reason == "length":
                    err = (
                        f"Output truncated (finish_reason='length') before valid JSON completed: "
                        f"{parse_exc}"
                    )
                    if PRINT_API_ERRORS:
                        print(f"[ERROR] {err}")
                    return None, "parse_error", err, None
                err = f"JSON/Schema parse error: {parse_exc}"
                if PRINT_API_ERRORS:
                    print(f"[ERROR] {err}")
                return None, "parse_error", err, None

    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        if PRINT_API_ERRORS:
            print(f"[ERROR] LLM call exception: {err}")
        return None, "api_error", err, None


# ============================================================
# DB Resolution & Persistence
# ============================================================

async def _resolve_or_create_entity(
    catalog: CatalogCache,
    staged_entities: dict[int, dict[str, Any]],
    newly_created_entities: list[dict[str, Any]],
    *,
    existing_entity_id: int | None,
    canonical_name: str,
    entity_type: str | None,
    description: str | None,
) -> tuple[int, bool]:
    if existing_entity_id is not None and existing_entity_id in catalog.entities_by_id:
        return existing_entity_id, False

    name_key = normalize_lookup_key(canonical_name)
    type_key = normalize_lookup_key(entity_type)

    for id_map in (staged_entities, catalog.entities_by_id):
        for eid, row in id_map.items():
            if (
                normalize_lookup_key(row["canonical_name"]) == name_key
                and normalize_lookup_key(row.get("entity_type")) == type_key
            ):
                return eid, False

    if existing_entity_id is None and not type_key:
        matching_ids = set(catalog.entities_by_name.get(name_key, []))
        for eid, row in staged_entities.items():
            if normalize_lookup_key(row["canonical_name"]) == name_key:
                matching_ids.add(eid)
        if len(matching_ids) == 1:
            return next(iter(matching_ids)), False

    if entity_type is None:
        existing_db = await ConversationEntity.filter(
            canonical_name=canonical_name,
            entity_type__isnull=True,
        ).first()
    else:
        existing_db = await ConversationEntity.filter(
            canonical_name=canonical_name,
            entity_type=entity_type,
        ).first()

    if existing_db is not None:
        row_dict = {
            "id": existing_db.id,
            "canonical_name": existing_db.canonical_name,
            "entity_type": existing_db.entity_type,
            "description": existing_db.description,
        }
        staged_entities[existing_db.id] = row_dict
        return existing_db.id, False

    created = await ConversationEntity.create(
        canonical_name=canonical_name,
        entity_type=entity_type,
        description=description,
    )
    row_dict = {
        "id": created.id,
        "canonical_name": created.canonical_name,
        "entity_type": created.entity_type,
        "description": created.description,
    }
    staged_entities[created.id] = row_dict
    newly_created_entities.append(row_dict)
    return created.id, True


async def _resolve_or_create_topic(
    catalog: CatalogCache,
    staged_topics: dict[int, dict[str, Any]],
    *,
    existing_topic_id: int | None,
    name: str,
    description: str | None,
) -> tuple[int, bool]:
    if existing_topic_id is not None and existing_topic_id in catalog.topics_by_id:
        return existing_topic_id, False

    name_key = normalize_topic_slug(name)
    for id_map in (staged_topics, catalog.topics_by_id):
        for tid, row in id_map.items():
            if normalize_topic_slug(row["name"]) == name_key:
                return tid, False

    existing_db = await ConversationTopic.filter(name=name_key).first()
    if existing_db is not None:
        row_dict = {
            "id": existing_db.id,
            "name": existing_db.name,
            "description": existing_db.description,
            "parent_id": existing_db.parent_id,
        }
        staged_topics[existing_db.id] = row_dict
        return existing_db.id, False

    created = await ConversationTopic.create(
        name=name_key,
        description=description,
    )
    row_dict = {
        "id": created.id,
        "name": created.name,
        "description": created.description,
        "parent_id": created.parent_id,
    }
    staged_topics[created.id] = row_dict
    return created.id, True


def _lookup_topic_id_by_name(
    catalog: CatalogCache,
    staged_topics: dict[int, dict[str, Any]],
    topic_name: str,
) -> int | None:
    name_key = normalize_topic_slug(topic_name)
    for tid, row in staged_topics.items():
        if normalize_topic_slug(row["name"]) == name_key:
            return tid
    return catalog.topics_by_name.get(name_key)


async def persist_extraction_result(
    conversation_id: int,
    extraction: ConversationExtractionResult,
    catalog: CatalogCache,
    turn_to_message_id: dict[int, int] | None = None,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """
    Persist entities, topics, claims, source messages, and confidence links atomically.

    Returns `(stats, newly_created_entity_dicts)` so `EntityVectorIndex` can embed new entities.
    """
    staged_entities: dict[int, dict[str, Any]] = {}
    staged_topics: dict[int, dict[str, Any]] = {}
    newly_created_entities: list[dict[str, Any]] = []

    new_entities_count = 0
    new_topics_count = 0
    claims_count = 0
    entity_links_count = 0
    topic_links_count = 0
    source_message_links_count = 0

    turn_map = turn_to_message_id or {}
    all_referenced_msg_ids: set[int] = set()
    for claim in extraction.claims:
        all_referenced_msg_ids.update(
            map_source_turns_to_message_ids(claim.source_turns, turn_map)
        )

    async with catalog.lock:
        async with in_transaction():
            msgs_by_id: dict[int, Message] = {}
            if all_referenced_msg_ids:
                fetched_msgs = await Message.filter(id__in=list(all_referenced_msg_ids))
                msgs_by_id = {m.id: m for m in fetched_msgs}

            # 1. Pre-create explicitly proposed new entities
            proposed_entity_meta: dict[tuple[str, str], ExtractedEntity] = {}
            for ent in extraction.new_entities:
                key = (
                    normalize_lookup_key(ent.canonical_name),
                    normalize_lookup_key(ent.entity_type),
                )
                proposed_entity_meta[key] = ent
                _, was_created = await _resolve_or_create_entity(
                    catalog,
                    staged_entities,
                    newly_created_entities,
                    existing_entity_id=None,
                    canonical_name=ent.canonical_name,
                    entity_type=ent.entity_type,
                    description=ent.description,
                )
                if was_created:
                    new_entities_count += 1

            # 2. Pre-create explicitly proposed new topics (pass 1)
            proposed_topic_ids: list[tuple[int, ExtractedTopic]] = []
            for topic in extraction.new_topics:
                tid, was_created = await _resolve_or_create_topic(
                    catalog,
                    staged_topics,
                    existing_topic_id=None,
                    name=topic.name,
                    description=topic.description,
                )
                proposed_topic_ids.append((tid, topic))
                if was_created:
                    new_topics_count += 1

            # 3. Link topic parents (pass 2)
            for tid, topic in proposed_topic_ids:
                parent_id: int | None = None
                if (
                    topic.parent_topic_id is not None
                    and topic.parent_topic_id in catalog.topics_by_id
                ):
                    parent_id = topic.parent_topic_id
                elif topic.parent_topic_name:
                    parent_id = _lookup_topic_id_by_name(
                        catalog, staged_topics, topic.parent_topic_name
                    )

                if parent_id is not None and parent_id != tid:
                    current_row = staged_topics.get(tid) or catalog.topics_by_id.get(tid)
                    if current_row and current_row.get("parent_id") is None:
                        await ConversationTopic.filter(id=tid).update(parent_id=parent_id)
                        current_row["parent_id"] = parent_id

            # 4. Create claims and entity/topic link rows
            for claim in extraction.claims:
                created_claim = await ConversationClaim.create(
                    conversation_id=conversation_id,
                    claim_text=claim.claim_text,
                    embedding=None,
                    claim_type=claim.claim_type,
                    evidence_basis=claim.evidence_basis,
                    sentiment=claim.sentiment,
                )
                claims_count += 1

                entity_conf_by_id: dict[int, float] = {}
                for ent_ref in claim.entities:
                    key = (
                        normalize_lookup_key(ent_ref.canonical_name),
                        normalize_lookup_key(ent_ref.entity_type),
                    )
                    meta = proposed_entity_meta.get(key)
                    ent_id, was_created = await _resolve_or_create_entity(
                        catalog,
                        staged_entities,
                        newly_created_entities,
                        existing_entity_id=ent_ref.existing_entity_id,
                        canonical_name=ent_ref.canonical_name,
                        entity_type=ent_ref.entity_type,
                        description=meta.description if meta else None,
                    )
                    if was_created:
                        new_entities_count += 1
                    conf = clamp_confidence(ent_ref.confidence) or 0.0
                    prev = entity_conf_by_id.get(ent_id)
                    if prev is None or conf > prev:
                        entity_conf_by_id[ent_id] = conf

                for ent_id, conf in entity_conf_by_id.items():
                    await ConversationEntityClaim.create(
                        entity_id=ent_id,
                        claim_id=created_claim.id,
                        confidence=conf,
                    )
                    entity_links_count += 1

                topic_conf_by_id: dict[int, float] = {}
                for topic_ref in claim.topics:
                    tid, was_created = await _resolve_or_create_topic(
                        catalog,
                        staged_topics,
                        existing_topic_id=topic_ref.existing_topic_id,
                        name=topic_ref.topic_name,
                        description=None,
                    )
                    if was_created:
                        new_topics_count += 1
                    conf = clamp_confidence(topic_ref.confidence) or 0.0
                    prev = topic_conf_by_id.get(tid)
                    if prev is None or conf > prev:
                        topic_conf_by_id[tid] = conf

                for tid, conf in topic_conf_by_id.items():
                    await ConversationTopicClaim.create(
                        topic_id=tid,
                        claim_id=created_claim.id,
                        confidence=conf,
                    )
                    topic_links_count += 1

                resolved_msg_ids = map_source_turns_to_message_ids(
                    claim.source_turns, turn_map
                )
                source_msgs = [
                    msgs_by_id[mid] for mid in resolved_msg_ids if mid in msgs_by_id
                ]
                if source_msgs:
                    await created_claim.source_messages.add(*source_msgs)
                    source_message_links_count += len(source_msgs)

        for row in staged_entities.values():
            catalog.add_entity(row)
        for row in staged_topics.values():
            catalog.add_topic(row)

    stats = {
        "new_entities": new_entities_count,
        "new_topics": new_topics_count,
        "claims": claims_count,
        "entity_links": entity_links_count,
        "topic_links": topic_links_count,
        "source_message_links": source_message_links_count,
    }
    return stats, newly_created_entities


# ============================================================
# DB Queries (Fetch Conversations & Messages)
# ============================================================

async def fetch_conversation_batch(
    last_conv_id: int,
    batch_size: int,
    *,
    skip_existing: bool = True,
    target_conversation_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    conn = Tortoise.get_connection("default")

    if target_conversation_ids is not None:
        conv_rows = await conn.execute_query_dict(
            """
            SELECT c.id
            FROM conversation AS c
            WHERE c.id = ANY($1::int[])
              AND c.id > $2
            ORDER BY c.id ASC
            LIMIT $3
            """,
            [target_conversation_ids, last_conv_id, batch_size],
        )
    elif skip_existing:
        conv_rows = await conn.execute_query_dict(
            """
            SELECT c.id
            FROM conversation AS c
            WHERE c.id > $1
              AND NOT EXISTS (
                  SELECT 1
                  FROM conversationclaim AS cc
                  WHERE cc.conversation_id = c.id
              )
            ORDER BY c.id ASC
            LIMIT $2
            """,
            [last_conv_id, batch_size],
        )
    else:
        conv_rows = await conn.execute_query_dict(
            """
            SELECT c.id
            FROM conversation AS c
            WHERE c.id > $1
            ORDER BY c.id ASC
            LIMIT $2
            """,
            [last_conv_id, batch_size],
        )

    if not conv_rows:
        return []

    conv_ids = [int(r["id"]) for r in conv_rows]
    msg_rows = await conn.execute_query_dict(
        """
        SELECT
            cm.conversation_id,
            m.id AS message_id,
            m.date,
            m.text,
            m.normalized_text,
            m.reply_to_message_id,
            m.forwarded_from,
            m.poll,
            u.title AS sender_name
        FROM conversation_message AS cm
        JOIN message AS m
            ON m.id = cm.message_id
        LEFT JOIN "user" AS u
            ON u.id = m.user_id
        WHERE cm.conversation_id = ANY($1::int[])
        ORDER BY cm.conversation_id ASC, m.date ASC, m.id ASC
        """,
        [conv_ids],
    )

    msgs_by_conv: dict[int, list[dict[str, Any]]] = {cid: [] for cid in conv_ids}
    for row in msg_rows:
        msgs_by_conv[int(row["conversation_id"])].append(row)

    result: list[dict[str, Any]] = []
    for cid in conv_ids:
        conv_msgs = msgs_by_conv.get(cid, [])
        blocks, turn_to_message_id = build_turn_map_and_blocks(conv_msgs)
        result.append({
            "conversation_id": cid,
            "blocks": blocks,
            "turn_to_message_id": turn_to_message_id,
            "message_count": len(conv_msgs),
        })

    return result


# ============================================================
# Process One Conversation (NER + Diba-Embed Top-N -> Gemma 4 26B)
# ============================================================

def _candidate_entity_counts(top_n: int) -> list[int]:
    cands: list[int] = []
    for v in (top_n, 25, 10, 0):
        if v <= top_n and v not in cands:
            cands.append(v)
    if 0 not in cands:
        cands.append(0)
    return cands


@dataclass
class PipelineContext:
    llm_session: aiohttp.ClientSession
    endpoint_url: str
    model: str
    catalog: CatalogCache
    vector_index: EntityVectorIndex
    ner_client: NerClient
    embed_client: DibaEmbedClient
    progress: ProgressStore
    rate_limiter: SlidingWindowRateLimiter
    cooldown: GlobalCooldown
    budget: RequestBudget
    response_format_state: ResponseFormatState
    quota_exhausted_event: asyncio.Event
    stop_event: asyncio.Event
    concurrency: int
    temperature: float
    max_tokens: int
    reasoning_effort: str
    effective_prompt_limit: int | None
    top_n_entities: int
    dry_run: bool
    verbose: bool
    consecutive_429: int = 0
    consecutive_429_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def note_rate_limit_success(self) -> None:
        async with self.consecutive_429_lock:
            self.consecutive_429 = 0

    async def note_rate_limit_failure(self) -> bool:
        threshold = max(20, self.concurrency * 2)
        async with self.consecutive_429_lock:
            self.consecutive_429 += 1
            return self.consecutive_429 >= threshold


async def process_conversation(
    ctx: PipelineContext,
    conversation: dict[str, Any],
) -> tuple[RunOutcomeStatus, dict[str, int]]:
    conv_id = int(conversation["conversation_id"])
    blocks: list[str] = conversation["blocks"]
    turn_to_message_id: dict[int, int] = conversation.get("turn_to_message_id") or {}
    full_text = "\n".join(blocks)

    zero_stats = {
        "new_entities": 0,
        "new_topics": 0,
        "claims": 0,
        "entity_links": 0,
        "topic_links": 0,
        "source_message_links": 0,
        "skipped": 0,
        "deferred": 0,
    }

    if not full_text or len(full_text.strip()) < MIN_CONVERSATION_CHARS:
        skip_stats = {**zero_stats, "skipped": 1}
        if ctx.verbose:
            print(f"[SKIP] conversation={conv_id} (empty/too short)")
        if not ctx.dry_run:
            await ctx.progress.record_outcome(
                conversation_id=conv_id,
                status="skipped",
                stats=skip_stats,
            )
        return "skipped", skip_stats

    if ctx.stop_event.is_set() or ctx.quota_exhausted_event.is_set():
        return "rate_limited", zero_stats

    # Stage 1: Top-N entity retrieval (ParsBERT NER + RapidFuzz + Diba-Embed)
    ranked_entities, used_full, ner_spans = await ctx.vector_index.retrieve_top_n(
        full_text,
        top_n=ctx.top_n_entities,
        ner_client=ctx.ner_client,
        embed_client=ctx.embed_client,
    )

    extraction: ConversationExtractionResult | None = None
    last_error: str | None = None
    estimated_tokens = 0
    api_failures = 0
    rate_limit_failures = 0
    force_json_object_for_this_conv = False

    while True:
        if ctx.stop_event.is_set() or ctx.quota_exhausted_event.is_set():
            return "rate_limited", zero_stats

        rf_mode = (
            "json_object"
            if force_json_object_for_this_conv
            else await ctx.response_format_state.current_mode()
        )
        topics_snap = ctx.catalog.snapshot_topics()

        chosen_payload: dict[str, Any] | None = None
        chosen_tokens = 0
        for cand_n in _candidate_entity_counts(ctx.top_n_entities):
            subset = ranked_entities if (used_full and cand_n == ctx.top_n_entities) else ranked_entities[:cand_n]
            user_input = build_model_input_dict(
                conv_id,
                full_text,
                subset,
                topics_snap,
            )
            cand_payload = build_chat_payload(
                model=ctx.model,
                user_input=user_input,
                temperature=ctx.temperature,
                max_tokens=ctx.max_tokens,
                response_format_mode=rf_mode,
                reasoning_effort=ctx.reasoning_effort,
            )
            cand_tokens = estimate_payload_tokens(cand_payload)
            if (
                ctx.effective_prompt_limit is None
                or cand_tokens <= ctx.effective_prompt_limit
                or cand_n == 0
            ):
                chosen_payload = cand_payload
                chosen_tokens = cand_tokens
                break

        assert chosen_payload is not None
        estimated_tokens = chosen_tokens

        if ctx.effective_prompt_limit is not None and estimated_tokens > ctx.effective_prompt_limit:
            defer_stats = {**zero_stats, "deferred": 1}
            print(
                f"[DEFERRED] conversation={conv_id} | "
                f"est_tokens={estimated_tokens:,} > prompt_limit={ctx.effective_prompt_limit:,} "
                f"(messages={conversation['message_count']})"
            )
            if not ctx.dry_run:
                await ctx.progress.record_outcome(
                    conversation_id=conv_id,
                    status="deferred",
                    stats=defer_stats,
                    estimated_tokens=estimated_tokens,
                )
            return "deferred", defer_stats

        if not await ctx.cooldown.wait_if_needed(ctx.stop_event, ctx.quota_exhausted_event):
            return "rate_limited", zero_stats

        if not await ctx.budget.try_consume():
            print(
                f"[BUDGET] Request budget ({ctx.budget.max_requests:,}) reached; "
                f"leaving conversation={conv_id} pending."
            )
            ctx.quota_exhausted_event.set()
            return "rate_limited", zero_stats

        if not await ctx.rate_limiter.acquire(
            estimated_tokens + (ctx.max_tokens // 4),
            ctx.stop_event,
            ctx.quota_exhausted_event,
        ):
            return "rate_limited", zero_stats

        extraction, err_type, last_error, retry_after = await call_llm_extract(
            session=ctx.llm_session,
            endpoint_url=ctx.endpoint_url,
            payload=chosen_payload,
            verbose=ctx.verbose,
        )
        if extraction is not None:
            await ctx.note_rate_limit_success()
            break

        if err_type == "context_overflow":
            defer_stats = {**zero_stats, "deferred": 1}
            print(
                f"[DEFERRED] conversation={conv_id} | "
                f"server context overflow (est_tokens={estimated_tokens:,})"
            )
            if not ctx.dry_run:
                await ctx.progress.record_outcome(
                    conversation_id=conv_id,
                    status="deferred",
                    stats=defer_stats,
                    error=last_error,
                    estimated_tokens=estimated_tokens,
                )
            return "deferred", defer_stats

        if err_type == "schema_unsupported":
            await ctx.response_format_state.mark_schema_unsupported()
            force_json_object_for_this_conv = True
            api_failures += 1
            if api_failures <= MAX_API_RETRIES + 1:
                continue
            break

        if err_type == "daily_quota_exhausted":
            print(f"[QUOTA] Daily RPD quota exhausted on conversation={conv_id}: {last_error}")
            ctx.quota_exhausted_event.set()
            return "rate_limited", zero_stats

        if err_type == "rate_limit":
            rate_limit_failures += 1
            if rate_limit_failures > RATE_LIMIT_MAX_RETRIES:
                if await ctx.note_rate_limit_failure():
                    print(
                        "[QUOTA] Persistent 429 rate-limits across workers; "
                        "treating as daily quota exhaustion."
                    )
                    ctx.quota_exhausted_event.set()
                return "rate_limited", zero_stats
            delay = (
                retry_after
                if retry_after is not None
                else min(60.0, RETRY_DELAY * (2 ** (rate_limit_failures - 1)))
            ) + random.uniform(0.25, 1.5)
            await ctx.cooldown.trigger(delay)
            continue

        # parse_error or transient api_error
        api_failures += 1
        if err_type == "parse_error" and rf_mode == "json_schema":
            force_json_object_for_this_conv = True
        if api_failures >= MAX_API_RETRIES:
            break
        await asyncio.sleep(RETRY_DELAY * api_failures + random.uniform(0.1, 0.8))

    if extraction is None:
        print(f"[FAILED] conversation={conv_id} after {api_failures} attempt(s): {last_error}")
        if not ctx.dry_run:
            await ctx.progress.record_outcome(
                conversation_id=conv_id,
                status="failed",
                stats=zero_stats,
                error=last_error,
                estimated_tokens=estimated_tokens,
            )
        return "failed", zero_stats

    if ctx.dry_run:
        dump = extraction.model_dump()
        resolved_source_links = 0
        for claim_obj, claim_dict in zip(extraction.claims, dump["claims"]):
            mapped_ids = map_source_turns_to_message_ids(
                claim_obj.source_turns, turn_to_message_id
            )
            claim_dict["resolved_source_message_ids"] = mapped_ids
            resolved_source_links += len(mapped_ids)

        print(
            f"\n[DRY-RUN] conversation={conv_id} | "
            f"messages={conversation['message_count']} | "
            f"ner_spans={len(ner_spans)} | "
            f"top_entities={len(ranked_entities)} | "
            f"est_tokens={estimated_tokens:,} | "
            f"claims={len(extraction.claims)} | "
            f"source_message_links={resolved_source_links}"
        )
        print(json.dumps(dump, ensure_ascii=False, indent=2))
        return "completed", {
            "new_entities": len(extraction.new_entities),
            "new_topics": len(extraction.new_topics),
            "claims": len(extraction.claims),
            "entity_links": sum(len(c.entities) for c in extraction.claims),
            "topic_links": sum(len(c.topics) for c in extraction.claims),
            "source_message_links": resolved_source_links,
            "skipped": 0,
            "deferred": 0,
        }

    stats, created_entities = await persist_extraction_result(
        conversation_id=conv_id,
        extraction=extraction,
        catalog=ctx.catalog,
        turn_to_message_id=turn_to_message_id,
    )
    if created_entities:
        try:
            await ctx.vector_index.add_entities(created_entities, ctx.embed_client)
        except Exception as exc:
            print(
                f"[WARNING] Failed to vectorize {len(created_entities)} new entity(s) "
                f"after DB commit for conversation={conv_id}: {exc}"
            )

    stats["skipped"] = 0
    stats["deferred"] = 0

    await ctx.progress.record_outcome(
        conversation_id=conv_id,
        status="completed",
        stats=stats,
        estimated_tokens=estimated_tokens,
    )

    print(
        f"[SUCCESS] conversation={conv_id} | "
        f"est_tokens={estimated_tokens:,} | "
        f"ner={len(ner_spans)} | "
        f"claims={stats['claims']} | "
        f"new_entities={stats['new_entities']} | "
        f"new_topics={stats['new_topics']} | "
        f"links={stats['entity_links']}+{stats['topic_links']} | "
        f"src_msgs={stats['source_message_links']}"
    )
    return "completed", stats


# ============================================================
# Main Loop, Streaming Workers & Graceful Shutdown
# ============================================================

def build_auth_headers(api_key: str | None, auth_header_mode: str = "bearer") -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    raw_key = (api_key or "").strip()
    if not raw_key:
        return headers
    clean_key = raw_key[len("Bearer ") :].strip() if raw_key.startswith("Bearer ") else raw_key
    mode = auth_header_mode.strip().lower()
    if mode in ("bearer", "both"):
        headers["Authorization"] = f"Bearer {clean_key}"
    if mode in ("x-api-key", "both"):
        headers["X-API-Key"] = clean_key
    return headers


def mask_api_key(api_key: str | None) -> str:
    raw = (api_key or "").strip()
    if not raw:
        return "none"
    if len(raw) <= 8:
        return f"set ({len(raw)} chars)"
    return f"set ({raw[:4]}...{raw[-4:]})"


def build_tortoise_config(db_url: str | None = None) -> dict[str, Any]:
    resolved_url = db_url or DEFAULT_DATABASE_URL
    return {
        "connections": {
            "default": resolved_url,
        },
        "apps": {
            "models": {
                "models": ["models"],
                "default_connection": "default",
            },
        },
    }


async def init_tortoise_with_retry(db_url: str | None, max_wait_sec: float = 90.0) -> None:
    cfg = build_tortoise_config(db_url)
    deadline = asyncio.get_running_loop().time() + max_wait_sec
    last_exc: Exception | None = None
    while asyncio.get_running_loop().time() < deadline:
        try:
            await Tortoise.init(config=cfg)
            return
        except Exception as exc:
            last_exc = exc
            print(f"[WAIT] Waiting for PostgreSQL ({type(exc).__name__}: {exc})...")
            await asyncio.sleep(2.0)
    assert last_exc is not None
    raise last_exc


async def main(args: argparse.Namespace) -> None:
    effective_prompt_limit = compute_effective_prompt_limit(
        max_context_window=args.max_context_window,
        max_tokens=args.max_tokens,
        reserve_output_tokens=args.reserve_output_tokens,
        headroom_ratio=args.context_headroom_ratio,
    )

    endpoint_url = resolve_chat_completions_url(args.url)
    headers = build_auth_headers(args.api_key, args.auth_header)

    if not (args.api_key or "").strip() and "generativelanguage.googleapis.com" in endpoint_url:
        raise RuntimeError(
            "GEMINI_API_KEY / OPENAI_API_KEY is empty. Set GEMINI_API_KEY in .env or pass --api-key."
        )

    stop_event = asyncio.Event()

    def _request_stop(signum: int, _frame: Any) -> None:
        if not stop_event.is_set():
            stop_event.set()
            print(
                f"\n[SIGNAL {signum}] Graceful shutdown requested; "
                "finishing active requests and flushing state..."
            )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig, None)
        except NotImplementedError:
            pass

    local_timeout = aiohttp.ClientTimeout(total=120)
    local_connector = aiohttp.TCPConnector(limit=max(8, args.local_retrieval_concurrency * 4))
    llm_timeout = aiohttp.ClientTimeout(total=args.timeout)
    llm_connector = aiohttp.TCPConnector(
        limit=max(16, args.concurrency * 2),
        limit_per_host=max(16, args.concurrency * 2),
    )

    async with (
        aiohttp.ClientSession(timeout=local_timeout, connector=local_connector) as local_session,
        aiohttp.ClientSession(
            headers=headers,
            timeout=llm_timeout,
            connector=llm_connector,
        ) as llm_session,
    ):
        ner_client = NerClient(
            local_session,
            args.ner_url,
            concurrency=args.local_retrieval_concurrency,
        )
        embed_client = DibaEmbedClient(
            local_session,
            args.diba_embed_url,
            batch_size=args.diba_embed_batch_size,
            concurrency=args.local_retrieval_concurrency,
        )

        print("Checking local CPU retrieval services (parsbert-ner & diba-embed)...")
        await asyncio.gather(
            ner_client.wait_ready(max_wait_sec=240.0),
            embed_client.wait_ready(max_wait_sec=240.0),
        )
        print(f"Retrieval ready | NER={ner_client.endpoint_url} | Diba-Embed={embed_client.endpoint_url}")

        catalog = await load_catalog_cache()
        vector_index = EntityVectorIndex(
            cache_path=None if args.dry_run else Path(args.embed_cache_file)
        )
        await vector_index.initialize(list(catalog.entities_by_id.values()), embed_client)

        progress = await create_progress_store(args)

        target_ids: list[int] | None = args.conversation_ids or None
        if not args.reprocess and args.retry_failed:
            target_ids = await progress.get_failed_ids()
            if not target_ids:
                print("No failed conversation IDs in progress store to retry.")
                await progress.close()
                return

        rate_limiter = SlidingWindowRateLimiter(
            rpm_limit=args.rpm_limit,
            tpm_limit=args.tpm_limit,
        )
        cooldown = GlobalCooldown()
        budget = RequestBudget(args.max_requests)
        response_format_state = ResponseFormatState(requested_mode=args.response_format)
        quota_exhausted_event = asyncio.Event()

        ctx = PipelineContext(
            llm_session=llm_session,
            endpoint_url=endpoint_url,
            model=args.model,
            catalog=catalog,
            vector_index=vector_index,
            ner_client=ner_client,
            embed_client=embed_client,
            progress=progress,
            rate_limiter=rate_limiter,
            cooldown=cooldown,
            budget=budget,
            response_format_state=response_format_state,
            quota_exhausted_event=quota_exhausted_event,
            stop_event=stop_event,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            effective_prompt_limit=effective_prompt_limit,
            top_n_entities=args.top_n_entities,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )

        print(
            f"Starting AI Studio claim extraction -> {endpoint_url} | "
            f"Model={args.model} | Key={mask_api_key(args.api_key)} | "
            f"Concurrency={args.concurrency} | Top-N={args.top_n_entities} | "
            f"MaxRequests={args.max_requests or 'unlimited'} | "
            f"RPM={args.rpm_limit or 'unlimited'} | TPM={args.tpm_limit or 'unlimited'} | "
            f"RespFormat={args.response_format} | DryRun={args.dry_run}"
        )
        if args.max_context_window is not None:
            reserved = (
                args.reserve_output_tokens
                if args.reserve_output_tokens is not None
                else args.max_tokens
            )
            print(
                f"Context guard: window={args.max_context_window:,} | "
                f"reserved_output={reserved:,} | "
                f"headroom={args.context_headroom_ratio * 100:.0f}% | "
                f"effective_prompt_limit={effective_prompt_limit:,} est. tokens"
            )
        print(
            f"Loaded catalog: {len(catalog.entities_by_id):,} entities, "
            f"{len(catalog.topics_by_id):,} topics"
        )
        summary = await progress.get_summary()
        print(
            f"State backend: {progress.description} | "
            f"completed={summary['completed']:,}, skipped={summary['skipped']:,}, "
            f"deferred={summary['deferred']:,}, failed={summary['failed']:,}"
        )

        run_totals = _empty_totals()
        skip_existing = not args.reprocess and not target_ids
        exit_reason = "completed"

        try:
            while not stop_event.is_set():
                quota_exhausted_event.clear()
                await budget.reset()
                ctx.consecutive_429 = 0

                if not args.reprocess and args.retry_failed:
                    target_ids = await progress.get_failed_ids()
                    if not target_ids:
                        break

                last_conv_id = args.start_after_id
                remaining = args.limit
                queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(
                    maxsize=max(4, args.concurrency * 2)
                )
                results_lock = asyncio.Lock()
                all_done = False

                async def producer() -> None:
                    nonlocal last_conv_id, remaining, all_done
                    try:
                        while not stop_event.is_set() and not quota_exhausted_event.is_set():
                            if remaining is not None and remaining <= 0:
                                break
                            batch = await fetch_conversation_batch(
                                last_conv_id=last_conv_id,
                                batch_size=args.batch_size,
                                skip_existing=skip_existing,
                                target_conversation_ids=target_ids,
                            )
                            if not batch:
                                all_done = True
                                break
                            last_conv_id = batch[-1]["conversation_id"]

                            if not args.reprocess and not args.retry_failed and not args.conversation_ids:
                                already_done = await progress.filter_processed_ids(
                                    [c["conversation_id"] for c in batch]
                                )
                                if already_done:
                                    batch = [c for c in batch if c["conversation_id"] not in already_done]
                            if not batch:
                                continue

                            if remaining is not None:
                                batch = batch[:remaining]
                                remaining -= len(batch)

                            for conv in batch:
                                if stop_event.is_set() or quota_exhausted_event.is_set():
                                    break
                                await queue.put(conv)
                    finally:
                        for _ in range(args.concurrency):
                            await queue.put(None)

                async def worker() -> None:
                    nonlocal remaining
                    while True:
                        conv = await queue.get()
                        try:
                            if conv is None:
                                return
                            if stop_event.is_set() or quota_exhausted_event.is_set():
                                continue
                            try:
                                status, stats = await process_conversation(ctx, conv)
                            except Exception as exc:
                                cid = int(conv["conversation_id"])
                                err_msg = f"Unhandled worker exception: {type(exc).__name__}: {exc}"
                                print(f"[ERROR] conversation={cid} | {err_msg}")
                                status = "failed"
                                stats = {}
                                if not ctx.dry_run:
                                    try:
                                        await progress.record_outcome(
                                            conversation_id=cid,
                                            status="failed",
                                            stats={},
                                            error=err_msg,
                                        )
                                    except Exception as rec_exc:
                                        print(f"[WARNING] Failed to record outcome for {cid}: {rec_exc}")

                            async with results_lock:
                                if status == "completed":
                                    run_totals["succeeded"] += 1
                                elif status == "skipped":
                                    run_totals["succeeded"] += 1
                                elif status == "rate_limited":
                                    run_totals["rate_limited"] += 1
                                    if remaining is not None:
                                        remaining += 1
                                elif status == "deferred":
                                    if remaining is not None:
                                        remaining += 1
                                else:
                                    run_totals["failed"] += 1

                                for k in (
                                    "skipped",
                                    "deferred",
                                    "claims",
                                    "new_entities",
                                    "new_topics",
                                    "entity_links",
                                    "topic_links",
                                    "source_message_links",
                                ):
                                    run_totals[k] += stats.get(k, 0)

                                if (
                                    run_totals["succeeded"] > 0
                                    and run_totals["succeeded"] % PROGRESS_EVERY == 0
                                ):
                                    print(
                                        f"Progress: succeeded={run_totals['succeeded']} | "
                                        f"deferred={run_totals['deferred']} | "
                                        f"failed={run_totals['failed']} | "
                                        f"rate_limited={run_totals['rate_limited']} | "
                                        f"claims={run_totals['claims']}"
                                    )
                        finally:
                            queue.task_done()

                prod_task = asyncio.create_task(producer())
                worker_tasks = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
                all_tasks = [prod_task, *worker_tasks]
                try:
                    await asyncio.gather(*all_tasks)
                except Exception:
                    stop_event.set()
                    for t in all_tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*all_tasks, return_exceptions=True)
                    raise

                if stop_event.is_set():
                    exit_reason = "signal_interrupt"
                    break
                if all_done:
                    exit_reason = "all_conversations_done"
                    break
                if not quota_exhausted_event.is_set():
                    exit_reason = "limit_reached" if args.limit is not None else "batch_stopped"
                    break

                if args.sleep_on_quota_seconds > 0:
                    if not args.dry_run:
                        await progress.flush()
                        vector_index.save_disk_cache()
                    print(
                        f"[QUOTA] Daily limit/budget reached; sleeping {args.sleep_on_quota_seconds}s "
                        "before resuming..."
                    )
                    try:
                        await asyncio.wait_for(
                            stop_event.wait(),
                            timeout=float(args.sleep_on_quota_seconds),
                        )
                    except asyncio.TimeoutError:
                        pass
                    continue
                else:
                    exit_reason = "quota_or_rate_limit"
                    break
        finally:
            if not args.dry_run:
                await progress.flush()
                vector_index.save_disk_cache()
            final_summary = await progress.get_summary()
            await progress.close()
            if not args.dry_run:
                print(f"[STATE] Flushed {progress.description}")

    print("\n========================================")
    if exit_reason == "all_conversations_done":
        print("Done (all pending conversations processed)")
    else:
        print(f"Stopped early (reason={exit_reason}; remaining conversations left pending)")
    print(f"Run succeeded conversations:   {run_totals['succeeded']}")
    print(f"Run skipped (empty/short):     {run_totals['skipped']}")
    print(f"Run deferred (over context):   {run_totals['deferred']}")
    print(f"Run rate-limited (left pending):{run_totals['rate_limited']}")
    print(f"Run failed conversations:      {run_totals['failed']}")
    print(f"Run claims created:            {run_totals['claims']}")
    print(f"Run new entities created:      {run_totals['new_entities']}")
    print(f"Run new topics created:        {run_totals['new_topics']}")
    print(f"Run entity links created:      {run_totals['entity_links']}")
    print(f"Run topic links created:       {run_totals['topic_links']}")
    print(f"Run source msg links:          {run_totals['source_message_links']}")
    print(
        f"Cumulative state:              completed={final_summary['completed']:,}, "
        f"skipped={final_summary['skipped']:,}, deferred={final_summary['deferred']:,}, "
        f"failed={final_summary['failed']:,}"
    )
    print("========================================")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract claims/entities/topics using ParsBERT NER + Diba-Embed Top-N retrieval "
            "and Google AI Studio Gemma 4 26B."
        )
    )
    parser.add_argument("-u", "--url", type=str, default=API_URL)
    parser.add_argument("-k", "--api-key", type=str, default=API_KEY)
    parser.add_argument("-m", "--model", type=str, default=MODEL)
    parser.add_argument(
        "--auth-header",
        choices=["bearer", "x-api-key", "both"],
        default=AUTH_HEADER_MODE,
    )
    parser.add_argument("--reasoning-effort", type=str, default=REASONING_EFFORT)
    parser.add_argument("--env-file", type=str, default=None)

    parser.add_argument("-c", "--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("-b", "--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--conversation-id", dest="conversation_ids", type=int, action="append")
    parser.add_argument("--start-after-id", type=int, default=0)

    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT)
    parser.add_argument(
        "--response-format",
        choices=["auto", "json_schema", "json_object", "none"],
        default=DEFAULT_RESPONSE_FORMAT,
    )

    parser.add_argument("--rpm-limit", type=int, default=DEFAULT_RPM_LIMIT)
    parser.add_argument("--tpm-limit", type=int, default=DEFAULT_TPM_LIMIT)
    parser.add_argument("--max-requests", type=int, default=DEFAULT_MAX_REQUESTS)
    parser.add_argument(
        "--sleep-on-quota-seconds",
        type=int,
        default=DEFAULT_SLEEP_ON_QUOTA_SECONDS,
    )

    parser.add_argument("--max-context-window", type=int, default=DEFAULT_MAX_CONTEXT_WINDOW)
    parser.add_argument("--reserve-output-tokens", type=int, default=DEFAULT_RESERVE_OUTPUT_TOKENS)
    parser.add_argument(
        "--context-headroom-ratio",
        type=float,
        default=DEFAULT_CONTEXT_HEADROOM_RATIO,
    )

    parser.add_argument("--top-n-entities", type=int, default=DEFAULT_TOP_N_ENTITIES)
    parser.add_argument("--ner-url", type=str, default=DEFAULT_NER_SERVICE_URL)
    parser.add_argument("--diba-embed-url", type=str, default=DEFAULT_DIBA_EMBED_URL)
    parser.add_argument("--diba-embed-batch-size", type=int, default=DEFAULT_DIBA_EMBED_BATCH_SIZE)
    parser.add_argument(
        "--local-retrieval-concurrency",
        type=int,
        default=DEFAULT_LOCAL_RETRIEVAL_CONCURRENCY,
    )

    parser.add_argument(
        "--state-backend",
        choices=["auto", "redis", "file", "both"],
        default=DEFAULT_STATE_BACKEND,
    )
    parser.add_argument("--redis-url", type=str, default=REDIS_URL)
    parser.add_argument("--redis-prefix", type=str, default=REDIS_PREFIX)
    parser.add_argument("--checkpoint-file", type=str, default=DEFAULT_CHECKPOINT_FILE)
    parser.add_argument("--journal-file", type=str, default=DEFAULT_JOURNAL_FILE)
    parser.add_argument("--embed-cache-file", type=str, default=DEFAULT_EMBED_CACHE_FILE)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)

    parser.add_argument("--db-url", type=str, default=None)
    parser.add_argument("--reprocess", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


async def app() -> None:
    args = parse_args()
    await init_tortoise_with_retry(args.db_url)
    try:
        await main(args)
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(app())
