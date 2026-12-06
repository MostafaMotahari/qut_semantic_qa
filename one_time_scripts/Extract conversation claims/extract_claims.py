"""
Extract conversation claims, entities, and topics via an OpenAI-compatible endpoint.

Description:
    Iterates over `Conversation` records in PostgreSQL, builds a chronological
    turn-indexed transcript per conversation, and calls a standard OpenAI
    `/v1/chat/completions` endpoint using structured JSON input and structured JSON
    output.

    For every conversation, the prompt supplies the complete current database
    catalog of `ConversationEntity` and `ConversationTopic` records so the model
    reuses existing records whenever possible or proposes new open-ended entries
    (`snake_case` topic slugs such as `exam_difficulty`, and canonical entity names).

    Progress is persisted per conversation inside PostgreSQL transactions and
    tracked non-sequentially via Redis sets (`processed_ids`, `failed_ids`,
    `deferred_context`) or a crash-safe local checkpoint (`extraction_checkpoint.json`
    + `extraction_journal.jsonl`), so runs with `--max-context-window` deferring
    oversized conversations can be resumed seamlessly with a larger-context model.

Usage:
    # Pass 1: Process conversations whose prompt fits inside 10,000 tokens (Redis tracks completed IDs):
    python "one_time_scripts/Extract conversation claims/extract_claims.py" \\
        --url https://api.openai.com/v1 \\
        --model gpt-4o-mini \\
        --api-key "sk-..." \\
        --max-context-window 10000

    # Pass 2: Switch to a larger-context model; already-processed IDs in Redis are skipped automatically:
    python "one_time_scripts/Extract conversation claims/extract_claims.py" \\
        --url https://api.openai.com/v1 \\
        --model gpt-4o \\
        --api-key "sk-..." \\
        --max-context-window 128000

    # Dry-run on 3 conversations with verbose request/response debug output:
    python "one_time_scripts/Extract conversation claims/extract_claims.py" \\
        --limit 3 --dry-run --verbose

    # Retry only conversations that previously failed:
    python "one_time_scripts/Extract conversation claims/extract_claims.py" --retry-failed
"""

import argparse
import asyncio
import copy
from datetime import datetime, timezone
import json
import os
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import aiohttp
from pydantic import BaseModel, Field, field_validator
from tortoise import Tortoise
from tortoise.transactions import in_transaction

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional convenience dependency
    load_dotenv = None

try:
    import redis.asyncio as aioredis
except ImportError:  # pragma: no cover - optional if only using file checkpoint backend
    aioredis = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
BACKEND_DIR = PROJECT_ROOT / "client" / "backend"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from offline_pipeline.prompt_spec import (  # noqa: E402
    ARABIC_TO_PERSIAN,
    CODE_FENCE_RE,
    CONTEXT_OVERFLOW_MARKERS,
    EXTRACTION_JSON_SCHEMA,
    MIN_CONVERSATION_CHARS,
    MULTI_UNDERSCORE_RE,
    SLUG_SEPARATOR_RE,
    SYSTEM_PROMPT,
    WHITESPACE_RE,
    build_turn_map_and_blocks,
    chain_conversation_messages,
    clamp_confidence,
    compute_effective_prompt_limit,
    estimate_payload_tokens,
    estimate_text_tokens,
    extract_json_dict_from_completion,
    is_context_length_error,
    map_source_turns_to_message_ids,
    normalize_lookup_key,
    normalize_persian_text,
    normalize_topic_slug,
    remove_invisible_characters,
)
from database import TORTOISE_ORM  # noqa: E402
from src.models import (  # noqa: E402
    ConversationClaim,
    ConversationEntity,
    ConversationEntityClaim,
    ConversationTopic,
    ConversationTopicClaim,
    Message,
)


def _load_default_env_files(explicit_env_file: str | None = None) -> None:
    """Load optional `.env` files without overriding already-set shell variables."""
    if load_dotenv is None:
        return
    if explicit_env_file:
        load_dotenv(dotenv_path=explicit_env_file, override=True)
        return
    for candidate in (SCRIPT_DIR / ".env", BACKEND_DIR / ".env", PROJECT_ROOT / ".env"):
        if candidate.exists():
            load_dotenv(dotenv_path=candidate, override=False)


def _preparse_env_file(argv: list[str] | None = None) -> str | None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env-file", type=str, default=None)
    known, _ = pre.parse_known_args(argv)
    return known.env_file


_load_default_env_files(_preparse_env_file())


# ============================================================
# Configuration (Edit directly here, use .env / Env Vars, or pass -u / -m / -k)
# Priority: CLI flags (--url / --model / --api-key) > .env / Env Vars > Defaults below
# ============================================================

API_URL = os.getenv(
    "OPENAI_API_URL",
    os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8200/v1/chat/completions"),
)
API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("OPENAI_MODEL", "general")
AUTH_HEADER_MODE = os.getenv("OPENAI_AUTH_HEADER", "bearer")  # bearer | x-api-key | both

DEFAULT_CONCURRENCY = int(os.getenv("EXTRACTION_CONCURRENCY", "1"))
DEFAULT_BATCH_SIZE = int(os.getenv("EXTRACTION_BATCH_SIZE", "50"))
DEFAULT_TEMPERATURE = float(os.getenv("EXTRACTION_TEMPERATURE", "0.1"))
DEFAULT_MAX_TOKENS = int(os.getenv("EXTRACTION_MAX_TOKENS", "4096"))
DEFAULT_RESPONSE_FORMAT = os.getenv("EXTRACTION_RESPONSE_FORMAT", "json_schema")

_ENV_MAX_CONTEXT = os.getenv("EXTRACTION_MAX_CONTEXT_WINDOW", "").strip()
DEFAULT_MAX_CONTEXT_WINDOW: int | None = int(_ENV_MAX_CONTEXT) if _ENV_MAX_CONTEXT else None
_ENV_RESERVE_OUTPUT = os.getenv("EXTRACTION_RESERVE_OUTPUT_TOKENS", "").strip()
DEFAULT_RESERVE_OUTPUT_TOKENS: int | None = int(_ENV_RESERVE_OUTPUT) if _ENV_RESERVE_OUTPUT else None
DEFAULT_CONTEXT_HEADROOM_RATIO = float(os.getenv("EXTRACTION_CONTEXT_HEADROOM_RATIO", "0.15"))

DEFAULT_STATE_BACKEND = os.getenv("EXTRACTION_STATE_BACKEND", "auto")  # auto | redis | file | both
REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
REDIS_PREFIX = os.getenv("REDIS_PREFIX", "qut_claim_extraction")

DEFAULT_CHECKPOINT_FILE = str(SCRIPT_DIR / "extraction_checkpoint.json")
DEFAULT_JOURNAL_FILE = str(SCRIPT_DIR / "extraction_journal.jsonl")
DEFAULT_CHECKPOINT_EVERY = int(os.getenv("EXTRACTION_CHECKPOINT_EVERY", "1"))

REQUEST_TIMEOUT = int(os.getenv("EXTRACTION_TIMEOUT", "120"))
MAX_RETRIES = 3
RETRY_DELAY = 2.0
PROGRESS_EVERY = 25
PRINT_API_ERRORS = True


# ============================================================
# Structured Output Models (Pydantic)
# (Prompt/schema/normalizers/token estimators live in offline_pipeline.prompt_spec)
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
class CatalogSnapshot:
    entities: list[dict[str, Any]]
    topics: list[dict[str, Any]]


@dataclass
class CatalogCache:
    """Thread/async-safe cache mirroring `ConversationEntity` and `ConversationTopic`."""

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

    def snapshot(self) -> CatalogSnapshot:
        """Return compact JSON-serializable copies of all current entities and topics."""
        entities = [
            {
                "id": e["id"],
                "canonical_name": e["canonical_name"],
                "entity_type": e.get("entity_type"),
                "description": e.get("description"),
            }
            for e in self.entities_by_id.values()
        ]
        topics = [
            {
                "id": t["id"],
                "name": t["name"],
                "description": t.get("description"),
                "parent_id": t.get("parent_id"),
            }
            for t in self.topics_by_id.values()
        ]
        return CatalogSnapshot(entities=entities, topics=topics)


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

RunOutcomeStatus = Literal["completed", "skipped", "deferred", "failed"]


def _empty_totals() -> dict[str, int]:
    return {
        "succeeded": 0,
        "skipped": 0,
        "deferred": 0,
        "failed": 0,
        "claims": 0,
        "new_entities": 0,
        "new_topics": 0,
        "entity_links": 0,
        "topic_links": 0,
        "source_message_links": 0,
    }


class ProgressStore(Protocol):
    """Abstract progress store supporting non-sequential conversation tracking."""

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
    """
    File-based progress store with atomic JSON checkpoints and JSONL recovery.

    - Writes primary checkpoint via `.tmp` -> `fsync` -> `.bak` -> `os.replace`.
    - Tracks `completed_ids`, `skipped_ids`, `deferred_ids`, and `failed_ids` as sets/maps
      so non-sequential passes (e.g. deferring oversized conversations) never miss items.
    """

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
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Checkpoint root is not a JSON object")
            self._apply_payload(data)
            return True
        except Exception as exc:
            print(f"[WARNING] Could not load checkpoint {path}: {exc}")
            return False

    def _replay_journal(self) -> int:
        """Replay valid JSONL lines, ignoring any corrupted/partial line."""
        if not self.journal_path.exists():
            return 0

        replayed = 0
        corrupted_lines = 0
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
                    corrupted_lines += 1
                    print(
                        f"[WARNING] Ignoring corrupted journal line #{line_num} "
                        f"in {self.journal_path}"
                    )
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

        if corrupted_lines:
            print(
                f"[RECOVERY] Skipped {corrupted_lines} corrupted journal line(s); "
                f"replayed {replayed} valid record(s)."
            )
        return replayed

    def load(self) -> None:
        """Load checkpoint state, falling back to `.bak` and replaying `.jsonl`."""
        loaded_primary = self._try_load_json_file(self.checkpoint_path)
        if not loaded_primary and self.backup_path.exists():
            print(f"[RECOVERY] Falling back to backup checkpoint: {self.backup_path}")
            self._try_load_json_file(self.backup_path)
        self._replay_journal()

    async def initialize(self) -> None:
        self.load()

    async def close(self) -> None:
        await self.flush()

    def _append_journal_line(self, event: dict[str, Any]) -> None:
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def save_atomic(self) -> None:
        """Atomically persist checkpoint JSON with `.bak` safety backup."""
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
        return {cid for cid in conv_ids if self.should_skip_id(cid)}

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
        """Record a conversation result into the journal and flush checkpoint periodically."""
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
                if (
                    conversation_id not in self.completed_ids
                    and conversation_id not in self.skipped_ids
                ):
                    self.deferred_ids[conversation_id] = int(estimated_tokens or 0)
                    self.failed_ids.discard(conversation_id)
                self.totals["deferred"] += 1
            else:
                if (
                    conversation_id not in self.completed_ids
                    and conversation_id not in self.skipped_ids
                ):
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

    def should_skip_id(self, conversation_id: int) -> bool:
        return (
            conversation_id in self.completed_ids
            or conversation_id in self.skipped_ids
        )


class RedisProgressStore:
    """
    Redis-backed progress store for non-sequential conversation extraction passes.

    Uses Redis Sets (`processed_ids`, `skipped_empty_ids`, `failed_ids`) and Hashes
    (`deferred_context`, `failed_errors`, `stats`) so conversations deferred by
    `--max-context-window` stay unmarked and are picked up by a later stronger model.
    """

    def __init__(self, redis_url: str, prefix: str = REDIS_PREFIX) -> None:
        if aioredis is None:
            raise RuntimeError("`redis` package is not installed in the Python environment.")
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
        # Redis mutations are committed atomically per conversation via pipelines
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
            # Intentionally NOT added to processed_ids so a larger-context run picks it up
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
    """Mirror progress updates across both Redis (primary) and local file checkpoint."""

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
        redis_hits = await self.primary.filter_processed_ids(conv_ids)
        file_hits = await self.secondary.filter_processed_ids(conv_ids)
        return redis_hits | file_hits

    async def get_failed_ids(self) -> list[int]:
        r_ids = set(await self.primary.get_failed_ids())
        f_ids = set(await self.secondary.get_failed_ids())
        return sorted(r_ids | f_ids)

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
    """Instantiate and initialize the configured progress backend (`auto|redis|file|both`)."""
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

    # backend == "auto": prefer Redis when reachable, fall back cleanly to local file
    if aioredis is not None:
        redis_store = RedisProgressStore(args.redis_url, args.redis_prefix)
        try:
            await redis_store.initialize()
            return redis_store
        except Exception as exc:
            print(
                f"[WARNING] Redis unavailable at {args.redis_url} ({exc}); "
                f"falling back to local checkpoint file."
            )
            await redis_store.close()

    await file_store.initialize()
    return file_store


# ============================================================
# Transcript Strategy: Turn-Indexed Chaining (Untruncated)
# ============================================================

def build_model_input_dict(
    conversation_id: int,
    conversation_text: str,
    catalog: CatalogSnapshot,
) -> dict[str, Any]:
    """Build the structured JSON input object sent to the LLM."""
    return {
        "conversation_id": conversation_id,
        "conversation_text": conversation_text,
        "existing_entities": catalog.entities,
        "existing_topics": catalog.topics,
    }


# ============================================================
# OpenAI-Compatible Endpoint Call & Parsing
# ============================================================

def resolve_chat_completions_url(raw_url: str) -> str:
    """Normalize a base URL or full endpoint into a chat completions URL."""
    url = raw_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith(("/v1", "/openai")):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def build_chat_payload(
    model: str,
    user_input: dict[str, Any],
    temperature: float,
    max_tokens: int,
    response_format_mode: str,
) -> dict[str, Any]:
    """Construct the OpenAI `/v1/chat/completions` request JSON dict."""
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


async def call_openai_extract(
    session: aiohttp.ClientSession,
    endpoint_url: str,
    payload: dict[str, Any],
    verbose: bool = False,
) -> tuple[ConversationExtractionResult | None, str | None, str | None]:
    """
    Call `/v1/chat/completions` with a pre-built payload and validate the JSON response.

    Returns `(result, error_type, error_message)` where `error_type` is
    `None`, `"context_overflow"`, or `"api_error"`.
    """
    if verbose:
        print("\n--- [DEBUG] OpenAI Request Payload ---")
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    try:
        async with session.post(endpoint_url, json=payload) as response:
            body_text = await response.text()

            if response.status != 200:
                err = f"HTTP {response.status}: {body_text[:500]}"
                if is_context_length_error(response.status, body_text):
                    if PRINT_API_ERRORS:
                        print(f"[CONTEXT_OVERFLOW] {err}")
                    return None, "context_overflow", err
                if PRINT_API_ERRORS:
                    print(f"[ERROR] {err}")
                return None, "api_error", err

            response_json: dict[str, Any] = json.loads(body_text)
            if verbose:
                print("\n--- [DEBUG] Raw OpenAI Response ---")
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
                return validated, None, None
            except Exception as parse_exc:
                if finish_reason == "length":
                    err = (
                        f"Output truncated (finish_reason='length') before valid JSON completed: "
                        f"{parse_exc}"
                    )
                    if PRINT_API_ERRORS:
                        print(f"[ERROR] {err}")
                    return None, "api_error", err
                raise

    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        if PRINT_API_ERRORS:
            print(f"[ERROR] OpenAI call/parse exception: {err}")
        return None, "api_error", err


# ============================================================
# DB Resolution & Persistence
# ============================================================

async def _resolve_or_create_entity(
    catalog: CatalogCache,
    staged_entities: dict[int, dict[str, Any]],
    *,
    existing_entity_id: int | None,
    canonical_name: str,
    entity_type: str | None,
    description: str | None,
) -> tuple[int, bool]:
    """
    Resolve an entity to an existing DB `ConversationEntity.id` or insert a new one.

    Returns `(entity_id, was_created)`.
    `staged_entities` collects rows created inside the active transaction so the
    shared `CatalogCache` is updated only after the transaction commits.
    """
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
    return created.id, True


async def _resolve_or_create_topic(
    catalog: CatalogCache,
    staged_topics: dict[int, dict[str, Any]],
    *,
    existing_topic_id: int | None,
    name: str,
    description: str | None,
) -> tuple[int, bool]:
    """Resolve a topic to an existing DB `ConversationTopic.id` or insert a new one."""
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
) -> dict[str, int]:
    """
    Persist extracted entities, topics, claims, source messages, and confidence links atomically.

    Updates `catalog` only after the DB transaction commits successfully.
    """
    staged_entities: dict[int, dict[str, Any]] = {}
    staged_topics: dict[int, dict[str, Any]] = {}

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
                    existing_entity_id=None,
                    canonical_name=ent.canonical_name,
                    entity_type=ent.entity_type,
                    description=ent.description,
                )
                if was_created:
                    new_entities_count += 1

            # 2. Pre-create explicitly proposed new topics (pass 1: nodes)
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

            # 3. Link topic parents (pass 2: handles parent declared after child)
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

                # Deduplicate entity links per claim (keep max confidence)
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

                # Deduplicate topic links per claim (keep max confidence)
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

                # Deterministically attach source_messages M2M from validated turn indices
                resolved_msg_ids = map_source_turns_to_message_ids(
                    claim.source_turns, turn_map
                )
                source_msgs = [
                    msgs_by_id[mid] for mid in resolved_msg_ids if mid in msgs_by_id
                ]
                if source_msgs:
                    await created_claim.source_messages.add(*source_msgs)
                    source_message_links_count += len(source_msgs)

        # Commit staged new rows into shared cache only after DB commit succeeded
        for row in staged_entities.values():
            catalog.add_entity(row)
        for row in staged_topics.values():
            catalog.add_topic(row)

    return {
        "new_entities": new_entities_count,
        "new_topics": new_topics_count,
        "claims": claims_count,
        "entity_links": entity_links_count,
        "topic_links": topic_links_count,
        "source_message_links": source_message_links_count,
    }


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
    """
    Fetch a batch of conversations and build their transcript blocks.

    Returns list of `{"conversation_id": int, "blocks": list[str], "message_count": int}`.
    """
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
# Process One Conversation
# ============================================================

async def process_conversation(
    session: aiohttp.ClientSession,
    endpoint_url: str,
    model: str,
    conversation: dict[str, Any],
    catalog: CatalogCache,
    progress: ProgressStore,
    *,
    temperature: float,
    max_tokens: int,
    effective_prompt_limit: int | None,
    response_format_mode: str,
    dry_run: bool,
    verbose: bool,
) -> tuple[RunOutcomeStatus, dict[str, int]]:
    """
    Run untruncated extraction, context-window check, DB persistence, and state tracking.

    Conversations whose full prompt exceeds `effective_prompt_limit` (or triggers a
    server context-overflow error) return `"deferred"` and are NEVER marked processed,
    guaranteeing a later pass with a larger-context model picks them up without misses.
    """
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
        if verbose:
            print(f"[SKIP] conversation={conv_id} (empty/too short)")
        if not dry_run:
            await progress.record_outcome(
                conversation_id=conv_id,
                status="skipped",
                stats=skip_stats,
            )
        return "skipped", skip_stats

    extraction: ConversationExtractionResult | None = None
    last_error: str | None = None
    estimated_tokens = 0

    for attempt in range(1, MAX_RETRIES + 1):
        snapshot = catalog.snapshot()
        user_input = build_model_input_dict(conv_id, full_text, snapshot)
        payload = build_chat_payload(
            model=model,
            user_input=user_input,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format_mode=response_format_mode,
        )
        estimated_tokens = estimate_payload_tokens(payload)

        if effective_prompt_limit is not None and estimated_tokens > effective_prompt_limit:
            defer_stats = {**zero_stats, "deferred": 1}
            print(
                f"[DEFERRED] conversation={conv_id} | "
                f"est_tokens={estimated_tokens:,} > prompt_limit={effective_prompt_limit:,} "
                f"(messages={conversation['message_count']})"
            )
            if not dry_run:
                await progress.record_outcome(
                    conversation_id=conv_id,
                    status="deferred",
                    stats=defer_stats,
                    estimated_tokens=estimated_tokens,
                )
            return "deferred", defer_stats

        extraction, err_type, last_error = await call_openai_extract(
            session=session,
            endpoint_url=endpoint_url,
            payload=payload,
            verbose=verbose,
        )
        if extraction is not None:
            break

        if err_type == "context_overflow":
            defer_stats = {**zero_stats, "deferred": 1}
            print(
                f"[DEFERRED] conversation={conv_id} | "
                f"server context overflow (est_tokens={estimated_tokens:,})"
            )
            if not dry_run:
                await progress.record_outcome(
                    conversation_id=conv_id,
                    status="deferred",
                    stats=defer_stats,
                    error=last_error,
                    estimated_tokens=estimated_tokens,
                )
            return "deferred", defer_stats

        if attempt < MAX_RETRIES:
            await asyncio.sleep(RETRY_DELAY * attempt)

    if extraction is None:
        print(f"[FAILED] conversation={conv_id} after {MAX_RETRIES} attempts")
        if not dry_run:
            await progress.record_outcome(
                conversation_id=conv_id,
                status="failed",
                stats=zero_stats,
                error=last_error,
                estimated_tokens=estimated_tokens,
            )
        return "failed", zero_stats

    if dry_run:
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
            f"est_tokens={estimated_tokens:,} | "
            f"new_entities={len(extraction.new_entities)} | "
            f"new_topics={len(extraction.new_topics)} | "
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

    stats = await persist_extraction_result(
        conversation_id=conv_id,
        extraction=extraction,
        catalog=catalog,
        turn_to_message_id=turn_to_message_id,
    )
    stats["skipped"] = 0
    stats["deferred"] = 0

    await progress.record_outcome(
        conversation_id=conv_id,
        status="completed",
        stats=stats,
        estimated_tokens=estimated_tokens,
    )

    print(
        f"[SUCCESS] conversation={conv_id} | "
        f"est_tokens={estimated_tokens:,} | "
        f"claims={stats['claims']} | "
        f"new_entities={stats['new_entities']} | "
        f"new_topics={stats['new_topics']} | "
        f"entity_links={stats['entity_links']} | "
        f"topic_links={stats['topic_links']} | "
        f"source_message_links={stats['source_message_links']}"
    )
    return "completed", stats


# ============================================================
# Main Loop & Signal-Safe Checkpoint Flush
# ============================================================

def build_auth_headers(api_key: str | None, auth_header_mode: str = "bearer") -> dict[str, str]:
    """Build HTTP headers for OpenAI-compatible endpoints (`Authorization` and/or `X-API-Key`)."""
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
    """Return a non-sensitive display summary of an API key for startup logs."""
    raw = (api_key or "").strip()
    if not raw:
        return "none"
    if len(raw) <= 8:
        return f"set ({len(raw)} chars)"
    return f"set ({raw[:4]}...{raw[-4:]})"


async def main(args: argparse.Namespace) -> None:
    effective_prompt_limit = compute_effective_prompt_limit(
        max_context_window=args.max_context_window,
        max_tokens=args.max_tokens,
        reserve_output_tokens=args.reserve_output_tokens,
        headroom_ratio=args.context_headroom_ratio,
    )

    endpoint_url = resolve_chat_completions_url(args.url)
    headers = build_auth_headers(args.api_key, args.auth_header)

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(
        limit=args.concurrency,
        limit_per_host=args.concurrency,
    )

    catalog = await load_catalog_cache()
    progress = await create_progress_store(args)

    target_ids: list[int] | None = args.conversation_ids or None
    if not args.reprocess and args.retry_failed:
        target_ids = await progress.get_failed_ids()
        if not target_ids:
            print("No failed conversation IDs in progress store to retry.")
            await progress.close()
            return

    stop_requested = False

    def _request_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print(f"\n[SIGNAL {signum}] Graceful shutdown requested; finishing active batch and flushing state...")

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig, None)
        except NotImplementedError:
            pass

    print(
        f"Starting claim extraction against {endpoint_url} | "
        f"Model: {args.model} | API Key: {mask_api_key(args.api_key)} ({args.auth_header}) | "
        f"Concurrency: {args.concurrency} | Batch size: {args.batch_size} | "
        f"Response format: {args.response_format} | Dry-run: {args.dry_run}"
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
            f"effective_prompt_limit={effective_prompt_limit:,} est. tokens (no truncation)"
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
    last_conv_id = args.start_after_id
    remaining = args.limit
    skip_existing = not args.reprocess and not target_ids

    try:
        async with aiohttp.ClientSession(
            headers=headers,
            timeout=timeout,
            connector=connector,
        ) as session:
            semaphore = asyncio.Semaphore(args.concurrency)

            while not stop_requested:
                if remaining is not None and remaining <= 0:
                    break

                batch = await fetch_conversation_batch(
                    last_conv_id=last_conv_id,
                    batch_size=args.batch_size,
                    skip_existing=skip_existing,
                    target_conversation_ids=target_ids,
                )
                if not batch:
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

                async def worker(conv: dict[str, Any]) -> tuple[RunOutcomeStatus, dict[str, int]]:
                    async with semaphore:
                        return await process_conversation(
                            session=session,
                            endpoint_url=endpoint_url,
                            model=args.model,
                            conversation=conv,
                            catalog=catalog,
                            progress=progress,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                            effective_prompt_limit=effective_prompt_limit,
                            response_format_mode=args.response_format,
                            dry_run=args.dry_run,
                            verbose=args.verbose,
                        )

                results = await asyncio.gather(*(worker(c) for c in batch))

                batch_completed = 0
                batch_skipped = 0
                batch_deferred = 0
                batch_failed = 0

                for status, stats in results:
                    if status == "completed":
                        run_totals["succeeded"] += 1
                        batch_completed += 1
                    elif status == "skipped":
                        run_totals["succeeded"] += 1
                        batch_skipped += 1
                    elif status == "deferred":
                        batch_deferred += 1
                    else:
                        run_totals["failed"] += 1
                        batch_failed += 1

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

                # Deferred conversations did not consume an LLM attempt against --limit
                if remaining is not None and batch_deferred > 0:
                    remaining += batch_deferred

                if run_totals["succeeded"] > 0 and run_totals["succeeded"] % PROGRESS_EVERY == 0:
                    print(
                        f"Progress: succeeded={run_totals['succeeded']} | "
                        f"deferred={run_totals['deferred']} | "
                        f"failed={run_totals['failed']} | claims={run_totals['claims']}"
                    )

                if batch_failed > 0 and (batch_completed + batch_skipped + batch_deferred) == 0:
                    print(
                        "[WARNING] Entire batch failed. Stopping to avoid wasting requests."
                    )
                    break
    finally:
        if not args.dry_run:
            await progress.flush()
        final_summary = await progress.get_summary()
        await progress.close()
        if not args.dry_run:
            print(f"[STATE] Flushed {progress.description}")

    print("\n========================================")
    print("Done" + (" (stopped early)" if stop_requested else ""))
    print(f"Run succeeded conversations: {run_totals['succeeded']}")
    print(f"Run skipped (empty/short):   {run_totals['skipped']}")
    print(f"Run deferred (over context): {run_totals['deferred']}")
    print(f"Run failed conversations:    {run_totals['failed']}")
    print(f"Run claims created:          {run_totals['claims']}")
    print(f"Run new entities created:    {run_totals['new_entities']}")
    print(f"Run new topics created:      {run_totals['new_topics']}")
    print(f"Run entity links created:    {run_totals['entity_links']}")
    print(f"Run topic links created:     {run_totals['topic_links']}")
    print(f"Run source msg links:        {run_totals['source_message_links']}")
    print(
        f"Cumulative state:            completed={final_summary['completed']:,}, "
        f"skipped={final_summary['skipped']:,}, deferred={final_summary['deferred']:,}, "
        f"failed={final_summary['failed']:,}"
    )
    print("========================================")


# ============================================================
# Entry point & CLI Arguments
# ============================================================

def build_tortoise_config(db_url: str | None = None) -> dict[str, Any]:
    """Return Tortoise config, optionally overriding the DSN via `--db-url` or `DATABASE_URL`."""
    config = copy.deepcopy(TORTOISE_ORM)
    resolved_url = db_url or os.getenv("DATABASE_URL")
    if resolved_url:
        config["connections"]["default"] = resolved_url
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract claims, entities, and topics from Conversations via an OpenAI-compatible API."
    )
    parser.add_argument(
        "-u",
        "--url",
        type=str,
        default=API_URL,
        help=f"OpenAI base URL or /v1/chat/completions URL (default: {API_URL})",
    )
    parser.add_argument(
        "-k",
        "--api-key",
        type=str,
        default=API_KEY,
        help="API key for the OpenAI-compatible endpoint (or set OPENAI_API_KEY / .env)",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=MODEL,
        help=f"Model name to send in OpenAI payload (default: {MODEL}; or set OPENAI_MODEL / .env)",
    )
    parser.add_argument(
        "--auth-header",
        choices=["bearer", "x-api-key", "both"],
        default=AUTH_HEADER_MODE,
        help=f"Header format for API key authentication (default: {AUTH_HEADER_MODE})",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional path to a .env file defining OPENAI_API_URL, OPENAI_API_KEY, OPENAI_MODEL",
    )
    parser.add_argument(
        "-c",
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=(
            f"Concurrent requests (default: {DEFAULT_CONCURRENCY}; "
            "use 1 for strict sequential reuse of newly created entities/topics)"
        ),
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"DB conversation fetch batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of conversations to process (useful for testing/debugging)",
    )
    parser.add_argument(
        "--conversation-id",
        dest="conversation_ids",
        type=int,
        action="append",
        help="Process only specific conversation ID(s); can be passed multiple times",
    )
    parser.add_argument(
        "--start-after-id",
        type=int,
        default=0,
        help="Only fetch conversations with id > START_AFTER_ID (default: 0)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max completion tokens (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=REQUEST_TIMEOUT,
        help=f"HTTP request timeout in seconds (default: {REQUEST_TIMEOUT})",
    )
    parser.add_argument(
        "--max-context-window",
        type=int,
        default=DEFAULT_MAX_CONTEXT_WINDOW,
        help=(
            "Model max context window in tokens (e.g. 10000). Conversations whose "
            "untruncated prompt does not fit are deferred untouched for a stronger model."
        ),
    )
    parser.add_argument(
        "--reserve-output-tokens",
        type=int,
        default=DEFAULT_RESERVE_OUTPUT_TOKENS,
        help=(
            "Output tokens reserved inside --max-context-window "
            "(default: same as --max-tokens)"
        ),
    )
    parser.add_argument(
        "--context-headroom-ratio",
        type=float,
        default=DEFAULT_CONTEXT_HEADROOM_RATIO,
        help=(
            f"Safety headroom fraction subtracted from available prompt tokens to absorb "
            f"token-estimation variance (default: {DEFAULT_CONTEXT_HEADROOM_RATIO})"
        ),
    )
    parser.add_argument(
        "--response-format",
        choices=["json_schema", "json_object", "none"],
        default=DEFAULT_RESPONSE_FORMAT,
        help=f"OpenAI response_format mode (default: {DEFAULT_RESPONSE_FORMAT})",
    )
    parser.add_argument(
        "--state-backend",
        choices=["auto", "redis", "file", "both"],
        default=DEFAULT_STATE_BACKEND,
        help=(
            f"Progress store backend (default: {DEFAULT_STATE_BACKEND}; "
            "'auto' uses Redis when reachable and falls back to file checkpoint)"
        ),
    )
    parser.add_argument(
        "--redis-url",
        type=str,
        default=REDIS_URL,
        help=f"Redis connection URL for non-sequential progress tracking (default: {REDIS_URL})",
    )
    parser.add_argument(
        "--redis-prefix",
        type=str,
        default=REDIS_PREFIX,
        help=f"Redis key prefix (default: {REDIS_PREFIX})",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Ignore DB existing claims and checkpoint state to re-evaluate conversations",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Process only conversation IDs marked as failed in the checkpoint file",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=str,
        default=DEFAULT_CHECKPOINT_FILE,
        help=f"Atomic JSON checkpoint file path (default: {DEFAULT_CHECKPOINT_FILE})",
    )
    parser.add_argument(
        "--journal-file",
        type=str,
        default=DEFAULT_JOURNAL_FILE,
        help=f"Append-only JSONL recovery journal path (default: {DEFAULT_JOURNAL_FILE})",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=DEFAULT_CHECKPOINT_EVERY,
        help=f"Flush atomic JSON checkpoint every N processed conversations (default: {DEFAULT_CHECKPOINT_EVERY})",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional PostgreSQL DSN override (defaults to DATABASE_URL or database.TORTOISE_ORM)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Call the model and print extracted JSON without writing to PostgreSQL or checkpoints",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full structured request payloads and raw API responses for debugging",
    )
    return parser.parse_args()


async def app() -> None:
    args = parse_args()
    await Tortoise.init(config=build_tortoise_config(args.db_url))
    try:
        await main(args)
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(app())
