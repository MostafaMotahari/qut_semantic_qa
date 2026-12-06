"""
Shared prompt specification, normalization, transcript formatting, JSON extraction,
and file/gzip I/O helpers (100% Python standard library — zero DB or third-party deps).

Both `extract_claims.py` and the offline GPU pipeline scripts import from this module
so prompts, schema, Persian normalization, turn numbering, and response parsing stay
strictly identical across online and offline execution paths.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# ============================================================
# Shared Constants & Placeholders
# ============================================================

MIN_CONVERSATION_CHARS = 5

# Placeholders placed inside `user_prompt` JSON templates during Step 2 and
# replaced dynamically by `catalog_helpers.get_prompt(...)` during GPU inference.
ENTITIES_PLACEHOLDER = "__EXISTING_ENTITIES_PLACEHOLDER__"
TOPICS_PLACEHOLDER = "__EXISTING_TOPICS_PLACEHOLDER__"

DEFAULT_GENERATION_PARAMS: dict[str, Any] = {
    "temperature": 0.1,
    "max_tokens": 4096,
    "response_format_mode": "json_schema",
}

WHITESPACE_RE = re.compile(r"\s+")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
SLUG_SEPARATOR_RE = re.compile(r"[\s\-/]+")
MULTI_UNDERSCORE_RE = re.compile(r"_+")

ARABIC_TO_PERSIAN = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
})

# ============================================================
# Text & Slug Normalization
# ============================================================


def remove_invisible_characters(text: str) -> str:
    """Remove control/format characters while preserving Persian ZWNJ and emoji ZWJ."""
    result: list[str] = []
    for char in text:
        codepoint = ord(char)
        if codepoint in (0x200C, 0x200D):
            result.append(char)
            continue
        category = unicodedata.category(char)
        if category in ("Cc", "Cf"):
            continue
        result.append(char)
    return "".join(result)


def normalize_persian_text(text: str | None) -> str | None:
    """Normalize Persian/Arabic characters, invisible characters, and whitespace."""
    if text is None:
        return None
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(ARABIC_TO_PERSIAN)
    cleaned = remove_invisible_characters(cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_topic_slug(name: str) -> str:
    """
    Normalize a topic identifier toward lowercase `snake_case` (e.g. `exam_difficulty`).

    Preserves non-ASCII characters only as a fallback if a model failed to emit ASCII.
    """
    cleaned = unicodedata.normalize("NFKC", name).strip().lower()
    cleaned = SLUG_SEPARATOR_RE.sub("_", cleaned)
    ascii_only = re.sub(r"[^a-z0-9_]", "", cleaned)
    candidate = ascii_only if any("a" <= ch <= "z" for ch in ascii_only) else cleaned
    candidate = MULTI_UNDERSCORE_RE.sub("_", candidate).strip("_")
    return candidate[:512]


def normalize_lookup_key(text: str | None) -> str:
    """Canonical lowercase key used to deduplicate entities and topics in memory."""
    normalized = normalize_persian_text(text) or ""
    return normalized.casefold()


def clamp_confidence(value: float | None) -> float | None:
    """Clamp confidence score into [0.0, 1.0]."""
    if value is None:
        return None
    return round(max(0.0, min(1.0, float(value))), 4)


# ============================================================
# Token Estimation & Context Window Guard (No Truncation)
# ============================================================

CONTEXT_OVERFLOW_MARKERS = (
    "context length",
    "context_length_exceeded",
    "maximum context",
    "max context",
    "exceeds the context",
    "exceed_context_size",
    "too many tokens",
    "token limit",
    "prompt is too long",
    "input is too long",
    "n_ctx",
)


def estimate_text_tokens(text: str) -> int:
    """
    Conservative script-aware token estimate without requiring model tokenizers.

    - ASCII chars (JSON syntax, keys, English words): ~3.2 chars/token
    - Non-ASCII chars (Persian/Arabic script, emojis): ~1.5 chars/token
    """
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return math.ceil(ascii_chars / 3.2 + non_ascii_chars / 1.5)


def estimate_payload_tokens(payload: dict[str, Any]) -> int:
    """Estimate total input prompt tokens across messages and optional JSON schema."""
    total = 8
    for msg in payload.get("messages", []):
        total += 6
        total += estimate_text_tokens(str(msg.get("content") or ""))
    response_format = payload.get("response_format")
    if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
        schema_str = json.dumps(response_format["json_schema"], ensure_ascii=False)
        total += estimate_text_tokens(schema_str)
    return total


def compute_effective_prompt_limit(
    max_context_window: int | None,
    max_tokens: int,
    reserve_output_tokens: int | None,
    headroom_ratio: float,
) -> int | None:
    """
    Calculate the maximum allowed estimated prompt tokens for a model context window.

    Reserves output capacity (`reserve_output_tokens` or `max_tokens`) and subtracts
    a safety headroom ratio so BPE variance rarely triggers server-side overflow.
    """
    if max_context_window is None:
        return None
    if not (0.0 <= headroom_ratio < 1.0):
        raise ValueError(f"context headroom ratio must be in [0.0, 1.0), got {headroom_ratio}")

    reserved = reserve_output_tokens if reserve_output_tokens is not None else max_tokens
    available_for_prompt = max_context_window - max(0, reserved)
    if available_for_prompt <= 0:
        raise ValueError(
            f"--max-context-window ({max_context_window}) must be greater than reserved "
            f"output tokens ({reserved}). Lower --max-tokens or set --reserve-output-tokens."
        )
    return max(1, int(available_for_prompt * (1.0 - headroom_ratio)))


def is_context_length_error(status_code: int, body_text: str) -> bool:
    """Detect HTTP errors caused by prompt exceeding the server's context window."""
    if status_code not in (400, 413, 422):
        return False
    lowered = body_text.lower()
    return any(marker in lowered for marker in CONTEXT_OVERFLOW_MARKERS)


# ============================================================
# Canonical JSON Schema & System Prompt (Verbatim Source of Truth)
# ============================================================

# Explicit flat JSON Schema (no $defs/$ref) for maximum compatibility with
# OpenAI strict json_schema and OpenAI-compatible servers (vLLM, llama.cpp, etc.).
EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["new_entities", "new_topics", "claims"],
    "properties": {
        "new_entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["canonical_name", "entity_type", "description"],
                "properties": {
                    "canonical_name": {"type": "string"},
                    "entity_type": {"type": ["string", "null"]},
                    "description": {"type": ["string", "null"]},
                },
            },
        },
        "new_topics": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "name",
                    "description",
                    "parent_topic_id",
                    "parent_topic_name",
                ],
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Lowercase ASCII snake_case topic slug such as exam_difficulty.",
                    },
                    "description": {"type": ["string", "null"]},
                    "parent_topic_id": {"type": ["integer", "null"]},
                    "parent_topic_name": {
                        "type": ["string", "null"],
                        "description": "Optional parent topic slug in lowercase snake_case.",
                    },
                },
            },
        },
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "claim_text",
                    "claim_type",
                    "evidence_basis",
                    "sentiment",
                    "source_turns",
                    "entities",
                    "topics",
                ],
                "properties": {
                    "claim_text": {"type": "string"},
                    "claim_type": {
                        "type": "string",
                        "enum": [
                            "fact",
                            "opinion",
                            "experience",
                            "recommendation",
                            "warning",
                            "question",
                            "rumor",
                            "announcement",
                            "other",
                        ],
                    },
                    "evidence_basis": {"type": ["string", "null"]},
                    "sentiment": {
                        "type": "string",
                        "enum": ["positive", "negative", "neutral", "mixed"],
                    },
                    "source_turns": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "1-based turn numbers `[turn]` from conversation_text supporting this claim.",
                    },
                    "entities": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "existing_entity_id",
                                "canonical_name",
                                "entity_type",
                                "confidence",
                            ],
                            "properties": {
                                "existing_entity_id": {"type": ["integer", "null"]},
                                "canonical_name": {"type": "string"},
                                "entity_type": {"type": ["string", "null"]},
                                "confidence": {"type": "number"},
                            },
                        },
                    },
                    "topics": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "existing_topic_id",
                                "topic_name",
                                "confidence",
                            ],
                            "properties": {
                                "existing_topic_id": {"type": ["integer", "null"]},
                                "topic_name": {"type": "string"},
                                "confidence": {"type": "number"},
                            },
                        },
                    },
                },
            },
        },
    },
}

SYSTEM_PROMPT = """You are a precision knowledge-graph & claim extraction engine specialized in QUT (Qom University of Technology / دانشگاه صنعتی قم) student Telegram group chats.

Messages are mostly informal Persian (sometimes mixed with English terms, Finglish, slang, abbreviations, replies, and forwarded channel posts).

## 1. Input Format
You will receive a single JSON object containing:
- `conversation_id`: Integer ID of the conversation thread.
- `conversation_text`: Chronological transcript formatted as turns `[turn | timestamp | sender | optional reply]: text`.
- `existing_entities`: Complete list of entities currently stored in PostgreSQL (`id`, `canonical_name`, `entity_type`, `description`).
- `existing_topics`: Complete list of topics currently stored in PostgreSQL (`id`, `name`, `description`, `parent_id`).

## 2. Core Extraction Objectives
Read the ENTIRE conversation carefully—resolving pronouns, implicit references, and `reply to [N]` chains across turns—and extract:
1. **Atomic Claims (`claims`)**: Standalone, informative assertions made in the conversation.
2. **Entity Links (`claims[i].entities`)**: Specific entities the claim is about, reusing `existing_entities` or creating new entries in `new_entities`.
3. **Topic Links (`claims[i].topics`)**: Structured `snake_case` topics describing what aspect the claim addresses, reusing `existing_topics` or creating new entries in `new_topics`.

## 3. Topic Taxonomy Rules (CRITICAL — Open-Ended `snake_case` Slugs)
- EVERY topic `name` (in both `new_topics` and `claims[].topics[].topic_name`) MUST be a concise, lowercase ASCII **`snake_case`** identifier (2–4 words, matching `^[a-z][a-z0-9_]*$`). NEVER write Persian words or spaces in topic `name`.
- Representative examples of good topic slugs:
  - Courses & Teaching: `teaching_quality`, `exam_difficulty`, `grading_fairness`, `attendance_policy`, `homework_workload`, `project_requirements`, `course_prerequisites`, `course_resources`, `ta_support`, `midterm_format`, `final_exam_format`, `professor_strictness`, `professor_responsiveness`, `office_hours`
  - Registration & Admin: `add_drop_registration`, `course_capacity`, `prerequisite_waiver`, `tuition_fees`, `golestan_system`, `exam_schedule`, `graduation_requirements`, `military_service_exemption`
  - Campus & Facilities: `dormitory_quality`, `cafeteria_food`, `campus_wifi`, `transportation_shuttle`, `lab_facilities`, `library_hours`, `student_clubs`
- **Reuse before creating**: Always scan `existing_topics` first. If an existing topic already covers the same concept (even with slightly different phrasing), reuse its exact `id` (`existing_topic_id`) and `name` (`topic_name`). Do NOT create synonyms like `difficulty_of_exam` if `exam_difficulty` already exists.
- **Hierarchy (`parent_topic_id` / `parent_topic_name`)**: When creating a new topic, attach it to a broader parent topic if natural (e.g., `exam_difficulty` -> parent `exams`; `dormitory_quality` -> parent `campus_facilities`). Set `parent_topic_id` if the parent is in `existing_topics`, or `parent_topic_name` if the parent is newly created in `new_topics` (or also existing); otherwise set both to `null`.
- Put a concise Persian explanation of what the topic represents in `description`.

## 4. Entity Rules (Open-Ended Canonical Entities)
- Extract concrete named entities: professors, courses, departments, university systems/portals, buildings, offices, events, organizations, or named policies.
- **Reuse before creating**: Always check `existing_entities` first. Resolve informal references (e.g., "فیروزی", "استاد فیروزی", "دکتر فیروزی") to the matching existing entity's exact `id` (`existing_entity_id`) and `canonical_name`.
- For genuinely new entities, add them to `new_entities` with a clean Persian `canonical_name` (keeping English technical terms/abbreviations if standard, e.g., `دکتر فیروزی`, `مدار منطقی`, `سامانه گلستان`, `دانشکده برق`), a lowercase `entity_type`, and a short Persian `description`.
- Allowed `entity_type` categories: `professor`, `course`, `department`, `staff`, `person`, `office`, `system`, `location`, `organization`, `event`, `policy`, `other`.

## 5. Claim, Categorical Sentiment, Claim Type & Confidence Rules
- **What to extract**: Extract facts, shared personal experiences, opinions/evaluations, recommendations, warnings, confirmed announcements, and rumors.
- **What to SKIP**: Pure greetings ("سلام", "صبح بخیر"), empty banter/laughter, emojis/stickers without substance, and standalone unanswered questions unless the question itself asserts a concrete fact or premise. If nothing informative exists, return `{"new_entities": [], "new_topics": [], "claims": []}`.
- **Self-contained `claim_text` (in Persian)**: Each claim MUST make complete sense on its own outside the chat. Explicitly name the subject resolved from earlier turns (e.g., instead of "خیلی سخته ولی نمره میده", write "امتحان درس مدار منطقی با دکتر فیروزی بسیار سخت است، اما نمره‌دهی ایشان منصفانه و همراه با ارفاق است."—or split into separate atomic claims when distinct subjects/sentiments are clearer).
- **No hallucination**: State ONLY what is supported by the conversation. Preserve uncertainty/hedging if speakers are unsure ("به گفته یکی از دانشجویان...").
- **`evidence_basis` (in Persian)**: Cite the supporting turn number(s) and key phrase(s), e.g. `طبق پیام [2] (سارا): «امتحانش سخته» و پیام [3] (رضا): «تهش با ارفاق نمره میده»`.
- **`source_turns` (list of integers)**: Exact 1-based `[turn]` number(s) from `conversation_text` that directly state or provide essential context for the claim (for example, `[1, 2]` when turn `[1]` identifies the professor/course and turn `[2]` states the experience/opinion). Use `[]` only if no specific turn can be attributed.
- **Categorical `sentiment`** (MUST be strictly one of):
  - `"positive"`: Praise, favorable experience, recommendation, positive outcome.
  - `"negative"`: Criticism, complaint, difficulty/problem warning, dissatisfaction.
  - `"neutral"`: Purely factual info, schedules, rules, or observations without positive/negative evaluation.
  - `"mixed"`: A single claim explicitly combines contrasting positive and negative evaluations that belong together (e.g. great teaching vs very hard exam). Prefer splitting into separate positive/negative atomic claims when they concern distinct topics (e.g. `teaching_quality` vs `exam_difficulty`).
- **Categorical `claim_type`** (MUST be strictly one of):
  - `"fact"`, `"opinion"`, `"experience"`, `"recommendation"`, `"warning"`, `"question"`, `"rumor"`, `"announcement"`, `"other"`.
- **Link `confidence`** (`0.0` to `1.0`):
  - `0.90–1.00`: Entity/topic is explicitly stated and central to the claim.
  - `0.70–0.89`: Strongly implied by the turn or reply chain.
  - `0.40–0.69`: Secondary or mildly implicit connection.

## 6. Worked Example
Suppose input has `existing_entities: [{"id": 7, "canonical_name": "دکتر فیروزی", "entity_type": "professor", "description": "استاد دانشکده برق"}]` and `existing_topics: [{"id": 3, "name": "teaching_quality", "description": "کیفیت تدریس و انتقال مفاهیم در کلاس", "parent_id": null}]`, and `conversation_text`:
`[1 | 2026-09-29 10:00 | علی]: بچه‌ها فیروزی برای مدار منطقی چطوره؟`
`[2 | 2026-09-29 10:02 | سارا | reply to [1]]: تدریسش عالیه ولی امتحان پایان ترمش واقعا سخته.`

Expected JSON output:
```json
{
  "new_entities": [
    {
      "canonical_name": "مدار منطقی",
      "entity_type": "course",
      "description": "درس تخصصی مهندسی برق و کامپیوتر"
    }
  ],
  "new_topics": [
    {
      "name": "exam_difficulty",
      "description": "میزان سختی و سبک سوالات امتحانات درس",
      "parent_topic_id": null,
      "parent_topic_name": null
    }
  ],
  "claims": [
    {
      "claim_text": "تدریس دکتر فیروزی در درس مدار منطقی کیفیت بسیار بالایی دارد.",
      "claim_type": "opinion",
      "evidence_basis": "طبق پیام [2] (سارا) در پاسخ به سوال [1] درباره مدار منطقی: «تدریسش عالیه».",
      "sentiment": "positive",
      "source_turns": [1, 2],
      "entities": [
        {"existing_entity_id": 7, "canonical_name": "دکتر فیروزی", "entity_type": "professor", "confidence": 0.98},
        {"existing_entity_id": null, "canonical_name": "مدار منطقی", "entity_type": "course", "confidence": 0.92}
      ],
      "topics": [
        {"existing_topic_id": 3, "topic_name": "teaching_quality", "confidence": 0.97}
      ]
    },
    {
      "claim_text": "امتحان پایان‌ترم درس مدار منطقی با دکتر فیروزی بسیار سخت است.",
      "claim_type": "experience",
      "evidence_basis": "طبق پیام [2] (سارا): «امتحان پایان ترمش واقعا سخته».",
      "sentiment": "negative",
      "source_turns": [1, 2],
      "entities": [
        {"existing_entity_id": 7, "canonical_name": "دکتر فیروزی", "entity_type": "professor", "confidence": 0.98},
        {"existing_entity_id": null, "canonical_name": "مدار منطقی", "entity_type": "course", "confidence": 0.92}
      ],
      "topics": [
        {"existing_topic_id": null, "topic_name": "exam_difficulty", "confidence": 0.96}
      ]
    }
  ]
}
```

Return ONLY valid JSON conforming strictly to the schema."""

# ============================================================
# Transcript Formatting & Deterministic Turn Mapping
# ============================================================


def _format_poll_summary(poll: Any) -> str:
    """Format a Telegram poll JSON object into a compact inline hint."""
    if not isinstance(poll, dict):
        return ""
    question = str(poll.get("question") or "").strip()
    answers = poll.get("answers") or []
    options = []
    if isinstance(answers, list):
        for ans in answers[:6]:
            if isinstance(ans, dict) and ans.get("text"):
                options.append(str(ans["text"]).strip())
    if not question and not options:
        return ""
    opt_part = f" | options: {', '.join(options)}" if options else ""
    return f" [Poll: {question}{opt_part}]"


def build_turn_map_and_blocks(
    messages: list[dict[str, Any]],
) -> tuple[list[str], dict[int, int]]:
    """
    Build chronological turn-indexed transcript blocks plus a deterministic
    `{turn_number: message_id}` lookup map.

    Matches `extract_claims.py` verbatim:
      - Filters out empty messages before assigning 1-based turns `[1]`, `[2]`, ...
      - Excludes reaction counts (reserved for downstream reranking)
      - Renders timestamp, speaker (`user.title` or `forwarded_from`), optional
        forwarded marker, and `reply to [N]` / `reply to [external]`.
    """
    non_empty_msgs: list[dict[str, Any]] = []
    id_to_turn: dict[int, int] = {}
    turn_to_message_id: dict[int, int] = {}

    for msg in messages:
        raw_text = (msg.get("text") or msg.get("normalized_text") or "").strip()
        poll_hint = _format_poll_summary(msg.get("poll"))
        if not raw_text and not poll_hint:
            continue
        turn_idx = len(non_empty_msgs) + 1
        msg_id = int(msg["message_id"])
        id_to_turn[msg_id] = turn_idx
        turn_to_message_id[turn_idx] = msg_id
        non_empty_msgs.append(msg)

    blocks: list[str] = []
    for turn_idx, msg in enumerate(non_empty_msgs, 1):
        msg_id = int(msg["message_id"])
        date_val = msg.get("date")
        date_str = (
            date_val.strftime("%Y-%m-%d %H:%M")
            if hasattr(date_val, "strftime")
            else str(date_val or "-")
        )
        sender = (
            msg.get("sender_name")
            or msg.get("forwarded_from")
            or f"User #{msg_id}"
        )
        forwarded_from = (msg.get("forwarded_from") or "").strip()
        fwd_tag = (
            f" | forwarded from: {forwarded_from}"
            if forwarded_from and forwarded_from != sender
            else ""
        )

        reply_to = msg.get("reply_to_message_id")
        if reply_to:
            reply_turn = id_to_turn.get(int(reply_to))
            reply_tag = (
                f" | reply to [{reply_turn}]"
                if reply_turn is not None
                else " | reply to [external]"
            )
        else:
            reply_tag = ""

        raw_text = (msg.get("text") or msg.get("normalized_text") or "").strip()
        poll_hint = _format_poll_summary(msg.get("poll"))
        body = f"{raw_text}{poll_hint}".strip()
        indented_body = body.replace("\n", "\n    ")

        blocks.append(
            f"[{turn_idx} | {date_str} | {sender}{fwd_tag}{reply_tag}]: "
            f"{indented_body}"
        )

    return blocks, turn_to_message_id


def chain_conversation_messages(messages: list[dict[str, Any]]) -> list[str]:
    """Return formatted chronological turn-indexed blocks for a conversation."""
    blocks, _ = build_turn_map_and_blocks(messages)
    return blocks


def map_source_turns_to_message_ids(
    source_turns: list[int],
    turn_to_message_id: dict[int, int],
) -> list[int]:
    """
    Deterministically map 1-based LLM `source_turns` to valid `Message.id`s.

    Invalid/out-of-range turn numbers are silently dropped; duplicates preserve order.
    """
    resolved: list[int] = []
    seen: set[int] = set()
    for turn in source_turns:
        msg_id = turn_to_message_id.get(turn)
        if msg_id is not None and msg_id not in seen:
            seen.add(msg_id)
            resolved.append(msg_id)
    return resolved


# ============================================================
# Prompt Template Builders & Completion JSON Extractor
# ============================================================


def build_response_format_dict() -> dict[str, Any]:
    """Return the exact OpenAI strict `response_format` payload dictionary."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "conversation_claim_extraction",
            "strict": True,
            "schema": EXTRACTION_JSON_SCHEMA,
        },
    }


def build_user_prompt_template(conversation_id: int, conversation_text: str) -> str:
    """
    Build the JSON-formatted `user_prompt` string with entity/topic placeholders.

    Notice: When `catalog_helpers.get_prompt(...)` replaces the placeholders using
    2-space nested indentation, the resulting string is byte-for-byte identical to
    `json.dumps(build_model_input_dict(...), ensure_ascii=False, indent=2)`.
    """
    payload = {
        "conversation_id": int(conversation_id),
        "conversation_text": conversation_text,
        "existing_entities": ENTITIES_PLACEHOLDER,
        "existing_topics": TOPICS_PLACEHOLDER,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _strip_code_fences_and_parse_json(raw_text: str) -> dict[str, Any]:
    """Strip optional markdown code fences and parse the outermost JSON object."""
    cleaned = raw_text.strip()
    fence_match = CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
        else:
            raise

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from model, got {type(parsed).__name__}")
    return parsed


def extract_json_dict_from_completion(response_data: dict[str, Any]) -> dict[str, Any]:
    """Extract and decode the JSON object from an OpenAI chat completion response."""
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"Missing 'choices' in API response: {response_data}")

    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError(f"Missing 'message' in first choice: {choices[0]}")

    if message.get("refusal"):
        raise ValueError(f"Model refused request: {message['refusal']}")

    content = message.get("content")
    if content is None:
        raise ValueError(f"Empty 'content' in model response: {message}")

    if isinstance(content, dict):
        return content

    return _strip_code_fences_and_parse_json(str(content))


def parse_model_response_payload(raw_response: Any) -> dict[str, Any]:
    """
    Normalize a saved model response into an extraction JSON dict.

    Supports:
      - Already-parsed extraction dict (`{"new_entities": ..., "new_topics": ..., "claims": ...}`)
      - Full OpenAI `/v1/chat/completions` response dict (`{"choices": [...]}`)
      - Raw JSON / code-fenced JSON string (either full completion or direct extraction JSON)
    """
    if isinstance(raw_response, str):
        raw_response = _strip_code_fences_and_parse_json(raw_response)

    if not isinstance(raw_response, dict):
        raise ValueError(
            f"Unsupported model response type {type(raw_response).__name__}; expected dict or JSON str"
        )

    if "choices" in raw_response:
        return extract_json_dict_from_completion(raw_response)

    return raw_response


# ============================================================
# File & Transparent Gzip I/O Helpers
# ============================================================


def is_gzip_path(path: str | Path) -> bool:
    """Return True if path uses a `.gz` suffix."""
    return str(path).lower().endswith(".gz")


@contextmanager
def open_text_read(path: str | Path) -> Iterator[Any]:
    """Open UTF-8 text file transparently handling `.gz` compression."""
    p = Path(path)
    if is_gzip_path(p):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            yield fh
    else:
        with open(p, "r", encoding="utf-8") as fh:
            yield fh


@contextmanager
def open_text_write(path: str | Path) -> Iterator[Any]:
    """Write UTF-8 text via a temporary sibling file and atomic `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        if is_gzip_path(target):
            with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as fh:
                yield fh
                fh.flush()
        else:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                yield fh
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def read_json_file(path: str | Path) -> Any:
    """Read a JSON or `.json.gz` file."""
    with open_text_read(path) as fh:
        return json.load(fh)


def write_json_atomic(
    path: str | Path,
    data: Any,
    *,
    minified: bool = False,
) -> None:
    """Atomically write JSON or `.json.gz` (minified or 2-space indented)."""
    with open_text_write(path) as fh:
        if minified:
            json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
