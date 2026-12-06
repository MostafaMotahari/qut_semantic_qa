"""
Step 3 (GPU / Target Machine): Importable catalog & prompt helper module.

Exposes the exact 3 public functions requested for the remote inference workflow
(100% pure Python stdlib — zero DB or third-party dependencies):

  1. `get_prompt(prompt_template, entities_path, topics_path)`
  2. `create_entity(entities_path, canonical_name, entity_type=None, description=None)`
  3. `create_topic(topics_path, name, description=None, parent_topic_id=None, parent_topic_name=None, parent_id=None)`

================================================================================
NOTES FOR FUTURE JUPYTER INFERENCE SCRIPT (KEEP EXACT PARITY WITH extract_claims.py):
================================================================================
1. Sequential Catalog Evolution:
   Process conversations strictly sequentially (`concurrency = 1`) when newly created
   entities/topics must be visible to subsequent prompts via `get_prompt(...)`.
2. Context Window Guard (No Truncation):
   Never truncate `conversation_text`. Before inference on the filled prompt, if enforcing
   a model context window limit, estimate prompt tokens with `prompt_spec.estimate_payload_tokens`
   + `prompt_spec.compute_effective_prompt_limit` (and catch server context-overflow errors
   via `prompt_spec.is_context_length_error`); defer oversized conversations instead of splitting.
3. Updating `entities.json` & `topics.json` After Each Model Response:
   Follow the exact ordering of `extract_claims.persist_extraction_result`:
     a) First loop over `extraction["new_entities"]`:
        call `create_entity(entities_path, canonical_name=e["canonical_name"], entity_type=e.get("entity_type"), description=e.get("description"))`
     b) Two-pass topic creation over `extraction["new_topics"]` (so child topics declared
        before parents still get their `parent_id` linked):
        - Pass 1: call `create_topic(topics_path, name=t["name"], description=t.get("description"))`
        - Pass 2: call `create_topic(topics_path, name=t["name"], parent_topic_id=t.get("parent_topic_id"), parent_topic_name=t.get("parent_topic_name"))`
     c) Fallback safety: loop over `extraction["claims"]`:
        - For each entity ref in `claim["entities"]`: if `existing_entity_id` is None (or not
          present in current catalog) and it was not already created in `new_entities`, call
          `create_entity(entities_path, canonical_name=ref["canonical_name"], entity_type=ref.get("entity_type"), description=None)`
        - For each topic ref in `claim["topics"]`: if `existing_topic_id` is None (or not
          present in current catalog), call `create_topic(topics_path, name=ref["topic_name"], description=None)`
4. Output Response Format Saved For Step 4 (`4_restore_to_db.py`):
   Append one JSON line per processed conversation to `responses.jsonl`:
     `{"conversation_id": conv_id, "response": raw_or_parsed_response}`
   Then copy `responses.jsonl`, `entities.json`, and `topics.json` back to the DB machine.
================================================================================
"""

from __future__ import annotations

import copy as _copy
import json as _json
import sys as _sys
import threading as _threading
from pathlib import Path as _Path
from typing import Any as _Any

_PIPELINE_DIR = _Path(__file__).resolve().parent
if str(_PIPELINE_DIR) not in _sys.path:
    _sys.path.insert(0, str(_PIPELINE_DIR))

from prompt_spec import (  # noqa: E402
    ENTITIES_PLACEHOLDER as _ENTITIES_PLACEHOLDER,
    TOPICS_PLACEHOLDER as _TOPICS_PLACEHOLDER,
    normalize_lookup_key as _normalize_lookup_key,
    normalize_persian_text as _normalize_persian_text,
    normalize_topic_slug as _normalize_topic_slug,
    read_json_file as _read_json_file,
    write_json_atomic as _write_json_atomic,
)

__all__ = ["get_prompt", "create_entity", "create_topic"]

_LOCKS_GUARD = _threading.Lock()
_FILE_LOCKS: dict[_Path, _threading.Lock] = {}


def _get_lock_for_path(path: str | _Path) -> _threading.Lock:
    resolved = _Path(path).resolve()
    with _LOCKS_GUARD:
        lock = _FILE_LOCKS.get(resolved)
        if lock is None:
            lock = _threading.Lock()
            _FILE_LOCKS[resolved] = lock
        return lock


def _load_catalog_list(path: str | _Path) -> list[dict[str, _Any]]:
    p = _Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    data = _read_json_file(p)
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in catalog file {p}, got {type(data).__name__}")
    return data


def _serialize_entity_for_prompt(item: dict[str, _Any]) -> dict[str, _Any]:
    return {
        "id": int(item["id"]),
        "canonical_name": str(item["canonical_name"]),
        "entity_type": item.get("entity_type"),
        "description": item.get("description"),
    }


def _serialize_topic_for_prompt(item: dict[str, _Any]) -> dict[str, _Any]:
    parent_val = item.get("parent_id")
    return {
        "id": int(item["id"]),
        "name": str(item["name"]),
        "description": item.get("description"),
        "parent_id": int(parent_val) if parent_val is not None else None,
    }


def _format_nested_json_value(value: list[dict[str, _Any]]) -> str:
    """
    Format a JSON list for placement at indentation depth 1 inside a 2-space
    indented outer JSON object, matching `json.dumps(outer_dict, indent=2)` byte-for-byte.
    """
    rendered = _json.dumps(value, ensure_ascii=False, indent=2)
    lines = rendered.splitlines()
    if len(lines) <= 1:
        return rendered
    return "\n".join(lines[0:1] + [f"  {line}" for line in lines[1:]])


def _replace_placeholder_block(
    prompt_text: str,
    *,
    json_key: str,
    placeholder: str,
    items: list[dict[str, _Any]],
) -> str:
    nested_json = _format_nested_json_value(items)
    quoted_placeholder = _json.dumps(placeholder, ensure_ascii=False)

    # 1. Anchor to exact property key so literal placeholder text inside chat turns is untouched.
    anchored_target = f'"{json_key}": {quoted_placeholder}'
    if anchored_target in prompt_text:
        return prompt_text.replace(anchored_target, f'"{json_key}": {nested_json}', 1)

    # 2. Fallback for custom JSON templates with quoted placeholder only.
    if quoted_placeholder in prompt_text:
        return prompt_text.replace(quoted_placeholder, nested_json, 1)

    # 3. Fallback for plain text prompt templates containing unquoted placeholder.
    if placeholder in prompt_text:
        return prompt_text.replace(
            placeholder,
            _json.dumps(items, ensure_ascii=False, indent=2),
            1,
        )

    raise ValueError(
        f"Prompt template does not contain placeholder '{placeholder}' for '{json_key}'."
    )


def _resolve_topic_parent_id(
    topics: list[dict[str, _Any]],
    *,
    parent_id: int | None = None,
    parent_topic_id: int | None = None,
    parent_topic_name: str | None = None,
    self_id: int | None = None,
) -> int | None:
    topics_by_id = {int(t["id"]): t for t in topics}
    for candidate in (parent_id, parent_topic_id):
        if candidate is not None:
            cid = int(candidate)
            if cid in topics_by_id and cid != self_id:
                return cid

    if parent_topic_name:
        parent_slug = _normalize_topic_slug(parent_topic_name)
        if parent_slug:
            for row in topics:
                tid = int(row["id"])
                if _normalize_topic_slug(str(row["name"])) == parent_slug and tid != self_id:
                    return tid

    return None


def get_prompt(
    prompt_template: str | dict[str, _Any],
    entities_path: str | _Path,
    topics_path: str | _Path,
) -> str | dict[str, _Any]:
    """
    Read local temp entity and topic JSON files and inject them into `prompt_template`.

    Args:
        prompt_template: Either a conversation dict row from Step 2 `prompts.jsonl`
            (`{"conversation_id", "system_prompt", "user_prompt"}`) OR a `user_prompt` string.
        entities_path: Path to local temp `entities.json` (or `.json.gz`).
        topics_path: Path to local temp `topics.json` (or `.json.gz`).

    Returns:
        - If `prompt_template` is a dict: a shallow copy with `user_prompt` populated.
        - If `prompt_template` is a str: the populated prompt string.
        Output `user_prompt` matches `extract_claims.build_chat_payload(...)` byte-for-byte.
    """
    with _get_lock_for_path(entities_path):
        raw_entities = _load_catalog_list(entities_path)
    with _get_lock_for_path(topics_path):
        raw_topics = _load_catalog_list(topics_path)

    entities = [_serialize_entity_for_prompt(e) for e in raw_entities]
    topics = [_serialize_topic_for_prompt(t) for t in raw_topics]

    def _fill(text: str) -> str:
        updated = _replace_placeholder_block(
            text,
            json_key="existing_entities",
            placeholder=_ENTITIES_PLACEHOLDER,
            items=entities,
        )
        updated = _replace_placeholder_block(
            updated,
            json_key="existing_topics",
            placeholder=_TOPICS_PLACEHOLDER,
            items=topics,
        )
        return updated

    if isinstance(prompt_template, dict):
        result = _copy.deepcopy(prompt_template)
        if "user_prompt" not in result or not isinstance(result["user_prompt"], str):
            raise ValueError("Expected string key 'user_prompt' in prompt_template dict.")
        result["user_prompt"] = _fill(result["user_prompt"])
        return result

    if isinstance(prompt_template, str):
        return _fill(prompt_template)

    raise TypeError(
        f"prompt_template must be str or dict, got {type(prompt_template).__name__}"
    )


def create_entity(
    entities_path: str | _Path,
    canonical_name: str,
    entity_type: str | None = None,
    description: str | None = None,
) -> dict[str, _Any]:
    """
    Create and persist a new entity in `entities_path` (or return the existing match).

    Matches `extract_claims._resolve_or_create_entity` & `ExtractedEntity` validation:
      - Normalizes Persian/Arabic characters on `canonical_name` (truncated to 512 chars).
      - Lowercases `entity_type` (truncated to 128 chars, or None if empty).
      - Deduplicates by normalized `(canonical_name, entity_type)`, and falls back to
        unique `canonical_name` match when `entity_type` is omitted.
    """
    clean_name = (_normalize_persian_text(canonical_name) or "").strip()
    if not clean_name:
        raise ValueError("canonical_name must not be empty")
    clean_name = clean_name[:512]

    clean_type: str | None = None
    if entity_type is not None:
        stripped_type = str(entity_type).strip().lower()
        clean_type = stripped_type[:128] if stripped_type else None

    clean_desc = str(description) if description is not None else None

    name_key = _normalize_lookup_key(clean_name)
    type_key = _normalize_lookup_key(clean_type)

    with _get_lock_for_path(entities_path):
        entities = _load_catalog_list(entities_path)

        # 1. Exact (normalized canonical_name, normalized entity_type) match
        for row in entities:
            if (
                _normalize_lookup_key(str(row.get("canonical_name") or "")) == name_key
                and _normalize_lookup_key(row.get("entity_type")) == type_key
            ):
                return _serialize_entity_for_prompt(row)

        # 2. If entity_type omitted, match unique canonical_name entry (parity with extract_claims.py)
        if not type_key:
            name_matches = [
                row
                for row in entities
                if _normalize_lookup_key(str(row.get("canonical_name") or "")) == name_key
            ]
            if len(name_matches) == 1:
                return _serialize_entity_for_prompt(name_matches[0])

        next_id = max((int(row["id"]) for row in entities), default=0) + 1
        new_entry = {
            "id": next_id,
            "canonical_name": clean_name,
            "entity_type": clean_type,
            "description": clean_desc,
        }
        entities.append(new_entry)
        _write_json_atomic(entities_path, entities, minified=False)
        return _copy.deepcopy(new_entry)


def create_topic(
    topics_path: str | _Path,
    name: str,
    description: str | None = None,
    parent_topic_id: int | None = None,
    parent_topic_name: str | None = None,
    parent_id: int | None = None,
) -> dict[str, _Any]:
    """
    Create and persist a new snake_case topic in `topics_path` (or return/link existing).

    Matches `extract_claims._resolve_or_create_topic` & `persist_extraction_result`:
      - Normalizes `name` to lowercase `snake_case` via `normalize_topic_slug`.
      - Resolves parent via `parent_id`, `parent_topic_id`, or `parent_topic_name`.
      - If an existing topic matches the slug and currently lacks `parent_id`, populates
        its `parent_id` atomically when a valid parent is provided.
    """
    slug = _normalize_topic_slug(name)
    if not slug:
        raise ValueError("topic name must not be empty")

    clean_desc = str(description) if description is not None else None

    with _get_lock_for_path(topics_path):
        topics = _load_catalog_list(topics_path)

        for idx, row in enumerate(topics):
            if _normalize_topic_slug(str(row.get("name") or "")) == slug:
                existing_id = int(row["id"])
                if row.get("parent_id") is None:
                    resolved_parent = _resolve_topic_parent_id(
                        topics,
                        parent_id=parent_id,
                        parent_topic_id=parent_topic_id,
                        parent_topic_name=parent_topic_name,
                        self_id=existing_id,
                    )
                    if resolved_parent is not None:
                        topics[idx] = {**row, "parent_id": resolved_parent}
                        _write_json_atomic(topics_path, topics, minified=False)
                return _serialize_topic_for_prompt(topics[idx])

        next_id = max((int(row["id"]) for row in topics), default=0) + 1
        resolved_parent = _resolve_topic_parent_id(
            topics,
            parent_id=parent_id,
            parent_topic_id=parent_topic_id,
            parent_topic_name=parent_topic_name,
            self_id=next_id,
        )
        new_entry = {
            "id": next_id,
            "name": slug,
            "description": clean_desc,
            "parent_id": resolved_parent,
        }
        topics.append(new_entry)
        _write_json_atomic(topics_path, topics, minified=False)
        return _copy.deepcopy(new_entry)
