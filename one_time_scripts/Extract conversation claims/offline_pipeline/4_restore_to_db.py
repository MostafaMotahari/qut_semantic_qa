"""
Step 4 (Local DB Machine): Restore model responses + temp entities/topics into PostgreSQL.

Accepts:
  - `--responses`: Either a JSONL(.gz) file of `{"conversation_id": ..., "response": ...}`
    records OR a folder containing per-conversation `<conversation_id>.json(.gz)` files.
    Each `response` may be either an already-parsed extraction dict or a full OpenAI
    `/v1/chat/completions` completion dict (or code-fenced JSON string).
  - `--entities-file` / `--topics-file`: Optional temp `entities.json(.gz)` and
    `topics.json(.gz)` maintained on the remote GPU machine. Reconciled against local
    PostgreSQL by normalized key with full temp-ID -> DB-ID remapping (even if DB IDs
    shifted or another run inserted records concurrently).

Parity guarantees with `extract_claims.py`:
  - Conversations already having rows in `conversationclaim` are skipped cleanly.
  - Queries PostgreSQL messages with the identical SQL & sort order and calls
    `build_turn_map_and_blocks` to deterministically re-derive `source_turns -> Message.id`.
  - Validates every extraction via `extract_claims.ConversationExtractionResult`.
  - Persists claims, entity/topic confidence links, and `ConversationClaim.source_messages`
    M2M inside `extract_claims.persist_extraction_result` transactions.

Usage:
    .venv/bin/python "one_time_scripts/Extract conversation claims/offline_pipeline/4_restore_to_db.py" \\
        --responses "path/to/responses.jsonl" \\
        --entities-file "path/to/entities.json" \\
        --topics-file "path/to/topics.json"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from tortoise import Tortoise
from tortoise.transactions import in_transaction

PIPELINE_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = PIPELINE_DIR.parent
for _path in (PIPELINE_DIR, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import extract_claims  # noqa: E402
from prompt_spec import (  # noqa: E402
    build_turn_map_and_blocks,
    is_gzip_path,
    map_source_turns_to_message_ids,
    normalize_persian_text,
    normalize_topic_slug,
    open_text_read,
    parse_model_response_payload,
    read_json_file,
)

# Filenames to ignore if `--responses` points to a directory shared with catalog/prompt files.
IGNORED_DIR_PREFIXES = (
    "entities.json",
    "topics.json",
    "conversations_min.json",
    "prompts.jsonl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore remote GPU model responses and temp entities/topics into local Postgres DB."
    )
    parser.add_argument(
        "-r",
        "--responses",
        type=Path,
        required=True,
        help="Path to JSONL(.gz) responses file or directory of <conversation_id>.json(.gz) files.",
    )
    parser.add_argument(
        "-e",
        "--entities-file",
        type=Path,
        default=None,
        help="Path to temp entities.json(.gz) from GPU run (reconciled & ID-remapped into Postgres).",
    )
    parser.add_argument(
        "-t",
        "--topics-file",
        type=Path,
        default=None,
        help="Path to temp topics.json(.gz) from GPU run (reconciled & ID-remapped into Postgres).",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional Postgres DSN override (defaults to client/backend/database.py or DATABASE_URL).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=extract_claims.DEFAULT_BATCH_SIZE,
        help=f"Postgres message batch size when resolving source_turns (default: {extract_claims.DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate responses, turn mappings, and ID remaps without writing anything to PostgreSQL.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first invalid/malformed conversation response.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-conversation restore stats and diagnostics.",
    )
    return parser.parse_args()


def _parse_int_id_from_filename(path: Path) -> int | None:
    name = path.name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    stem = Path(name).stem
    return int(stem) if stem.isdigit() else None


def _extract_raw_response_payload(record: dict[str, Any]) -> Any:
    for key in ("response", "result", "extraction", "output"):
        if key in record:
            return record[key]
    return record


def load_response_records(responses_path: Path) -> list[tuple[int, Any, str]]:
    """
    Load `(conversation_id, raw_response_payload, source_label)` items from:
      - A directory of `<conversation_id>.json(.gz)` files
      - A `.jsonl` / `.jsonl.gz` file of `{"conversation_id": ..., "response": ...}`
      - A `.json` / `.json.gz` file containing a list or `{cid: response}` dict
    """
    if not responses_path.exists():
        raise FileNotFoundError(f"Responses path does not exist: {responses_path}")

    raw_items: list[tuple[int, Any, str]] = []

    if responses_path.is_dir():
        candidates = sorted(
            p
            for p in responses_path.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and not any(p.name.startswith(prefix) for prefix in IGNORED_DIR_PREFIXES)
            and (
                p.name.lower().endswith(".json")
                or p.name.lower().endswith(".json.gz")
            )
        )
        for file_path in candidates:
            payload = read_json_file(file_path)
            cid: int | None = None
            raw_resp: Any = payload
            if isinstance(payload, dict) and payload.get("conversation_id") is not None:
                cid = int(payload["conversation_id"])
                raw_resp = _extract_raw_response_payload(payload)
            else:
                cid = _parse_int_id_from_filename(file_path)

            if cid is None:
                raise ValueError(
                    f"Cannot determine conversation_id for file {file_path} "
                    "(set 'conversation_id' inside JSON or name file <conversation_id>.json)"
                )
            raw_items.append((cid, raw_resp, str(file_path)))

    else:
        lower_name = responses_path.name.lower()
        is_jsonl = ".jsonl" in lower_name

        if is_jsonl:
            with open_text_read(responses_path) as fh:
                for line_no, raw_line in enumerate(fh, 1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        raise ValueError(
                            f"{responses_path}:{line_no}: expected JSON object per line"
                        )
                    if obj.get("record_type") == "header":
                        continue
                    if obj.get("conversation_id") is None:
                        raise ValueError(
                            f"{responses_path}:{line_no}: missing 'conversation_id'"
                        )
                    cid = int(obj["conversation_id"])
                    raw_items.append(
                        (cid, _extract_raw_response_payload(obj), f"{responses_path}:{line_no}")
                    )
        else:
            parsed = read_json_file(responses_path)
            if isinstance(parsed, list):
                for idx, entry in enumerate(parsed):
                    if not isinstance(entry, dict) or entry.get("conversation_id") is None:
                        raise ValueError(
                            f"{responses_path}[{idx}]: expected object with 'conversation_id'"
                        )
                    raw_items.append(
                        (
                            int(entry["conversation_id"]),
                            _extract_raw_response_payload(entry),
                            f"{responses_path}[{idx}]",
                        )
                    )
            elif isinstance(parsed, dict):
                if parsed.get("conversation_id") is not None:
                    raw_items.append(
                        (
                            int(parsed["conversation_id"]),
                            _extract_raw_response_payload(parsed),
                            str(responses_path),
                        )
                    )
                else:
                    for key, val in parsed.items():
                        raw_items.append((int(key), val, f"{responses_path}[{key!r}]"))
            else:
                raise ValueError(f"Unsupported JSON root type in {responses_path}")

    # Deduplicate same conversation_id if present more than once (preserve latest entry, sorted by id)
    deduped: dict[int, tuple[int, Any, str]] = {}
    for cid, resp, src in raw_items:
        if cid in deduped:
            print(f"[WARN] Duplicate response for conversation={cid} at {src}; keeping latest.")
        deduped[cid] = (cid, resp, src)

    return [deduped[cid] for cid in sorted(deduped)]


async def reconcile_temp_entities(
    entities_file: Path,
    catalog: extract_claims.CatalogCache,
    *,
    dry_run: bool,
) -> tuple[dict[int, int], int]:
    """
    Reconcile temp `entities.json(.gz)` into PostgreSQL and build `temp_id -> db_id`.

    Matches entities by normalized `(canonical_name, entity_type)` rather than trusting
    temp primary keys directly. Returns `(temp_id_to_db_id, new_db_entities_count)`.
    """
    raw_entities = read_json_file(entities_file)
    if not isinstance(raw_entities, list):
        raise ValueError(f"Expected JSON list in {entities_file}")

    temp_id_to_db_id: dict[int, int] = {}
    created_count = 0

    if dry_run:
        next_sim_id = -1
        sim_by_key: dict[tuple[str, str], int] = {}
        for row in catalog.entities_by_id.values():
            sim_by_key[(
                extract_claims.normalize_lookup_key(row["canonical_name"]),
                extract_claims.normalize_lookup_key(row.get("entity_type")),
            )] = int(row["id"])

        for item in raw_entities:
            temp_id = int(item["id"])
            clean_name = (normalize_persian_text(item.get("canonical_name")) or "").strip()[:512]
            if not clean_name:
                continue
            raw_type = item.get("entity_type")
            clean_type = str(raw_type).strip().lower()[:128] if raw_type else None
            key = (
                extract_claims.normalize_lookup_key(clean_name),
                extract_claims.normalize_lookup_key(clean_type),
            )
            if key in sim_by_key:
                temp_id_to_db_id[temp_id] = sim_by_key[key]
            else:
                sim_by_key[key] = next_sim_id
                temp_id_to_db_id[temp_id] = next_sim_id
                next_sim_id -= 1
                created_count += 1
        return temp_id_to_db_id, created_count

    staged_entities: dict[int, dict[str, Any]] = {}
    async with catalog.lock:
        async with in_transaction():
            for item in raw_entities:
                temp_id = int(item["id"])
                clean_name = (normalize_persian_text(item.get("canonical_name")) or "").strip()[:512]
                if not clean_name:
                    continue
                raw_type = item.get("entity_type")
                clean_type = (
                    str(raw_type).strip().lower()[:128] or None
                    if raw_type is not None
                    else None
                )
                db_id, was_created = await extract_claims._resolve_or_create_entity(
                    catalog,
                    staged_entities,
                    existing_entity_id=None,
                    canonical_name=clean_name,
                    entity_type=clean_type,
                    description=item.get("description"),
                )
                temp_id_to_db_id[temp_id] = db_id
                if was_created:
                    created_count += 1

        for row in staged_entities.values():
            catalog.add_entity(row)

    return temp_id_to_db_id, created_count


async def reconcile_temp_topics(
    topics_file: Path,
    catalog: extract_claims.CatalogCache,
    *,
    dry_run: bool,
) -> tuple[dict[int, int], int]:
    """
    Reconcile temp `topics.json(.gz)` into PostgreSQL in two passes (nodes, then parents)
    and return `(temp_id_to_db_id, new_db_topics_count)`.
    """
    raw_topics = read_json_file(topics_file)
    if not isinstance(raw_topics, list):
        raise ValueError(f"Expected JSON list in {topics_file}")

    temp_id_to_db_id: dict[int, int] = {}
    created_count = 0

    if dry_run:
        next_sim_id = -1
        sim_by_slug = dict(catalog.topics_by_name)
        for item in raw_topics:
            temp_id = int(item["id"])
            slug = normalize_topic_slug(str(item.get("name") or ""))
            if not slug:
                continue
            if slug in sim_by_slug:
                temp_id_to_db_id[temp_id] = sim_by_slug[slug]
            else:
                sim_by_slug[slug] = next_sim_id
                temp_id_to_db_id[temp_id] = next_sim_id
                next_sim_id -= 1
                created_count += 1
        return temp_id_to_db_id, created_count

    staged_topics: dict[int, dict[str, Any]] = {}
    async with catalog.lock:
        async with in_transaction():
            resolved_items: list[tuple[int, dict[str, Any]]] = []
            # Pass 1: ensure all topic nodes exist
            for item in raw_topics:
                temp_id = int(item["id"])
                slug = normalize_topic_slug(str(item.get("name") or ""))
                if not slug:
                    continue
                db_id, was_created = await extract_claims._resolve_or_create_topic(
                    catalog,
                    staged_topics,
                    existing_topic_id=None,
                    name=slug,
                    description=item.get("description"),
                )
                temp_id_to_db_id[temp_id] = db_id
                resolved_items.append((db_id, item))
                if was_created:
                    created_count += 1

            # Pass 2: link parent_id using translated DB topic IDs
            for db_id, item in resolved_items:
                temp_parent = item.get("parent_id")
                if temp_parent is None:
                    continue
                db_parent_id = temp_id_to_db_id.get(int(temp_parent))
                if db_parent_id is not None and db_parent_id != db_id:
                    current_row = staged_topics.get(db_id) or catalog.topics_by_id.get(db_id)
                    if current_row and current_row.get("parent_id") is None:
                        await extract_claims.ConversationTopic.filter(id=db_id).update(
                            parent_id=db_parent_id
                        )
                        current_row["parent_id"] = db_parent_id

        for row in staged_topics.values():
            catalog.add_topic(row)

    return temp_id_to_db_id, created_count


def remap_extraction_temp_ids(
    extraction: extract_claims.ConversationExtractionResult,
    *,
    entity_id_map: dict[int, int] | None,
    topic_id_map: dict[int, int] | None,
    catalog: extract_claims.CatalogCache,
) -> extract_claims.ConversationExtractionResult:
    """
    Translate `existing_entity_id`, `existing_topic_id`, and `parent_topic_id` from temp
    JSON IDs to resolved PostgreSQL primary keys (clearing unknown IDs so name-based
    resolution stays collision-free).
    """
    remapped = extraction.model_copy(deep=True)

    for topic in remapped.new_topics:
        if topic.parent_topic_id is not None:
            if topic_id_map is not None:
                topic.parent_topic_id = topic_id_map.get(topic.parent_topic_id)
            elif topic.parent_topic_id not in catalog.topics_by_id:
                topic.parent_topic_id = None

    for claim in remapped.claims:
        for ent_ref in claim.entities:
            if ent_ref.existing_entity_id is not None:
                if entity_id_map is not None:
                    ent_ref.existing_entity_id = entity_id_map.get(ent_ref.existing_entity_id)
                elif ent_ref.existing_entity_id not in catalog.entities_by_id:
                    ent_ref.existing_entity_id = None

        for topic_ref in claim.topics:
            if topic_ref.existing_topic_id is not None:
                if topic_id_map is not None:
                    topic_ref.existing_topic_id = topic_id_map.get(topic_ref.existing_topic_id)
                elif topic_ref.existing_topic_id not in catalog.topics_by_id:
                    topic_ref.existing_topic_id = None

    return remapped


async def fetch_turn_maps_for_conversations(
    conv_ids: list[int],
) -> dict[int, dict[int, int]]:
    """
    Query ordered PostgreSQL messages and rebuild exact `{turn: message_id}` maps
    matching `extract_claims.fetch_conversation_batch`.
    """
    if not conv_ids:
        return {}

    conn = Tortoise.get_connection("default")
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

    turn_maps: dict[int, dict[int, int]] = {}
    for cid in conv_ids:
        _, turn_to_msg_id = build_turn_map_and_blocks(msgs_by_conv.get(cid, []))
        turn_maps[cid] = turn_to_msg_id
    return turn_maps


async def restore_to_db(args: argparse.Namespace) -> dict[str, int]:
    loaded_records = load_response_records(args.responses)

    tortoise_cfg = extract_claims.build_tortoise_config(args.db_url)
    await Tortoise.init(config=tortoise_cfg)

    try:
        catalog = await extract_claims.load_catalog_cache()
        seed_entities_created = 0
        seed_topics_created = 0
        entity_id_map: dict[int, int] | None = None
        topic_id_map: dict[int, int] | None = None

        if args.entities_file is not None:
            if not args.entities_file.exists():
                raise FileNotFoundError(f"Entities file not found: {args.entities_file}")
            entity_id_map, seed_entities_created = await reconcile_temp_entities(
                args.entities_file, catalog, dry_run=args.dry_run
            )

        if args.topics_file is not None:
            if not args.topics_file.exists():
                raise FileNotFoundError(f"Topics file not found: {args.topics_file}")
            topic_id_map, seed_topics_created = await reconcile_temp_topics(
                args.topics_file, catalog, dry_run=args.dry_run
            )

        conn = Tortoise.get_connection("default")
        all_cids = [cid for cid, _, _ in loaded_records]

        existing_in_db: set[int] = set()
        valid_conv_ids: set[int] = set()
        if all_cids:
            conv_rows = await conn.execute_query_dict(
                "SELECT id FROM conversation WHERE id = ANY($1::int[])",
                [all_cids],
            )
            valid_conv_ids = {int(r["id"]) for r in conv_rows}

            claimed_rows = await conn.execute_query_dict(
                "SELECT DISTINCT conversation_id FROM conversationclaim WHERE conversation_id = ANY($1::int[])",
                [all_cids],
            )
            existing_in_db = {int(r["conversation_id"]) for r in claimed_rows}

        totals = {
            "loaded": len(loaded_records),
            "restored": 0,
            "skipped_already_in_db": 0,
            "missing_conversation": 0,
            "failed": 0,
            "seed_entities_created": seed_entities_created,
            "seed_topics_created": seed_topics_created,
            "new_entities": 0,
            "new_topics": 0,
            "claims": 0,
            "entity_links": 0,
            "topic_links": 0,
            "source_message_links": 0,
        }

        pending: list[tuple[int, Any, str]] = []
        for cid, raw_resp, src in loaded_records:
            if cid not in valid_conv_ids:
                totals["missing_conversation"] += 1
                msg = f"conversation={cid} does not exist in Postgres `conversation` table ({src})"
                if args.fail_fast:
                    raise ValueError(msg)
                print(f"[WARN] {msg}; skipping.")
                continue
            if cid in existing_in_db:
                totals["skipped_already_in_db"] += 1
                if args.verbose:
                    print(f"[SKIP] conversation={cid} already has claims in DB")
                continue
            pending.append((cid, raw_resp, src))

        for start_idx in range(0, len(pending), max(1, args.batch_size)):
            chunk = pending[start_idx : start_idx + max(1, args.batch_size)]
            turn_maps = await fetch_turn_maps_for_conversations([cid for cid, _, _ in chunk])

            for cid, raw_resp, src in chunk:
                try:
                    parsed_dict = parse_model_response_payload(raw_resp)
                    extraction = extract_claims.ConversationExtractionResult.model_validate(
                        parsed_dict
                    )
                    remapped = remap_extraction_temp_ids(
                        extraction,
                        entity_id_map=entity_id_map,
                        topic_id_map=topic_id_map,
                        catalog=catalog,
                    )
                    turn_map = turn_maps.get(cid, {})

                    if args.dry_run:
                        src_links = sum(
                            len(map_source_turns_to_message_ids(c.source_turns, turn_map))
                            for c in remapped.claims
                        )
                        totals["restored"] += 1
                        totals["claims"] += len(remapped.claims)
                        totals["source_message_links"] += src_links
                        if args.verbose:
                            print(
                                f"[DRY-RUN] conversation={cid} | claims={len(remapped.claims)} | "
                                f"source_message_links={src_links} ({src})"
                            )
                    else:
                        stats = await extract_claims.persist_extraction_result(
                            conversation_id=cid,
                            extraction=remapped,
                            catalog=catalog,
                            turn_to_message_id=turn_map,
                        )
                        totals["restored"] += 1
                        for key in (
                            "new_entities",
                            "new_topics",
                            "claims",
                            "entity_links",
                            "topic_links",
                            "source_message_links",
                        ):
                            totals[key] += stats[key]
                        if args.verbose:
                            print(
                                f"[RESTORED] conversation={cid} | claims={stats['claims']} | "
                                f"source_message_links={stats['source_message_links']}"
                            )
                except Exception as exc:
                    totals["failed"] += 1
                    print(f"[FAILED] conversation={cid} ({src}): {type(exc).__name__}: {exc}")
                    if args.fail_fast:
                        raise

        return totals
    finally:
        await Tortoise.close_connections()


def main() -> None:
    args = parse_args()
    totals = asyncio.run(restore_to_db(args))
    mode_tag = "DRY-RUN " if args.dry_run else ""
    print(
        f"\n[{mode_tag}RESTORE SUMMARY]\n"
        f"  loaded                 : {totals['loaded']}\n"
        f"  restored               : {totals['restored']}\n"
        f"  skipped_already_in_db  : {totals['skipped_already_in_db']}\n"
        f"  missing_conversation   : {totals['missing_conversation']}\n"
        f"  failed                 : {totals['failed']}\n"
        f"  seed_entities_created  : {totals['seed_entities_created']}\n"
        f"  seed_topics_created    : {totals['seed_topics_created']}\n"
        f"  claims                 : {totals['claims']}\n"
        f"  new_entities_from_resp : {totals['new_entities']}\n"
        f"  new_topics_from_resp   : {totals['new_topics']}\n"
        f"  entity_links           : {totals['entity_links']}\n"
        f"  topic_links            : {totals['topic_links']}\n"
        f"  source_message_links   : {totals['source_message_links']}"
    )


if __name__ == "__main__":
    main()
