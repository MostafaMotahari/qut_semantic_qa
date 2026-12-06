"""
Step 1 (Local DB Machine): Export unextracted conversations and DB catalog seeds.

Runs locally where PostgreSQL is reachable. Produces:
  1. Minified JSON (or `.json.gz`) containing ONLY conversation-dependent fields
     (`conversation_id`, formatted `conversation_text`) for unextracted, non-empty
     conversations — minimizing file size for transfer over slow networks.
  2. Initial `entities.json` and `topics.json` seeded from `ConversationEntity` and
     `ConversationTopic` in PostgreSQL.

Parity guarantee with `extract_claims.py`:
  - Uses `extract_claims.fetch_conversation_batch(..., skip_existing=True)` so only
    conversations without existing `ConversationClaim` rows are exported.
  - Uses `build_turn_map_and_blocks` (chronological turns, replies, polls; NO reactions).
  - Skips conversations whose formatted text is shorter than `MIN_CONVERSATION_CHARS`.
  - Intentionally omits `turn_to_message_id` from the transferred file because
    `4_restore_to_db.py` deterministically re-derives it from local PostgreSQL.

Usage:
    .venv/bin/python "one_time_scripts/Extract conversation claims/offline_pipeline/1_export_conversations.py" \\
        --out-dir "one_time_scripts/Extract conversation claims/offline_pipeline/export" \\
        --gzip
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from tortoise import Tortoise

PIPELINE_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = PIPELINE_DIR.parent
for _path in (PIPELINE_DIR, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import extract_claims  # noqa: E402
from prompt_spec import (  # noqa: E402
    MIN_CONVERSATION_CHARS,
    is_gzip_path,
    write_json_atomic,
)


def parse_args() -> argparse.Namespace:
    default_out_dir = PIPELINE_DIR / "artifacts"
    parser = argparse.ArgumentParser(
        description="Export unextracted conversations (minified JSON) and DB entity/topic seeds."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out_dir,
        help=f"Directory for exported files (default: {default_out_dir})",
    )
    parser.add_argument(
        "--out-conversations",
        type=Path,
        default=None,
        help="Override output path for minified conversations JSON(.gz).",
    )
    parser.add_argument(
        "--out-entities",
        type=Path,
        default=None,
        help="Override output path for initial entities seed JSON(.gz).",
    )
    parser.add_argument(
        "--out-topics",
        type=Path,
        default=None,
        help="Override output path for initial topics seed JSON(.gz).",
    )
    parser.add_argument(
        "--gzip",
        action="store_true",
        help="Compress output files with gzip (`.json.gz`) for minimal network transfer.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=extract_claims.DEFAULT_BATCH_SIZE,
        help=f"DB conversation fetch batch size (default: {extract_claims.DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of non-empty unextracted conversations to export.",
    )
    parser.add_argument(
        "--include-extracted",
        action="store_true",
        help="Export ALL non-empty conversations instead of only unextracted ones (default: False).",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional Postgres DSN override (defaults to client/backend/database.py or DATABASE_URL).",
    )
    return parser.parse_args()


def _resolve_output_path(
    explicit_path: Path | None,
    default_dir: Path,
    default_filename: str,
    use_gzip: bool,
) -> Path:
    if explicit_path is not None:
        if use_gzip and not is_gzip_path(explicit_path):
            return explicit_path.with_name(f"{explicit_path.name}.gz")
        return explicit_path
    filename = f"{default_filename}.gz" if use_gzip else default_filename
    return default_dir / filename


async def export_data(args: argparse.Namespace) -> dict[str, Any]:
    out_conversations = _resolve_output_path(
        args.out_conversations, args.out_dir, "conversations_min.json", args.gzip
    )
    out_entities = _resolve_output_path(
        args.out_entities, args.out_dir, "entities.json", args.gzip
    )
    out_topics = _resolve_output_path(
        args.out_topics, args.out_dir, "topics.json", args.gzip
    )

    tortoise_cfg = extract_claims.build_tortoise_config(args.db_url)
    await Tortoise.init(config=tortoise_cfg)

    try:
        catalog = await extract_claims.load_catalog_cache()
        snapshot = catalog.snapshot()

        exported_conversations: list[dict[str, Any]] = []
        last_conv_id = 0
        scanned_count = 0
        skipped_short_count = 0
        skip_existing = not args.include_extracted

        while True:
            remaining = None if args.limit is None else (args.limit - len(exported_conversations))
            if remaining is not None and remaining <= 0:
                break

            fetch_limit = args.batch_size if remaining is None else min(args.batch_size, remaining)
            # Fetch slightly extra if some rows in a batch are short/empty
            if remaining is not None:
                fetch_limit = max(fetch_limit, min(args.batch_size, 50))

            batch = await extract_claims.fetch_conversation_batch(
                last_conv_id=last_conv_id,
                batch_size=fetch_limit,
                skip_existing=skip_existing,
            )
            if not batch:
                break

            for conv in batch:
                last_conv_id = int(conv["conversation_id"])
                scanned_count += 1
                full_text = "\n".join(conv["blocks"])
                if not full_text or len(full_text.strip()) < MIN_CONVERSATION_CHARS:
                    skipped_short_count += 1
                    continue

                exported_conversations.append({
                    "conversation_id": int(conv["conversation_id"]),
                    "conversation_text": full_text,
                })
                if args.limit is not None and len(exported_conversations) >= args.limit:
                    break

        export_payload = {
            "version": 1,
            "min_conversation_chars": MIN_CONVERSATION_CHARS,
            "conversations": exported_conversations,
        }

        write_json_atomic(out_conversations, export_payload, minified=True)
        write_json_atomic(out_entities, snapshot.entities, minified=False)
        write_json_atomic(out_topics, snapshot.topics, minified=False)

        stats = {
            "exported_conversations": len(exported_conversations),
            "skipped_empty_or_short": skipped_short_count,
            "scanned_conversations": scanned_count,
            "seeded_entities": len(snapshot.entities),
            "seeded_topics": len(snapshot.topics),
            "out_conversations": str(out_conversations),
            "out_entities": str(out_entities),
            "out_topics": str(out_topics),
            "conversations_file_bytes": out_conversations.stat().st_size,
        }
        return stats
    finally:
        await Tortoise.close_connections()


def main() -> None:
    args = parse_args()
    stats = asyncio.run(export_data(args))
    print(
        "[EXPORT COMPLETE]\n"
        f"  exported_conversations : {stats['exported_conversations']}\n"
        f"  skipped_empty_or_short : {stats['skipped_empty_or_short']}\n"
        f"  seeded_entities        : {stats['seeded_entities']}\n"
        f"  seeded_topics          : {stats['seeded_topics']}\n"
        f"  conversations_file     : {stats['out_conversations']} ({stats['conversations_file_bytes']:,} bytes)\n"
        f"  entities_seed_file     : {stats['out_entities']}\n"
        f"  topics_seed_file       : {stats['out_topics']}"
    )


if __name__ == "__main__":
    main()
