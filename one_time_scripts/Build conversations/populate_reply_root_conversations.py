"""
Create initial Conversation records from reply chains AND standalone messages.

Description:
    Phase 1 — Groups all messages sharing the same non-null `reply_root_id`
    into one `Conversation` record (linked via `conversation.reply_root_id`
    and the `conversation_message` join table).

    Phase 2 — Each standalone message (`reply_root_id IS NULL`) becomes its
    own single-message `Conversation` (with `reply_root_id = NULL`), so that
    downstream claim extraction does not skip them.

Safety:
    Supports `--dry-run` for a read-only preview with statistics.
    All writes are idempotent via `ON CONFLICT DO NOTHING`.

Usage:
    # Preview without writing to the database:
    python populate_reply_root_conversations.py --dry-run

    # Create conversations and populate conversation_message:
    python populate_reply_root_conversations.py
"""

import argparse
import asyncio
import copy
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tortoise import Tortoise
from tortoise.transactions import in_transaction

BACKEND_DIR = Path(__file__).resolve().parents[2] / "client" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import TORTOISE_ORM  # noqa: E402


DEFAULT_BATCH_SIZE = 5000


def build_tortoise_config(db_url: str | None = None) -> dict[str, Any]:
    """Return Tortoise config, optionally overriding the default connection DSN."""
    config = copy.deepcopy(TORTOISE_ORM)
    resolved_url = db_url or os.getenv("DATABASE_URL")
    if resolved_url:
        config["connections"]["default"] = resolved_url
    return config


def group_messages_by_reply_root(rows: list[dict[str, Any]]) -> dict[int, list[int]]:
    """Group message IDs by their non-null `reply_root_id`, preserving input order."""
    grouped: dict[int, list[int]] = defaultdict(list)
    for row in rows:
        root_id = row.get("reply_root_id")
        if root_id is not None:
            grouped[int(root_id)].append(int(row["id"]))
    return dict(grouped)


async def insert_conversations_for_roots(
    conn: Any,
    root_ids: list[int],
    batch_size: int,
) -> dict[int, int]:
    """
    Ensure a `Conversation` row exists for each `reply_root_id` and return
    a mapping `{reply_root_id: conversation_id}`.
    """
    for start in range(0, len(root_ids), batch_size):
        batch = root_ids[start : start + batch_size]
        await conn.execute_query(
            """
            INSERT INTO conversation (reply_root_id)
            SELECT r.reply_root_id
            FROM unnest($1::int[]) AS r(reply_root_id)
            ON CONFLICT (reply_root_id) DO NOTHING;
            """,
            [batch],
        )

    rows = await conn.execute_query_dict(
        """
        SELECT id, reply_root_id
        FROM conversation
        WHERE reply_root_id IS NOT NULL;
        """
    )
    return {int(r["reply_root_id"]): int(r["id"]) for r in rows}


async def insert_conversation_messages(
    conn: Any,
    links: list[tuple[int, int]],
    batch_size: int,
) -> None:
    """Bulk-insert `(conversation_id, message_id)` links idempotently."""
    for start in range(0, len(links), batch_size):
        batch = links[start : start + batch_size]
        conv_ids = [conv_id for conv_id, _ in batch]
        msg_ids = [msg_id for _, msg_id in batch]
        await conn.execute_query(
            """
            INSERT INTO conversation_message (conversation_id, message_id)
            SELECT cm.conversation_id, cm.message_id
            FROM unnest($1::int[], $2::int[]) AS cm(conversation_id, message_id)
            ON CONFLICT (conversation_id, message_id) DO NOTHING;
            """,
            [conv_ids, msg_ids],
        )


async def insert_standalone_conversations(
    conn: Any,
    standalone_msg_ids: list[int],
    batch_size: int,
) -> int:
    """
    Create one `Conversation` per standalone message (`reply_root_id IS NULL`),
    and add each message to its conversation via `conversation_message`.

    Returns the number of conversations created.
    """
    created = 0

    for start in range(0, len(standalone_msg_ids), batch_size):
        batch = standalone_msg_ids[start : start + batch_size]

        # Insert conversations with reply_root_id = NULL and immediately
        # link each to its single message, all in one CTE round-trip.
        rows = await conn.execute_query_dict(
            """
            WITH new_convs AS (
                INSERT INTO conversation (reply_root_id)
                SELECT NULL
                FROM generate_series(1, $1::int)
                RETURNING id
            ),
            numbered_convs AS (
                SELECT id AS conv_id,
                       ROW_NUMBER() OVER (ORDER BY id) AS rn
                FROM new_convs
            ),
            numbered_msgs AS (
                SELECT msg_id,
                       ROW_NUMBER() OVER (ORDER BY msg_id) AS rn
                FROM unnest($2::int[]) AS t(msg_id)
            ),
            paired AS (
                SELECT nc.conv_id, nm.msg_id
                FROM numbered_convs nc
                JOIN numbered_msgs nm USING (rn)
            ),
            links AS (
                INSERT INTO conversation_message (conversation_id, message_id)
                SELECT conv_id, msg_id FROM paired
                ON CONFLICT (conversation_id, message_id) DO NOTHING
                RETURNING conversation_id
            )
            SELECT COUNT(*) AS cnt FROM new_convs;
            """,
            [len(batch), batch],
        )
        created += int(rows[0]["cnt"])

    return created


async def populate_conversations(
    dry_run: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_samples: int = 3,
) -> None:
    """
    Phase 1: Group messages with the same `reply_root_id` into `Conversation` rows.
    Phase 2: Create single-message conversations for standalone messages.
    """
    conn = Tortoise.get_connection("default")

    print("=" * 65)
    print("   POPULATE CONVERSATIONS (Reply-Root Threads + Standalone)")
    print("=" * 65)
    print(f"Mode: {'DRY RUN (read-only)' if dry_run else 'APPLY CHANGES'}")

    # ── Load data ──────────────────────────────────────────────────
    t0 = time.perf_counter()
    count_rows = await conn.execute_query_dict(
        """
        SELECT
            COUNT(*) AS total_messages,
            COUNT(*) FILTER (WHERE reply_root_id IS NULL) AS standalone_messages
        FROM message;
        """
    )
    total_messages = int(count_rows[0]["total_messages"])
    standalone_count = int(count_rows[0]["standalone_messages"])

    rooted_rows = await conn.execute_query_dict(
        """
        SELECT id, reply_root_id
        FROM message
        WHERE reply_root_id IS NOT NULL
        ORDER BY reply_root_id ASC, date ASC, id ASC;
        """
    )

    standalone_rows = await conn.execute_query_dict(
        """
        SELECT id
        FROM message
        WHERE reply_root_id IS NULL
        ORDER BY id ASC;
        """
    )
    standalone_msg_ids = [int(r["id"]) for r in standalone_rows]

    load_elapsed = time.perf_counter() - t0

    threads_by_root = group_messages_by_reply_root(rooted_rows)
    root_ids = sorted(threads_by_root.keys())
    total_threads = len(root_ids)
    total_rooted_messages = len(rooted_rows)

    # ── Statistics ─────────────────────────────────────────────────
    print(f"\nLoaded data in {load_elapsed:.2f}s.")
    print("-" * 65)
    print("                     STATISTICS SUMMARY")
    print("-" * 65)
    print(f"Total Messages:                     {total_messages:,}")
    print(f"Messages with reply_root_id:        {total_rooted_messages:,}")
    print(f"Standalone Messages (NULL root):    {standalone_count:,}")
    print(f"Distinct reply_root_id Threads:     {total_threads:,}")
    print(f"Total Conversations to Create:      {total_threads + standalone_count:,}")
    print(f"  ├─ Thread Conversations:          {total_threads:,}")
    print(f"  └─ Standalone Conversations:      {standalone_count:,}")

    if total_threads > 0:
        sizes = [len(mids) for mids in threads_by_root.values()]
        print(f"Thread Size (Min / Avg / Max):      {min(sizes)} / {sum(sizes)/len(sizes):.2f} / {max(sizes)}")

    if show_samples > 0 and total_threads > 0:
        print("\n" + "-" * 65)
        print(f"            SAMPLE REPLY-ROOT CONVERSATIONS (Top {show_samples})")
        print("-" * 65)
        largest_roots = sorted(
            root_ids,
            key=lambda rid: len(threads_by_root[rid]),
            reverse=True,
        )[:show_samples]
        for idx, rid in enumerate(largest_roots, 1):
            mids = threads_by_root[rid]
            preview = ", ".join(str(m) for m in mids[:6])
            suffix = f", ... (+{len(mids) - 6} more)" if len(mids) > 6 else ""
            print(f"  [{idx}] reply_root_id={rid} ({len(mids)} msgs): [{preview}{suffix}]")

    if dry_run:
        print("\n" + "=" * 65)
        print("[DRY RUN COMPLETE] Zero database writes performed.")
        print("=" * 65)
        return

    if total_threads == 0 and standalone_count == 0:
        print("\nNo messages found. Nothing to insert.")
        return

    # ── Phase 1: Reply-root thread conversations ──────────────────
    print("\n── Phase 1: Reply-root thread conversations ──")
    t1 = time.perf_counter()

    async with in_transaction() as tx_conn:
        before_rows = await tx_conn.execute_query_dict(
            "SELECT COUNT(*) AS cnt FROM conversation;"
        )
        before_link_rows = await tx_conn.execute_query_dict(
            "SELECT COUNT(*) AS cnt FROM conversation_message;"
        )
        before_convs = int(before_rows[0]["cnt"])
        before_links = int(before_link_rows[0]["cnt"])

        if total_threads > 0:
            root_to_conv_id = await insert_conversations_for_roots(
                tx_conn,
                root_ids,
                batch_size=batch_size,
            )

            links: list[tuple[int, int]] = []
            for root_id in root_ids:
                conv_id = root_to_conv_id[root_id]
                for msg_id in threads_by_root[root_id]:
                    links.append((conv_id, msg_id))

            await insert_conversation_messages(tx_conn, links, batch_size=batch_size)

        phase1_rows = await tx_conn.execute_query_dict(
            "SELECT COUNT(*) AS cnt FROM conversation;"
        )
        phase1_link_rows = await tx_conn.execute_query_dict(
            "SELECT COUNT(*) AS cnt FROM conversation_message;"
        )
        phase1_convs = int(phase1_rows[0]["cnt"])
        phase1_links = int(phase1_link_rows[0]["cnt"])

        phase1_elapsed = time.perf_counter() - t1
        print(f"  Created {phase1_convs - before_convs:,} thread conversations in {phase1_elapsed:.2f}s.")
        print(f"  Added {phase1_links - before_links:,} conversation-message links.")

        # ── Phase 2: Standalone single-message conversations ──────
        print("\n── Phase 2: Standalone single-message conversations ──")
        t2 = time.perf_counter()

        standalone_created = 0
        if len(standalone_msg_ids) > 0:
            standalone_created = await insert_standalone_conversations(
                tx_conn,
                standalone_msg_ids,
                batch_size=batch_size,
            )

        after_rows = await tx_conn.execute_query_dict(
            "SELECT COUNT(*) AS cnt FROM conversation;"
        )
        after_link_rows = await tx_conn.execute_query_dict(
            "SELECT COUNT(*) AS cnt FROM conversation_message;"
        )
        after_convs = int(after_rows[0]["cnt"])
        after_links = int(after_link_rows[0]["cnt"])

        phase2_elapsed = time.perf_counter() - t2
        print(f"  Created {standalone_created:,} standalone conversations in {phase2_elapsed:.2f}s.")
        print(f"  Added {after_links - phase1_links:,} conversation-message links.")

    total_elapsed = time.perf_counter() - t1
    print("\n" + "=" * 65)
    print(f"Finished in {total_elapsed:.2f}s.")
    print(f"Conversations created:              {after_convs - before_convs:,} (total: {after_convs:,})")
    print(f"  ├─ Thread conversations:          {phase1_convs - before_convs:,}")
    print(f"  └─ Standalone conversations:      {standalone_created:,}")
    print(f"Conversation-message links added:   {after_links - before_links:,} (total: {after_links:,})")
    print("=" * 65)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Populate initial Conversation records grouped by Message.reply_root_id."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Preview counts and samples without writing to the database.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for bulk inserts (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--show-samples",
        type=int,
        default=3,
        help="Number of sample threads to display (default: 3).",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional PostgreSQL DSN overriding database.TORTOISE_ORM / DATABASE_URL.",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer.")

    config = build_tortoise_config(args.db_url)
    await Tortoise.init(config=config)
    try:
        await populate_conversations(
            dry_run=args.dry_run,
            batch_size=args.batch_size,
            show_samples=args.show_samples,
        )
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
