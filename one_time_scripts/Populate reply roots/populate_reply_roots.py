"""
Resolve and populate `reply_root_id` for conversation threads in the database.

Description:
    For every message that is part of a reply chain / conversation thread,
    this script identifies the root message (the topmost message where the
    conversation originated) and assigns `reply_root_id = root_id`.

    - Conversation Root Message: reply_root_id = root_id
    - All Descendant Replies:    reply_root_id = root_id
    - Standalone Messages:       reply_root_id = NULL

Safety:
    By default, this script runs in DRY-RUN mode. It performs read-only
    calculations and displays statistics/samples.
    To execute database writes, you must explicitly pass `--apply`.

Usage:
    # Dry run (safe, read-only preview):
    python populate_reply_roots.py

    # Apply changes to the database:
    python populate_reply_roots.py --apply
"""

import argparse
import asyncio
import sys
import time
from collections import Counter, defaultdict
from typing import Optional

from tortoise import Tortoise

from database import TORTOISE_ORM
from src.models import Message, MessageRepository


# ============================================================
# Reply Chain Root Algorithm
# ============================================================

def build_reply_roots(
    parent_map: dict[int, Optional[int]],
) -> dict[int, int]:
    """
    Compute transitive reply roots for all messages.

    Args:
        parent_map: dict mapping message_id -> reply_to_message_id

    Returns:
        dict mapping message_id -> root_message_id

    Example:
        100 (root)
         └── 101 (reply to 100)
              └── 102 (reply to 101)

        100 -> 100
        101 -> 100
        102 -> 100
    """
    roots: dict[int, int] = {}

    for message_id in parent_map:
        if message_id in roots:
            continue

        current = message_id
        path: list[int] = []
        path_set: set[int] = set()

        while True:
            # Already resolved previously
            if current in roots:
                root = roots[current]
                break

            # Cyclic graph safety (e.g. malformed export data)
            if current in path_set:
                root = current
                break

            path.append(current)
            path_set.add(current)

            parent = parent_map.get(current)

            # No parent or parent message does not exist in dataset
            if parent is None or parent not in parent_map:
                root = current
                break

            current = parent

        # Memoize root for all nodes encountered along the path
        for node in path:
            roots[node] = root

    return roots


# ============================================================
# Database Schema Helper
# ============================================================

async def ensure_schema(conn) -> None:
    """Ensure reply_root_id column and its index exist in PostgreSQL."""
    await conn.execute_query(
        """
        ALTER TABLE "message"
        ADD COLUMN IF NOT EXISTS "reply_root_id" INT
        REFERENCES "message" ("id") ON DELETE CASCADE;
        """
    )
    await conn.execute_query(
        """
        CREATE INDEX IF NOT EXISTS "idx_message_reply_root_id"
        ON "message" ("reply_root_id");
        """
    )


# ============================================================
# Core Logic
# ============================================================

async def process_reply_roots(
    apply_changes: bool = False,
    batch_size: int = 5000,
    show_samples: int = 3,
) -> None:
    conn = Tortoise.get_connection("default")

    print("=" * 65)
    print("      REPLY ROOT RESOLUTION & PERSISTENCE SCRIPT")
    print("=" * 65)

    if not apply_changes:
        print("\n>>> MODE: [DRY RUN] (Read-Only Preview)")
        print(">>> No changes will be written to the database.")
        print(">>> Pass '--apply' to persist updates to the database.\n")
    else:
        print("\n>>> MODE: [APPLY CHANGES] (Writing to database)")
        print(">>> Verifying database schema...")
        await ensure_schema(conn)
        print(">>> Schema verified (column and index ready).\n")

    # --------------------------------------------------------
    # 1. Load reply relationships from database
    # --------------------------------------------------------
    print("Loading messages from database...")
    t0 = time.perf_counter()

    rows = await conn.execute_query_dict(
        "SELECT id, reply_to_message_id FROM message ORDER BY id ASC;"
    )

    load_time = time.perf_counter() - t0
    total_messages = len(rows)
    parent_map: dict[int, Optional[int]] = {
        r["id"]: r["reply_to_message_id"] for r in rows
    }
    messages_with_reply = sum(
        1 for r in rows if r["reply_to_message_id"] is not None
    )

    print(f"Loaded {total_messages:,} messages in {load_time:.2f}s.")
    print(f"Messages with reply_to_message_id: {messages_with_reply:,}")

    # --------------------------------------------------------
    # 2. Resolve roots for all reply chains
    # --------------------------------------------------------
    print("\nResolving reply chains...")
    t1 = time.perf_counter()

    roots = build_reply_roots(parent_map)
    resolve_time = time.perf_counter() - t1
    print(f"Reply chains resolved in {resolve_time:.2f}s.")

    # --------------------------------------------------------
    # 3. Analyze threads and identify conversations
    # --------------------------------------------------------
    thread_counts = Counter(roots.values())

    # Conversation threads are trees with at least 2 messages (root + replies)
    conversation_roots = {
        root for root, count in thread_counts.items() if count > 1
    }

    # Map: conversation_root_id -> list of member message_ids
    threads_by_root: dict[int, list[int]] = defaultdict(list)
    updates_to_persist: list[tuple[int, int]] = []

    for msg_id, root_id in roots.items():
        if root_id in conversation_roots:
            threads_by_root[root_id].append(msg_id)
            updates_to_persist.append((msg_id, root_id))

    total_conversations = len(conversation_roots)
    total_in_conversations = len(updates_to_persist)
    total_standalone = total_messages - total_in_conversations

    # --------------------------------------------------------
    # 4. Summary Statistics
    # --------------------------------------------------------
    print("\n" + "-" * 65)
    print("                     STATISTICS SUMMARY")
    print("-" * 65)
    print(f"Total Messages:                      {total_messages:,}")
    print(f"Messages with Direct Reply:          {messages_with_reply:,}")
    print(f"Identified Conversation Threads:     {total_conversations:,}")
    print(f"Messages in Conversations (update):  {total_in_conversations:,}")
    print(f"Standalone Messages (remain NULL):   {total_standalone:,}")

    if total_conversations > 0:
        sizes = [thread_counts[r] for r in conversation_roots]
        avg_size = sum(sizes) / len(sizes)
        max_size = max(sizes)
        print(f"Average Messages per Thread:         {avg_size:.1f}")
        print(f"Largest Thread Message Count:        {max_size:,}")

    # --------------------------------------------------------
    # 5. Show Sample Conversation Threads
    # --------------------------------------------------------
    if show_samples > 0 and total_conversations > 0:
        print("\n" + "-" * 65)
        print(f"             SAMPLE CONVERSATIONS (Top {show_samples})")
        print("-" * 65)

        sample_roots = [
            r for r, _ in thread_counts.most_common(show_samples)
        ]

        for i, root_id in enumerate(sample_roots, 1):
            thread_msgs = sorted(threads_by_root[root_id])
            print(
                f"\n[Sample {i}] Root Message #{root_id} "
                f"({len(thread_msgs)} messages in conversation):"
            )

            # Fetch preview of first 4 messages in the thread
            preview_ids = thread_msgs[:4]
            placeholders = ", ".join(f"${k+1}" for k in range(len(preview_ids)))
            query = f"""
                SELECT id, reply_to_message_id, text
                FROM message
                WHERE id IN ({placeholders})
                ORDER BY id ASC;
            """
            sample_rows = await conn.execute_query_dict(query, preview_ids)

            for srow in sample_rows:
                mid = srow["id"]
                parent = srow["reply_to_message_id"]
                raw_text = (srow["text"] or "").strip().replace("\n", " ")
                text_preview = (raw_text[:60] + "...") if len(raw_text) > 60 else raw_text
                if not text_preview:
                    text_preview = "<empty / non-text>"

                is_root_label = " (ROOT)" if mid == root_id else f" (Reply -> #{parent})"
                print(
                    f"   • Message #{mid}{is_root_label} "
                    f"=> reply_root_id: {root_id} | \"{text_preview}\""
                )

            if len(thread_msgs) > 4:
                print(f"     ... and {len(thread_msgs) - 4} more messages in this thread")

    # --------------------------------------------------------
    # 6. Apply to Database or Finish Dry-Run
    # --------------------------------------------------------
    print("\n" + "=" * 65)
    if not apply_changes:
        print("[DRY RUN COMPLETE] Zero database writes performed.")
        print("To persist these reply_root_id values to the database, run:")
        print("    python populate_reply_roots.py --apply")
        print("=" * 65)
        return

    # Write to database
    print(f"Applying updates to database in batches of {batch_size:,}...")
    t2 = time.perf_counter()

    await MessageRepository.bulk_update_reply_roots(
        conn,
        updates_to_persist,
        batch_size=batch_size,
    )

    update_time = time.perf_counter() - t2
    print(
        f"Successfully updated {total_in_conversations:,} messages "
        f"in {update_time:.2f}s."
    )
    print("All conversation messages now have reply_root_id set!")
    print("=" * 65)


# ============================================================
# Main Entry Point
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate and populate reply_root_id for message conversation threads."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Apply changes to the database (default is dry-run read-only mode).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5000,
        help="Batch size for database updates (default: 5000).",
    )
    parser.add_argument(
        "--show-samples",
        type=int,
        default=3,
        help="Number of sample conversation threads to preview (default: 3).",
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    await Tortoise.init(TORTOISE_ORM)
    try:
        await process_reply_roots(
            apply_changes=args.apply,
            batch_size=args.batch_size,
            show_samples=args.show_samples,
        )
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
