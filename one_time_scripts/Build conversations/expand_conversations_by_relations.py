"""
Expand existing Conversations using weighted `MessageRelation` scores.

Description:
    Accepts four parameters:
      1. temporal_weight  (paddle for `temporal_score`, sample: 0.15)
      2. semantic_weight  (paddle for `semantic_score`, sample: 0.45)
      3. topic_weight     (paddle for `topic_score`, sample: 0.40)
      4. threshold        (minimum R score required to accept a relation)

    For every Conversation, loops over its existing messages (single pass),
    inspects every `MessageRelation` connected to each message in either
    direction (`source_id == msg_id` or `target_id == msg_id`), normalizes
    `topic_score` from `[0, 5]` to `[0, 1]`, and computes:

        R = semantic_weight * S + topic_weight * T_norm + temporal_weight * tau

    where `T_norm = clamp(topic_score / 5.0, 0.0, 1.0)`.
    If `R >= threshold`, the other message in the relation is added to the
    conversation (`conversation_message`).

Safety:
    Supports `--dry-run` for a read-only preview with statistics.
    All writes are idempotent via `ON CONFLICT DO NOTHING`.

Usage:
    # Positional arguments (temporal, semantic, topic, threshold):
    python expand_conversations_by_relations.py 0.15 0.45 0.40 0.65 --dry-run
    python expand_conversations_by_relations.py 0.15 0.45 0.40 0.65

    # Named arguments:
    python expand_conversations_by_relations.py \\
        --temporal-weight 0.15 \\
        --semantic-weight 0.45 \\
        --topic-weight 0.40 \\
        --threshold 0.65
"""

import argparse
import asyncio
import copy
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tortoise import Tortoise
from tortoise.transactions import in_transaction

BACKEND_DIR = Path(__file__).resolve().parents[2] / "client" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import TORTOISE_ORM  # noqa: E402


DEFAULT_BATCH_SIZE = 5000
FETCH_BATCH_SIZE = 50000
TOPIC_SCORE_MAX = 5.0


@dataclass(frozen=True, slots=True)
class NeighborRelation:
    other_message_id: int
    temporal_score: float | None
    semantic_score: float | None
    topic_score: float | None


@dataclass(frozen=True, slots=True)
class ExpansionParams:
    temporal_weight: float
    semantic_weight: float
    topic_weight: float
    threshold: float


def build_tortoise_config(db_url: str | None = None) -> dict[str, Any]:
    """Return Tortoise config, optionally overriding the default connection DSN."""
    config = copy.deepcopy(TORTOISE_ORM)
    resolved_url = db_url or os.getenv("DATABASE_URL")
    if resolved_url:
        config["connections"]["default"] = resolved_url
    return config


def normalize_topic_score(raw_topic_score: float) -> float:
    """Normalize `topic_score` from `[0, 5]` to `[0, 1]`."""
    return max(0.0, min(1.0, raw_topic_score / TOPIC_SCORE_MAX))


def compute_relation_score(
    temporal_score: float | None,
    semantic_score: float | None,
    topic_score: float | None,
    temporal_weight: float,
    semantic_weight: float,
    topic_weight: float,
) -> float | None:
    """
    Compute R = semantic_weight * S + topic_weight * T_norm + temporal_weight * tau.

    `topic_score` is normalized from [0, 5] into [0, 1].
    Returns None if any score whose weight is non-zero is NULL.
    """
    if temporal_weight != 0.0 and temporal_score is None:
        return None
    if semantic_weight != 0.0 and semantic_score is None:
        return None
    if topic_weight != 0.0 and topic_score is None:
        return None

    tau = float(temporal_score) if temporal_score is not None else 0.0
    sem = float(semantic_score) if semantic_score is not None else 0.0
    top = normalize_topic_score(float(topic_score)) if topic_score is not None else 0.0

    return semantic_weight * sem + topic_weight * top + temporal_weight * tau


def find_conversation_additions(
    conv_messages: dict[int, list[int]],
    relations_by_msg: dict[int, list[NeighborRelation]],
    params: ExpansionParams,
) -> tuple[list[tuple[int, int]], dict[str, int], list[tuple[int, int, int, float]]]:
    """
    Evaluate all relations connected to each conversation's existing messages
    (single pass over each conversation's snapshot) and collect new memberships.

    Returns:
        - additions: list of `(conversation_id, message_id)` pairs to insert
        - stats: summary counters
        - samples: first few `(conv_id, source_conv_msg_id, added_msg_id, r_score)`
    """
    additions: list[tuple[int, int]] = []
    samples: list[tuple[int, int, int, float]] = []
    expanded_conversations: set[int] = set()

    evaluated_relations = 0
    skipped_incomplete = 0
    below_threshold = 0
    accepted_relations = 0
    already_in_conversation = 0

    for conv_id, initial_msg_ids in conv_messages.items():
        existing_set = set(initial_msg_ids)
        added_for_conv: set[int] = set()

        for msg_id in initial_msg_ids:
            for rel in relations_by_msg.get(msg_id, ()):
                evaluated_relations += 1
                r_score = compute_relation_score(
                    temporal_score=rel.temporal_score,
                    semantic_score=rel.semantic_score,
                    topic_score=rel.topic_score,
                    temporal_weight=params.temporal_weight,
                    semantic_weight=params.semantic_weight,
                    topic_weight=params.topic_weight,
                )
                if r_score is None:
                    skipped_incomplete += 1
                    continue

                if r_score < params.threshold:
                    below_threshold += 1
                    continue

                accepted_relations += 1
                target_msg_id = rel.other_message_id

                if target_msg_id in existing_set or target_msg_id in added_for_conv:
                    already_in_conversation += 1
                    continue

                added_for_conv.add(target_msg_id)
                expanded_conversations.add(conv_id)
                additions.append((conv_id, target_msg_id))
                if len(samples) < 10:
                    samples.append((conv_id, msg_id, target_msg_id, r_score))

    stats = {
        "evaluated_relations": evaluated_relations,
        "skipped_incomplete": skipped_incomplete,
        "below_threshold": below_threshold,
        "accepted_relations": accepted_relations,
        "already_in_conversation": already_in_conversation,
        "new_memberships": len(additions),
        "expanded_conversations": len(expanded_conversations),
    }
    return additions, stats, samples


async def load_conversations(conn: Any) -> dict[int, list[int]]:
    """Load all conversation IDs and their current member message IDs."""
    conv_rows = await conn.execute_query_dict(
        "SELECT id FROM conversation ORDER BY id ASC;"
    )
    conv_messages: dict[int, list[int]] = {int(r["id"]): [] for r in conv_rows}
    if not conv_messages:
        return conv_messages

    member_rows = await conn.execute_query_dict(
        """
        SELECT conversation_id, message_id
        FROM conversation_message
        ORDER BY conversation_id ASC, message_id ASC;
        """
    )
    for row in member_rows:
        cid = int(row["conversation_id"])
        mid = int(row["message_id"])
        if cid in conv_messages:
            conv_messages[cid].append(mid)

    return conv_messages


async def load_relations_for_messages(
    conn: Any,
    conversation_msg_ids: set[int],
    fetch_batch_size: int = FETCH_BATCH_SIZE,
) -> tuple[dict[int, list[NeighborRelation]], int]:
    """
    Stream `messagerelation` rows using keyset pagination and index bidirectional
    neighbors for messages that participate in at least one conversation.
    """
    relations_by_msg: dict[int, list[NeighborRelation]] = defaultdict(list)
    total_rows_scanned = 0
    last_id = 0

    while True:
        rows = await conn.execute_query_dict(
            """
            SELECT
                id,
                source_id,
                target_id,
                temporal_score,
                semantic_score,
                topic_score
            FROM messagerelation
            WHERE id > $1
            ORDER BY id ASC
            LIMIT $2;
            """,
            [last_id, fetch_batch_size],
        )
        if not rows:
            break

        total_rows_scanned += len(rows)
        last_id = int(rows[-1]["id"])

        for row in rows:
            src_id = int(row["source_id"])
            tgt_id = int(row["target_id"])
            if src_id == tgt_id:
                continue

            temporal_score = row["temporal_score"]
            semantic_score = row["semantic_score"]
            topic_score = row["topic_score"]

            if src_id in conversation_msg_ids:
                relations_by_msg[src_id].append(
                    NeighborRelation(
                        other_message_id=tgt_id,
                        temporal_score=temporal_score,
                        semantic_score=semantic_score,
                        topic_score=topic_score,
                    )
                )

            if tgt_id in conversation_msg_ids:
                relations_by_msg[tgt_id].append(
                    NeighborRelation(
                        other_message_id=src_id,
                        temporal_score=temporal_score,
                        semantic_score=semantic_score,
                        topic_score=topic_score,
                    )
                )

    return dict(relations_by_msg), total_rows_scanned


async def insert_conversation_additions(
    conn: Any,
    additions: list[tuple[int, int]],
    batch_size: int,
) -> None:
    """Bulk-insert newly matched `(conversation_id, message_id)` links."""
    for start in range(0, len(additions), batch_size):
        batch = additions[start : start + batch_size]
        conv_ids = [cid for cid, _ in batch]
        msg_ids = [mid for _, mid in batch]
        await conn.execute_query(
            """
            INSERT INTO conversation_message (conversation_id, message_id)
            SELECT cm.conversation_id, cm.message_id
            FROM unnest($1::int[], $2::int[]) AS cm(conversation_id, message_id)
            ON CONFLICT (conversation_id, message_id) DO NOTHING;
            """,
            [conv_ids, msg_ids],
        )


async def expand_conversations(
    params: ExpansionParams,
    dry_run: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_samples: int = 5,
) -> None:
    """Loop over all conversations and expand them via MessageRelation scores."""
    conn = Tortoise.get_connection("default")

    print("=" * 70)
    print("         EXPAND CONVERSATIONS USING MESSAGE RELATIONS")
    print("=" * 70)
    print(f"Mode: {'DRY RUN (read-only)' if dry_run else 'APPLY CHANGES'}")
    print(
        f"Parameters: temporal_weight={params.temporal_weight}, "
        f"semantic_weight={params.semantic_weight}, "
        f"topic_weight={params.topic_weight}, "
        f"threshold={params.threshold}"
    )

    weight_sum = params.temporal_weight + params.semantic_weight + params.topic_weight
    if any(
        w < 0
        for w in (params.temporal_weight, params.semantic_weight, params.topic_weight)
    ):
        print("[WARNING] One or more score weights are negative.")
    if abs(weight_sum - 1.0) > 1e-6:
        print(f"[INFO] Sum of score weights is {weight_sum:.6f} (not 1.0).")

    t0 = time.perf_counter()
    conv_messages = await load_conversations(conn)
    if not conv_messages:
        print("\n[WARNING] No conversations found in database.")
        print("Run `populate_reply_root_conversations.py` first to create initial conversations.")
        return

    total_initial_links = sum(len(mids) for mids in conv_messages.values())
    conversation_msg_ids = {
        mid for mids in conv_messages.values() for mid in mids
    }

    relations_by_msg, scanned_relations = await load_relations_for_messages(
        conn,
        conversation_msg_ids,
    )
    load_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    additions, stats, samples = find_conversation_additions(
        conv_messages=conv_messages,
        relations_by_msg=relations_by_msg,
        params=params,
    )
    eval_elapsed = time.perf_counter() - t1

    print(
        f"\nLoaded {len(conv_messages):,} conversations ({total_initial_links:,} messages) "
        f"and scanned {scanned_relations:,} relations in {load_elapsed:.2f}s."
    )
    print(f"Evaluated conversation graph in {eval_elapsed:.2f}s.")
    print("-" * 70)
    print("                         STATISTICS SUMMARY")
    print("-" * 70)
    print(f"Conversations Scanned:                {len(conv_messages):,}")
    print(f"Initial Conversation Messages:        {total_initial_links:,}")
    print(f"Relation Checks Evaluated:            {stats['evaluated_relations']:,}")
    print(f"Skipped (missing required score):     {stats['skipped_incomplete']:,}")
    print(f"Rejected (R < threshold):             {stats['below_threshold']:,}")
    print(f"Accepted (R >= threshold):            {stats['accepted_relations']:,}")
    print(f"Already in Conversation:              {stats['already_in_conversation']:,}")
    print(f"New Message Additions:                {stats['new_memberships']:,}")
    print(f"Conversations Expanded:               {stats['expanded_conversations']:,}")

    if show_samples > 0 and samples:
        print("\n" + "-" * 70)
        print(f"               SAMPLE ACCEPTED ADDITIONS (First {min(show_samples, len(samples))})")
        print("-" * 70)
        for conv_id, src_msg_id, added_msg_id, r_score in samples[:show_samples]:
            print(
                f"  • Conversation #{conv_id}: message #{src_msg_id} "
                f"<-> message #{added_msg_id} (R={r_score:.4f} >= {params.threshold})"
            )

    if dry_run:
        print("\n" + "=" * 70)
        print("[DRY RUN COMPLETE] Zero database writes performed.")
        print("=" * 70)
        return

    if not additions:
        print("\nNo new messages met the threshold. Nothing to insert.")
        return

    print(f"\nInserting {len(additions):,} new memberships in batches of {batch_size:,}...")
    t2 = time.perf_counter()
    async with in_transaction() as tx_conn:
        before_rows = await tx_conn.execute_query_dict(
            "SELECT COUNT(*) AS cnt FROM conversation_message;"
        )
        before_count = int(before_rows[0]["cnt"])

        await insert_conversation_additions(tx_conn, additions, batch_size=batch_size)

        after_rows = await tx_conn.execute_query_dict(
            "SELECT COUNT(*) AS cnt FROM conversation_message;"
        )
        after_count = int(after_rows[0]["cnt"])

    write_elapsed = time.perf_counter() - t2
    print("\n" + "=" * 70)
    print(f"Finished in {write_elapsed:.2f}s.")
    print(f"Inserted memberships: {after_count - before_count:,} (total: {after_count:,})")
    print("=" * 70)


def _resolve_param(
    parser: argparse.ArgumentParser,
    name: str,
    pos_value: float | None,
    opt_value: float | None,
) -> float:
    if pos_value is not None and opt_value is not None and pos_value != opt_value:
        parser.error(
            f"Conflicting values provided for {name}: "
            f"positional={pos_value} vs flag={opt_value}."
        )
    value = opt_value if opt_value is not None else pos_value
    if value is None:
        parser.error(
            f"Missing required parameter `{name}`.\n"
            "Provide all 4 values either positionally or with flags.\n"
            "Example (using sample paddles 0.15, 0.45, 0.40 and threshold 0.65):\n"
            "  python expand_conversations_by_relations.py 0.15 0.45 0.40 0.65"
        )
    if not math.isfinite(value):
        parser.error(f"Parameter `{name}` must be a finite number, got {value!r}.")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Expand conversations using weighted MessageRelation scores: "
            "R = w_S * S + w_T * (topic_score / 5) + w_tau * tau."
        )
    )
    parser.add_argument(
        "pos_temporal_weight",
        nargs="?",
        type=float,
        default=None,
        help="1. Weight/paddle for temporal_score (sample: 0.15).",
    )
    parser.add_argument(
        "pos_semantic_weight",
        nargs="?",
        type=float,
        default=None,
        help="2. Weight/paddle for semantic_score (sample: 0.45).",
    )
    parser.add_argument(
        "pos_topic_weight",
        nargs="?",
        type=float,
        default=None,
        help="3. Weight/paddle for normalized topic_score (sample: 0.40).",
    )
    parser.add_argument(
        "pos_threshold",
        nargs="?",
        type=float,
        default=None,
        help="4. Acceptance threshold for R (e.g. 0.65).",
    )
    parser.add_argument(
        "-t",
        "--temporal-weight",
        dest="opt_temporal_weight",
        metavar="TEMPORAL_WEIGHT",
        type=float,
        default=None,
        help="1. Weight/paddle for temporal_score (sample: 0.15).",
    )
    parser.add_argument(
        "-s",
        "--semantic-weight",
        dest="opt_semantic_weight",
        metavar="SEMANTIC_WEIGHT",
        type=float,
        default=None,
        help="2. Weight/paddle for semantic_score (sample: 0.45).",
    )
    parser.add_argument(
        "-p",
        "--topic-weight",
        dest="opt_topic_weight",
        metavar="TOPIC_WEIGHT",
        type=float,
        default=None,
        help="3. Weight/paddle for normalized topic_score (sample: 0.40).",
    )
    parser.add_argument(
        "-r",
        "--threshold",
        dest="opt_threshold",
        metavar="THRESHOLD",
        type=float,
        default=None,
        help="4. Acceptance threshold for R (e.g. 0.65).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Preview evaluation statistics without writing to the database.",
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
        default=5,
        help="Number of sample accepted additions to display (default: 5).",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional PostgreSQL DSN overriding database.TORTOISE_ORM / DATABASE_URL.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[ExpansionParams, argparse.Namespace]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.batch_size <= 0:
        parser.error("--batch-size must be a positive integer.")

    params = ExpansionParams(
        temporal_weight=_resolve_param(
            parser, "temporal_weight", args.pos_temporal_weight, args.opt_temporal_weight
        ),
        semantic_weight=_resolve_param(
            parser, "semantic_weight", args.pos_semantic_weight, args.opt_semantic_weight
        ),
        topic_weight=_resolve_param(
            parser, "topic_weight", args.pos_topic_weight, args.opt_topic_weight
        ),
        threshold=_resolve_param(
            parser, "threshold", args.pos_threshold, args.opt_threshold
        ),
    )
    return params, args


async def main() -> None:
    params, args = parse_args()
    config = build_tortoise_config(args.db_url)
    await Tortoise.init(config=config)
    try:
        await expand_conversations(
            params=params,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
            show_samples=args.show_samples,
        )
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
