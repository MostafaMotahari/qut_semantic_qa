import asyncio
import math
from collections import deque
from datetime import timedelta
from typing import Optional

from tortoise import Tortoise
from tortoise.transactions import in_transaction

from src.models import Message, MessageRelation
from database import TORTOISE_ORM


# ============================================================
# Configuration
# ============================================================

WINDOW_MINUTES = 5

# tau controls how quickly temporal relevance decreases.
# Using the window itself gives:
#   0 min  -> 1.00
#   1 min  -> 0.82
#   5 min  -> 0.37
TAU_SECONDS = WINDOW_MINUTES * 60

# Number of relations inserted in one DB operation.
BATCH_SIZE = 2000


# ============================================================
# Reply chain
# ============================================================

def build_reply_roots(
    parent_map: dict[int, Optional[int]],
) -> dict[int, int]:
    """
    Returns:
        message_id -> root_message_id

    Example:

        100
         └── 101
              └── 102

    becomes:

        100 -> 100
        101 -> 100
        102 -> 100

    Messages without a valid parent become their own root.
    """

    roots: dict[int, int] = {}

    for message_id in parent_map:
        if message_id in roots:
            continue

        current = message_id
        path: list[int] = []
        path_set: set[int] = set()

        while True:
            # Already resolved.
            if current in roots:
                root = roots[current]
                break

            # Broken/cyclic data protection.
            if current in path_set:
                # Extremely unlikely for Telegram data,
                # but don't let malformed data hang the process.
                root = current
                break

            path.append(current)
            path_set.add(current)

            parent = parent_map.get(current)

            # No parent or parent is not present in our dataset.
            if parent is None or parent not in parent_map:
                root = current
                break

            current = parent

        for node in path:
            roots[node] = root

    return roots


# ============================================================
# Temporal score
# ============================================================

def calculate_temporal_score(delta_seconds: float) -> float:
    """
    Exponential temporal decay.

    score(0) = 1
    score decreases as messages get farther apart.
    """

    return math.exp(-delta_seconds / TAU_SECONDS)


# ============================================================
# Main algorithm
# ============================================================

async def build_temporal_relations() -> None:
    window = timedelta(minutes=WINDOW_MINUTES)

    # --------------------------------------------------------
    # 1. Load reply relationships
    # --------------------------------------------------------

    print("Loading reply relationships...")

    reply_rows = await Message.all().values(
        "id",
        "reply_to_message_id",
    )

    parent_map: dict[int, Optional[int]] = {
        row["id"]: row["reply_to_message_id"]
        for row in reply_rows
    }

    print(f"Loaded {len(parent_map):,} messages.")

    # --------------------------------------------------------
    # 2. Resolve reply-chain roots
    # --------------------------------------------------------

    print("Resolving reply chains...")

    reply_roots = build_reply_roots(parent_map)

    print("Reply chains resolved.")

    # --------------------------------------------------------
    # 3. Load messages ordered by date
    # --------------------------------------------------------

    print("Loading messages ordered by date...")

    messages = await Message.all().order_by("date", "id").values(
        "id",
        "date",
    )

    print(f"Loaded {len(messages):,} messages.")

    # --------------------------------------------------------
    # 4. Sliding temporal window
    # --------------------------------------------------------

    # Each entry:
    #
    # (
    #     message_id,
    #     date,
    #     reply_root_id
    # )
    #
    active: deque[tuple[int, object, int]] = deque()

    relation_batch: list[MessageRelation] = []

    total_candidates = 0
    skipped_same_chain = 0
    created_relations = 0

    for current in messages:
        current_id = current["id"]
        current_date = current["date"]
        current_root = reply_roots.get(current_id, current_id)

        # ----------------------------------------------------
        # Remove messages outside the temporal window
        # ----------------------------------------------------

        min_date = current_date - window

        while active and active[0][1] < min_date:
            active.popleft()

        # ----------------------------------------------------
        # Compare current message against previous messages
        # ----------------------------------------------------

        for previous_id, previous_date, previous_root in active:
            total_candidates += 1

            # Both messages belong to the same Reply chain.
            #
            # Example:
            #
            # A -> B -> C
            #
            # A-B, A-C and B-C are all ignored.
            if previous_root == current_root:
                skipped_same_chain += 1
                continue

            delta_seconds = (
                current_date - previous_date
            ).total_seconds()

            # Safety check.
            if delta_seconds < 0:
                continue

            if delta_seconds > WINDOW_MINUTES * 60:
                continue

            temporal_score = calculate_temporal_score(
                delta_seconds
            )

            relation_batch.append(
                MessageRelation(
                    source_id=previous_id,
                    target_id=current_id,
                    temporal_score=temporal_score,
                    semantic_score=None,
                    topic_score=None,
                )
            )

            created_relations += 1

            # ------------------------------------------------
            # Batch insert
            # ------------------------------------------------

            if len(relation_batch) >= BATCH_SIZE:
                await MessageRelation.bulk_create(
                    relation_batch,
                    ignore_conflicts=True,
                )

                relation_batch.clear()

        # Add current message to active window.
        active.append(
            (
                current_id,
                current_date,
                current_root,
            )
        )

    # --------------------------------------------------------
    # 5. Insert remaining relations
    # --------------------------------------------------------

    if relation_batch:
        await MessageRelation.bulk_create(
            relation_batch,
            ignore_conflicts=True,
        )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print()
    print("Finished.")
    print(f"Temporal candidates:    {total_candidates:,}")
    print(f"Same-chain skipped:     {skipped_same_chain:,}")
    print(f"Relations generated:    {created_relations:,}")


# ============================================================
# Tortoise initialization
# ============================================================

async def main() -> None:
    await Tortoise.init(TORTOISE_ORM)

    try:
        await build_temporal_relations()
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
