import asyncio
import os

import numpy as np
from tortoise import Tortoise
from tortoise.transactions import in_transaction

from src.models import Message
from database import TORTOISE_ORM


EMBEDDINGS_FILE = "embeddings.dat"
IDS_FILE = "message_ids.npy"

EMBEDDING_DIM = 1024
BATCH_SIZE = 1000


def vector_to_pgvector(vector: np.ndarray) -> str:
    """
    Convert float32 numpy vector to pgvector literal.
    """
    return "[" + ",".join(map(str, vector)) + "]"


async def import_embeddings():
    # Load message IDs
    message_ids = np.load(IDS_FILE)

    # Open embeddings without loading everything into RAM
    embeddings = np.memmap(
        EMBEDDINGS_FILE,
        dtype=np.float32,
        mode="r",
        shape=(len(message_ids), EMBEDDING_DIM),
    )

    print(f"Embeddings: {len(embeddings):,}")
    print(f"IDs:        {len(message_ids):,}")

    if len(message_ids) != len(embeddings):
        raise ValueError(
            f"IDs count ({len(message_ids)}) != "
            f"embeddings count ({len(embeddings)})"
        )

    total_updated = 0

    for start in range(0, len(message_ids), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(message_ids))

        batch_ids = message_ids[start:end]
        batch_embeddings = embeddings[start:end]

        values = []
        params = []

        for message_id, embedding in zip(
            batch_ids,
            batch_embeddings,
        ):
            param_id = len(params) + 1
            param_vector = param_id + 1

            values.append(
                f"(${param_id}::integer, ${param_vector}::vector)"
            )

            params.append(int(message_id))
            params.append(vector_to_pgvector(embedding))

        query = f"""
            UPDATE message AS m
            SET embedding = v.embedding
            FROM (
                VALUES
                    {", ".join(values)}
            ) AS v(id, embedding)
            WHERE m.id = v.id
        """

        async with in_transaction() as conn:
            await conn.execute_query(query, params)

        total_updated += len(batch_ids)

        print(
            f"Imported: {total_updated:,}/{len(message_ids):,}"
        )

    del embeddings

    print()
    print("Done.")


async def main():
    await Tortoise.init(TORTOISE_ORM)

    try:
        await import_embeddings()
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
