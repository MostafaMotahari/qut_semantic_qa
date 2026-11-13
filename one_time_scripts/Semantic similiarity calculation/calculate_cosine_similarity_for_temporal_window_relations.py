import asyncio

from tortoise import Tortoise
from tortoise.transactions import in_transaction

from src.models import MessageRelation
from database import TORTOISE_ORM


BATCH_SIZE = 5000


async def update_semantic_scores() -> None:
    total_updated = 0

    while True:
        async with in_transaction() as conn:
            result = await conn.execute_query_dict(
                """
                WITH batch AS (
                    SELECT
                        r.id,
                        s.embedding AS source_embedding,
                        t.embedding AS target_embedding
                    FROM messagerelation AS r
                    JOIN message AS s
                        ON s.id = r.source_id
                    JOIN message AS t
                        ON t.id = r.target_id
                    WHERE r.semantic_score IS NULL
                      AND s.embedding IS NOT NULL
                      AND t.embedding IS NOT NULL
                    ORDER BY r.id
                    LIMIT $1
                )
                UPDATE messagerelation AS r
                SET semantic_score =
                    1 - (batch.source_embedding <=> batch.target_embedding)
                FROM batch
                WHERE r.id = batch.id
                RETURNING r.id
                """,
                [BATCH_SIZE],
            )

        updated = len(result)

        if updated == 0:
            break

        total_updated += updated

        print(
            f"Updated {updated} relations "
            f"(total: {total_updated})"
        )

    print(f"Done. Total updated: {total_updated}")


async def main() -> None:
    await Tortoise.init(TORTOISE_ORM)

    try:
        await update_semantic_scores()
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
