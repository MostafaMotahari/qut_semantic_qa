# export_messages_for_embedding.py

import asyncio
import csv

from tortoise import Tortoise

from src.models import Message
from database import TORTOISE_ORM


OUTPUT_FILE = "messages_for_embedding.csv"


async def main():
    await Tortoise.init(TORTOISE_ORM)

    try:
        with open(
            OUTPUT_FILE,
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as f:
            writer = csv.writer(f)

            writer.writerow([
                "id",
                "text",
            ])

            count = 0

            async for message in (
                Message
                .filter(normalized_text__isnull=False)
                .exclude(normalized_text="")
                .only("id", "normalized_text")
                .order_by("id")
            ):
                writer.writerow([
                    message.id,
                    message.normalized_text,
                ])

                count += 1

        print(f"Exported {count:,} messages.")
        print(f"File: {OUTPUT_FILE}")

    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
