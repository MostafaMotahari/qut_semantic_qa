import argparse
import asyncio
import os
from typing import Any

import aiohttp
from tortoise import Tortoise
from tortoise.transactions import in_transaction

from database import TORTOISE_ORM


# ============================================================
# Configuration (via Env Vars or Defaults)
# ============================================================

API_URL = os.getenv(
    "MIZAN_API_URL",
    "http://94.184.177.169:8080/v1/systemone",
)
API_KEY = os.getenv(
    "MIZAN_API_KEY",
    "llm990llm",  # Leave empty "" if you didn't set --api-key on llama-server
)

DEFAULT_CONCURRENCY = int(os.getenv("MIZAN_CONCURRENCY", "8"))
DEFAULT_BATCH_SIZE = int(os.getenv("MIZAN_BATCH_SIZE", "500"))

REQUEST_TIMEOUT = 60
MAX_RETRIES = 2
RETRY_DELAY = 1.0

# Set to True if you want the 0-5 weighted score normalized to 0.0-1.0
NORMALIZE_SCORE_TO_0_1 = False

PRINT_API_ERRORS = True
PROGRESS_EVERY = 100


# ============================================================
# Mizan / SystemOne Prompt
# ============================================================

QUESTION_KEY = "topic_relation"

QUESTION = (
    "Rate topic relation between A and B. "
    "Judge shared subject, person, event, experience or context, not words alone. "
    "Different opinions about the same subject remain related. "
    "Resolve implicit references when reasonably clear."
)

OPTIONS = [
    "Completely unrelated; no meaningful shared topic or context.",
    "Weakly related; only a vague or indirect connection.",
    "Moderately related; same broad context, but different main subjects.",
    "Clearly related; same topic, person, event, experience, or context.",
    "Strongly related; directly discuss the same subject or experience.",
    "Essentially the same topic; directly discuss the same specific subject or event.",
]


# ============================================================
# Mizan / SystemOne API Call
# ============================================================

async def score(
    session: aiohttp.ClientSession,
    api_url: str,
    source_text: str,
    target_text: str,
) -> float | None:
    payload = {
        "state": {
            "A": source_text,
            "B": target_text,
        },
        "questions": {
            QUESTION_KEY: {
                "type": "score",
                "instructions": QUESTION,
                "criteria": OPTIONS,
            }
        },
    }

    try:
        async with session.post(api_url, json=payload) as response:
            if response.status != 200:
                if PRINT_API_ERRORS:
                    body = await response.text()
                    print(f"[ERROR] HTTP {response.status}: {body[:300]}")
                return None

            result: dict[str, Any] = await response.json()

            # llama-server /v1/systemone places answers under "answers"
            answers = result.get("answers", result)
            if not isinstance(answers, dict):
                if PRINT_API_ERRORS:
                    print(f"[ERROR] Unexpected response structure: {result}")
                return None

            q_data = answers.get(QUESTION_KEY)
            if not isinstance(q_data, dict) or "score" not in q_data:
                if PRINT_API_ERRORS:
                    print(f"[ERROR] Missing score in response: {result}")
                return None

            raw_score = float(q_data["score"])

            if NORMALIZE_SCORE_TO_0_1:
                return raw_score / (len(OPTIONS) - 1)

            return raw_score

    except Exception as e:
        if PRINT_API_ERRORS:
            print(f"[ERROR] Request exception: {e}")
        return None


# ============================================================
# Process one relation
# ============================================================

async def process_relation(
    session: aiohttp.ClientSession,
    api_url: str,
    relation: dict[str, Any],
) -> bool:
    relation_id = relation["id"]
    source_text = relation["source_text"]
    target_text = relation["target_text"]

    for attempt in range(1, MAX_RETRIES + 1):
        result = await score(
            session=session,
            api_url=api_url,
            source_text=source_text,
            target_text=target_text,
        )

        if result is None:
            if attempt < MAX_RETRIES:
                await asyncio.sleep(RETRY_DELAY)
            continue

        async with in_transaction() as conn:
            await conn.execute_query(
                """
                UPDATE messagerelation
                SET topic_score = $1
                WHERE id = $2
                  AND topic_score IS NULL
                """,
                [result, relation_id],
            )

        print(f"[SUCCESS] relation={relation_id} topic_score={result:.4f}")
        return True

    return False


# ============================================================
# Fetch relations
# ============================================================

async def fetch_relations(batch_size: int) -> list[dict[str, Any]]:
    async with in_transaction() as conn:
        result = await conn.execute_query_dict(
            """
            SELECT
                r.id,
                r.source_id,
                r.target_id,
                s.normalized_text AS source_text,
                t.normalized_text AS target_text
            FROM messagerelation AS r
            JOIN message AS s
                ON s.id = r.source_id
            JOIN message AS t
                ON t.id = r.target_id
            WHERE r.topic_score IS NULL
              AND s.normalized_text IS NOT NULL
              AND t.normalized_text IS NOT NULL
            ORDER BY r.id
            LIMIT $1
            """,
            [batch_size],
        )

    return result


# ============================================================
# Main
# ============================================================

async def main(api_url: str, api_key: str, concurrency: int, batch_size: int):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
    connector = aiohttp.TCPConnector(
        limit=concurrency,
        limit_per_host=concurrency,
    )

    print(
        f"Starting scoring against {api_url} | "
        f"Concurrency: {concurrency} | Batch size: {batch_size}"
    )

    async with aiohttp.ClientSession(
        headers=headers,
        timeout=timeout,
        connector=connector,
    ) as session:
        completed = 0
        failed = 0
        total_processed = 0
        semaphore = asyncio.Semaphore(concurrency)

        while True:
            relations = await fetch_relations(batch_size)
            if not relations:
                break

            async def worker(relation: dict[str, Any]) -> bool:
                async with semaphore:
                    return await process_relation(
                        session=session,
                        api_url=api_url,
                        relation=relation,
                    )

            tasks = [worker(relation) for relation in relations]
            results = await asyncio.gather(*tasks, return_exceptions=False)

            batch_completed = sum(1 for r in results if r)
            batch_failed = len(results) - batch_completed

            completed += batch_completed
            failed += batch_failed
            total_processed += len(results)

            if completed > 0 and completed % PROGRESS_EVERY == 0:
                print(f"Completed: {completed} | Failed: {failed}")
            elif batch_completed > 0:
                print(
                    f"Batch completed: {batch_completed} | "
                    f"Total completed: {completed} | Failed: {failed}"
                )

            # Avoid an infinite loop if every single item in the batch failed
            if batch_completed == 0:
                print(
                    "[WARNING] Entire batch failed. Stopping to prevent an infinite retry loop."
                )
                break

        print("\n========================================")
        print("Done")
        print(f"Completed: {completed}")
        print(f"Failed:    {failed}")
        print(f"Processed: {total_processed}")
        print("========================================")


# ============================================================
# Entry point & CLI Arguments
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run topic scoring against a Mizan-v3-3B llama-server."
    )
    parser.add_argument(
        "-c",
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Number of concurrent requests (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"DB fetch batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=API_URL,
        help="Mizan /v1/systemone endpoint URL",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=API_KEY,
        help="Bearer API key for llama-server",
    )
    return parser.parse_args()


async def app():
    args = parse_args()
    await Tortoise.init(config=TORTOISE_ORM)
    try:
        await main(
            api_url=args.url,
            api_key=args.api_key,
            concurrency=args.concurrency,
            batch_size=args.batch_size,
        )
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(app())
