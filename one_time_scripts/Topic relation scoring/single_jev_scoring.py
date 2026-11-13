import asyncio
from typing import Any

import aiohttp
from tortoise import Tortoise
from tortoise.transactions import in_transaction
from database import TORTOISE_ORM


# ============================================================
# Configuration
# ============================================================

API_URL = "https://jev-ai.net/api/openjev/decide"

BATCH_SIZE = 100

# تعداد requestهایی که همزمان اجرا می‌شوند.
# مثال:
#   5  -> محافظه‌کارانه
#   10 -> مناسب
#   20 -> سریع‌تر، ولی فشار بیشتر روی API
CONCURRENCY = 10

REQUEST_TIMEOUT = 60

MAX_RETRIES = 3


# ============================================================
# JEV Prompt
# ============================================================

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
# HTTP Headers
# ============================================================

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64; rv:150.0) "
        "Gecko/20100101 Firefox/150.0"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://jev-ai.net/",
    "Content-Type": "application/json",
    "Origin": "https://jev-ai.net",
}


# ============================================================
# Cookies
# ============================================================

COOKIES = {
    "PARAGLIDE_LOCALE": "en",

    "_ga_3K9Y7BLFX5": "GS2.1.s1790944626$o1$g1$t1790948250$j54$l0$h0",
    "_ga": "GA1.1.1917453526.1790944626",

    "g_state": "{\"i_l\":1,\"i_ll\":1790944634045,\"i_b\":\"EvxDGuzvctPKepW/ZyhsnUad73fyxTP+/xeIxDl5/KY\",\"i_e\":{\"enable_itp_optimization\":24},\"i_et\":1790944634045}",

    "__Secure-better-auth.session_token": "LG5rL5IItomRVVPjO3vR8yGZmOtflKZF.Z%2FnBQm%2BT9%2B7v2sA%2FnKO7W1o8HbTesdaDq5VaeW%2B7N40%3D",
}


# ============================================================
# JEV API
# ============================================================

async def score(
    session: aiohttp.ClientSession,
    a: str,
    b: str,
) -> dict[str, Any]:

    payload = {
        "type": "score",

        "state": (
            f"A: {a}\n"
            f"B: {b}"
        ),

        "question": QUESTION,
        "options": OPTIONS,
    }

    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            async with session.post(
                API_URL,
                json=payload,
            ) as response:

                response_text = await response.text()

                if not response.ok:
                    raise RuntimeError(
                        f"HTTP {response.status}: {response_text}"
                    )

                try:
                    body = await response.json(
                        content_type=None
                    )
                except Exception:
                    raise RuntimeError(
                        "Server returned non-JSON response:\n"
                        f"{response_text}"
                    )

                if "data" not in body:
                    raise RuntimeError(
                        f"Unexpected API response:\n{body}"
                    )

                return body["data"]

        except Exception as exc:

            last_error = exc

            print(
                f"Request failed "
                f"(attempt {attempt}/{MAX_RETRIES}): "
                f"{type(exc).__name__}: {exc}"
            )

            if attempt < MAX_RETRIES:
                await asyncio.sleep(2 * attempt)

    raise RuntimeError(
        f"JEV request failed after {MAX_RETRIES} attempts: "
        f"{last_error}"
    )


# ============================================================
# Score extraction
# ============================================================

def extract_score(
    result: dict[str, Any],
) -> float:

    value = result.get("score")

    if value is None:
        raise RuntimeError(
            f"JEV response does not contain score: {result}"
        )

    try:
        return float(value)

    except (TypeError, ValueError):
        raise RuntimeError(
            f"Invalid score: {value}"
        )


# ============================================================
# Database
# ============================================================

async def get_next_batch() -> list[dict[str, Any]]:

    async with in_transaction() as conn:

        rows = await conn.execute_query_dict(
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
            [BATCH_SIZE],
        )

    return rows


async def update_topic_score(
    relation_id: int,
    topic_score: float,
) -> None:

    async with in_transaction() as conn:

        await conn.execute_query(
            """
            UPDATE messagerelation
            SET topic_score = $1
            WHERE id = $2
              AND topic_score IS NULL
            """,
            [
                topic_score,
                relation_id,
            ],
        )


# ============================================================
# Process One Relation
# ============================================================

async def process_relation(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    row: dict[str, Any],
) -> bool:

    relation_id = row["id"]

    source_text = row["source_text"]
    target_text = row["target_text"]

    async with semaphore:

        try:

            result = await score(
                session=session,
                a=source_text,
                b=target_text,
            )

            topic_score = extract_score(result)

            await update_topic_score(
                relation_id=relation_id,
                topic_score=topic_score,
            )

            print(
                f"[OK] "
                f"relation={relation_id} "
                f"topic_score={topic_score:.4f}"
            )

            return True

        except Exception as exc:

            print(
                f"[FAILED] "
                f"relation={relation_id} "
                f"{type(exc).__name__}: {exc}"
            )

            return False


# ============================================================
# Process Batch
# ============================================================

async def process_batch(
    session: aiohttp.ClientSession,
    rows: list[dict[str, Any]],
) -> tuple[int, int]:

    semaphore = asyncio.Semaphore(CONCURRENCY)

    tasks = [
        process_relation(
            session=session,
            semaphore=semaphore,
            row=row,
        )
        for row in rows
    ]

    results = await asyncio.gather(
        *tasks,
        return_exceptions=False,
    )

    successful = sum(results)
    failed = len(results) - successful

    return successful, failed


# ============================================================
# Main Processing
# ============================================================

async def process_topic_scores() -> None:

    total_processed = 0
    total_failed = 0

    timeout = aiohttp.ClientTimeout(
        total=REQUEST_TIMEOUT,
    )

    async with aiohttp.ClientSession(
        headers=HEADERS,
        cookies=COOKIES,
        timeout=timeout,
    ) as session:

        while True:

            rows = await get_next_batch()

            if not rows:
                break

            print()
            print("=" * 80)
            print(
                f"Processing batch: {len(rows)} relations "
                f"(concurrency={CONCURRENCY})"
            )
            print("=" * 80)

            successful, failed = await process_batch(
                session=session,
                rows=rows,
            )

            total_processed += successful
            total_failed += failed

            print()
            print(
                f"Batch finished: "
                f"{successful} succeeded, "
                f"{failed} failed"
            )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print(f"Processed: {total_processed}")
    print(f"Failed:    {total_failed}")


# ============================================================
# Tortoise
# ============================================================

async def main() -> None:

    await Tortoise.init(TORTOISE_ORM)

    try:
        await process_topic_scores()

    finally:
        await Tortoise.close_connections()


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())

