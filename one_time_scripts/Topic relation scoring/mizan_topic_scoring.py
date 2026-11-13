import asyncio
from typing import Any

import aiohttp
from tortoise import Tortoise
from tortoise.transactions import in_transaction

from database import TORTOISE_ORM


# ============================================================
# Configuration
# ============================================================

API_URL = "http://127.0.0.1:8080/v1/systemone"

# انتخاب زبان پرامپت: "fa" برای فارسی یا "en" برای انگلیسی
PROMPT_LANG = "fa"

# اگر True باشد، امتیاز 0..5 مدل تقسیم بر 5 می‌شود تا در بازه 0.0 تا 1.0 ذخیره شود.
# اگر دیتابیس شما عدد 0 تا 5 ذخیره می‌کرد، این را False کنید.
NORMALIZE_TO_0_1 = True

BATCH_SIZE = 500
CONCURRENCY = 4

REQUEST_TIMEOUT = 120
MAX_RETRIES = 2

PRINT_API_ERRORS = True
PROGRESS_EVERY = 100


# ============================================================
# Prompts (English & Persian) - Using "criteria" list (2..10 levels)
# ============================================================

PROMPTS: dict[str, dict[str, Any]] = {
    "en": {
        "instructions": (
            "Rate topic relation between A and B. "
            "Judge shared subject, person, event, experience or context, not words alone. "
            "Different opinions about the same subject remain related. "
            "Resolve implicit references when reasonably clear."
        ),
        "criteria": [
            "Completely unrelated; no meaningful shared topic or context.",
            "Weakly related; only a vague or indirect connection.",
            "Moderately related; same broad context, but different main subjects.",
            "Clearly related; same topic, person, event, experience, or context.",
            "Strongly related; directly discuss the same subject or experience.",
            "Essentially the same topic; directly discuss the same specific subject or event.",
        ],
    },
    "fa": {
        "instructions": (
            "میزان ارتباط موضوعی بین پیام A و پیام B را ارزیابی کنید. "
            "معیار قضاوت، اشتراک در موضوع، شخص، رویداد، تجربه یا زمینه کلی است، نه صرفاً تشابه کلمات. "
            "نظرات مخالف درباره یک موضوع واحد همچنان مرتبط محسوب می‌شوند. "
            "ارجاعات ضمنی را در صورتی که به طور معقول واضح باشند، در نظر بگیرید."
        ),
        "criteria": [
            "کاملاً بی‌ربط؛ بدون هیچ موضوع یا زمینه مشترک معنادار.",
            "ارتباط ضعیف؛ تنها یک پیوند مبهم یا غیرمستقیم وجود دارد.",
            "ارتباط متوسط؛ زمینه کلی یکسان است، اما موضوعات اصلی متفاوتند.",
            "ارتباط واضح؛ موضوع، شخص، رویداد، تجربه یا زمینه مشترک است.",
            "ارتباط قوی؛ مستقیماً درباره یک موضوع یا تجربه یکسان صحبت می‌کنند.",
            "اساساً یک موضوع واحد؛ مستقیماً به یک موضوع یا رویداد خاص و یکسان می‌پردازند.",
        ],
    },
}


# ============================================================
# Mizan Local API (/v1/systemone)
# ============================================================

def extract_score_from_response(
    result: dict[str, Any],
    num_levels: int = 6,
) -> float | None:
    container = (
        result.get("answers")
        or result.get("questions")
        or result.get("data")
        or result
    )

    q_data = container.get("topic_relation") if isinstance(container, dict) else None
    if not isinstance(q_data, dict):
        q_data = container if isinstance(container, dict) else None
    if not isinstance(q_data, dict):
        return None

    raw_score: float | None = None

    if "score" in q_data and q_data["score"] is not None:
        raw_score = float(q_data["score"])
    else:
        probs = q_data.get("probabilities")
        if isinstance(probs, dict) and probs:
            raw_score = sum(float(k) * float(v) for k, v in probs.items())

    if raw_score is None:
        return None

    if NORMALIZE_TO_0_1 and (num_levels - 1) > 0:
        return raw_score / float(num_levels - 1)

    return raw_score


async def score(
    session: aiohttp.ClientSession,
    source_text: str,
    target_text: str,
    lang: str = PROMPT_LANG,
) -> float | None:

    prompt_cfg = PROMPTS[lang]
    criteria_list = prompt_cfg["criteria"]

    payload = {
        "state": (
            f"A: {source_text}\n"
            f"B: {target_text}"
        ),
        "questions": {
            "topic_relation": {
                "type": "score",
                "instructions": prompt_cfg["instructions"],
                "criteria": criteria_list,
            }
        },
    }

    try:
        async with session.post(API_URL, json=payload) as response:
            if response.status != 200:
                if PRINT_API_ERRORS:
                    body = await response.text()
                    print(f"[API ERROR] HTTP {response.status}: {body[:300]}")
                return None

            result: dict[str, Any] = await response.json()
            score_value = extract_score_from_response(
                result,
                num_levels=len(criteria_list),
            )

            if score_value is None:
                if PRINT_API_ERRORS:
                    print(f"[PARSE ERROR] Unexpected response format: {result}")
                return None

            return score_value

    except Exception as e:
        if PRINT_API_ERRORS:
            print(f"[CONNECTION ERROR] {e}")
        return None


# ============================================================
# Process one relation
# ============================================================

async def process_relation(
    session: aiohttp.ClientSession,
    relation: dict[str, Any],
) -> bool:

    relation_id = relation["id"]
    source_text = relation["source_text"]
    target_text = relation["target_text"]

    for _ in range(1, MAX_RETRIES + 1):
        result = await score(
            session=session,
            source_text=source_text,
            target_text=target_text,
            lang=PROMPT_LANG,
        )

        if result is None:
            await asyncio.sleep(0.5)
            continue

        async with in_transaction() as conn:
            await conn.execute_query(
                """
                UPDATE messagerelation
                SET topic_score = $1
                WHERE id = $2
                  AND topic_score IS NULL
                """,
                [
                    result,
                    relation_id,
                ],
            )

        print(f"[SUCCESS] relation={relation_id} topic_score={result:.4f}")
        return True

    return False


# ============================================================
# Fetch relations
# ============================================================

async def fetch_relations() -> list[dict[str, Any]]:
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
            [BATCH_SIZE],
        )

    return result


# ============================================================
# Main
# ============================================================

async def main():
    print(f"Starting Mizan local scoring | Prompt Language: {PROMPT_LANG.upper()}")
    print(f"Endpoint: {API_URL} | Concurrency: {CONCURRENCY}")

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
    connector = aiohttp.TCPConnector(
        limit=CONCURRENCY,
        limit_per_host=CONCURRENCY,
    )

    async with aiohttp.ClientSession(
        headers={"Content-Type": "application/json"},
        timeout=timeout,
        connector=connector,
    ) as session:

        completed = 0
        failed = 0
        total_processed = 0

        while True:
            relations = await fetch_relations()

            if not relations:
                break

            semaphore = asyncio.Semaphore(CONCURRENCY)

            async def worker(relation: dict[str, Any]) -> bool:
                async with semaphore:
                    return await process_relation(
                        session=session,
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
                    f"Total completed: {completed} | "
                    f"Failed: {failed}"
                )

        print("\n========================================")
        print("Done")
        print(f"Completed: {completed}")
        print(f"Failed:    {failed}")
        print(f"Processed: {total_processed}")
        print("========================================")


async def app():
    await Tortoise.init(config=TORTOISE_ORM)
    try:
        await main()
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(app())
