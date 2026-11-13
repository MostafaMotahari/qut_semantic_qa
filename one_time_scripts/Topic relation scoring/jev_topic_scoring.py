import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from tortoise import Tortoise
from tortoise.transactions import in_transaction

from database import TORTOISE_ORM


# ============================================================
# Configuration
# ============================================================

API_URL = "https://jev-ai.net/api/openjev/decide"

BATCH_SIZE = 500
CONCURRENCY = 1000

REQUEST_TIMEOUT = 60
MAX_RETRIES = 1

# JEV rate limit:
# 8 requests / 60 seconds / IP
PROXY_REQUEST_LIMIT = 8
PROXY_WINDOW = 60.0

# وقتی JEV صراحتاً rate-limit کرد.
RATE_LIMIT_COOLDOWN = 60.0

# proxyهایی که connection error می‌دهند، آخرین اولویت
# هستند. بعد از این مدت دوباره اجازه‌ی تست دارند.
FAILED_PROXY_COOLDOWN = 300.0

# اگر False باشد، خطاهای مربوط به proxy چاپ نمی‌شوند.
PRINT_PROXY_ERRORS = False

# تعداد relationهای موفق را هر چند مورد یک بار چاپ کنیم.
PROGRESS_EVERY = 100

PROXY_FILE = "valid_proxies.txt"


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
# HTTP Headers / Cookies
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


# مقدار cookie فعلی خودت را اینجا نگه دار.
# مقدار واقعی را داخل کد عمومی/گیت قرار نده.
COOKIES = {
    # "session": "YOUR_SESSION_COOKIE",
}


# ============================================================
# Proxy
# ============================================================

@dataclass
class Proxy:
    url: str

    # زمان شروع requestهای اخیر
    request_times: deque[float] = field(
        default_factory=deque,
    )

    # زمان آخرین استفاده
    last_used: float = 0.0

    # اگر proxy به خاطر rate limit متوقف شده باشد
    cooldown_until: float = 0.0

    # اگر proxy connection error داده باشد
    failed_until: float = 0.0

    # تعداد failureهای متوالی
    consecutive_failures: int = 0


def load_proxies(path: str) -> list[str]:
    proxies = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            proxy = line.strip()

            if not proxy:
                continue

            if proxy.startswith("#"):
                continue

            # اگر scheme نداشت، HTTP در نظر بگیر.
            if "://" not in proxy:
                proxy = f"http://{proxy}"

            proxies.append(proxy)

    # حذف duplicateها، با حفظ ترتیب
    proxies = list(dict.fromkeys(proxies))

    if not proxies:
        raise RuntimeError("No proxies found.")

    return proxies


class ProxyPool:

    def __init__(self, proxies: list[str]):
        if not proxies:
            raise RuntimeError("Proxy pool is empty.")

        self.proxies = [
            Proxy(url=proxy)
            for proxy in proxies
        ]

        self.lock = asyncio.Lock()

    @staticmethod
    def _cleanup_request_times(
        proxy: Proxy,
        now: float,
    ) -> None:

        cutoff = now - PROXY_WINDOW

        while (
            proxy.request_times
            and proxy.request_times[0] <= cutoff
        ):
            proxy.request_times.popleft()

    @staticmethod
    def _has_capacity(
        proxy: Proxy,
    ) -> bool:

        return (
            len(proxy.request_times)
            < PROXY_REQUEST_LIMIT
        )

    @staticmethod
    def _is_healthy(
        proxy: Proxy,
        now: float,
    ) -> bool:

        return (
            proxy.consecutive_failures == 0
            and proxy.failed_until <= now
        )

    @staticmethod
    def _is_available(
        proxy: Proxy,
        now: float,
    ) -> bool:

        return (
            proxy.cooldown_until <= now
            and proxy.failed_until <= now
        )

    async def acquire(self) -> Proxy:

        while True:

            async with self.lock:

                now = time.monotonic()

                healthy_candidates: list[Proxy] = []
                fallback_candidates: list[Proxy] = []

                next_available_at: float | None = None

                for proxy in self.proxies:

                    self._cleanup_request_times(
                        proxy,
                        now,
                    )

                    # ------------------------------------------------
                    # Proxy در cooldown است
                    # ------------------------------------------------

                    if proxy.cooldown_until > now:

                        candidate_time = (
                            proxy.cooldown_until
                        )

                        if (
                            next_available_at is None
                            or candidate_time < next_available_at
                        ):
                            next_available_at = candidate_time

                        continue

                    # ------------------------------------------------
                    # Proxy در failed cooldown است
                    # ------------------------------------------------

                    if proxy.failed_until > now:

                        candidate_time = (
                            proxy.failed_until
                        )

                        if (
                            next_available_at is None
                            or candidate_time < next_available_at
                        ):
                            next_available_at = candidate_time

                        continue

                    # ------------------------------------------------
                    # Proxy ظرفیت ندارد
                    # ------------------------------------------------

                    if not self._has_capacity(proxy):

                        if proxy.request_times:

                            candidate_time = (
                                proxy.request_times[0]
                                + PROXY_WINDOW
                            )

                            if (
                                next_available_at is None
                                or candidate_time < next_available_at
                            ):
                                next_available_at = candidate_time

                        continue

                    # ------------------------------------------------
                    # Proxy آماده‌ی استفاده است
                    # ------------------------------------------------

                    if self._is_healthy(proxy, now):

                        healthy_candidates.append(proxy)

                    else:

                        fallback_candidates.append(proxy)

                # ====================================================
                # اول proxyهای سالم
                # ====================================================

                if healthy_candidates:

                    # بیشترین ظرفیت باقی‌مانده را ترجیح بده.
                    #
                    # این باعث می‌شود تا زمانی که یک proxy سالم
                    # ظرفیت دارد، بیشترین استفاده از همان proxy
                    # انجام شود.
                    proxy = max(
                        healthy_candidates,
                        key=lambda p: (
                            PROXY_REQUEST_LIMIT
                            - len(p.request_times),
                            -p.last_used,
                        ),
                    )

                    proxy.request_times.append(now)
                    proxy.last_used = now

                    return proxy

                # ====================================================
                # اگر سالم آماده نداریم، fallback
                # ====================================================

                if fallback_candidates:

                    # کمترین failure را اول امتحان کن.
                    proxy = min(
                        fallback_candidates,
                        key=lambda p: (
                            p.consecutive_failures,
                            p.last_used,
                        ),
                    )

                    proxy.request_times.append(now)
                    proxy.last_used = now

                    return proxy

                # ====================================================
                # هیچ proxy آماده‌ای نیست
                # ====================================================

                if next_available_at is None:

                    # نباید اتفاق بیفتد، ولی برای جلوگیری از
                    # busy-loop یک sleep کوچک داریم.
                    wait_time = 1.0

                else:

                    wait_time = max(
                        0.05,
                        next_available_at - now,
                    )

            await asyncio.sleep(wait_time)

    async def mark_success(
        self,
        proxy: Proxy,
    ) -> None:

        async with self.lock:

            # proxy دوباره سالم محسوب می‌شود.
            proxy.consecutive_failures = 0
            proxy.failed_until = 0.0

    async def mark_rate_limited(
        self,
        proxy: Proxy,
    ) -> None:

        async with self.lock:

            # proxy خراب نیست؛ فقط JEV برای این IP
            # rate-limit اعمال کرده است.
            proxy.cooldown_until = (
                time.monotonic()
                + RATE_LIMIT_COOLDOWN
            )

    async def mark_failure(
        self,
        proxy: Proxy,
    ) -> None:

        async with self.lock:

            proxy.consecutive_failures += 1

            # proxy به آخرین اولویت می‌رود.
            proxy.failed_until = (
                time.monotonic()
                + FAILED_PROXY_COOLDOWN
            )


# ============================================================
# JEV API
# ============================================================

async def score(
    session: aiohttp.ClientSession,
    proxy_pool: ProxyPool,
    proxy: Proxy,
    source_text: str,
    target_text: str,
) -> float | None:

    payload = {
        "type": "score",
        "state": (
            f"A: {source_text}\n"
            f"B: {target_text}"
        ),
        "question": QUESTION,
        "options": OPTIONS,
    }

    try:

        async with session.post(
            API_URL,
            json=payload,
            proxy=proxy.url,
        ) as response:

            # ====================================================
            # Rate limit
            # ====================================================

            if response.status == 429:

                await proxy_pool.mark_rate_limited(
                    proxy
                )

                if PRINT_PROXY_ERRORS:
                    body = await response.text()

                    print(
                        f"Rate limited "
                        f"({proxy.url}): "
                        f"{body[:300]}"
                    )

                return None

            # ====================================================
            # Other HTTP errors
            # ====================================================

            if response.status != 200:

                if PRINT_PROXY_ERRORS:
                    body = await response.text()

                    print(
                        f"Proxy/API error "
                        f"({proxy.url}) - "
                        f"HTTP {response.status}: "
                        f"{body[:300]}"
                    )

                return None

            result: dict[str, Any] = await response.json()

            # ====================================================
            # JEV response
            #
            # این بخش عمداً همان منطق فعلی است.
            # ====================================================

            data = result.get("data")

            if not isinstance(data, dict):

                if PRINT_PROXY_ERRORS:
                    print(
                        f"Invalid JEV response "
                        f"({proxy.url}): {result}"
                    )

                # چون response از proxy رسیده، proxy سالم است.
                await proxy_pool.mark_success(proxy)

                return None

            score_value = data.get("score")

            if score_value is None:

                if PRINT_PROXY_ERRORS:
                    print(
                        f"Invalid JEV response "
                        f"({proxy.url}): {result}"
                    )

                # proxy سالم است؛ پاسخ JEV فقط score نداشت.
                await proxy_pool.mark_success(proxy)

                return None

            # ====================================================
            # موفقیت واقعی
            # ====================================================

            await proxy_pool.mark_success(proxy)

            return float(score_value)

    except Exception as e:

        # connection reset / timeout / disconnect / ...
        await proxy_pool.mark_failure(proxy)

        if PRINT_PROXY_ERRORS:
            print(
                f"Proxy error ({proxy.url}): {e}"
            )

        return None


# ============================================================
# Process one relation
# ============================================================

async def process_relation(
    session: aiohttp.ClientSession,
    proxy_pool: ProxyPool,
    relation: dict[str, Any],
) -> bool:

    relation_id = relation["id"]

    source_text = relation["source_text"]
    target_text = relation["target_text"]

    for attempt in range(1, MAX_RETRIES + 1):

        # هر attempt یک proxy بر اساس وضعیت فعلی pool می‌گیرد.
        proxy = await proxy_pool.acquire()

        result = await score(
            session=session,
            proxy_pool=proxy_pool,
            proxy=proxy,
            source_text=source_text,
            target_text=target_text,
        )

        if result is None:
            continue

        # فقط در صورت موفقیت DB را update کن.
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

        # گزارش request موفق
        print(
            f"[SUCCESS] relation={relation_id} "
            f"topic_score={result:.4f}"
        )

        return True

    # تمام retryها شکست خوردند.
    # topic_score همچنان NULL باقی می‌ماند.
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

    # --------------------------------------------------------
    # Load proxies
    # --------------------------------------------------------

    proxy_urls = load_proxies(PROXY_FILE)

    print(
        f"Loaded {len(proxy_urls)} proxies."
    )

    proxy_pool = ProxyPool(proxy_urls)

    # --------------------------------------------------------
    # HTTP session
    # --------------------------------------------------------

    timeout = aiohttp.ClientTimeout(
        total=REQUEST_TIMEOUT,
    )

    connector = aiohttp.TCPConnector(
        limit=CONCURRENCY,
        limit_per_host=CONCURRENCY,
    )

    async with aiohttp.ClientSession(
        headers=HEADERS,
        cookies=COOKIES,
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

            semaphore = asyncio.Semaphore(
                CONCURRENCY
            )

            async def worker(
                relation: dict[str, Any],
            ) -> bool:

                async with semaphore:

                    return await process_relation(
                        session=session,
                        proxy_pool=proxy_pool,
                        relation=relation,
                    )

            tasks = [
                worker(relation)
                for relation in relations
            ]

            results = await asyncio.gather(
                *tasks,
                return_exceptions=False,
            )

            batch_completed = sum(
                1
                for result in results
                if result
            )

            batch_failed = (
                len(results)
                - batch_completed
            )

            completed += batch_completed
            failed += batch_failed
            total_processed += len(results)

            # --------------------------------------------
            # Progress
            # --------------------------------------------

            if (
                completed > 0
                and completed % PROGRESS_EVERY == 0
            ):

                print(
                    f"Completed: {completed} | "
                    f"Failed: {failed}"
                )

            elif batch_completed > 0:

                print(
                    f"Batch completed: "
                    f"{batch_completed} | "
                    f"Total completed: {completed} | "
                    f"Failed: {failed}"
                )

        print()
        print(
            "========================================"
        )
        print("Done")
        print(f"Completed: {completed}")
        print(f"Failed:    {failed}")
        print(f"Processed: {total_processed}")
        print(
            "========================================"
        )


# ============================================================
# Entry point
# ============================================================

async def app():

    await Tortoise.init(
        config=TORTOISE_ORM,
    )

    try:
        await main()

    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(app())
