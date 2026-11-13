import asyncio
import random
import statistics
import time
from typing import Any

import aiohttp

# ============================================================
# Configuration
# ============================================================

API_URL = "https://weblog-pensions-membrane-connecting.trycloudflare.com/v1/systemone"

# Concurrency levels to test in Phase 2
CONCURRENCY_LEVELS = [1, 2, 4, 8, 16]
REQUESTS_PER_LEVEL = 16

# Approximate character lengths to test in Phase 3
PAYLOAD_CHAR_SIZES = [500, 1500, 3500, 7000, 11000, 15000]

REQUEST_TIMEOUT = 60.0
MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = {429, 502, 503, 504, 520, 522, 524}

PROMPTS = {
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
# Helper Functions
# ============================================================

def extract_score(result: dict[str, Any]) -> float | None:
    """
    Extracts the score from /v1/systemone response.
    For 6 criteria levels, llama-server returns a weighted index in [0.0, 5.0].
    """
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

    if "score" in q_data and q_data["score"] is not None:
        return float(q_data["score"])

    probs = q_data.get("probabilities")
    if isinstance(probs, dict) and probs:
        return sum(float(k) * float(v) for k, v in probs.items())

    return None


async def send_request(
    session: aiohttp.ClientSession,
    text_a: str,
    text_b: str,
    lang: str = "fa",
) -> tuple[bool, float, float | None, str]:
    cfg = PROMPTS[lang]
    payload = {
        "state": f"A: {text_a}\nB: {text_b}",
        "questions": {
            "topic_relation": {
                "type": "score",
                "instructions": cfg["instructions"],
                "criteria": cfg["criteria"],
            }
        },
    }

    last_err = ""
    latency = 0.0

    for attempt in range(1, MAX_RETRIES + 1):
        start = time.perf_counter()
        try:
            async with session.post(API_URL, json=payload) as resp:
                latency = time.perf_counter() - start

                if resp.status != 200:
                    body = await resp.text()
                    last_err = f"HTTP {resp.status}: {body[:140]}"
                    if resp.status in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
                        await asyncio.sleep(0.25 * attempt + random.uniform(0.0, 0.15))
                        continue
                    return False, latency, None, last_err

                data = await resp.json()
                score = extract_score(data)
                if score is None:
                    return False, latency, None, f"Unparseable JSON: {str(data)[:140]}"

                return True, latency, score, ""

        except asyncio.TimeoutError:
            latency = time.perf_counter() - start
            last_err = "Timeout"
            if attempt < MAX_RETRIES:
                await asyncio.sleep(0.25 * attempt)
                continue
            return False, latency, None, last_err

        except (
            aiohttp.ClientConnectionError,  # Covers ClientOSError [Errno 104] & ServerDisconnectedError
            aiohttp.ClientPayloadError,
            ConnectionResetError,
        ) as e:
            latency = time.perf_counter() - start
            last_err = f"{type(e).__name__}: {e}"
            if attempt < MAX_RETRIES:
                await asyncio.sleep(0.25 * attempt + random.uniform(0.0, 0.2))
                continue
            return False, latency, None, last_err

        except Exception as e:
            latency = time.perf_counter() - start
            return False, latency, None, f"{type(e).__name__}: {e}"

    return False, latency, None, last_err


def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_data) - 1)
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])


# ============================================================
# Phase 1: Smoke Test
# ============================================================

async def run_smoke_test(session: aiohttp.ClientSession) -> bool:
    print("\n" + "=" * 70)
    print("PHASE 1: SMOKE TEST (Connectivity & Calibration Sanity, Scale 0..5)")
    print("=" * 70)

    test_cases = [
        (
            "FA - High Relation (Same Topic, Opposite Opinion)",
            "fa",
            "بیت‌کوین بهترین دارایی برای حفظ ارزش پول در برابر تورم است.",
            "سرمایه‌گذاری در بیت‌کوین بسیار پرریسک است و ارزش واقعی ندارد.",
        ),
        (
            "FA - Unrelated Topics",
            "fa",
            "طرز تهیه قورمه‌سبزی اصیل ایرانی با سبزی تازه.",
            "کارت گرافیک انویدیا مدل کوادرو برای لپ‌تاپ‌های مهندسی.",
        ),
        (
            "EN - High Relation",
            "en",
            "Our Postgres database migration failed due to a foreign key constraint.",
            "Fixing the broken SQL schema migration on the production Postgres server.",
        ),
        (
            "EN - Unrelated Topics",
            "en",
            "The flight to Tokyo was delayed by three hours due to snow.",
            "How to bake sourdough bread in a Dutch oven.",
        ),
    ]

    all_passed = True
    for label, lang, text_a, text_b in test_cases:
        ok, latency, score, err = await send_request(session, text_a, text_b, lang)
        if ok:
            print(f"[PASS] {label:<50} | Score: {score:.4f}/5.0 | {latency*1000:6.0f} ms")
        else:
            print(f"[FAIL] {label:<50} | Error: {err}")
            all_passed = False

    return all_passed


# ============================================================
# Phase 2: Concurrency & Throughput Sweep
# ============================================================

async def run_concurrency_sweep(session: aiohttp.ClientSession) -> int:
    print("\n" + "=" * 70)
    print("PHASE 2: CONCURRENCY STRESS TEST (Finding Optimal CONCURRENCY)")
    print("=" * 70)
    print(f"{'Conc':<6} | {'Req':<5} | {'OK':<4} | {'Fail':<4} | {'RPS':<7} | {'Avg (s)':<8} | {'P95 (s)':<8}")
    print("-" * 70)

    text_a = "کاربران زیادی امروز گزارش دادند که درگاه پرداخت بانکی هنگام خرید اینترنتی قطع می‌شود."
    text_b = "مشکل اتصال به شاپرک باعث خطای تراکنش در فروشگاه آنلاین ما شده است."

    best_concurrency = 1
    best_rps = 0.0

    for conc in CONCURRENCY_LEVELS:
        sem = asyncio.Semaphore(conc)

        async def worker():
            async with sem:
                return await send_request(session, text_a, text_b, "fa")

        start_wall = time.perf_counter()
        results = await asyncio.gather(*[worker() for _ in range(REQUESTS_PER_LEVEL)])
        total_wall = time.perf_counter() - start_wall

        latencies = [r[1] for r in results if r[0]]
        ok_count = len(latencies)
        fail_count = len(results) - ok_count
        rps = ok_count / total_wall if total_wall > 0 else 0.0
        avg_lat = statistics.mean(latencies) if latencies else 0.0
        p95_lat = percentile(latencies, 95) if latencies else 0.0

        print(
            f"{conc:<6} | {REQUESTS_PER_LEVEL:<5} | {ok_count:<4} | {fail_count:<4} | "
            f"{rps:<7.2f} | {avg_lat:<8.2f} | {p95_lat:<8.2f}"
        )

        if fail_count == 0 and rps > best_rps:
            best_rps = rps
            best_concurrency = conc

        if fail_count > REQUESTS_PER_LEVEL // 2:
            for _, _, _, err_msg in results:
                if err_msg:
                    print(f"  -> Sample error at conc={conc}: {err_msg}")
                    break
            print(f"  -> Stopping sweep early: High failure rate at concurrency={conc}.")
            break

    print("-" * 70)
    print(f"=> Peak Throughput: {best_rps:.2f} req/sec at CONCURRENCY = {best_concurrency}")
    return best_concurrency


# ============================================================
# Phase 3: Context / Payload Size Boundary Test
# ============================================================

async def run_payload_stress_test(session: aiohttp.ClientSession) -> None:
    print("\n" + "=" * 70)
    print("PHASE 3: PAYLOAD SIZE STRESS TEST (Finding -c / -ub Limits)")
    print("=" * 70)
    print(f"{'Total Chars':<13} | {'Est Tokens':<12} | {'Status':<8} | {'Latency (s)':<12} | {'Details'}")
    print("-" * 70)

    base_sentence = "این یک متن آزمایشی برای بررسی محدودیت حافظه گرافیکی و اندازه دسته در سرور محلی است. "

    for char_target in PAYLOAD_CHAR_SIZES:
        half_target = char_target // 2
        repeats = max(1, half_target // len(base_sentence))
        text_a = (base_sentence * repeats)[:half_target]
        text_b = (base_sentence * repeats)[:half_target]

        total_chars = len(text_a) + len(text_b)
        est_tokens = int(total_chars / 3.2) + 150

        ok, latency, score, err = await send_request(session, text_a, text_b, "fa")

        if ok:
            print(
                f"{total_chars:<13} | ~{est_tokens:<11} | {'PASS':<8} | "
                f"{latency:<12.2f} | score={score:.4f}"
            )
        else:
            print(
                f"{total_chars:<13} | ~{est_tokens:<11} | {'FAIL':<8} | "
                f"{latency:<12.2f} | {err}"
            )
            print("  -> Reached context/batch ceiling! Configure -c / -b / -ub above this token count.")
            break


async def main():
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT, sock_connect=15.0)
    # Short keepalive_timeout + enable_cleanup_closed prevents reusing stale trycloudflare sockets
    connector = aiohttp.TCPConnector(
        limit=max(CONCURRENCY_LEVELS),
        limit_per_host=max(CONCURRENCY_LEVELS),
        keepalive_timeout=5.0,
        enable_cleanup_closed=True,
    )

    async with aiohttp.ClientSession(
        headers={"Content-Type": "application/json"},
        timeout=timeout,
        connector=connector,
    ) as session:
        print(f"Target Endpoint: {API_URL}")

        smoke_ok = await run_smoke_test(session)
        if not smoke_ok:
            print("\n[ABORT] Smoke test failed.")
            return

        await run_concurrency_sweep(session)
        await run_payload_stress_test(session)

        print("\n" + "=" * 70)
        print("BENCHMARK COMPLETE")
        print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
