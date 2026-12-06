"""
Rate limiting, shared cooldown, daily request budget, and error classification
for Google AI Studio (`gemma-4-26b-a4b-it`) high-concurrency extraction.
"""

from __future__ import annotations

import asyncio
from collections import deque
import time
from typing import Mapping

from prompt_spec import is_context_length_error

DAILY_QUOTA_MARKERS = (
    "perday",
    "per_day",
    "requests per day",
    "daily limit",
    "daily quota",
    "rpd",
    "quota exceeded for quota metric 'generate_content_free_tier_requests'",
    "generaterequestsperday",
)

SCHEMA_ERROR_MARKERS = (
    "additionalproperties",
    "additional_properties",
    "json_schema",
    "response_format",
    "unknown name",
    "cannot find field",
    "invalid json payload",
    "schema",
)


class GlobalCooldown:
    """Shared async cooldown barrier so concurrent workers pause together on 429/503."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._cooldown_until: float = 0.0

    async def wait_if_needed(self) -> None:
        while True:
            now = time.monotonic()
            remaining = self._cooldown_until - now
            if remaining <= 0:
                return
            await asyncio.sleep(min(remaining, 5.0))

    async def trigger(self, delay_seconds: float) -> None:
        if delay_seconds <= 0:
            return
        async with self._lock:
            target = time.monotonic() + delay_seconds
            if target > self._cooldown_until:
                self._cooldown_until = target


class SlidingWindowRateLimiter:
    """
    Optional sliding-window 60s RPM and TPM pacer.

    Disabled for any limit <= 0.
    """

    def __init__(self, rpm_limit: int = 0, tpm_limit: int = 0) -> None:
        self.rpm_limit = max(0, int(rpm_limit))
        self.tpm_limit = max(0, int(tpm_limit))
        self._lock = asyncio.Lock()
        self._req_times: deque[float] = deque()
        self._tok_events: deque[tuple[float, int]] = deque()
        self._tok_sum: int = 0

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self._req_times and self._req_times[0] <= cutoff:
            self._req_times.popleft()
        while self._tok_events and self._tok_events[0][0] <= cutoff:
            _, toks = self._tok_events.popleft()
            self._tok_sum -= toks

    async def acquire(self, estimated_tokens: int = 0) -> None:
        if self.rpm_limit <= 0 and self.tpm_limit <= 0:
            return

        tok_cost = max(0, int(estimated_tokens))
        if self.tpm_limit > 0 and tok_cost > self.tpm_limit:
            # Never deadlock if a single large prompt exceeds 1-minute TPM budget;
            # charge full bucket and let server-side TPM / cooldown handle if needed.
            tok_cost = self.tpm_limit

        while True:
            wait_sec = 0.0
            async with self._lock:
                now = time.monotonic()
                self._prune(now)

                if self.rpm_limit > 0 and len(self._req_times) >= self.rpm_limit:
                    wait_sec = max(wait_sec, (self._req_times[0] + 60.05) - now)

                if (
                    self.tpm_limit > 0
                    and tok_cost > 0
                    and (self._tok_sum + tok_cost) > self.tpm_limit
                    and self._tok_events
                ):
                    needed = (self._tok_sum + tok_cost) - self.tpm_limit
                    acc = 0
                    release_ts = self._tok_events[0][0]
                    for ts, t_val in self._tok_events:
                        acc += t_val
                        release_ts = ts
                        if acc >= needed:
                            break
                    wait_sec = max(wait_sec, (release_ts + 60.05) - now)

                if wait_sec <= 0:
                    self._req_times.append(now)
                    if self.tpm_limit > 0 and tok_cost > 0:
                        self._tok_events.append((now, tok_cost))
                        self._tok_sum += tok_cost
                    return

            await asyncio.sleep(min(wait_sec, 5.0))


class RequestBudget:
    """Thread/async-safe request counter enforcing an optional per-run/daily request cap."""

    def __init__(self, max_requests: int = 0) -> None:
        self.max_requests = max(0, int(max_requests))
        self.used = 0
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return self.max_requests > 0

    async def try_consume(self) -> bool:
        async with self._lock:
            if self.max_requests > 0 and self.used >= self.max_requests:
                return False
            self.used += 1
            return True

    async def remaining(self) -> int | None:
        if self.max_requests <= 0:
            return None
        async with self._lock:
            return max(0, self.max_requests - self.used)

    async def reset(self) -> None:
        async with self._lock:
            self.used = 0


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """Parse HTTP `Retry-After` seconds header if numeric."""
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(str(raw).strip())
        return max(0.0, min(val, 300.0))
    except (TypeError, ValueError):
        return None


def classify_api_error(status_code: int, body_text: str) -> str:
    """
    Classify an HTTP error from Google AI Studio / OpenAI-compatible servers.

    Returns one of:
      - "context_overflow"
      - "schema_unsupported"
      - "daily_quota_exhausted"
      - "rate_limit"
      - "api_error"
    """
    if is_context_length_error(status_code, body_text):
        return "context_overflow"

    lowered = (body_text or "").lower()

    if status_code == 400 and any(m in lowered for m in SCHEMA_ERROR_MARKERS):
        return "schema_unsupported"

    if status_code == 429:
        if any(m in lowered for m in DAILY_QUOTA_MARKERS):
            return "daily_quota_exhausted"
        return "rate_limit"

    if status_code in (502, 503, 504):
        return "rate_limit"

    return "api_error"
