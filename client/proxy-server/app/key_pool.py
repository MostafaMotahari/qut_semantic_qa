"""
Multi-key pooling, 60-second sliding TPM/RPM pacing, error classification, and
per-key cooldown management for `llm-proxy`.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import time
from typing import Any, Mapping

DAILY_QUOTA_MARKERS = (
    "perday",
    "per_day",
    "requests per day",
    "daily limit",
    "daily quota",
    "rpd",
    "generaterequestsperday",
    "generate_content_free_tier_requests",
)

AUTH_KEY_ERROR_MARKERS = (
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "api key expired",
    "expired api key",
    "incorrect api key",
    "permission_denied",
)

_KEY_SPLIT_RE = re.compile(r"[\s,;]+")


def parse_api_keys(raw_api_key: str | None) -> list[str]:
    """
    Parse one or many API keys from a section's `api_key` text field.

    Supports newline-, comma-, semicolon-, or whitespace-separated keys while
    preserving order and deduplicating. Returns `[""]` for unauthenticated local models.
    """
    raw = (raw_api_key or "").strip()
    if not raw or raw.lower() in ("none", "null"):
        return [""]

    keys: list[str] = []
    seen: set[str] = set()
    for part in _KEY_SPLIT_RE.split(raw):
        cleaned = part.strip()
        if not cleaned or cleaned.lower() in ("none", "null"):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            keys.append(cleaned)

    return keys if keys else [""]


def mask_api_key(api_key: str | None) -> str:
    """Return a non-sensitive ASCII masked suffix safe for HTTP headers, logs, and UI."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return "none"
    if len(cleaned) <= 4:
        return "****"
    return f"...{cleaned[-4:]}"


def make_slot_id(section_id: int, api_key: str) -> str:
    """Stable identifier for a `(section_id, api_key)` slot across config edits."""
    cleaned = api_key.strip()
    if not cleaned:
        return f"{section_id}:none"
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"{section_id}:{digest}"


def estimate_text_tokens(text: str) -> int:
    """Conservative script-aware token estimate (handles Persian + ASCII JSON)."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return math.ceil(ascii_chars / 3.2 + non_ascii_chars / 1.5)


def estimate_request_tokens(body: dict[str, Any]) -> int:
    """Estimate prompt tokens for a chat/completions/embeddings JSON body."""
    if not isinstance(body, dict):
        return 0
    if "messages" in body and isinstance(body["messages"], list):
        total = 16
        for msg in body["messages"]:
            if isinstance(msg, dict):
                total += 6 + estimate_text_tokens(str(msg.get("content") or ""))
        rf = body.get("response_format")
        if isinstance(rf, dict) and rf.get("type") == "json_schema":
            total += estimate_text_tokens(json.dumps(rf.get("json_schema") or {}, ensure_ascii=False))
        return total
    if "input" in body:
        return 8 + estimate_text_tokens(json.dumps(body["input"], ensure_ascii=False))
    if "prompt" in body:
        return 8 + estimate_text_tokens(str(body["prompt"]))
    return 16 + estimate_text_tokens(json.dumps(body, ensure_ascii=False))


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """Parse numeric `Retry-After` header in seconds."""
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(str(raw).strip())
        return max(1.0, min(val, 3600.0))
    except (TypeError, ValueError):
        return None


def classify_upstream_error(
    status_code: int,
    body_text: str,
    headers: Mapping[str, str] | None = None,
    *,
    base_tpm_cooldown: int = 60,
    max_cooldown: int = 180,
    rpd_cooldown: int = 3600,
    auth_cooldown: int = 1800,
    transient_cooldown: int = 10,
    consecutive_429: int = 1,
) -> tuple[str, float, bool]:
    """
    Classify an upstream failure into `(error_kind, cooldown_seconds, should_failover)`.

    `should_failover=False` means the caller sent a bad payload (e.g. schema/context 400)
    that would fail identically on every key, so we return it immediately without
    poisoning keys or wasting quota across other keys.
    """
    lowered = (body_text or "").lower()
    retry_after = parse_retry_after(headers)

    if status_code == 429:
        if any(marker in lowered for marker in DAILY_QUOTA_MARKERS):
            return "rpd_quota_exhausted", float(max(rpd_cooldown, int(retry_after or 0))), True
        if retry_after is not None:
            return "tpm_rate_limit", retry_after, True
        exponent = min(max(0, consecutive_429 - 1), 2)
        delay = min(float(max_cooldown), float(base_tpm_cooldown) * (2**exponent))
        return "tpm_rate_limit", delay, True

    if status_code in (401, 403):
        return "auth_error", float(auth_cooldown), True

    if status_code == 400 and any(marker in lowered for marker in AUTH_KEY_ERROR_MARKERS):
        return "auth_error", float(auth_cooldown), True

    if status_code in (400, 404, 422):
        return "client_error", 0.0, False

    if status_code >= 500:
        return "transient_error", float(transient_cooldown), True

    return "transient_error", float(transient_cooldown), True


@dataclass
class KeySlot:
    section: Any
    slot_id: str
    key_index: int
    total_keys: int
    api_key: str
    key_hint: str
    tpm_limit: int
    rpm_limit: int
    base_cooldown_seconds: int


@dataclass
class KeyRuntimeState:
    slot_id: str
    section_id: int
    section_name: str
    model: str
    key_hint: str
    cooldown_until: float = 0.0
    cooldown_reason: str | None = None
    consecutive_429: int = 0
    total_requests: int = 0
    total_success: int = 0
    total_429: int = 0
    last_error: str | None = None
    last_used_at: float | None = None
    token_events: deque[tuple[float, int]] = field(default_factory=deque)
    window_tokens: int = 0
    req_events: deque[float] = field(default_factory=deque)

    def prune_windows(self, now: float) -> None:
        cutoff = now - 60.0
        while self.token_events and self.token_events[0][0] <= cutoff:
            _, toks = self.token_events.popleft()
            self.window_tokens -= toks
        if self.window_tokens < 0:
            self.window_tokens = 0
        while self.req_events and self.req_events[0] <= cutoff:
            self.req_events.popleft()

    def is_cooling(self, now: float) -> bool:
        return self.cooldown_until > now

    def seconds_until_tpm_headroom(self, now: float, needed_tokens: int, tpm_limit: int) -> float:
        self.prune_windows(now)
        if tpm_limit <= 0:
            return 0.0
        cost = min(max(0, needed_tokens), tpm_limit)
        if self.window_tokens + cost <= tpm_limit or not self.token_events:
            return 0.0
        excess = (self.window_tokens + cost) - tpm_limit
        freed = 0
        release_ts = self.token_events[0][0]
        for ts, toks in self.token_events:
            freed += toks
            release_ts = ts
            if freed >= excess:
                break
        return max(0.05, (release_ts + 60.05) - now)

    def seconds_until_rpm_headroom(self, now: float, rpm_limit: int) -> float:
        self.prune_windows(now)
        if rpm_limit <= 0 or len(self.req_events) < rpm_limit:
            return 0.0
        return max(0.05, (self.req_events[0] + 60.05) - now)


@dataclass
class SelectionResult:
    candidates: list[KeySlot]
    wait_seconds: float = 0.0
    exhausted_reason: str | None = None  # None | "tpm_cooldown" | "rpd_exhausted" | "auth_or_down" | "local_tpm_pacing"


class KeyPoolManager:
    """Async-safe per-key cooldown, sliding 60s TPM/RPM pacing, and rotation pool."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._states: dict[str, KeyRuntimeState] = {}
        self._rr_counter: int = 0

    def expand_section_slots(
        self,
        sections: list[Any],
        *,
        default_tpm_limit: int = 0,
        default_rpm_limit: int = 0,
        default_cooldown_seconds: int = 60,
    ) -> list[KeySlot]:
        slots: list[KeySlot] = []
        for sec in sections:
            keys = parse_api_keys(getattr(sec, "api_key", ""))
            sec_tpm = int(getattr(sec, "tpm_limit", 0) or 0)
            sec_rpm = int(getattr(sec, "rpm_limit", 0) or 0)
            sec_cd = int(getattr(sec, "cooldown_seconds", 0) or 0)
            eff_tpm = sec_tpm if sec_tpm > 0 else max(0, int(default_tpm_limit))
            eff_rpm = sec_rpm if sec_rpm > 0 else max(0, int(default_rpm_limit))
            eff_cd = sec_cd if sec_cd > 0 else max(1, int(default_cooldown_seconds))
            total_keys = len(keys)

            for idx, key in enumerate(keys):
                slot_id = make_slot_id(int(sec.id), key)
                slots.append(
                    KeySlot(
                        section=sec,
                        slot_id=slot_id,
                        key_index=idx,
                        total_keys=total_keys,
                        api_key=key,
                        key_hint=mask_api_key(key),
                        tpm_limit=eff_tpm,
                        rpm_limit=eff_rpm,
                        base_cooldown_seconds=eff_cd,
                    )
                )
        return slots

    def _get_or_create_state(self, slot: KeySlot) -> KeyRuntimeState:
        st = self._states.get(slot.slot_id)
        if st is None:
            st = KeyRuntimeState(
                slot_id=slot.slot_id,
                section_id=int(slot.section.id),
                section_name=str(slot.section.name),
                model=str(slot.section.model),
                key_hint=slot.key_hint,
            )
            self._states[slot.slot_id] = st
        else:
            st.section_name = str(slot.section.name)
            st.model = str(slot.section.model)
            st.key_hint = slot.key_hint
        return st

    async def select_candidates(
        self,
        sections: list[Any],
        *,
        estimated_tokens: int,
        default_tpm_limit: int = 0,
        default_rpm_limit: int = 0,
        default_cooldown_seconds: int = 60,
    ) -> SelectionResult:
        """
        Return ordered non-cooled `KeySlot` candidates for this request.

        Prefers:
          1. Lowest priority value (lower = preferred tier)
          2. Slots with local 60s TPM & RPM headroom
          3. Least-loaded slot in the current 60s window + round-robin tie-breaking
        """
        slots = self.expand_section_slots(
            sections,
            default_tpm_limit=default_tpm_limit,
            default_rpm_limit=default_rpm_limit,
            default_cooldown_seconds=default_cooldown_seconds,
        )
        if not slots:
            return SelectionResult(candidates=[], wait_seconds=0.0, exhausted_reason="auth_or_down")

        async with self._lock:
            now = time.monotonic()
            offset = self._rr_counter
            self._rr_counter = (self._rr_counter + 1) % 1_000_000

            headroom_ready: list[tuple[tuple[int, float, int], KeySlot]] = []
            local_pacing_blocked: list[tuple[float, KeySlot]] = []
            cooling_slots: list[tuple[float, str, KeySlot]] = []

            total_slots = len(slots)
            for idx, slot in enumerate(slots):
                st = self._get_or_create_state(slot)
                st.prune_windows(now)

                if st.is_cooling(now):
                    rem = max(0.5, st.cooldown_until - now)
                    cooling_slots.append((rem, st.cooldown_reason or "tpm_rate_limit", slot))
                    continue

                tpm_wait = st.seconds_until_tpm_headroom(now, estimated_tokens, slot.tpm_limit)
                rpm_wait = st.seconds_until_rpm_headroom(now, slot.rpm_limit)
                pacing_wait = max(tpm_wait, rpm_wait)

                if pacing_wait > 0:
                    local_pacing_blocked.append((pacing_wait, slot))
                    continue

                rr_rank = (idx - offset) % total_slots
                load_ratio = (
                    (st.window_tokens / float(slot.tpm_limit))
                    if slot.tpm_limit > 0
                    else float(len(st.req_events)) * 0.01
                )
                sort_key = (int(slot.section.priority), round(load_ratio, 4), rr_rank)
                headroom_ready.append((sort_key, slot))

            if headroom_ready:
                headroom_ready.sort(key=lambda item: item[0])
                ordered = [item[1] for item in headroom_ready]
                return SelectionResult(candidates=ordered)

            if local_pacing_blocked:
                local_pacing_blocked.sort(key=lambda item: item[0])
                min_wait = local_pacing_blocked[0][0]
                return SelectionResult(
                    candidates=[],
                    wait_seconds=min_wait,
                    exhausted_reason="local_tpm_pacing",
                )

            # All slots are in upstream cooldown
            cooling_slots.sort(key=lambda item: item[0])
            min_rem = cooling_slots[0][0]
            reasons = {item[1] for item in cooling_slots}
            if reasons == {"rpd_quota_exhausted"}:
                reason = "rpd_exhausted"
            elif "tpm_rate_limit" in reasons:
                reason = "tpm_cooldown"
            else:
                reason = "auth_or_down"
            return SelectionResult(
                candidates=[],
                wait_seconds=min_rem,
                exhausted_reason=reason,
            )

    async def reserve_attempt(self, slot: KeySlot, estimated_tokens: int) -> int:
        """Reserve estimated tokens in the 60s sliding window before awaiting upstream."""
        async with self._lock:
            now = time.monotonic()
            st = self._get_or_create_state(slot)
            st.prune_windows(now)
            st.total_requests += 1
            st.last_used_at = now
            st.req_events.append(now)

            reserved = max(0, int(estimated_tokens))
            if reserved > 0:
                st.token_events.append((now, reserved))
                st.window_tokens += reserved
            return reserved

    async def record_success(
        self,
        slot: KeySlot,
        *,
        reserved_tokens: int,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> None:
        """Clear 429 streaks and reconcile actual usage tokens into the 60s window."""
        async with self._lock:
            now = time.monotonic()
            st = self._get_or_create_state(slot)
            st.prune_windows(now)
            st.consecutive_429 = 0
            st.cooldown_until = 0.0
            st.cooldown_reason = None
            st.total_success += 1
            st.last_error = None

            if prompt_tokens is not None or completion_tokens is not None:
                actual_total = max(0, int(prompt_tokens or 0) + int(completion_tokens or 0))
                delta = actual_total - max(0, int(reserved_tokens))
                if delta > 0:
                    st.token_events.append((now, delta))
                    st.window_tokens += delta

    async def record_failure(
        self,
        slot: KeySlot,
        *,
        status_code: int,
        body_text: str,
        headers: Mapping[str, str] | None = None,
        max_cooldown: int = 180,
        rpd_cooldown: int = 3600,
        auth_cooldown: int = 1800,
        transient_cooldown: int = 10,
    ) -> tuple[str, float, bool]:
        """Classify failure and put this specific key slot into cooldown when appropriate."""
        async with self._lock:
            now = time.monotonic()
            st = self._get_or_create_state(slot)
            next_429 = st.consecutive_429 + 1 if status_code == 429 else st.consecutive_429

            err_kind, cooldown_sec, should_failover = classify_upstream_error(
                status_code,
                body_text,
                headers,
                base_tpm_cooldown=slot.base_cooldown_seconds,
                max_cooldown=max_cooldown,
                rpd_cooldown=rpd_cooldown,
                auth_cooldown=auth_cooldown,
                transient_cooldown=transient_cooldown,
                consecutive_429=next_429,
            )

            if status_code == 429:
                st.consecutive_429 = next_429
                st.total_429 += 1

            if cooldown_sec > 0:
                target_until = now + cooldown_sec
                if target_until > st.cooldown_until:
                    st.cooldown_until = target_until
                st.cooldown_reason = err_kind
                st.last_error = f"HTTP {status_code}: {(body_text or '')[:300]}"

            return err_kind, cooldown_sec, should_failover

    async def get_status_snapshot(
        self,
        sections: list[Any],
        *,
        default_tpm_limit: int = 0,
        default_rpm_limit: int = 0,
        default_cooldown_seconds: int = 60,
    ) -> list[dict[str, Any]]:
        slots = self.expand_section_slots(
            sections,
            default_tpm_limit=default_tpm_limit,
            default_rpm_limit=default_rpm_limit,
            default_cooldown_seconds=default_cooldown_seconds,
        )
        async with self._lock:
            now = time.monotonic()
            items: list[dict[str, Any]] = []
            for slot in slots:
                st = self._get_or_create_state(slot)
                st.prune_windows(now)
                rem = max(0, int(math.ceil(st.cooldown_until - now))) if st.is_cooling(now) else 0
                items.append(
                    {
                        "slot_id": slot.slot_id,
                        "section_id": int(slot.section.id),
                        "section_name": str(slot.section.name),
                        "model": str(slot.section.model),
                        "key_index": slot.key_index + 1,
                        "total_keys_in_section": slot.total_keys,
                        "key_hint": slot.key_hint,
                        "is_active": bool(slot.section.is_active),
                        "status": "cooling_down" if rem > 0 else "ready",
                        "cooldown_remaining_seconds": rem,
                        "cooldown_reason": st.cooldown_reason if rem > 0 else None,
                        "tpm_limit": slot.tpm_limit,
                        "rpm_limit": slot.rpm_limit,
                        "window_tokens_60s": st.window_tokens,
                        "window_requests_60s": len(st.req_events),
                        "total_requests": st.total_requests,
                        "total_success": st.total_success,
                        "total_429": st.total_429,
                        "last_error": st.last_error,
                    }
                )
            return items

    async def reset_cooldowns(
        self,
        *,
        section_id: int | None = None,
        slot_id: str | None = None,
    ) -> int:
        async with self._lock:
            reset_count = 0
            for st in self._states.values():
                if section_id is not None and st.section_id != section_id:
                    continue
                if slot_id is not None and st.slot_id != slot_id:
                    continue
                if st.cooldown_until > 0 or st.consecutive_429 > 0:
                    reset_count += 1
                st.cooldown_until = 0.0
                st.cooldown_reason = None
                st.consecutive_429 = 0
            return reset_count
