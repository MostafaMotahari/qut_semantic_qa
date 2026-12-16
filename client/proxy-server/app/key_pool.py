"""
Multi-key pooling, provider-separated sticky/balanced HTTP proxy assignment,
60-second sliding TPM/RPM pacing, error classification, and cooldown management.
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
from urllib.parse import urlparse

DAILY_QUOTA_MARKERS = (
    "perday",
    "per_day",
    "requests per day",
    "daily limit",
    "daily quota",
    "generaterequestsperday",
)
_RPD_WORD_RE = re.compile(r"\brpd\b")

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


def parse_proxy_urls(raw_proxies: str | None) -> list[str]:
    """
    Parse HTTP proxy URLs (`http://user:pass@ip:port` or `http://ip:port`) one per line.

    Deduplicates while preserving order. Normalizes bare `user:pass@ip:port` or `ip:port`
    entries without scheme to `http://...`.
    """
    raw = (raw_proxies or "").strip()
    if not raw or raw.lower() in ("none", "null"):
        return []

    proxies: list[str] = []
    seen: set[str] = set()
    for part in _KEY_SPLIT_RE.split(raw):
        cleaned = part.strip()
        if not cleaned or cleaned.lower() in ("none", "null"):
            continue
        if "://" not in cleaned:
            cleaned = f"http://{cleaned}"
        parsed = urlparse(cleaned)
        if not parsed.hostname or not parsed.port:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            proxies.append(cleaned)

    return proxies


def mask_api_key(api_key: str | None) -> str:
    """Return a non-sensitive ASCII masked suffix safe for HTTP headers, logs, and UI."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return "none"
    if len(cleaned) <= 4:
        return "****"
    return f"...{cleaned[-4:]}"


def mask_proxy_url(proxy_url: str | None) -> str:
    """Return a non-sensitive ASCII proxy host:port label without credentials."""
    cleaned = (proxy_url or "").strip()
    if not cleaned:
        return "direct"
    parsed = urlparse(cleaned if "://" in cleaned else f"http://{cleaned}")
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "unknown"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{scheme}://{host}{port}"


def make_slot_id(section_id: int, api_key: str) -> str:
    """Stable identifier for a `(section_id, api_key)` slot across config edits."""
    cleaned = api_key.strip()
    if not cleaned:
        return f"{section_id}:none"
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"{section_id}:{digest}"


def make_proxy_id(section_id: int, proxy_url: str) -> str:
    """Stable identifier for a `(section_id, proxy_url)` entry."""
    digest = hashlib.sha256(proxy_url.strip().encode("utf-8")).hexdigest()[:12]
    return f"{section_id}:proxy:{digest}"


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
        toks = 8 + estimate_text_tokens(json.dumps(body["input"], ensure_ascii=False))
        if "questions" in body:
            toks += estimate_text_tokens(json.dumps(body["questions"], ensure_ascii=False))
        return toks
    if "state" in body and "questions" in body:
        return (
            12
            + estimate_text_tokens(json.dumps(body["state"], ensure_ascii=False))
            + estimate_text_tokens(json.dumps(body["questions"], ensure_ascii=False))
        )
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
    """
    lowered = (body_text or "").lower()
    retry_after = parse_retry_after(headers)

    if status_code == 429:
        is_daily = any(marker in lowered for marker in DAILY_QUOTA_MARKERS) or bool(
            _RPD_WORD_RE.search(lowered)
        )
        if is_daily:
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
    proxy_urls: list[str] = field(default_factory=list)
    active_slot_ids: list[str] = field(default_factory=list)


@dataclass
class ProxySlot:
    proxy_id: str
    section_id: int
    proxy_url: str
    proxy_hint: str


@dataclass
class ProxyRuntimeState:
    proxy_id: str
    section_id: int
    proxy_url: str
    proxy_hint: str
    assigned_owners: set[str] = field(default_factory=set)
    confirmed_owners: set[str] = field(default_factory=set)
    total_uses: int = 0
    total_success: int = 0
    total_failures: int = 0
    cooldown_until: float = 0.0
    last_error: str | None = None

    def is_cooling(self, now: float) -> bool:
        return self.cooldown_until > now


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
    """
    Async-safe per-key cooldown, sliding 60s TPM/RPM pacing, and sticky/balanced
    per-section HTTP proxy rotation pool.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._states: dict[str, KeyRuntimeState] = {}
        self._proxy_states: dict[str, ProxyRuntimeState] = {}
        self._slot_to_proxy: dict[str, str] = {}  # slot_id -> proxy_id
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
            proxies = parse_proxy_urls(getattr(sec, "proxy_urls", ""))
            sec_tpm = int(getattr(sec, "tpm_limit", 0) or 0)
            sec_rpm = int(getattr(sec, "rpm_limit", 0) or 0)
            sec_cd = int(getattr(sec, "cooldown_seconds", 0) or 0)
            eff_tpm = sec_tpm if sec_tpm > 0 else max(0, int(default_tpm_limit))
            eff_rpm = sec_rpm if sec_rpm > 0 else max(0, int(default_rpm_limit))
            eff_cd = sec_cd if sec_cd > 0 else max(1, int(default_cooldown_seconds))
            total_keys = len(keys)
            active_slot_ids = [make_slot_id(int(sec.id), k) for k in keys]

            for idx, key in enumerate(keys):
                slot_id = active_slot_ids[idx]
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
                        proxy_urls=proxies,
                        active_slot_ids=active_slot_ids,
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

    def _sync_section_proxies(
        self,
        section_id: int,
        proxy_urls: list[str],
        active_slot_ids: set[str],
    ) -> list[ProxyRuntimeState]:
        """Ensure ProxyRuntimeState exists for each configured proxy and prune stale owners."""
        current_ids: list[str] = []
        active_states: list[ProxyRuntimeState] = []
        for purl in proxy_urls:
            pid = make_proxy_id(section_id, purl)
            current_ids.append(pid)
            pst = self._proxy_states.get(pid)
            if pst is None:
                pst = ProxyRuntimeState(
                    proxy_id=pid,
                    section_id=section_id,
                    proxy_url=purl,
                    proxy_hint=mask_proxy_url(purl),
                )
                self._proxy_states[pid] = pst
            else:
                pst.proxy_url = purl
                pst.proxy_hint = mask_proxy_url(purl)

            # Release stale owners if keys were removed from the section
            pst.assigned_owners.intersection_update(active_slot_ids)
            pst.confirmed_owners.intersection_update(active_slot_ids)
            active_states.append(pst)

        current_set = set(current_ids)
        for sid, mapped_pid in list(self._slot_to_proxy.items()):
            if sid.startswith(f"{section_id}:") and (mapped_pid not in current_set or sid not in active_slot_ids):
                self._slot_to_proxy.pop(sid, None)

        return active_states

    def _unbind_slot_proxy(self, slot_id: str, proxy_id: str | None = None) -> None:
        pid = proxy_id or self._slot_to_proxy.get(slot_id)
        if not pid:
            return
        if self._slot_to_proxy.get(slot_id) == pid:
            self._slot_to_proxy.pop(slot_id, None)
        pst = self._proxy_states.get(pid)
        if pst is not None:
            pst.assigned_owners.discard(slot_id)
            pst.confirmed_owners.discard(slot_id)

    async def acquire_proxy_for_slot(
        self,
        slot: KeySlot,
        exclude_proxy_ids: set[str] | None = None,
    ) -> ProxySlot | None:
        """
        Assign or reuse a sticky HTTP proxy for `slot` using the section's proxy list:
          - If `slot` already has a healthy sticky proxy (and not in `exclude_proxy_ids`), keep it.
          - If `len(proxies) >= len(keys)`: strictly prefer proxies with 0 owners (do not steal
            a proxy mapped to another API key), prioritizing completely unused (`total_uses == 0`),
            then least-used.
          - If `len(proxies) < len(keys)`: balance proxies evenly across keys (`len(assigned_owners)`
            ascending), then completely unused / least-used.
        """
        if not slot.proxy_urls:
            return None

        excluded = exclude_proxy_ids or set()
        section_id = int(slot.section.id)
        active_set = set(slot.active_slot_ids or [slot.slot_id])

        async with self._lock:
            now = time.monotonic()
            proxy_states = self._sync_section_proxies(section_id, slot.proxy_urls, active_set)
            if not proxy_states:
                return None

            # 1. Reuse existing healthy sticky proxy for this slot if valid
            current_pid = self._slot_to_proxy.get(slot.slot_id)
            if current_pid and current_pid not in excluded:
                pst = self._proxy_states.get(current_pid)
                if pst is not None and pst in proxy_states and not pst.is_cooling(now):
                    pst.total_uses += 1
                    return ProxySlot(
                        proxy_id=pst.proxy_id,
                        section_id=section_id,
                        proxy_url=pst.proxy_url,
                        proxy_hint=pst.proxy_hint,
                    )

            # 2. Choose best replacement / initial proxy
            pool = [p for p in proxy_states if p.proxy_id not in excluded]
            if not pool:
                pool = proxy_states

            non_cooling = [p for p in pool if not p.is_cooling(now)]
            candidates = non_cooling if non_cooling else pool

            exclusive_mode = len(proxy_states) >= max(1, slot.total_keys)

            if exclusive_mode:
                unowned = [
                    p
                    for p in candidates
                    if not (p.assigned_owners - {slot.slot_id})
                ]
                pick_from = unowned if unowned else candidates
                pick_from.sort(
                    key=lambda p: (
                        1 if p.is_cooling(now) else 0,
                        0 if p.total_uses == 0 else 1,
                        p.total_failures,
                        p.total_uses,
                        len(p.assigned_owners - {slot.slot_id}),
                    )
                )
            else:
                pick_from = list(candidates)
                pick_from.sort(
                    key=lambda p: (
                        1 if p.is_cooling(now) else 0,
                        len(p.assigned_owners - {slot.slot_id}),
                        0 if p.total_uses == 0 else 1,
                        p.total_failures,
                        p.total_uses,
                    )
                )

            chosen = pick_from[0]
            if current_pid and current_pid != chosen.proxy_id:
                self._unbind_slot_proxy(slot.slot_id, current_pid)

            self._slot_to_proxy[slot.slot_id] = chosen.proxy_id
            chosen.assigned_owners.add(slot.slot_id)
            chosen.total_uses += 1

            return ProxySlot(
                proxy_id=chosen.proxy_id,
                section_id=section_id,
                proxy_url=chosen.proxy_url,
                proxy_hint=chosen.proxy_hint,
            )

    async def record_proxy_failure(
        self,
        slot: KeySlot,
        proxy_slot: ProxySlot | None,
        *,
        cooldown_sec: float = 120.0,
        error_msg: str | None = None,
    ) -> None:
        """Mark a proxy transport failure, unbind it from `slot`, and put proxy in cooldown."""
        if proxy_slot is None:
            return
        async with self._lock:
            now = time.monotonic()
            self._unbind_slot_proxy(slot.slot_id, proxy_slot.proxy_id)
            pst = self._proxy_states.get(proxy_slot.proxy_id)
            if pst is not None:
                pst.total_failures += 1
                pst.cooldown_until = max(pst.cooldown_until, now + max(1.0, cooldown_sec))
                if error_msg:
                    pst.last_error = error_msg[:300]

    async def select_candidates(
        self,
        sections: list[Any],
        *,
        estimated_tokens: int,
        default_tpm_limit: int = 0,
        default_rpm_limit: int = 0,
        default_cooldown_seconds: int = 60,
    ) -> SelectionResult:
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
        proxy_slot: ProxySlot | None = None,
    ) -> None:
        """Clear 429 streaks, reconcile actual tokens, and confirm sticky proxy mapping."""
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

            if proxy_slot is not None:
                pst = self._proxy_states.get(proxy_slot.proxy_id)
                if pst is not None:
                    pst.total_success += 1
                    pst.cooldown_until = 0.0
                    pst.last_error = None
                    pst.assigned_owners.add(slot.slot_id)
                    pst.confirmed_owners.add(slot.slot_id)
                    self._slot_to_proxy[slot.slot_id] = pst.proxy_id

    async def record_failure(
        self,
        slot: KeySlot,
        *,
        status_code: int,
        body_text: str,
        headers: Mapping[str, str] | None = None,
        proxy_slot: ProxySlot | None = None,
        max_cooldown: int = 180,
        rpd_cooldown: int = 3600,
        auth_cooldown: int = 1800,
        transient_cooldown: int = 10,
        proxy_cooldown: int = 120,
    ) -> tuple[str, float, bool]:
        """Classify failure, apply key cooldown, and rotate unconfirmed proxies on failure."""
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

            # Rotate away from proxy if request failed on an unconfirmed proxy or proxy auth/5xx error
            if proxy_slot is not None and should_failover:
                pst = self._proxy_states.get(proxy_slot.proxy_id)
                if pst is not None:
                    was_confirmed = slot.slot_id in pst.confirmed_owners
                    if not was_confirmed or status_code == 407:
                        self._unbind_slot_proxy(slot.slot_id, pst.proxy_id)
                        pst.total_failures += 1
                        pst.cooldown_until = max(pst.cooldown_until, now + float(proxy_cooldown))
                        pst.last_error = f"HTTP {status_code}: {(body_text or '')[:200]}"

            return err_kind, cooldown_sec, should_failover

    async def get_status_snapshot(
        self,
        sections: list[Any],
        *,
        default_tpm_limit: int = 0,
        default_rpm_limit: int = 0,
        default_cooldown_seconds: int = 60,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        slots = self.expand_section_slots(
            sections,
            default_tpm_limit=default_tpm_limit,
            default_rpm_limit=default_rpm_limit,
            default_cooldown_seconds=default_cooldown_seconds,
        )
        async with self._lock:
            now = time.monotonic()
            for sec in sections:
                sec_id = int(sec.id)
                sec_proxies = parse_proxy_urls(getattr(sec, "proxy_urls", ""))
                if sec_proxies:
                    sec_keys = parse_api_keys(getattr(sec, "api_key", ""))
                    self._sync_section_proxies(
                        sec_id,
                        sec_proxies,
                        {make_slot_id(sec_id, k) for k in sec_keys},
                    )

            items: list[dict[str, Any]] = []
            for slot in slots:
                st = self._get_or_create_state(slot)
                st.prune_windows(now)
                rem = max(0, int(math.ceil(st.cooldown_until - now))) if st.is_cooling(now) else 0
                pid = self._slot_to_proxy.get(slot.slot_id)
                pst = self._proxy_states.get(pid) if pid else None
                items.append(
                    {
                        "slot_id": slot.slot_id,
                        "section_id": int(slot.section.id),
                        "section_name": str(slot.section.name),
                        "model": str(slot.section.model),
                        "key_index": slot.key_index + 1,
                        "total_keys_in_section": slot.total_keys,
                        "key_hint": slot.key_hint,
                        "sticky_proxy": pst.proxy_hint if pst else ("direct" if not slot.proxy_urls else "unassigned"),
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

            proxy_items: list[dict[str, Any]] = []
            for sec in sections:
                sec_id = int(sec.id)
                for purl in parse_proxy_urls(getattr(sec, "proxy_urls", "")):
                    pid = make_proxy_id(sec_id, purl)
                    pst = self._proxy_states.get(pid)
                    if pst is None:
                        continue
                    rem = max(0, int(math.ceil(pst.cooldown_until - now))) if pst.is_cooling(now) else 0
                    proxy_items.append(
                        {
                            "proxy_id": pst.proxy_id,
                            "section_id": sec_id,
                            "section_name": str(sec.name),
                            "proxy_hint": pst.proxy_hint,
                            "assigned_keys_count": len(pst.assigned_owners),
                            "confirmed_keys_count": len(pst.confirmed_owners),
                            "status": "cooling_down" if rem > 0 else "ready",
                            "cooldown_remaining_seconds": rem,
                            "total_uses": pst.total_uses,
                            "total_success": pst.total_success,
                            "total_failures": pst.total_failures,
                            "last_error": pst.last_error,
                        }
                    )

            return items, proxy_items

    async def reset_cooldowns(
        self,
        *,
        section_id: int | None = None,
        slot_id: str | None = None,
        proxy_id: str | None = None,
    ) -> int:
        async with self._lock:
            reset_count = 0
            if proxy_id is None:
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

            if slot_id is None:
                for pst in self._proxy_states.values():
                    if section_id is not None and pst.section_id != section_id:
                        continue
                    if proxy_id is not None and pst.proxy_id != proxy_id:
                        continue
                    if pst.cooldown_until > 0:
                        reset_count += 1
                    pst.cooldown_until = 0.0
                    pst.last_error = None
            return reset_count
