import datetime
import uuid
from typing import Any

from pydantic import BaseModel, Field, computed_field

from app.key_pool import (
    mask_api_key,
    mask_proxy_url,
    parse_api_keys,
    parse_proxy_urls,
)


# ---------------------------------------------------------------------------
# Provider Section schemas
# ---------------------------------------------------------------------------

class ProviderSectionCreate(BaseModel):
    """Schema for creating a new provider section."""

    name: str = Field(..., max_length=255, description="Unique human-friendly name")
    base_url: str = Field(..., description="Provider base URL (e.g. https://generativelanguage.googleapis.com/v1beta/openai)")
    api_key: str = Field(..., description="Single API key or multiple newline/comma-separated API keys")
    proxy_urls: str = Field(default="", description="Optional HTTP proxy list (one per line: http://user:pass@ip:port)")
    model: str = Field(..., max_length=255, description="Model identifier (e.g. gemma-4-26b-a4b-it)")
    is_active: bool = Field(default=True)
    priority: int = Field(default=0, description="Lower = tried first")
    max_retries: int = Field(default=3, ge=0)
    timeout_seconds: int = Field(default=120, ge=1)
    tpm_limit: int = Field(default=0, ge=0, description="Optional per-key 60s TPM cap (0 = disabled/reactive only)")
    rpm_limit: int = Field(default=0, ge=0, description="Optional per-key 60s RPM cap (0 = disabled)")
    cooldown_seconds: int = Field(default=60, ge=1, description="Base 429 cooldown seconds per key")


class ProviderSectionUpdate(BaseModel):
    """Schema for updating an existing provider section. All fields optional."""

    name: str | None = Field(default=None, max_length=255)
    base_url: str | None = None
    api_key: str | None = None
    proxy_urls: str | None = None
    model: str | None = Field(default=None, max_length=255)
    is_active: bool | None = None
    priority: int | None = None
    max_retries: int | None = Field(default=None, ge=0)
    timeout_seconds: int | None = Field(default=None, ge=1)
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    cooldown_seconds: int | None = Field(default=None, ge=1)


class ProviderSectionKeysUpdate(BaseModel):
    """Add or replace keys for a provider section."""

    api_keys: list[str] = Field(..., min_length=1)
    replace: bool = Field(default=False, description="If true, replace existing keys; if false, append unique keys")


class ProviderSectionResponse(BaseModel):
    """Schema returned when reading a provider section."""

    id: int
    name: str
    base_url: str
    api_key: str
    proxy_urls: str = ""
    model: str
    is_active: bool
    priority: int
    max_retries: int
    timeout_seconds: int
    tpm_limit: int = 0
    rpm_limit: int = 0
    cooldown_seconds: int = 60
    created_at: datetime.datetime
    updated_at: datetime.datetime

    model_config = {"from_attributes": True}

    @computed_field
    @property
    def key_count(self) -> int:
        keys = parse_api_keys(self.api_key)
        return 0 if keys == [""] else len(keys)

    @computed_field
    @property
    def masked_keys(self) -> list[str]:
        keys = parse_api_keys(self.api_key)
        return [mask_api_key(k) for k in keys if k]

    @computed_field
    @property
    def proxy_count(self) -> int:
        return len(parse_proxy_urls(self.proxy_urls))

    @computed_field
    @property
    def masked_proxies(self) -> list[str]:
        return [mask_proxy_url(p) for p in parse_proxy_urls(self.proxy_urls)]


# ---------------------------------------------------------------------------
# Key Pool & Proxy Status schemas
# ---------------------------------------------------------------------------

class KeySlotStatusResponse(BaseModel):
    slot_id: str
    section_id: int
    section_name: str
    model: str
    key_index: int
    total_keys_in_section: int
    key_hint: str
    sticky_proxy: str = "direct"
    is_active: bool
    status: str
    cooldown_remaining_seconds: int
    cooldown_reason: str | None = None
    tpm_limit: int
    rpm_limit: int
    window_tokens_60s: int
    window_requests_60s: int
    total_requests: int
    total_success: int
    total_429: int
    last_error: str | None = None


class ProxySlotStatusResponse(BaseModel):
    proxy_id: str
    section_id: int
    section_name: str
    proxy_hint: str
    assigned_keys_count: int
    confirmed_keys_count: int
    status: str
    cooldown_remaining_seconds: int
    total_uses: int
    total_success: int
    total_failures: int
    last_error: str | None = None


class KeyPoolSummaryResponse(BaseModel):
    total_keys: int
    ready_keys: int
    cooling_keys: int
    items: list[KeySlotStatusResponse]
    proxies: list[ProxySlotStatusResponse] = []


# ---------------------------------------------------------------------------
# Proxy Log schemas
# ---------------------------------------------------------------------------

class ProxyLogResponse(BaseModel):
    """Schema for a single proxy log entry."""

    id: int
    request_id: uuid.UUID
    section_id: int | None = None
    section_name: str | None = None
    key_hint: str | None = None
    proxy_hint: str | None = None
    endpoint: str
    request_model: str | None = None
    resolved_model: str | None = None
    request_body: dict[str, Any] | None = None
    response_body: dict[str, Any] | None = None
    status_code: int | None = None
    is_success: bool
    error_message: str | None = None
    latency_ms: int | None = None
    tokens_prompt: int | None = None
    tokens_completion: int | None = None
    created_at: datetime.datetime

    model_config = {"from_attributes": True}


class ProxyLogListResponse(BaseModel):
    """Paginated list of proxy log entries."""

    total: int
    page: int
    page_size: int
    items: list[ProxyLogResponse]


# ---------------------------------------------------------------------------
# Stats schemas
# ---------------------------------------------------------------------------

class SectionStatsItem(BaseModel):
    """Per-section aggregate statistics."""

    section_id: int | None = None
    section_name: str | None = None
    total_requests: int = 0
    success_count: int = 0
    failure_count: int = 0
    success_rate: float = 0.0
    avg_latency_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0


class StatsResponse(BaseModel):
    """Aggregate statistics for the proxy."""

    total_requests: int = 0
    success_count: int = 0
    failure_count: int = 0
    success_rate: float = 0.0
    avg_latency_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    per_section: list[SectionStatsItem] = []
