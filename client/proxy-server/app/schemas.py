import datetime
import uuid
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Provider Section schemas
# ---------------------------------------------------------------------------

class ProviderSectionCreate(BaseModel):
    """Schema for creating a new provider section."""

    name: str = Field(..., max_length=255, description="Unique human-friendly name")
    base_url: str = Field(..., description="Provider base URL (e.g. https://api.openai.com)")
    api_key: str = Field(..., description="Provider API key")
    model: str = Field(..., max_length=255, description="Model identifier (e.g. gpt-4o)")
    is_active: bool = Field(default=True)
    priority: int = Field(default=0, description="Lower = tried first")
    max_retries: int = Field(default=3, ge=0)
    timeout_seconds: int = Field(default=60, ge=1)


class ProviderSectionUpdate(BaseModel):
    """Schema for updating an existing provider section. All fields optional."""

    name: str | None = Field(default=None, max_length=255)
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = Field(default=None, max_length=255)
    is_active: bool | None = None
    priority: int | None = None
    max_retries: int | None = Field(default=None, ge=0)
    timeout_seconds: int | None = Field(default=None, ge=1)


class ProviderSectionResponse(BaseModel):
    """Schema returned when reading a provider section."""

    id: int
    name: str
    base_url: str
    api_key: str
    model: str
    is_active: bool
    priority: int
    max_retries: int
    timeout_seconds: int
    created_at: datetime.datetime
    updated_at: datetime.datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Proxy Log schemas
# ---------------------------------------------------------------------------

class ProxyLogResponse(BaseModel):
    """Schema for a single proxy log entry."""

    id: int
    request_id: uuid.UUID
    section_id: int | None = None
    section_name: str | None = None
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
