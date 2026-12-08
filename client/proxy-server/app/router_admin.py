import datetime
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from tortoise import Tortoise

from app.config import settings
from app.key_pool import parse_api_keys, parse_proxy_urls
from app.models import ProviderSection, ProxyLog
from app.proxy_service import key_pool
from app.schemas import (
    KeyPoolSummaryResponse,
    KeySlotStatusResponse,
    ProviderSectionCreate,
    ProviderSectionKeysUpdate,
    ProviderSectionResponse,
    ProviderSectionUpdate,
    ProxyLogListResponse,
    ProxyLogResponse,
    ProxySlotStatusResponse,
    SectionStatsItem,
    StatsResponse,
)

router = APIRouter(prefix="/api", tags=["admin"])


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------

@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Health status and active section/key count via Tortoise ORM."""
    try:
        active_sections = await ProviderSection.filter(is_active=True).all()
        snapshots, _ = await key_pool.get_status_snapshot(
            active_sections,
            default_tpm_limit=settings.DEFAULT_TPM_LIMIT,
            default_rpm_limit=settings.DEFAULT_RPM_LIMIT,
            default_cooldown_seconds=settings.TPM_COOLDOWN_SECONDS,
        )
        ready_keys = sum(1 for s in snapshots if s["status"] == "ready")
        cooling_keys = sum(1 for s in snapshots if s["status"] == "cooling_down")
        return {
            "status": "healthy",
            "database": "connected",
            "orm": "tortoise-orm",
            "active_sections": len(active_sections),
            "total_active_keys": len(snapshots),
            "ready_keys": ready_keys,
            "cooling_keys": cooling_keys,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database_error": str(e),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }


# ---------------------------------------------------------------------------
# Provider Sections CRUD
# ---------------------------------------------------------------------------

@router.get("/sections", response_model=list[ProviderSectionResponse])
async def list_sections():
    """List all configured provider sections ordered by priority."""
    sections = await ProviderSection.all().order_by("priority", "id")
    return [ProviderSectionResponse.model_validate(s) for s in sections]


@router.post("/sections", response_model=ProviderSectionResponse, status_code=status.HTTP_201_CREATED)
async def create_section(payload: ProviderSectionCreate):
    """Register a new provider section (supports multi-line API keys and HTTP proxies)."""
    existing = await ProviderSection.get_or_none(name=payload.name.strip())
    if existing is not None:
        raise HTTPException(status_code=400, detail=f"A section named '{payload.name}' already exists")

    normalized_keys = "\n".join(parse_api_keys(payload.api_key)) or "none"
    normalized_proxies = "\n".join(parse_proxy_urls(payload.proxy_urls))

    section = await ProviderSection.create(
        name=payload.name.strip(),
        base_url=payload.base_url.strip().rstrip("/"),
        api_key=normalized_keys,
        proxy_urls=normalized_proxies,
        model=payload.model.strip(),
        is_active=payload.is_active,
        priority=payload.priority,
        max_retries=payload.max_retries,
        timeout_seconds=payload.timeout_seconds,
        tpm_limit=payload.tpm_limit,
        rpm_limit=payload.rpm_limit,
        cooldown_seconds=payload.cooldown_seconds,
    )
    return ProviderSectionResponse.model_validate(section)


@router.get("/sections/{section_id}", response_model=ProviderSectionResponse)
async def get_section(section_id: int):
    """Fetch single section by ID."""
    section = await ProviderSection.get_or_none(id=section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")
    return ProviderSectionResponse.model_validate(section)


@router.put("/sections/{section_id}", response_model=ProviderSectionResponse)
async def update_section(section_id: int, payload: ProviderSectionUpdate):
    """Update section configuration."""
    section = await ProviderSection.get_or_none(id=section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")

    update_data = payload.model_dump(exclude_unset=True)

    if "name" in update_data and update_data["name"] != section.name:
        existing = await ProviderSection.get_or_none(name=update_data["name"].strip())
        if existing is not None:
            raise HTTPException(status_code=400, detail=f"Name '{update_data['name']}' already in use")

    for field, val in update_data.items():
        if field == "base_url" and isinstance(val, str):
            val = val.strip().rstrip("/")
        elif field == "api_key" and isinstance(val, str):
            val = "\n".join(parse_api_keys(val)) or "none"
        elif field == "proxy_urls" and isinstance(val, str):
            val = "\n".join(parse_proxy_urls(val))
        elif isinstance(val, str):
            val = val.strip()
        setattr(section, field, val)

    await section.save()
    return ProviderSectionResponse.model_validate(section)


@router.post("/sections/{section_id}/keys", response_model=ProviderSectionResponse)
async def add_or_replace_section_keys(section_id: int, payload: ProviderSectionKeysUpdate):
    """Append unique API keys (or replace all keys) on an existing provider section."""
    section = await ProviderSection.get_or_none(id=section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")

    incoming: list[str] = []
    for raw in payload.api_keys:
        incoming.extend(k for k in parse_api_keys(raw) if k)

    if not incoming:
        raise HTTPException(status_code=400, detail="No valid API keys provided")

    if payload.replace:
        merged = list(dict.fromkeys(incoming))
    else:
        existing = [k for k in parse_api_keys(section.api_key) if k]
        merged = list(dict.fromkeys([*existing, *incoming]))

    section.api_key = "\n".join(merged)
    await section.save()
    return ProviderSectionResponse.model_validate(section)


@router.delete("/sections/{section_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_section(section_id: int):
    """Delete a provider section."""
    section = await ProviderSection.get_or_none(id=section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")
    await section.delete()
    return None


@router.patch("/sections/{section_id}/toggle", response_model=ProviderSectionResponse)
async def toggle_section_active(section_id: int):
    """Toggle a section's is_active status between true and false."""
    section = await ProviderSection.get_or_none(id=section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")
    section.is_active = not section.is_active
    await section.save()
    return ProviderSectionResponse.model_validate(section)


# ---------------------------------------------------------------------------
# Key Pool & Proxy Status / Cooldown Control
# ---------------------------------------------------------------------------

@router.get("/keys/status", response_model=KeyPoolSummaryResponse)
async def get_keys_status(section_id: int | None = None):
    """Inspect per-key readiness, sticky proxy mappings, active cooldowns, and 60s TPM/RPM usage."""
    query = ProviderSection.all().order_by("priority", "id")
    if section_id is not None:
        query = query.filter(id=section_id)
    sections = await query
    items, proxy_items = await key_pool.get_status_snapshot(
        sections,
        default_tpm_limit=settings.DEFAULT_TPM_LIMIT,
        default_rpm_limit=settings.DEFAULT_RPM_LIMIT,
        default_cooldown_seconds=settings.TPM_COOLDOWN_SECONDS,
    )
    ready = sum(1 for i in items if i["is_active"] and i["status"] == "ready")
    cooling = sum(1 for i in items if i["status"] == "cooling_down")
    return KeyPoolSummaryResponse(
        total_keys=len(items),
        ready_keys=ready,
        cooling_keys=cooling,
        items=[KeySlotStatusResponse(**i) for i in items],
        proxies=[ProxySlotStatusResponse(**p) for p in proxy_items],
    )


@router.post("/keys/reset-cooldowns")
async def reset_key_cooldowns(
    section_id: int | None = None,
    slot_id: str | None = None,
    proxy_id: str | None = None,
) -> dict[str, int]:
    """Manually clear active cooldowns for keys and/or proxies."""
    cleared = await key_pool.reset_cooldowns(
        section_id=section_id,
        slot_id=slot_id,
        proxy_id=proxy_id,
    )
    return {"reset_count": cleared}


# ---------------------------------------------------------------------------
# Proxy Logs & Audit
# ---------------------------------------------------------------------------

@router.get("/logs", response_model=ProxyLogListResponse)
async def list_logs(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    section_id: int | None = None,
    is_success: bool | None = None,
    endpoint: str | None = None,
    request_model: str | None = None,
):
    """Paginated list of proxy call logs with optional filtering via Tortoise ORM."""
    query = ProxyLog.all()

    if section_id is not None:
        query = query.filter(section_id=section_id)
    if is_success is not None:
        query = query.filter(is_success=is_success)
    if endpoint:
        query = query.filter(endpoint=endpoint)
    if request_model:
        query = query.filter(request_model__icontains=request_model)

    total = await query.count()
    offset = (page - 1) * page_size
    items = await query.order_by("-created_at", "-id").offset(offset).limit(page_size)

    return ProxyLogListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[ProxyLogResponse.model_validate(item) for item in items],
    )


@router.get("/logs/{request_id}", response_model=list[ProxyLogResponse])
async def get_logs_by_request_id(request_id: uuid.UUID):
    """Retrieve all attempt logs associated with a single request trace ID."""
    results = await ProxyLog.filter(request_id=request_id).order_by("created_at", "id")
    if not results:
        raise HTTPException(status_code=404, detail="No logs found for this request ID")
    return [ProxyLogResponse.model_validate(r) for r in results]


@router.delete("/logs", status_code=status.HTTP_200_OK)
async def clear_old_logs(
    days: int = Query(default=30, ge=1, description="Delete logs older than N days"),
):
    """Delete log entries older than the specified retention window."""
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    deleted_rows = await ProxyLog.filter(created_at__lt=cutoff).delete()
    return {"deleted_rows": deleted_rows, "cutoff_date": cutoff.isoformat()}


# ---------------------------------------------------------------------------
# Analytics & Aggregates
# ---------------------------------------------------------------------------

@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Aggregate statistics including overall metrics and per-section breakdown."""
    conn = Tortoise.get_connection("default")

    global_query = """
        SELECT
            COUNT(id) AS total,
            COALESCE(SUM(CASE WHEN is_success THEN 1 ELSE 0 END), 0) AS success,
            COALESCE(SUM(CASE WHEN NOT is_success THEN 1 ELSE 0 END), 0) AS failure,
            AVG(latency_ms) AS avg_latency,
            COALESCE(SUM(tokens_prompt), 0) AS prompt_tokens,
            COALESCE(SUM(tokens_completion), 0) AS comp_tokens
        FROM proxy_logs
    """
    g_res = await conn.execute_query_dict(global_query)
    row = g_res[0] if g_res else {}

    total = int(row.get("total") or 0)
    success = int(row.get("success") or 0)
    failure = int(row.get("failure") or 0)
    success_rate = round((success / total * 100), 1) if total > 0 else 0.0
    avg_latency = round(float(row["avg_latency"]), 1) if row.get("avg_latency") is not None else None
    prompt_tokens = int(row.get("prompt_tokens") or 0)
    comp_tokens = int(row.get("comp_tokens") or 0)

    sec_query = """
        SELECT
            section_id,
            section_name,
            COUNT(id) AS total,
            COALESCE(SUM(CASE WHEN is_success THEN 1 ELSE 0 END), 0) AS success,
            COALESCE(SUM(CASE WHEN NOT is_success THEN 1 ELSE 0 END), 0) AS failure,
            AVG(latency_ms) AS avg_latency,
            COALESCE(SUM(tokens_prompt), 0) AS prompt_tokens,
            COALESCE(SUM(tokens_completion), 0) AS comp_tokens
        FROM proxy_logs
        GROUP BY section_id, section_name
        ORDER BY COUNT(id) DESC
    """
    sec_rows = await conn.execute_query_dict(sec_query)

    per_section = []
    for r in sec_rows:
        s_tot = int(r.get("total") or 0)
        s_succ = int(r.get("success") or 0)
        s_fail = int(r.get("failure") or 0)
        s_rate = round((s_succ / s_tot * 100), 1) if s_tot > 0 else 0.0
        s_lat = round(float(r["avg_latency"]), 1) if r.get("avg_latency") is not None else None
        per_section.append(
            SectionStatsItem(
                section_id=r.get("section_id"),
                section_name=r.get("section_name") or "Unknown",
                total_requests=s_tot,
                success_count=s_succ,
                failure_count=s_fail,
                success_rate=s_rate,
                avg_latency_ms=s_lat,
                total_prompt_tokens=int(r.get("prompt_tokens") or 0),
                total_completion_tokens=int(r.get("comp_tokens") or 0),
            )
        )

    return StatsResponse(
        total_requests=total,
        success_count=success,
        failure_count=failure,
        success_rate=success_rate,
        avg_latency_ms=avg_latency,
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=comp_tokens,
        per_section=per_section,
    )
