import datetime
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import ProviderSection, ProxyLog
from app.schemas import (
    ProviderSectionCreate,
    ProviderSectionResponse,
    ProviderSectionUpdate,
    ProxyLogListResponse,
    ProxyLogResponse,
    SectionStatsItem,
    StatsResponse,
)

router = APIRouter(prefix="/api", tags=["admin"])


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------

@router.get("/health")
async def health_check(db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """Health status and active section count."""
    try:
        stmt = select(func.count(ProviderSection.id)).where(ProviderSection.is_active.is_(True))
        result = await db.execute(stmt)
        active_sections = result.scalar_one_or_none() or 0
        return {
            "status": "healthy",
            "database": "connected",
            "active_sections": active_sections,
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
async def list_sections(db: AsyncSession = Depends(get_db)):
    """List all configured provider sections ordered by priority."""
    stmt = select(ProviderSection).order_by(ProviderSection.priority.asc(), ProviderSection.id.asc())
    result = await db.execute(stmt)
    return result.scalars().all()


@router.post("/sections", response_model=ProviderSectionResponse, status_code=status.HTTP_201_CREATED)
async def create_section(
    payload: ProviderSectionCreate,
    db: AsyncSession = Depends(get_db),
):
    """Register a new provider section."""
    existing = await db.execute(select(ProviderSection).where(ProviderSection.name == payload.name))
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(status_code=400, detail=f"A section named '{payload.name}' already exists")

    section = ProviderSection(
        name=payload.name.strip(),
        base_url=payload.base_url.strip().rstrip("/"),
        api_key=payload.api_key.strip(),
        model=payload.model.strip(),
        is_active=payload.is_active,
        priority=payload.priority,
        max_retries=payload.max_retries,
        timeout_seconds=payload.timeout_seconds,
    )
    db.add(section)
    await db.commit()
    await db.refresh(section)
    return section


@router.get("/sections/{section_id}", response_model=ProviderSectionResponse)
async def get_section(section_id: int, db: AsyncSession = Depends(get_db)):
    """Fetch single section by ID."""
    section = await db.get(ProviderSection, section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")
    return section


@router.put("/sections/{section_id}", response_model=ProviderSectionResponse)
async def update_section(
    section_id: int,
    payload: ProviderSectionUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Update section configuration."""
    section = await db.get(ProviderSection, section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")

    update_data = payload.model_dump(exclude_unset=True)

    # Check for name uniqueness if name is changing
    if "name" in update_data and update_data["name"] != section.name:
        existing = await db.execute(
            select(ProviderSection).where(ProviderSection.name == update_data["name"])
        )
        if existing.scalar_one_or_none() is not None:
            raise HTTPException(status_code=400, detail=f"Name '{update_data['name']}' already in use")

    for field, val in update_data.items():
        if field == "base_url" and isinstance(val, str):
            val = val.strip().rstrip("/")
        elif isinstance(val, str):
            val = val.strip()
        setattr(section, field, val)

    section.updated_at = datetime.datetime.now(datetime.timezone.utc)
    await db.commit()
    await db.refresh(section)
    return section


@router.delete("/sections/{section_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_section(section_id: int, db: AsyncSession = Depends(get_db)):
    """Delete a provider section."""
    section = await db.get(ProviderSection, section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")
    await db.delete(section)
    await db.commit()
    return None


@router.patch("/sections/{section_id}/toggle", response_model=ProviderSectionResponse)
async def toggle_section_active(section_id: int, db: AsyncSession = Depends(get_db)):
    """Toggle a section's is_active status between true and false."""
    section = await db.get(ProviderSection, section_id)
    if not section:
        raise HTTPException(status_code=404, detail="Section not found")
    section.is_active = not section.is_active
    section.updated_at = datetime.datetime.now(datetime.timezone.utc)
    await db.commit()
    await db.refresh(section)
    return section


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
    db: AsyncSession = Depends(get_db),
):
    """Paginated list of proxy call logs with optional filtering."""
    filters = []
    if section_id is not None:
        filters.append(ProxyLog.section_id == section_id)
    if is_success is not None:
        filters.append(ProxyLog.is_success.is_(is_success))
    if endpoint:
        filters.append(ProxyLog.endpoint == endpoint)
    if request_model:
        filters.append(ProxyLog.request_model.ilike(f"%{request_model}%"))

    count_stmt = select(func.count(ProxyLog.id))
    if filters:
        count_stmt = count_stmt.where(*filters)
    total = (await db.execute(count_stmt)).scalar_one_or_none() or 0

    offset = (page - 1) * page_size
    stmt = (
        select(ProxyLog)
        .order_by(ProxyLog.created_at.desc(), ProxyLog.id.desc())
        .offset(offset)
        .limit(page_size)
    )
    if filters:
        stmt = stmt.where(*filters)

    items = (await db.execute(stmt)).scalars().all()

    return ProxyLogListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=items,
    )


@router.get("/logs/{request_id}", response_model=list[ProxyLogResponse])
async def get_logs_by_request_id(
    request_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Retrieve all attempt logs associated with a single request trace ID."""
    stmt = (
        select(ProxyLog)
        .where(ProxyLog.request_id == request_id)
        .order_by(ProxyLog.created_at.asc(), ProxyLog.id.asc())
    )
    results = (await db.execute(stmt)).scalars().all()
    if not results:
        raise HTTPException(status_code=404, detail="No logs found for this request ID")
    return results


@router.delete("/logs", status_code=status.HTTP_200_OK)
async def clear_old_logs(
    days: int = Query(default=30, ge=1, description="Delete logs older than N days"),
    db: AsyncSession = Depends(get_db),
):
    """Delete log entries older than the specified retention window."""
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    stmt = delete(ProxyLog).where(ProxyLog.created_at < cutoff)
    result = await db.execute(stmt)
    await db.commit()
    return {"deleted_rows": result.rowcount, "cutoff_date": cutoff.isoformat()}


# ---------------------------------------------------------------------------
# Analytics & Aggregates
# ---------------------------------------------------------------------------

@router.get("/stats", response_model=StatsResponse)
async def get_stats(db: AsyncSession = Depends(get_db)):
    """Aggregate statistics including overall metrics and per-section breakdown."""
    # Global aggregates
    global_stmt = select(
        func.count(ProxyLog.id).label("total"),
        func.sum(func.case((ProxyLog.is_success.is_(True), 1), else_=0)).label("success"),
        func.sum(func.case((ProxyLog.is_success.is_(False), 1), else_=0)).label("failure"),
        func.avg(ProxyLog.latency_ms).label("avg_latency"),
        func.sum(ProxyLog.tokens_prompt).label("prompt_tokens"),
        func.sum(ProxyLog.tokens_completion).label("comp_tokens"),
    )
    g_res = (await db.execute(global_stmt)).one()

    total = g_res.total or 0
    success = g_res.success or 0
    failure = g_res.failure or 0
    success_rate = round((success / total * 100), 1) if total > 0 else 0.0
    avg_latency = round(float(g_res.avg_latency), 1) if g_res.avg_latency is not None else None
    prompt_tokens = int(g_res.prompt_tokens or 0)
    comp_tokens = int(g_res.comp_tokens or 0)

    # Per-section breakdown
    sec_stmt = (
        select(
            ProxyLog.section_id,
            ProxyLog.section_name,
            func.count(ProxyLog.id).label("total"),
            func.sum(func.case((ProxyLog.is_success.is_(True), 1), else_=0)).label("success"),
            func.sum(func.case((ProxyLog.is_success.is_(False), 1), else_=0)).label("failure"),
            func.avg(ProxyLog.latency_ms).label("avg_latency"),
            func.sum(ProxyLog.tokens_prompt).label("prompt_tokens"),
            func.sum(ProxyLog.tokens_completion).label("comp_tokens"),
        )
        .group_by(ProxyLog.section_id, ProxyLog.section_name)
        .order_by(func.count(ProxyLog.id).desc())
    )
    sec_rows = (await db.execute(sec_stmt)).all()

    per_section = []
    for r in sec_rows:
        s_tot = r.total or 0
        s_succ = r.success or 0
        s_fail = r.failure or 0
        s_rate = round((s_succ / s_tot * 100), 1) if s_tot > 0 else 0.0
        per_section.append(
            SectionStatsItem(
                section_id=r.section_id,
                section_name=r.section_name or "Unknown",
                total_requests=s_tot,
                success_count=s_succ,
                failure_count=s_fail,
                success_rate=s_rate,
                avg_latency_ms=round(float(r.avg_latency), 1) if r.avg_latency is not None else None,
                total_prompt_tokens=int(r.prompt_tokens or 0),
                total_completion_tokens=int(r.comp_tokens or 0),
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
