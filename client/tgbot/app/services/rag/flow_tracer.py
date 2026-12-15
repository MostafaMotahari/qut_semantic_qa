"""
Lightweight pipeline step tracer for bottleneck diagnosis and live TaskIQ Dashboard updates.

Zero coupling to TaskIQ or Telegram so it works identically in unit tests, CLI, Web UI,
and TaskIQ workers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import time
from typing import Any, Awaitable, Callable

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


@dataclass(slots=True)
class StepRecord:
    step: str
    status: str = "running"  # running | done | skipped | failed
    started_at_iso: str = field(default_factory=_utc_iso)
    started_mono: float = field(default_factory=time.monotonic)
    elapsed_ms: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_compact(self, total_ms: float) -> dict[str, Any]:
        pct = (
            round((self.elapsed_ms / total_ms) * 100.0, 1)
            if (self.elapsed_ms is not None and total_ms > 0)
            else None
        )
        return {
            "step": self.step,
            "status": self.status,
            "elapsed_ms": round(self.elapsed_ms, 2) if self.elapsed_ms is not None else None,
            "share_pct": pct,
            "details": self.details,
        }


class PipelineTracer:
    """Tracks step-by-step execution timings, bottlenecks, and emits live label updates."""

    def __init__(
        self,
        *,
        on_update: ProgressCallback | None = None,
    ) -> None:
        self.created_mono = time.monotonic()
        self.on_update = on_update
        self._steps: list[StepRecord] = []
        self._by_name: dict[str, StepRecord] = {}
        self.mode_label: str = "-"

    async def _emit(self) -> None:
        if self.on_update is None:
            return
        try:
            res = self.on_update(self.to_dashboard_labels())
            if inspect.isawaitable(res):
                await res
        except Exception:
            pass

    async def start_step(
        self,
        step: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        rec = self._by_name.get(step)
        if rec is None:
            rec = StepRecord(step=step, status="running", details=dict(details or {}))
            self._steps.append(rec)
            self._by_name[step] = rec
        else:
            rec.status = "running"
            rec.started_mono = time.monotonic()
            rec.started_at_iso = _utc_iso()
            if details:
                rec.details.update(details)
        await self._emit()

    async def end_step(
        self,
        step: str,
        *,
        status: str = "done",
        details: dict[str, Any] | None = None,
        elapsed_ms: float | None = None,
    ) -> None:
        rec = self._by_name.get(step)
        if rec is None:
            rec = StepRecord(step=step, status=status, details=dict(details or {}))
            self._steps.append(rec)
            self._by_name[step] = rec
        rec.status = status
        rec.elapsed_ms = (
            round(float(elapsed_ms), 2)
            if elapsed_ms is not None
            else round((time.monotonic() - rec.started_mono) * 1000.0, 2)
        )
        if details:
            rec.details.update(details)
        await self._emit()

    async def update_step_details(self, step: str, details: dict[str, Any]) -> None:
        """Update details on an already-running step without resetting its timer, and emit live labels."""
        rec = self._by_name.get(step)
        if rec is None:
            return
        rec.details.update(details)
        await self._emit()

    async def skip_step(
        self,
        step: str,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        merged = {"skip_reason": reason}
        if details:
            merged.update(details)
        await self.end_step(step, status="skipped", details=merged, elapsed_ms=0.0)

    async def fail_active_or_step(
        self,
        error: str,
        *,
        step: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        target = self._by_name.get(step) if step else None
        if target is None:
            for rec in reversed(self._steps):
                if rec.status == "running":
                    target = rec
                    break
        if target is None:
            target = StepRecord(step=step or "pipeline", status="failed")
            self._steps.append(target)
            self._by_name[target.step] = target

        target.status = "failed"
        target.elapsed_ms = round((time.monotonic() - target.started_mono) * 1000.0, 2)
        target.details["error"] = str(error)[:300]
        if details:
            target.details.update(details)
        await self._emit()

    def total_elapsed_ms(self) -> float:
        return round((time.monotonic() - self.created_mono) * 1000.0, 2)

    def get_bottleneck(self) -> dict[str, Any] | None:
        finished = [s for s in self._steps if s.elapsed_ms is not None and s.status != "skipped"]
        if not finished:
            return None
        total = max(0.01, sum(float(s.elapsed_ms or 0.0) for s in finished))
        slowest = max(finished, key=lambda s: float(s.elapsed_ms or 0.0))
        ms = float(slowest.elapsed_ms or 0.0)
        return {
            "step": slowest.step,
            "elapsed_ms": round(ms, 2),
            "share_pct": round((ms / total) * 100.0, 1),
            "details": slowest.details,
        }

    def _current_step_label(self, final_status: str | None = None) -> str:
        if final_status:
            return final_status
        for rec in reversed(self._steps):
            if rec.status == "running":
                elapsed = round((time.monotonic() - rec.started_mono) * 1000.0, 0)
                return f"{rec.step} [running {elapsed:.0f}ms]"
            if rec.status == "failed":
                return f"failed @ {rec.step}"
        if self._steps:
            last = self._steps[-1]
            return f"{last.step} [{last.status}]"
        return "initializing"

    def to_dashboard_labels(self, *, final_status: str | None = None) -> dict[str, Any]:
        total_ms = self.total_elapsed_ms()
        bn = self.get_bottleneck()
        bn_str = (
            f"{bn['step']} ({bn['elapsed_ms']:.0f}ms | {bn['share_pct']:.0f}%)"
            if bn
            else "-"
        )
        return {
            "current_step": self._current_step_label(final_status),
            "bottleneck": bn_str,
            "mode": self.mode_label,
            "total_elapsed_ms": total_ms,
            "flow": [s.to_compact(total_ms) for s in self._steps],
        }

    def to_result_payload(self) -> dict[str, Any]:
        total_ms = self.total_elapsed_ms()
        waterfall = {
            s.step: round(s.elapsed_ms, 2)
            for s in self._steps
            if s.elapsed_ms is not None
        }
        return {
            "total_elapsed_ms": total_ms,
            "bottleneck": self.get_bottleneck(),
            "timing_waterfall_ms": waterfall,
            "steps": [s.to_compact(total_ms) for s in self._steps],
        }
