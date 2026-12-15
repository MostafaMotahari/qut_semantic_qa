"""
TaskIQ broker — Redis LIST queue with result backend and live Dashboard flow middleware.

Both the bot process (producer) and the worker process (consumer)
import this module; they share the same broker instance so tasks
registered here are available to both sides.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urljoin

from taskiq import AsyncBroker, TaskiqMessage, TaskiqResult
from taskiq_dashboard import DashboardMiddleware
from taskiq_redis import ListQueueBroker, RedisAsyncResultBackend

from app.core.config import settings


class PipelineDashboardMiddleware(DashboardMiddleware):
    """
    Custom Dashboard middleware that:
      1. Tracks live per-task execution flow & bottleneck labels (`api/tasks/{id}/started`)
         while preserving the original `startedAt` timestamp.
      2. Flushes pending live progress requests before `executed` so status never races.
      3. Records step-level errors even when fallback delivery handled the user reply.
    """

    def __init__(
        self,
        url: str,
        api_token: str,
        timeout: float = 5.0,
        broker_name: str = "default_broker",
    ) -> None:
        super().__init__(url=url, api_token=api_token, timeout=timeout, broker_name=broker_name)
        self._active_meta: dict[str, dict[str, Any]] = {}
        self._progress_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._finished_tasks: set[str] = set()

    async def pre_execute(self, message: TaskiqMessage) -> TaskiqMessage:
        dict_message: dict[str, Any] = message.model_dump(mode="json")
        started_at = self._now_iso()
        self._finished_tasks.discard(message.task_id)
        self._active_meta[message.task_id] = {
            "startedAt": started_at,
            "taskName": message.task_name,
            "args": dict_message["args"],
            "kwargs": dict_message["kwargs"],
            "baseLabels": dict(dict_message.get("labels") or {}),
        }
        await self._spawn_request(
            f"api/tasks/{message.task_id}/started",
            {
                "args": dict_message["args"],
                "kwargs": dict_message["kwargs"],
                "labels": dict_message["labels"],
                "startedAt": started_at,
                "taskName": message.task_name,
                "worker": self.broker_name,
            },
        )
        return message

    async def _send_progress_payload(
        self,
        task_id: str,
        payload: dict[str, Any],
    ) -> None:
        client = self._get_client()
        try:
            resp = await client.post(
                urljoin(self.url, f"api/tasks/{task_id}/started"),
                headers={"access-token": self.api_token},
                json=payload,
            )
            resp.raise_for_status()
        except Exception:
            pass

    def publish_progress(self, task_id: str, labels_patch: dict[str, Any]) -> None:
        """Schedule a non-blocking label update for an in-flight task in TaskIQ Dashboard."""
        if task_id in self._finished_tasks:
            return
        meta = self._active_meta.get(task_id)
        if not meta:
            return

        merged_labels = {**meta["baseLabels"], **labels_patch}
        payload = {
            "args": meta["args"],
            "kwargs": meta["kwargs"],
            "labels": merged_labels,
            "startedAt": meta["startedAt"],
            "taskName": meta["taskName"],
            "worker": self.broker_name,
        }
        task = asyncio.create_task(self._send_progress_payload(task_id, payload))
        bucket = self._progress_tasks.setdefault(task_id, set())
        bucket.add(task)
        self._pending.add(task)
        task.add_done_callback(bucket.discard)
        task.add_done_callback(self._pending.discard)

    async def flush_progress(self, task_id: str, *, timeout_sec: float = 2.0) -> None:
        """Wait briefly for in-flight label updates of `task_id` before completing."""
        bucket = self._progress_tasks.pop(task_id, None)
        if not bucket:
            return
        pending = [t for t in bucket if not t.done()]
        if pending:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=timeout_sec,
                )
            except asyncio.TimeoutError:
                pass

    async def post_execute(
        self,
        message: TaskiqMessage,
        result: TaskiqResult[Any],
    ) -> None:
        self._finished_tasks.add(message.task_id)
        await self.flush_progress(message.task_id)
        self._active_meta.pop(message.task_id, None)

        dict_result: dict[str, Any] = result.model_dump(mode="json")

        error_text: str | None = None
        if result.error is not None:
            error_text = repr(result.error)
        elif isinstance(result.return_value, dict):
            err = result.return_value.get("error")
            errs = result.return_value.get("errors")
            if err:
                error_text = str(err)
            elif errs and isinstance(errs, list) and len(errs) > 0:
                error_text = "; ".join(str(e) for e in errs)

        await self._spawn_request(
            f"api/tasks/{message.task_id}/executed",
            {
                "finishedAt": self._now_iso(),
                "executionTime": result.execution_time,
                "error": error_text,
                "returnValue": {"return_value": dict_result["return_value"]},
            },
        )


def publish_task_progress(task_id: str, labels_patch: dict[str, Any]) -> None:
    """Publish live step flow & bottleneck labels for `task_id` to TaskIQ Dashboard."""
    _dashboard_middleware.publish_progress(task_id, labels_patch)


async def flush_task_progress(task_id: str) -> None:
    """Ensure all pending label updates for `task_id` settle before task completion."""
    await _dashboard_middleware.flush_progress(task_id)


# ── Result backend (stores task results in Redis with TTL) ───────────────────
result_backend: RedisAsyncResultBackend = RedisAsyncResultBackend(
    redis_url=settings.redis_url,
    result_ex_time=3600,  # results expire after 1 h
    socket_timeout=None,
    socket_connect_timeout=10,
)

# ── Dashboard middleware — reports task events to the dashboard service ────────
_dashboard_middleware = PipelineDashboardMiddleware(
    url=settings.taskiq_dashboard_url,
    api_token=settings.taskiq_dashboard_token,
    broker_name="tgbot-worker",
)

# ── Broker (Redis LIST queue — simple, reliable, ordering guaranteed) ─────────
broker: AsyncBroker = (
    ListQueueBroker(
        url=settings.redis_url,
        socket_timeout=None,
        socket_connect_timeout=10,
    )
    .with_result_backend(result_backend)
    .with_middlewares(_dashboard_middleware)
)
