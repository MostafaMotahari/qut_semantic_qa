"""
TaskIQ broker — Redis LIST queue with result backend and Dashboard middleware.

Both the bot process (producer) and the worker process (consumer)
import this module; they share the same broker instance so tasks
registered here are available to both sides.
"""

from typing import Any

from taskiq import AsyncBroker, TaskiqMessage, TaskiqResult
from taskiq_dashboard import DashboardMiddleware
from taskiq_redis import ListQueueBroker, RedisAsyncResultBackend

from app.core.config import settings


class PipelineDashboardMiddleware(DashboardMiddleware):
    """
    Custom Dashboard middleware that ensures step-level errors or warnings
    returned by tasks are recorded in the TaskIQ Dashboard's error section
    even when the task handled fallback delivery to the user gracefully.
    """

    async def post_execute(
        self,
        message: TaskiqMessage,
        result: TaskiqResult[Any],
    ) -> None:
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
