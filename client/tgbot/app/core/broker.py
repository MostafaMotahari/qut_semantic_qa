"""
TaskIQ broker — Redis LIST queue with result backend and Dashboard middleware.

Both the bot process (producer) and the worker process (consumer)
import this module; they share the same broker instance so tasks
registered here are available to both sides.
"""

from taskiq import AsyncBroker
from taskiq_dashboard import DashboardMiddleware
from taskiq_redis import ListQueueBroker, RedisAsyncResultBackend

from app.core.config import settings

# ── Result backend (stores task results in Redis with TTL) ───────────────────
result_backend: RedisAsyncResultBackend = RedisAsyncResultBackend(
    redis_url=settings.redis_url,
    result_ex_time=3600,  # results expire after 1 h
    socket_timeout=None,
    socket_connect_timeout=10,
)

# ── Dashboard middleware — reports task events to the dashboard service ────────
_dashboard_middleware = DashboardMiddleware(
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
