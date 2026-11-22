import asyncio
import unittest

from app.proxy_service import (
    RoundRobinState,
    build_upstream_url,
    extract_usage_tokens,
)
from app.schemas import (
    ProviderSectionCreate,
    ProviderSectionUpdate,
    StatsResponse,
)


class TestProxyHelperFunctions(unittest.TestCase):
    """Test URL construction and token extraction helpers."""

    def test_build_upstream_url_standard(self):
        url = build_upstream_url("https://api.openai.com", "/v1/chat/completions")
        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")

    def test_build_upstream_url_trailing_slash(self):
        url = build_upstream_url("https://api.openai.com/", "/v1/chat/completions")
        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")

    def test_build_upstream_url_base_already_has_v1(self):
        # Prevent /v1/v1/chat/completions when provider base_url is configured with /v1
        url = build_upstream_url("http://ibnsina-chat:8080/v1", "/v1/chat/completions")
        self.assertEqual(url, "http://ibnsina-chat:8080/v1/chat/completions")

        url2 = build_upstream_url("http://ibnsina-chat:8080/v1/", "/v1/chat/completions")
        self.assertEqual(url2, "http://ibnsina-chat:8080/v1/chat/completions")

    def test_build_upstream_url_non_v1(self):
        url = build_upstream_url("http://localhost:8080", "/health")
        self.assertEqual(url, "http://localhost:8080/health")

    def test_extract_usage_tokens_valid(self):
        data = {
            "id": "chatcmpl-123",
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 42,
                "total_tokens": 57,
            },
        }
        prompt, comp = extract_usage_tokens(data)
        self.assertEqual(prompt, 15)
        self.assertEqual(comp, 42)

    def test_extract_usage_tokens_missing(self):
        data = {"id": "chatcmpl-123"}
        prompt, comp = extract_usage_tokens(data)
        self.assertIsNone(prompt)
        self.assertIsNone(comp)


class TestRoundRobin(unittest.IsolatedAsyncioTestCase):
    """Test round-robin atomic counter behavior."""

    async def test_round_robin_rotation(self):
        rr = RoundRobinState()
        n = 3
        # Should cycle 0, 1, 2, 0, 1, 2...
        results = [await rr.get_and_increment(n) for _ in range(6)]
        self.assertEqual(results, [0, 1, 2, 0, 1, 2])

    async def test_round_robin_concurrency(self):
        rr = RoundRobinState()
        n = 5

        async def worker():
            return await rr.get_and_increment(n)

        # Run 20 concurrent requests
        tasks = [worker() for _ in range(20)]
        results = await asyncio.gather(*tasks)
        # All returned indices should be within [0, n-1]
        for r in results:
            self.assertTrue(0 <= r < n)


class TestSchemas(unittest.TestCase):
    """Test Pydantic schemas validation."""

    def test_provider_section_create(self):
        sec = ProviderSectionCreate(
            name="openai-test",
            base_url="https://api.openai.com",
            api_key="sk-test",
            model="gpt-4o",
            priority=1,
            max_retries=2,
            timeout_seconds=45,
        )
        self.assertEqual(sec.name, "openai-test")
        self.assertEqual(sec.max_retries, 2)
        self.assertTrue(sec.is_active)

    def test_provider_section_update(self):
        update = ProviderSectionUpdate(
            is_active=False,
            priority=5,
        )
        data = update.model_dump(exclude_unset=True)
        self.assertEqual(data, {"is_active": False, "priority": 5})

    def test_stats_response_defaults(self):
        stats = StatsResponse()
        self.assertEqual(stats.total_requests, 0)
        self.assertEqual(stats.success_rate, 0.0)
        self.assertEqual(stats.per_section, [])


class TestModelResolutionLogic(unittest.TestCase):
    """Test the logic for general vs strictly specified model dispatch."""

    def test_general_model_detection(self):
        general_candidates = ["general", "GENERAL", "General", "default", "auto", "", None]
        for val in general_candidates:
            is_gen = not val or val.strip().lower() in ("general", "default", "auto")
            self.assertTrue(is_gen, f"Failed for candidate: {val}")

    def test_strict_model_detection(self):
        strict_candidates = ["gpt-4o", "claude-3-5-sonnet", "ibnsina-3b", "text-embedding-3-small"]
        for val in strict_candidates:
            is_gen = not val or val.strip().lower() in ("general", "default", "auto")
            self.assertFalse(is_gen, f"Failed for candidate: {val}")


class TestTortoiseORMStats(unittest.IsolatedAsyncioTestCase):
    """Test stats aggregation and health endpoints with Tortoise ORM."""

    async def test_stats_empty_database(self):
        from tortoise import Tortoise
        from app.router_admin import get_stats, health_check

        await Tortoise.init(
            db_url="sqlite://:memory:",
            modules={"models": ["app.models"]}
        )
        await Tortoise.generate_schemas()

        health = await health_check()
        self.assertEqual(health["status"], "healthy")
        self.assertEqual(health["orm"], "tortoise-orm")

        stats = await get_stats()
        self.assertEqual(stats.total_requests, 0)
        self.assertEqual(stats.success_rate, 0.0)
        self.assertEqual(stats.per_section, [])

        await Tortoise.close_connections()


if __name__ == "__main__":
    unittest.main()
