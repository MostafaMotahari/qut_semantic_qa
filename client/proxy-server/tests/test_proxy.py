import asyncio
from types import SimpleNamespace
import unittest

from app.key_pool import (
    KeyPoolManager,
    classify_upstream_error,
    estimate_request_tokens,
    mask_api_key,
    parse_api_keys,
)
from app.proxy_service import (
    RoundRobinState,
    build_upstream_url,
    extract_usage_tokens,
)
from app.schemas import (
    ProviderSectionCreate,
    ProviderSectionResponse,
    ProviderSectionUpdate,
    StatsResponse,
)


class TestProxyHelperFunctions(unittest.TestCase):
    """Test URL construction, key parsing, and token extraction helpers."""

    def test_build_upstream_url_standard(self):
        url = build_upstream_url("https://api.openai.com", "/v1/chat/completions")
        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")

    def test_build_upstream_url_trailing_slash(self):
        url = build_upstream_url("https://api.openai.com/", "/v1/chat/completions")
        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")

    def test_build_upstream_url_base_already_has_v1(self):
        url = build_upstream_url("http://ibnsina-chat:8080/v1", "/v1/chat/completions")
        self.assertEqual(url, "http://ibnsina-chat:8080/v1/chat/completions")

        url2 = build_upstream_url("http://ibnsina-chat:8080/v1/", "/v1/chat/completions")
        self.assertEqual(url2, "http://ibnsina-chat:8080/v1/chat/completions")

    def test_build_upstream_url_google_ai_studio_openai(self):
        url = build_upstream_url(
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "/v1/chat/completions",
        )
        self.assertEqual(
            url,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )

    def test_build_upstream_url_full_endpoint_no_duplicate(self):
        url = build_upstream_url(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "/v1/chat/completions",
        )
        self.assertEqual(
            url,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )

    def test_build_upstream_url_non_v1(self):
        url = build_upstream_url("http://localhost:8080", "/health")
        self.assertEqual(url, "http://localhost:8080/health")

    def test_parse_api_keys_multi(self):
        raw = "AIzaKey1\nAIzaKey2, AIzaKey3; AIzaKey1"
        self.assertEqual(parse_api_keys(raw), ["AIzaKey1", "AIzaKey2", "AIzaKey3"])
        self.assertEqual(parse_api_keys("none"), [""])
        self.assertEqual(mask_api_key("AIzaKey1234"), "...1234")
        self.assertEqual(mask_api_key(""), "none")

    def test_classify_upstream_errors(self):
        kind_tpm, cd_tpm, failover_tpm = classify_upstream_error(
            429,
            '{"error": {"message": "Rate limit reached for TPM"}}',
            {"Retry-After": "42"},
        )
        self.assertEqual((kind_tpm, cd_tpm, failover_tpm), ("tpm_rate_limit", 42.0, True))

        kind_rpd, cd_rpd, failover_rpd = classify_upstream_error(
            429,
            '{"error": {"message": "Quota exceeded for quota metric requests per day"}}',
        )
        self.assertEqual((kind_rpd, failover_rpd), ("rpd_quota_exhausted", True))
        self.assertGreaterEqual(cd_rpd, 3600.0)

        kind_bad_key, _, failover_bad_key = classify_upstream_error(
            400,
            '{"error": {"message": "API key not valid. Please pass a valid API key."}}',
        )
        self.assertEqual((kind_bad_key, failover_bad_key), ("auth_error", True))

        kind_schema, cd_schema, failover_schema = classify_upstream_error(
            400,
            '{"error": {"message": "Unknown name additionalProperties"}}',
        )
        self.assertEqual((kind_schema, cd_schema, failover_schema), ("client_error", 0.0, False))

    def test_estimate_request_tokens(self):
        toks = estimate_request_tokens(
            {"messages": [{"role": "user", "content": "سلام استاد فیروزی چطوره؟"}]}
        )
        self.assertGreater(toks, 10)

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


class TestKeyPoolRotationAndCooldown(unittest.IsolatedAsyncioTestCase):
    """Test multi-key rotation, 60s TPM window selection, and per-key cooldown isolation."""

    async def test_multi_key_rotation_and_cooldown(self):
        pool = KeyPoolManager()
        sec = SimpleNamespace(
            id=1,
            name="ai-studio",
            model="gemma-4-26b-a4b-it",
            api_key="key-aaaa\nkey-bbbb\nkey-cccc",
            is_active=True,
            priority=0,
            tpm_limit=16000,
            rpm_limit=0,
            cooldown_seconds=60,
        )

        # First request selects key-aaaa; reserve 10,000 tokens
        sel1 = await pool.select_candidates([sec], estimated_tokens=10000)
        self.assertEqual(len(sel1.candidates), 3)
        first_slot = sel1.candidates[0]
        await pool.reserve_attempt(first_slot, 10000)

        # Second request with 8,000 tokens skips first_slot (10K+8K > 16K TPM) and picks next key
        sel2 = await pool.select_candidates([sec], estimated_tokens=8000)
        self.assertEqual(len(sel2.candidates), 2)
        self.assertNotIn(first_slot.slot_id, [s.slot_id for s in sel2.candidates])
        second_slot = sel2.candidates[0]

        # Put second_slot into 429 TPM cooldown; only remaining key-c should be ready for 8K
        err_kind, cd_sec, should_failover = await pool.record_failure(
            second_slot,
            status_code=429,
            body_text="TPM limit exceeded",
            headers={"Retry-After": "45"},
        )
        self.assertEqual(err_kind, "tpm_rate_limit")
        self.assertEqual(cd_sec, 45.0)
        self.assertTrue(should_failover)

        sel3 = await pool.select_candidates([sec], estimated_tokens=8000)
        self.assertEqual(len(sel3.candidates), 1)
        self.assertNotIn(second_slot.slot_id, [s.slot_id for s in sel3.candidates])

        # Reset cooldown brings second_slot back into rotation
        reset_n = await pool.reset_cooldowns(slot_id=second_slot.slot_id)
        self.assertEqual(reset_n, 1)
        sel4 = await pool.select_candidates([sec], estimated_tokens=8000)
        self.assertEqual(len(sel4.candidates), 2)

    async def test_all_keys_cooling_returns_wait_seconds(self):
        pool = KeyPoolManager()
        sec = SimpleNamespace(
            id=2,
            name="ai-studio-2",
            model="gemma-4-26b-a4b-it",
            api_key="key-1111\nkey-2222",
            is_active=True,
            priority=0,
            tpm_limit=16000,
            rpm_limit=0,
            cooldown_seconds=60,
        )
        sel = await pool.select_candidates([sec], estimated_tokens=1000)
        for slot in sel.candidates:
            await pool.record_failure(
                slot,
                status_code=429,
                body_text="Resource exhausted",
                headers={"Retry-After": "30"},
            )

        sel_after = await pool.select_candidates([sec], estimated_tokens=1000)
        self.assertEqual(sel_after.candidates, [])
        self.assertEqual(sel_after.exhausted_reason, "tpm_cooldown")
        self.assertGreater(sel_after.wait_seconds, 20.0)


class TestRoundRobin(unittest.IsolatedAsyncioTestCase):
    """Test round-robin atomic counter behavior."""

    async def test_round_robin_rotation(self):
        rr = RoundRobinState()
        n = 3
        results = [await rr.get_and_increment(n) for _ in range(6)]
        self.assertEqual(results, [0, 1, 2, 0, 1, 2])

    async def test_round_robin_concurrency(self):
        rr = RoundRobinState()
        n = 5

        async def worker():
            return await rr.get_and_increment(n)

        tasks = [worker() for _ in range(20)]
        results = await asyncio.gather(*tasks)
        for r in results:
            self.assertTrue(0 <= r < n)


class TestSchemas(unittest.TestCase):
    """Test Pydantic schemas validation."""

    def test_provider_section_create(self):
        sec = ProviderSectionCreate(
            name="openai-test",
            base_url="https://api.openai.com",
            api_key="sk-test1\nsk-test2",
            model="gpt-4o",
            priority=1,
            max_retries=2,
            timeout_seconds=45,
            tpm_limit=16000,
            cooldown_seconds=60,
        )
        self.assertEqual(sec.name, "openai-test")
        self.assertEqual(sec.tpm_limit, 16000)
        self.assertTrue(sec.is_active)

    def test_provider_section_update(self):
        update = ProviderSectionUpdate(
            is_active=False,
            priority=5,
            tpm_limit=15500,
        )
        data = update.model_dump(exclude_unset=True)
        self.assertEqual(data, {"is_active": False, "priority": 5, "tpm_limit": 15500})

    def test_stats_response_defaults(self):
        stats = StatsResponse()
        self.assertEqual(stats.total_requests, 0)
        self.assertEqual(stats.success_rate, 0.0)
        self.assertEqual(stats.per_section, [])


class TestTortoiseORMStats(unittest.IsolatedAsyncioTestCase):
    """Test stats aggregation, key pool admin endpoints, and health with Tortoise ORM."""

    async def test_stats_and_multi_key_admin(self):
        from tortoise import Tortoise
        from app.router_admin import (
            add_or_replace_section_keys,
            create_section,
            get_keys_status,
            get_stats,
            health_check,
        )
        from app.schemas import ProviderSectionKeysUpdate

        await Tortoise.init(
            db_url="sqlite://:memory:",
            modules={"models": ["app.models"]},
        )
        await Tortoise.generate_schemas()

        health = await health_check()
        self.assertEqual(health["status"], "healthy")

        created = await create_section(
            ProviderSectionCreate(
                name="gemma4-pool",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key="AIzaFriendOne, AIzaFriendTwo",
                model="gemma-4-26b-a4b-it",
                tpm_limit=15500,
                cooldown_seconds=60,
            )
        )
        self.assertEqual(created.key_count, 2)
        self.assertEqual(created.masked_keys, ["...dOne", "...dTwo"])

        updated = await add_or_replace_section_keys(
            created.id,
            ProviderSectionKeysUpdate(api_keys=["AIzaFriendThree", "AIzaFriendOne"]),
        )
        self.assertEqual(updated.key_count, 3)

        pool_status = await get_keys_status(section_id=created.id)
        self.assertEqual(pool_status.total_keys, 3)
        self.assertEqual(pool_status.ready_keys, 3)
        self.assertEqual(pool_status.cooling_keys, 0)

        stats = await get_stats()
        self.assertEqual(stats.total_requests, 0)

        await Tortoise.close_connections()

    async def test_handle_proxy_request_failover_and_cooldown(self):
        from unittest.mock import patch
        import httpx
        from tortoise import Tortoise
        from app.models import ProviderSection, ProxyLog
        from app.proxy_service import handle_proxy_request, key_pool

        await Tortoise.init(
            db_url="sqlite://:memory:",
            modules={"models": ["app.models"]},
        )
        await Tortoise.generate_schemas()
        await key_pool.reset_cooldowns()

        sec = await ProviderSection.create(
            name="gemma4-e2e",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="friend-key-1\nfriend-key-2",
            model="gemma-4-26b-a4b-it",
            tpm_limit=16000,
            cooldown_seconds=45,
            is_active=True,
        )

        called_keys = []

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json=None, headers=None):
                auth = (headers or {}).get("Authorization", "")
                key = auth.replace("Bearer ", "")
                called_keys.append(key)
                if key == "friend-key-1":
                    return httpx.Response(
                        429,
                        headers={"Retry-After": "35"},
                        json={"error": {"message": "TPM limit exceeded"}},
                    )
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-1",
                        "choices": [{"message": {"content": "{}"}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    },
                )

        with patch("app.proxy_service.httpx.AsyncClient", _FakeAsyncClient):
            resp = await handle_proxy_request(
                "/v1/chat/completions",
                {"model": "gemma-4-26b-a4b-it", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(called_keys, ["friend-key-1", "friend-key-2"])
            self.assertEqual(resp.headers.get("X-Proxy-Key-Hint"), "...ey-2")

            # Verify friend-key-1 is cooling down and next request goes directly to friend-key-2
            called_keys.clear()
            resp2 = await handle_proxy_request(
                "/v1/chat/completions",
                {"model": "gemma-4-26b-a4b-it", "messages": [{"role": "user", "content": "hi2"}]},
            )
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(called_keys, ["friend-key-2"])

        logs = await ProxyLog.filter(section_id=sec.id).order_by("id")
        self.assertEqual(len(logs), 3)
        self.assertFalse(logs[0].is_success)
        self.assertEqual(logs[0].key_hint, "...ey-1")
        self.assertTrue(logs[1].is_success)
        self.assertEqual(logs[1].key_hint, "...ey-2")

        await key_pool.reset_cooldowns()
        await Tortoise.close_connections()


if __name__ == "__main__":
    unittest.main()
