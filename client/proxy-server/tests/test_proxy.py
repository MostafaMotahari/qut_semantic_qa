import asyncio
from types import SimpleNamespace
import unittest

from app.key_pool import (
    KeyPoolManager,
    classify_upstream_error,
    estimate_request_tokens,
    mask_api_key,
    mask_proxy_url,
    parse_api_keys,
    parse_proxy_urls,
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

    def test_parse_and_mask_proxy_urls(self):
        raw = "http://user1:pass1@1.2.3.4:8080\nhttp://user2:pass2@5.6.7.8:3128\nhttp://user1:pass1@1.2.3.4:8080"
        parsed = parse_proxy_urls(raw)
        self.assertEqual(
            parsed,
            ["http://user1:pass1@1.2.3.4:8080", "http://user2:pass2@5.6.7.8:3128"],
        )
        self.assertEqual(mask_proxy_url(parsed[0]), "http://1.2.3.4:8080")
        self.assertEqual(mask_proxy_url(""), "direct")

    def test_rpm_free_tier_requests_not_misclassified_as_rpd(self):
        kind_rpm, cd_rpm, failover_rpm = classify_upstream_error(
            429,
            '{"error": {"message": "Quota exceeded for metric generate_content_free_tier_requests, quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}}',
        )
        self.assertEqual((kind_rpm, cd_rpm, failover_rpm), ("tpm_rate_limit", 60.0, True))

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

    async def test_proxy_sticky_exclusive_when_proxies_gte_keys_and_rotate_on_fail(self):
        pool = KeyPoolManager()
        sec = SimpleNamespace(
            id=10,
            name="ai-studio-proxies",
            model="gemma-4-26b-a4b-it",
            api_key="key-1111\nkey-2222",
            proxy_urls=(
                "http://u:p@10.0.0.1:8080\n"
                "http://u:p@10.0.0.2:8080\n"
                "http://u:p@10.0.0.3:8080"
            ),
            is_active=True,
            priority=0,
            tpm_limit=16000,
            rpm_limit=0,
            cooldown_seconds=60,
        )
        slots = pool.expand_section_slots([sec])
        k1, k2 = slots[0], slots[1]

        # Key 1 gets P1 and succeeds -> P1 becomes sticky exclusive to Key 1
        p1 = await pool.acquire_proxy_for_slot(k1)
        self.assertEqual(p1.proxy_url, "http://u:p@10.0.0.1:8080")
        await pool.record_success(
            k1, reserved_tokens=100, prompt_tokens=100, completion_tokens=10, proxy_slot=p1
        )

        # Key 2 gets P2 (completely unused), never steals P1
        p2 = await pool.acquire_proxy_for_slot(k2)
        self.assertEqual(p2.proxy_url, "http://u:p@10.0.0.2:8080")

        # Suppose P2 fails before succeeding -> rotates Key 2 to completely unused P3
        await pool.record_proxy_failure(k2, p2, cooldown_sec=120.0, error_msg="ConnectError")
        p2_retry = await pool.acquire_proxy_for_slot(k2)
        self.assertEqual(p2_retry.proxy_url, "http://u:p@10.0.0.3:8080")

        # Key 1 still keeps P1 on subsequent requests
        p1_again = await pool.acquire_proxy_for_slot(k1)
        self.assertEqual(p1_again.proxy_url, "http://u:p@10.0.0.1:8080")

    async def test_proxy_balanced_when_proxies_lt_keys(self):
        pool = KeyPoolManager()
        sec = SimpleNamespace(
            id=11,
            name="ai-studio-balanced",
            model="gemma-4-26b-a4b-it",
            api_key="k1\nk2\nk3\nk4",
            proxy_urls="http://u:p@10.0.1.1:8080\nhttp://u:p@10.0.1.2:8080",
            is_active=True,
            priority=0,
            tpm_limit=16000,
            rpm_limit=0,
            cooldown_seconds=60,
        )
        slots = pool.expand_section_slots([sec])
        assigned = []
        for s in slots:
            ps = await pool.acquire_proxy_for_slot(s)
            assigned.append(ps.proxy_url)
            await pool.record_success(
                s, reserved_tokens=50, prompt_tokens=50, completion_tokens=5, proxy_slot=ps
            )
        self.assertEqual(assigned.count("http://u:p@10.0.1.1:8080"), 2)
        self.assertEqual(assigned.count("http://u:p@10.0.1.2:8080"), 2)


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
        key_pool._states.clear()
        key_pool._rr_counter = 0
        await Tortoise.close_connections()

    async def test_handle_proxy_request_rotates_dead_http_proxy(self):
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
            name="gemma4-http-proxy",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="friend-key-only",
            proxy_urls="http://u:p@10.10.0.1:8080\nhttp://u:p@10.10.0.2:8080",
            model="gemma-4-26b-a4b-it",
            tpm_limit=16000,
            cooldown_seconds=60,
            is_active=True,
        )

        seen_proxies = []

        class _FakeProxyClient:
            def __init__(self, *args, proxy=None, **kwargs):
                self.proxy = proxy

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json=None, headers=None):
                seen_proxies.append(self.proxy)
                if self.proxy == "http://u:p@10.10.0.1:8080":
                    raise httpx.ProxyError("proxy tunnel failed")
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-proxy-ok",
                        "choices": [{"message": {"content": "{}"}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    },
                )

        with patch("app.proxy_service.httpx.AsyncClient", _FakeProxyClient):
            resp = await handle_proxy_request(
                "/v1/chat/completions",
                {"model": "gemma-4-26b-a4b-it", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(
                seen_proxies,
                ["http://u:p@10.10.0.1:8080", "http://u:p@10.10.0.2:8080"],
            )
            self.assertEqual(resp.headers.get("X-Proxy-Via"), "http://10.10.0.2:8080")

        logs = await ProxyLog.filter(section_id=sec.id).order_by("id")
        self.assertEqual(len(logs), 2)
        self.assertFalse(logs[0].is_success)
        self.assertEqual(logs[0].proxy_hint, "http://10.10.0.1:8080")
        self.assertTrue(logs[1].is_success)
        self.assertEqual(logs[1].proxy_hint, "http://10.10.0.2:8080")

        await key_pool.reset_cooldowns()
        key_pool._states.clear()
        key_pool._rr_counter = 0
        await Tortoise.close_connections()


class TestSystemOneProxyAdapter(unittest.IsolatedAsyncioTestCase):
    """Test `/v1/systemone` routing to Mizan, Gemini, OpenRouter (including Jev), and OpenJev."""

    def test_upstream_mode_detection(self):
        from app.systemone_adapter import detect_systemone_upstream_mode

        mizan_sec = SimpleNamespace(name="mizan-local", base_url="http://mizan-decider:8080", model="mizan-v3-3b")
        gemini_sec = SimpleNamespace(
            name="gemini-decider",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-2.5-flash",
        )
        openrouter_jev = SimpleNamespace(
            name="openrouter-jev",
            base_url="https://openrouter.ai/api/v1",
            model="jev/decider-v1",
        )
        openjev_sec = SimpleNamespace(
            name="openjev-web",
            base_url="https://jev-ai.net/api/openjev/decide",
            model="jev",
        )
        g_dec1 = SimpleNamespace(
            name="google-decision-1",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-decision-1",
        )
        self.assertEqual(detect_systemone_upstream_mode(mizan_sec), "native_systemone")
        self.assertEqual(detect_systemone_upstream_mode(gemini_sec), "chat_completions")
        self.assertEqual(detect_systemone_upstream_mode(openrouter_jev), "chat_completions")
        self.assertEqual(detect_systemone_upstream_mode(openjev_sec), "openjev")
        self.assertEqual(detect_systemone_upstream_mode(g_dec1), "gemini_decisions")

        from app.systemone_adapter import _build_decisions_url

        self.assertEqual(
            _build_decisions_url("https://generativelanguage.googleapis.com"),
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        )
        self.assertEqual(
            _build_decisions_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        )
        self.assertEqual(
            _build_decisions_url("https://generativelanguage.googleapis.com/v1"),
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        )

    async def test_handle_systemone_routes_to_gemini_or_openrouter_chat(self):
        import json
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
            name="openrouter-jev-decider",
            base_url="https://openrouter.ai/api/v1",
            api_key="or-key-1",
            model="openrouter/jev-decider",
            is_active=True,
        )

        captured = {}

        class _FakeChatClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json=None, headers=None):
                captured["url"] = url
                captured["body"] = json
                return httpx.Response(
                    200,
                    json={
                        "id": "or-123",
                        "choices": [
                            {
                                "message": {
                                    "content": '{"answers": {"relevance_decision": {"choice": "no", "confidence": 0.94, "reason": "استاد دیگری است"}}}'
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 110, "completion_tokens": 22},
                    },
                )

        sysone_req = {
            "model": "openrouter/jev-decider",
            "state": {"user_query": "فیروزی", "conversation": "کریمی"},
            "questions": {
                "relevance_decision": {
                    "type": "choice",
                    "instructions": "آیا مرتبط است؟",
                    "criteria": {"yes": "بله", "no": "خیر"},
                }
            },
        }

        with patch("app.proxy_service.httpx.AsyncClient", _FakeChatClient):
            resp = await handle_proxy_request("/v1/systemone", sysone_req)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(captured["url"], "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(captured["body"]["model"], "openrouter/jev-decider")

            data = json.loads(resp.body.decode("utf-8"))
            ans = data["answers"]["relevance_decision"]
            self.assertEqual(ans["choice"], "no")
            self.assertAlmostEqual(ans["probabilities"]["no"], 0.94, places=3)

        logs = await ProxyLog.filter(section_id=sec.id)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0].endpoint, "/v1/systemone")
        self.assertEqual(logs[0].tokens_prompt, 110)

        await key_pool.reset_cooldowns()
        key_pool._states.clear()
        key_pool._rr_counter = 0
        await Tortoise.close_connections()

    async def test_gemini_decision_1_via_systemone_and_decisions_api(self):
        import json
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
            name="google-gemini-decision-1",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="AIzaSyFakeKey1",
            model="gemini-decision-1",
            is_active=True,
        )

        captured_calls = []

        class _FakeDecisionsClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json=None, headers=None):
                captured_calls.append({"url": url, "body": json, "headers": dict(headers or {})})
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "same_entity": {
                                "noul": 0.96,
                                "confidence": 0.96,
                            },
                            "relevance": {
                                "choice": "yes",
                                "probabilities": {"yes": 0.94, "no": 0.06},
                                "confidence": 0.94,
                            },
                        },
                        "usage": {
                            "total_input_tokens": 58,
                            "initial_input_tokens": 58,
                            "total_output_tokens": 0,
                        },
                    },
                )

        sysone_req = {
            "model": "gemini-decision-1",
            "state": {"a": "خانم فرنام", "b": "دکتر فرنام"},
            "questions": {
                "same_entity": {
                    "type": "noul",
                    "instructions": "Do both entries refer to the exact same person?",
                },
                "relevance": {
                    "type": "choice",
                    "instructions": "Should these entities be merged?",
                    "criteria": {"yes": "Merge", "no": "Separate"},
                },
            },
        }

        native_req = {
            "model": "gemini-decision-1",
            "input": "Entity A: خانم فرنام | Entity B: دکتر فرنام",
            "questions": sysone_req["questions"],
        }

        with patch("app.proxy_service.httpx.AsyncClient", _FakeDecisionsClient):
            resp_sys = await handle_proxy_request("/v1/systemone", sysone_req)
            self.assertEqual(resp_sys.status_code, 200)
            self.assertEqual(
                captured_calls[0]["url"],
                "https://generativelanguage.googleapis.com/v1beta/decisions",
            )
            self.assertEqual(captured_calls[0]["headers"].get("x-goog-api-key"), "AIzaSyFakeKey1")
            self.assertNotIn("Authorization", captured_calls[0]["headers"])
            self.assertIn("input", captured_calls[0]["body"])
            self.assertNotIn("state", captured_calls[0]["body"])

            data_sys = json.loads(resp_sys.body.decode("utf-8"))
            self.assertAlmostEqual(data_sys["answers"]["same_entity"]["noul"], 0.96)
            self.assertEqual(data_sys["answers"]["same_entity"]["choice"], "yes")
            self.assertEqual(data_sys["answers"]["relevance"]["choice"], "yes")

            resp_nat = await handle_proxy_request("/v1beta/decisions", native_req)
            self.assertEqual(resp_nat.status_code, 200)
            self.assertEqual(captured_calls[1]["body"]["input"], native_req["input"])

        logs = await ProxyLog.filter(section_id=sec.id).order_by("id")
        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[0].tokens_prompt, 58)
        self.assertEqual(logs[0].tokens_completion, 0)
        self.assertEqual(logs[1].endpoint, "/v1beta/decisions")

        await key_pool.reset_cooldowns()
        key_pool._states.clear()
        key_pool._rr_counter = 0
        await Tortoise.close_connections()


if __name__ == "__main__":
    unittest.main()
