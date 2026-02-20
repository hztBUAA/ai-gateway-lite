#!/usr/bin/env python3
"""Tests for AI Gateway Lite — uses only stdlib unittest."""

import copy
import hashlib
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

# Add parent dir to path so we can import gateway
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gateway


# ---------------------------------------------------------------------------
# Unit Tests — Config
# ---------------------------------------------------------------------------
class TestConfigLoader(unittest.TestCase):
    """Test configuration loading and merging."""

    def test_default_config_structure(self):
        config = copy.deepcopy(gateway.DEFAULT_CONFIG)
        self.assertIn("server", config)
        self.assertIn("auth", config)
        self.assertIn("providers", config)
        self.assertIn("cache", config)
        self.assertIn("rate_limit", config)
        self.assertIn("retry", config)
        self.assertEqual(config["server"]["port"], 8080)

    def test_deep_merge(self):
        base = {"a": {"b": 1, "c": 2}, "d": 3}
        override = {"a": {"b": 10, "e": 5}, "f": 6}
        result = gateway._deep_merge(base, override)
        self.assertEqual(result["a"]["b"], 10)
        self.assertEqual(result["a"]["c"], 2)
        self.assertEqual(result["a"]["e"], 5)
        self.assertEqual(result["d"], 3)
        self.assertEqual(result["f"], 6)

    def test_deep_merge_does_not_mutate_base(self):
        base = {"a": {"b": 1}}
        override = {"a": {"b": 2}}
        gateway._deep_merge(base, override)
        self.assertEqual(base["a"]["b"], 1)

    def test_env_override_port(self):
        config = copy.deepcopy(gateway.DEFAULT_CONFIG)
        os.environ["GATEWAY_PORT"] = "9999"
        try:
            result = gateway._apply_env_overrides(config)
            self.assertEqual(result["server"]["port"], 9999)
        finally:
            del os.environ["GATEWAY_PORT"]

    def test_env_override_bool(self):
        config = copy.deepcopy(gateway.DEFAULT_CONFIG)
        os.environ["GATEWAY_AUTH_ENABLED"] = "true"
        try:
            result = gateway._apply_env_overrides(config)
            self.assertTrue(result["auth"]["enabled"])
        finally:
            del os.environ["GATEWAY_AUTH_ENABLED"]

    def test_env_override_csv_keys(self):
        config = copy.deepcopy(gateway.DEFAULT_CONFIG)
        os.environ["GATEWAY_AUTH_KEYS"] = "key1,key2,key3"
        try:
            result = gateway._apply_env_overrides(config)
            self.assertEqual(result["auth"]["keys"], ["key1", "key2", "key3"])
        finally:
            del os.environ["GATEWAY_AUTH_KEYS"]

    def test_load_config_nonexistent_file(self):
        config = gateway.load_config("/nonexistent/path/config.yaml")
        # Should return defaults without error
        self.assertEqual(config["server"]["port"], 8080)


# ---------------------------------------------------------------------------
# Unit Tests — LRU Cache
# ---------------------------------------------------------------------------
class TestLRUCache(unittest.TestCase):
    """Test LRU cache with TTL."""

    def test_put_and_get(self):
        cache = gateway.LRUCache(max_size=10, ttl=60)
        cache.put("key1", "value1")
        self.assertEqual(cache.get("key1"), "value1")

    def test_miss(self):
        cache = gateway.LRUCache(max_size=10, ttl=60)
        self.assertIsNone(cache.get("nonexistent"))

    def test_eviction(self):
        cache = gateway.LRUCache(max_size=3, ttl=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        cache.put("d", 4)  # Should evict "a"
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), 2)
        self.assertEqual(cache.get("d"), 4)

    def test_ttl_expiry(self):
        cache = gateway.LRUCache(max_size=10, ttl=0.1)
        cache.put("key1", "value1")
        time.sleep(0.15)
        self.assertIsNone(cache.get("key1"))

    def test_lru_ordering(self):
        cache = gateway.LRUCache(max_size=3, ttl=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        cache.get("a")  # Access "a" to make it most recent
        cache.put("d", 4)  # Should evict "b" (least recently used)
        self.assertEqual(cache.get("a"), 1)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("c"), 3)

    def test_stats(self):
        cache = gateway.LRUCache(max_size=10, ttl=60)
        cache.put("a", 1)
        cache.get("a")  # hit
        cache.get("b")  # miss
        stats = cache.stats
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)
        self.assertEqual(stats["size"], 1)
        self.assertAlmostEqual(stats["hit_rate"], 0.5, places=2)


# ---------------------------------------------------------------------------
# Unit Tests — Rate Limiter
# ---------------------------------------------------------------------------
class TestRateLimiter(unittest.TestCase):
    """Test token-bucket rate limiter."""

    def test_allow_under_limit(self):
        rl = gateway.RateLimiter(rpm=10)
        for _ in range(10):
            self.assertTrue(rl.allow("user1"))

    def test_deny_over_limit(self):
        rl = gateway.RateLimiter(rpm=5)
        for _ in range(5):
            rl.allow("user1")
        self.assertFalse(rl.allow("user1"))

    def test_separate_keys(self):
        rl = gateway.RateLimiter(rpm=2)
        self.assertTrue(rl.allow("user1"))
        self.assertTrue(rl.allow("user1"))
        self.assertFalse(rl.allow("user1"))
        # user2 should be unaffected
        self.assertTrue(rl.allow("user2"))

    def test_remaining(self):
        rl = gateway.RateLimiter(rpm=10)
        self.assertEqual(rl.remaining("user1"), 10)
        rl.allow("user1")
        rl.allow("user1")
        self.assertEqual(rl.remaining("user1"), 8)


# ---------------------------------------------------------------------------
# Unit Tests — Usage Tracker
# ---------------------------------------------------------------------------
class TestUsageTracker(unittest.TestCase):
    """Test usage tracking."""

    def test_record_and_stats(self):
        tracker = gateway.UsageTracker()
        tracker.record(
            api_key="key1",
            model="gpt-4o",
            provider="openai",
            input_tokens=100,
            output_tokens=50,
            latency_ms=200.0,
        )
        stats = tracker.get_stats()
        self.assertEqual(stats["global"]["total_requests"], 1)
        self.assertEqual(stats["global"]["total_input_tokens"], 100)
        self.assertEqual(stats["global"]["total_output_tokens"], 50)
        self.assertIn("key1", stats["by_api_key"])
        self.assertIn("gpt-4o", stats["by_model"])
        self.assertIn("openai", stats["by_provider"])

    def test_cost_calculation(self):
        tracker = gateway.UsageTracker()
        tracker.record(
            api_key="key1",
            model="gpt-4o",
            provider="openai",
            input_tokens=1000,
            output_tokens=1000,
            latency_ms=200.0,
        )
        stats = tracker.get_stats()
        # gpt-4o: input=0.0025/1k, output=0.01/1k => 0.0025 + 0.01 = 0.0125
        self.assertAlmostEqual(stats["global"]["total_cost_usd"], 0.0125, places=4)

    def test_error_tracking(self):
        tracker = gateway.UsageTracker()
        tracker.record(
            api_key="key1",
            model="gpt-4o",
            provider="openai",
            input_tokens=0,
            output_tokens=0,
            latency_ms=100.0,
            error=True,
        )
        stats = tracker.get_stats()
        self.assertEqual(stats["global"]["errors"], 1)


# ---------------------------------------------------------------------------
# Unit Tests — Provider Adapters
# ---------------------------------------------------------------------------
class TestOpenAIAdapter(unittest.TestCase):
    """Test OpenAI adapter request/response transformation."""

    def setUp(self):
        self.adapter = gateway.OpenAIAdapter({
            "name": "test-openai",
            "base_url": "https://api.openai.com",
            "api_key": "sk-test",
            "models": ["gpt-4o"],
        })

    def test_transform_request(self):
        request = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        url, headers, body = self.adapter.transform_request(request, "gpt-4o")
        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")
        self.assertIn("Authorization", headers)
        self.assertEqual(headers["Authorization"], "Bearer sk-test")
        parsed = json.loads(body)
        self.assertEqual(parsed["model"], "gpt-4o")

    def test_response_passthrough(self):
        resp = b'{"choices": [{"message": {"content": "Hi"}}]}'
        result = self.adapter.transform_response(200, {}, resp)
        self.assertEqual(result, resp)


class TestAnthropicAdapter(unittest.TestCase):
    """Test Anthropic adapter request/response transformation."""

    def setUp(self):
        self.adapter = gateway.AnthropicAdapter({
            "name": "test-anthropic",
            "base_url": "https://api.anthropic.com",
            "api_key": "sk-ant-test",
            "models": ["claude-3-sonnet"],
            "extra": {"anthropic_version": "2023-06-01"},
        })

    def test_transform_request_basic(self):
        request = {
            "model": "claude-3-sonnet",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 100,
        }
        url, headers, body = self.adapter.transform_request(request, "claude-3-sonnet")
        self.assertEqual(url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(headers["x-api-key"], "sk-ant-test")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        parsed = json.loads(body)
        self.assertEqual(parsed["model"], "claude-3-sonnet")
        self.assertEqual(parsed["max_tokens"], 100)

    def test_system_message_extraction(self):
        request = {
            "model": "claude-3-sonnet",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ],
        }
        _, _, body = self.adapter.transform_request(request, "claude-3-sonnet")
        parsed = json.loads(body)
        self.assertEqual(parsed["system"], "You are helpful.")
        self.assertEqual(len(parsed["messages"]), 1)
        self.assertEqual(parsed["messages"][0]["role"], "user")

    def test_transform_response(self):
        anthropic_resp = json.dumps({
            "id": "msg_123",
            "type": "message",
            "content": [{"type": "text", "text": "Hello there!"}],
            "model": "claude-3-sonnet",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }).encode()

        result = self.adapter.transform_response(200, {}, anthropic_resp)
        parsed = json.loads(result)
        self.assertEqual(parsed["object"], "chat.completion")
        self.assertEqual(parsed["choices"][0]["message"]["content"], "Hello there!")
        self.assertEqual(parsed["choices"][0]["finish_reason"], "stop")
        self.assertEqual(parsed["usage"]["prompt_tokens"], 10)
        self.assertEqual(parsed["usage"]["completion_tokens"], 5)

    def test_transform_error_response(self):
        error_resp = json.dumps({
            "error": {"message": "Invalid API key", "type": "authentication_error"}
        }).encode()
        result = self.adapter.transform_response(401, {}, error_resp)
        parsed = json.loads(result)
        self.assertIn("error", parsed)
        self.assertEqual(parsed["error"]["code"], 401)


class TestAzureAdapter(unittest.TestCase):
    """Test Azure OpenAI adapter."""

    def setUp(self):
        self.adapter = gateway.AzureAdapter({
            "name": "test-azure",
            "base_url": "https://myresource.openai.azure.com",
            "api_key": "azure-key",
            "models": ["gpt-4o"],
            "extra": {
                "api_version": "2024-02-01",
                "deployments": {"gpt-4o": "my-gpt4o-deploy"},
            },
        })

    def test_transform_request(self):
        request = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        url, headers, body = self.adapter.transform_request(request, "gpt-4o")
        self.assertIn("my-gpt4o-deploy", url)
        self.assertIn("api-version=2024-02-01", url)
        self.assertEqual(headers["api-key"], "azure-key")
        parsed = json.loads(body)
        self.assertNotIn("model", parsed)  # Azure uses deployment in URL


class TestGoogleAdapter(unittest.TestCase):
    """Test Google Gemini adapter."""

    def setUp(self):
        self.adapter = gateway.GoogleAdapter({
            "name": "test-google",
            "base_url": "https://generativelanguage.googleapis.com",
            "api_key": "google-key",
            "models": ["gemini-1.5-pro"],
        })

    def test_transform_request(self):
        request = {
            "model": "gemini-1.5-pro",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
            ],
            "temperature": 0.7,
            "max_tokens": 100,
        }
        url, headers, body = self.adapter.transform_request(request, "gemini-1.5-pro")
        self.assertIn("gemini-1.5-pro:generateContent", url)
        self.assertIn("key=google-key", url)
        parsed = json.loads(body)
        self.assertIn("contents", parsed)
        self.assertIn("systemInstruction", parsed)
        self.assertEqual(parsed["generationConfig"]["temperature"], 0.7)
        self.assertEqual(parsed["generationConfig"]["maxOutputTokens"], 100)

    def test_transform_response(self):
        gemini_resp = json.dumps({
            "candidates": [{
                "content": {
                    "parts": [{"text": "Hello!"}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
            },
        }).encode()

        result = self.adapter.transform_response(200, {}, gemini_resp)
        parsed = json.loads(result)
        self.assertEqual(parsed["object"], "chat.completion")
        self.assertEqual(parsed["choices"][0]["message"]["content"], "Hello!")
        self.assertEqual(parsed["usage"]["prompt_tokens"], 10)


# ---------------------------------------------------------------------------
# Unit Tests — Provider Router
# ---------------------------------------------------------------------------
class TestProviderRouter(unittest.TestCase):
    """Test load balancing and routing."""

    def _make_providers(self, count=3):
        providers = []
        for i in range(count):
            p = gateway.OpenAIAdapter({
                "name": f"provider-{i}",
                "base_url": f"https://api{i}.example.com",
                "api_key": f"key-{i}",
                "models": ["gpt-4o"],
                "weight": i + 1,
            })
            providers.append(p)
        return providers

    def test_round_robin(self):
        providers = self._make_providers(3)
        router = gateway.ProviderRouter(providers, gateway.LBStrategy.ROUND_ROBIN)
        # First call should start with provider at index 0
        result1 = router.get_providers_for_model("gpt-4o")
        result2 = router.get_providers_for_model("gpt-4o")
        # Names should differ (round-robin rotation)
        self.assertEqual(result1[0].name, "provider-0")
        self.assertEqual(result2[0].name, "provider-1")

    def test_least_latency(self):
        providers = self._make_providers(3)
        # Set different latencies
        providers[0]._avg_latency = 100.0
        providers[1]._avg_latency = 50.0
        providers[2]._avg_latency = 200.0
        router = gateway.ProviderRouter(providers, gateway.LBStrategy.LEAST_LATENCY)
        result = router.get_providers_for_model("gpt-4o")
        self.assertEqual(result[0].name, "provider-1")  # Lowest latency

    def test_no_provider_for_model(self):
        providers = self._make_providers(1)
        router = gateway.ProviderRouter(providers, gateway.LBStrategy.ROUND_ROBIN)
        result = router.get_providers_for_model("nonexistent-model")
        self.assertEqual(len(result), 0)

    def test_available_models(self):
        providers = self._make_providers(2)
        providers[1].models = ["gpt-4o", "gpt-4o-mini"]
        router = gateway.ProviderRouter(providers, gateway.LBStrategy.ROUND_ROBIN)
        models = router.available_models()
        self.assertIn("gpt-4o", models)
        self.assertIn("gpt-4o-mini", models)

    def test_wildcard_fallback(self):
        wildcard = gateway.OpenAIAdapter({
            "name": "catch-all",
            "base_url": "https://api.example.com",
            "api_key": "key",
            "models": ["*"],
        })
        router = gateway.ProviderRouter([wildcard], gateway.LBStrategy.ROUND_ROBIN)
        result = router.get_providers_for_model("any-model-at-all")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].name, "catch-all")


# ---------------------------------------------------------------------------
# Unit Tests — Gateway Core
# ---------------------------------------------------------------------------
class TestGatewayCore(unittest.TestCase):
    """Test gateway core logic."""

    def _make_gateway(self, **overrides):
        config = copy.deepcopy(gateway.DEFAULT_CONFIG)
        config = gateway._deep_merge(config, overrides)
        return gateway.Gateway(config)

    def test_auth_disabled(self):
        gw = self._make_gateway()
        self.assertTrue(gw.authenticate(None))
        self.assertTrue(gw.authenticate("anything"))

    def test_auth_enabled(self):
        gw = self._make_gateway(auth={"enabled": True, "keys": ["valid-key"]})
        self.assertTrue(gw.authenticate("valid-key"))
        self.assertTrue(gw.authenticate("Bearer valid-key"))
        self.assertFalse(gw.authenticate("invalid-key"))
        self.assertFalse(gw.authenticate(None))

    def test_rate_limit_disabled(self):
        gw = self._make_gateway()
        self.assertTrue(gw.check_rate_limit("any-key"))

    def test_rate_limit_enabled(self):
        gw = self._make_gateway(
            rate_limit={"enabled": True, "requests_per_minute": 3}
        )
        self.assertTrue(gw.check_rate_limit("user1"))
        self.assertTrue(gw.check_rate_limit("user1"))
        self.assertTrue(gw.check_rate_limit("user1"))
        self.assertFalse(gw.check_rate_limit("user1"))

    def test_handle_models_empty(self):
        gw = self._make_gateway()
        status, headers, body = gw.handle_models()
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["object"], "list")
        self.assertEqual(len(data["data"]), 0)

    def test_handle_models_with_providers(self):
        gw = self._make_gateway(
            providers=[
                {
                    "name": "test",
                    "type": "openai",
                    "base_url": "https://api.openai.com",
                    "api_key": "sk-test",
                    "models": ["gpt-4o", "gpt-4o-mini"],
                }
            ]
        )
        status, headers, body = gw.handle_models()
        self.assertEqual(status, 200)
        data = json.loads(body)
        model_ids = [m["id"] for m in data["data"]]
        self.assertIn("gpt-4o", model_ids)
        self.assertIn("gpt-4o-mini", model_ids)

    def test_handle_health(self):
        gw = self._make_gateway()
        status, headers, body = gw.handle_health()
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["version"], gateway.__version__)

    def test_handle_admin_stats(self):
        gw = self._make_gateway()
        status, headers, body = gw.handle_admin_stats()
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertIn("uptime_seconds", data)
        self.assertIn("global", data)
        self.assertIn("providers", data)
        self.assertEqual(data["version"], gateway.__version__)

    def test_chat_completion_no_model(self):
        gw = self._make_gateway()
        status, headers, body = gw.handle_chat_completion(
            {"messages": [{"role": "user", "content": "Hi"}]}, None
        )
        self.assertEqual(status, 400)
        data = json.loads(body)
        self.assertIn("model field is required", data["error"]["message"])

    def test_chat_completion_no_provider(self):
        gw = self._make_gateway()
        status, headers, body = gw.handle_chat_completion(
            {"model": "nonexistent", "messages": [{"role": "user", "content": "Hi"}]},
            None,
        )
        self.assertEqual(status, 404)
        data = json.loads(body)
        self.assertIn("No provider configured", data["error"]["message"])

    def test_cache_key_deterministic(self):
        gw = self._make_gateway(cache={"enabled": True})
        req = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        key1 = gw._cache_key(req)
        key2 = gw._cache_key(req)
        self.assertEqual(key1, key2)
        self.assertTrue(len(key1) > 0)

    def test_cache_key_empty_for_stream(self):
        gw = self._make_gateway(cache={"enabled": True})
        req = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        }
        key = gw._cache_key(req)
        self.assertEqual(key, "")


# ---------------------------------------------------------------------------
# Integration Tests — HTTP Server
# ---------------------------------------------------------------------------
class TestHTTPServer(unittest.TestCase):
    """Integration tests with the actual HTTP server."""

    @classmethod
    def setUpClass(cls):
        config = copy.deepcopy(gateway.DEFAULT_CONFIG)
        config["server"]["port"] = 0  # Let OS pick a free port
        config["auth"]["enabled"] = True
        config["auth"]["keys"] = ["test-key-123"]
        config["providers"] = [
            {
                "name": "test-provider",
                "type": "openai",
                "base_url": "https://api.openai.com",
                "api_key": "sk-fake",
                "models": ["gpt-4o"],
            }
        ]
        cls.gw = gateway.Gateway(config)
        cls.server = gateway.ThreadedHTTPServer(
            ("127.0.0.1", 0), gateway.GatewayHandler, cls.gw
        )
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.2)  # Give server time to start

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _get(self, path, headers=None):
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, headers=headers or {})
        try:
            resp = urllib.request.urlopen(req, timeout=5)
            return resp.getcode(), json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health_endpoint(self):
        status, data = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ok")

    def test_root_returns_health(self):
        status, data = self._get("/")
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ok")

    def test_models_requires_auth(self):
        status, data = self._get("/v1/models")
        self.assertEqual(status, 401)

    def test_models_with_auth(self):
        status, data = self._get(
            "/v1/models",
            headers={"Authorization": "Bearer test-key-123"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["object"], "list")
        model_ids = [m["id"] for m in data["data"]]
        self.assertIn("gpt-4o", model_ids)

    def test_admin_stats(self):
        status, data = self._get("/admin/stats")
        self.assertEqual(status, 200)
        self.assertIn("global", data)
        self.assertIn("providers", data)

    def test_404(self):
        status, data = self._get("/nonexistent")
        self.assertEqual(status, 404)

    def test_chat_completion_no_auth(self):
        url = f"{self.base_url}/v1/chat/completions"
        body = json.dumps({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hi"}],
        }).encode()
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=5)
            self.fail("Should have returned 401")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 401)

    def test_options_cors(self):
        url = f"{self.base_url}/v1/chat/completions"
        req = urllib.request.Request(url, method="OPTIONS")
        resp = urllib.request.urlopen(req, timeout=5)
        self.assertEqual(resp.getcode(), 204)
        self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")


# ---------------------------------------------------------------------------
# Unit Tests — Anthropic stop reason mapping
# ---------------------------------------------------------------------------
class TestHelpers(unittest.TestCase):
    def test_anthropic_stop_to_openai(self):
        self.assertEqual(gateway._anthropic_stop_to_openai("end_turn"), "stop")
        self.assertEqual(gateway._anthropic_stop_to_openai("max_tokens"), "length")
        self.assertEqual(gateway._anthropic_stop_to_openai("stop_sequence"), "stop")
        self.assertEqual(gateway._anthropic_stop_to_openai("unknown"), "stop")


# ---------------------------------------------------------------------------
# Unit Tests — Provider latency tracking
# ---------------------------------------------------------------------------
class TestProviderMetrics(unittest.TestCase):
    def test_latency_tracking(self):
        adapter = gateway.OpenAIAdapter({
            "name": "test",
            "base_url": "https://api.openai.com",
            "api_key": "key",
            "models": ["gpt-4o"],
        })
        adapter.update_latency(100.0)
        adapter.update_latency(200.0)
        # EMA: 0.3*200 + 0.7*prev
        self.assertGreater(adapter.avg_latency, 0)

    def test_error_rate(self):
        adapter = gateway.OpenAIAdapter({
            "name": "test",
            "base_url": "https://api.openai.com",
            "api_key": "key",
            "models": ["gpt-4o"],
        })
        adapter.update_latency(100.0, error=False)
        adapter.update_latency(100.0, error=True)
        self.assertAlmostEqual(adapter.error_rate, 0.5, places=2)

    def test_initial_error_rate(self):
        adapter = gateway.OpenAIAdapter({
            "name": "test",
            "base_url": "https://api.openai.com",
            "api_key": "key",
            "models": ["gpt-4o"],
        })
        self.assertEqual(adapter.error_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
