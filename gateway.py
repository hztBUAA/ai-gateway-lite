#!/usr/bin/env python3
"""
AI Gateway Lite - Single-file, zero-dependency AI API gateway.

Route requests to multiple LLM providers with load balancing, failover,
usage tracking, rate limiting, and response caching.

Usage:
    python gateway.py                          # Uses config.yaml or config.json
    python gateway.py --config myconfig.json   # Explicit config
    python gateway.py --port 8000              # Override port
    GATEWAY_PORT=8000 python gateway.py        # Env var config

Requires: Python 3.10+ (stdlib only, zero pip install)
Optional: pyyaml for YAML config support

License: MIT
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import copy
import hashlib
import http.server
import io
import json
import logging
import os
import re
import socket
import ssl
import sys
import textwrap
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

__version__ = "1.0.0"
__banner__ = rf"""
    _    ___    ____       _                            _     _ _
   / \  |_ _|  / ___| __ _| |_ _____      ____ _ _   _| |   (_) |_ ___
  / _ \  | |  | |  _ / _` | __/ _ \ \ /\ / / _` | | | | |   | | __/ _ \
 / ___ \ | |  | |_| | (_| | ||  __/\ V  V / (_| | |_| | |___| | ||  __/
/_/   \_\___|  \____|\__,_|\__\___| \_/\_/ \__,_|\__, |_____|_|\__\___|
                                                  |___/  v{__version__}
"""

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger("gateway")


# ---------------------------------------------------------------------------
# Enums & Constants
# ---------------------------------------------------------------------------
class LBStrategy(str, Enum):
    ROUND_ROBIN = "round-robin"
    WEIGHTED = "weighted"
    LEAST_LATENCY = "least-latency"


class ProviderType(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    DEEPSEEK = "deepseek"
    OLLAMA = "ollama"
    AZURE = "azure"
    GOOGLE = "google"


DEFAULT_CONFIG = {
    "server": {
        "host": "0.0.0.0",
        "port": 8080,
        "workers": 4,
    },
    "auth": {
        "enabled": False,
        "keys": [],
    },
    "rate_limit": {
        "enabled": False,
        "requests_per_minute": 60,
    },
    "cache": {
        "enabled": False,
        "max_size": 256,
        "ttl_seconds": 300,
    },
    "retry": {
        "max_retries": 2,
        "base_delay": 0.5,
        "max_delay": 10.0,
    },
    "load_balancing": {
        "strategy": "round-robin",
    },
    "providers": [],
    "models": {},
    "logging": {
        "level": "INFO",
        "log_requests": True,
        "log_responses": False,
    },
}

# Rough cost per 1K tokens (USD) for common models — used for usage stats
MODEL_COSTS: dict[str, tuple[float, float]] = {
    # (input_cost_per_1k, output_cost_per_1k)
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4-turbo": (0.01, 0.03),
    "gpt-3.5-turbo": (0.0005, 0.0015),
    "claude-3-opus": (0.015, 0.075),
    "claude-3-sonnet": (0.003, 0.015),
    "claude-3-haiku": (0.00025, 0.00125),
    "claude-3.5-sonnet": (0.003, 0.015),
    "deepseek-chat": (0.00014, 0.00028),
    "deepseek-coder": (0.00014, 0.00028),
}


# ---------------------------------------------------------------------------
# Configuration Loader
# ---------------------------------------------------------------------------
def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _apply_env_overrides(config: dict) -> dict:
    """Override config values with GATEWAY_* environment variables."""
    env_map = {
        "GATEWAY_HOST": ("server", "host"),
        "GATEWAY_PORT": ("server", "port"),
        "GATEWAY_WORKERS": ("server", "workers"),
        "GATEWAY_AUTH_ENABLED": ("auth", "enabled"),
        "GATEWAY_AUTH_KEYS": ("auth", "keys"),
        "GATEWAY_RATE_LIMIT_ENABLED": ("rate_limit", "enabled"),
        "GATEWAY_RATE_LIMIT_RPM": ("rate_limit", "requests_per_minute"),
        "GATEWAY_CACHE_ENABLED": ("cache", "enabled"),
        "GATEWAY_CACHE_MAX_SIZE": ("cache", "max_size"),
        "GATEWAY_CACHE_TTL": ("cache", "ttl_seconds"),
        "GATEWAY_LOG_LEVEL": ("logging", "level"),
    }
    for env_var, path in env_map.items():
        value = os.environ.get(env_var)
        if value is None:
            continue
        # Type coerce
        obj = config
        for part in path[:-1]:
            obj = obj.setdefault(part, {})
        key = path[-1]
        existing = obj.get(key)
        if isinstance(existing, bool):
            obj[key] = value.lower() in ("true", "1", "yes")
        elif isinstance(existing, int):
            obj[key] = int(value)
        elif isinstance(existing, list):
            obj[key] = [v.strip() for v in value.split(",") if v.strip()]
        else:
            obj[key] = value
    return config


def load_config(path: Optional[str] = None) -> dict:
    """Load configuration from file and environment overrides."""
    config = copy.deepcopy(DEFAULT_CONFIG)

    if path is None:
        # Auto-detect config file
        for candidate in ("config.yaml", "config.yml", "config.json"):
            if os.path.isfile(candidate):
                path = candidate
                break

    if path and os.path.isfile(path):
        logger.info("Loading config from %s", path)
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read()
        if path.endswith((".yaml", ".yml")):
            try:
                import yaml  # type: ignore
                user_config = yaml.safe_load(raw) or {}
            except ImportError:
                logger.warning(
                    "pyyaml not installed — falling back to JSON parsing. "
                    "Install pyyaml or use config.json instead."
                )
                user_config = json.loads(raw)
        else:
            user_config = json.loads(raw)
        config = _deep_merge(config, user_config)
    elif path:
        logger.warning("Config file %s not found, using defaults + env vars", path)

    config = _apply_env_overrides(config)
    return config


# ---------------------------------------------------------------------------
# LRU Cache
# ---------------------------------------------------------------------------
class LRUCache:
    """Thread-safe LRU cache with TTL support."""

    def __init__(self, max_size: int = 256, ttl: float = 300.0):
        self._max_size = max_size
        self._ttl = ttl
        self._cache: collections.OrderedDict[str, tuple[float, Any]] = (
            collections.OrderedDict()
        )
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key in self._cache:
                ts, value = self._cache[key]
                if time.time() - ts < self._ttl:
                    self._cache.move_to_end(key)
                    self._hits += 1
                    return value
                else:
                    del self._cache[key]
            self._misses += 1
            return None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = (time.time(), value)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    @property
    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._cache),
                "max_size": self._max_size,
                "ttl_seconds": self._ttl,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": (
                    round(self._hits / (self._hits + self._misses), 4)
                    if (self._hits + self._misses) > 0
                    else 0.0
                ),
            }


# ---------------------------------------------------------------------------
# Rate Limiter (token-bucket per key)
# ---------------------------------------------------------------------------
class RateLimiter:
    """Simple per-key token-bucket rate limiter."""

    def __init__(self, rpm: int = 60):
        self._rpm = rpm
        self._buckets: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.time()
        window = 60.0
        with self._lock:
            timestamps = self._buckets.setdefault(key, [])
            # Prune old entries
            timestamps[:] = [t for t in timestamps if now - t < window]
            if len(timestamps) >= self._rpm:
                return False
            timestamps.append(now)
            return True

    def remaining(self, key: str) -> int:
        now = time.time()
        with self._lock:
            timestamps = self._buckets.get(key, [])
            active = [t for t in timestamps if now - t < 60.0]
            return max(0, self._rpm - len(active))


# ---------------------------------------------------------------------------
# Usage Tracker
# ---------------------------------------------------------------------------
@dataclass
class UsageRecord:
    total_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    errors: int = 0
    last_request_time: float = 0.0
    latencies: list[float] = field(default_factory=list)

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        latency: float,
        error: bool = False,
    ) -> None:
        self.total_requests += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost_usd += cost
        self.last_request_time = time.time()
        # Keep last 100 latencies for percentile computation
        self.latencies.append(latency)
        if len(self.latencies) > 100:
            self.latencies.pop(0)
        if error:
            self.errors += 1

    def to_dict(self) -> dict:
        avg_latency = (
            round(sum(self.latencies) / len(self.latencies), 3)
            if self.latencies
            else 0.0
        )
        p99_latency = (
            round(sorted(self.latencies)[int(len(self.latencies) * 0.99)], 3)
            if self.latencies
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "errors": self.errors,
            "avg_latency_ms": avg_latency,
            "p99_latency_ms": p99_latency,
        }


class UsageTracker:
    """Thread-safe usage tracker keyed by (api_key, model)."""

    def __init__(self) -> None:
        self._by_key: dict[str, UsageRecord] = {}
        self._by_model: dict[str, UsageRecord] = {}
        self._by_provider: dict[str, UsageRecord] = {}
        self._global = UsageRecord()
        self._lock = threading.Lock()
        self._start_time = time.time()

    def record(
        self,
        api_key: str,
        model: str,
        provider: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        error: bool = False,
    ) -> None:
        # Estimate cost
        cost_rates = MODEL_COSTS.get(model, (0.0, 0.0))
        cost = (input_tokens / 1000) * cost_rates[0] + (
            output_tokens / 1000
        ) * cost_rates[1]
        with self._lock:
            for store, k in [
                (self._by_key, api_key or "anonymous"),
                (self._by_model, model),
                (self._by_provider, provider),
            ]:
                if k not in store:
                    store[k] = UsageRecord()
                store[k].add(input_tokens, output_tokens, cost, latency_ms, error)
            self._global.add(input_tokens, output_tokens, cost, latency_ms, error)

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "uptime_seconds": round(time.time() - self._start_time, 1),
                "global": self._global.to_dict(),
                "by_api_key": {k: v.to_dict() for k, v in self._by_key.items()},
                "by_model": {k: v.to_dict() for k, v in self._by_model.items()},
                "by_provider": {
                    k: v.to_dict() for k, v in self._by_provider.items()
                },
            }


# ---------------------------------------------------------------------------
# Provider Adapters
# ---------------------------------------------------------------------------
class ProviderAdapter:
    """Base class for provider adapters.

    Each adapter transforms OpenAI-format requests/responses to/from the
    provider's native format.
    """

    provider_type: ProviderType

    def __init__(self, config: dict) -> None:
        self.name: str = config.get("name", "unnamed")
        self.base_url: str = config["base_url"].rstrip("/")
        self.api_key: str = config.get("api_key", "")
        self.models: list[str] = config.get("models", [])
        self.weight: int = config.get("weight", 1)
        self.timeout: int = config.get("timeout", 60)
        self.extra: dict = config.get("extra", {})
        # Runtime metrics
        self._avg_latency: float = 0.0
        self._request_count: int = 0
        self._error_count: int = 0
        self._lock = threading.Lock()

    def update_latency(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self._request_count += 1
            if error:
                self._error_count += 1
            # Exponential moving average
            alpha = 0.3
            self._avg_latency = alpha * latency_ms + (1 - alpha) * self._avg_latency

    @property
    def avg_latency(self) -> float:
        return self._avg_latency

    @property
    def error_rate(self) -> float:
        with self._lock:
            if self._request_count == 0:
                return 0.0
            return self._error_count / self._request_count

    def transform_request(
        self, openai_request: dict, model: str
    ) -> tuple[str, dict[str, str], bytes]:
        """Transform OpenAI-format request to provider format.

        Returns: (url, headers, body_bytes)
        """
        raise NotImplementedError

    def transform_response(self, status: int, headers: dict, body: bytes) -> bytes:
        """Transform provider response to OpenAI format."""
        raise NotImplementedError

    def transform_stream_chunk(self, chunk: bytes) -> bytes:
        """Transform a single SSE chunk from provider to OpenAI format."""
        raise NotImplementedError

    def build_headers(self) -> dict[str, str]:
        """Build base headers for the provider."""
        return {"Content-Type": "application/json"}


class OpenAIAdapter(ProviderAdapter):
    """Adapter for OpenAI and OpenAI-compatible APIs."""

    provider_type = ProviderType.OPENAI

    def transform_request(
        self, openai_request: dict, model: str
    ) -> tuple[str, dict[str, str], bytes]:
        url = f"{self.base_url}/v1/chat/completions"
        headers = self.build_headers()
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = copy.deepcopy(openai_request)
        body["model"] = model
        return url, headers, json.dumps(body).encode("utf-8")

    def transform_response(self, status: int, headers: dict, body: bytes) -> bytes:
        # Already OpenAI format, pass through
        return body

    def transform_stream_chunk(self, chunk: bytes) -> bytes:
        return chunk


class DeepSeekAdapter(OpenAIAdapter):
    """DeepSeek uses OpenAI-compatible API."""

    provider_type = ProviderType.DEEPSEEK


class OllamaAdapter(OpenAIAdapter):
    """Ollama uses OpenAI-compatible API at /v1/chat/completions."""

    provider_type = ProviderType.OLLAMA

    def transform_request(
        self, openai_request: dict, model: str
    ) -> tuple[str, dict[str, str], bytes]:
        url = f"{self.base_url}/v1/chat/completions"
        headers = self.build_headers()
        body = copy.deepcopy(openai_request)
        body["model"] = model
        # Ollama doesn't need auth by default
        return url, headers, json.dumps(body).encode("utf-8")


class AzureAdapter(ProviderAdapter):
    """Adapter for Azure OpenAI Service."""

    provider_type = ProviderType.AZURE

    def transform_request(
        self, openai_request: dict, model: str
    ) -> tuple[str, dict[str, str], bytes]:
        api_version = self.extra.get("api_version", "2024-02-01")
        deployment = self.extra.get("deployments", {}).get(model, model)
        url = (
            f"{self.base_url}/openai/deployments/{deployment}"
            f"/chat/completions?api-version={api_version}"
        )
        headers = self.build_headers()
        headers["api-key"] = self.api_key
        body = copy.deepcopy(openai_request)
        body.pop("model", None)  # Azure uses deployment name in URL
        return url, headers, json.dumps(body).encode("utf-8")

    def transform_response(self, status: int, headers: dict, body: bytes) -> bytes:
        return body

    def transform_stream_chunk(self, chunk: bytes) -> bytes:
        return chunk


class AnthropicAdapter(ProviderAdapter):
    """Adapter for Anthropic Messages API.

    Converts between OpenAI chat format and Anthropic messages format.
    """

    provider_type = ProviderType.ANTHROPIC

    def _openai_to_anthropic_messages(
        self, messages: list[dict],
    ) -> tuple[Optional[str], list[dict]]:
        """Convert OpenAI messages to Anthropic format, extracting system."""
        system_text = None
        anthropic_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_text = content if isinstance(content, str) else json.dumps(content)
                continue
            if role == "assistant":
                anthropic_messages.append({"role": "assistant", "content": content})
            else:
                anthropic_messages.append({"role": "user", "content": content})
        return system_text, anthropic_messages

    def transform_request(
        self, openai_request: dict, model: str
    ) -> tuple[str, dict[str, str], bytes]:
        url = f"{self.base_url}/v1/messages"
        headers = self.build_headers()
        headers["x-api-key"] = self.api_key
        headers["anthropic-version"] = self.extra.get(
            "anthropic_version", "2023-06-01"
        )

        messages = openai_request.get("messages", [])
        system_text, anthro_messages = self._openai_to_anthropic_messages(messages)

        body: dict[str, Any] = {
            "model": model,
            "messages": anthro_messages,
            "max_tokens": openai_request.get("max_tokens", 4096),
        }
        if system_text:
            body["system"] = system_text
        if openai_request.get("temperature") is not None:
            body["temperature"] = openai_request["temperature"]
        if openai_request.get("top_p") is not None:
            body["top_p"] = openai_request["top_p"]
        if openai_request.get("stream"):
            body["stream"] = True

        return url, headers, json.dumps(body).encode("utf-8")

    def transform_response(self, status: int, headers: dict, body: bytes) -> bytes:
        """Convert Anthropic response to OpenAI format."""
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return body

        if status >= 400:
            # Pass error through in OpenAI format
            error_msg = data.get("error", {}).get("message", "Unknown error")
            return json.dumps(
                {"error": {"message": error_msg, "type": "api_error", "code": status}}
            ).encode("utf-8")

        # Convert successful response
        content_text = ""
        for block in data.get("content", []):
            if block.get("type") == "text":
                content_text += block.get("text", "")

        usage = data.get("usage", {})
        openai_response = {
            "id": f"chatcmpl-{data.get('id', 'unknown')}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": data.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content_text},
                    "finish_reason": _anthropic_stop_to_openai(
                        data.get("stop_reason", "end_turn")
                    ),
                }
            ],
            "usage": {
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0)
                + usage.get("output_tokens", 0),
            },
        }
        return json.dumps(openai_response).encode("utf-8")

    def transform_stream_chunk(self, chunk: bytes) -> bytes:
        """Convert Anthropic SSE to OpenAI SSE format."""
        text = chunk.decode("utf-8", errors="replace").strip()
        if not text:
            return b""

        lines = text.split("\n")
        result_lines = []
        for line in lines:
            if not line.startswith("data: "):
                continue
            json_str = line[6:].strip()
            if json_str == "[DONE]":
                result_lines.append("data: [DONE]\n\n")
                continue
            try:
                event = json.loads(json_str)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")
            if event_type == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta":
                    openai_chunk = {
                        "id": f"chatcmpl-stream",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "content": delta.get("text", ""),
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                    result_lines.append(
                        f"data: {json.dumps(openai_chunk)}\n\n"
                    )
            elif event_type == "message_delta":
                stop_reason = event.get("delta", {}).get("stop_reason")
                if stop_reason:
                    openai_chunk = {
                        "id": f"chatcmpl-stream",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": _anthropic_stop_to_openai(
                                    stop_reason
                                ),
                            }
                        ],
                    }
                    result_lines.append(
                        f"data: {json.dumps(openai_chunk)}\n\n"
                    )
            elif event_type == "message_stop":
                result_lines.append("data: [DONE]\n\n")

        if result_lines:
            return "".join(result_lines).encode("utf-8")
        return b""


class GoogleAdapter(ProviderAdapter):
    """Adapter for Google Gemini API (generateContent)."""

    provider_type = ProviderType.GOOGLE

    def _openai_to_gemini(self, messages: list[dict]) -> tuple[Optional[str], list[dict]]:
        """Convert OpenAI messages to Gemini contents format."""
        system_text = None
        contents = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_text = content if isinstance(content, str) else json.dumps(content)
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({
                "role": gemini_role,
                "parts": [{"text": content if isinstance(content, str) else json.dumps(content)}],
            })
        return system_text, contents

    def transform_request(
        self, openai_request: dict, model: str
    ) -> tuple[str, dict[str, str], bytes]:
        stream = openai_request.get("stream", False)
        action = "streamGenerateContent" if stream else "generateContent"
        url = (
            f"{self.base_url}/v1beta/models/{model}:{action}"
            f"?key={self.api_key}"
        )
        if stream:
            url += "&alt=sse"
        headers = self.build_headers()

        messages = openai_request.get("messages", [])
        system_text, contents = self._openai_to_gemini(messages)

        body: dict[str, Any] = {"contents": contents}
        if system_text:
            body["systemInstruction"] = {"parts": [{"text": system_text}]}

        gen_config: dict[str, Any] = {}
        if openai_request.get("temperature") is not None:
            gen_config["temperature"] = openai_request["temperature"]
        if openai_request.get("max_tokens") is not None:
            gen_config["maxOutputTokens"] = openai_request["max_tokens"]
        if openai_request.get("top_p") is not None:
            gen_config["topP"] = openai_request["top_p"]
        if gen_config:
            body["generationConfig"] = gen_config

        return url, headers, json.dumps(body).encode("utf-8")

    def transform_response(self, status: int, headers: dict, body: bytes) -> bytes:
        """Convert Gemini response to OpenAI format."""
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return body

        if status >= 400:
            error_msg = data.get("error", {}).get("message", "Unknown error")
            return json.dumps(
                {"error": {"message": error_msg, "type": "api_error", "code": status}}
            ).encode("utf-8")

        # Extract text from Gemini response
        content_text = ""
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            for part in parts:
                content_text += part.get("text", "")

        usage_meta = data.get("usageMetadata", {})
        openai_response = {
            "id": f"chatcmpl-gemini-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": data.get("modelVersion", ""),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": usage_meta.get("promptTokenCount", 0),
                "completion_tokens": usage_meta.get("candidatesTokenCount", 0),
                "total_tokens": usage_meta.get("totalTokenCount", 0),
            },
        }
        return json.dumps(openai_response).encode("utf-8")

    def transform_stream_chunk(self, chunk: bytes) -> bytes:
        """Convert Gemini SSE to OpenAI SSE format."""
        text = chunk.decode("utf-8", errors="replace").strip()
        if not text:
            return b""

        result_lines = []
        for line in text.split("\n"):
            if not line.startswith("data: "):
                continue
            json_str = line[6:].strip()
            if not json_str:
                continue
            try:
                event = json.loads(json_str)
            except json.JSONDecodeError:
                continue

            candidates = event.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                for part in parts:
                    openai_chunk = {
                        "id": "chatcmpl-stream",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": part.get("text", "")},
                                "finish_reason": None,
                            }
                        ],
                    }
                    result_lines.append(f"data: {json.dumps(openai_chunk)}\n\n")

                finish = candidates[0].get("finishReason")
                if finish and finish != "STOP":
                    pass  # could map other reasons
                if finish:
                    result_lines.append("data: [DONE]\n\n")

        if result_lines:
            return "".join(result_lines).encode("utf-8")
        return b""


def _anthropic_stop_to_openai(stop_reason: str) -> str:
    mapping = {
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
    }
    return mapping.get(stop_reason, "stop")


ADAPTER_MAP: dict[str, type[ProviderAdapter]] = {
    "openai": OpenAIAdapter,
    "anthropic": AnthropicAdapter,
    "deepseek": DeepSeekAdapter,
    "ollama": OllamaAdapter,
    "azure": AzureAdapter,
    "google": GoogleAdapter,
}


# ---------------------------------------------------------------------------
# Provider Router (Load Balancing + Failover)
# ---------------------------------------------------------------------------
class ProviderRouter:
    """Routes requests to providers with load balancing and failover."""

    def __init__(self, providers: list[ProviderAdapter], strategy: LBStrategy) -> None:
        self.providers = providers
        self.strategy = strategy
        self._rr_index = 0
        self._lock = threading.Lock()
        # Build model -> providers index
        self._model_providers: dict[str, list[ProviderAdapter]] = {}
        for p in providers:
            for m in p.models:
                self._model_providers.setdefault(m, []).append(p)

    def get_providers_for_model(self, model: str) -> list[ProviderAdapter]:
        """Get ordered list of providers for a model based on LB strategy."""
        candidates = self._model_providers.get(model, [])
        if not candidates:
            # Fallback: try wildcard providers (models=["*"])
            candidates = [p for p in self.providers if "*" in p.models]
        if not candidates:
            return []

        if self.strategy == LBStrategy.ROUND_ROBIN:
            with self._lock:
                idx = self._rr_index % len(candidates)
                self._rr_index += 1
            return candidates[idx:] + candidates[:idx]

        elif self.strategy == LBStrategy.WEIGHTED:
            # Sort by weight descending, then rotate based on weighted random
            import random
            total_weight = sum(p.weight for p in candidates)
            ordered = []
            remaining = list(candidates)
            while remaining:
                r = random.uniform(0, sum(p.weight for p in remaining))
                cumulative = 0
                for i, p in enumerate(remaining):
                    cumulative += p.weight
                    if cumulative >= r:
                        ordered.append(remaining.pop(i))
                        break
            return ordered

        elif self.strategy == LBStrategy.LEAST_LATENCY:
            return sorted(candidates, key=lambda p: p.avg_latency)

        return candidates

    def available_models(self) -> list[str]:
        """Return deduplicated list of all available models."""
        models = set()
        for p in self.providers:
            if "*" not in p.models:
                models.update(p.models)
        return sorted(models)


# ---------------------------------------------------------------------------
# HTTP Client (stdlib-only, sync with timeout)
# ---------------------------------------------------------------------------
def http_request(
    url: str,
    method: str = "POST",
    headers: Optional[dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: int = 60,
    stream: bool = False,
) -> tuple[int, dict[str, str], bytes]:
    """Make an HTTP request using only stdlib urllib.

    Returns (status_code, response_headers, response_body).
    For stream=True, body contains raw bytes (caller handles SSE).
    """
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)

    # Handle HTTPS — skip certificate verification for self-signed certs
    ctx = None
    if url.startswith("https"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    try:
        resp = urllib.request.urlopen(req, timeout=timeout, context=ctx)
        status = resp.getcode() or 200
        resp_headers = dict(resp.headers)
        if stream:
            # Read full response for simplicity (true streaming handled separately)
            data = resp.read()
        else:
            data = resp.read()
        return status, resp_headers, data
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()
    except urllib.error.URLError as e:
        raise ConnectionError(f"Failed to connect to {url}: {e.reason}") from e
    except socket.timeout:
        raise ConnectionError(f"Timeout connecting to {url}")


def http_request_stream(
    url: str,
    headers: Optional[dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: int = 60,
):
    """Make a streaming HTTP request, yielding chunks.

    Yields (status_code, chunk_bytes) tuples.
    First yield has the status code, subsequent yields have chunks.
    """
    req = urllib.request.Request(url, data=body, headers=headers or {}, method="POST")

    ctx = None
    if url.startswith("https"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    try:
        resp = urllib.request.urlopen(req, timeout=timeout, context=ctx)
        status = resp.getcode() or 200
        yield status, b""
        # Read chunks
        while True:
            chunk = resp.read(4096)
            if not chunk:
                break
            yield status, chunk
    except urllib.error.HTTPError as e:
        yield e.code, e.read()
    except (urllib.error.URLError, socket.timeout) as e:
        yield 502, json.dumps(
            {"error": {"message": f"Upstream error: {e}", "type": "gateway_error"}}
        ).encode("utf-8")


# ---------------------------------------------------------------------------
# Gateway Core
# ---------------------------------------------------------------------------
class Gateway:
    """Core gateway logic: routing, failover, caching, rate limiting."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.cache: Optional[LRUCache] = None
        self.rate_limiter: Optional[RateLimiter] = None
        self.usage = UsageTracker()
        self.auth_keys: set[str] = set()

        # Auth
        auth_cfg = config.get("auth", {})
        if auth_cfg.get("enabled"):
            self.auth_keys = set(auth_cfg.get("keys", []))

        # Rate limiting
        rl_cfg = config.get("rate_limit", {})
        if rl_cfg.get("enabled"):
            self.rate_limiter = RateLimiter(rpm=rl_cfg.get("requests_per_minute", 60))

        # Cache
        cache_cfg = config.get("cache", {})
        if cache_cfg.get("enabled"):
            self.cache = LRUCache(
                max_size=cache_cfg.get("max_size", 256),
                ttl=cache_cfg.get("ttl_seconds", 300),
            )

        # Retry
        retry_cfg = config.get("retry", {})
        self.max_retries = retry_cfg.get("max_retries", 2)
        self.retry_base_delay = retry_cfg.get("base_delay", 0.5)
        self.retry_max_delay = retry_cfg.get("max_delay", 10.0)

        # Build providers
        providers: list[ProviderAdapter] = []
        for pcfg in config.get("providers", []):
            ptype = pcfg.get("type", "openai")
            adapter_cls = ADAPTER_MAP.get(ptype)
            if adapter_cls is None:
                logger.warning("Unknown provider type: %s — skipping", ptype)
                continue
            adapter = adapter_cls(pcfg)
            providers.append(adapter)
            logger.info(
                "Registered provider: %s (%s) — models: %s",
                adapter.name,
                ptype,
                adapter.models,
            )

        strategy = LBStrategy(
            config.get("load_balancing", {}).get("strategy", "round-robin")
        )
        self.router = ProviderRouter(providers, strategy)
        self.log_requests = config.get("logging", {}).get("log_requests", True)
        self.log_responses = config.get("logging", {}).get("log_responses", False)

    def authenticate(self, api_key: Optional[str]) -> bool:
        if not self.auth_keys:
            return True  # Auth disabled
        if not api_key:
            return False
        # Strip "Bearer " prefix
        key = api_key.replace("Bearer ", "").strip()
        return key in self.auth_keys

    def check_rate_limit(self, api_key: str) -> bool:
        if self.rate_limiter is None:
            return True
        key = api_key or "anonymous"
        return self.rate_limiter.allow(key)

    def _cache_key(self, request_body: dict) -> str:
        """Generate a cache key from the request."""
        # Don't cache streaming requests
        if request_body.get("stream"):
            return ""
        # Use hash of deterministic JSON
        key_data = {
            "model": request_body.get("model"),
            "messages": request_body.get("messages"),
            "temperature": request_body.get("temperature", 1.0),
        }
        raw = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def handle_chat_completion(
        self, request_body: dict, api_key: Optional[str]
    ) -> tuple[int, dict[str, str], bytes]:
        """Handle /v1/chat/completions — non-streaming."""
        model = request_body.get("model", "")
        is_stream = request_body.get("stream", False)

        if not model:
            return (
                400,
                {"Content-Type": "application/json"},
                json.dumps(
                    {"error": {"message": "model field is required", "type": "invalid_request_error"}}
                ).encode(),
            )

        # Check cache
        if self.cache and not is_stream:
            ck = self._cache_key(request_body)
            if ck:
                cached = self.cache.get(ck)
                if cached is not None:
                    logger.info("Cache hit for model=%s", model)
                    return 200, {"Content-Type": "application/json"}, cached

        # Get providers
        providers = self.router.get_providers_for_model(model)
        if not providers:
            return (
                404,
                {"Content-Type": "application/json"},
                json.dumps(
                    {
                        "error": {
                            "message": f"No provider configured for model: {model}",
                            "type": "model_not_found",
                        }
                    }
                ).encode(),
            )

        last_error = None
        for attempt, provider in enumerate(providers):
            retry_count = 0
            while retry_count <= self.max_retries:
                t0 = time.time()
                try:
                    url, headers, body = provider.transform_request(request_body, model)
                    if self.log_requests:
                        logger.info(
                            "-> %s %s (provider=%s, model=%s, attempt=%d, retry=%d)",
                            "POST",
                            url,
                            provider.name,
                            model,
                            attempt + 1,
                            retry_count,
                        )

                    if is_stream:
                        # For streaming, return special marker
                        return self._handle_stream(
                            provider, url, headers, body, model, api_key
                        )

                    status, resp_headers, resp_body = http_request(
                        url, "POST", headers, body, timeout=provider.timeout
                    )
                    latency_ms = (time.time() - t0) * 1000
                    provider.update_latency(latency_ms, error=(status >= 500))

                    if status >= 500:
                        raise ConnectionError(
                            f"Provider {provider.name} returned {status}"
                        )

                    # Transform response
                    transformed = provider.transform_response(
                        status, resp_headers, resp_body
                    )

                    # Extract usage for tracking
                    try:
                        resp_json = json.loads(transformed)
                        usage = resp_json.get("usage", {})
                        input_tokens = usage.get("prompt_tokens", 0)
                        output_tokens = usage.get("completion_tokens", 0)
                    except (json.JSONDecodeError, AttributeError):
                        input_tokens = 0
                        output_tokens = 0

                    self.usage.record(
                        api_key=api_key or "",
                        model=model,
                        provider=provider.name,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        latency_ms=latency_ms,
                    )

                    # Cache successful response
                    if self.cache and status == 200 and not is_stream:
                        ck = self._cache_key(request_body)
                        if ck:
                            self.cache.put(ck, transformed)

                    if self.log_responses:
                        logger.info("<- %d (%s) %.0fms", status, provider.name, latency_ms)

                    return (
                        status,
                        {"Content-Type": "application/json"},
                        transformed,
                    )

                except (ConnectionError, OSError, socket.timeout) as e:
                    latency_ms = (time.time() - t0) * 1000
                    provider.update_latency(latency_ms, error=True)
                    last_error = str(e)
                    logger.warning(
                        "Provider %s failed (retry %d/%d): %s",
                        provider.name,
                        retry_count,
                        self.max_retries,
                        e,
                    )
                    self.usage.record(
                        api_key=api_key or "",
                        model=model,
                        provider=provider.name,
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=latency_ms,
                        error=True,
                    )
                    retry_count += 1
                    if retry_count <= self.max_retries:
                        delay = min(
                            self.retry_base_delay * (2 ** (retry_count - 1)),
                            self.retry_max_delay,
                        )
                        time.sleep(delay)
                    continue

        # All providers failed
        return (
            502,
            {"Content-Type": "application/json"},
            json.dumps(
                {
                    "error": {
                        "message": f"All providers failed for model {model}: {last_error}",
                        "type": "gateway_error",
                    }
                }
            ).encode(),
        )

    def _handle_stream(
        self,
        provider: ProviderAdapter,
        url: str,
        headers: dict[str, str],
        body: bytes,
        model: str,
        api_key: Optional[str],
    ) -> tuple[int, dict[str, str], bytes]:
        """Handle streaming request — returns special STREAM marker."""
        # Return a sentinel that the HTTP handler will recognize
        return (
            -1,  # Sentinel: streaming
            {
                "_provider_name": provider.name,
                "_url": url,
                "_model": model,
                "_api_key": api_key or "",
                "_timeout": str(provider.timeout),
            },
            body,
        )

    def handle_models(self) -> tuple[int, dict[str, str], bytes]:
        """Handle /v1/models endpoint."""
        models = self.router.available_models()
        data = {
            "object": "list",
            "data": [
                {
                    "id": m,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "ai-gateway-lite",
                }
                for m in models
            ],
        }
        return 200, {"Content-Type": "application/json"}, json.dumps(data).encode()

    def handle_admin_stats(self) -> tuple[int, dict[str, str], bytes]:
        """Handle /admin/stats endpoint."""
        stats = self.usage.get_stats()

        # Add cache stats if available
        if self.cache:
            stats["cache"] = self.cache.stats

        # Add provider health
        stats["providers"] = []
        for p in self.router.providers:
            stats["providers"].append(
                {
                    "name": p.name,
                    "type": p.provider_type.value if hasattr(p.provider_type, "value") else str(p.provider_type),
                    "models": p.models,
                    "avg_latency_ms": round(p.avg_latency, 1),
                    "error_rate": round(p.error_rate, 4),
                }
            )

        stats["version"] = __version__
        return (
            200,
            {"Content-Type": "application/json"},
            json.dumps(stats, indent=2).encode(),
        )

    def handle_health(self) -> tuple[int, dict[str, str], bytes]:
        """Handle /health endpoint."""
        return (
            200,
            {"Content-Type": "application/json"},
            json.dumps({"status": "ok", "version": __version__}).encode(),
        )


# ---------------------------------------------------------------------------
# HTTP Server (stdlib threading HTTP server)
# ---------------------------------------------------------------------------
class GatewayHandler(http.server.BaseHTTPRequestHandler):
    """HTTP request handler for the gateway."""

    # Shared gateway instance (set by server)
    gateway: Gateway

    # Suppress default logging
    def log_message(self, format, *args):
        pass  # We use our own logger

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        if length > 0:
            return self.rfile.read(length)
        return b""

    def _get_api_key(self) -> Optional[str]:
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return auth[7:].strip()
        return auth if auth else None

    def _send_response(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.send_response(status)
        for k, v in headers.items():
            if not k.startswith("_"):
                self.send_header(k, v)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("X-Gateway-Version", __version__)
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "gateway_error"}})
        self._send_response(
            status, {"Content-Type": "application/json"}, body.encode()
        )

    def _handle_stream_response(
        self,
        meta_headers: dict[str, str],
        request_body: bytes,
        request_headers: dict[str, str],
    ) -> None:
        """Handle a streaming response by proxying SSE."""
        url = meta_headers["_url"]
        provider_name = meta_headers["_provider_name"]
        model = meta_headers["_model"]
        api_key = meta_headers["_api_key"]
        timeout = int(meta_headers["_timeout"])

        # Find the provider adapter
        provider = None
        for p in self.gateway.router.providers:
            if p.name == provider_name:
                provider = p
                break

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("X-Gateway-Version", __version__)
        self.end_headers()

        t0 = time.time()
        try:
            first = True
            for status, chunk in http_request_stream(
                url, request_headers, request_body, timeout=timeout
            ):
                if first:
                    first = False
                    if status >= 400:
                        # Send error as SSE
                        error_data = json.dumps(
                            {"error": {"message": f"Upstream returned {status}"}}
                        )
                        self.wfile.write(f"data: {error_data}\n\n".encode())
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    continue
                if chunk:
                    if provider:
                        transformed = provider.transform_stream_chunk(chunk)
                        if transformed:
                            self.wfile.write(transformed)
                            self.wfile.flush()
                    else:
                        self.wfile.write(chunk)
                        self.wfile.flush()

            latency_ms = (time.time() - t0) * 1000
            if provider:
                provider.update_latency(latency_ms)
            self.gateway.usage.record(
                api_key=api_key,
                model=model,
                provider=provider_name,
                input_tokens=0,
                output_tokens=0,
                latency_ms=latency_ms,
            )
        except Exception as e:
            logger.error("Stream error: %s", e)
            try:
                self.wfile.write(
                    f'data: {{"error": {{"message": "{e}"}}}}\n\n'.encode()
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception:
                pass

    def do_OPTIONS(self) -> None:
        """Handle CORS preflight."""
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, X-API-Key",
        )
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?")[0]

        if path == "/health" or path == "/":
            status, headers, body = self.gateway.handle_health()
            self._send_response(status, headers, body)
        elif path == "/v1/models":
            api_key = self._get_api_key()
            if not self.gateway.authenticate(api_key):
                self._send_error_json(401, "Invalid API key")
                return
            status, headers, body = self.gateway.handle_models()
            self._send_response(status, headers, body)
        elif path == "/admin/stats":
            status, headers, body = self.gateway.handle_admin_stats()
            self._send_response(status, headers, body)
        else:
            self._send_error_json(404, f"Not found: {path}")

    def do_POST(self) -> None:
        path = self.path.split("?")[0]

        if path == "/v1/chat/completions":
            api_key = self._get_api_key()

            # Auth check
            if not self.gateway.authenticate(api_key):
                self._send_error_json(401, "Invalid API key")
                return

            # Rate limit check
            if not self.gateway.check_rate_limit(api_key or "anonymous"):
                self._send_error_json(
                    429,
                    "Rate limit exceeded. Please slow down.",
                )
                return

            # Parse body
            raw = self._read_body()
            try:
                request_body = json.loads(raw)
            except json.JSONDecodeError:
                self._send_error_json(400, "Invalid JSON in request body")
                return

            # Route request
            status, headers, body = self.gateway.handle_chat_completion(
                request_body, api_key
            )

            # Check for streaming sentinel
            if status == -1:
                # Build request headers from meta
                url = headers["_url"]
                provider_name = headers["_provider_name"]
                model = headers["_model"]

                # Find provider to get request headers
                provider = None
                for p in self.gateway.router.providers:
                    if p.name == provider_name:
                        provider = p
                        break

                if provider:
                    _, req_headers, req_body = provider.transform_request(
                        request_body, model
                    )
                    self._handle_stream_response(headers, req_body, req_headers)
                else:
                    self._send_error_json(500, "Provider not found for streaming")
                return

            self._send_response(status, headers, body)
        else:
            self._send_error_json(404, f"Not found: {path}")


class ThreadedHTTPServer(http.server.ThreadingHTTPServer):
    """Threaded HTTP server with shared gateway instance."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_class, gateway: Gateway):
        self.gateway = gateway
        handler_class.gateway = gateway
        super().__init__(server_address, handler_class)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI Gateway Lite — single-file AI API gateway",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python gateway.py
              python gateway.py --config config.yaml --port 8080
              GATEWAY_PORT=3000 python gateway.py
        """),
    )
    parser.add_argument("--config", "-c", help="Path to config file (YAML or JSON)")
    parser.add_argument("--port", "-p", type=int, help="Server port (overrides config)")
    parser.add_argument("--host", "-H", help="Server host (overrides config)")
    parser.add_argument(
        "--version", "-V", action="version", version=f"AI Gateway Lite v{__version__}"
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # CLI overrides
    if args.port:
        config["server"]["port"] = args.port
    if args.host:
        config["server"]["host"] = args.host

    # Set log level
    log_level = config.get("logging", {}).get("level", "INFO").upper()
    logging.getLogger().setLevel(getattr(logging, log_level, logging.INFO))

    # Banner
    print(__banner__)

    # Create gateway
    gateway = Gateway(config)

    # Start server
    host = config["server"]["host"]
    port = config["server"]["port"]

    server = ThreadedHTTPServer((host, port), GatewayHandler, gateway)

    logger.info("Starting AI Gateway Lite v%s", __version__)
    logger.info("Listening on http://%s:%d", host, port)
    logger.info(
        "Providers: %d | Models: %d | Strategy: %s",
        len(gateway.router.providers),
        len(gateway.router.available_models()),
        gateway.router.strategy.value,
    )
    if gateway.auth_keys:
        logger.info("Authentication: enabled (%d keys)", len(gateway.auth_keys))
    else:
        logger.info("Authentication: disabled (open access)")
    if gateway.rate_limiter:
        logger.info(
            "Rate limiting: %d req/min",
            config["rate_limit"]["requests_per_minute"],
        )
    if gateway.cache:
        logger.info(
            "Cache: enabled (max_size=%d, ttl=%ds)",
            config["cache"]["max_size"],
            config["cache"]["ttl_seconds"],
        )
    logger.info("Ready to serve requests!")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
