"""Explicit local-only Ollama transport for preinstalled models. No auth or pull calls."""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from .llm_client import LLMResponse

LOCAL_MODEL = "qwen2.5-coder:7b"
OPTIONS = {"temperature": 0, "seed": 20261213, "num_ctx": 8192, "num_predict": 1536}


class LocalOllama:
    """Native chat supports a fixed context budget without a placeholder API key."""

    def __init__(self, url: str, model: str = LOCAL_MODEL, timeout: float = 180) -> None:
        parts = urlsplit(url)
        if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", url) or not parts.port:
            raise ValueError("Ollama requires a numeric IPv4 loopback endpoint with port")
        if model != LOCAL_MODEL:
            raise ValueError("Only the locally verified Qwen tag is enabled")
        self.model = model
        self.http = httpx.AsyncClient(
            base_url=url, timeout=timeout, trust_env=False, follow_redirects=False
        )
        self.verified = False
        self.attempts = self.completed = 0

    async def identity(self) -> dict[str, Any]:
        version = await self.http.get("/api/version")
        version.raise_for_status()
        tags = await self.http.get("/api/tags")
        tags.raise_for_status()
        rows = [m for m in tags.json()["models"] if m.get("name") == self.model]
        if len(rows) != 1 or not re.fullmatch("[0-9a-f]{64}", rows[0].get("digest", "")):
            raise RuntimeError("Local model missing or invalid. No automatic pull.")
        meta = rows[0]
        details = meta.get("details", {})
        self.verified = True
        return {
            "provider": "ollama",
            "version": version.json()["version"],
            "model": self.model,
            "digest": meta["digest"],
            "quantization": details.get("quantization_level"),
            "options": dict(OPTIONS),
        }

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        if not self.verified or tools:
            raise ValueError("Verify local weights first and use codeblock mode")
        start = time.monotonic()
        self.attempts += 1
        result = await self.http.post(
            "/api/chat",
            json=dict(model=self.model, messages=messages, stream=False, options=OPTIONS),
        )
        result.raise_for_status()
        raw = result.json()
        if raw.get("model") != self.model or raw.get("done") is not True:
            raise RuntimeError("Incomplete or mismatched local model response")
        msg = raw["message"]
        if msg.get("role") != "assistant" or msg.get("tool_calls"):
            raise RuntimeError("Unexpected local model output")
        usage = {}
        for source, key in (
            ("prompt_eval_count", "prompt_tokens"),
            ("eval_count", "completion_tokens"),
        ):
            if type(raw.get(source)) is int and raw[source] >= 0:
                usage[key] = raw[source]
        self.completed += 1
        return LLMResponse(
            content=msg["content"] if raw.get("done_reason", "stop") == "stop" else "",
            usage=usage,
            latency_ms=(time.monotonic() - start) * 1000,
        )

    async def aclose(self) -> None:
        await self.http.aclose()
