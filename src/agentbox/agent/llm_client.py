"""One-turn chat clients. Network access is opt-in outside loopback."""

import asyncio
import copy
import ipaddress
import json
import time
from collections.abc import Iterable
from typing import Any, Protocol
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from agentbox.config import Settings


class LLMResponse(BaseModel):
    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0


class LLMClient(Protocol):
    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse: ...
    async def aclose(self) -> None: ...


def scripted_call(code: str, call_id: str = "exec") -> LLMResponse:
    return LLMResponse(
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "execute_python", "arguments": json.dumps({"code": code})},
            }
        ]
    )


class ScriptedLLM:
    """Local, deterministic, zero-service test client. It does not estimate token usage."""

    model = "scripted"

    def __init__(self, script: Iterable[LLMResponse | dict | str]) -> None:
        self.script = iter(script)
        self.calls: list[dict] = []

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        self.calls.append(copy.deepcopy({"messages": messages, "tools": tools}))
        item = next(self.script, None)
        if item is None:
            raise RuntimeError("ScriptedLLM has no responses left")
        if isinstance(item, str):
            return LLMResponse(content=item)
        return LLMResponse.model_validate(item)

    async def aclose(self) -> None:
        return None


def validate_endpoint(url: str, allow_remote: bool) -> None:
    u = urlsplit(url)
    if (
        u.scheme not in {"http", "https"}
        or not u.hostname
        or u.username is not None
        or u.password is not None
        or u.query
        or u.fragment
        or "\\" in url
    ):
        raise ValueError("Expected plain model endpoint")
    try:
        loopback = ipaddress.ip_address(u.hostname).is_loopback
    except ValueError:
        loopback = u.hostname == "localhost"
    if not loopback and not allow_remote:
        raise ValueError("Remote model requests are disabled")


class OpenAICompatClient:
    """One transport per worker run. Restrict redirects/proxies as well as the initial host."""

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.model = model or settings.llm_model
        self.url = str(settings.llm_base_url)
        validate_endpoint(self.url, settings.llm_allow_remote)
        self.timeout = settings.llm_timeout_s
        key = settings.llm_api_key
        self._key = key.get_secret_value() if hasattr(key, "get_secret_value") else key
        if not self._key:
            raise ValueError("LLM_API_KEY must be configured explicitly")
        self._client: Any = None

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        import httpx
        from openai import APIStatusError, AsyncOpenAI
        from tenacity import (
            AsyncRetrying,
            retry_if_exception,
            stop_after_attempt,
            wait_random_exponential,
        )

        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self._key,
                base_url=self.url,
                timeout=self.timeout,
                max_retries=0,
                http_client=httpx.AsyncClient(
                    follow_redirects=False, trust_env=False, timeout=self.timeout
                ),
            )

        def retriable(exc: BaseException) -> bool:
            return isinstance(exc, APIStatusError) and (
                exc.status_code == 429 or 500 <= exc.status_code < 600
            )

        start = time.monotonic()
        opts = {"tools": tools} if tools else {}
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_random_exponential(max=5),
            retry=retry_if_exception(retriable),
            reraise=True,
        ):
            with attempt:
                async with asyncio.timeout(self.timeout):
                    result = await self._client.chat.completions.create(
                        model=self.model, messages=messages, temperature=0, **opts
                    )
        choice = result.choices[0]
        if choice.finish_reason not in (None, "stop", "tool_calls"):
            raise ValueError("Incomplete model output")
        m = choice.message
        usage = {}
        if result.usage is not None:
            usage = dict(
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
            )
        return LLMResponse(
            content=m.content or "",
            tool_calls=[t.model_dump(exclude_none=True) for t in m.tool_calls or []],
            usage=usage,
            latency_ms=(time.monotonic() - start) * 1000,
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
