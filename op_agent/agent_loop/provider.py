"""LLM providers for the self-owned Agent Loop (SSE streaming + retry, stdlib only)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

_RETRYABLE_HTTP = {429, 500, 502, 503, 504}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments_raw: str = "{}"

    def to_openai_dict(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments_raw},
        }


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    finish_reason: str = ""
    raw_reasoning: str = ""


class LLMProvider(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


def _parse_sse_openai(lines: list[str]) -> LLMResponse:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_acc: dict[int, dict[str, str]] = {}
    usage: dict = {}
    finish_reason = ""

    for raw in lines:
        s = raw.strip()
        if not s or not s.startswith("data:"):
            continue
        data_str = s[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage = chunk["usage"]
        for ch in chunk.get("choices") or []:
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] += tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]

    tool_calls = [
        ToolCall(
            id=tc_acc[idx]["id"] or f"call_{idx}",
            name=tc_acc[idx]["name"],
            arguments_raw=tc_acc[idx]["arguments"] or "{}",
        )
        for idx in sorted(tc_acc)
    ]
    return LLMResponse(
        content="".join(content_parts),
        tool_calls=tool_calls,
        usage=usage,
        finish_reason=finish_reason,
        raw_reasoning="".join(reasoning_parts),
    )


def _parse_json_openai(data: dict) -> LLMResponse:
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("OpenAI response contained empty choices")
    ch = choices[0]
    msg = ch.get("message") or {}
    tcs = [
        ToolCall(
            id=tc.get("id") or f"call_{i}",
            name=(tc.get("function") or {}).get("name") or "",
            arguments_raw=(tc.get("function") or {}).get("arguments") or "{}",
        )
        for i, tc in enumerate(msg.get("tool_calls") or [])
    ]
    return LLMResponse(
        content=msg.get("content") or "",
        tool_calls=tcs,
        usage=data.get("usage") or {},
        finish_reason=ch.get("finish_reason") or "",
        raw_reasoning=msg.get("reasoning_content") or "",
    )


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRYABLE_HTTP
    return isinstance(exc, (TimeoutError, OSError, urllib.error.URLError))


class OpenAIChatProvider:
    """OpenAI-compatible /v1/chat/completions provider with SSE streaming and retry."""

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        stream: bool = True,
        http_timeout_s: float = 120.0,
        max_retries: int = 3,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        transport_fn: Callable[[dict], tuple[str, list[str]]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.api_base = api_base
        self.model = model
        self.api_key_env = api_key_env
        self.stream = stream
        self.http_timeout_s = http_timeout_s
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._transport_fn = transport_fn
        self._sleep = sleep_fn

    def _default_transport(self, payload: dict) -> tuple[str, list[str]]:
        if not self.api_base:
            raise RuntimeError("agent_loop.api_base is required for OpenAIChatProvider")
        url = self.api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.http_timeout_s) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype or (self.stream and "application/json" not in ctype):
                lines = [raw.decode("utf-8", errors="replace") for raw in resp]
                return "sse", lines
            body = resp.read().decode("utf-8", errors="replace")
            return "json", [body]

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        transport = self._transport_fn or self._default_transport
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                kind, lines = transport(payload)
                if kind == "sse":
                    return _parse_sse_openai(lines)
                return _parse_json_openai(json.loads("\n".join(lines)))
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable(exc):
                    raise
                self._sleep(min(16.0, 2.0 ** (attempt + 1)))
        raise RuntimeError(f"OpenAIChatProvider failed: {last_exc}")


def _to_anthropic_payload(
    model: str,
    messages: list[dict],
    tools: list[dict],
    temperature: float,
    max_tokens: int,
) -> dict:
    system_parts: list[str] = []
    conv: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            if m.get("content"):
                system_parts.append(str(m["content"]))
            continue
        if role == "assistant":
            blocks: list[dict] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": str(m["content"])})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except ValueError:
                    parsed_args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or "call_0",
                        "name": fn.get("name") or "",
                        "input": parsed_args,
                    }
                )
            if blocks:
                conv.append({"role": "assistant", "content": blocks})
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id") or "call_0",
                "content": str(m.get("content") or ""),
            }
            if conv and conv[-1]["role"] == "user" and isinstance(conv[-1]["content"], list):
                conv[-1]["content"].append(block)
            else:
                conv.append({"role": "user", "content": [block]})
            continue
        conv.append({"role": "user", "content": str(m.get("content") or "")})

    anth_tools = []
    for t in tools:
        fn = t.get("function") or {}
        anth_tools.append(
            {
                "name": fn.get("name") or "",
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    payload: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": conv,
        "tools": anth_tools,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    return payload


class AnthropicMessagesProvider:
    """Anthropic /v1/messages provider translating OpenAI-style messages and tool schemas."""

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key_env: str = "ANTHROPIC_API_KEY",
        http_timeout_s: float = 120.0,
        max_retries: int = 3,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        transport_fn: Callable[[dict], dict] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.api_base = api_base or "https://api.anthropic.com"
        self.model = model
        self.api_key_env = api_key_env
        self.http_timeout_s = http_timeout_s
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._transport_fn = transport_fn
        self._sleep = sleep_fn

    def _default_transport(self, payload: dict) -> dict:
        url = self.api_base.rstrip("/") + "/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        api_key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if api_key:
            headers["x-api-key"] = api_key
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.http_timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        payload = _to_anthropic_payload(
            self.model, messages, tools, self.temperature, self.max_tokens
        )
        transport = self._transport_fn or self._default_transport
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                data = transport(payload)
                text_parts: list[str] = []
                tcs: list[ToolCall] = []
                for blk in data.get("content") or []:
                    btype = blk.get("type")
                    if btype == "text":
                        text_parts.append(blk.get("text") or "")
                    elif btype == "tool_use":
                        tcs.append(
                            ToolCall(
                                id=blk.get("id") or f"call_{len(tcs)}",
                                name=blk.get("name") or "",
                                arguments_raw=json.dumps(blk.get("input") or {}, ensure_ascii=False),
                            )
                        )
                usage_raw = data.get("usage") or {}
                usage = {
                    "prompt_tokens": int(usage_raw.get("input_tokens") or 0),
                    "completion_tokens": int(usage_raw.get("output_tokens") or 0),
                }
                return LLMResponse(
                    content="\n".join(text_parts),
                    tool_calls=tcs,
                    usage=usage,
                    finish_reason=data.get("stop_reason") or "",
                )
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable(exc):
                    raise
                self._sleep(min(16.0, 2.0 ** (attempt + 1)))
        raise RuntimeError(f"AnthropicMessagesProvider failed: {last_exc}")


class ScriptedProvider:
    """Deterministic offline provider for unit tests."""

    def __init__(self, responses: list[LLMResponse]):
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append(json.loads(json.dumps(messages)))
        if not self._responses:
            return LLMResponse(content='{"action": "abandon", "reason": "no scripted responses left"}')
        return self._responses.pop(0)


def build_provider(loop_cfg, codex_cfg) -> LLMProvider:
    api_base = loop_cfg.api_base or codex_cfg.api_base
    model = loop_cfg.model or codex_cfg.model
    api_key_env = loop_cfg.api_key_env or codex_cfg.api_key_env
    if loop_cfg.provider == "anthropic":
        return AnthropicMessagesProvider(
            api_base=api_base,
            model=model,
            api_key_env=api_key_env if api_key_env != "OPENAI_API_KEY" else "ANTHROPIC_API_KEY",
            http_timeout_s=loop_cfg.http_timeout_s,
            max_retries=loop_cfg.max_retries,
            temperature=loop_cfg.temperature,
            max_tokens=loop_cfg.max_tokens,
        )
    return OpenAIChatProvider(
        api_base=api_base,
        model=model,
        api_key_env=api_key_env,
        stream=loop_cfg.stream,
        http_timeout_s=loop_cfg.http_timeout_s,
        max_retries=loop_cfg.max_retries,
        temperature=loop_cfg.temperature,
        max_tokens=loop_cfg.max_tokens,
    )
