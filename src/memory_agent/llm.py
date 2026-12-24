from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx
from openai import DefaultHttpxClient, OpenAI

from .exceptions import LLMError


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str = "{}"


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


@runtime_checkable
class ChatLLM(Protocol):
    """OpenAI 风格 chat/completions 的最小抽象，便于测试替换。"""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse: ...


class OpenAIChatClient:
    """OpenAI 兼容 chat/completions + function calling 客户端。"""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float | None = 0.3,
        timeout: float = 60.0,
        max_retries: int = 2,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not api_key:
            raise LLMError("缺少 LLM_API_KEY，请在 .env 或环境变量中配置（本地免鉴权服务可填 EMPTY）")
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url,
            "timeout": timeout,
            "max_retries": max_retries,
            # 长连接池：httpx 默认空闲 5 秒即断开复用连接，这里延长到 120 秒，
            # 用户思考后发送下一条时无需重新 TCP/TLS 握手
            "http_client": DefaultHttpxClient(
                limits=httpx.Limits(
                    max_connections=100,
                    max_keepalive_connections=20,
                    keepalive_expiry=120.0,
                )
            ),
        }
        if extra_headers:
            client_kwargs["default_headers"] = dict(extra_headers)
        self._client = OpenAI(**client_kwargs)
        self.model = model
        self.temperature = temperature

    def warmup(self, timeout: float = 10.0) -> bool:
        """预热到网关的连接（GET /models，不消耗推理配额）；失败返回 False，不影响主流程。"""
        try:
            self._client.with_options(timeout=timeout, max_retries=0).models.list()
            return True
        except Exception:  # pragma: no cover - 外部网关不可用时静默跳过
            return False

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # pragma: no cover - 依赖外部服务
            raise LLMError(f"LLM 调用失败: {exc}") from exc
        if not response.choices:
            raise LLMError("LLM 响应缺少 choices")
        message = response.choices[0].message
        tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments or "{}",
                )
            )
        return LLMResponse(content=message.content or "", tool_calls=tool_calls)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        """流式调用 LLM：内容增量通过 on_delta 实时回调，返回聚合后的完整响应（含工具调用）。

        工具调用分片按 index 聚合（id/name/arguments 可能分散在多个 chunk 中）。
        流式过程中出错抛 LLMError；已回调的增量无法回收，由上层按失败轮次处理。
        """
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "stream": True}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        content_parts: list[str] = []
        tool_call_parts: dict[int, dict[str, str]] = {}
        try:
            stream = self._client.chat.completions.create(**kwargs)
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                if delta is None:
                    continue
                text = getattr(delta, "content", None)
                if text:
                    content_parts.append(text)
                    if on_delta is not None:
                        on_delta(text)
                for call_delta in getattr(delta, "tool_calls", None) or []:
                    index = getattr(call_delta, "index", None)
                    slot = len(tool_call_parts) if index is None else int(index)
                    entry = tool_call_parts.setdefault(slot, {"id": "", "name": "", "arguments": ""})
                    call_id = getattr(call_delta, "id", None)
                    if call_id:
                        entry["id"] = str(call_id)
                    function = getattr(call_delta, "function", None)
                    if function is not None:
                        name = getattr(function, "name", None)
                        if name and name != entry["name"]:
                            entry["name"] += str(name)
                        arguments = getattr(function, "arguments", None)
                        if arguments:
                            entry["arguments"] += str(arguments)
        except LLMError:
            raise
        except Exception as exc:  # pragma: no cover - 依赖外部服务
            raise LLMError(f"LLM 流式调用失败: {exc}") from exc

        tool_calls: list[ToolCall] = []
        for slot in sorted(tool_call_parts):
            entry = tool_call_parts[slot]
            if not entry["name"]:
                raise LLMError("LLM 流式返回的工具调用缺少函数名")
            tool_calls.append(
                ToolCall(
                    id=entry["id"] or f"call_{slot + 1}",
                    name=entry["name"],
                    arguments=entry["arguments"] or "{}",
                )
            )
        return LLMResponse(content="".join(content_parts), tool_calls=tool_calls)
