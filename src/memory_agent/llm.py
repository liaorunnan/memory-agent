from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from openai import OpenAI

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
        }
        if extra_headers:
            client_kwargs["default_headers"] = dict(extra_headers)
        self._client = OpenAI(**client_kwargs)
        self.model = model
        self.temperature = temperature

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
