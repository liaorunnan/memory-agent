from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .exceptions import AgentLoopError
from .llm import ChatLLM
from .memory_manager import MemoryManager
from .models import SessionEndResult, SessionStartResult
from .prompts import build_agent_system_prompt
from .time_utils import DEFAULT_TIMEZONE_NAME, normalize_timezone_name
from .tools import MemoryToolbox

logger = logging.getLogger(__name__)

EventObserver = Callable[[dict[str, Any]], None]


def _notify(observer: EventObserver | None, event: dict[str, Any]) -> None:
    """向观察者广播事件；观察者异常不影响对话主流程。"""
    if observer is None:
        return
    try:
        observer(event)
    except Exception:  # pragma: no cover - 防御性兜底
        logger.warning("事件观察者抛出异常", exc_info=True)


@dataclass
class AgentSession:
    """一次会话的运行时状态（进程内）；持久状态在 Redis / PG / Milvus。"""

    session_id: str
    user_id: str
    start: SessionStartResult
    history: list[dict[str, str]] = field(default_factory=list)


class MemoryAgent:
    """带三层记忆工具的对话智能体。

    每轮对话流程：
      1. 从 Redis 读取最新人物画像，渲染进 system prompt（每一轮都强制注入）
      2. 调用 LLM（携带记忆工具），循环执行工具调用并回填结果
      3. 工具可能更新了画像 => 立即刷新 system prompt
      4. 得到最终回复后调用 MemoryManager.record_turn：
         归档 user/assistant 完整消息，写入回溯缓冲，满窗口自动生成回溯总结
      5. 会话结束时调用 end_session：Redis 画像回写 PG，剩余轮次收尾总结
    """

    def __init__(
        self,
        manager: MemoryManager,
        llm: ChatLLM,
        *,
        max_tool_rounds: int = 6,
        history_max_turns: int = 50,
        timezone_name: str | None = None,
    ) -> None:
        if max_tool_rounds < 0:
            raise ValueError("max_tool_rounds 必须大于等于 0")
        if history_max_turns < 1:
            raise ValueError("history_max_turns 必须大于等于 1")
        self.manager = manager
        self.llm = llm
        self.max_tool_rounds = int(max_tool_rounds)
        self.history_max_turns = int(history_max_turns)
        self.timezone_name = normalize_timezone_name(
            timezone_name or getattr(manager, "timezone_name", DEFAULT_TIMEZONE_NAME)
        )

    def start_session(self, user_id: str) -> AgentSession:
        info = self.manager.start_session(user_id)
        return AgentSession(session_id=info.session_id, user_id=info.user_id, start=info)

    def _build_system_message(self, session: AgentSession) -> dict[str, str]:
        persona = self.manager.get_session_persona(session.session_id)
        content = build_agent_system_prompt(
            persona.render_markdown(),
            window=self.manager.recollection_window,
            timezone_name=self.timezone_name,
        )
        return {"role": "system", "content": content}

    def chat(
        self,
        session: AgentSession,
        user_message: str,
        observer: EventObserver | None = None,
    ) -> str:
        """发送一条用户消息并返回助手回复。

        observer 可选回调，用于实时观察本轮事件：
          - {"type": "thinking", "round": int}
          - {"type": "tool_call", "name": str, "arguments": str}
          - {"type": "tool_result", "name": str, "arguments": str, "result": str}
          - {"type": "turn_recorded", "turn_index": int, "archive_ids": [...], "recollection_ids": [...]}
        """
        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("user_message 不能为空")

        messages: list[dict[str, Any]] = [
            self._build_system_message(session),
            *session.history,
            {"role": "user", "content": user_message},
        ]
        toolbox = MemoryToolbox(self.manager, session.session_id, session.user_id)

        final_answer: str | None = None
        for round_index in range(self.max_tool_rounds + 1):
            _notify(observer, {"type": "thinking", "round": round_index})
            response = self.llm.chat(messages, tools=toolbox.schemas())

            if response.tool_calls and round_index < self.max_tool_rounds:
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {"name": call.name, "arguments": call.arguments},
                            }
                            for call in response.tool_calls
                        ],
                    }
                )
                for call in response.tool_calls:
                    _notify(
                        observer,
                        {"type": "tool_call", "name": call.name, "arguments": call.arguments},
                    )
                    result = toolbox.dispatch(call.name, call.arguments)
                    _notify(
                        observer,
                        {
                            "type": "tool_result",
                            "name": call.name,
                            "arguments": call.arguments,
                            "result": result,
                        },
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": result,
                        }
                    )
                # 工具可能更新了人物画像：刷新 system prompt，确保下一轮 LLM 看到最新画像
                messages[0] = self._build_system_message(session)
                continue

            content = (response.content or "").strip()
            if not content:
                if response.tool_calls:
                    raise AgentLoopError(
                        f"超过最大工具调用轮数（{self.max_tool_rounds}），且模型未给出最终回答"
                    )
                raise AgentLoopError("LLM 返回了空回复")
            final_answer = content
            break

        if final_answer is None:  # pragma: no cover - 循环逻辑已覆盖
            raise AgentLoopError("Agent 未能生成最终回答")

        # 自动归档完整对话 + 推进回溯窗口
        turn_result = self.manager.record_turn(session.session_id, user_message, final_answer)
        _notify(observer, {"type": "turn_recorded", **turn_result.model_dump()})

        session.history.append({"role": "user", "content": user_message})
        session.history.append({"role": "assistant", "content": final_answer})
        max_messages = self.history_max_turns * 2
        if len(session.history) > max_messages:
            session.history = session.history[-max_messages:]

        return final_answer

    def end_session(self, session: AgentSession) -> SessionEndResult:
        return self.manager.end_session(session.session_id)
