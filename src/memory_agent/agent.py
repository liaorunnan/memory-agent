from __future__ import annotations

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .exceptions import AgentLoopError
from .ingestion import BackgroundIngestor
from .llm import ChatLLM, ToolCall
from .memory_manager import MemoryManager
from .models import SessionEndResult, SessionStartResult, now_ts
from .prompts import build_agent_system_prompt
from .time_utils import DEFAULT_TIMEZONE_NAME, normalize_timezone_name
from .tools import MemoryToolbox

logger = logging.getLogger(__name__)

EventObserver = Callable[[dict[str, Any]], None]

# 写入型工具：模型可以先给出完整回答、在同一响应末尾附上工具调用，无需再等待第二次 LLM 生成
POST_ANSWER_WRITE_TOOLS = frozenset({"core_memory_update"})
# 只读工具：同一轮出现多个只读调用时可并行执行（无写入依赖）
READ_ONLY_TOOLS = frozenset({"core_memory_get", "recollection_search", "archive_search"})


def _tool_result_ok(raw: str) -> bool:
    """工具返回 JSON 是否成功（MemoryToolbox 以 {"error": ...} 表示失败）。"""
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return True
    return not (isinstance(payload, dict) and payload.get("error"))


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
    # 已回复的对话轮次（用于立即为后台记忆录入分配 turn_index；持久化 turn_count 稍后由后台更新）
    turn_count: int = 0


class MemoryAgent:
    """带三层记忆工具的对话智能体。

    每轮对话流程：
      1. 从 Redis 读取最新人物画像，渲染进 system prompt（每一轮都强制注入）
      2. 调用 LLM（携带记忆工具），循环执行工具调用并回填结果
      3. 工具可能更新了画像 => 立即刷新 system prompt
      4. 得到最终回复后**立即返回**；本轮归档、窗口推进与回溯总结提交到后台队列
         （BackgroundIngestor）异步执行，不阻塞主流程
      5. 会话结束时先等待该会话后台记忆录入完成，再调用 end_session：Redis 画像回写 PG、
         对剩余轮次做收尾总结并清理工作区
    """

    def __init__(
        self,
        manager: MemoryManager,
        llm: ChatLLM,
        *,
        max_tool_rounds: int = 6,
        history_max_turns: int = 50,
        timezone_name: str | None = None,
        ingestor: BackgroundIngestor | None = None,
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
        self.ingestor = ingestor or BackgroundIngestor(manager)
        self._closed = False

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
          - {"type": "delta", "content": str}（LLM 流式输出增量；首字到达即推送）
          - {"type": "turn_queued", "turn_index": int, "pending": True}
            （本轮归档 / 回溯窗口推进 / 总结已提交后台队列，主流程立即返回）
          - {"type": "memory_error", "message": str}（仅极端情况下提交后台任务失败）
        """
        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("user_message 不能为空")

        messages: list[dict[str, Any]] = [
            self._build_system_message(session),
            *session.history,
            {"role": "user", "content": user_message},
        ]
        toolbox = MemoryToolbox(self.manager, session.session_id, session.user_id)
        stream_fn = getattr(self.llm, "stream_chat", None)

        def on_delta(text: str) -> None:
            if text:
                _notify(observer, {"type": "delta", "content": text})

        final_answer: str | None = None
        for round_index in range(self.max_tool_rounds + 1):
            _notify(observer, {"type": "thinking", "round": round_index})
            if callable(stream_fn):
                response = stream_fn(messages, tools=toolbox.schemas(), on_delta=on_delta)
            else:
                response = self.llm.chat(messages, tools=toolbox.schemas())

            if response.tool_calls and round_index < self.max_tool_rounds:
                content_text = (response.content or "").strip()
                calls = list(response.tool_calls)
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
                            for call in calls
                        ],
                    }
                )
                results = self._execute_tool_calls(calls, toolbox, observer)
                for call, result in zip(calls, results, strict=True):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": result,
                        }
                    )
                # 工具可能更新了人物画像：刷新 system prompt，确保下一轮 LLM 看到最新画像
                messages[0] = self._build_system_message(session)

                # 快速路径：模型已在同一响应里先完整作答、只附带写入型工具（无需读取工具结果），
                # 直接以该回答收尾，省掉一次 LLM 往返；写入失败时回退正常循环，让模型看到错误再处理。
                if (
                    content_text
                    and all(call.name in POST_ANSWER_WRITE_TOOLS for call in calls)
                    and all(_tool_result_ok(result) for result in results)
                ):
                    final_answer = content_text
                    break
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

        # 主流程只更新会话历史；回溯窗口/归档/总结全部交给后台队列，不阻塞回复
        session.history.append({"role": "user", "content": user_message})
        session.history.append({"role": "assistant", "content": final_answer})
        max_messages = self.history_max_turns * 2
        if len(session.history) > max_messages:
            session.history = session.history[-max_messages:]

        session.turn_count += 1
        turn_index = session.turn_count
        try:
            self.ingestor.submit(
                session.session_id,
                user_message,
                final_answer,
                turn_index=turn_index,
                created_at=now_ts(),
            )
        except Exception as exc:  # pragma: no cover - 队列关闭等极端情况，不影响已生成的回复
            logger.exception("提交后台记忆录入失败: session_id=%s", session.session_id)
            _notify(observer, {"type": "memory_error", "message": f"提交后台记忆录入失败: {exc}"})
        else:
            _notify(observer, {"type": "turn_queued", "turn_index": turn_index, "pending": True})

        return final_answer

    def _execute_tool_calls(
        self,
        calls: list[ToolCall],
        toolbox: MemoryToolbox,
        observer: EventObserver | None,
    ) -> list[str]:
        """执行本轮工具调用并广播事件；同一轮多个只读工具时并行，其余串行。结果顺序与 calls 对齐。"""
        if len(calls) > 1 and all(call.name in READ_ONLY_TOOLS for call in calls):
            for call in calls:
                _notify(observer, {"type": "tool_call", "name": call.name, "arguments": call.arguments})
            with ThreadPoolExecutor(
                max_workers=min(len(calls), 4), thread_name_prefix="memory-tool"
            ) as pool:
                results = list(
                    pool.map(lambda call: toolbox.dispatch(call.name, call.arguments), calls)
                )
            for call, result in zip(calls, results, strict=True):
                _notify(
                    observer,
                    {
                        "type": "tool_result",
                        "name": call.name,
                        "arguments": call.arguments,
                        "result": result,
                    },
                )
            return results

        results = []
        for call in calls:
            _notify(observer, {"type": "tool_call", "name": call.name, "arguments": call.arguments})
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
            results.append(result)
        return results

    def wait_for_memory(self, session_id: str | None = None, timeout: float | None = None) -> None:
        """等待后台记忆录入完成（测试 / 命令行 / 收尾使用；对话主流程不调用）。"""
        if session_id is None:
            self.ingestor.wait_all(timeout=timeout)
        else:
            self.ingestor.wait_session(session_id, timeout=timeout)

    def warmup(self) -> None:
        """预热模型与向量化客户端到网关的连接（服务启动后台线程调用；失败忽略）。"""
        for client in (self.llm, getattr(self.manager, "embedder", None)):
            warm = getattr(client, "warmup", None)
            if callable(warm):
                try:
                    warm()
                except Exception:  # pragma: no cover - 预热失败不影响服务
                    logger.debug("连接预热失败", exc_info=True)

    def end_session(self, session: AgentSession) -> SessionEndResult:
        # 收尾前先等该会话全部后台录入落盘（归档、缓冲推进、窗口总结），再回写画像并清理
        self.ingestor.wait_session(session.session_id)
        return self.manager.end_session(session.session_id)

    def close(self) -> None:
        """排空并关闭后台记忆队列与存储连接（服务 / CLI 退出时调用，幂等）。"""
        if self._closed:
            return
        self._closed = True
        try:
            self.ingestor.close(wait=True)
        except Exception:  # pragma: no cover - 退出清理阶段尽力而为
            logger.warning("关闭后台记忆录入队列时出错", exc_info=True)
        self.manager.close()
