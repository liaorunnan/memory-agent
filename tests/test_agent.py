from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fakes import FakeLLM, tool_call_response

from memory_agent.agent import MemoryAgent
from memory_agent.exceptions import AgentLoopError
from memory_agent.llm import LLMResponse, ToolCall
from memory_agent.models import PERSONA_FIELD_LABELS, Persona


def test_agent_injects_persona_updates_redis_and_flushes_to_pg_on_end(stack: SimpleNamespace) -> None:
    stack.manager.create_core_memory("u1", Persona(summary="老用户", preferences=["喜欢简洁中文回答"]))
    llm = FakeLLM(
        [
            tool_call_response(
                "call_1",
                "core_memory_update",
                {
                    "summary": "资深后端工程师",
                    "append": {
                        "background": ["在深圳从事后端开发"],
                        "preferences": ["喜欢表格对比"],
                    },
                },
            ),
            LLMResponse(content="好的，已记住。"),
        ]
    )
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=3)
    session = agent.start_session("u1")

    answer = agent.chat(session, "我是在深圳做后端的，以后回答尽量用表格对比。")

    assert answer == "好的，已记住。"
    assert len(llm.calls) == 2

    # 第 1 次 LLM 调用：system prompt 必须包含完整人物画像分区（核心记忆每轮必注入）
    first_call = llm.calls[0]
    first_system = first_call["messages"][0]["content"]
    assert first_call["messages"][0]["role"] == "system"
    assert "### 画像摘要\n老用户" in first_system
    for label in PERSONA_FIELD_LABELS.values():
        assert f"### {label}" in first_system
    assert "- 喜欢简洁中文回答" in first_system
    assert "用户最新发言" in first_system
    # 工具集随请求一起提供给模型
    tool_names = {tool["function"]["name"] for tool in first_call["tools"]}
    assert {"core_memory_get", "core_memory_update", "recollection_search", "archive_search"} <= tool_names

    # 第 2 次 LLM 调用：工具结果回填，且 system prompt 已刷新为更新后的画像
    second_call = llm.calls[1]
    second_system = second_call["messages"][0]["content"]
    assert "资深后端工程师" in second_system
    assert "- 在深圳从事后端开发" in second_system
    assert "- 喜欢表格对比" in second_system
    tool_messages = [message for message in second_call["messages"] if message["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    tool_payload = json.loads(tool_messages[0]["content"])
    assert tool_payload["ok"] is True
    assert tool_payload["persona"]["summary"] == "资深后端工程师"
    assistant_tool_call = [
        message for message in second_call["messages"] if message["role"] == "assistant"
    ][-1]
    assert assistant_tool_call["tool_calls"][0]["function"]["name"] == "core_memory_update"

    # 会话未结束：Redis 工作副本已更新，PG 仍是旧版本
    assert stack.manager.get_session_persona(session.session_id).summary == "资深后端工程师"
    pg_inside = stack.manager.get_core_memory("u1")
    assert pg_inside.version == 1 and pg_inside.persona.summary == "老用户"

    # 本轮已自动归档完整对话（user + assistant），由后台队列异步完成
    agent.wait_for_memory(session.session_id, timeout=5)
    archived = {memory.role: memory.content for memory in stack.vector.archives.values()}
    assert archived == {
        "user": "我是在深圳做后端的，以后回答尽量用表格对比。",
        "assistant": "好的，已记住。",
    }

    # 会话结束：Redis 人物画像回写 PG
    ended = agent.end_session(session)
    assert ended.persona_flushed is True
    assert ended.core_version == 2
    assert ended.turns == 1
    pg_after = stack.manager.get_core_memory("u1")
    assert pg_after.version == 2
    assert pg_after.persona.summary == "资深后端工程师"
    assert pg_after.persona.background == ["在深圳从事后端开发"]
    assert pg_after.persona.preferences == ["喜欢简洁中文回答", "喜欢表格对比"]
    assert stack.working.get_working_persona("u1") is None


def test_agent_keeps_history_and_recalls_archived_conversation(stack: SimpleNamespace) -> None:
    llm = FakeLLM(
        [
            LLMResponse(content="收到，你在杭州做数据分析。"),
            tool_call_response("call_search", "archive_search", {"query": "杭州 数据分析", "top_k": 3}),
            LLMResponse(content="你之前说你在杭州做数据分析。"),
        ]
    )
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=3)
    session = agent.start_session("u2")

    assert agent.chat(session, "我在杭州做数据分析。") == "收到，你在杭州做数据分析。"
    # 后台录入完成后再发起下一轮，保证 archive_search 能检索到第一轮归档
    agent.wait_for_memory(session.session_id, timeout=5)
    assert agent.chat(session, "你还记得我做什么工作吗？") == "你之前说你在杭州做数据分析。"
    assert len(llm.calls) == 3

    # 第二轮：人物画像仍然每轮注入 system prompt；历史对话保留在上下文中
    messages = llm.calls[1]["messages"]
    assert messages[0]["role"] == "system"
    assert "### 画像摘要" in messages[0]["content"]
    assert messages[1:3] == [
        {"role": "user", "content": "我在杭州做数据分析。"},
        {"role": "assistant", "content": "收到，你在杭州做数据分析。"},
    ]
    assert messages[3] == {"role": "user", "content": "你还记得我做什么工作吗？"}

    # archive_search 工具结果回填到 LLM，包含第一轮原话
    tool_messages = [message for message in llm.calls[2]["messages"] if message["role"] == "tool"]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0]["content"])
    assert payload["count"] >= 1
    assert any("我在杭州做数据分析" in result["content"] for result in payload["results"])

    # 两轮对话共归档 4 条消息（后台队列异步写入）
    agent.wait_for_memory(session.session_id, timeout=5)
    assert len(stack.vector.archives) == 4


def test_agent_five_turns_trigger_recollection_summary(stack: SimpleNamespace) -> None:
    llm = FakeLLM([LLMResponse(content=f"回复{i}") for i in range(1, 7)])
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("u3")

    for index in range(1, 6):
        assert agent.chat(session, f"第{index}个话题") == f"回复{index}"
    agent.wait_for_memory(session.session_id, timeout=5)
    assert len(stack.summarizer.calls) == 1
    assert len(stack.vector.recollections) == 1
    assert len(stack.vector.archives) == 10
    assert stack.working.get_latest_summary("u3") is not None

    # 第 6 轮进入新窗口，不触发新总结
    agent.chat(session, "第6个话题")
    agent.wait_for_memory(session.session_id, timeout=5)
    assert len(stack.summarizer.calls) == 1
    buffer = stack.working.get_buffer(session.session_id)
    assert [turn.turn_index for turn in buffer] == [6]

    # 会话结束：对剩余的第 6 轮做收尾总结
    ended = agent.end_session(session)
    assert ended.turns == 6
    assert ended.final_recollection_id is not None
    assert len(stack.summarizer.calls) == 2
    assert [turn.turn_index for turn in stack.summarizer.calls[1][1]] == [6]


def test_agent_raises_when_tool_rounds_exhausted_and_does_not_archive(stack: SimpleNamespace) -> None:
    llm = FakeLLM(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="core_memory_get", arguments="{}")]),
            LLMResponse(tool_calls=[ToolCall(id="c2", name="core_memory_get", arguments="{}")]),
        ]
    )
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=1)
    session = agent.start_session("u4")

    with pytest.raises(AgentLoopError):
        agent.chat(session, "你好")

    assert len(stack.vector.archives) == 0
    assert stack.working.get_session(session.session_id).turn_count == 0


def test_agent_observer_emits_tool_and_turn_events(stack: SimpleNamespace) -> None:
    llm = FakeLLM(
        [
            tool_call_response("c1", "core_memory_get", {}),
            LLMResponse(content="完成"),
        ]
    )
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("obs")
    events: list[dict] = []

    reply = agent.chat(session, "看看画像", events.append)

    assert reply == "完成"
    types = [event["type"] for event in events]
    assert types == ["thinking", "tool_call", "tool_result", "thinking", "turn_queued"]
    assert events[1]["name"] == "core_memory_get"
    result_payload = json.loads(events[2]["result"])
    assert result_payload["persona"]["summary"] == ""
    assert events[-1]["turn_index"] == 1
    assert events[-1]["pending"] is True
    agent.wait_for_memory(session.session_id, timeout=5)
    assert len(stack.vector.archives) == 2


def test_agent_rejects_empty_message(stack: SimpleNamespace) -> None:
    agent = MemoryAgent(stack.manager, FakeLLM([]))
    session = agent.start_session("u5")
    with pytest.raises(ValueError):
        agent.chat(session, "   ")
    # 未产生任何 LLM 调用与归档
    assert len(stack.vector.archives) == 0


def test_agent_fast_path_answers_and_updates_persona_in_one_roundtrip(stack: SimpleNamespace) -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                content="你好周岚，我记住了：在成都做数据分析，回答保持简洁。",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="core_memory_update",
                        arguments=json.dumps(
                            {"summary": "周岚，在成都做数据分析；偏好简洁回答"},
                            ensure_ascii=False,
                        ),
                    )
                ],
            )
        ]
    )
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=3)
    session = agent.start_session("u_fast")
    events: list[dict] = []

    reply = agent.chat(session, "你好，我叫周岚，在成都做数据分析，回答保持简洁。", events.append)

    assert reply == "你好周岚，我记住了：在成都做数据分析，回答保持简洁。"
    # 同一条响应里的写入工具执行完成后直接收尾，不再发起第二次 LLM 调用
    assert len(llm.calls) == 1
    assert stack.manager.get_session_persona(session.session_id).summary == "周岚，在成都做数据分析；偏好简洁回答"
    assert [event["type"] for event in events] == ["thinking", "tool_call", "tool_result", "turn_queued"]
    assert events[1]["name"] == "core_memory_update"
    assert events[2]["name"] == "core_memory_update"
    assert json.loads(events[2]["result"])["ok"] is True
    assert events[-1]["turn_index"] == 1

    agent.wait_for_memory(session.session_id, timeout=5)
    archived = {memory.role: memory.content for memory in stack.vector.archives.values()}
    assert archived["user"] == "你好，我叫周岚，在成都做数据分析，回答保持简洁。"
    assert archived["assistant"] == "你好周岚，我记住了：在成都做数据分析，回答保持简洁。"


def test_agent_keeps_loop_when_tool_result_is_needed(stack: SimpleNamespace) -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                content="我来查一下。",
                tool_calls=[ToolCall(id="c1", name="archive_search", arguments='{"query": "上海 后端"}')],
            ),
            LLMResponse(content="你之前说在上海做后端。"),
        ]
    )
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=3)
    session = agent.start_session("u_need_result")

    reply = agent.chat(session, "我之前说我在哪里工作？")

    # 检索类工具需要结果才能回答，必须继续第二轮 LLM
    assert reply == "你之前说在上海做后端。"
    assert len(llm.calls) == 2
    tool_messages = [message for message in llm.calls[1]["messages"] if message["role"] == "tool"]
    assert len(tool_messages) == 1 and tool_messages[0]["tool_call_id"] == "c1"


def test_agent_keeps_loop_for_mixed_write_and_read_tools(stack: SimpleNamespace) -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                content="好的，我先更新画像再检索。",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="core_memory_update",
                        arguments=json.dumps({"summary": "喜欢检索验证"}, ensure_ascii=False),
                    ),
                    ToolCall(id="c2", name="recollection_search", arguments='{"query": "目标"}'),
                ],
            ),
            LLMResponse(content="你的目标是转岗大模型应用工程师。"),
        ]
    )
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=3)
    session = agent.start_session("u_mixed")

    reply = agent.chat(session, "我以后喜欢先检索验证。顺便问下我之前说的目标？")

    # 含只读检索工具，不能快速路径收尾
    assert reply == "你的目标是转岗大模型应用工程师。"
    assert len(llm.calls) == 2
    assert stack.manager.get_session_persona(session.session_id).summary == "喜欢检索验证"


def test_agent_falls_back_to_loop_when_write_tool_errors(stack: SimpleNamespace) -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                content="已经记下了。",
                tool_calls=[ToolCall(id="c1", name="core_memory_update", arguments="{}")],
            ),
            LLMResponse(content="抱歉，刚才写入画像失败了。"),
        ]
    )
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=3)
    session = agent.start_session("u_write_error")

    reply = agent.chat(session, "帮我记住：我喜欢表格。")

    # core_memory_update 参数无效返回 error -> 回到正常循环，让模型看到错误并修正答复
    assert reply == "抱歉，刚才写入画像失败了。"
    assert len(llm.calls) == 2
    tool_messages = [message for message in llm.calls[1]["messages"] if message["role"] == "tool"]
    assert "error" in json.loads(tool_messages[0]["content"])


def test_agent_executes_multiple_read_tools_in_one_round(stack: SimpleNamespace) -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="recollection_search", arguments='{"query": "目标"}'),
                    ToolCall(id="c2", name="archive_search", arguments='{"query": "目标"}'),
                ]
            ),
            LLMResponse(content="查到了，你想转岗大模型应用工程师。"),
        ]
    )
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=3)
    session = agent.start_session("u_parallel_read")
    events: list[dict] = []

    reply = agent.chat(session, "我之前说的目标是什么？", events.append)

    assert reply == "查到了，你想转岗大模型应用工程师。"
    assert len(llm.calls) == 2
    call_names = [event["name"] for event in events if event["type"] == "tool_call"]
    assert call_names == ["recollection_search", "archive_search"]
    tool_messages = [message for message in llm.calls[1]["messages"] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["c1", "c2"]
    assert all("error" not in json.loads(message["content"]) for message in tool_messages)
