from __future__ import annotations

import json
from types import SimpleNamespace

from fakes import FakeLLM, tool_call_response
from fastapi.testclient import TestClient

from memory_agent.agent import MemoryAgent
from memory_agent.config import Settings
from memory_agent.llm import LLMResponse, OpenAIChatClient
from memory_agent.server import create_app


class FakeStreamingLLM(FakeLLM):
    """在 FakeLLM 基础上模拟流式输出：最终回答按片段触发 on_delta。"""

    def __init__(self, responses: list[LLMResponse] | None = None, *, chunk_size: int = 2) -> None:
        super().__init__(responses)
        self.chunk_size = chunk_size
        self.stream_calls = 0

    def stream_chat(self, messages, tools=None, on_delta=None):
        self.stream_calls += 1
        response = self.chat(messages, tools=tools)
        if not response.tool_calls and on_delta is not None:
            text = response.content
            for index in range(0, len(text), self.chunk_size):
                on_delta(text[index : index + self.chunk_size])
        return response


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        name = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if name:
            events.append((name, json.loads("\n".join(data_lines))))
    return events


def test_openai_stream_chat_aggregates_content_and_tool_call_deltas() -> None:
    client = OpenAIChatClient(
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
        model="test-model",
    )
    captured_kwargs: dict = {}
    stream = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="你", tool_calls=None))]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="好", tool_calls=None))]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_1",
                                function=SimpleNamespace(
                                    name="core_memory_update",
                                    arguments='{"summary":',
                                ),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments='"测试"}'),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(choices=[]),
    ]

    def fake_create(**kwargs):
        captured_kwargs.update(kwargs)
        return iter(stream)

    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    deltas: list[str] = []
    tools = [
        {
            "type": "function",
            "function": {"name": "core_memory_update", "parameters": {"type": "object"}},
        }
    ]
    result = client.stream_chat([{"role": "user", "content": "hi"}], tools=tools, on_delta=deltas.append)

    assert captured_kwargs["stream"] is True
    assert captured_kwargs["tools"] == tools and captured_kwargs["tool_choice"] == "auto"
    assert deltas == ["你", "好"]
    assert result.content == "你好"
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.id == "call_1"
    assert call.name == "core_memory_update"
    assert call.arguments == '{"summary":"测试"}'


def test_agent_streams_delta_events_before_returning(stack: SimpleNamespace) -> None:
    llm = FakeStreamingLLM([LLMResponse(content="你好，世界！")], chunk_size=2)
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("stream_user")
    events: list[dict] = []
    try:
        reply = agent.chat(session, "打个招呼", events.append)
        assert reply == "你好，世界！"
        assert llm.stream_calls == 1
        types = [event["type"] for event in events]
        delta_events = [event for event in events if event["type"] == "delta"]
        assert "".join(event["content"] for event in delta_events) == reply
        assert len(delta_events) >= 2
        assert types.index("delta") < types.index("turn_queued")
        assert events[-1]["type"] == "turn_queued" and events[-1]["pending"] is True
        agent.wait_for_memory(session.session_id, timeout=5)
        assert len(stack.vector.archives) == 2
    finally:
        agent.close()


def test_agent_streams_final_round_after_tool_call(stack: SimpleNamespace) -> None:
    llm = FakeStreamingLLM(
        [
            tool_call_response("call_1", "core_memory_update", {"summary": "流式画像"}),
            LLMResponse(content="已更新画像。"),
        ],
        chunk_size=2,
    )
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("stream_tool_user")
    events: list[dict] = []
    try:
        reply = agent.chat(session, "更新画像", events.append)
        assert reply == "已更新画像。"
        delta_events = [event for event in events if event["type"] == "delta"]
        assert "".join(event["content"] for event in delta_events) == reply
        types = [event["type"] for event in events]
        assert types.index("tool_result") < types.index("delta") < types.index("turn_queued")
        assert stack.manager.get_session_persona(session.session_id).summary == "流式画像"
    finally:
        agent.close()


def test_sse_stream_emits_delta_events_in_order(stack: SimpleNamespace) -> None:
    llm = FakeStreamingLLM([LLMResponse(content="流式首字测试回复")], chunk_size=2)
    agent = MemoryAgent(stack.manager, llm)
    app = create_app(agent=agent, settings=Settings(_env_file=None))
    try:
        with TestClient(app) as client:
            sid = client.post("/api/sessions", json={"user_id": "sse_stream_user"}).json()["session_id"]
            resp = client.post(
                f"/api/sessions/{sid}/chat/stream", json={"message": "开始流式"}
            )
            assert resp.status_code == 200
            events = parse_sse(resp.text)
            names = [name for name, _ in events]
            assert names[0] == "status"
            assert "delta" in names and "final" in names and "done" in names
            assert names.index("delta") < names.index("final") < names.index("done")
            deltas = [data["content"] for name, data in events if name == "delta"]
            final = next(data for name, data in events if name == "final")
            done = next(data for name, data in events if name == "done")
            assert "".join(deltas) == final["content"] == "流式首字测试回复"
            assert len(deltas) >= 2
            assert done["memory_async"] is True and done["recollection_created"] is None
            agent.wait_for_memory(sid, timeout=5)
            snap = client.get(f"/api/sessions/{sid}").json()
            assert snap["memory_pending"] == 0 and snap["turn_count"] == 1
    finally:
        agent.close()
