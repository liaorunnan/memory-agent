from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fakes import FakeLLM, tool_call_response
from fastapi.testclient import TestClient

from memory_agent.agent import MemoryAgent
from memory_agent.config import Settings
from memory_agent.llm import LLMResponse
from memory_agent.server import create_app


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        event_name = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if event_name:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.fixture
def web(stack: SimpleNamespace):
    llm = FakeLLM()
    agent = MemoryAgent(stack.manager, llm, max_tool_rounds=3)
    settings = Settings(
        _env_file=None,
        llm_base_url="https://opencode.ai/inference/go/openai/v1",
        llm_model="deepseek-v4.1-flash",
        embedding_model="qwen3-embedding-8b",
        embedding_dim=1024,
    )
    app = create_app(agent=agent, settings=settings)
    try:
        with TestClient(app) as client:
            yield SimpleNamespace(
                client=client,
                llm=llm,
                agent=agent,
                manager=agent.manager,
                stack=stack,
                app=app,
            )
    finally:
        agent.close()


def wait_memory(web: SimpleNamespace, session_id: str) -> None:
    """等待后台记忆录入队列排空（测试中显式同步，主流程本身不等待）。"""
    web.agent.wait_for_memory(session_id, timeout=5)


def test_web_serves_ui_assets_and_health(web: SimpleNamespace) -> None:
    client = web.client
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "MemoryAgent" in resp.text
    assert "/static/app.js" in resp.text
    assert "/static/app.js?v=2" in resp.text
    app_resp = client.get("/static/app.js")
    assert app_resp.status_code == 200
    assert "no-cache" in app_resp.headers.get("cache-control", "")
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/favicon.svg").status_code == 200

    health = client.get("/api/health").json()
    assert health == {
        "status": "ok",
        "provider": "opencode",
        "llm_model": "deepseek-v4.1-flash",
        "embedding_model": "qwen3-embedding-8b",
        "embedding_dim": 1024,
        "recollection_window": 5,
    }


def test_stream_chat_tool_events_persona_search_and_end(web: SimpleNamespace) -> None:
    client, llm, manager, stack = web.client, web.llm, web.manager, web.stack

    created = client.post("/api/sessions", json={"user_id": "web_user"})
    assert created.status_code == 200
    data = created.json()
    sid = data["session_id"]
    assert data["user_id"] == "web_user"
    assert data["turn_count"] == 0
    assert data["window_progress"] == 0 and data["window_size"] == 5
    assert data["messages"] == []
    assert data["persona"]["summary"] == ""
    assert data["ended"] is False
    assert client.get("/api/sessions/not-exist").status_code == 404

    # 第 1 轮：模型调用 core_memory_update 更新画像，再给出最终回答
    llm.queue(
        tool_call_response(
            "call_mem",
            "core_memory_update",
            {
                "summary": "在上海做后端的工程师",
                "append": {"background": ["上海 · 后端开发"], "preferences": ["喜欢表格对比"]},
            },
        ),
        LLMResponse(content="好的，已记住：你在上海做后端开发，以后用表格对比回答。"),
    )
    resp = client.post(
        f"/api/sessions/{sid}/chat/stream",
        json={"message": "你好，我叫小林，在上海做后端开发，以后用表格对比回答。"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "status"
    for expected in ("tool_start", "tool_end", "final", "done"):
        assert expected in names
    assert (
        names.index("tool_start")
        < names.index("tool_end")
        < names.index("final")
        < names.index("done")
    )

    tool_start = next(payload for name, payload in events if name == "tool_start")
    assert tool_start["name"] == "core_memory_update"
    assert tool_start["label"] == "更新人物画像"
    assert tool_start["layer"] == "core"
    assert "在上海做后端的工程师" in tool_start["detail"]

    tool_end = next(payload for name, payload in events if name == "tool_end")
    assert tool_end["ok"] is True
    assert "Redis" in tool_end["summary"]

    final = next(payload for name, payload in events if name == "final")
    assert "表格对比" in final["content"]

    done = next(payload for name, payload in events if name == "done")
    assert done["turn_index"] == 1
    assert done["recollection_created"] is None
    assert done["memory_async"] is True
    assert isinstance(done["memory_pending"], int)
    assert done["turn_count"] == 1
    assert done["persona"]["summary"] == "在上海做后端的工程师"
    assert "喜欢表格对比" in done["persona_markdown"]

    # 后台队列异步完成：会话中人物画像只在 Redis 工作副本，PG 仍为初始版本
    wait_memory(web, sid)
    pg_inside = manager.get_core_memory("web_user")
    assert pg_inside.version == 1 and pg_inside.persona.is_empty()
    assert manager.get_session_persona(sid).summary == "在上海做后端的工程师"
    # 归档记忆由后台队列写入两条消息
    assert len(stack.vector.archives) == 2

    # 会话快照恢复：历史消息 + 人物画像 + 窗口进度 + 后台队列状态
    snapshot = client.get(f"/api/sessions/{sid}").json()
    assert [msg["role"] for msg in snapshot["messages"]] == ["user", "assistant"]
    assert snapshot["turn_count"] == 1 and snapshot["window_progress"] == 1
    assert snapshot["memory_pending"] == 0 and snapshot["memory_error"] is None
    assert snapshot["persona"]["summary"] == "在上海做后端的工程师"

    # 记忆检索：归档原话命中，暂无回溯记忆
    found = client.post(
        f"/api/sessions/{sid}/search",
        json={"layer": "archive", "query": "上海 后端 表格对比", "top_k": 3},
    )
    assert found.status_code == 200
    found_data = found.json()
    assert found_data["count"] >= 1
    assert all(item["score"] >= 0 for item in found_data["results"])
    assert any("上海做后端" in item["content"] for item in found_data["results"])
    assert all(
        "created_at_text" in item and "+08:00（周" in item["created_at_text"]
        for item in found_data["results"]
    )

    empty = client.post(
        f"/api/sessions/{sid}/search", json={"layer": "recollection", "query": "上海"}
    ).json()
    assert empty["count"] == 0 and empty["results"] == []

    # 校验
    assert client.post(f"/api/sessions/{sid}/search", json={"layer": "bad", "query": "x"}).status_code == 422
    assert (
        client.post(f"/api/sessions/{sid}/search", json={"layer": "archive", "query": "   "}).status_code
        == 400
    )
    assert client.post(f"/api/sessions/{sid}/chat", json={"message": "   "}).status_code == 400

    # 结束会话：Redis 人物画像回写 PG、剩余轮次收尾总结、清理工作区
    ended = client.post(f"/api/sessions/{sid}/end")
    assert ended.status_code == 200
    ended_data = ended.json()
    assert ended_data["turns"] == 1
    assert ended_data["persona_flushed"] is True
    assert ended_data["core_version"] == 2
    assert ended_data["final_recollection_id"] is not None
    pg_after = manager.get_core_memory("web_user")
    assert pg_after.version == 2 and pg_after.persona.summary == "在上海做后端的工程师"
    assert manager.get_recollection(ended_data["final_recollection_id"]) is not None

    # 会话结束后资源不可用
    assert client.get(f"/api/sessions/{sid}").status_code == 404
    assert client.post(f"/api/sessions/{sid}/end").status_code == 404
    assert client.post(f"/api/sessions/{sid}/chat/stream", json={"message": "hi"}).status_code == 404
    assert (
        client.post(f"/api/sessions/{sid}/search", json={"layer": "archive", "query": "上海"}).status_code
        == 404
    )


def test_non_stream_chat_five_turns_trigger_recollection_and_search(web: SimpleNamespace) -> None:
    client, llm, stack = web.client, web.llm, web.stack
    sid = client.post("/api/sessions", json={"user_id": "loop_user"}).json()["session_id"]

    for index in range(1, 6):
        llm.queue(LLMResponse(content=f"这是第{index}轮的回答：我们聊了话题{index}。"))
        resp = client.post(f"/api/sessions/{sid}/chat", json={"message": f"第{index}个话题，关键词 Milvus"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["reply"].startswith(f"这是第{index}轮的回答")
        assert body["turn_index"] == index
        assert body["recollection_created"] is None
        assert body["memory_async"] is True
        assert body["session"]["turn_count"] == index
        assert body["tools"] == []
        # 主流程不等待记忆录入；测试在轮询前显式等待后台队列
        wait_memory(web, sid)
        snap = client.get(f"/api/sessions/{sid}").json()
        assert snap["window_progress"] == (0 if index == 5 else index)
        assert snap["memory_pending"] == 0 and snap["turn_count"] == index

    assert len(stack.summarizer.calls) == 1
    assert len(stack.vector.recollections) == 1
    assert len(stack.vector.archives) == 10

    res = client.post(
        f"/api/sessions/{sid}/search",
        json={"layer": "recollection", "query": "话题 Milvus", "top_k": 3},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["count"] == 1
    item = payload["results"][0]
    assert item["turn_start"] == 1 and item["turn_end"] == 5
    assert item["summary"]
    assert "+08:00（周" in item["created_at_text"]

    assert client.post("/api/sessions/no-such/chat", json={"message": "hi"}).status_code == 404


def test_new_session_for_same_user_auto_ends_previous_and_flushes_persona(web: SimpleNamespace) -> None:
    client, manager = web.client, web.manager
    first = client.post("/api/sessions", json={"user_id": "same_user"}).json()
    sid1 = first["session_id"]
    manager.update_session_persona(sid1, summary="旧会话里更新的画像")

    second = client.post("/api/sessions", json={"user_id": "same_user"}).json()
    sid2 = second["session_id"]
    assert sid2 != sid1
    assert second["core_version"] == 2
    assert second["persona"]["summary"] == "旧会话里更新的画像"
    pg_row = manager.get_core_memory("same_user")
    assert pg_row.version == 2 and pg_row.persona.summary == "旧会话里更新的画像"
    assert client.get(f"/api/sessions/{sid1}").status_code == 404
    assert client.get(f"/api/sessions/{sid2}").status_code == 200

    # 其他用户不受影响
    other = client.post("/api/sessions", json={"user_id": "other_user"}).json()
    assert other["session_id"] != sid2
    assert client.get(f"/api/sessions/{sid2}").status_code == 200

    # 空用户 ID 拒绝
    assert client.post("/api/sessions", json={"user_id": "   "}).status_code == 400


def test_stream_error_event_keeps_session_usable(web: SimpleNamespace) -> None:
    client, llm = web.client, web.llm
    sid = client.post("/api/sessions", json={"user_id": "err_user"}).json()["session_id"]

    # FakeLLM 队列为空 -> 抛异常 -> SSE error 事件
    resp = client.post(f"/api/sessions/{sid}/chat/stream", json={"message": "你好"})
    assert resp.status_code == 200
    events = parse_sse(resp.text)
    error_events = [payload for name, payload in events if name == "error"]
    assert len(error_events) == 1
    assert "AssertionError" in error_events[0]["message"]
    assert not any(name == "done" for name, _ in events)

    # 失败的轮次不归档、不推进计数；会话可继续使用
    snapshot = client.get(f"/api/sessions/{sid}").json()
    assert snapshot["turn_count"] == 0 and snapshot["messages"] == []
    assert len(web.stack.vector.archives) == 0

    llm.queue(LLMResponse(content="恢复正常"))
    resp2 = client.post(f"/api/sessions/{sid}/chat", json={"message": "再试一次"})
    assert resp2.status_code == 200
    assert resp2.json()["reply"] == "恢复正常"
    assert resp2.json()["turn_index"] == 1
