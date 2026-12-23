from __future__ import annotations

import json
from types import SimpleNamespace

from memory_agent.models import Persona
from memory_agent.tools import TOOL_SCHEMAS, MemoryToolbox


def test_tool_schemas_cover_three_memory_layers() -> None:
    names = {tool["function"]["name"] for tool in TOOL_SCHEMAS}
    assert names == {
        "core_memory_get",
        "core_memory_update",
        "recollection_search",
        "recollection_save",
        "recollection_delete",
        "archive_search",
        "archive_delete",
    }
    for tool in TOOL_SCHEMAS:
        assert tool["type"] == "function"
        function = tool["function"]
        assert function["description"]
        assert function["parameters"]["type"] == "object"


def test_toolbox_core_memory_get_and_update(stack: SimpleNamespace) -> None:
    session = stack.manager.start_session("u1")
    toolbox = MemoryToolbox(stack.manager, session.session_id, "u1")

    initial = json.loads(toolbox.dispatch("core_memory_get", "{}"))
    assert initial["user_id"] == "u1"
    assert initial["source"] == "redis_working_copy"
    assert initial["persona"]["summary"] == ""

    updated = json.loads(
        toolbox.dispatch(
            "core_memory_update",
            json.dumps(
                {
                    "summary": "前端工程师",
                    "append": {"background": ["上海"], "preferences": ["简洁回答"]},
                },
                ensure_ascii=False,
            ),
        )
    )
    assert updated["ok"] is True
    assert updated["persona"]["summary"] == "前端工程师"
    assert updated["persona"]["background"] == ["上海"]

    after = json.loads(toolbox.dispatch("core_memory_get", "{}"))
    assert after["persona"]["preferences"] == ["简洁回答"]

    # 删除条目
    removed = json.loads(
        toolbox.dispatch(
            "core_memory_update",
            json.dumps({"remove": {"preferences": ["简洁回答"]}}, ensure_ascii=False),
        )
    )
    assert removed["persona"]["preferences"] == []
    # 会话内只更新 Redis，PG 不变
    assert stack.manager.get_core_memory("u1").persona.summary == ""


def test_toolbox_returns_error_json_for_invalid_calls(stack: SimpleNamespace) -> None:
    session = stack.manager.start_session("u1")
    toolbox = MemoryToolbox(stack.manager, session.session_id, "u1")

    assert "error" in json.loads(toolbox.dispatch("not_a_tool", "{}"))
    assert "error" in json.loads(toolbox.dispatch("core_memory_update", "{bad json"))
    assert "error" in json.loads(toolbox.dispatch("core_memory_update", "[]"))
    assert "error" in json.loads(toolbox.dispatch("core_memory_update", "{}"))
    assert "error" in json.loads(toolbox.dispatch("core_memory_update", '{"foo": 1}'))
    assert "error" in json.loads(
        toolbox.dispatch("core_memory_update", json.dumps({"append": {"unknown": ["x"]}}))
    )
    assert "error" in json.loads(toolbox.dispatch("recollection_search", "{}"))
    assert "error" in json.loads(toolbox.dispatch("archive_search", '{"query": "  "}'))
    assert "error" in json.loads(toolbox.dispatch("recollection_search", '{"query": "x", "top_k": "3"}'))
    # 出错不会污染会话状态
    assert stack.manager.get_core_memory("u1").persona.is_empty()


def test_toolbox_recollection_save_search_delete_with_ownership(stack: SimpleNamespace) -> None:
    stack.manager.create_core_memory("other", Persona(summary="别人"))
    other_session = stack.manager.start_session("other")
    other_toolbox = MemoryToolbox(stack.manager, other_session.session_id, "other")
    other_saved = json.loads(
        other_toolbox.dispatch("recollection_save", json.dumps({"summary": "别人的私有总结"}))
    )
    other_rec_id = other_saved["memory_id"]
    assert stack.manager.get_recollection(other_rec_id).turn_start == 1

    session = stack.manager.start_session("u1")
    toolbox = MemoryToolbox(stack.manager, session.session_id, "u1")

    # 手动保存一条回溯记忆（会话尚无轮次 -> 1~1）
    saved = json.loads(
        toolbox.dispatch(
            "recollection_save",
            json.dumps({"summary": "用户正在学习向量数据库 Milvus"}, ensure_ascii=False),
        )
    )
    assert saved["ok"] is True
    assert saved["turn_start"] == 1 and saved["turn_end"] == 1
    rec_id = saved["memory_id"]
    assert stack.manager.get_recollection(rec_id) is not None

    # 检索只返回自己的数据
    found = json.loads(
        toolbox.dispatch(
            "recollection_search",
            json.dumps({"query": "Milvus 向量数据库", "top_k": 3}, ensure_ascii=False),
        )
    )
    assert found["count"] == 1
    assert found["results"][0]["memory_id"] == rec_id
    assert "score" in found["results"][0]

    # 不能删除别人的记忆
    denied = json.loads(toolbox.dispatch("recollection_delete", json.dumps({"memory_id": other_rec_id})))
    assert "error" in denied and "无权" in denied["error"]
    assert stack.manager.get_recollection(other_rec_id) is not None

    # 删除自己的记忆
    deleted = json.loads(toolbox.dispatch("recollection_delete", json.dumps({"memory_id": rec_id})))
    assert deleted["deleted"] is True
    again = json.loads(toolbox.dispatch("recollection_delete", json.dumps({"memory_id": rec_id})))
    assert again["deleted"] is False


def test_toolbox_archive_search_and_delete(stack: SimpleNamespace) -> None:
    session = stack.manager.start_session("u1")
    toolbox = MemoryToolbox(stack.manager, session.session_id, "u1")
    # 记录两轮，自动归档
    stack.manager.record_turn(session.session_id, "我上周去了成都看熊猫", "听起来很有趣！")
    stack.manager.record_turn(session.session_id, "我打算下个月去北京出差", "祝你出差顺利。")

    found = json.loads(
        toolbox.dispatch(
            "archive_search",
            json.dumps({"query": "去成都看熊猫", "top_k": 2}, ensure_ascii=False),
        )
    )
    assert found["count"] == 2
    top = found["results"][0]
    assert "成都" in top["content"]
    assert top["memory_id"].endswith(":user") and top["role"] == "user"
    assert set(top) >= {"memory_id", "role", "content", "truncated", "turn_index", "session_id", "score"}

    # 用 session_id 检索
    found_by_session = json.loads(
        toolbox.dispatch(
            "archive_search",
            json.dumps({"query": "成都", "session_id": session.session_id}, ensure_ascii=False),
        )
    )
    assert found_by_session["count"] >= 1

    deleted = json.loads(toolbox.dispatch("archive_delete", json.dumps({"memory_id": top["memory_id"]})))
    assert deleted["deleted"] is True
    assert stack.manager.get_archive(top["memory_id"]) is None

    # 超长内容在工具结果中被裁剪并标记 truncated
    long_archive = stack.manager.append_archive(
        user_id="u1",
        session_id=session.session_id,
        turn_index=99,
        role="assistant",
        content="长" * 2000,
    )
    found_long = json.loads(
        toolbox.dispatch("archive_search", json.dumps({"query": "长" * 10, "top_k": 1}))
    )
    assert found_long["results"][0]["memory_id"] == long_archive.id
    assert found_long["results"][0]["truncated"] is True
    assert len(found_long["results"][0]["content"]) <= 1200
