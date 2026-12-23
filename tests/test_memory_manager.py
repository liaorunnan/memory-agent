from __future__ import annotations

from types import SimpleNamespace

import pytest

from memory_agent.exceptions import CoreMemoryExistsError, SessionNotFoundError, SummarizationError
from memory_agent.memory_manager import MemoryManager
from memory_agent.models import (
    MAX_ARCHIVE_CONTENT_CHARS,
    MAX_RECOLLECTION_SUMMARY_CHARS,
    Persona,
)


def _record_turns(manager: MemoryManager, session_id: str, start: int, end: int, prefix: str = "话题"):
    results = []
    for index in range(start, end + 1):
        results.append(
            manager.record_turn(
                session_id,
                f"{prefix}用户第{index}轮",
                f"{prefix}助手第{index}轮",
            )
        )
    return results


def test_start_session_new_user_creates_pg_row_and_redis_copy(stack: SimpleNamespace) -> None:
    manager = stack.manager
    assert manager.get_core_memory("u1") is None

    result = manager.start_session("u1")

    assert result.core_version == 1
    assert result.persona.is_empty()
    assert result.previous_summary is None
    pg = manager.get_core_memory("u1")
    assert pg is not None and pg.version == 1
    assert stack.working.get_working_persona("u1") == pg.persona
    session = stack.working.get_session(result.session_id)
    assert session is not None
    assert session.user_id == "u1" and session.turn_count == 0 and session.persona_dirty is False


def test_start_session_loads_pg_as_truth_and_overwrites_stale_redis(stack: SimpleNamespace) -> None:
    manager = stack.manager
    manager.create_core_memory(
        "u1",
        Persona(summary="PG 权威版本", preferences=["中文"]),
    )
    stack.working.set_working_persona("u1", Persona(summary="Redis 里的旧脏副本"), 60)

    result = manager.start_session("u1")

    assert result.persona.summary == "PG 权威版本"
    assert result.core_version == 1
    assert stack.working.get_working_persona("u1").summary == "PG 权威版本"
    assert stack.working.get_latest_summary("u1") is None


def test_core_memory_crud_directly(stack: SimpleNamespace) -> None:
    manager = stack.manager
    created = manager.create_core_memory("u1", {"summary": "创建版", "goals": ["目标A"]})
    assert created.version == 1
    assert created.persona.goals == ["目标A"]

    with pytest.raises(CoreMemoryExistsError):
        manager.create_core_memory("u1", Persona(summary="重复"))

    updated = manager.update_core_memory("u1", Persona(summary="覆盖版"))
    assert updated.version == 2
    assert manager.get_core_memory("u1").persona.summary == "覆盖版"

    assert manager.delete_core_memory("u1") is True
    assert manager.get_core_memory("u1") is None
    assert manager.delete_core_memory("u1") is False


def test_persona_updates_live_in_redis_and_flushes_to_pg_on_end(stack: SimpleNamespace) -> None:
    manager = stack.manager
    started = manager.start_session("u1")
    sid = started.session_id

    updated = manager.update_session_persona(
        sid,
        summary="资深后端工程师",
        append={"background": ["在上海工作"], "preferences": ["简洁", "表格对比"]},
        remove={"preferences": ["冗长"]},
    )

    assert updated.summary == "资深后端工程师"
    assert stack.working.get_working_persona("u1").summary == "资深后端工程师"
    assert stack.working.get_session(sid).persona_dirty is True
    # 会话未结束，PG 仍是旧版本
    pg_inside = manager.get_core_memory("u1")
    assert pg_inside.version == 1 and pg_inside.persona.is_empty()

    ended = manager.end_session(sid)

    assert ended.persona_flushed is True
    assert ended.core_version == 2
    assert ended.turns == 0
    assert ended.final_recollection_id is None
    pg_after = manager.get_core_memory("u1")
    assert pg_after.version == 2
    assert pg_after.persona.summary == "资深后端工程师"
    assert pg_after.persona.background == ["在上海工作"]
    assert pg_after.persona.preferences == ["简洁", "表格对比"]
    assert stack.working.get_working_persona("u1") is None
    assert stack.working.get_session(sid) is None

    with pytest.raises(SessionNotFoundError):
        manager.end_session(sid)


def test_end_session_without_persona_change_does_not_bump_pg_version(stack: SimpleNamespace) -> None:
    manager = stack.manager
    started = manager.start_session("u2")
    manager.record_turn(started.session_id, "你好", "你好，有什么可以帮你？")

    ended = manager.end_session(started.session_id)

    assert ended.persona_flushed is False
    assert ended.core_version is None
    assert ended.turns == 1
    # 未 dirty 时，剩余 1 轮在结束时做收尾总结
    assert ended.final_recollection_id is not None
    assert manager.get_core_memory("u2").version == 1
    assert stack.working.get_working_persona("u2") is None
    assert stack.working.get_session(started.session_id) is None


def test_record_turn_archives_and_summarizes_every_five_turns(stack: SimpleNamespace) -> None:
    manager = stack.manager
    sid = manager.start_session("u3").session_id

    # 第 1~4 轮：归档 + 缓冲，不触发回溯总结
    for index in range(1, 5):
        result = manager.record_turn(sid, f"话题用户第{index}轮", f"话题助手第{index}轮")
        assert result.turn_index == index
        assert result.archive_ids == [f"{sid}:{index:04d}:user", f"{sid}:{index:04d}:assistant"]
        assert result.recollection_ids == []
    assert len(stack.summarizer.calls) == 0
    assert len(stack.vector.recollections) == 0
    assert len(stack.vector.archives) == 8
    assert [turn.turn_index for turn in stack.working.get_buffer(sid)] == [1, 2, 3, 4]

    # 第 5 轮：触发回溯总结（上一轮总结为空 + 最近 5 轮）
    fifth = manager.record_turn(sid, "话题用户第5轮", "话题助手第5轮")
    assert len(fifth.recollection_ids) == 1
    assert len(stack.summarizer.calls) == 1
    previous, turns = stack.summarizer.calls[0]
    assert previous is None
    assert [turn.turn_index for turn in turns] == [1, 2, 3, 4, 5]
    first_rec = stack.vector.recollections[fifth.recollection_ids[0]]
    assert (first_rec.turn_start, first_rec.turn_end) == (1, 5)
    assert first_rec.session_id == sid and first_rec.user_id == "u3"
    assert stack.working.get_buffer(sid) == []
    assert stack.working.get_latest_summary("u3") == first_rec.summary

    # 归档内容完整（user/assistant 两条，可精确取回）
    user_archive = manager.get_archive(f"{sid}:0005:user")
    assistant_archive = manager.get_archive(f"{sid}:0005:assistant")
    assert user_archive.content == "话题用户第5轮" and user_archive.role == "user"
    assert assistant_archive.content == "话题助手第5轮" and assistant_archive.role == "assistant"
    assert len(stack.vector.archives) == 10

    # 第 6~10 轮：第 10 轮以上一条总结为基础续写
    _record_turns(manager, sid, 6, 9)
    assert len(stack.summarizer.calls) == 1
    tenth = manager.record_turn(sid, "话题用户第10轮", "话题助手第10轮")
    assert len(tenth.recollection_ids) == 1
    assert len(stack.summarizer.calls) == 2
    previous2, turns2 = stack.summarizer.calls[1]
    assert previous2 == first_rec.summary
    assert [turn.turn_index for turn in turns2] == [6, 7, 8, 9, 10]
    second_rec = stack.vector.recollections[tenth.recollection_ids[0]]
    assert (second_rec.turn_start, second_rec.turn_end) == (6, 10)
    assert stack.working.get_latest_summary("u3") == second_rec.summary

    # 检索：只返回本用户数据；归档可搜到原话，回溯可搜到摘要
    archive_hits = manager.search_archive("u3", "话题用户第7轮", top_k=3)
    assert archive_hits
    assert "话题用户第7轮" in archive_hits[0].memory.content
    assert archive_hits[0].score > 0
    assert manager.search_archive("other-user", "话题用户第7轮") == []

    recol_hits = manager.search_recollection("u3", second_rec.summary, top_k=2)
    assert recol_hits
    assert recol_hits[0].memory.id == second_rec.id
    assert manager.search_recollection("other-user", second_rec.summary) == []


def test_end_session_summarizes_partial_buffer_when_enabled(stack: SimpleNamespace) -> None:
    manager = stack.manager
    sid = manager.start_session("u4").session_id
    _record_turns(manager, sid, 1, 7)
    assert len(stack.summarizer.calls) == 1
    assert [turn.turn_index for turn in stack.working.get_buffer(sid)] == [6, 7]

    ended = manager.end_session(sid)

    assert ended.turns == 7
    assert ended.final_recollection_id is not None
    assert len(stack.summarizer.calls) == 2
    previous2, turns2 = stack.summarizer.calls[1]
    assert previous2 == stack.vector.recollections[next(iter(stack.vector.recollections))].summary
    assert [turn.turn_index for turn in turns2] == [6, 7]
    final_rec = stack.vector.recollections[ended.final_recollection_id]
    assert (final_rec.turn_start, final_rec.turn_end) == (6, 7)
    assert stack.working.get_buffer(sid) == []
    assert stack.working.get_session(sid) is None


def test_end_session_does_not_summarize_partial_buffer_when_disabled(stack: SimpleNamespace) -> None:
    manager = MemoryManager(
        core_store=stack.core,
        working_store=stack.working,
        vector_store=stack.vector,
        embedder=stack.embedder,
        summarizer=stack.summarizer,
        recollection_window=5,
        summary_on_end=False,
    )
    sid = manager.start_session("u5").session_id
    _record_turns(manager, sid, 1, 7)
    assert len(stack.summarizer.calls) == 1

    ended = manager.end_session(sid)

    assert ended.turns == 7
    assert ended.final_recollection_id is None
    assert len(stack.summarizer.calls) == 1
    assert len(stack.vector.recollections) == 1
    assert stack.working.get_buffer(sid) == []
    assert stack.working.get_session(sid) is None


def test_previous_summary_falls_back_to_milvus_when_redis_cache_missing(stack: SimpleNamespace) -> None:
    manager = stack.manager
    sid = manager.start_session("u6").session_id
    _record_turns(manager, sid, 1, 5)
    first_summary = stack.working.get_latest_summary("u6")
    assert first_summary

    # 模拟 Redis 最近总结缓存丢失：下一次总结应从 Milvus 最新一条回溯记忆回填
    stack.working.summaries.clear()
    _record_turns(manager, sid, 6, 10)
    assert len(stack.summarizer.calls) == 2
    assert stack.summarizer.calls[1][0] == first_summary
    latest = stack.working.get_latest_summary("u6")
    assert latest and latest != first_summary

    # 新会话的 previous_summary 同样可回退读取 Milvus
    stack.working.summaries.clear()
    restarted = manager.start_session("u6")
    assert restarted.previous_summary == latest
    assert stack.working.get_latest_summary("u6") == latest


def test_recollection_and_archive_crud_with_ownership(stack: SimpleNamespace) -> None:
    manager = stack.manager

    rec = manager.save_recollection(
        user_id="alice",
        session_id="s1",
        summary="阶段总结：讨论了 Milvus 向量检索",
        turn_start=1,
        turn_end=5,
    )
    assert manager.get_recollection(rec.id).summary == rec.summary
    assert [hit.memory.id for hit in manager.search_recollection("alice", "Milvus 向量检索")] == [rec.id]
    assert manager.search_recollection("bob", "Milvus 向量检索") == []

    # 改：更新回溯记忆摘要并重新向量化，同时同步「上一轮总结」缓存
    updated_rec = manager.update_recollection(rec.id, summary="阶段总结：讨论了 Milvus 向量检索与 HNSW 索引")
    assert updated_rec.id == rec.id and updated_rec.summary.endswith("HNSW 索引")
    assert manager.get_recollection(rec.id).summary == updated_rec.summary
    assert stack.working.get_latest_summary("alice") == updated_rec.summary
    with pytest.raises(ValueError):
        manager.update_recollection(rec.id, turn_start=9, turn_end=2)

    arc_alice = manager.append_archive(
        user_id="alice", session_id="s1", turn_index=1, role="user", content="我喜欢 Milvus"
    )
    arc_bob = manager.append_archive(
        user_id="bob", session_id="s2", turn_index=1, role="user", content="我喜欢 Milvus"
    )
    hits = manager.search_archive("alice", "Milvus")
    assert [hit.memory.id for hit in hits] == [arc_alice.id]
    # 改：更新归档消息并重新向量化
    updated_arc = manager.update_archive(arc_alice.id, content="我喜欢 Milvus 向量数据库")
    assert updated_arc.id == arc_alice.id
    assert manager.get_archive(arc_alice.id).content == "我喜欢 Milvus 向量数据库"
    assert stack.vector.archive_vectors[arc_alice.id] == stack.embedder.embed("我喜欢 Milvus 向量数据库")
    # session_id 过滤
    assert manager.search_archive("alice", "Milvus", session_id="s1")
    assert manager.search_archive("alice", "Milvus", session_id="s2") == []

    # 跨用户删除被拒绝
    with pytest.raises(PermissionError):
        manager.delete_recollection(rec.id, user_id="bob")
    with pytest.raises(PermissionError):
        manager.delete_archive(arc_alice.id, user_id="bob")
    assert manager.get_recollection(rec.id) is not None
    assert manager.get_archive(arc_alice.id) is not None

    # 本人删除成功；重复删除返回 False
    assert manager.delete_recollection(rec.id, user_id="alice") is True
    assert manager.get_recollection(rec.id) is None
    assert manager.delete_recollection(rec.id, user_id="alice") is False
    assert manager.delete_archive(arc_alice.id, user_id="alice") is True
    assert manager.get_archive(arc_alice.id) is None
    assert manager.delete_archive(arc_alice.id, user_id="alice") is False
    # bob 的数据未受影响
    assert manager.get_archive(arc_bob.id) is not None

    with pytest.raises(ValueError):
        manager.search_archive("alice", "x", top_k=0)
    with pytest.raises(ValueError):
        manager.search_recollection("alice", "   ")
    assert len(manager.search_recollection("alice", "x", top_k=None) or []) == 0


def test_recollection_progress_reports_buffer_window(stack: SimpleNamespace) -> None:
    manager = stack.manager
    sid = manager.start_session("progress-user").session_id
    assert manager.get_recollection_progress(sid) == (0, 5)

    _record_turns(manager, sid, 1, 4)
    assert manager.get_recollection_progress(sid) == (4, 5)
    manager.record_turn(sid, "第五轮", "回复五")
    assert manager.get_recollection_progress(sid) == (0, 5)
    manager.record_turn(sid, "第六轮", "回复六")
    assert manager.get_recollection_progress(sid) == (1, 5)

    with pytest.raises(SessionNotFoundError):
        manager.get_recollection_progress("missing-session")


def test_long_summary_and_long_archive_are_truncated_safely(stack: SimpleNamespace) -> None:
    manager = stack.manager
    rec = manager.save_recollection(
        user_id="u1",
        session_id="s1",
        summary="长" * (MAX_RECOLLECTION_SUMMARY_CHARS + 100),
        turn_start=1,
        turn_end=1,
    )
    assert len(rec.summary) == MAX_RECOLLECTION_SUMMARY_CHARS
    assert rec.summary.endswith("…")

    arc = manager.append_archive(
        user_id="u1",
        session_id="s1",
        turn_index=1,
        role="assistant",
        content="字" * (MAX_ARCHIVE_CONTENT_CHARS + 100),
    )
    assert len(arc.content) == MAX_ARCHIVE_CONTENT_CHARS
    assert arc.content.endswith("…")


def test_missing_summarizer_raises_when_window_is_reached(stack: SimpleNamespace) -> None:
    manager = MemoryManager(
        core_store=stack.core,
        working_store=stack.working,
        vector_store=stack.vector,
        embedder=stack.embedder,
        summarizer=None,
        recollection_window=2,
        summary_on_end=False,
    )
    sid = manager.start_session("u7").session_id
    manager.record_turn(sid, "第一轮", "回复一")
    with pytest.raises(SummarizationError):
        manager.record_turn(sid, "第二轮", "回复二")
    # 归档与计数不受影响，修复配置后可继续
    assert manager.get_session(sid).turn_count == 2
    assert len(stack.vector.archives) == 4
