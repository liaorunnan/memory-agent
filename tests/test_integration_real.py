from __future__ import annotations

import os
import uuid

import pytest
import redis as redis_lib
from fakes import FakeEmbedder, FakeSummarizer
from pymilvus import MilvusClient

from memory_agent.memory_manager import MemoryManager
from memory_agent.stores.milvus_memory import MilvusMemoryStore
from memory_agent.stores.pg_core import PostgresCoreStore
from memory_agent.stores.redis_working import RedisWorkingStore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("MEMORY_AGENT_RUN_INTEGRATION") != "1",
        reason="设置 MEMORY_AGENT_RUN_INTEGRATION=1 后运行真实 PG/Redis/Milvus 集成测试",
    ),
]


def test_real_postgres_redis_milvus_end_to_end() -> None:
    suffix = uuid.uuid4().hex[:8]
    pg_dsn = os.getenv("IT_PG_DSN", "postgresql://memory:memory@localhost:15432/memory_agent")
    redis_url = os.getenv("IT_REDIS_URL", "redis://localhost:16379/0")
    milvus_uri = os.getenv("IT_MILVUS_URI", "http://localhost:19530")
    user_id = f"it_user_{suffix}"
    recollection_collection = f"it_recollection_{suffix}"
    archive_collection = f"it_archive_{suffix}"
    dim = 32

    core = PostgresCoreStore(pg_dsn)
    working = RedisWorkingStore(redis_url)
    vector = MilvusMemoryStore(
        uri=milvus_uri,
        recollection_collection=recollection_collection,
        archive_collection=archive_collection,
    )
    manager = MemoryManager(
        core_store=core,
        working_store=working,
        vector_store=vector,
        embedder=FakeEmbedder(dim=dim),
        summarizer=FakeSummarizer(),
        recollection_window=5,
        summary_on_end=True,
    )
    raw_redis = redis_lib.Redis.from_url(redis_url, decode_responses=True)
    raw_milvus = MilvusClient(uri=milvus_uri)

    try:
        manager.init_schema()
        # 已存在 collection 的向量维度校验
        with pytest.raises(ValueError, match="向量维度"):
            vector.init_schema(dim + 1)

        # 1) 会话开始：PG 创建空画像 -> Redis 工作副本
        started = manager.start_session(user_id)
        assert started.persona.is_empty() and started.core_version == 1
        pg_row = manager.get_core_memory(user_id)
        assert pg_row is not None and pg_row.version == 1
        assert raw_redis.ttl(f"memory:core:{user_id}") > 0
        assert working.get_working_persona(user_id) is not None

        # 2) 会话中更新人物画像：只写 Redis，PG 不变
        manager.update_session_persona(
            started.session_id,
            summary="集成测试用户",
            append={"preferences": ["喜欢向量检索"]},
        )
        pg_inside = manager.get_core_memory(user_id)
        assert pg_inside.version == 1 and pg_inside.persona.is_empty()
        assert manager.get_session_persona(started.session_id).summary == "集成测试用户"

        # 3) 连续 7 轮：归档每轮 2 条消息；第 5 轮触发回溯总结；6~7 轮留在缓冲区
        for index in range(1, 8):
            result = manager.record_turn(
                started.session_id,
                f"集成测试话题用户第{index}轮：Milvus 向量检索",
                f"集成测试话题助手第{index}轮：收到第{index}条",
            )
            assert result.turn_index == index
            assert result.archive_ids == [
                f"{started.session_id}:{index:04d}:user",
                f"{started.session_id}:{index:04d}:assistant",
            ]
            assert (len(result.recollection_ids) == 1) is (index == 5)

        # 4) 归档记忆：真实 Milvus 写入、读取、幂等 upsert、检索与用户隔离
        archive_id = f"{started.session_id}:0001:user"
        archive = manager.get_archive(archive_id)
        assert archive is not None
        assert archive.role == "user" and "Milvus" in archive.content and archive.user_id == user_id
        overwritten = manager.append_archive(
            user_id=user_id,
            session_id=started.session_id,
            turn_index=1,
            role="user",
            content="覆盖后的第1轮原话：Milvus 检索",
        )
        assert overwritten.id == archive_id
        assert manager.get_archive(archive_id).content == "覆盖后的第1轮原话：Milvus 检索"

        archive_hits = manager.search_archive(user_id, "Milvus 向量检索", top_k=3)
        assert archive_hits
        assert all(hit.memory.user_id == user_id for hit in archive_hits)
        scores = [hit.score for hit in archive_hits]
        assert scores == sorted(scores, reverse=True)
        assert manager.search_archive(user_id, "Milvus 向量检索", session_id=started.session_id)
        assert manager.search_archive(user_id, "Milvus 向量检索", session_id="no-such-session") == []
        assert manager.search_archive(user_id + "_other", "Milvus 向量检索") == []

        # 5) 回溯记忆：真实 Milvus 写入、读取、检索
        recollection_hits = manager.search_recollection(user_id, "集成测试话题", top_k=3)
        assert recollection_hits
        first_rec = recollection_hits[0].memory
        assert first_rec.turn_start == 1 and first_rec.turn_end == 5
        assert manager.get_recollection(first_rec.id).summary == first_rec.summary
        assert manager.search_recollection(user_id + "_other", "集成测试话题") == []

        # 6) 会话结束：Redis 画像回写 PG（version 2）；剩余 6~7 轮收尾总结；清理 Redis 工作区
        ended = manager.end_session(started.session_id)
        assert ended.persona_flushed is True
        assert ended.core_version == 2
        assert ended.turns == 7
        assert ended.final_recollection_id is not None
        pg_final = manager.get_core_memory(user_id)
        assert pg_final.version == 2
        assert pg_final.persona.summary == "集成测试用户"
        assert pg_final.persona.preferences == ["喜欢向量检索"]
        assert raw_redis.exists(f"memory:core:{user_id}") == 0
        assert raw_redis.exists(f"memory:session:{started.session_id}") == 0
        cached_latest = working.get_latest_summary(user_id)
        assert cached_latest is not None
        final_rec = manager.get_recollection(ended.final_recollection_id)
        assert final_rec.summary == cached_latest and (final_rec.turn_start, final_rec.turn_end) == (6, 7)

        # 7) 清除 Redis 总结缓存后重启会话：从 PG 重载画像 + 从 Milvus 回填最新总结
        raw_redis.delete(f"memory:summary:latest:{user_id}")
        restarted = manager.start_session(user_id)
        assert restarted.core_version == 2 and restarted.persona.summary == "集成测试用户"
        assert restarted.previous_summary == cached_latest
        ended_again = manager.end_session(restarted.session_id)
        assert ended_again.persona_flushed is False and ended_again.turns == 0

        # 8) 真实 Milvus 删除与归属校验
        assert manager.delete_archive(archive_id, user_id=user_id) is True
        assert manager.get_archive(archive_id) is None
        assert manager.delete_archive(archive_id, user_id=user_id) is False

        assert manager.delete_recollection(first_rec.id, user_id=user_id) is True
        assert manager.get_recollection(first_rec.id) is None
        with pytest.raises(PermissionError):
            manager.delete_recollection(final_rec.id, user_id="someone-else")
        assert manager.get_recollection(final_rec.id) is not None
    finally:
        try:
            core.delete(user_id)
        except Exception:
            pass
        try:
            for key in raw_redis.scan_iter(f"*{user_id}*"):
                raw_redis.delete(key)
        except Exception:
            pass
        try:
            raw_milvus.drop_collection(recollection_collection)
            raw_milvus.drop_collection(archive_collection)
        except Exception:
            pass
        try:
            raw_milvus.close()
        except Exception:
            pass
        try:
            raw_redis.close()
        except Exception:
            pass
        manager.close()
