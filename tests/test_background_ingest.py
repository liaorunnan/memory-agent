from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from fakes import FakeEmbedder, FakeLLM

from memory_agent.agent import MemoryAgent
from memory_agent.llm import LLMResponse


class BlockingEmbedder(FakeEmbedder):
    """embed() 阻塞直到测试释放，用于证明主流程不等待后台记忆录入。"""

    def __init__(self) -> None:
        super().__init__(dim=32)
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = 0

    def embed(self, text: str) -> list[float]:
        self.calls += 1
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("测试未及时释放 BlockingEmbedder")
        return super().embed(text)


class FailingEmbedder(FakeEmbedder):
    def embed(self, text: str) -> list[float]:
        raise RuntimeError("embed boom")


def test_chat_returns_before_background_ingestion_completes(stack: SimpleNamespace) -> None:
    embedder = BlockingEmbedder()
    stack.manager.embedder = embedder
    llm = FakeLLM([LLMResponse(content="正常回复")])
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("async_user")
    events: list[dict] = []
    try:
        t0 = time.monotonic()
        reply = agent.chat(session, "你好，我下周去打羽毛球", events.append)
        elapsed = time.monotonic() - t0

        # 主流程立即返回：后台 embed 仍阻塞在队列线程中
        assert reply == "正常回复"
        assert elapsed < 0.5
        assert embedder.started.wait(timeout=2)
        assert agent.ingestor.pending_count(session.session_id) == 1
        assert stack.vector.archives == {}
        # observer 发出的是“已提交后台队列”，不是同步归档完成
        assert events[-1]["type"] == "turn_queued"
        assert events[-1]["turn_index"] == 1

        embedder.release.set()
        agent.wait_for_memory(session.session_id, timeout=5)
        assert agent.ingestor.pending_count(session.session_id) == 0
        assert len(stack.vector.archives) == 2
        assert stack.manager.get_session(session.session_id).turn_count == 1
    finally:
        embedder.release.set()
        agent.close()


def test_background_failure_is_isolated_from_reply(stack: SimpleNamespace) -> None:
    stack.manager.embedder = FailingEmbedder(dim=32)
    llm = FakeLLM([LLMResponse(content="回复不受影响")])
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("fail_user")
    try:
        reply = agent.chat(session, "你好")
        assert reply == "回复不受影响"
        agent.wait_for_memory(session.session_id, timeout=5)
        assert agent.ingestor.pending_count(session.session_id) == 0
        error = agent.ingestor.last_error(session.session_id)
        assert error is not None and "embed boom" in error
        assert stack.vector.archives == {}
        # 后台失败不影响后续会话正常回复
        stack.manager.embedder = FakeEmbedder(dim=32)
        llm.queue(LLMResponse(content="第二轮正常"))
        assert agent.chat(session, "再来一次") == "第二轮正常"
        agent.wait_for_memory(session.session_id, timeout=5)
        assert agent.ingestor.last_error(session.session_id) is None
        assert len(stack.vector.archives) == 2
    finally:
        agent.close()


def test_background_queue_keeps_turn_order_and_triggers_summary(stack: SimpleNamespace) -> None:
    llm = FakeLLM([LLMResponse(content=f"回复{i}") for i in range(1, 6)])
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("order_user")
    try:
        # 连续快速发送 5 轮，不等待后台队列
        for index in range(1, 6):
            assert agent.chat(session, f"话题{index}") == f"回复{index}"
        assert session.turn_count == 5
        agent.wait_for_memory(session.session_id, timeout=10)

        assert len(stack.summarizer.calls) == 1
        turns = stack.summarizer.calls[0][1]
        assert [turn.turn_index for turn in turns] == [1, 2, 3, 4, 5]
        assert [turn.user for turn in turns] == [f"话题{i}" for i in range(1, 6)]
        assert len(stack.vector.archives) == 10
        assert {memory.turn_index for memory in stack.vector.archives.values()} == {1, 2, 3, 4, 5}
        session_state = stack.manager.get_session(session.session_id)
        assert session_state.turn_count == 5
        assert stack.working.get_buffer(session.session_id) == []
        assert len(stack.vector.recollections) == 1
    finally:
        agent.close()


def test_end_session_waits_for_pending_background_ingestion(stack: SimpleNamespace) -> None:
    embedder = BlockingEmbedder()
    stack.manager.embedder = embedder
    llm = FakeLLM([LLMResponse(content="记下了")])
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("end_wait_user")
    result_box: list[object] = []
    try:
        assert agent.chat(session, "我下周去打羽毛球") == "记下了"
        assert embedder.started.wait(timeout=2)

        def finish() -> None:
            result_box.append(agent.end_session(session))

        thread = threading.Thread(target=finish, daemon=True)
        thread.start()
        time.sleep(0.15)
        assert thread.is_alive(), "end_session 应在等待后台录入完成"
        assert result_box == []

        embedder.release.set()
        thread.join(timeout=10)
        assert not thread.is_alive()
        ended = result_box[0]
        assert ended.turns == 1
        assert ended.final_recollection_id is not None
        assert len(stack.vector.archives) == 2
        assert len(stack.vector.recollections) == 1
        assert stack.working.get_session(session.session_id) is None
    finally:
        embedder.release.set()
        agent.close()


def test_background_turn_count_update_does_not_lose_persona_dirty(stack: SimpleNamespace) -> None:
    embedder = BlockingEmbedder()
    stack.manager.embedder = embedder
    llm = FakeLLM([LLMResponse(content="记住了")])
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("dirty_user")
    try:
        assert agent.chat(session, "我在南京做产品设计") == "记住了"
        assert embedder.started.wait(timeout=2)
        # 后台归档还在阻塞时，主流程同步更新人物画像并置 persona_dirty=True
        stack.manager.update_session_persona(session.session_id, summary="南京产品设计师")

        embedder.release.set()
        agent.wait_for_memory(session.session_id, timeout=5)

        state = stack.manager.get_session(session.session_id)
        assert state.turn_count == 1
        assert state.persona_dirty is True
        assert stack.manager.get_session_persona(session.session_id).summary == "南京产品设计师"

        ended = agent.end_session(session)
        assert ended.persona_flushed is True and ended.core_version == 2
        assert stack.manager.get_core_memory("dirty_user").persona.summary == "南京产品设计师"
    finally:
        embedder.release.set()
        agent.close()
