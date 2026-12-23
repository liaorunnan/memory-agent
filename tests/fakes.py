"""测试用内存假实现：不依赖 PostgreSQL / Redis / Milvus / 大模型。"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from datetime import datetime
from typing import Any

from memory_agent.exceptions import CoreMemoryExistsError
from memory_agent.llm import LLMResponse
from memory_agent.models import (
    ArchiveHit,
    ArchiveMemory,
    CoreMemory,
    DialogueTurn,
    Persona,
    RecollectionHit,
    RecollectionMemory,
    SessionState,
)


class FakeCoreStore:
    def __init__(self) -> None:
        self.rows: dict[str, CoreMemory] = {}
        self.schema_initialized = False

    def init_schema(self) -> None:
        self.schema_initialized = True

    def get(self, user_id: str) -> CoreMemory | None:
        item = self.rows.get(user_id)
        return item.model_copy(deep=True) if item else None

    def create(self, user_id: str, persona: Persona) -> CoreMemory:
        if user_id in self.rows:
            raise CoreMemoryExistsError(f"用户 {user_id} 的核心记忆已存在")
        now = datetime.now()
        memory = CoreMemory(
            user_id=user_id,
            persona=persona.model_copy(deep=True),
            version=1,
            created_at=now,
            updated_at=now,
        )
        self.rows[user_id] = memory.model_copy(deep=True)
        return memory

    def upsert(self, user_id: str, persona: Persona) -> CoreMemory:
        now = datetime.now()
        existing = self.rows.get(user_id)
        memory = CoreMemory(
            user_id=user_id,
            persona=persona.model_copy(deep=True),
            version=(existing.version if existing else 0) + 1,
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        self.rows[user_id] = memory.model_copy(deep=True)
        return memory

    def delete(self, user_id: str) -> bool:
        return self.rows.pop(user_id, None) is not None

    def close(self) -> None:
        pass


class FakeWorkingStore:
    def __init__(self) -> None:
        self.personas: dict[str, Persona] = {}
        self.sessions: dict[str, SessionState] = {}
        self.buffers: dict[str, list[DialogueTurn]] = {}
        self.summaries: dict[str, str] = {}
        self.persona_writes = 0

    def set_working_persona(self, user_id: str, persona: Persona, ttl_seconds: int) -> None:
        self.personas[user_id] = persona.model_copy(deep=True)
        self.persona_writes += 1

    def get_working_persona(self, user_id: str) -> Persona | None:
        persona = self.personas.get(user_id)
        return persona.model_copy(deep=True) if persona else None

    def delete_working_persona(self, user_id: str) -> None:
        self.personas.pop(user_id, None)

    def save_session(self, session: SessionState, ttl_seconds: int) -> None:
        self.sessions[session.session_id] = session.model_copy(deep=True)

    def get_session(self, session_id: str) -> SessionState | None:
        session = self.sessions.get(session_id)
        return session.model_copy(deep=True) if session else None

    def delete_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        self.buffers.pop(session_id, None)

    def append_buffer_turn(self, session_id: str, turn: DialogueTurn, ttl_seconds: int) -> list[DialogueTurn]:
        buffer = self.buffers.setdefault(session_id, [])
        buffer.append(turn.model_copy(deep=True))
        return [item.model_copy(deep=True) for item in buffer]

    def get_buffer(self, session_id: str) -> list[DialogueTurn]:
        return [item.model_copy(deep=True) for item in self.buffers.get(session_id, [])]

    def set_buffer(self, session_id: str, turns: list[DialogueTurn], ttl_seconds: int) -> None:
        if turns:
            self.buffers[session_id] = [item.model_copy(deep=True) for item in turns]
        else:
            self.buffers.pop(session_id, None)

    def clear_buffer(self, session_id: str) -> None:
        self.buffers.pop(session_id, None)

    def set_latest_summary(self, user_id: str, summary: str) -> None:
        self.summaries[user_id] = summary

    def get_latest_summary(self, user_id: str) -> str | None:
        return self.summaries.get(user_id)

    def close(self) -> None:
        pass


class FakeEmbedder:
    """基于字符二元组哈希的确定性词袋向量，供检索方向性断言使用。"""

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self._dim
            cleaned = re.sub(r"\s+", "", text.lower())
            tokens = [cleaned[i : i + 2] for i in range(len(cleaned) - 1)] or [cleaned or "_"]
            for token in tokens:
                digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).hexdigest()
                vector[int(digest[:8], 16) % self._dim] += 1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    return float(sum(a * b for a, b in zip(left, right, strict=True)))


class FakeVectorStore:
    def __init__(self) -> None:
        self.dim: int | None = None
        self.recollections: dict[str, RecollectionMemory] = {}
        self.recollection_vectors: dict[str, list[float]] = {}
        self.archives: dict[str, ArchiveMemory] = {}
        self.archive_vectors: dict[str, list[float]] = {}

    def init_schema(self, dim: int) -> None:
        self.dim = dim

    # ---- 回溯记忆 ----
    def upsert_recollection(self, memory: RecollectionMemory, vector: list[float]) -> None:
        self.recollections[memory.id] = memory.model_copy(deep=True)
        self.recollection_vectors[memory.id] = list(vector)

    def get_recollection(self, memory_id: str) -> RecollectionMemory | None:
        memory = self.recollections.get(memory_id)
        return memory.model_copy(deep=True) if memory else None

    def search_recollections(
        self, user_id: str, query_vector: list[float], top_k: int
    ) -> list[RecollectionHit]:
        hits: list[RecollectionHit] = []
        for memory_id, memory in self.recollections.items():
            if memory.user_id != user_id:
                continue
            score = _cosine_similarity(query_vector, self.recollection_vectors[memory_id])
            hits.append(RecollectionHit(memory=memory.model_copy(deep=True), score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]

    def latest_recollection(self, user_id: str) -> RecollectionMemory | None:
        items = [memory for memory in self.recollections.values() if memory.user_id == user_id]
        if not items:
            return None
        return max(items, key=lambda memory: (memory.created_at, memory.id)).model_copy(deep=True)

    def delete_recollection(self, memory_id: str) -> bool:
        existed = self.recollections.pop(memory_id, None) is not None
        self.recollection_vectors.pop(memory_id, None)
        return existed

    # ---- 归档记忆 ----
    def upsert_archive(self, memory: ArchiveMemory, vector: list[float]) -> None:
        self.archives[memory.id] = memory.model_copy(deep=True)
        self.archive_vectors[memory.id] = list(vector)

    def get_archive(self, memory_id: str) -> ArchiveMemory | None:
        memory = self.archives.get(memory_id)
        return memory.model_copy(deep=True) if memory else None

    def search_archives(
        self,
        user_id: str,
        query_vector: list[float],
        top_k: int,
        session_id: str | None = None,
    ) -> list[ArchiveHit]:
        hits: list[ArchiveHit] = []
        for memory_id, memory in self.archives.items():
            if memory.user_id != user_id:
                continue
            if session_id is not None and memory.session_id != session_id:
                continue
            score = _cosine_similarity(query_vector, self.archive_vectors[memory_id])
            hits.append(ArchiveHit(memory=memory.model_copy(deep=True), score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]

    def delete_archive(self, memory_id: str) -> bool:
        existed = self.archives.pop(memory_id, None) is not None
        self.archive_vectors.pop(memory_id, None)
        return existed

    def close(self) -> None:
        pass


class FakeSummarizer:
    def __init__(self) -> None:
        self.calls: list[tuple[str | None, list[DialogueTurn]]] = []

    def summarize(self, previous_summary: str | None, turns: list[DialogueTurn]) -> str:
        self.calls.append((previous_summary, [turn.model_copy(deep=True) for turn in turns]))
        turn_range = f"{turns[0].turn_index}-{turns[-1].turn_index}"
        return f"回溯总结#{len(self.calls)}：基于上一版《{previous_summary or '无'}》，覆盖第{turn_range}轮，主题：{turns[0].user[:12]}"


class FakeLLM:
    """按脚本依次返回 LLMResponse，并记录每次调用的消息与工具定义。"""

    def __init__(self, responses: list[LLMResponse] | None = None) -> None:
        self.responses: list[LLMResponse] = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def queue(self, *responses: LLMResponse) -> None:
        self.responses.extend(responses)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
            }
        )
        if not self.responses:
            raise AssertionError("FakeLLM 没有待返回的响应，请检查脚本队列")
        return self.responses.pop(0)


def tool_call_response(call_id: str, name: str, arguments: dict[str, Any] | str) -> LLMResponse:
    """构造一次只发起单个工具调用的 LLM 响应。"""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    from memory_agent.llm import ToolCall

    return LLMResponse(tool_calls=[ToolCall(id=call_id, name=name, arguments=raw)])
