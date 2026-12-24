from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from .embeddings import Embedder
from .exceptions import (
    CoreMemoryExistsError,
    MemoryNotFoundError,
    SessionNotFoundError,
    SummarizationError,
)
from .models import (
    MAX_ARCHIVE_CONTENT_CHARS,
    MAX_RECOLLECTION_SUMMARY_CHARS,
    ArchiveHit,
    ArchiveMemory,
    CoreMemory,
    DialogueTurn,
    Persona,
    RecollectionHit,
    RecollectionMemory,
    SessionEndResult,
    SessionStartResult,
    SessionState,
    TurnRecordResult,
    make_archive_id,
    now_ts,
)
from .stores.base import CoreStore, VectorStore, WorkingStore
from .summarizer import Summarizer
from .time_utils import DEFAULT_TIMEZONE_NAME, normalize_timezone_name

logger = logging.getLogger(__name__)

_MAX_RECOLLECTION_TOP_K = 20
_MAX_ARCHIVE_TOP_K = 50


def _coerce_persona(value: Persona | dict[str, Any] | None) -> Persona:
    if value is None:
        return Persona()
    if isinstance(value, Persona):
        return value.model_copy(deep=True)
    if isinstance(value, dict):
        return Persona.model_validate(value)
    raise ValueError("persona 必须是 Persona 对象或字典")


def _normalize_top_k(top_k: int | None, default: int, maximum: int) -> int:
    if top_k is None:
        return default
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k 必须是整数")
    if top_k < 1:
        raise ValueError("top_k 必须大于等于 1")
    return min(top_k, maximum)


class MemoryManager:
    """三层记忆的统一入口：封装核心记忆、回溯记忆、归档记忆的增删改查与会话生命周期。

    核心记忆（人物画像）：
      - 持久层：PostgreSQL（CoreStore）
      - 会话开始：PG -> Redis 工作副本（每次覆盖，以持久层为准）
      - 会话中：只更新 Redis 工作副本（update_session_persona）
      - 会话结束：若画像有变更，Redis -> PG 整体回写，并清理工作副本

    回溯记忆（阶段摘要）：
      - 每积累 `recollection_window`（默认 5）轮对话，调用 Summarizer 把
        「上一轮总结 + 最近 N 轮对话」压缩成新摘要，向量化后写入 Milvus
      - 会话结束时如仍有不足一个窗口的剩余轮次，按 `summary_on_end` 决定是否收尾总结

    归档记忆（完整逐轮对话）：
      - 每轮对话的 user / assistant 两条消息分别向量化后写入 Milvus
    """

    def __init__(
        self,
        *,
        core_store: CoreStore,
        working_store: WorkingStore,
        vector_store: VectorStore,
        embedder: Embedder,
        summarizer: Summarizer | None = None,
        recollection_window: int = 5,
        summary_on_end: bool = True,
        core_ttl_seconds: int = 86400,
        session_ttl_seconds: int = 86400,
        timezone_name: str = DEFAULT_TIMEZONE_NAME,
    ) -> None:
        if recollection_window < 1:
            raise ValueError("recollection_window 必须大于等于 1")
        if core_ttl_seconds <= 0 or session_ttl_seconds <= 0:
            raise ValueError("TTL 必须大于 0")
        self.core_store = core_store
        self.working_store = working_store
        self.vector_store = vector_store
        self.embedder = embedder
        self.summarizer = summarizer
        self.recollection_window = int(recollection_window)
        self.summary_on_end = bool(summary_on_end)
        self.core_ttl_seconds = int(core_ttl_seconds)
        self.session_ttl_seconds = int(session_ttl_seconds)
        self.timezone_name = normalize_timezone_name(timezone_name)
        self._closed = False
        # 会话状态（SessionState）按 session_id 串行读改写，避免主流程更新画像
        # 与后台记忆录入更新 turn_count 相互覆盖
        self._session_locks: dict[str, threading.RLock] = {}
        self._session_locks_guard = threading.Lock()

    @contextmanager
    def _session_guard(self, session_id: str) -> Iterator[None]:
        with self._session_locks_guard:
            lock = self._session_locks.get(session_id)
            if lock is None:
                lock = threading.RLock()
                self._session_locks[session_id] = lock
        with lock:
            yield

    # ------------------------------------------------------------ lifecycle
    def init_schema(self) -> None:
        """初始化 PostgreSQL 表与 Milvus collection。"""
        self.core_store.init_schema()
        self.vector_store.init_schema(self.embedder.dim)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for store in (self.core_store, self.working_store, self.vector_store):
            try:
                store.close()
            except Exception as exc:  # pragma: no cover - 清理阶段尽量不中断
                logger.warning("关闭存储时出错: %s", exc)

    @property
    def _persona_ttl(self) -> int:
        # 工作副本至少与整个会话同寿命，避免会话没结束画像先过期
        return max(self.core_ttl_seconds, self.session_ttl_seconds)

    # --------------------------------------------------- 核心记忆 CRUD（PG）
    def create_core_memory(self, user_id: str, persona: Persona | dict[str, Any] | None = None) -> CoreMemory:
        """在 PostgreSQL 中创建用户核心记忆；已存在则抛 CoreMemoryExistsError。"""
        user_id = self._validate_user_id(user_id)
        return self.core_store.create(user_id, _coerce_persona(persona))

    def get_core_memory(self, user_id: str) -> CoreMemory | None:
        """读取 PostgreSQL 中持久化的核心记忆。"""
        return self.core_store.get(user_id)

    def update_core_memory(self, user_id: str, persona: Persona | dict[str, Any]) -> CoreMemory:
        """直接整体覆盖 PostgreSQL 中的人物画像（管理/迁移用途，version + 1）。"""
        user_id = self._validate_user_id(user_id)
        return self.core_store.upsert(user_id, _coerce_persona(persona))

    def delete_core_memory(self, user_id: str) -> bool:
        """删除用户核心记忆（管理用途）。"""
        return self.core_store.delete(user_id)

    # ----------------------------------------------------- 会话与核心记忆流转
    def start_session(self, user_id: str) -> SessionStartResult:
        """开始会话：PG 读取/创建核心记忆 -> 写入 Redis 工作副本 -> 建会话状态。"""
        user_id = self._validate_user_id(user_id)
        core = self.core_store.get(user_id)
        if core is None:
            try:
                core = self.core_store.create(user_id, Persona())
            except CoreMemoryExistsError:
                core = self.core_store.get(user_id)
                if core is None:  # pragma: no cover - 极端的并发删除场景
                    raise

        # 每次会话开始都以 PG 为准刷新 Redis，覆盖可能残留的旧工作副本
        self.working_store.set_working_persona(user_id, core.persona, self._persona_ttl)

        session = SessionState(session_id=uuid4().hex, user_id=user_id)
        self.working_store.save_session(session, self.session_ttl_seconds)
        self.working_store.clear_buffer(session.session_id)
        previous_summary = self._load_latest_summary(user_id)
        return SessionStartResult(
            session_id=session.session_id,
            user_id=user_id,
            persona=core.persona,
            core_version=core.version,
            previous_summary=previous_summary,
        )

    def get_session(self, session_id: str) -> SessionState:
        session = self.working_store.get_session(session_id)
        if session is None:
            raise SessionNotFoundError(f"会话不存在或已结束: {session_id}")
        return session

    def get_recollection_progress(self, session_id: str) -> tuple[int, int]:
        """返回当前会话回溯窗口进度：(已积累轮数, 窗口大小)。"""
        self.get_session(session_id)
        return len(self.working_store.get_buffer(session_id)), self.recollection_window

    def get_session_persona(self, session_id: str) -> Persona:
        """读取当前会话的人物画像（Redis 工作副本；缺失时从 PG 兜底恢复）。"""
        session = self.get_session(session_id)
        persona = self.working_store.get_working_persona(session.user_id)
        if persona is None:
            core = self.core_store.get(session.user_id)
            persona = core.persona if core is not None else Persona()
            self.working_store.set_working_persona(session.user_id, persona, self._persona_ttl)
        return persona

    def update_session_persona(
        self,
        session_id: str,
        *,
        summary: str | None = None,
        append: dict[str, list[str]] | None = None,
        remove: dict[str, list[str]] | None = None,
        replace: dict[str, list[str]] | None = None,
    ) -> Persona:
        """增量更新会话中的人物画像工作副本（只写 Redis，不回写 PG）。"""
        with self._session_guard(session_id):
            session = self.get_session(session_id)
            current = self.get_session_persona(session_id)
            updated = current.apply_update(summary=summary, append=append, remove=remove, replace=replace)
            self.working_store.set_working_persona(session.user_id, updated, self._persona_ttl)
            session.persona_dirty = True
            self.working_store.save_session(session, self.session_ttl_seconds)
            return updated

    def record_turn(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        *,
        turn_index: int | None = None,
        created_at: int | None = None,
    ) -> TurnRecordResult:
        """记录一轮完整对话：归档两条消息 -> 写入回溯窗口缓冲 -> 满窗口则生成回溯总结。

        可显式传入 turn_index / created_at（后台录入队列在主流程回复时已确定轮次），
        未传入时按会话当前 turn_count + 1 计算。SessionState 的 turn_count 更新会
        重新读取最新状态并只改 turn_count，避免覆盖同时发生的 persona_dirty。
        """
        session = self.get_session(session_id)
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text 不能为空")
        if not isinstance(assistant_text, str) or not assistant_text.strip():
            raise ValueError("assistant_text 不能为空")

        if turn_index is not None:
            if isinstance(turn_index, bool) or int(turn_index) < 1:
                raise ValueError("turn_index 必须是大于等于 1 的整数")
            effective_turn_index = int(turn_index)
        else:
            effective_turn_index = session.turn_count + 1
        effective_created_at = int(created_at) if created_at is not None else now_ts()

        user_archive = self.append_archive(
            user_id=session.user_id,
            session_id=session.session_id,
            turn_index=effective_turn_index,
            role="user",
            content=user_text,
            created_at=effective_created_at,
        )
        assistant_archive = self.append_archive(
            user_id=session.user_id,
            session_id=session.session_id,
            turn_index=effective_turn_index,
            role="assistant",
            content=assistant_text,
            created_at=effective_created_at,
        )

        with self._session_guard(session_id):
            current = self.get_session(session_id)
            if current.turn_count < effective_turn_index:
                current.turn_count = effective_turn_index
                self.working_store.save_session(current, self.session_ttl_seconds)

        turn = DialogueTurn(
            turn_index=effective_turn_index,
            user=user_text,
            assistant=assistant_text,
            created_at=effective_created_at,
        )
        buffer = self.working_store.append_buffer_turn(session_id, turn, self.session_ttl_seconds)

        recollection_ids: list[str] = []
        while len(buffer) >= self.recollection_window:
            window_turns = buffer[: self.recollection_window]
            recollection = self._summarize_and_save(session.user_id, session.session_id, window_turns)
            recollection_ids.append(recollection.id)
            buffer = buffer[self.recollection_window :]
        self.working_store.set_buffer(session_id, buffer, self.session_ttl_seconds)

        return TurnRecordResult(
            turn_index=effective_turn_index,
            archive_ids=[user_archive.id, assistant_archive.id],
            recollection_ids=recollection_ids,
        )

    def end_session(self, session_id: str) -> SessionEndResult:
        """结束会话：Redis 人物画像回写 PG -> 剩余轮次收尾总结 -> 清理会话工作区。"""
        session = self.get_session(session_id)

        persona_flushed = False
        core_version: int | None = None
        persona = self.working_store.get_working_persona(session.user_id)
        if session.persona_dirty and persona is not None:
            core = self.core_store.upsert(session.user_id, persona)
            persona_flushed = True
            core_version = core.version
        elif session.persona_dirty and persona is None:  # pragma: no cover - Redis 异常过期兜底
            logger.warning("用户 %s 的 Redis 人物画像工作副本丢失，跳过回写 PG", session.user_id)

        final_recollection_id: str | None = None
        buffer = self.working_store.get_buffer(session_id)
        if buffer and self.summary_on_end:
            final_recollection = self._summarize_and_save(session.user_id, session.session_id, buffer)
            final_recollection_id = final_recollection.id

        self.working_store.clear_buffer(session_id)
        self.working_store.delete_working_persona(session.user_id)
        self.working_store.delete_session(session_id)

        return SessionEndResult(
            session_id=session_id,
            user_id=session.user_id,
            turns=session.turn_count,
            persona_flushed=persona_flushed,
            core_version=core_version,
            final_recollection_id=final_recollection_id,
        )

    # ------------------------------------------------- 回溯记忆 CRUD（Milvus）
    def save_recollection(
        self,
        *,
        user_id: str,
        session_id: str,
        summary: str,
        turn_start: int,
        turn_end: int,
        created_at: int | None = None,
    ) -> RecollectionMemory:
        """向量化保存一条回溯记忆，并把摘要写入 Redis 作为下一次总结的「上一轮总结」。"""
        user_id = self._validate_user_id(user_id)
        if not session_id or not session_id.strip():
            raise ValueError("session_id 不能为空")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("回溯记忆摘要不能为空")
        text = summary.strip()
        if len(text) > MAX_RECOLLECTION_SUMMARY_CHARS:
            text = text[: MAX_RECOLLECTION_SUMMARY_CHARS - 1].rstrip() + "…"

        memory = RecollectionMemory(
            user_id=user_id,
            session_id=session_id,
            summary=text,
            turn_start=int(turn_start),
            turn_end=int(turn_end),
            created_at=created_at if created_at is not None else now_ts(),
        )
        vector = self.embedder.embed(memory.summary)
        self.vector_store.upsert_recollection(memory, vector)
        self.working_store.set_latest_summary(user_id, memory.summary)
        return memory

    def get_recollection(self, memory_id: str) -> RecollectionMemory | None:
        return self.vector_store.get_recollection(memory_id)

    def update_recollection(
        self,
        memory_id: str,
        *,
        summary: str | None = None,
        turn_start: int | None = None,
        turn_end: int | None = None,
    ) -> RecollectionMemory:
        """修改一条回溯记忆并重新向量化写入 Milvus（保持 id / 用户 / 会话不变）。"""
        existing = self.vector_store.get_recollection(memory_id)
        if existing is None:
            raise MemoryNotFoundError(f"回溯记忆不存在: {memory_id}")
        new_summary = existing.summary if summary is None else summary.strip()
        if not new_summary:
            raise ValueError("回溯记忆摘要不能为空")
        if len(new_summary) > MAX_RECOLLECTION_SUMMARY_CHARS:
            new_summary = new_summary[: MAX_RECOLLECTION_SUMMARY_CHARS - 1].rstrip() + "…"
        updated = RecollectionMemory.model_validate(
            {
                **existing.model_dump(),
                "summary": new_summary,
                "turn_start": existing.turn_start if turn_start is None else int(turn_start),
                "turn_end": existing.turn_end if turn_end is None else int(turn_end),
            }
        )
        vector = self.embedder.embed(updated.summary)
        self.vector_store.upsert_recollection(updated, vector)
        # 若修改的正是当前「上一轮总结」缓存，同步更新缓存
        if self.working_store.get_latest_summary(updated.user_id) == existing.summary:
            self.working_store.set_latest_summary(updated.user_id, updated.summary)
        return updated

    def search_recollection(
        self,
        user_id: str,
        query: str,
        top_k: int | None = 3,
    ) -> list[RecollectionHit]:
        """语义检索用户的回溯记忆（只返回该用户的数据）。"""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空")
        limit = _normalize_top_k(top_k, default=3, maximum=_MAX_RECOLLECTION_TOP_K)
        query_vector = self.embedder.embed(query.strip())
        return self.vector_store.search_recollections(user_id, query_vector, limit)

    def delete_recollection(self, memory_id: str, *, user_id: str | None = None) -> bool:
        """删除一条回溯记忆；传入 user_id 时校验归属，防止跨用户删除。"""
        memory = self.vector_store.get_recollection(memory_id)
        if memory is None:
            return False
        if user_id is not None and memory.user_id != user_id:
            raise PermissionError("无权删除其他用户的回溯记忆")
        return self.vector_store.delete_recollection(memory_id)

    # ------------------------------------------------- 归档记忆 CRUD（Milvus）
    def append_archive(
        self,
        *,
        user_id: str,
        session_id: str,
        turn_index: int,
        role: str,
        content: str,
        created_at: int | None = None,
    ) -> ArchiveMemory:
        """向量化保存一条归档消息（完整对话中的 user 或 assistant 消息）。"""
        user_id = self._validate_user_id(user_id)
        if not session_id or not session_id.strip():
            raise ValueError("session_id 不能为空")
        if role not in ("user", "assistant"):
            raise ValueError("role 必须是 'user' 或 'assistant'")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("归档消息内容不能为空")
        if int(turn_index) < 1:
            raise ValueError("turn_index 必须大于等于 1")

        memory_id = make_archive_id(session_id, int(turn_index), role)
        if len(memory_id) > 256:
            raise ValueError("session_id 过长，无法生成归档记忆 ID")

        stored_content = content
        if len(stored_content) > MAX_ARCHIVE_CONTENT_CHARS:
            logger.warning(
                "归档消息长度 %d 超过上限 %d，已截断保存",
                len(stored_content),
                MAX_ARCHIVE_CONTENT_CHARS,
            )
            stored_content = stored_content[: MAX_ARCHIVE_CONTENT_CHARS - 1].rstrip() + "…"

        memory = ArchiveMemory(
            id=memory_id,
            user_id=user_id,
            session_id=session_id,
            turn_index=int(turn_index),
            role=role,  # type: ignore[arg-type]
            content=stored_content,
            created_at=created_at if created_at is not None else now_ts(),
        )
        vector = self.embedder.embed(memory.content)
        self.vector_store.upsert_archive(memory, vector)
        return memory

    def get_archive(self, memory_id: str) -> ArchiveMemory | None:
        return self.vector_store.get_archive(memory_id)

    def update_archive(self, memory_id: str, *, content: str) -> ArchiveMemory:
        """修改一条归档消息的内容并重新向量化写入 Milvus（保持 id / 轮次 / 角色不变）。"""
        existing = self.vector_store.get_archive(memory_id)
        if existing is None:
            raise MemoryNotFoundError(f"归档记忆不存在: {memory_id}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("归档消息内容不能为空")
        stored_content = content
        if len(stored_content) > MAX_ARCHIVE_CONTENT_CHARS:
            logger.warning(
                "归档消息长度 %d 超过上限 %d，已截断保存",
                len(stored_content),
                MAX_ARCHIVE_CONTENT_CHARS,
            )
            stored_content = stored_content[: MAX_ARCHIVE_CONTENT_CHARS - 1].rstrip() + "…"
        updated = ArchiveMemory.model_validate({**existing.model_dump(), "content": stored_content})
        vector = self.embedder.embed(updated.content)
        self.vector_store.upsert_archive(updated, vector)
        return updated

    def search_archive(
        self,
        user_id: str,
        query: str,
        top_k: int | None = 5,
        session_id: str | None = None,
    ) -> list[ArchiveHit]:
        """语义检索用户的归档记忆（完整对话原话，只返回该用户的数据）。"""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空")
        limit = _normalize_top_k(top_k, default=5, maximum=_MAX_ARCHIVE_TOP_K)
        query_vector = self.embedder.embed(query.strip())
        return self.vector_store.search_archives(user_id, query_vector, limit, session_id=session_id)

    def delete_archive(self, memory_id: str, *, user_id: str | None = None) -> bool:
        """删除一条归档记忆；传入 user_id 时校验归属。"""
        memory = self.vector_store.get_archive(memory_id)
        if memory is None:
            return False
        if user_id is not None and memory.user_id != user_id:
            raise PermissionError("无权删除其他用户的归档记忆")
        return self.vector_store.delete_archive(memory_id)

    # -------------------------------------------------------------- internals
    @staticmethod
    def _validate_user_id(user_id: str) -> str:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id 不能为空")
        return user_id.strip()

    def _load_latest_summary(self, user_id: str) -> str | None:
        """优先读 Redis 缓存；缓存缺失时从 Milvus 最新一条回溯记忆回填。"""
        cached = self.working_store.get_latest_summary(user_id)
        if cached:
            return cached
        latest = self.vector_store.latest_recollection(user_id)
        if latest is not None:
            self.working_store.set_latest_summary(user_id, latest.summary)
            return latest.summary
        return None

    def _summarize_and_save(
        self,
        user_id: str,
        session_id: str,
        turns: list[DialogueTurn],
    ) -> RecollectionMemory:
        if self.summarizer is None:
            raise SummarizationError("未配置 summarizer，无法生成回溯记忆总结")
        previous_summary = self._load_latest_summary(user_id)
        summary = self.summarizer.summarize(previous_summary, turns)
        if not isinstance(summary, str) or not summary.strip():
            raise SummarizationError("总结器返回了空的回溯记忆摘要")
        return self.save_recollection(
            user_id=user_id,
            session_id=session_id,
            summary=summary,
            turn_start=turns[0].turn_index,
            turn_end=turns[-1].turn_index,
        )
