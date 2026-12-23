from __future__ import annotations

import json

import redis

from ..models import DialogueTurn, Persona, SessionState


class RedisWorkingStore:
    """会话工作区存储。

    Key 约定（实现细节见 docs/ARCHITECTURE.md）：
      - memory:core:{user_id}                 -> 人物画像 JSON（会话工作副本，带 TTL）
      - memory:session:{session_id}           -> 会话状态 JSON（带 TTL）
      - memory:session:{session_id}:turns     -> 当前回溯窗口缓冲的轮次 JSON 列表
      - memory:summary:latest:{user_id}       -> 最近一次回溯摘要文本（无 TTL，缓存）
    """

    def __init__(self, url: str) -> None:
        self._client = redis.Redis.from_url(url, decode_responses=True)

    # ---- key helpers ----
    @staticmethod
    def _persona_key(user_id: str) -> str:
        return f"memory:core:{user_id}"

    @staticmethod
    def _session_key(session_id: str) -> str:
        return f"memory:session:{session_id}"

    @staticmethod
    def _buffer_key(session_id: str) -> str:
        return f"memory:session:{session_id}:turns"

    @staticmethod
    def _summary_key(user_id: str) -> str:
        return f"memory:summary:latest:{user_id}"

    # ---- 人物画像工作副本 ----
    def set_working_persona(self, user_id: str, persona: Persona, ttl_seconds: int) -> None:
        self._client.set(self._persona_key(user_id), persona.model_dump_json(), ex=int(ttl_seconds))

    def get_working_persona(self, user_id: str) -> Persona | None:
        raw = self._client.get(self._persona_key(user_id))
        if not raw:
            return None
        return Persona.model_validate_json(raw)

    def delete_working_persona(self, user_id: str) -> None:
        self._client.delete(self._persona_key(user_id))

    # ---- 会话状态 ----
    def save_session(self, session: SessionState, ttl_seconds: int) -> None:
        self._client.set(self._session_key(session.session_id), session.model_dump_json(), ex=int(ttl_seconds))

    def get_session(self, session_id: str) -> SessionState | None:
        raw = self._client.get(self._session_key(session_id))
        if not raw:
            return None
        return SessionState.model_validate_json(raw)

    def delete_session(self, session_id: str) -> None:
        self._client.delete(self._session_key(session_id), self._buffer_key(session_id))

    # ---- 回溯窗口缓冲 ----
    def _write_buffer(self, session_id: str, turns: list[DialogueTurn], ttl_seconds: int) -> None:
        payload = json.dumps([turn.model_dump(mode="json") for turn in turns], ensure_ascii=False)
        self._client.set(self._buffer_key(session_id), payload, ex=int(ttl_seconds))

    def append_buffer_turn(self, session_id: str, turn: DialogueTurn, ttl_seconds: int) -> list[DialogueTurn]:
        turns = self.get_buffer(session_id)
        turns.append(turn)
        self._write_buffer(session_id, turns, ttl_seconds)
        return turns

    def get_buffer(self, session_id: str) -> list[DialogueTurn]:
        raw = self._client.get(self._buffer_key(session_id))
        if not raw:
            return []
        data = json.loads(raw)
        return [DialogueTurn.model_validate(item) for item in data]

    def set_buffer(self, session_id: str, turns: list[DialogueTurn], ttl_seconds: int) -> None:
        if not turns:
            self._client.delete(self._buffer_key(session_id))
            return
        self._write_buffer(session_id, turns, ttl_seconds)

    def clear_buffer(self, session_id: str) -> None:
        self._client.delete(self._buffer_key(session_id))

    # ---- 最近回溯摘要缓存 ----
    def set_latest_summary(self, user_id: str, summary: str) -> None:
        self._client.set(self._summary_key(user_id), summary)

    def get_latest_summary(self, user_id: str) -> str | None:
        value = self._client.get(self._summary_key(user_id))
        return value if value else None

    def close(self) -> None:
        self._client.close()
