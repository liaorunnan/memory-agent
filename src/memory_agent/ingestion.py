"""后台记忆录入队列。

对话主流程只负责生成回复；每轮的归档向量化、Milvus 写入、回溯窗口推进与 LLM 总结
统一提交到本队列异步执行，避免阻塞用户看到回复或继续发送下一条消息。

设计要点：
- **同会话严格串行**：同一 session 的多个任务按提交顺序依次执行（保证 turn_index、
  回溯窗口与「上一轮总结」顺序稳定）。
- **跨会话并发**：不同 session 由线程池并行处理，一个会话的长总结不阻塞其他会话。
- **失败隔离**：后台任务异常只记录日志并写入 `last_error(session_id)`，不会回传给
  主对话流程；`Future` 仍携带异常，供显式观察。
- **可收尾等待**：`end_session` 前调用 `wait_session` 等待该会话全部后台任务落盘；
  服务关闭时 `close()` 排空队列。
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from .memory_manager import MemoryManager
from .models import TurnRecordResult

logger = logging.getLogger(__name__)


class BackgroundIngestor:
    """按会话保序的后台记忆写入器。"""

    def __init__(self, manager: MemoryManager, *, max_workers: int = 4) -> None:
        if max_workers < 1:
            raise ValueError("max_workers 必须大于等于 1")
        self._manager = manager
        self._executor = ThreadPoolExecutor(
            max_workers=int(max_workers),
            thread_name_prefix="memory-ingest",
        )
        self._condition = threading.Condition()
        self._tails: dict[str, Future[Any]] = {}
        self._pending: dict[str, int] = {}
        self._errors: dict[str, str] = {}
        self._closed = False

    @property
    def manager(self) -> MemoryManager:
        return self._manager

    def submit(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        *,
        turn_index: int | None = None,
        created_at: int | None = None,
    ) -> Future[TurnRecordResult]:
        """提交一轮记忆录入任务；立即返回 Future，不等待执行。"""
        with self._condition:
            if self._closed:
                raise RuntimeError("后台记忆录入队列已关闭")
            prev = self._tails.get(session_id)
            self._pending[session_id] = self._pending.get(session_id, 0) + 1
            self._errors.pop(session_id, None)
            future_ref: dict[str, Future[TurnRecordResult] | None] = {"future": None}

            def job() -> TurnRecordResult:
                # 同会话前序任务先完成（即使前序失败，也继续执行后续轮次）
                if prev is not None:
                    try:
                        prev.result()
                    except Exception:
                        pass
                try:
                    return self._manager.record_turn(
                        session_id,
                        user_text,
                        assistant_text,
                        turn_index=turn_index,
                        created_at=created_at,
                    )
                except Exception as exc:
                    logger.exception(
                        "后台记忆录入失败: session_id=%s turn_index=%s",
                        session_id,
                        turn_index,
                    )
                    with self._condition:
                        self._errors[session_id] = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    current = future_ref["future"]
                    with self._condition:
                        remaining = self._pending.get(session_id, 1) - 1
                        if remaining <= 0:
                            self._pending.pop(session_id, None)
                        else:
                            self._pending[session_id] = remaining
                        if current is not None and self._tails.get(session_id) is current:
                            self._tails.pop(session_id, None)
                        self._condition.notify_all()

            try:
                future = self._executor.submit(job)
            except Exception:
                remaining = self._pending.get(session_id, 1) - 1
                if remaining <= 0:
                    self._pending.pop(session_id, None)
                else:
                    self._pending[session_id] = remaining
                self._condition.notify_all()
                raise
            future_ref["future"] = future
            self._tails[session_id] = future
            return future

    def pending_count(self, session_id: str | None = None) -> int:
        """未完成的记忆录入任务数（指定会话或全局）。"""
        with self._condition:
            if session_id is None:
                return sum(self._pending.values())
            return self._pending.get(session_id, 0)

    def last_error(self, session_id: str) -> str | None:
        """该会话最近一次后台录入失败原因；成功提交新任务时清空。"""
        with self._condition:
            return self._errors.get(session_id)

    def wait_session(self, session_id: str, timeout: float | None = None) -> None:
        """等待某会话所有已提交的记忆录入任务完成（失败也会正常返回，错误见 last_error）。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._pending.get(session_id, 0) > 0:
                if deadline is None:
                    self._condition.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"等待会话 {session_id} 的后台记忆录入超时")
                self._condition.wait(timeout=remaining)

    def wait_all(self, timeout: float | None = None) -> None:
        """等待所有会话的后台录入任务完成。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._pending:
                if deadline is None:
                    self._condition.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("等待后台记忆录入队列清空超时")
                self._condition.wait(timeout=remaining)

    def close(self, *, wait: bool = True) -> None:
        """停止接收新任务；默认等待队列中任务全部完成并关闭线程池。"""
        with self._condition:
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=False)
