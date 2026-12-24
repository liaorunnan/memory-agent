from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import __version__
from .agent import AgentSession, MemoryAgent
from .bootstrap import build_agent
from .config import Settings
from .exceptions import MemoryAgentError, SessionNotFoundError
from .time_utils import format_timestamp

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"


# ---------------------------------------------------------------- request models
class CreateSessionRequest(BaseModel):
    user_id: str = Field(default="alice", min_length=1, max_length=64)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)


class SearchRequest(BaseModel):
    layer: Literal["recollection", "archive"]
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


# ------------------------------------------------------------------- session hub
@dataclass
class ActiveSession:
    agent_session: AgentSession
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionRegistry:
    """进程内活跃会话表（持久状态仍在 Redis / PG / Milvus）。"""

    def __init__(self) -> None:
        self._sessions: dict[str, ActiveSession] = {}
        self._lock = asyncio.Lock()
        self.create_lock = asyncio.Lock()

    async def add(self, agent_session: AgentSession) -> ActiveSession:
        active = ActiveSession(agent_session=agent_session)
        async with self._lock:
            self._sessions[agent_session.session_id] = active
        return active

    def get(self, session_id: str) -> ActiveSession | None:
        return self._sessions.get(session_id)

    async def remove_if_same(self, session_id: str, active: ActiveSession) -> None:
        async with self._lock:
            if self._sessions.get(session_id) is active:
                self._sessions.pop(session_id, None)

    async def pop_sessions_for_user(self, user_id: str) -> list[ActiveSession]:
        async with self._lock:
            stale = [
                active
                for active in self._sessions.values()
                if active.agent_session.user_id == user_id
            ]
            for active in stale:
                self._sessions.pop(active.agent_session.session_id, None)
            return stale


# --------------------------------------------------------------- tool event meta
TOOL_META: dict[str, dict[str, str]] = {
    "core_memory_get": {"label": "读取人物画像", "layer": "core"},
    "core_memory_update": {"label": "更新人物画像", "layer": "core"},
    "recollection_search": {"label": "检索回溯记忆", "layer": "recollection"},
    "recollection_save": {"label": "保存回溯记忆", "layer": "recollection"},
    "recollection_delete": {"label": "删除回溯记忆", "layer": "recollection"},
    "archive_search": {"label": "检索归档记忆", "layer": "archive"},
    "archive_delete": {"label": "删除归档记忆", "layer": "archive"},
}


def _parse_json_maybe(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return None
    return raw


def _tool_detail(name: str, raw_arguments: Any) -> str:
    args = _parse_json_maybe(raw_arguments)
    if not isinstance(args, dict):
        return ""
    if name in ("recollection_search", "archive_search"):
        return str(args.get("query", ""))[:80]
    if name == "core_memory_update":
        if args.get("summary"):
            return f"摘要：{str(args['summary'])[:60]}"
        return "、".join(key for key in ("append", "remove", "replace") if args.get(key))
    if name == "recollection_save":
        return str(args.get("summary", ""))[:60]
    if name in ("recollection_delete", "archive_delete"):
        return str(args.get("memory_id", ""))[:48]
    return ""


def _tool_result_summary(name: str, raw_result: Any) -> tuple[bool, str]:
    payload = _parse_json_maybe(raw_result)
    if isinstance(payload, dict) and payload.get("error"):
        return False, f"失败：{str(payload['error'])[:120]}"
    if not isinstance(payload, dict):
        return True, "已完成"
    if name in ("recollection_search", "archive_search"):
        return True, f"命中 {int(payload.get('count', 0))} 条"
    if name == "core_memory_get":
        return True, "已读取当前画像"
    if name == "core_memory_update":
        return True, "已写入 Redis 工作副本"
    if name == "recollection_save":
        return True, "已向量化写入 Milvus"
    if name in ("recollection_delete", "archive_delete"):
        return True, "已删除" if payload.get("deleted") else "未找到对应记录"
    if payload.get("ok"):
        return True, "已完成"
    return True, "已完成"


def _translate_agent_event(event: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """把 MemoryAgent 的 observer 事件翻译成前端 SSE 事件。"""
    event_type = event.get("type")
    if event_type == "thinking":
        return "status", {"message": "正在思考…"}
    if event_type == "tool_call":
        name = str(event.get("name", ""))
        meta = TOOL_META.get(name, {"label": name or "记忆工具", "layer": "core"})
        return "tool_start", {
            "name": name,
            "label": meta["label"],
            "layer": meta["layer"],
            "detail": _tool_detail(name, event.get("arguments")),
        }
    if event_type == "tool_result":
        name = str(event.get("name", ""))
        meta = TOOL_META.get(name, {"label": name or "记忆工具", "layer": "core"})
        ok, summary = _tool_result_summary(name, event.get("result"))
        return "tool_end", {
            "name": name,
            "label": meta["label"],
            "layer": meta["layer"],
            "ok": ok,
            "summary": summary,
            "detail": _tool_detail(name, event.get("arguments")),
        }
    if event_type == "delta":
        content = event.get("content")
        if content:
            return "delta", {"content": str(content)}
        return None
    return None


def _sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


def _provider_name(base_url: str) -> str:
    if "opencode.ai" in (base_url or ""):
        return "opencode"
    return "openai-compatible"


def _friendly_error(exc: Exception) -> str:
    if isinstance(exc, MemoryAgentError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


def build_session_payload(
    agent: MemoryAgent,
    agent_session: AgentSession,
    *,
    include_messages: bool = True,
) -> dict[str, Any]:
    """构造会话快照（供 API 返回；同步函数，调用方放到线程池执行）。"""
    manager = agent.manager
    session_id = agent_session.session_id
    state = manager.get_session(session_id)
    persona = manager.get_session_persona(session_id)
    progress, window = manager.get_recollection_progress(session_id)
    execution_turn_count = getattr(agent_session, "turn_count", 0)
    ingestor = getattr(agent, "ingestor", None)
    pending = ingestor.pending_count(session_id) if ingestor is not None else 0
    memory_error = ingestor.last_error(session_id) if ingestor is not None else None
    payload: dict[str, Any] = {
        "session_id": session_id,
        "user_id": agent_session.user_id,
        # 对话轮次优先体现已回复轮次；后台记忆录入完成后 Redis 中的 turn_count 会追上
        "turn_count": max(state.turn_count, execution_turn_count),
        "window_progress": progress,
        "window_size": window,
        "memory_pending": pending,
        "memory_error": memory_error,
        "core_version": agent_session.start.core_version,
        "persona": persona.model_dump(),
        "persona_markdown": persona.render_markdown(),
        "ended": False,
    }
    if include_messages:
        payload["messages"] = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in agent_session.history
        ]
    return payload


def create_app(
    *,
    agent: MemoryAgent,
    settings: Settings | None = None,
    close_agent_on_shutdown: bool = False,
) -> FastAPI:
    """创建 FastAPI 应用。agent 由调用方（main 或测试）构造后注入。"""
    if agent is None:
        raise ValueError("create_app 需要传入已构造好的 MemoryAgent")
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if close_agent_on_shutdown:
                agent.close()

    app = FastAPI(
        title="MemoryAgent",
        version=__version__,
        description="三层记忆智能体 Web 对话服务",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    registry = SessionRegistry()
    app.state.agent = agent
    app.state.registry = registry
    app.state.settings = settings

    @app.middleware("http")
    async def _static_revalidate(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            # 静态资源每次重新校验（ETag/Last-Modified），避免前端更新后浏览器继续用旧 app.js
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    # ------------------------------------------------------------- health
    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "provider": _provider_name(settings.llm_base_url),
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "recollection_window": settings.recollection_window,
        }

    # ------------------------------------------------------------ sessions
    @app.post("/api/sessions")
    async def create_session(payload: CreateSessionRequest) -> dict[str, Any]:
        user_id = payload.user_id.strip()
        if not user_id:
            raise HTTPException(status_code=400, detail="user_id 不能为空")
        # 同一用户只保留一个活跃会话；旧会话先按正常结束流程收尾（回写画像 + 清理 Redis）
        async with registry.create_lock:
            stale_sessions = await registry.pop_sessions_for_user(user_id)
            for stale in stale_sessions:
                async with stale.lock:
                    try:
                        await run_in_threadpool(agent.end_session, stale.agent_session)
                    except Exception as exc:  # pragma: no cover - 旧会话已异常结束等
                        logger.warning("自动结束旧会话失败: %s", exc)
            try:
                agent_session = await run_in_threadpool(agent.start_session, user_id)
            except Exception as exc:
                logger.exception("启动会话失败")
                raise HTTPException(status_code=503, detail=f"启动会话失败：{exc}") from exc
            await registry.add(agent_session)
        return await run_in_threadpool(build_session_payload, agent, agent_session)

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        active = registry.get(session_id)
        if active is None:
            raise HTTPException(status_code=404, detail="会话不存在或已结束")
        try:
            return await run_in_threadpool(build_session_payload, agent, active.agent_session)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/chat")
    async def chat_once(session_id: str, payload: ChatRequest) -> dict[str, Any]:
        active = registry.get(session_id)
        if active is None:
            raise HTTPException(status_code=404, detail="会话不存在或已结束")
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="消息不能为空")
        if active.lock.locked():
            raise HTTPException(status_code=409, detail="当前会话正在处理上一条消息，请稍候")

        events: list[dict[str, Any]] = []

        def observer(event: dict[str, Any]) -> None:
            events.append(event)

        try:
            async with active.lock:
                reply = await run_in_threadpool(agent.chat, active.agent_session, message, observer)
                snapshot = await run_in_threadpool(
                    build_session_payload,
                    agent,
                    active.agent_session,
                    include_messages=False,
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("chat_once 失败")
            raise HTTPException(status_code=500, detail=f"对话失败：{exc}") from exc

        turn_event = next((ev for ev in events if ev.get("type") == "turn_queued"), {})
        tool_events: list[dict[str, Any]] = []
        for ev in events:
            if ev.get("type") not in ("tool_call", "tool_result"):
                continue
            translated = _translate_agent_event(ev)
            if translated is not None:
                tool_name, tool_data = translated
                tool_events.append({"event": tool_name, **tool_data})
        return {
            "reply": reply,
            "session": snapshot,
            "turn_index": turn_event.get("turn_index"),
            # 记忆录入在后台异步执行：回复先返回，完成状态通过 GET /api/sessions/{id} 查询
            "recollection_created": None,
            "memory_async": True,
            "tools": tool_events,
        }

    @app.post("/api/sessions/{session_id}/chat/stream")
    async def chat_stream(session_id: str, payload: ChatRequest) -> StreamingResponse:
        active = registry.get(session_id)
        if active is None:
            raise HTTPException(status_code=404, detail="会话不存在或已结束")
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="消息不能为空")
        if active.lock.locked():
            raise HTTPException(status_code=409, detail="当前会话正在处理上一条消息，请稍候")

        async def event_generator() -> AsyncIterator[str]:
            async with active.lock:
                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

                def observer(event: dict[str, Any]) -> None:
                    loop.call_soon_threadsafe(queue.put_nowait, event)

                def worker() -> None:
                    try:
                        reply = agent.chat(active.agent_session, message, observer)
                        # 先发送最终回答（前端立刻结束流式光标），再构建并发送会话快照
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            {"type": "__final__", "content": reply},
                        )
                        snapshot = build_session_payload(
                            agent,
                            active.agent_session,
                            include_messages=False,
                        )
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            {"type": "__done__", "snapshot": snapshot},
                        )
                    except Exception as exc:  # noqa: BLE001 - 错误转成 SSE error 事件返回前端
                        logger.exception("chat_stream 处理失败")
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            {"type": "__error__", "message": _friendly_error(exc)},
                        )
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                task = asyncio.create_task(asyncio.to_thread(worker))
                last_turn: dict[str, Any] = {}
                try:
                    yield _sse("status", {"message": "正在思考…"})
                    while True:
                        event = await queue.get()
                        if event is None:
                            break
                        event_type = event.get("type")
                        if event_type == "__final__":
                            yield _sse("final", {"content": event["content"]})
                        elif event_type == "__done__":
                            snapshot = event["snapshot"]
                            yield _sse(
                                "done",
                                {
                                    **snapshot,
                                    "turn_index": last_turn.get("turn_index"),
                                    # 后台任务尚未同步完成，回溯是否生成以后续快照为准
                                    "recollection_created": None,
                                    "memory_async": True,
                                },
                            )
                        elif event_type == "__error__":
                            yield _sse("error", {"message": event["message"]})
                        elif event_type == "turn_queued":
                            last_turn.clear()
                            last_turn.update(event)
                        else:
                            translated = _translate_agent_event(event)
                            if translated is not None:
                                yield _sse(translated[0], translated[1])
                finally:
                    if not task.done():
                        try:
                            await asyncio.shield(task)
                        except asyncio.CancelledError:  # pragma: no cover - 客户端断开
                            pass
                    else:
                        await task

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/sessions/{session_id}/end")
    async def end_session(session_id: str) -> dict[str, Any]:
        active = registry.get(session_id)
        if active is None:
            raise HTTPException(status_code=404, detail="会话不存在或已结束")
        if active.lock.locked():
            raise HTTPException(status_code=409, detail="当前会话正在处理消息，请稍候再结束")
        async with active.lock:
            if registry.get(session_id) is not active:
                raise HTTPException(status_code=404, detail="会话不存在或已结束")
            try:
                result = await run_in_threadpool(agent.end_session, active.agent_session)
            except SessionNotFoundError as exc:
                await registry.remove_if_same(session_id, active)
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("结束会话失败")
                raise HTTPException(status_code=500, detail=f"结束会话失败：{exc}") from exc
            await registry.remove_if_same(session_id, active)
        return result.model_dump()

    @app.post("/api/sessions/{session_id}/search")
    async def search_memory(session_id: str, payload: SearchRequest) -> dict[str, Any]:
        active = registry.get(session_id)
        if active is None:
            raise HTTPException(status_code=404, detail="会话不存在或已结束")
        query = payload.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="检索内容不能为空")
        user_id = active.agent_session.user_id
        manager = agent.manager
        tz_name = getattr(manager, "timezone_name", None)
        try:
            if payload.layer == "recollection":
                hits = await run_in_threadpool(
                    manager.search_recollection, user_id, query, payload.top_k
                )
                results = [
                    {
                        "memory_id": hit.memory.id,
                        "summary": hit.memory.summary,
                        "turn_start": hit.memory.turn_start,
                        "turn_end": hit.memory.turn_end,
                        "session_id": hit.memory.session_id,
                        "created_at": hit.memory.created_at,
                        "created_at_text": format_timestamp(hit.memory.created_at, tz_name),
                        "score": round(hit.score, 4),
                    }
                    for hit in hits
                ]
            else:
                archive_hits = await run_in_threadpool(
                    manager.search_archive, user_id, query, payload.top_k
                )
                results = [
                    {
                        "memory_id": hit.memory.id,
                        "role": hit.memory.role,
                        "content": hit.memory.content,
                        "turn_index": hit.memory.turn_index,
                        "session_id": hit.memory.session_id,
                        "created_at": hit.memory.created_at,
                        "created_at_text": format_timestamp(hit.memory.created_at, tz_name),
                        "score": round(hit.score, 4),
                    }
                    for hit in archive_hits
                ]
        except Exception as exc:
            logger.exception("记忆检索失败")
            raise HTTPException(status_code=500, detail=f"检索失败：{exc}") from exc
        return {
            "layer": payload.layer,
            "query": query,
            "count": len(results),
            "results": results,
        }

    # ------------------------------------------------------------- static UI
    if not WEB_DIR.exists():  # pragma: no cover - 打包/部署异常提示
        raise RuntimeError(f"前端静态资源目录不存在: {WEB_DIR}")
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(
            WEB_DIR / "index.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    return app


def build_parser() -> argparse.ArgumentParser:
    settings = Settings()
    parser = argparse.ArgumentParser(
        prog="memory-agent-web",
        description="MemoryAgent Web 前端对话框服务（三层记忆智能体）",
    )
    parser.add_argument("--host", default=settings.web_host, help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=settings.web_port, help="监听端口（默认 8000）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    try:
        agent = build_agent(settings)
    except Exception as exc:
        print(f"[启动失败] {exc}", file=sys.stderr)
        return 1
    # 后台预热到网关的连接（GET /models，不消耗推理配额），降低首个对话请求的握手耗时
    threading.Thread(target=agent.warmup, name="memory-agent-warmup", daemon=True).start()
    app = create_app(agent=agent, settings=settings, close_agent_on_shutdown=True)
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(f"MemoryAgent Web 已启动：http://{display_host}:{args.port} （Ctrl+C 停止）", flush=True)
    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level=settings.log_level.lower(),
            access_log=False,
        )
    finally:
        # 若 uvicorn 未触发 lifespan shutdown（例如启动异常），确保连接与后台队列关闭
        try:
            agent.close()
        except Exception:  # pragma: no cover
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
