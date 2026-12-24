from __future__ import annotations

from .agent import MemoryAgent
from .config import Settings
from .embeddings import OpenAIEmbedder
from .exceptions import MemoryAgentError
from .llm import ChatLLM, OpenAIChatClient
from .memory_manager import MemoryManager
from .stores.milvus_memory import MilvusMemoryStore
from .stores.pg_core import PostgresCoreStore
from .stores.redis_working import RedisWorkingStore
from .summarizer import LLMSummarizer


def _extra_headers(settings: Settings) -> dict[str, str] | None:
    """opencode 网关要求 x-opencode-session 头；其他端点配置了也会原样携带。"""
    session = settings.llm_session.strip()
    if not session:
        return None
    return {"x-opencode-session": session}


def build_chat_client(settings: Settings) -> OpenAIChatClient:
    if not settings.llm_api_key:
        raise MemoryAgentError(
            "缺少 LLM_API_KEY：请在 .env 或环境变量中配置（本地免鉴权服务可填 EMPTY）"
        )
    return OpenAIChatClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        extra_headers=_extra_headers(settings),
    )


def build_embedder(settings: Settings) -> OpenAIEmbedder:
    if not settings.resolved_embedding_api_key:
        raise MemoryAgentError("缺少向量化 API Key：请配置 EMBEDDING_API_KEY 或复用 LLM_API_KEY")
    return OpenAIEmbedder(
        api_key=settings.resolved_embedding_api_key,
        base_url=settings.resolved_embedding_base_url,
        model=settings.embedding_model,
        dim=settings.embedding_dim,
        send_dimensions=settings.embedding_send_dimensions,
        timeout=settings.llm_timeout_seconds,
        extra_headers=_extra_headers(settings),
    )


def build_manager(settings: Settings, *, summarize_llm: ChatLLM | None = None) -> MemoryManager:
    """按 Settings 组装真实存储与模型客户端，并初始化表/集合结构。"""
    embedder = build_embedder(settings)
    chat_for_summary: ChatLLM = summarize_llm or build_chat_client(settings)
    manager = MemoryManager(
        core_store=PostgresCoreStore(settings.pg_dsn),
        working_store=RedisWorkingStore(settings.redis_url),
        vector_store=MilvusMemoryStore(
            uri=settings.milvus_uri,
            token=settings.milvus_token,
            db_name=settings.milvus_db,
            recollection_collection=settings.recollection_collection,
            archive_collection=settings.archive_collection,
        ),
        embedder=embedder,
        summarizer=LLMSummarizer(chat_for_summary, timezone_name=settings.memory_timezone),
        recollection_window=settings.recollection_window,
        summary_on_end=settings.summary_on_end,
        core_ttl_seconds=settings.core_ttl_seconds,
        session_ttl_seconds=settings.session_ttl_seconds,
        timezone_name=settings.memory_timezone,
    )
    try:
        manager.init_schema()
    except Exception:
        manager.close()
        raise
    return manager


def build_agent(settings: Settings) -> MemoryAgent:
    chat = build_chat_client(settings)
    manager = build_manager(settings, summarize_llm=chat)
    return MemoryAgent(
        manager,
        chat,
        max_tool_rounds=settings.agent_max_tool_rounds,
        history_max_turns=settings.agent_history_max_turns,
        timezone_name=settings.memory_timezone,
    )
