from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """所有运行配置，均可通过环境变量或工作目录下的 .env 覆盖。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM（OpenAI 兼容 chat/completions）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.3
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    # opencode 网关要求请求头 x-opencode-session；其他兼容端点可留空
    llm_session: str = ""

    # Embedding（OpenAI 兼容 embeddings；key/base_url 留空则复用 LLM 配置）
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=1536, gt=0)
    embedding_send_dimensions: bool = True

    # PostgreSQL：核心记忆（人物画像）持久层
    pg_dsn: str = "postgresql://memory:memory@localhost:15432/memory_agent"

    # Redis：会话期间人物画像工作副本 + 轮次缓冲 + 最近总结缓存
    redis_url: str = "redis://localhost:16379/0"
    core_ttl_seconds: int = Field(default=86400, gt=0)
    session_ttl_seconds: int = Field(default=86400, gt=0)

    # Milvus：回溯记忆 + 归档记忆向量库
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""
    milvus_db: str = "default"
    recollection_collection: str = "recollection_memory"
    archive_collection: str = "archive_memory"

    # 记忆策略
    recollection_window: int = Field(default=5, ge=1)
    summary_on_end: bool = True
    agent_max_tool_rounds: int = Field(default=6, ge=0)
    agent_history_max_turns: int = Field(default=50, ge=1)
    # 时间锚定：注入提示词、格式化记忆时间统一使用该 IANA 时区
    memory_timezone: str = "Asia/Shanghai"
    log_level: str = "INFO"

    # Web 前端对话框
    web_host: str = "127.0.0.1"
    web_port: int = Field(default=8000, ge=1, le=65535)

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def resolved_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url
