from __future__ import annotations


class MemoryAgentError(Exception):
    """memory-agent 业务异常基类。"""


class CoreMemoryExistsError(MemoryAgentError):
    """尝试创建已存在的用户核心记忆。"""


class SessionNotFoundError(MemoryAgentError):
    """会话不存在或已结束。"""


class MemoryNotFoundError(MemoryAgentError):
    """按 ID 未找到对应的回溯/归档记忆。"""


class SummarizationError(MemoryAgentError):
    """回溯记忆总结生成失败。"""


class LLMError(MemoryAgentError):
    """大模型调用失败。"""


class EmbeddingError(MemoryAgentError):
    """向量化调用或维度校验失败。"""


class AgentLoopError(MemoryAgentError):
    """Agent 工具调用循环异常。"""
