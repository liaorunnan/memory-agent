from __future__ import annotations

from typing import Protocol, runtime_checkable

from .exceptions import SummarizationError
from .llm import ChatLLM
from .models import MAX_RECOLLECTION_SUMMARY_CHARS, DialogueTurn
from .prompts import RECOLLECTION_SUMMARY_SYSTEM_PROMPT, build_recollection_summary_user_prompt


@runtime_checkable
class Summarizer(Protocol):
    """回溯记忆总结器接口（便于测试替换）。"""

    def summarize(self, previous_summary: str | None, turns: list[DialogueTurn]) -> str: ...


class LLMSummarizer:
    """调用 LLM 把「上一轮总结 + 最近 N 轮对话」压缩为一条新的回溯摘要。"""

    def __init__(self, llm: ChatLLM, *, max_chars: int = MAX_RECOLLECTION_SUMMARY_CHARS) -> None:
        self._llm = llm
        self._max_chars = max_chars

    def summarize(self, previous_summary: str | None, turns: list[DialogueTurn]) -> str:
        if not turns:
            raise SummarizationError("没有可用于总结的对话轮次")
        messages = [
            {"role": "system", "content": RECOLLECTION_SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": build_recollection_summary_user_prompt(previous_summary, turns)},
        ]
        response = self._llm.chat(messages, tools=None)
        summary = (response.content or "").strip()
        if not summary:
            raise SummarizationError("LLM 返回了空白的回溯记忆摘要")
        if len(summary) > self._max_chars:
            summary = summary[: self._max_chars - 1].rstrip() + "…"
        return summary
