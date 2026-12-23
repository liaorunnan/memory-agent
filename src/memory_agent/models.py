from __future__ import annotations

import itertools
import time
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

# 单条回溯摘要 / 归档消息的最大字符数（受 Milvus VARCHAR 字段与单行大小限制约束）
MAX_RECOLLECTION_SUMMARY_CHARS = 4000
MAX_ARCHIVE_CONTENT_CHARS = 12000

PERSONA_LIST_FIELDS: tuple[str, ...] = (
    "traits",
    "preferences",
    "background",
    "goals",
    "facts",
    "notes",
)

PERSONA_FIELD_LABELS: dict[str, str] = {
    "traits": "性格与沟通风格",
    "preferences": "偏好",
    "background": "背景与经历",
    "goals": "目标",
    "facts": "其他稳定事实",
    "notes": "备注",
}


def now_ts() -> int:
    """当前 UTC 时间戳（秒）。"""
    return int(datetime.now(timezone.utc).timestamp())


_ID_SEQ = itertools.count()


def new_recollection_id() -> str:
    """时间有序的回溯记忆 ID：毫秒时间戳 + 进程内序号 + 随机后缀。

    这样同一秒内连续生成多条回溯记忆时，按 (created_at, id) 也能稳定判断先后，
    避免 Redis 缓存丢失后从 Milvus 回填「上一轮总结」时选错。
    """
    ms = int(time.time() * 1000)
    seq = next(_ID_SEQ) % 100000
    return f"{ms:013d}{seq:05d}{uuid4().hex[:16]}"


def _clean_items(items: list[str] | tuple[str, ...]) -> list[str]:
    """去首尾空白、去空串、保序去重。"""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


class Persona(BaseModel):
    """核心记忆：结构化人物画像。

    保存于 PostgreSQL 的 core_memory.persona（JSONB）。会话期间 PG 中的版本会被加载到
    Redis 工作副本，Agent 通过 core_memory_update 工具增量修改 Redis 副本，会话结束时
    再整体回写 PG。
    """

    summary: str = ""
    traits: list[str] = Field(default_factory=list, description="性格与沟通风格")
    preferences: list[str] = Field(default_factory=list, description="回答语言、格式、称呼等偏好")
    background: list[str] = Field(default_factory=list, description="身份、职业、经历")
    goals: list[str] = Field(default_factory=list, description="长期/短期目标")
    facts: list[str] = Field(default_factory=list, description="其他稳定事实")
    notes: list[str] = Field(default_factory=list, description="备注/待确认信息")

    @field_validator(*PERSONA_LIST_FIELDS, mode="before")
    @classmethod
    def _coerce_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return _clean_items([value])
        if isinstance(value, (list, tuple, set)):
            return _clean_items(list(value))
        raise ValueError("人物画像的列表字段必须是字符串列表")

    def apply_update(
        self,
        *,
        summary: str | None = None,
        append: dict[str, list[str]] | None = None,
        remove: dict[str, list[str]] | None = None,
        replace: dict[str, list[str]] | None = None,
    ) -> Persona:
        """应用增量补丁并返回新画像（不修改原对象）。

        执行顺序：replace -> remove -> append；列表条目自动去空白、去重。
        传入的字段名必须属于：traits / preferences / background / goals / facts / notes。
        """
        data = self.model_dump()
        if summary is not None:
            data["summary"] = str(summary).strip()

        for op_name, op in (("replace", replace), ("remove", remove), ("append", append)):
            if op is None:
                continue
            if not isinstance(op, dict):
                raise ValueError(f"{op_name} 必须是对象（字段名 -> 字符串列表）")
            for field_name, raw_items in op.items():
                if field_name not in PERSONA_LIST_FIELDS:
                    allowed = "、".join(PERSONA_LIST_FIELDS)
                    raise ValueError(f"未知的人物画像字段 '{field_name}'，允许的字段：{allowed}")
                if isinstance(raw_items, str):
                    items = [raw_items]
                elif isinstance(raw_items, (list, tuple, set)):
                    items = [str(item) for item in raw_items]
                else:
                    raise ValueError(f"{op_name}.{field_name} 必须是字符串列表")

                cleaned = _clean_items(items)
                current: list[str] = list(data[field_name])
                if op_name == "replace":
                    data[field_name] = cleaned
                elif op_name == "remove":
                    remove_set = set(cleaned)
                    data[field_name] = [item for item in current if item not in remove_set]
                else:  # append
                    data[field_name] = _clean_items(current + cleaned)

        return Persona.model_validate(data)

    def is_empty(self) -> bool:
        return not self.summary.strip() and not any(getattr(self, field) for field in PERSONA_LIST_FIELDS)

    def render_markdown(self) -> str:
        """渲染为注入系统提示词的人物画像 Markdown（所有分区固定输出）。"""
        lines: list[str] = ["### 画像摘要", self.summary.strip() or "（暂无摘要）"]
        for field_name in PERSONA_LIST_FIELDS:
            lines.append(f"### {PERSONA_FIELD_LABELS[field_name]}")
            items: list[str] = getattr(self, field_name)
            if items:
                lines.extend(f"- {item}" for item in items)
            else:
                lines.append("- （暂无记录）")
        return "\n".join(lines)


class CoreMemory(BaseModel):
    """PG 中的一条核心记忆记录。"""

    user_id: str
    persona: Persona = Field(default_factory=Persona)
    version: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


class RecollectionMemory(BaseModel):
    """回溯记忆：对「上一轮总结 + 最近 N 轮对话」压缩后的阶段摘要，向量化存入 Milvus。"""

    id: str = Field(default_factory=new_recollection_id)
    user_id: str
    session_id: str
    summary: str
    turn_start: int = Field(ge=1)
    turn_end: int = Field(ge=1)
    created_at: int = Field(default_factory=now_ts)

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("回溯记忆摘要不能为空")
        return text

    @model_validator(mode="after")
    def _validate_turn_range(self) -> RecollectionMemory:
        if self.turn_end < self.turn_start:
            raise ValueError("turn_end 不能小于 turn_start")
        return self


class ArchiveMemory(BaseModel):
    """归档记忆：一轮对话中的单条完整消息（user / assistant），向量化存入 Milvus。"""

    id: str
    user_id: str
    session_id: str
    turn_index: int = Field(ge=1)
    role: Literal["user", "assistant"]
    content: str
    created_at: int = Field(default_factory=now_ts)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("归档记忆内容不能为空")
        return value


def make_archive_id(session_id: str, turn_index: int, role: str) -> str:
    """确定性归档 ID：同一会话同一轮同一角色重复写入时自动幂等覆盖。"""
    return f"{session_id}:{turn_index:04d}:{role}"


class RecollectionHit(BaseModel):
    memory: RecollectionMemory
    score: float


class ArchiveHit(BaseModel):
    memory: ArchiveMemory
    score: float


class DialogueTurn(BaseModel):
    """一轮完整对话（Redis 缓冲区与总结输入使用）。"""

    turn_index: int = Field(ge=1)
    user: str
    assistant: str
    created_at: int = Field(default_factory=now_ts)


class SessionState(BaseModel):
    """会话元数据（Redis 存储）。"""

    session_id: str
    user_id: str
    started_at: int = Field(default_factory=now_ts)
    turn_count: int = 0
    persona_dirty: bool = False


class SessionStartResult(BaseModel):
    session_id: str
    user_id: str
    persona: Persona
    core_version: int
    previous_summary: str | None = None


class SessionEndResult(BaseModel):
    session_id: str
    user_id: str
    turns: int
    persona_flushed: bool
    core_version: int | None = None
    final_recollection_id: str | None = None


class TurnRecordResult(BaseModel):
    turn_index: int
    archive_ids: list[str]
    recollection_ids: list[str]
