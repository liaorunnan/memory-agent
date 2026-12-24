from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .exceptions import MemoryAgentError
from .memory_manager import MemoryManager
from .models import PERSONA_LIST_FIELDS
from .time_utils import format_timestamp

TOOL_CONTENT_MAX_CHARS = 1200
TIME_NOTE = (
    "created_at_text 为该条记录发生/生成的本地时间与星期；原文或摘要中的相对时间"
    "（今天/明天/下周等）必须按该条记录的 created_at_text 换算为绝对日期，不能按当前时间理解。"
)


def _list_map_schema(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "description": description,
        "properties": {
            field_name: {"type": "array", "items": {"type": "string"}}
            for field_name in PERSONA_LIST_FIELDS
        },
        "additionalProperties": False,
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "core_memory_get",
            "description": "查看当前用户的人物画像（核心记忆，来自 Redis 工作副本）。画像本身每轮都会自动注入上下文，通常无需主动调用。",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "core_memory_update",
            "description": (
                "更新当前用户的人物画像（核心记忆）。只写入 Redis 工作副本，会话结束时系统自动回写 PostgreSQL。"
                "可只传需要变更的部分：summary 覆盖摘要；append/remove/replace 按键操作列表字段；"
                "执行顺序为 replace -> remove -> append。只记录长期稳定的信息。"
                "涉及时间安排时必须写成绝对日期或日期范围（YYYY-MM-DD），不要写「下周」「明天」等会失真的相对表达。"
                "必须在同一条 assistant 响应中先输出完整的用户答复正文，再附上本工具调用；严禁在没有答复正文时单独调用本工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "新的一句话人物画像摘要；不修改摘要则不要传。",
                    },
                    "append": _list_map_schema(
                        "向列表字段追加条目（自动去重）。键只能是 traits/preferences/background/goals/facts/notes。"
                    ),
                    "remove": _list_map_schema(
                        "从列表字段删除指定条目（精确匹配）。键只能是 traits/preferences/background/goals/facts/notes。"
                    ),
                    "replace": _list_map_schema(
                        "整体替换列表字段的条目。键只能是 traits/preferences/background/goals/facts/notes。"
                    ),
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recollection_search",
            "description": (
                "语义检索用户的历史回溯记忆（每 5 轮对话生成的阶段摘要）。当用户提到过去聊过的内容时优先调用。"
                "每条结果带 created_at_text（该摘要生成的本地时间与星期）；摘要中若仍出现相对时间，"
                "必须按该条记录的 created_at_text 换算，不能按当前时间理解。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题或关键词"},
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，默认 3，范围 1~10",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 3,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recollection_save",
            "description": (
                "手动保存一条回溯记忆摘要到 Milvus。通常无需调用（系统每 5 轮自动总结）；"
                "仅在用户明确要求记录阶段性结论或补充摘要时使用。摘要中的时间必须使用绝对日期或日期范围（YYYY-MM-DD）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "要保存的回溯记忆摘要（中文、条目化、300 字以内）"},
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recollection_delete",
            "description": "按 memory_id 删除一条回溯记忆。高影响操作，仅在用户明确要求删除且确认 memory_id 无误时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "回溯记忆 ID"},
                },
                "required": ["memory_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "archive_search",
            "description": (
                "语义检索用户的归档记忆（完整逐轮对话原话，user/assistant 每条消息单独向量化）。"
                "当回溯摘要不够精确或需要引用原话时使用。每条结果带 created_at_text（原话发出的本地时间与星期）；"
                "原话中的今天/明天/下周等相对时间必须按该条记录的 created_at_text 换算成绝对日期。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题或关键词"},
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，默认 5，范围 1~20",
                        "minimum": 1,
                        "maximum": 20,
                        "default": 5,
                    },
                    "session_id": {
                        "type": "string",
                        "description": "可选：只检索某个会话 ID 的归档消息；不填检索全部会话",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "archive_delete",
            "description": "按 memory_id 删除一条归档消息。高影响操作，仅在用户明确要求删除且确认 memory_id 无误时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "归档消息 ID（形如 session_id:0001:user）"},
                },
                "required": ["memory_id"],
                "additionalProperties": False,
            },
        },
    },
]


def _clip(text: str, limit: int = TOOL_CONTENT_MAX_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[: limit - 1].rstrip() + "…", True


class MemoryToolbox:
    """绑定到某次会话的记忆工具集合：把 LLM 的 function call 路由到 MemoryManager。"""

    def __init__(self, manager: MemoryManager, session_id: str, user_id: str) -> None:
        self.manager = manager
        self.session_id = session_id
        self.user_id = user_id
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "core_memory_get": self._tool_core_memory_get,
            "core_memory_update": self._tool_core_memory_update,
            "recollection_search": self._tool_recollection_search,
            "recollection_save": self._tool_recollection_save,
            "recollection_delete": self._tool_recollection_delete,
            "archive_search": self._tool_archive_search,
            "archive_delete": self._tool_archive_delete,
        }

    def schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def dispatch(self, tool_name: str, raw_arguments: Any) -> str:
        """执行工具并返回 JSON 字符串（供作为 tool message 回填给 LLM）。"""
        try:
            handler = self._handlers.get(tool_name)
            if handler is None:
                return self._error(f"未知工具: {tool_name}")
            arguments = self._parse_arguments(raw_arguments)
            payload = handler(arguments)
            return json.dumps(payload, ensure_ascii=False, default=str)
        except (MemoryAgentError, ValueError, TypeError, KeyError, PermissionError) as exc:
            return self._error(str(exc))

    # ------------------------------------------------------------- arg helpers
    @staticmethod
    def _error(message: str) -> str:
        return json.dumps({"error": message}, ensure_ascii=False)

    @staticmethod
    def _parse_arguments(raw_arguments: Any) -> dict[str, Any]:
        if raw_arguments is None or raw_arguments == "":
            return {}
        if isinstance(raw_arguments, dict):
            return raw_arguments
        if not isinstance(raw_arguments, str):
            raise ValueError("工具参数必须是 JSON 字符串")
        parsed = json.loads(raw_arguments)
        if not isinstance(parsed, dict):
            raise ValueError("工具参数必须是 JSON 对象")
        return parsed

    @staticmethod
    def _require_str(args: dict[str, Any], key: str) -> str:
        value = args.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"缺少字符串参数 '{key}' 或为空")
        return value.strip()

    @staticmethod
    def _optional_str(args: dict[str, Any], key: str) -> str | None:
        value = args.get(key)
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"参数 '{key}' 必须是字符串")
        return value.strip() or None

    @staticmethod
    def _int_arg(args: dict[str, Any], key: str, default: int) -> int:
        if key not in args or args[key] is None:
            return default
        value = args[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"参数 '{key}' 必须是整数")
        return value

    @staticmethod
    def _list_map_arg(args: dict[str, Any], key: str) -> dict[str, list[str]] | None:
        value = args.get(key)
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError(f"参数 '{key}' 必须是对象（字段名 -> 字符串列表）")
        return value

    # ---------------------------------------------------------------- handlers
    def _tool_core_memory_get(self, args: dict[str, Any]) -> dict[str, Any]:
        persona = self.manager.get_session_persona(self.session_id)
        return {
            "user_id": self.user_id,
            "persona": persona.model_dump(),
            "source": "redis_working_copy",
        }

    def _tool_core_memory_update(self, args: dict[str, Any]) -> dict[str, Any]:
        allowed = {"summary", "append", "remove", "replace"}
        unknown = set(args) - allowed
        if unknown:
            raise ValueError(f"不支持的参数: {', '.join(sorted(unknown))}")
        summary = args.get("summary")
        if summary is not None and not isinstance(summary, str):
            raise ValueError("参数 'summary' 必须是字符串")
        append = self._list_map_arg(args, "append")
        remove = self._list_map_arg(args, "remove")
        replace = self._list_map_arg(args, "replace")
        if summary is None and append is None and remove is None and replace is None:
            raise ValueError("至少提供 summary / append / remove / replace 之一")

        updated = self.manager.update_session_persona(
            self.session_id,
            summary=summary,
            append=append,
            remove=remove,
            replace=replace,
        )
        return {
            "ok": True,
            "persona": updated.model_dump(),
            "note": "已更新 Redis 人物画像工作副本；会话结束时自动回写 PostgreSQL",
        }

    def _tool_recollection_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = self._require_str(args, "query")
        top_k = self._int_arg(args, "top_k", 3)
        hits = self.manager.search_recollection(self.user_id, query, top_k=top_k)
        tz_name = getattr(self.manager, "timezone_name", None)
        return {
            "query": query,
            "count": len(hits),
            "time_note": TIME_NOTE,
            "results": [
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
            ],
        }

    def _tool_recollection_save(self, args: dict[str, Any]) -> dict[str, Any]:
        summary = self._require_str(args, "summary")
        session = self.manager.get_session(self.session_id)
        turn_end = max(1, session.turn_count)
        turn_start = max(1, turn_end - self.manager.recollection_window + 1)
        memory = self.manager.save_recollection(
            user_id=self.user_id,
            session_id=self.session_id,
            summary=summary,
            turn_start=turn_start,
            turn_end=turn_end,
        )
        return {
            "ok": True,
            "memory_id": memory.id,
            "turn_start": memory.turn_start,
            "turn_end": memory.turn_end,
            "summary": memory.summary,
            "created_at": memory.created_at,
            "created_at_text": format_timestamp(
                memory.created_at, getattr(self.manager, "timezone_name", None)
            ),
            "note": "已向量化写入 Milvus 回溯记忆；后续自动总结会以此为上一轮总结",
        }

    def _tool_recollection_delete(self, args: dict[str, Any]) -> dict[str, Any]:
        memory_id = self._require_str(args, "memory_id")
        deleted = self.manager.delete_recollection(memory_id, user_id=self.user_id)
        return {"memory_id": memory_id, "deleted": deleted}

    def _tool_archive_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = self._require_str(args, "query")
        top_k = self._int_arg(args, "top_k", 5)
        session_id = self._optional_str(args, "session_id")
        hits = self.manager.search_archive(self.user_id, query, top_k=top_k, session_id=session_id)
        tz_name = getattr(self.manager, "timezone_name", None)
        results: list[dict[str, Any]] = []
        for hit in hits:
            content, truncated = _clip(hit.memory.content)
            results.append(
                {
                    "memory_id": hit.memory.id,
                    "role": hit.memory.role,
                    "content": content,
                    "truncated": truncated,
                    "turn_index": hit.memory.turn_index,
                    "session_id": hit.memory.session_id,
                    "created_at": hit.memory.created_at,
                    "created_at_text": format_timestamp(hit.memory.created_at, tz_name),
                    "score": round(hit.score, 4),
                }
            )
        return {"query": query, "count": len(results), "time_note": TIME_NOTE, "results": results}

    def _tool_archive_delete(self, args: dict[str, Any]) -> dict[str, Any]:
        memory_id = self._require_str(args, "memory_id")
        deleted = self.manager.delete_archive(memory_id, user_id=self.user_id)
        return {"memory_id": memory_id, "deleted": deleted}
