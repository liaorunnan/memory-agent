from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from pymilvus import DataType, MilvusClient

from ..models import ArchiveHit, ArchiveMemory, RecollectionHit, RecollectionMemory

logger = logging.getLogger(__name__)

# 输出字段不包含向量本身，避免检索结果携带大向量
RECOLLECTION_FIELDS = ["id", "user_id", "session_id", "summary", "turn_start", "turn_end", "created_at"]
RECOLLECTION_OUTPUT_FIELDS = [field for field in RECOLLECTION_FIELDS if field != "id"]
ARCHIVE_FIELDS = ["id", "user_id", "session_id", "turn_index", "role", "content", "created_at"]
ARCHIVE_OUTPUT_FIELDS = [field for field in ARCHIVE_FIELDS if field != "id"]

# 拉取用户全部回溯摘要时的查询上限（Milvus 单次 query 上限 16384）
_LATEST_QUERY_LIMIT = 16384


def _escape_filter_value(value: str) -> str:
    """转义 Milvus 过滤表达式中的字符串字面量。"""
    return value.replace("\\", "\\\\").replace('"', '\\"')


class MilvusMemoryStore:
    """Milvus 向量存储：管理回溯记忆与归档记忆两个 collection。"""

    def __init__(
        self,
        *,
        uri: str,
        token: str = "",
        db_name: str = "default",
        recollection_collection: str = "recollection_memory",
        archive_collection: str = "archive_memory",
    ) -> None:
        kwargs: dict[str, Any] = {"uri": uri, "token": token}
        if db_name:
            kwargs["db_name"] = db_name
        self._client = MilvusClient(**kwargs)
        self._recollection_collection = recollection_collection
        self._archive_collection = archive_collection

    # ------------------------------------------------------------------ schema
    def init_schema(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("向量维度必须大于 0")
        self._ensure_collection(self._recollection_collection, dim, self._build_recollection_schema)
        self._ensure_collection(self._archive_collection, dim, self._build_archive_schema)

    @staticmethod
    def _build_recollection_schema(schema: Any, dim: int) -> None:
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field(field_name="user_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="session_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="summary", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="turn_start", datatype=DataType.INT64)
        schema.add_field(field_name="turn_end", datatype=DataType.INT64)
        schema.add_field(field_name="created_at", datatype=DataType.INT64)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim)

    @staticmethod
    def _build_archive_schema(schema: Any, dim: int) -> None:
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=256)
        schema.add_field(field_name="user_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="session_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="turn_index", datatype=DataType.INT64)
        schema.add_field(field_name="role", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="created_at", datatype=DataType.INT64)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim)

    def _ensure_collection(
        self,
        name: str,
        dim: int,
        schema_builder: Callable[[Any, int], None],
    ) -> None:
        if self._client.has_collection(collection_name=name):
            self._validate_dimension(name, dim)
            self._client.load_collection(collection_name=name)
            return

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema_builder(schema, dim)
        index_params = self._client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        self._client.create_collection(
            collection_name=name,
            schema=schema,
            index_params=index_params,
            consistency_level="Strong",
        )
        self._client.load_collection(collection_name=name)
        logger.info("已创建 Milvus collection: %s (dim=%s)", name, dim)

    def _validate_dimension(self, name: str, dim: int) -> None:
        desc = self._client.describe_collection(collection_name=name)
        fields = desc.get("fields", []) if isinstance(desc, dict) else []
        for field in fields:
            if field.get("name") != "vector":
                continue
            params = field.get("params") or {}
            existing = params.get("dim", field.get("dim"))
            if existing is not None and int(existing) != int(dim):
                raise ValueError(
                    f"Milvus collection '{name}' 的向量维度为 {existing}，"
                    f"但当前 EMBEDDING_DIM={dim}；请修改配置或重建该 collection"
                )

    # ------------------------------------------------------------ serialization
    @staticmethod
    def _recollection_row(memory: RecollectionMemory, vector: list[float]) -> dict[str, Any]:
        return {
            "id": memory.id,
            "user_id": memory.user_id,
            "session_id": memory.session_id,
            "summary": memory.summary,
            "turn_start": memory.turn_start,
            "turn_end": memory.turn_end,
            "created_at": memory.created_at,
            "vector": [float(x) for x in vector],
        }

    @staticmethod
    def _recollection_from_row(row: dict[str, Any]) -> RecollectionMemory:
        return RecollectionMemory(
            id=str(row["id"]),
            user_id=str(row["user_id"]),
            session_id=str(row["session_id"]),
            summary=str(row["summary"]),
            turn_start=int(row["turn_start"]),
            turn_end=int(row["turn_end"]),
            created_at=int(row["created_at"]),
        )

    @staticmethod
    def _archive_row(memory: ArchiveMemory, vector: list[float]) -> dict[str, Any]:
        return {
            "id": memory.id,
            "user_id": memory.user_id,
            "session_id": memory.session_id,
            "turn_index": memory.turn_index,
            "role": memory.role,
            "content": memory.content,
            "created_at": memory.created_at,
            "vector": [float(x) for x in vector],
        }

    @staticmethod
    def _archive_from_row(row: dict[str, Any]) -> ArchiveMemory:
        return ArchiveMemory(
            id=str(row["id"]),
            user_id=str(row["user_id"]),
            session_id=str(row["session_id"]),
            turn_index=int(row["turn_index"]),
            role=row["role"],
            content=str(row["content"]),
            created_at=int(row["created_at"]),
        )

    # ---------------------------------------------------------------- 回溯记忆
    def upsert_recollection(self, memory: RecollectionMemory, vector: list[float]) -> None:
        self._client.upsert(
            collection_name=self._recollection_collection,
            data=[self._recollection_row(memory, vector)],
        )

    def get_recollection(self, memory_id: str) -> RecollectionMemory | None:
        rows = self._client.get(
            collection_name=self._recollection_collection,
            ids=[memory_id],
            output_fields=RECOLLECTION_OUTPUT_FIELDS,
        )
        if not rows:
            return None
        row = dict(rows[0])
        row.setdefault("id", memory_id)
        return self._recollection_from_row(row)

    def search_recollections(
        self,
        user_id: str,
        query_vector: list[float],
        top_k: int,
    ) -> list[RecollectionHit]:
        results = self._client.search(
            collection_name=self._recollection_collection,
            data=[[float(x) for x in query_vector]],
            filter=f'user_id == "{_escape_filter_value(user_id)}"',
            limit=int(top_k),
            output_fields=RECOLLECTION_OUTPUT_FIELDS,
            search_params={"metric_type": "COSINE", "params": {}},
        )
        hits: list[RecollectionHit] = []
        for raw_hits in results or []:
            for hit in raw_hits:
                entity = hit.get("entity") or {}
                row = {key: entity.get(key) for key in RECOLLECTION_FIELDS}
                row["id"] = hit.get("id", entity.get("id"))
                try:
                    memory = self._recollection_from_row(row)
                except Exception as exc:  # pragma: no cover - 脏数据兜底
                    logger.warning("跳过无法解析的回溯记忆命中: %s", exc)
                    continue
                hits.append(RecollectionHit(memory=memory, score=float(hit.get("distance", 0.0))))
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    def latest_recollection(self, user_id: str) -> RecollectionMemory | None:
        """取某用户 created_at 最新的一条回溯记忆（缓存失效时的兜底路径，见 MemoryManager）。"""
        rows = self._client.query(
            collection_name=self._recollection_collection,
            filter=f'user_id == "{_escape_filter_value(user_id)}"',
            output_fields=RECOLLECTION_FIELDS,
            limit=_LATEST_QUERY_LIMIT,
        )
        if not rows:
            return None
        memories: list[RecollectionMemory] = []
        for row in rows:
            try:
                memories.append(self._recollection_from_row(dict(row)))
            except Exception as exc:  # pragma: no cover
                logger.warning("跳过无法解析的回溯记忆记录: %s", exc)
        if not memories:
            return None
        return max(memories, key=lambda item: (item.created_at, item.id))

    def delete_recollection(self, memory_id: str) -> bool:
        rows = self._client.get(
            collection_name=self._recollection_collection,
            ids=[memory_id],
            output_fields=[],
        )
        if not rows:
            return False
        self._client.delete(
            collection_name=self._recollection_collection,
            filter=f'id == "{_escape_filter_value(memory_id)}"',
        )
        return True

    # ---------------------------------------------------------------- 归档记忆
    def upsert_archive(self, memory: ArchiveMemory, vector: list[float]) -> None:
        self._client.upsert(
            collection_name=self._archive_collection,
            data=[self._archive_row(memory, vector)],
        )

    def get_archive(self, memory_id: str) -> ArchiveMemory | None:
        rows = self._client.get(
            collection_name=self._archive_collection,
            ids=[memory_id],
            output_fields=ARCHIVE_OUTPUT_FIELDS,
        )
        if not rows:
            return None
        row = dict(rows[0])
        row.setdefault("id", memory_id)
        return self._archive_from_row(row)

    def search_archives(
        self,
        user_id: str,
        query_vector: list[float],
        top_k: int,
        session_id: str | None = None,
    ) -> list[ArchiveHit]:
        expr = f'user_id == "{_escape_filter_value(user_id)}"'
        if session_id:
            expr += f' and session_id == "{_escape_filter_value(session_id)}"'
        results = self._client.search(
            collection_name=self._archive_collection,
            data=[[float(x) for x in query_vector]],
            filter=expr,
            limit=int(top_k),
            output_fields=ARCHIVE_OUTPUT_FIELDS,
            search_params={"metric_type": "COSINE", "params": {}},
        )
        hits: list[ArchiveHit] = []
        for raw_hits in results or []:
            for hit in raw_hits:
                entity = hit.get("entity") or {}
                row = {key: entity.get(key) for key in ARCHIVE_FIELDS}
                row["id"] = hit.get("id", entity.get("id"))
                try:
                    memory = self._archive_from_row(row)
                except Exception as exc:  # pragma: no cover - 脏数据兜底
                    logger.warning("跳过无法解析的归档记忆命中: %s", exc)
                    continue
                hits.append(ArchiveHit(memory=memory, score=float(hit.get("distance", 0.0))))
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    def delete_archive(self, memory_id: str) -> bool:
        rows = self._client.get(
            collection_name=self._archive_collection,
            ids=[memory_id],
            output_fields=[],
        )
        if not rows:
            return False
        self._client.delete(
            collection_name=self._archive_collection,
            filter=f'id == "{_escape_filter_value(memory_id)}"',
        )
        return True

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()
