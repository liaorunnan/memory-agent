from __future__ import annotations

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from ..exceptions import CoreMemoryExistsError
from ..models import CoreMemory, Persona

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS core_memory (
    user_id    TEXT PRIMARY KEY,
    persona    JSONB NOT NULL DEFAULT '{}'::jsonb,
    version    INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

_COLUMNS = "user_id, persona, version, created_at, updated_at"


def _row_to_core(row: tuple) -> CoreMemory:
    user_id, persona, version, created_at, updated_at = row
    return CoreMemory(
        user_id=user_id,
        persona=Persona.model_validate(persona or {}),
        version=version,
        created_at=created_at,
        updated_at=updated_at,
    )


class PostgresCoreStore:
    """核心记忆（人物画像）的 PostgreSQL 存储。"""

    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 5) -> None:
        self._dsn = dsn
        self._pool = ConnectionPool(conninfo=dsn, min_size=min_size, max_size=max_size, open=True)

    def init_schema(self) -> None:
        with self._pool.connection() as conn:
            conn.execute(CREATE_TABLE_SQL)
            conn.commit()

    def get(self, user_id: str) -> CoreMemory | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM core_memory WHERE user_id = %s",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return _row_to_core(row)

    def create(self, user_id: str, persona: Persona) -> CoreMemory:
        with self._pool.connection() as conn:
            row = conn.execute(
                f"""
                INSERT INTO core_memory (user_id, persona, version, created_at, updated_at)
                VALUES (%s, %s, 1, now(), now())
                ON CONFLICT (user_id) DO NOTHING
                RETURNING {_COLUMNS}
                """,
                (user_id, Jsonb(persona.model_dump(mode="json"))),
            ).fetchone()
            conn.commit()
        if row is None:
            raise CoreMemoryExistsError(f"用户 {user_id} 的核心记忆已存在")
        return _row_to_core(row)

    def upsert(self, user_id: str, persona: Persona) -> CoreMemory:
        """写入人物画像；不存在则新建（version=1），存在则 version + 1。"""
        with self._pool.connection() as conn:
            row = conn.execute(
                f"""
                INSERT INTO core_memory (user_id, persona, version, created_at, updated_at)
                VALUES (%s, %s, 1, now(), now())
                ON CONFLICT (user_id) DO UPDATE
                SET persona = EXCLUDED.persona,
                    version = core_memory.version + 1,
                    updated_at = now()
                RETURNING {_COLUMNS}
                """,
                (user_id, Jsonb(persona.model_dump(mode="json"))),
            ).fetchone()
            conn.commit()
        assert row is not None
        return _row_to_core(row)

    def delete(self, user_id: str) -> bool:
        with self._pool.connection() as conn:
            cursor = conn.execute("DELETE FROM core_memory WHERE user_id = %s", (user_id,))
            conn.commit()
            return cursor.rowcount > 0

    def close(self) -> None:
        self._pool.close()
