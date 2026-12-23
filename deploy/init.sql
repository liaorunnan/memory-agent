-- 核心记忆：人物画像（每用户一条，会话期间由 Redis 工作副本热更新，会话结束回写）
CREATE TABLE IF NOT EXISTS core_memory (
    user_id    TEXT PRIMARY KEY,
    persona    JSONB NOT NULL DEFAULT '{}'::jsonb,
    version    INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON TABLE core_memory IS '核心记忆：用户人物画像（JSONB）';
COMMENT ON COLUMN core_memory.persona IS 'Persona 结构：summary/traits/preferences/background/goals/facts/notes';
COMMENT ON COLUMN core_memory.version IS '每次会话结束回写时自增，用于排查并发覆盖';
