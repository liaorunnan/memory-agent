# 架构与实现详解

本文档是 `memory-agent` 的技术细节权威说明：数据模型、存储结构、会话时序、统一 CRUD 契约、工具协议与失败边界。修改行为或接口时请同步更新本文件。

## 1. 组件与职责

| 组件 | 文件 | 职责 |
|------|------|------|
| `Settings` | `config.py` | 读取环境变量 / `.env`，集中配置模型、存储、记忆策略 |
| 数据模型 | `models.py` | `Persona`、`CoreMemory`、`RecollectionMemory`、`ArchiveMemory`、`DialogueTurn`、`SessionState` 及结果模型 |
| `MemoryManager` | `memory_manager.py` | 三层记忆统一 CRUD + 会话生命周期（PG→Redis 载入、窗口总结、Redis→PG 回写） |
| `MemoryToolbox` | `tools.py` | 7 个 function calling 工具 schema 与调度，错误转 JSON 回填 |
| `MemoryAgent` | `agent.py` | 对话循环：每轮注入画像 → LLM + 工具循环 → 自动归档 / 推进回溯窗口 |
| `LLMSummarizer` | `summarizer.py` | 把「上一轮总结 + 最近 N 轮对话」压缩为回溯摘要 |
| 存储适配 | `stores/pg_core.py`、`stores/redis_working.py`、`stores/milvus_memory.py` | 分别实现 `CoreStore`、`WorkingStore`、`VectorStore` 协议 |
| 模型客户端 | `llm.py`、`embeddings.py` | OpenAI 兼容的 chat/tool calling 与 embeddings 客户端 |
| `bootstrap.py` / `cli.py` | 组装真实依赖 / 命令行对话 |

## 2. 数据模型

### 2.1 Persona（核心记忆）

```json
{
  "summary": "一句话人物画像",
  "traits": ["沟通风格、性格"],
  "preferences": ["回答语言、格式、称呼等偏好"],
  "background": ["身份、职业、经历"],
  "goals": ["长期/短期目标"],
  "facts": ["其他稳定事实"],
  "notes": ["备注/待确认信息"]
}
```

`Persona.apply_update(summary=None, append=None, remove=None, replace=None)`：

- 返回新对象，不修改原画像；`summary` 覆盖摘要（去首尾空白）。
- `append` / `remove` / `replace` 的键只能是上述 6 个列表字段，否则抛 `ValueError`。
- 执行顺序固定：`replace` → `remove` → `append`。
- 所有列表条目自动去首尾空白、去空串、保序去重。

`Persona.render_markdown()` 固定输出 7 个分区（画像摘要 + 6 个列表字段），空列表写 `- （暂无记录）`，空摘要写 `（暂无摘要）`，用于注入 system prompt。

### 2.2 PostgreSQL 表 `core_memory`

```sql
CREATE TABLE IF NOT EXISTS core_memory (
    user_id    TEXT PRIMARY KEY,
    persona    JSONB NOT NULL DEFAULT '{}'::jsonb,
    version    INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

- `create()` 以 `INSERT ... ON CONFLICT DO NOTHING RETURNING` 实现，冲突时抛 `CoreMemoryExistsError`。
- `upsert()` 不存在时 `version=1`，存在时 `version = core_memory.version + 1`、刷新 `updated_at`。
- 建表同时由 `deploy/init.sql`（docker 首次启动）和 `PostgresCoreStore.init_schema()`（幂等 `CREATE TABLE IF NOT EXISTS`）保证。

### 2.3 RecollectionMemory（回溯记忆）

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | VARCHAR(128) PK | `new_recollection_id()`：13 位毫秒时间戳 + 5 位进程内序号 + 16 位随机 hex，按字符串排序即时间顺序 |
| `user_id` | VARCHAR(128) | 用户隔离过滤键 |
| `session_id` | VARCHAR(128) | 生成该摘要的会话 |
| `summary` | VARCHAR(65535) | 摘要正文，入库前限制 ≤ 4000 字符 |
| `turn_start` / `turn_end` | INT64 | 覆盖的会话内轮次区间（`turn_end >= turn_start >= 1`） |
| `created_at` | INT64 | Unix 秒时间戳 |
| `vector` | FLOAT_VECTOR(dim) | `summary` 的向量 |

`id` 设计为时间有序，使 `(created_at, id)` 在秒级时间戳相同的情况下仍能稳定判断「最新一条回溯记忆」。

### 2.4 ArchiveMemory（归档记忆）

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | VARCHAR(256) PK | 确定性：`{session_id}:{turn_index:04d}:{role}` |
| `user_id` | VARCHAR(128) | 用户隔离过滤键 |
| `session_id` | VARCHAR(128) | 会话 ID |
| `turn_index` | INT64 | 会话内第几轮（从 1 开始） |
| `role` | VARCHAR(32) | `user` 或 `assistant` |
| `content` | VARCHAR(65535) | 原始消息，入库前限制 ≤ 12000 字符 |
| `created_at` | INT64 | Unix 秒时间戳 |
| `vector` | FLOAT_VECTOR(dim) | `content` 的向量 |

同一会话同一轮同一角色重复写入即 upsert 覆盖（幂等）；`MemoryManager.update_archive` 也复用该幂等写入实现「改 + 重新向量化」。

## 3. 存储结构

### 3.1 Redis Key（`RedisWorkingStore`）

| Key | 类型 | TTL | 内容 |
|-----|------|-----|------|
| `memory:core:{user_id}` | String(JSON) | `max(CORE_TTL_SECONDS, SESSION_TTL_SECONDS)` | 人物画像工作副本 |
| `memory:session:{session_id}` | String(JSON) | `SESSION_TTL_SECONDS`（每次保存刷新） | `SessionState`：`session_id/user_id/started_at/turn_count/persona_dirty` |
| `memory:session:{session_id}:turns` | String(JSON 数组) | `SESSION_TTL_SECONDS`（每次写入刷新） | 当前回溯窗口缓冲的 `DialogueTurn` 列表 |
| `memory:summary:latest:{user_id}` | String | 无 | 最近一次回溯摘要文本（缓存，用于下一次总结的「上一轮总结」） |

### 3.2 Milvus Collection（`MilvusMemoryStore`）

两个 collection 结构一致：`id` 为 VARCHAR 主键（`auto_id=False`），`vector` 为 `FLOAT_VECTOR(dim)`，索引使用 `AUTOINDEX` + `COSINE`，collection `consistency_level="Strong"`，创建后调用 `load_collection`。

- `init_schema(dim)` 幂等：collection 已存在时校验其 `vector` 维度与当前 `EMBEDDING_DIM` 一致（不一致抛 `ValueError`），并确保已 load；不存在才创建。
- 检索通过 `filter='user_id == "..."'` 做标量过滤（归档可选追加 `and session_id == "..."`），字符串字面量转义 `\` 与 `"`。
- 检索 `output_fields` 不包含 `vector`；`pymilvus` 返回的 `distance` 即余弦相似度（越大越相关），结果在客户端再次按 `score` 降序排序并截断 `top_k`。
- 删除使用 `filter='id == "..."'`，删除前先 `get` 判断是否存在，返回 `bool`。
- `latest_recollection(user_id)`：`query(..., filter=user_id, limit=16384)` 后按 `(created_at, id)` 取最大；仅在 Redis 最近总结缓存缺失时作为兜底调用。

## 4. 会话时序

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant A as MemoryAgent
    participant M as MemoryManager
    participant R as Redis
    participant P as PostgreSQL
    participant L as LLM
    participant V as Milvus

    Note over U,V: 会话开始 start_session(user_id)
    A->>M: start_session
    M->>P: get(user_id)，不存在则 create(空 Persona)
    P-->>M: CoreMemory(persona, version)
    M->>R: set memory:core:{user_id} = persona (TTL)
    M->>R: save session state + clear buffer
    M->>R: get latest summary cache（缺失则回退 Milvus）
    M-->>A: session_id + persona + previous_summary

    Note over U,V: 每轮对话 chat(session, user_message)
    A->>M: get_session_persona(session_id)
    M->>R: get memory:core:{user_id}
    M-->>A: 最新 Persona → render_markdown()
    A->>L: messages=[system(含完整画像), 历史, 用户消息] + 7 tools
    loop 最多 AGENT_MAX_TOOL_ROUNDS 轮
        L-->>A: tool_calls 或最终回答
        A->>M: 工具路由（改画像只写 Redis / 检索 Milvus）
        A->>A: 工具后立即重建 system prompt（刷新画像）
    end
    A->>M: record_turn(session_id, user_text, final_answer)
    M->>V: upsert archive(user) + archive(assistant)（各自向量化）
    M->>R: append 轮次到 buffer + turn_count + 1
    alt buffer 长度 >= window(5)
        M->>L: summarize(上一轮总结, 最近 5 轮)
        L-->>M: 新摘要
        M->>V: upsert recollection（向量化）
        M->>R: set latest summary cache + 清空已消费窗口
    end
    A-->>U: final_answer

    Note over U,V: 会话结束 end_session(session_id)
    A->>M: end_session
    alt persona_dirty == true 且工作副本存在
        M->>P: upsert(persona)（version + 1）
    end
    alt buffer 非空且 SUMMARY_ON_END == true
        M->>L: summarize(上一轮总结, 剩余轮次)
        M->>V: upsert recollection
    end
    M->>R: 清空 buffer、删除工作副本与会话状态
    M-->>A: SessionEndResult(turns, persona_flushed, core_version, final_recollection_id)
```

### 4.1 会话开始

- `start_session(user_id)` 先读 PG；用户不存在则创建空 `Persona`（`version=1`）。
- 无条件用 PG 版本覆盖 Redis `memory:core:{user_id}`（即使上次会话异常退出留下旧工作副本，也以持久层为准）。
- 新 `session_id = uuid4().hex`，写 `SessionState(turn_count=0, persona_dirty=False)`，清空 buffer。
- 读取 `previous_summary`：Redis `memory:summary:latest:{user_id}` → 缺失时查询 Milvus 最新回溯记忆并回填缓存。

### 4.2 会话中的核心记忆更新

- `update_session_persona(session_id, ...)` 只读写 Redis 工作副本并置 `persona_dirty=True`，**不触碰 PG**。
- `get_session_persona(session_id)` 若发现工作副本缺失（例如人为清理 / 过期），会从 PG 重新载入兜底。
- 工具 `core_memory_update` 调用的就是 `update_session_persona`；`MemoryAgent` 在工具执行后立即重建 system prompt，确保模型在后续工具轮次中看到最新画像。

### 4.3 每轮记录与回溯窗口

`record_turn` 顺序：

1. 校验 `user_text` / `assistant_text` 非空。
2. `turn_index = session.turn_count + 1`；生成同一 `created_at` 的时间戳。
3. `append_archive` 两次（user 后 assistant），各自 embed + Milvus upsert。
4. 更新并保存 `SessionState(turn_count=turn_index)`。
5. 把 `DialogueTurn` 追加到 Redis buffer。
6. `while len(buffer) >= window`：取前 `window` 轮调 `_summarize_and_save`；记录新回溯 ID；从 buffer 移除已消费轮次。
7. 把剩余 buffer 写回 Redis（为空则删除 key）。

`_summarize_and_save`：

- 读取「上一轮总结」（同 `_load_latest_summary`），调用 `self.summarizer.summarize(previous, turns)`。
- 校验摘要非空并写入 `save_recollection`（截断 ≤ 4000 字符、embedding、Milvus upsert、更新 Redis 最近总结缓存）。

错误行为：若第 6 步总结失败（如 LLM 报错），异常向上抛出；归档、轮次计数和 buffer 均已更新，下一轮 `record_turn` 会再次满足 `len(buffer) >= window` 并重试总结（自愈）。若未配置 `summarizer` 会在满窗口时抛 `SummarizationError`。

### 4.4 会话结束

1. `get_working_persona`；若 `persona_dirty` 且副本存在 → `core_store.upsert` 回写 PG（`version + 1`），`persona_flushed=True`。
2. 若 `persona_dirty` 但工作副本不存在（极端过期场景）→ 跳过回写并记录 warning，不用空对象覆盖 PG。
3. 若 buffer 非空且 `SUMMARY_ON_END` → 对剩余轮次做一次收尾总结（覆盖区间为 buffer 首尾轮次）。
4. 清空 buffer、删除 Redis 人物画像工作副本、删除会话状态 key（保留最近总结缓存）。
5. 返回 `SessionEndResult`；会话已删除后再次调用 `end_session` 抛 `SessionNotFoundError`。

## 5. MemoryManager 公共 API

| 类别 | 方法 | 说明 |
|------|------|------|
| 初始化 | `init_schema()` / `close()` | 初始化 PG 表与 Milvus collections / 关闭存储连接 |
| 核心记忆 | `create_core_memory(user_id, persona=None)` | 创建；已存在抛 `CoreMemoryExistsError` |
| | `get_core_memory(user_id)` | 读取 PG 版本 |
| | `update_core_memory(user_id, persona)` | 整体覆盖 PG 画像（version + 1，管理/迁移用） |
| | `delete_core_memory(user_id)` | 删除 PG 画像 |
| 会话 | `start_session(user_id)` | 见 §4.1 |
| | `get_session(session_id)` | 取 `SessionState`；不存在抛 `SessionNotFoundError` |
| | `get_session_persona(session_id)` | 读 Redis 工作副本，缺失回退 PG |
| | `update_session_persona(session_id, summary/append/remove/replace)` | 增量更新 Redis 工作副本并标记 dirty |
| | `record_turn(session_id, user_text, assistant_text)` | 见 §4.3 |
| | `end_session(session_id)` | 见 §4.4 |
| 回溯记忆 | `save_recollection(user_id, session_id, summary, turn_start, turn_end, created_at=None)` | 向量化写入 + 更新最近总结缓存 |
| | `get_recollection(memory_id)` | 按 ID 取 |
| | `search_recollection(user_id, query, top_k=3)` | 语义检索（top_k 上限 20） |
| | `update_recollection(memory_id, summary/turn_start/turn_end)` | 重新向量化覆盖；不存在抛 `MemoryNotFoundError`；若命中最近总结缓存则同步更新 |
| | `delete_recollection(memory_id, user_id=None)` | 删除；传 `user_id` 校验归属，跨用户抛 `PermissionError` |
| 归档记忆 | `append_archive(user_id, session_id, turn_index, role, content, created_at=None)` | 向量化 upsert（确定性 ID） |
| | `get_archive(memory_id)` | 按 ID 取 |
| | `search_archive(user_id, query, top_k=5, session_id=None)` | 语义检索，可按会话过滤（top_k 上限 50） |
| | `update_archive(memory_id, content)` | 重新向量化覆盖；不存在抛 `MemoryNotFoundError` |
| | `delete_archive(memory_id, user_id=None)` | 删除；传 `user_id` 校验归属 |

所有 `search_*` 的 `query` 去空白后不能为空；`top_k` 必须是 ≥ 1 的整数（`None` 取默认值）。

## 6. 工具协议（MemoryToolbox）

工具使用 OpenAI `tools` 格式（`type: "function"`）。`MemoryToolbox.dispatch(name, raw_arguments)` 接收模型返回的函数名与 JSON 字符串参数，返回 JSON 字符串：

- 成功：`{"ok": true, ...}` 或查询结果 `{"query": ..., "count": ..., "results": [...]}`。
- 失败：`{"error": "<原因>"}`，捕获 `MemoryAgentError` / `ValueError` / `TypeError` / `PermissionError` 等业务可恢复错误，不抛出到对话循环。
- `raw_arguments` 允许 `""` / `None`（视为 `{}`）或 JSON 对象字符串；非法 JSON / 非对象返回 error JSON。
- 所有检索与删除自动绑定当前会话的 `user_id`，模型无法跨用户读取或删除。

| 工具 | 参数（JSON Schema 要点） | 返回关键字段 |
|------|--------------------------|--------------|
| `core_memory_get` | 无 | `user_id`、`persona`、`source="redis_working_copy"` |
| `core_memory_update` | `summary?`、`append?`、`remove?`、`replace?`（列表字段对象，`additionalProperties: false`） | `ok`、`persona`、`note` |
| `recollection_search` | `query`（必填）、`top_k`（1~10，默认 3） | `results[]`：`memory_id/summary/turn_start/turn_end/session_id/created_at/score` |
| `recollection_save` | `summary`（必填） | `ok`、`memory_id`、`turn_start`、`turn_end`（按当前会话轮次回推最近窗口） |
| `recollection_delete` | `memory_id`（必填） | `memory_id`、`deleted` |
| `archive_search` | `query`（必填）、`top_k`（1~20，默认 5）、`session_id?` | `results[]`：`memory_id/role/content/truncated/turn_index/session_id/created_at/score`（内容超 1200 字符裁剪并标记 `truncated`） |
| `archive_delete` | `memory_id`（必填） | `memory_id`、`deleted` |

未暴露的工具操作：归档新增/修改不开放给模型（由 `record_turn` 自动完成，避免重复或篡改原话）；核心记忆整条删除不开放给模型（由 `MemoryManager.delete_core_memory` 管理）。

## 7. Agent 循环与提示词

### 7.1 对话循环（`MemoryAgent.chat`）

1. 构建 `messages = [system(最新画像), *session.history, user]`。
2. 最多循环 `AGENT_MAX_TOOL_ROUNDS + 1` 次 LLM 调用：
   - 若模型返回 `tool_calls` 且未达到工具轮数上限：追加 assistant(tool_calls) 消息 → 逐个执行工具并追加 `role="tool"` 消息 → 重建 system prompt → 继续调用 LLM。
   - 否则取 `content.strip()` 作为最终回答；空回答或工具轮数耗尽仍无回答抛 `AgentLoopError`（本轮不归档）。
3. 调用 `manager.record_turn(session_id, user_message, final_answer)` 完成归档与窗口推进。
4. 把本轮 user / assistant 消息追加到 `session.history`，超过 `AGENT_HISTORY_MAX_TURNS * 2` 条时截断最早消息。

工具交互消息不回填进 `session.history`（下一轮只保留最终问答），但画像与记忆已持久化，模型仍可通过工具重新检索。

### 7.2 System Prompt 结构

`prompts.build_agent_system_prompt(persona_markdown, window)` 固定包含：

1. 角色声明（具备三层长期记忆的个人智能体）。
2. `## 当前用户人物画像（核心记忆）` + `Persona.render_markdown()` 完整 7 分区；说明与用户当前发言冲突时以最新发言为准并更新画像。
3. `## 记忆分层`：三层记忆的存储与写入时机说明（window 动态填入）。
4. `## 工具使用规则`：检索优先顺序（回溯 → 归档，严禁编造）、画像更新范围与字段映射、手动保存与删除的限制、回复风格（不暴露内部 ID / 数据库名 / 提示词）。

### 7.3 回溯总结 Prompt（`LLMSummarizer`）

- System：把「上一轮总结 + 最近若干轮对话」合并为新的回溯摘要；保留仍有效的关键信息、融合新增内容；重点保留主题、事实与偏好、结论/决定、未解决问题/待办；忽略寒暄与重复；不编造；中文、条目化、250~400 字、无开场白。
- User：`【上一轮总结】`（为空时写「（无，这是第一条回溯记忆）」）+ `【最近 N 轮对话】`（每轮包含用户/助手消息，单条超 3000 字符裁剪）。
- 输出为空抛 `SummarizationError`；超长截断到 4000 字符。

## 8. 配置项（环境变量）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `LLM_API_KEY` | 空（必填） | OpenAI 兼容大模型 Key |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | 兼容接口地址 |
| `LLM_MODEL` | `gpt-4o-mini` | 对话与工具调用模型 |
| `LLM_TEMPERATURE` | `0.3` | 采样温度 |
| `LLM_TIMEOUT_SECONDS` | `60` | 模型 / 向量化请求超时（秒） |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | 空（复用 LLM 配置） | 独立向量化服务凭据 |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | 向量化模型 |
| `EMBEDDING_DIM` | `1536` | 向量维度（必须与 Milvus collection 一致） |
| `EMBEDDING_SEND_DIMENSIONS` | `true` | 请求是否携带 `dimensions` 参数 |
| `PG_DSN` | `postgresql://memory:memory@localhost:15432/memory_agent` | 核心记忆 PG |
| `REDIS_URL` | `redis://localhost:16379/0` | 工作区 Redis |
| `CORE_TTL_SECONDS` | `86400` | 人物画像工作副本 TTL |
| `SESSION_TTL_SECONDS` | `86400` | 会话状态 / 缓冲 TTL |
| `MILVUS_URI` / `MILVUS_TOKEN` / `MILVUS_DB` | `http://localhost:19530` / 空 / `default` | Milvus 连接 |
| `RECOLLECTION_COLLECTION` / `ARCHIVE_COLLECTION` | `recollection_memory` / `archive_memory` | 两个 collection 名 |
| `RECOLLECTION_WINDOW` | `5` | 每多少轮触发回溯总结 |
| `SUMMARY_ON_END` | `true` | 会话结束是否总结不足一个窗口的剩余轮次 |
| `AGENT_MAX_TOOL_ROUNDS` | `6` | 单轮最大工具调用轮数 |
| `AGENT_HISTORY_MAX_TURNS` | `50` | 会话内保留的最近历史轮数 |
| `LOG_LEVEL` | `INFO` | 日志级别 |

## 9. 失败与边界清单

| 场景 | 行为 |
|------|------|
| 用户不存在于 PG | `start_session` 自动创建空画像（version=1）并写入 Redis |
| 上次会话残留 Redis 工作副本 | `start_session` 以 PG 版本无条件覆盖 |
| 会话中未修改画像 | `end_session` 不回写 PG（`persona_flushed=false`，version 不变），清理工作副本 |
| 多次修改画像 | 会话中只更新 Redis；结束只触发一次 PG version + 1 |
| 工作副本异常丢失 | 读取时回退 PG；结束跳过回写并 warning |
| 第 5 轮总结失败 | 本轮异常上抛；buffer 仍保留 5 轮，下一轮重试总结 |
| 摘要为空 | `SummarizationError` |
| Redis 最近总结缓存丢失 | 从 Milvus 最新回溯记忆回填（按 `(created_at, id)`） |
| 跨用户检索 | `filter user_id ==` 标量过滤，恒不返回其他用户记录 |
| 跨用户删除 | `PermissionError` → 工具层转为 error JSON |
| 工具参数非法 | 工具层转为 error JSON，不中断对话；Agent 可重试或换工具 |
| 工具轮数超限 / 空回复 | `AgentLoopError`，本轮不归档、不推进轮次 |
| 超长摘要 / 消息 | 截断并加 `…`；归档截断记 warning |
| Milvus 已有 collection 维度与配置不符 | `init_schema` 抛 `ValueError` 并给出维度提示 |
| Milvus 不可用 | `start_session` / `record_turn` 等抛存储异常；CLI 打印失败信息并尽量收尾 |

## 10. 扩展点

- **替换模型供应商**：`llm.py` / `embeddings.py` 只依赖 OpenAI 兼容接口；`ChatLLM` / `Embedder` 协议便于替换为本地模型。
- **替换存储实现**：实现 `stores/base.py` 的三个 Protocol 即可替换 PG / Redis / Milvus（单测 `tests/fakes.py` 即示例）。
- **调整窗口/收尾策略**：修改 `RECOLLECTION_WINDOW`、`SUMMARY_ON_END`；核心逻辑在 `MemoryManager._summarize_and_save`。
- **扩展到多进程/多会话**：需将人物画像工作副本从 `memory:core:{user_id}` 拆为会话级 key 或引入分布式锁/乐观锁（PG `version` 已预留）。
