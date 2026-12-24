# 架构与实现详解

本文档是 `memory-agent` 的技术细节权威说明：数据模型、存储结构、会话时序、统一 CRUD 契约、工具协议与失败边界。修改行为或接口时请同步更新本文件。

## 1. 组件与职责

| 组件 | 文件 | 职责 |
|------|------|------|
| `Settings` | `config.py` | 读取环境变量 / `.env`，集中配置模型、存储、记忆策略 |
| 数据模型 | `models.py` | `Persona`、`CoreMemory`、`RecollectionMemory`、`ArchiveMemory`、`DialogueTurn`、`SessionState` 及结果模型 |
| `MemoryManager` | `memory_manager.py` | 三层记忆统一 CRUD + 会话生命周期（PG→Redis 载入、窗口总结、Redis→PG 回写） |
| `MemoryToolbox` | `tools.py` | 7 个 function calling 工具 schema 与调度，错误转 JSON 回填 |
| `MemoryAgent` | `agent.py` | 对话循环：每轮注入画像 → LLM + 工具循环 → 立即返回回复并提交后台记忆任务；支持 observer 事件回调 |
| `BackgroundIngestor` | `ingestion.py` | 后台记忆录入队列：单会话严格串行、跨会话线程池并发、失败隔离、支持等待排空 |
| `LLMSummarizer` | `summarizer.py` | 把「上一轮总结 + 最近 N 轮带说话时间的对话」压缩为回溯摘要（相对日期改写为绝对日期） |
| 时间工具 | `time_utils.py` | 时区解析（默认 `Asia/Shanghai`）、Unix 秒转 `created_at_text`、当前时间字符串（`format_now` / `format_timestamp`） |
| 存储适配 | `stores/pg_core.py`、`stores/redis_working.py`、`stores/milvus_memory.py` | 分别实现 `CoreStore`、`WorkingStore`、`VectorStore` 协议 |
| 模型客户端 | `llm.py`、`embeddings.py` | OpenAI 兼容的 chat / `stream_chat`（流式内容增量 + 工具调用分片聚合）与 embeddings 客户端（支持 `extra_headers`，用于 opencode `x-opencode-session`） |
| `bootstrap.py` / `cli.py` | 组装真实依赖 / 命令行对话 |
| Web 服务 | `server.py` | FastAPI：会话注册表、REST + SSE 流式对话、记忆检索、静态前端托管 |
| 前端页面 | `web/index.html`、`web/styles.css`、`web/app.js`、`web/favicon.svg` | 原生 HTML/CSS/JS 对话框：流式回复、记忆工具活动、人物画像侧栏、窗口进度、记忆检索、会话恢复 |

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
| `created_at` | INT64 | Unix 秒时间戳（生成时间）；工具与接口以 `created_at_text` 返回本地时间与星期（`MEMORY_TIMEZONE`） |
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
| `content` | VARCHAR(65535) | 原始消息，入库前限制 ≤ 12000 字符（保留原话，不做时间改写） |
| `created_at` | INT64 | Unix 秒时间戳（消息发言时间）；工具与接口以 `created_at_text` 返回本地时间与星期（`MEMORY_TIMEZONE`） |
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
    participant Q as BackgroundIngestor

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
    loop 最多 AGENT_MAX_TOOL_ROUNDS 轮（写入型工具「先正文后工具」时仅 1 次 LLM）
        L-->>A: 流式 delta + tool_calls / 最终回答
        A->>M: 工具路由（改画像只写 Redis / 检索 Milvus；同轮多个只读工具并行执行）
        A->>A: 工具后重建 system prompt（刷新画像）；写入型工具且正文非空→直接收尾
    end
    A-->>U: final_answer
    A->>Q: ingestor.submit(turn_index, created_at)
    Note over Q,V: 后台队列（同会话严格串行，不阻塞回复流）
    Q->>M: record_turn(session_id, user_text, final_answer)
    M->>V: upsert archive(user) + archive(assistant)（各自向量化）
    M->>R: append 轮次到 buffer + turn_count + 1
    alt buffer 长度 >= window(5)
        M->>L: summarize(上一轮总结, 最近 5 轮)
        L-->>M: 新摘要
        M->>V: upsert recollection（向量化）
        M->>R: set latest summary cache + 清空已消费窗口
    end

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

### 4.3 每轮记录与回溯窗口（后台异步执行）

`MemoryAgent.chat` 在得到最终回答后立即返回：同步只更新进程内 `session.history`、递增 `AgentSession.turn_count` 并通过 `BackgroundIngestor.submit(session_id, user_text, assistant_text, turn_index=..., created_at=...)` 提交后台任务；随后由后台队列调用 `record_turn`：

1. 校验 `user_text` / `assistant_text` 非空；未显式传 `turn_index` 时按 `session.turn_count + 1` 计算。
2. `append_archive` 两次（user 后 assistant），各自 embed + Milvus upsert。
3. 在 `_session_guard(session_id)` 内重新读取最新 `SessionState`，仅在不小于当前值时更新 `turn_count` 并保存（避免覆盖主流程并发写入的 `persona_dirty`）。
4. 把 `DialogueTurn` 追加到 Redis buffer。
5. `while len(buffer) >= window`：取前 `window` 轮调 `_summarize_and_save`；记录新回溯 ID；从 buffer 移除已消费轮次。
6. 把剩余 buffer 写回 Redis（为空则删除 key）。

`_summarize_and_save`：

- 读取「上一轮总结」（同 `_load_latest_summary`），调用 `self.summarizer.summarize(previous, turns)`。
- 校验摘要非空并写入 `save_recollection`（截断 ≤ 4000 字符、embedding、Milvus upsert、更新 Redis 最近总结缓存）。

错误行为：若第 5 步总结失败（如 LLM 报错）或归档 embedding / Milvus 失败，异常在后台任务中记录日志并写入 `last_error(session_id)`（快照 `memory_error`），主流程不受影响；同会话后续任务继续按序执行。若未配置 `summarizer` 会在满窗口时抛 `SummarizationError`。

### 4.4 会话结束

0. `MemoryAgent.end_session` 先调用 `ingestor.wait_session(session_id)` 等待该会话后台记忆队列全部完成（避免 Redis 清理与后台写入竞争、保证缓冲区完整）。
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
| | `get_recollection_progress(session_id)` | 返回 `(已积累轮数, 窗口大小)` 供 UI 展示；会话不存在抛 `SessionNotFoundError` |
| | `get_session_persona(session_id)` | 读 Redis 工作副本，缺失回退 PG |
| | `update_session_persona(session_id, summary/append/remove/replace)` | 增量更新 Redis 工作副本并标记 dirty |
| | `record_turn(session_id, user_text, assistant_text, *, turn_index=None, created_at=None)` | 见 §4.3（支持显式轮次/时间；`SessionState` 更新按会话加锁防止丢更新） |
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
| `recollection_search` | `query`（必填）、`top_k`（1~10，默认 3） | `time_note`；`results[]`：`memory_id/summary/turn_start/turn_end/session_id/created_at/created_at_text/score` |
| `recollection_save` | `summary`（必填） | `ok`、`memory_id`、`turn_start`、`turn_end`、`created_at`、`created_at_text`（按当前会话轮次回推最近窗口） |
| `recollection_delete` | `memory_id`（必填） | `memory_id`、`deleted` |
| `archive_search` | `query`（必填）、`top_k`（1~20，默认 5）、`session_id?` | `time_note`；`results[]`：`memory_id/role/content/truncated/turn_index/session_id/created_at/created_at_text/score`（内容超 1200 字符裁剪并标记 `truncated`） |
| `archive_delete` | `memory_id`（必填） | `memory_id`、`deleted` |

`created_at_text` 形如 `2026-12-24 09:32:59 +08:00（周四）`（由 `time_utils.format_timestamp` 按 `MemoryManager.timezone_name` 生成）；`time_note` 提示模型：结果中的相对时间必须按该条记录自己的 `created_at_text` 换算为绝对日期，不能按当前时间理解。

未暴露的工具操作：归档新增/修改不开放给模型（由 `record_turn` 自动完成，避免重复或篡改原话）；核心记忆整条删除不开放给模型（由 `MemoryManager.delete_core_memory` 管理）。

## 7. Agent 循环与提示词

### 7.1 对话循环（`MemoryAgent.chat`）

1. 构建 `messages = [system(最新画像), *session.history, user]`。
2. 最多循环 `AGENT_MAX_TOOL_ROUNDS + 1` 次 LLM 调用：
   - 优先使用 `llm.stream_chat(messages, tools=toolbox.schemas(), on_delta=...)`（无该方法时回退 `llm.chat`）；`on_delta` 每收到一段内容即触发 observer `delta` 事件（首字实时下发），流结束后由客户端返回聚合的完整 `LLMResponse`（内容 + 工具调用分片聚合）。
   - 若模型返回 `tool_calls` 且未达到工具轮数上限：追加 assistant(tool_calls) 消息 → 执行工具（`_execute_tool_calls`）→ 追加 `role="tool"` 消息 → 重建 system prompt → 继续调用 LLM。
     - **只读工具并行**：同一轮超过 1 个 tool_call 且全部属于 `READ_ONLY_TOOLS`（`core_memory_get` / `recollection_search` / `archive_search`）时，所有 `tool_call` 事件先广播，再用 `ThreadPoolExecutor`（最多 4 线程）并行 `dispatch`，完成后按原顺序回填 tool 消息并广播 `tool_result`；其余（含写入或混合）串行执行。
     - **写入型工具快速路径**：在工具轮中，若 `response.content.strip()` 非空、所有调用都属于 `POST_ANSWER_WRITE_TOOLS`（当前仅 `core_memory_update`）且所有工具结果 JSON 均无 `error`，则执行写入后**直接以该正文作为最终回答并 break**——模型已在同一响应内先流式输出正文、再附工具调用，省掉第二次 LLM 往返。正文为空（模型先调工具）、含检索工具/写入失败时自动回退正常循环（继续请求 LLM 让其看到工具结果/错误），不影响正确性。
   - 否则取 `content.strip()` 作为最终回答；空回答或工具轮数耗尽仍无回答抛 `AgentLoopError`（本轮不归档、不提交后台任务）。
3. 回复获取后**立即返回**：更新 `session.history`、递增 `AgentSession.turn_count` 并调用 `ingestor.submit(..., turn_index, created_at)` 提交后台记忆任务；不等待归档/总结。
4. 把本轮 user / assistant 消息追加到 `session.history`，超过 `AGENT_HISTORY_MAX_TURNS * 2` 条时截断最早消息。
5. 会话结束 / 新建会话替换时：`end_session` 先 `ingestor.wait_session` 等待后台队列排空，再由 `MemoryManager.end_session` 回写 PG、收尾总结剩余 buffer、清理 Redis。

工具交互消息不回填进 `session.history`（下一轮只保留最终问答），但画像与记忆已持久化，模型仍可通过工具重新检索。

`chat(session, user_message, observer=None)` 支持可选事件回调（Web 服务端据此产生 SSE 事件，见 §11）：

- `{"type": "thinking", "round": int}`：每次调用 LLM 前触发。
- `{"type": "tool_call", "name": str, "arguments": str}`：执行工具前触发。
- `{"type": "tool_result", "name": str, "arguments": str, "result": str}`：工具执行后触发（`result` 为工具返回的 JSON 字符串）。
- `{"type": "delta", "content": str}`：LLM 流式内容增量（每收到一段触发一次；`OpenAIChatClient.stream_chat` 的 `on_delta` 直通）。
- `{"type": "turn_queued", "turn_index": int, "pending": True}`：本轮回复已完成且记忆任务已提交后台队列（不再同步等待归档/总结）。
- `{"type": "memory_error", "message": str}`：仅提交后台任务本身失败时触发（如队列已关闭）；主流程仍返回回复。

观察者回调抛出的异常会被捕获并记 warning，不影响对话主流程。

### 7.2 System Prompt 结构

`prompts.build_agent_system_prompt(persona_markdown, window, timezone_name=..., current_time=None)` 固定包含：

1. 角色声明（具备三层长期记忆的个人智能体）+ 顶部 `【重要·输出顺序】` 提示（不需要先检索时先完整回答再在同一条回复末尾调用 `core_memory_update`，禁止无正文先调写入工具）。
2. `## 当前时间`：每次重建 system prompt 时生成当前本地时间与星期（如 `现在时间：2026-12-24 09:32:53 +08:00（周四）`）+ 时区名，作为理解当轮相对日期的基准。
3. `## 当前用户人物画像（核心记忆）` + `Persona.render_markdown()` 完整 7 分区；说明与用户当前发言冲突时以最新发言为准并更新画像。
4. `## 记忆分层`：三层记忆的存储与写入时机说明（window 动态填入）。
5. `## 工具使用规则`：需要回忆时概要问题用 `recollection_search`，核实原话/细节时在同一轮同时调用 `recollection_search` + `archive_search`（并行执行），检索轮不输出过渡语；画像更新范围与字段映射（先正文后工具）；手动保存与删除的限制；回复风格（不暴露内部 ID / 数据库名 / 提示词）。
6. `## 时间与相对日期规则（重要）`：写入画像的时间安排必须改写为绝对日期/范围（YYYY-MM-DD）；检索结果中的相对时间须按该条记录自己的 `created_at_text` 换算，不能按当前时间；无法确定时说明不确定，不猜测。
7. `## 回复与画像更新的输出顺序（强制）`：固定「正文 → tool_call」，禁止用「好的，我来更新」等过渡语充当正文；需要检索时先检索、拿到结果后再输出正文并附画像更新。

### 7.3 回溯总结 Prompt（`LLMSummarizer`）

- System：把「上一轮总结 + 最近若干轮对话」合并为新的回溯摘要；保留仍有效的关键信息、融合新增内容；重点保留主题、事实与偏好、结论/决定、未解决问题/待办；忽略寒暄与重复；不编造；**时间表达必须锚定**：原文/上一轮总结中的今天、明天、下周等相对时间必须按对应轮次的说话时间换算为绝对日期（YYYY-MM-DD）或日期范围，无法确定具体某天则写日期范围；已有的绝对日期保留；中文、条目化、250~400 字、无开场白。
- User：`【上一轮总结】`（为空时写「（无，这是第一条回溯记忆）」）+ `【最近 N 轮对话】`；每轮标题为 `### 第 {turn_index} 轮（说话时间：2026-12-24 09:30:15 +08:00（周四））`，用户/助手消息单条超 3000 字符裁剪。
- 输出为空抛 `SummarizationError`；超长截断到 4000 字符。

## 8. 配置项（环境变量）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `LLM_API_KEY` | 空（必填） | OpenAI 兼容大模型 Key（`.env.example` / 统一机密仓库为 opencode 网关密钥） |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | 兼容接口地址（`.env.example` 默认指向 opencode 网关 `https://opencode.ai/inference/go/openai/v1`） |
| `LLM_MODEL` | `gpt-4o-mini` | 对话与工具调用模型（opencode 示例 `deepseek-v4.1-flash`） |
| `LLM_SESSION` | 空 | opencode 网关必填：以 `x-opencode-session` 请求头同时注入 chat 与 embeddings 客户端（`.env.example` 示例 `ses_memory_agent_local`；其他兼容端点可留空） |
| `LLM_TEMPERATURE` | `0.3` | 采样温度 |
| `LLM_TIMEOUT_SECONDS` | `60` | 模型 / 向量化请求超时（秒；opencode 配置示例 120） |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | 空（复用 LLM 配置） | 独立向量化服务凭据 |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | 向量化模型（opencode 示例 `qwen3-embedding-8b`） |
| `EMBEDDING_DIM` | `1536` | 向量维度（必须与 Milvus collection 一致；opencode `qwen3-embedding-8b` 示例 `1024`） |
| `EMBEDDING_SEND_DIMENSIONS` | `true` | 请求是否携带 `dimensions` 参数（opencode 网关传 1024 可直接返回 1024 维） |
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
| `MEMORY_TIMEZONE` | `Asia/Shanghai` | 当前时间注入与记忆记录时间展示的 IANA 时区（`time_utils` 解析并校验） |
| `LOG_LEVEL` | `INFO` | 日志级别 |
| `WEB_HOST` | `127.0.0.1` | Web 服务监听地址（`--host` 可覆盖） |
| `WEB_PORT` | `8000` | Web 服务监听端口（`--port` 可覆盖） |

## 9. 失败与边界清单

| 场景 | 行为 |
|------|------|
| 用户不存在于 PG | `start_session` 自动创建空画像（version=1）并写入 Redis |
| 上次会话残留 Redis 工作副本 | `start_session` 以 PG 版本无条件覆盖 |
| 会话中未修改画像 | `end_session` 不回写 PG（`persona_flushed=false`，version 不变），清理工作副本 |
| 多次修改画像 | 会话中只更新 Redis；结束只触发一次 PG version + 1 |
| 工作副本异常丢失 | 读取时回退 PG；结束跳过回写并 warning |
| 第 5 轮总结失败 / 后台 embed、Milvus 失败 | 后台任务记日志并写 `last_error(session_id)`（快照 `memory_error`），主流程回复不受影响；同会话后续任务继续按序执行（buffer 已含失败轮次时下一轮会重试总结） |
| 后台记忆队列（`BackgroundIngestor`） | 同会话严格串行、跨会话线程池（默认 4 线程并发）；`end_session` / `close()` 等待排空；服务重启时未完成的后台任务会丢失（与活跃会话在进程内一致） |
| 流式过程中断（网络/网关错误） | `stream_chat` 抛 `LLMError`；服务端发送 SSE `error`，本轮不归档/不提交后台任务；已到达前端的 `delta` 无法回收，前端按失败/不完整消息展示；会话可继续下一条消息 |
| 流式工具调用缺函数名 | 聚合后抛 `LLMError`，按流式失败处理（不执行未知工具） |
| 摘要为空 | `SummarizationError` |
| Redis 最近总结缓存丢失 | 从 Milvus 最新回溯记忆回填（按 `(created_at, id)`） |
| 跨用户检索 | `filter user_id ==` 标量过滤，恒不返回其他用户记录 |
| 跨用户删除 | `PermissionError` → 工具层转为 error JSON |
| 工具参数非法 | 工具层转为 error JSON，不中断对话；Agent 可重试或换工具 |
| 工具轮数超限 / 空回复 | `AgentLoopError`，本轮不归档、不推进轮次 |
| 超长摘要 / 消息 | 截断并加 `…`；归档截断记 warning |
| Milvus 已有 collection 维度与配置不符 | `init_schema` 抛 `ValueError` 并给出维度提示 |
| Milvus 不可用 | `start_session` / `record_turn` 等抛存储异常；CLI 打印失败信息并尽量收尾 |
| 同会话并发对话 | `POST .../chat` 或 `.../chat/stream` 返回 `409`；进行中不能 `end`（生成回复期间持锁；回复后后台录入不持锁，可继续发下一条） |
| 同一用户新建 Web 会话 | 先自动结束该用户已有活跃会话（等待其锁，等待后台录入排空，回写画像/收尾总结），再创建新会话 |
| Web 对话流内异常（LLM/存储/工具轮数超限） | SSE 发送 `error` 事件；本轮不提交记忆任务、不推进轮次，会话仍可继续下一条消息 |
| 对已结束/不存在的会话发请求 | `GET /chat /end /search` 返回 `404`（校验错误如空消息为 `400`、非法 layer 为 `422`） |
| opencode 网关缺少 session 头 | 网关返回 400；配置 `LLM_SESSION` 后由 SDK 默认请求头携带 `x-opencode-session` |

## 10. 扩展点

- **替换模型供应商**：`llm.py` / `embeddings.py` 只依赖 OpenAI 兼容接口；`ChatLLM` / `Embedder` 协议便于替换为本地模型。
- **替换存储实现**：实现 `stores/base.py` 的三个 Protocol 即可替换 PG / Redis / Milvus（单测 `tests/fakes.py` 即示例）。
- **调整窗口/收尾策略**：修改 `RECOLLECTION_WINDOW`、`SUMMARY_ON_END`；核心逻辑在 `MemoryManager._summarize_and_save`。
- **扩展到多进程/多会话**：需将人物画像工作副本从 `memory:core:{user_id}` 拆为会话级 key 或引入分布式锁/乐观锁（PG `version` 已预留）。
- **替换 Web 会话存储**：`server.py` 的 `SessionRegistry` 目前为进程内字典；如需多实例部署，可将 `session_id → AgentSession` 外置到 Redis 并将流式事件发布到 pub/sub 或 SSE 网关。

## 11. Web 服务与前端（FastAPI + 原生 JS）

### 11.1 模块与静态资源

- `server.py`：`create_app(agent=..., settings=..., close_agent_on_shutdown=...)` 工厂（测试可注入使用假存储/脚本化 LLM 构造的 `MemoryAgent`）；`main()` 是 `memory-agent-web` 命令入口，负责 `build_agent` → `create_app` → `uvicorn.run`，关闭时释放存储连接。
- 静态资源 `src/memory_agent/web/` 通过 `/static` 挂载，`/` 返回 `index.html`（`Cache-Control: no-cache`）；由 `pyproject.toml` 的 `package-data` 随包分发，无构建步骤、无外部 CDN，离线可用。
- 请求模型：`CreateSessionRequest(user_id)`、`ChatRequest(message)`、`SearchRequest(layer ∈ {recollection, archive}, query, top_k 1..20)`。
- `GET /api/health` 返回 `status/provider/llm_model/embedding_model/embedding_dim/recollection_window`，用于欢迎页和顶栏展示。

### 11.2 会话注册表与并发

- `SessionRegistry`：进程内 `session_id -> ActiveSession{agent_session, asyncio.Lock}`，`create_lock` 串行化会话创建。
- `POST /api/sessions`：若同一 `user_id` 已有活跃会话，先逐个等待其 `lock` 并调用 `agent.end_session`（回写画像、收尾总结、清理 Redis），再 `start_session` 并登记新会话；旧会话结束失败只记 warning 不阻塞新会话。
- 对话（流式与非流式）及结束接口都会检查并持有 `ActiveSession.lock`：进行中再次请求对话或结束返回 `409`；`GET /api/sessions/{id}` 只读快照不加锁；会话结束成功后从注册表移除，后续访问返回 `404`。
- `ActiveSession.lock` 只覆盖回复生成阶段；回复完成后记忆录入在 `BackgroundIngestor` 后台执行，不阻塞下一条消息（新对话可立即进入）；`end_session` 会等待该会话后台队列清空后再收尾。
- 会话快照 `GET /api/sessions/{id}` 额外返回 `memory_pending`（该会话排队/运行中的后台记忆任务数）与 `memory_error`（最近一次后台失败原因，新任务提交时清空）；`turn_count` 取 Redis 与已回复轮次 `AgentSession.turn_count` 的较大值，`window_progress` 以后台完成的 Redis buffer 为准（后台未完成时会短暂滞后）。
- 进程重启后内存会话表丢失：未结束会话无法通过 `GET` 恢复（历史消息仅存在进程内 `AgentSession.history`），但 PG / Redis / Milvus 中的持久记忆不受影响。

### 11.3 SSE 事件协议

- 端点 `POST /api/sessions/{id}/chat/stream` 返回 `text/event-stream`，带 `Cache-Control: no-cache`、`Connection: keep-alive`、`X-Accel-Buffering: no`。
- 事件格式：`event: <name>\ndata: <JSON>\n\n`。

| 事件 | 触发 | data 关键字段 |
|------|------|----------------|
| `status` | 开始及每次模型思考 | `message` |
| `tool_start` | 执行记忆工具前 | `name`、`label`、`layer`（`core`/`recollection`/`archive`）、`detail`（查询词 / 摘要等） |
| `tool_end` | 工具返回后 | `name`、`label`、`layer`、`ok`、`summary`（如「命中 N 条」「已写入 Redis 工作副本」或失败原因）、`detail` |
| `delta` | LLM 流式输出每收到一段内容 | `content`（增量文本片段，按顺序拼接即最终回答；工具调用轮可能没有） |
| `final` | 得到最终回答（流式结束后发送权威全文） | `content` |
| `done` | 回复已返回且后台记忆任务已入队（流立即关闭） | 会话快照字段（`persona`/`persona_markdown`/`turn_count`/`window_progress`/`window_size`/`memory_pending`/`memory_error`/`core_version`）+ `turn_index` + `memory_async: true` + `recollection_created: null` |
| `error` | 本轮异常（LLM / 存储 / 工具轮数超限） | `message` |

- 实现：`chat_stream` 在持有会话锁的异步生成器中启动 `asyncio.create_task(asyncio.to_thread(worker))`；worker 执行 `agent.chat(..., observer)`，observer 通过 `loop.call_soon_threadsafe(queue.put_nowait, event)` 投递事件；生成器消费队列并用 `_translate_agent_event` 翻译为 SSE（`thinking`→`status`、`tool_call/tool_result`→`tool_start/tool_end`、`delta`→`delta`）；`agent.chat` 返回后 worker **先投递 `__final__`（仅含最终回答全文，前端立即结束流式光标）**，再构建会话快照并投递 `__done__`，最后投递 `None` 哨兵关闭流。后台记忆任务继续在 `BackgroundIngestor` 执行，完成状态由 `GET /api/sessions/{id}` 快照（`memory_pending`）体现。异常被 worker 捕获并投递 `__error__` → SSE `error`，会话保持可继续使用（本轮未提交记忆任务、轮次未增加）。
- `chat_once`（非流式）使用同一 observer 收集事件，返回 `reply/session/turn_index/recollection_created/tools`；`tools` 仅保留 `tool_start` / `tool_end` 两类翻译事件。
- 工具标签映射 `TOOL_META` 与结果摘要 `_tool_result_summary` 位于 `server.py`；SSE 层不直接暴露记忆内部 ID 以外的敏感信息。

### 11.4 记忆检索接口

`POST /api/sessions/{id}/search` 强制绑定当前会话的 `user_id`（跨用户不可见），调用与工具相同的 `MemoryManager.search_recollection` / `search_archive`：

- `layer=recollection`：`results[]` 字段 `memory_id/summary/turn_start/turn_end/session_id/created_at/created_at_text/score`。
- `layer=archive`：`results[]` 字段 `memory_id/role/content/turn_index/session_id/created_at/created_at_text/score`。
- 空白 query → `400`；未知会话 → `404`；非法 layer / top_k 越界 → `422`；Milvus/Embedding 异常 → `500`。

### 11.5 前端（`web/`）

- 原生 JS 状态：`session`（服务端快照）、`messages`、`sending`、`searchLayer`；`localStorage` 保存 `user_id` 与 `session_id`，刷新页面时用 `GET /api/sessions/{id}` 恢复历史消息、人物画像和窗口进度。
- 欢迎页：加载 `/api/health` 展示 `provider · LLM_MODEL · EMBEDDING_MODEL`；输入 `user_id` 调用 `POST /api/sessions` 进入工作台。
- 流式消费：`fetch(..., {method:"POST"}).body.getReader()` + `TextDecoder`，按 `\n\n` 切分 SSE 块；`status/tool_start/tool_end/final/done/error` 分别更新思考状态、记忆 trace chip（分层配色 + spinner）、最终回答、侧栏画像/窗口进度/消息 meta、错误气泡。
- Markdown 渲染：`renderMarkdown` 先 `escapeHtml`，再解析 fenced code / inline code / bold / headings / 列表 / 表格（生成 DOM 时使用 `textContent` 写入动态文本），不执行模型输出中的原始 HTML，防 XSS。
- 侧栏：人物画像按 summary + preferences/background/goals/traits/facts/notes 结构化展示；回溯窗口进度条（进度来自 `window_progress/window_size`）；检索面板调用 `/search` 并在返回后平滑滚动到结果（每条结果展示 `记录时间：created_at_text`）；`结束会话并回写 PG` 经 `confirm` 确认后调用 `/end`，展示回写结果并把输入区切换为「已结束」提示；`新建会话` 调用 `POST /api/sessions`（后端自动收尾旧会话）。
- 后台记忆状态：回复的 `done` 携带 `memory_pending` 与 `memory_async`；若后台仍有任务，输入框立即解锁（`state.sending=false`），消息 meta 显示「记忆归档中…」，前端调用 `waitForMemoryIngestion` 轮询快照直到 `memory_pending=0`，再更新 meta 为「已归档」/「回溯窗口 X/Y」并刷新侧栏；若 `memory_error` 非空则显示「记忆归档失败」与错误 pill。
- 流式渲染：`delta` 事件中**首个片段**立即调用 `updateStreamingMessage` 原地更新 `.markdown` 与 `.stream-cursor`（不重建整条消息，避免 `.msg-row` 入场动画重播与闪烁，保证首字出现时间）；后续片段通过 `scheduleStreamingRender` 用 `requestAnimationFrame` 合批到下一帧统一重渲染（`pendingStreamMsgs` Set + 单 rAF 回调，减少高频 DOM 重建）；仅当 `#chat-scroll` 当前距底部 ≤120px 时才自动跟随滚动。`final` 用权威全文替换并移除光标（同时 `pendingStreamMsgs.delete(msg)` 取消失效调度）；`updateMessageEl` 更新已存在消息时设置 `style.animation="none"`。若流在 `final` 前断开且已有部分内容，前端标记为不完整错误。
- 资源缓存：`index.html` 引用 `/static/styles.css?v=2`、`/static/app.js?v=2`；`create_app` 的 HTTP 中间件为 `/static/*` 注入 `Cache-Control: no-cache, must-revalidate`，配合 ETag/Last-Modified 保证前端资源更新后浏览器会重新校验并加载新版本。
- 响应式：`> 960px` 双栏工作台；`<= 960px` 侧栏变为固定抽屉（`#menu-btn` 打开，遮罩 / Esc 关闭）；欢迎页 `<= 720px` 单列布局。

### 11.6 opencode 网关接入要点

- `llm.py` 与 `embeddings.py` 通过 `OpenAI(..., default_headers=...)` 注入 `x-opencode-session`（值来自 `LLM_SESSION`）；opencode 网关缺少该请求头会返回 `400 Request is missing x-opencode-session and cannot be routed efficiently`。
- 实测 opencode 网关：`LLM_BASE_URL=https://opencode.ai/inference/go/openai/v1`；`deepseek-v4.1-flash` 支持 OpenAI 风格 function calling（并支持在同一个流式响应里先输出正文、末尾附 tool_calls）；`qwen3-embedding-8b` 不传 `dimensions` 时返回 4096 维，传 `dimensions=1024` 直接返回 1024 维（对应 `EMBEDDING_SEND_DIMENSIONS=true` + `EMBEDDING_DIM=1024`）。
- **延迟特性与优化**：网关对极短请求也存在约 1.5~3s 的基础首字延迟（与 prompt 大小关系很小，但存在时段波动，实测可达 14s）；因此本项目从「减少 LLM 往返」入手：写入型工具快速路径（同响应正文+工具调用→1 次 LLM）、同轮只读工具并行（双检索并行）、服务端 `final` 提前发送、前端 rAF 渲染合批。chat / embedder 客户端使用 `DefaultHttpxClient` + `httpx.Limits(keepalive_expiry=120)`（httpx 默认 5 秒断开空闲连接），`memory-agent-web` 启动时后台线程执行 `agent.warmup()`（GET `/models`，不耗推理配额；失败静默）预热两条连接池。`httpx` 已列入 `pyproject.toml` 运行依赖（`PITFALLS.md` P-006）。实测首字/完整数据见 README「输出耗时优化」与 `records/20261224-输出耗时优化.md`。
- `.env.example` 与统一机密仓库 `liaorunnan/medical-secrets/memory-agent/app.env` 已按 opencode 配置；业务仓库不保存真实密钥。

### 11.7 容器化部署（Dockerfile + Compose `app` 服务）

- `Dockerfile`：基于 `python:3.12-slim`，**不声明外部 `# syntax=docker/dockerfile:1` 前端**（本机镜像站拉取 frontend 返回 401，见 `PITFALLS.md` P-005）；创建系统用户 `app` 并以非 root 运行；仅 `COPY pyproject.toml README.md` 与 `src/`；`pip install --no-cache-dir .` 后校验 `memory_agent/web/index.html` 随包安装；`EXPOSE 8000`；`HEALTHCHECK` 用标准库请求 `http://127.0.0.1:8000/api/health`；`CMD ["memory-agent-web", "--host", "0.0.0.0", "--port", "8000"]`。
- `.dockerignore` 排除 `.git`、`.venv`、`.env` / `.env.*`、records/docs/tests/examples、deploy、volumes 与缓存目录，避免密钥和档案进入构建上下文或镜像。
- `docker-compose.yml` 的 `app` 服务：`build: {context: ., dockerfile: Dockerfile}`、镜像 `memory-agent-web:local`、容器名 `memory-agent-app`、`env_file: [.env]`、`ports: ["8000:8000"]`、`depends_on` postgres/redis/milvus 均 `service_healthy`、`restart: unless-stopped`、healthcheck 与 `stop_grace_period: 10s`。
- 容器内环境覆盖：`PG_DSN=postgresql://memory:memory@postgres:5432/memory_agent`、`REDIS_URL=redis://redis:6379/0`、`MILVUS_URI=http://milvus:19530`、`MILVUS_TOKEN=""`、`MILVUS_DB=default`、`WEB_HOST=0.0.0.0`、`WEB_PORT=8000`；其余 LLM / embedding 配置来自 `.env`。`.env` 中的宿主机 `PG_DSN` 等配置仅用于「本地源码运行」方式。
- 启动：`docker compose up -d --build --wait`（6 个服务：postgres / redis / etcd / minio / milvus / app）；查看：`docker compose ps`、`docker compose logs -f app`；停止：`docker compose down`（保留数据卷）或 `docker compose down -v`（清空数据卷）。
- 数据卷沿用 `pg_data`、`redis_data`、`milvus_data` 等；已有 Milvus collection 的向量维度必须与 `.env` 的 `EMBEDDING_DIM` 一致（当前 1024）。
