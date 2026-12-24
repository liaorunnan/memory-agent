# memory-agent —— 三层记忆智能体

> 核心记忆（人物画像，PostgreSQL + Redis 工作副本）· 回溯记忆（阶段总结，Milvus 向量化）· 归档记忆（完整对话，Milvus 向量化）· 自带 Web 前端对话框

`memory-agent` 是一个可直接使用的长期记忆智能体工程：把用户记忆拆成三层职责清晰的存储，所有增删改查统一收口到 `MemoryManager`，再通过 function calling 工具交给 Agent 在每轮对话中自动读写。既提供命令行对话（`memory-agent`），也提供 Web 前端对话框（`memory-agent-web`，支持逐段流式输出、首字即时显示与记忆活动可视化）。

## 三层记忆

| 记忆层 | 内容 | 存储 | 读写时机 |
|--------|------|------|----------|
| **核心记忆** | 人物画像（结构化 JSON：摘要 / 性格 / 偏好 / 背景 / 目标 / 事实 / 备注） | PostgreSQL `core_memory` 持久化；Redis 作会话工作副本 | 会话开始：PG → Redis（覆盖旧缓存）；每轮对话：画像完整注入 system prompt；对话中：Agent 用 `core_memory_update` 只改 Redis；会话结束：有变更才回写 PG（version + 1），随后清理工作副本 |
| **回溯记忆** | 阶段摘要：把「上一轮总结 + 最近 5 轮对话（带说话时间）」交给 LLM 压缩，相对日期改写为绝对日期 | Milvus `recollection_memory`（向量化） | 每积累 5 轮自动生成一条并写入 Milvus；会话结束时若还有不足 5 轮的剩余对话，按 `SUMMARY_ON_END` 做收尾总结 |
| **归档记忆** | 完整逐轮对话：每轮 user / assistant 各存一条，保留原话 + 记录时间 | Milvus `archive_memory`（向量化） | 每轮对话结束后自动写入（确定性 ID + upsert 幂等） |

## 架构总览

```mermaid
flowchart TD
    U[用户 Web 对话框 / CLI] --> A[MemoryAgent 对话循环]
    A <-->|SSE: delta / tool_start / tool_end / final / done| UI[FastAPI + 原生前端]
    A -->|每轮读取并注入 system prompt| W[(Redis 工作区<br/>人物画像工作副本 / 会话状态 / 轮次缓冲 / 最近总结缓存)]
    A <-->|function calling| T[MemoryToolbox 工具集]
    T --> W
    T --> V[(Milvus<br/>recollection_memory<br/>archive_memory)]
    A -->|回复后提交后台记忆任务| Q[BackgroundIngestor<br/>按会话串行后台队列]
    Q -->|归档 user + assistant| V
    Q -->|更新轮次缓冲 / 满 5 轮总结| W
    Q -->|缓冲满 5 轮: 上一轮总结 + 最近 5 轮| S[LLM 总结] --> V
    P[(PostgreSQL core_memory)] -->|会话开始: 载入| W
    W -->|会话结束: 有变更则回写| P
```

### 核心记忆为什么每轮都在上下文里？

`MemoryAgent.chat()` 在**每一次调用 LLM 前**都会调用 `MemoryManager.get_session_persona()` 从 Redis 读取最新人物画像并重建 system prompt；如果本轮工具调用（`core_memory_update`）修改了画像，还会立即刷新 system prompt 再继续调用模型。因此每一轮请求的上下文都必然包含完整人物画像（七个分区固定输出，空分区显示「暂无记录」）。当模型在同一条响应里先给出完整答复、末尾附上 `core_memory_update` 时，Agent 执行写入后直接以该答复收尾，不再额外发起一次 LLM 请求（未按此顺序输出时自动回退原有工具轮）。同一轮的多个只读工具调用会并行执行。

### 回溯记忆如何滚动？

- Redis 中为每个会话维护一个轮次缓冲 `memory:session:{session_id}:turns`。
- 缓冲达到 `RECOLLECTION_WINDOW`（默认 5）轮时，调用 `Summarizer`，输入是「Redis 缓存的上一轮总结（`memory:summary:latest:{user_id}`）+ 最近 5 轮对话」，输出一条新摘要。
- 新摘要向量化后写入 Milvus `recollection_memory`，同时更新 Redis 的「上一轮总结」缓存，并清空已消费的窗口。
- 若 Redis 缓存丢失，会从 Milvus 中该用户 `created_at` 最新的一条回溯记忆回填（回溯记忆 ID 为时间有序编码，同秒也能稳定排序）。
- 下一次总结以上一次的总结为基础续写，因此摘要可以跨会话滚动累积。

### 归档记忆如何保证完整与幂等？

每轮对话的 user / assistant 消息分别作为独立记录写入 Milvus 并各自向量化；记录 ID 固定为 `{session_id}:{turn_index:04d}:{role}`，使用 upsert 写入，网络重试或同轮重放不会产生重复数据。单条消息超过 12000 字符会截断并记录日志（Milvus 单行/字段限制保护）。

### 时间锚定：相对时间如何不失真？
「我下周去打羽毛球」中的「下周」会随日期推移失效，本项目在三层记忆上都做了时间锚定（时区由 `MEMORY_TIMEZONE` 配置，默认 `Asia/Shanghai`）：

- **当前时间注入**：每次重建 system prompt 都会注入当前本地时间与星期（如 `现在时间：2026-12-24 09:32:53 +08:00（周四）`），模型以它为基准理解当轮消息中的「今天 / 明天 / 下周」。
- **核心记忆改写**：提示词与 `core_memory_update` 工具说明要求把时间安排写成绝对日期或日期范围（如 `计划 2026-12-28 至 2027-01-03（2026-12-24 提到的“下周”）去打羽毛球`），不保留会过期的相对说法。
- **回溯总结改写**：总结输入为每轮标注说话时间（`### 第 1 轮（说话时间：2026-12-24 ...）`）；总结提示词要求把原文/上一轮总结里的相对时间换算为绝对日期或明确日期范围，已有的绝对日期保持不变。
- **归档保留原话 + 可读时间**：归档记忆不改写用户原话（保证可精确引用），但每条记录带 Unix 秒时间戳；`recollection_search` / `archive_search` 工具结果与 `/search` 接口都返回人类可读的 `created_at_text`（含时区与星期）和 `time_note`。模型解读旧原话/旧总结中的相对时间时，必须以**该条记录自己的 `created_at_text`** 换算，不能按当前时间理解。
- **实测**：2026-11-19 存入「我下周去爬黄山」（总结只写「下周」），2026-12-24 提问时模型按记录时间答出 `2026-11-23 至 2026-11-29`；当天说的「下周去打羽毛球」在画像与总结中改写为 `2026-12-28 至 2027-01-03`。

### 后台记忆录入：为什么不阻塞主流程？

- `MemoryAgent.chat()` 只负责对话生成并立即返回；回复完成后只同步写入进程内 `session.history` 并分配本轮 `turn_index`，随后把归档、轮次缓冲与满窗口总结通过 `BackgroundIngestor.submit()` 提交后台队列。
- 队列按 `session_id` 严格串行（同一会话按提交顺序逐轮落盘，保证 turn_index / 回溯窗口 / 上一轮总结顺序），不同会话由线程池并行；`MemoryManager.record_turn` 支持显式 `turn_index` / `created_at`，并在按会话加锁的保护下更新 `SessionState.turn_count`，避免覆盖主流程并发写入的 `persona_dirty`。
- 后台任务失败只记录日志并写入会话快照 `memory_error`，**不会**回传给主对话流程；`end_session` 会先等待该会话后台队列排空，再回写 PG、做剩余轮次收尾总结并清理 Redis；`agent.close()` 排空队列并关闭线程池。
- Web 层：`/chat/stream` 在 `final` / `done` 后立即关闭；`done` / 非流式响应带 `memory_async: true`、`recollection_created: null`，快照带 `memory_pending`（排队/运行中的后台任务数）与 `memory_error`。前端**立即解锁输入框**，本轮 meta 先显示「记忆归档中…」，随后轮询 `GET /api/sessions/{id}` 直到 `memory_pending` 归零，自动更新为「已归档 · 回溯窗口 X/Y」并刷新侧栏画像/进度；失败则显示「记忆归档失败」。
- 实测（真实 opencode）：第 5 轮回复 **5.01s** 先返回，后台回溯总结在回复后 **15.88s** 完成（主流程不再等总结）；在此期间浏览器已成功发送第 6 条消息；结束时等待后台完成耗时 6.36s；最终归档 12 条（6 轮）、回溯 2 条（第 5 轮 + 收尾）完整无丢失。
- 注意：归档/回溯检索是最终一致的——回复后到后台入库完成的极短窗口内，检索可能暂时看不到本轮记录（本轮及最近对话仍在会话上下文，可正常回答）；`end_session` 会等待后台任务完成后再收尾。

### 流式输出与首字耗时

- **LLM 真流式**：`OpenAIChatClient.stream_chat()` 使用 `stream=True`，内容增量通过 `on_delta` 回调实时上报，流结束后返回聚合的完整 `LLMResponse`；工具调用分片按 `index` 聚合（id / name / arguments 可能分散在多个 chunk）。`MemoryAgent.chat` 优先调用 `stream_chat`（不可用时回退 `chat`），把每段内容转换为 observer `delta` 事件。
- **SSE 首字直通**：服务端把 `delta` 翻译为 SSE `delta` 事件；首字一到达即推送到浏览器，不再等待整段回答完成；`final` 仍发送权威全文用于校正，随后 `done`。
- **前端增量渲染**：`updateStreamingMessage` 原地更新 `.markdown` 与流式光标，不重建整条消息（避免入场动画重播/闪烁）；`final` 时用完整回答替换并把光标收起。首个 `delta` 立即渲染，后续 `delta` 用 `requestAnimationFrame` 合批到下一帧，减少高频重渲染。
- **实测（2026-12-24，真实 opencode `deepseek-v4.1-flash`）**：
  - 3 次约 400 字长回答（平均 419 字、31.3 个 delta 段）：**首字平均 2.788s**（各次 4.305 / 1.578 / 2.480s），**完整回答平均 5.361s**，**流式尾段平均 2.573s**；`delta` 拼接与 `final` 完全一致。
  - 工具调用轮（先 `core_memory_update` 再回复）：工具 2.945s 开始 / 2.947s 结束；工具后 **1.721s 出现首字**（总首字 4.668s），完整回答 4.696s。
  - 第 5 轮触发后台总结：**首字 1.695s**、**完整回答 4.330s** 先返回；后台总结在流关闭后 **10.793s** 完成，窗口清零 0/5，期间主流程不被阻塞。
  - 浏览器实测（约 494 字回答）：**DOM 首字 2.333s**、**完整回答 6.128s**、**侧栏已归档 9.049s**；流式截图中仅渲染 69 字（带光标），最终 494 字，无 console/page 报错。
- **前端资源缓存**：`index.html` 静态资源带版本参数（当前 `?v=2`），`/static/*` 响应 `Cache-Control: no-cache, must-revalidate`，前端更新后普通刷新即可加载最新 `app.js` / `styles.css`，避免旧缓存导致看不到流式效果。

### 输出耗时优化（2026-12-24）

真实网关探测显示：opencode `deepseek-v4.1-flash` 本身存在约 **1.5~3s** 的基础首字延迟（即使只回复 1 个字、prompt 从几十字到 2.7 万字，TTFT 变化也不大），因此主要优化空间在减少「额外的 LLM 往返与工具等待」：

- **写入型工具「先回答后写画像」快速路径**：提示词强制要求（不需要先检索时）同一条响应先输出完整答复，再附 `core_memory_update`；`MemoryAgent.chat` 检测到「正文非空 + 仅写入型工具（`POST_ANSWER_WRITE_TOOLS`）且执行成功」时，执行写入后直接以该正文收尾，不再发起第二次 LLM 调用。模型未遵循（工具轮无正文）或写入失败时自动回退原流程。
- **同轮多个只读工具并行**：`core_memory_get` / `recollection_search` / `archive_search` 在同一轮出现多个调用时用线程池并行执行（tool 结果仍按原顺序回填）；检索提示词引导「核实原话/细节时同一轮同时调用回溯与归档检索」。
- **服务端 `final` 先发**：`chat_stream` 的 worker 在 `agent.chat` 返回后立即推送 `final`，再构建会话快照发送 `done`，前端更早收起流式光标。
- **前端流式渲染合批**：首个 `delta` 立即渲染（保证首字时间），后续 `delta` 用 `requestAnimationFrame` 合批渲染；仅当滚动条原本在底部附近时才自动跟随滚动。
- **连接复用与启动预热**：OpenAI chat / embedding 客户端使用 120 秒 keep-alive 连接池（httpx 默认空闲 5 秒即断开），`memory-agent-web` 启动时后台线程调用 `GET /models` 预热 chat 与 embedding 连接；`httpx` 因此纳入运行时依赖。
- **实测（真实 opencode，2026-12-24）**：
  - 典型写入画像轮（第 1 轮自我介绍 / 第 2 轮追加信息 / 第 5 轮偏好）：**首字 1.998s / 2.474s / 2.179s**，`tool_start` 均晚于首字（4.511s / 3.248s / 2.500s），即**一次 LLM 往返**完成「回答 + 写画像」；优化前同场景为「先调工具再回答」两次 LLM 往返（上次实测工具 2.945s 开始、首字 4.668s、完整 4.696s）。
  - 浏览器实测（Playwright + Chrome）：第 1 轮 DOM 首字 **1.433s**、流式结束 1.979s、侧栏画像实时更新且 meta 自动变为「已归档 · 回溯窗口 1/5」；第 2 轮约 647 字长回答中间态渲染 67 字（带唯一光标），结束后光标移除；无 console/page 报错。
  - 同轮双检索（`recollection_search` + `archive_search`）：工具几乎同时开始（2.387s / 2.388s）、同时结束（3.659s），回答首字 4.970s、完整 5.168s（此前串行检索轮实测首字 8.172s / 完整 8.645s）。
  - 网关本身存在时段波动（同一时段直连长回答采样首字 3.7~14.3s），首字绝对值会随时段变化；本次优化减少的是往返次数与本地处理/渲染耗时。
  - 详细数据与证据见 `records/20261224-输出耗时优化.md` 与 `records/evidence/20261224-输出耗时优化-*`。

## 统一封装：MemoryManager

所有三层记忆的增删改查与会话生命周期都封装在 `src/memory_agent/memory_manager.py` 的 `MemoryManager`：

| 记忆层 | 增 | 查 | 改 | 删 | 其他 |
|--------|----|----|----|----|------|
| 核心记忆 | `create_core_memory`、`start_session`（不存在时自动创建） | `get_core_memory`、`get_session_persona` | `update_core_memory`（直接 PG）、`update_session_persona`（Redis 工作副本） | `delete_core_memory` | `start_session` / `end_session` |
| 回溯记忆 | `save_recollection`（自动总结 / 工具手动） | `get_recollection`、`search_recollection` | `update_recollection`（重新向量化） | `delete_recollection` | 每满窗口由 `record_turn` 自动触发 |
| 归档记忆 | `append_archive`（`record_turn` 自动调用） | `get_archive`、`search_archive` | `update_archive`（重新向量化） | `delete_archive` | `record_turn` 一次归档一轮两条消息 |

- 所有检索都会带上 `user_id` 过滤，只返回当前用户的数据；带 `user_id` 参数的删除会校验归属，禁止跨用户删除。
- `MemoryManager` 依赖 `CoreStore` / `WorkingStore` / `VectorStore` / `Embedder` / `Summarizer` 协议，单元测试使用内存假实现，不依赖外部服务。

## Agent 工具（MemoryToolbox）

Agent 携带 7 个 function calling 工具，在对话中自动读写记忆：

| 工具 | 作用 | 说明 |
|------|------|------|
| `core_memory_get` | 查 | 查看 Redis 人物画像工作副本（画像本身每轮已注入上下文，通常无需主动调用） |
| `core_memory_update` | 改 | 增量更新画像：`summary` 覆盖摘要，`append` / `remove` / `replace` 操作列表字段；只写 Redis，会话结束回写 PG |
| `recollection_search` | 查 | 语义检索历史回溯摘要（回答「我们之前聊过什么」优先用）；结果带可读记录时间 `created_at_text` |
| `recollection_save` | 增 | 手动补充一条回溯摘要（日常由系统每 5 轮自动总结） |
| `recollection_delete` | 删 | 按 `memory_id` 删除回溯记忆（校验归属） |
| `archive_search` | 查 | 语义检索完整对话原话，可按 `session_id` 限定会话；结果带原话与 `created_at_text` 记录时间 |
| `archive_delete` | 删 | 按 `memory_id` 删除归档消息（校验归属） |

工具出错不会中断对话：`MemoryToolbox.dispatch()` 会把错误包装成 `{"error": "..."}` 回填给模型，让它自行纠正参数或换一种方式回答。

## Web 前端对话框

`memory-agent-web` 启动 FastAPI 服务并托管原生 HTML/CSS/JS 前端（无构建步骤、无外部 CDN 依赖、离线可用）：

| 欢迎页 | 对话与记忆活动 | 记忆检索 |
|---|---|---|
| ![欢迎页](docs/assets/web-welcome.png) | ![对话](docs/assets/web-chat.png) | ![记忆检索](docs/assets/web-search.png) |

主要功能：

- **身份入口**：输入 `user_id` 开始会话；已有活跃会话可一键「新建会话」（后端自动收尾旧会话并回写人物画像）。
- **流式对话**：`POST /api/sessions/{id}/chat/stream`（SSE）实时推送 `delta` 增量、记忆工具活动与最终 `final` 回答；前端原地增量渲染 Markdown（表格、代码块、列表，全部先转义防 XSS），带流式光标，首字到达即显示；回复完成后立即解锁输入框，记忆录入在后台异步完成。
- **记忆活动可视化**：气泡内按三层配色展示 `tool_start` / `tool_end` 记忆操作（如「更新人物画像 · 已写入 Redis 工作副本」「检索归档记忆 · 命中 3 条」），回答下方显示轮次、归档状态（后台「记忆归档中…」→「已归档」）、回溯窗口进度与画像变化标签，后台完成后自动轮询刷新。
- **侧栏记忆面板**：实时人物画像（Redis 工作副本）、对话轮次、回溯窗口进度条（如 2/5）、按层检索 Milvus（回溯摘要 / 归档原话，展示相似度、轮次、记录时间与来源）、结束会话并回写 PG。
- **会话恢复**：刷新页面自动用 `session_id` 拉取快照恢复历史消息、画像与窗口进度（服务进程重启后活跃会话丢失，持久记忆仍在 PG/Redis/Milvus 中，可重新开始会话）。
- **响应式**：桌面双栏布局，窄屏自动切换为可滑出的侧栏抽屉。

### 启动 Web 服务

```bash
memory-agent-web
# 或：python -m memory_agent.server --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
# 接口文档（Swagger）：http://127.0.0.1:8000/api/docs
```

监听地址可通过 `WEB_HOST` / `WEB_PORT` 或 `--host` / `--port` 配置（默认 `127.0.0.1:8000`）。

### HTTP / SSE 接口

| 方法与路径 | 请求体 | 说明 |
|------------|--------|------|
| `GET /` | — | 前端页面 |
| `GET /api/health` | — | 服务状态、provider、模型名、向量维度、回溯窗口大小 |
| `POST /api/sessions` | `{"user_id": "alice"}` | 开始会话：PG→Redis 载入画像；同用户已有活跃会话会先自动结束（回写 PG）；返回会话快照 |
| `GET /api/sessions/{id}` | — | 当前会话快照：画像、轮次（含已回复轮次）、窗口进度、`memory_pending`（后台任务数）、`memory_error`、历史消息（刷新与轮询用） |
| `POST /api/sessions/{id}/chat` | `{"message": "..."}` | 非流式对话：立即返回 `reply`、`session`、`turn_index`、`memory_async: true`、`recollection_created: null`、`tools`；记忆录入后台进行 |
| `POST /api/sessions/{id}/chat/stream` | `{"message": "..."}` | SSE 流式对话（事件见下表）；`delta` 增量到达即渲染，`final` 发权威全文，回复后立即结束，后台状态由快照轮询 |
| `POST /api/sessions/{id}/search` | `{"layer": "recollection"\|"archive", "query": "...", "top_k": 5}` | 检索当前用户的回溯摘要或归档原话（展示记录时间） |
| `POST /api/sessions/{id}/end` | — | 结束会话：先等待后台记忆队列完成，再回写 PG、收尾总结剩余轮次、清理 Redis 工作区 |
| `GET /api/docs` | — | Swagger UI |

SSE 事件顺序：`status`（思考中）→（工具轮）若干 `tool_start` / `tool_end` → `delta`（最终回答逐段增量，可能多段）→ `final`（最终回答全文）→ `done`（会话快照 + `turn_index` + `memory_async: true` + `recollection_created: null` + `memory_pending`）；出错时发送 `error` 且本轮不提交记忆任务。回复后后台记忆录入（归档 / 回溯总结）继续执行，可通过 `GET /api/sessions/{id}` 的 `memory_pending` 观察完成状态。

> 同一会话并发请求会返回 `409`；单个用户同时只保留一个活跃会话。`MemoryAgent.chat(session, message, observer=...)` 的 observer 事件会被服务端翻译为上述 SSE 事件（含 `turn_queued`）。

## 快速开始

### 方式 A：Docker 一键部署（推荐）

只需本机安装 Docker（含 Compose v2 插件），即可把 **Web 应用 + PostgreSQL + Redis + Milvus（含 etcd / MinIO）** 共 6 个服务一次拉起；镜像构建、依赖安装、数据库初始化都在 Docker 内完成，不污染本机 Python 环境。

#### 1. 获取代码

```bash
git clone git@github.com:liaorunnan/memory-agent.git
cd memory-agent
```

（代码已在本机 `D:/Code/项目/memory-agent` 时直接进入该目录。）

#### 2. 准备 `.env`

```bash
cp .env.example .env
# 或直接复制统一机密仓库中已配好的完整配置（推荐）：
# cp ../medical-secrets/memory-agent/app.env .env
```

至少填写 opencode 网关的 `LLM_API_KEY`（也可换用任意 OpenAI 兼容模型 / Embedding，说明见下一节「配置 `.env`」）。真实密钥只保存在本地 `.env` 或私有仓库 `liaorunnan/medical-secrets/memory-agent/`；`.dockerignore` 已排除 `.env`，**不会被打进镜像，也不要提交到 git**。

#### 3. 构建并启动

```bash
docker compose up -d --build --wait
```

`--build` 会依据 `Dockerfile` 构建应用镜像 `memory-agent-web:local`（`python:3.12-slim`、非 root 用户 `app`、内置 `HEALTHCHECK`），`--wait` 会等到 6 个服务全部 `healthy` 才返回。首次构建约 1~2 分钟（需拉取基础镜像与 pip 依赖）。

#### 4. 验证部署

```bash
docker compose ps
# 6 个服务 app / postgres / redis / etcd / minio / milvus 均为 Up (healthy)

curl http://127.0.0.1:8000/api/health
# 期望返回：
# {"status":"ok","provider":"opencode","llm_model":"deepseek-v4.1-flash",
#  "embedding_model":"qwen3-embedding-8b","embedding_dim":1024,"recollection_window":5}

docker compose logs --tail=20 app   # 无报错、无逐请求日志噪声
```

浏览器打开 `http://127.0.0.1:8000` 应看到欢迎页（模型标签显示 `opencode · deepseek-v4.1-flash · qwen3-embedding-8b`）；`http://127.0.0.1:8000/api/docs` 为 Swagger 接口文档。

#### 5. 服务地址与端口

| 服务 / 容器 | 宿主机地址 | 说明 |
|-------------|------------|------|
| `app` / `memory-agent-app` | `http://127.0.0.1:8000` | Web 前端对话框 + REST/SSE API + `/api/docs`（容器内 8000） |
| PostgreSQL / `memory-agent-postgres` | `localhost:15432` | 用户 `memory` / 密码 `memory` / 库 `memory_agent` |
| Redis / `memory-agent-redis` | `localhost:16379` | DB 0 |
| Milvus / `memory-agent-milvus` | `http://localhost:19530` | 健康检查 `http://localhost:9091/healthz` |
| MinIO 控制台 / `memory-agent-minio` | `http://localhost:19001` | `minioadmin` / `minioadmin` |

- 宿主端口故意避开常用 5432 / 6379，避免与本机已有 PG / Redis 冲突。
- 容器内通过 compose 服务名访问依赖（`postgres:5432`、`redis:6379`、`milvus:19530`），由 `docker-compose.yml` 的 `environment` 覆盖 `.env` 中的宿主机地址；`.env` 里的 `PG_DSN` / `REDIS_URL` / `MILVUS_URI` 只在本地源码运行（方式 B）时生效。
- 修改 Web 端口：改 `docker-compose.yml` 中 `app.ports` 的宿主机侧（如 `"8080:8000"`）；容器内监听保持 `8000`。修改 PG / Redis / Milvus 的宿主机映射端口只需同步更新本机客户端连接串，容器内部地址不变。
- 宿主机端口被占用时 `docker compose up` 会报 `port is already allocated`，修改对应映射端口即可。

#### 6. 常用运维命令

```bash
docker compose ps                           # 查看 6 个服务健康状态
docker compose logs -f app                  # 实时查看应用日志
docker compose up -d --force-recreate app   # 修改 .env 后重建应用容器，让新环境变量生效
docker compose up -d --build --wait         # 修改代码后重建应用镜像并重启（等待全部健康）
docker compose restart app                  # 仅重启应用进程（不会重新读取 .env）
docker compose stop app                     # 仅停止应用，保留依赖与数据
docker compose down                         # 停止全部服务（保留数据卷）
docker compose down -v                      # 停止并清空全部数据卷（PG / Redis / Milvus 数据全清）
```

#### 7. 数据持久化与升级

- 数据卷：`pg_data`（核心记忆）、`redis_data`（工作副本 / 缓冲区 / 最近总结缓存）、`etcd_data`、`minio_data`、`milvus_data`（回溯记忆 + 归档记忆）。`docker compose down` 不会删除数据卷，下次 `up` 后记忆仍在；只有 `down -v` 才会清空。
- 升级代码：`git pull && docker compose up -d --build --wait`。
- 部署到另一台机器：`git clone git@github.com:liaorunnan/memory-agent.git` → 准备 `.env` → `docker compose up -d --build --wait`，无需安装 Python 或其他本地依赖。

#### 8. Docker 常见问题

- **构建时拉取 `docker/dockerfile` 相关镜像返回 401**：本机镜像站可能对 BuildKit 外部 Dockerfile frontend 返回 401。`Dockerfile` 已不使用 `# syntax=docker/dockerfile:1`，由内置 BuildKit 解析即可（详见 `PITFALLS.md` P-005）。
- **首次启动等待较久 / Milvus 暂未 healthy**：Milvus standalone 首次初始化需要 30~60 秒（`start_period: 30s`），可先用 `docker compose ps` 观察状态、`docker compose logs milvus` 查看进度。
- **修改 `.env` 后不生效**：`env_file` 只在创建容器时注入，`restart` 不会更新环境变量；请执行 `docker compose up -d --force-recreate app`。
- **确认镜像不含密钥**：`docker compose exec app sh -c 'test ! -f /app/.env && echo "no .env in image"'`。
- **浏览器无法访问 8000 端口**：确认容器内监听 `0.0.0.0:8000` 且 `app.ports` 映射正确；Windows / macOS 还需确认 Docker Desktop 端口转发未被安全软件拦截。

### 配置 `.env`（两种方式通用，默认按 opencode 网关）

```bash
cp .env.example .env
# 或直接使用统一机密仓库中的完整配置（推荐）：
# cp ../medical-secrets/memory-agent/app.env .env
```

本项目默认对接 **opencode 网关**（OpenAI 兼容接口）：

```dotenv
LLM_API_KEY=<opencode 网关密钥，来自 medical-secrets/memory-agent/app.env>
LLM_BASE_URL=https://opencode.ai/inference/go/openai/v1
LLM_MODEL=deepseek-v4.1-flash
LLM_SESSION=ses_memory_agent_local   # 必填：opencode 网关要求请求头 x-opencode-session

EMBEDDING_MODEL=qwen3-embedding-8b
EMBEDDING_DIM=1024
EMBEDDING_SEND_DIMENSIONS=true        # 网关支持 dimensions 参数，直接返回 1024 维

MEMORY_TIMEZONE=Asia/Shanghai         # 当前时间注入与记忆记录时间展示的时区（IANA 名称）
```

要点：

- opencode 网关要求每个请求携带 `x-opencode-session` 头（缺失返回 400）；`LLM_SESSION` 会同时注入 chat 与 embeddings 客户端。
- `EMBEDDING_*` 留空时复用 LLM 的 key / base_url；`EMBEDDING_DIM=1024` 必须与 Milvus collection 维度一致。首次 `init_schema` 按该维度建集合；修改维度后需重建 collection（或改 collection 名称），否则报维度不匹配。
- 也可换用其他 OpenAI 兼容供应商（如通义千问、OpenAI）：修改 `LLM_BASE_URL` / `LLM_MODEL`（其他端点可把 `LLM_SESSION` 留空），并单独配置 `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` / `EMBEDDING_DIM`。
- 真实密钥只存本地 `.env` 或私有仓库 `liaorunnan/medical-secrets` 的 `memory-agent/` 子目录，禁止提交到本仓库。

### 方式 B：本地源码运行（开发 / 调试）

先完成上面的 `.env` 配置，再只启动基础设施容器（不构建 app 镜像，依赖端口映射到宿主机）：

```bash
docker compose up -d --wait postgres redis etcd minio milvus

python -m venv .venv
# Windows Git Bash: source .venv/Scripts/activate ；PowerShell: .venv\Scripts\Activate.ps1
source .venv/bin/activate
pip install -e ".[dev]"

# Web 前端对话框
memory-agent-web
# 打开 http://127.0.0.1:8000

# 或命令行对话
memory-agent --user-id alice
# 或：python -m memory_agent.cli --user-id alice
```

CLI 命令：`/persona` 查看当前 Redis 人物画像工作副本，`/help` 查看帮助，`/exit` 结束会话（先等待后台记忆录入完成，再回写核心记忆、收尾总结剩余轮次、清理 Redis 工作区）。最小程序化示例见 `examples/quickstart.py`；程序化场景可调用 `agent.wait_for_memory(session_id)` 显式等待后台记忆录入完成。

## 测试

```bash
# 单元 / 接口测试（内存假实现，不依赖外部服务）：57 passed, 1 skipped
pytest

# 真实 PostgreSQL / Redis / Milvus 集成测试（需先 docker compose up -d --wait）：共 58 passed
MEMORY_AGENT_RUN_INTEGRATION=1 pytest -q
```

- 单元测试覆盖：人物画像补丁语义与渲染、会话生命周期与 PG 回写、每 5 轮回溯总结与跨窗口续写、剩余轮次收尾总结、Milvus 缓存失效兜底、三层 CRUD 与跨用户隔离、工具调用与错误回填、Agent 工具循环 / 工具轮数上限 / observer 事件、写入工具快速路径（同响应正文 + `core_memory_update` 单次往返、需检索/混合工具/写入失败时回退循环）、同轮多只读工具并行执行、Web API（会话创建/恢复/自动收尾、SSE 事件顺序与内容、非流式对话、记忆检索、错误事件与会话可继续性）、时间锚定（当前时间注入提示词、总结 prompt 携带每轮时间与绝对日期规则、工具/检索接口返回 `created_at_text`）、后台录入（聊天先返回不阻塞、后台失败隔离、同会话顺序与 5 轮总结、结束会话等待 flush、画像 dirty 不被后台 turn_count 覆盖）、流式输出（`stream_chat` 内容/工具调用分片聚合、Agent `delta` 事件、工具轮后流式回答、SSE `delta` 顺序与拼接=final）、客户端/Agent 预热（`models.list` 预建连通，失败静默）。
- 集成测试覆盖：真实 PG 建表/创建/回写；真实 Redis 工作副本、缓冲与清理；真实 Milvus 两个 collection 的建表、维度校验、upsert、标量过滤检索、最新回溯兜底、删除。
- 真实 opencode 网关联调（`deepseek-v4.1-flash` 工具调用 + `qwen3-embedding-8b` 1024 维）、时间锚定实测、后台录入实测、流式输出与首字耗时实测（长回答首字平均 2.788s / 完成 5.361s、工具轮首字 4.668s、浏览器 DOM 首字 2.333s / 完成 6.128s）、输出耗时优化实测（写入工具快速路径单次往返首字 1.998s、双检索并行、浏览器 DOM 首字 1.433s）与前端浏览器自动化验证结果记录在 `records/20261224-前端对话框与opencode接入.md`、`records/20261224-记忆时间锚定与相对时间改写.md`、`records/20261224-记忆后台异步录入.md`、`records/20261224-流式输出与首字耗时测试.md`、`records/20261224-输出耗时优化.md`。

## 目录结构

```text
memory-agent/
├── AGENTS.md                  # 项目智能体工作规则
├── README.md
├── PITFALLS.md                # 踩坑记录（现象→原因→解决→预防）
├── RESOURCES.md               # 参考资料
├── docs/
│   ├── ARCHITECTURE.md        # 数据模型 / Key / 时序 / 工具契约 / Web 协议详解
│   └── assets/                # 前端界面截图（README 用）
├── records/                   # 每次工作的记录（TEMPLATE.md 为模板）
├── deploy/init.sql            # PostgreSQL 初始化脚本
├── docker-compose.yml         # 一键启动：PG + Redis + Milvus（etcd / MinIO）+ app（Web 应用）
├── Dockerfile                 # Web 应用镜像（python:3.12-slim、非 root、HEALTHCHECK）
├── .dockerignore              # 构建上下文排除 .env / .venv / records / tests 等
├── pyproject.toml
├── .env.example
├── examples/quickstart.py
├── src/memory_agent/
│   ├── config.py              # pydantic-settings 配置
│   ├── models.py              # Persona / CoreMemory / RecollectionMemory / ArchiveMemory 等
│   ├── time_utils.py          # 时区解析与本地时间格式化（created_at_text / 当前时间）
│   ├── prompts.py             # Agent 系统提示词（含当前时间与时间规则）+ 回溯总结提示词
│   ├── llm.py                 # OpenAI 兼容 chat + stream_chat（流式增量/工具分片聚合，支持 opencode session 头）
│   ├── embeddings.py          # OpenAI 兼容 embeddings
│   ├── summarizer.py          # LLMSummarizer
│   ├── memory_manager.py      # 三层记忆统一 CRUD + 会话生命周期
│   ├── ingestion.py           # BackgroundIngestor：按会话串行后台记忆录入队列
│   ├── tools.py               # 工具 schema 与 MemoryToolbox
│   ├── agent.py               # MemoryAgent 对话循环 + observer 事件
│   ├── server.py              # FastAPI Web 服务：REST + SSE + 静态前端
│   ├── bootstrap.py           # 按 Settings 组装真实组件
│   ├── cli.py                 # 命令行对话
│   ├── web/                   # 原生前端：index.html / styles.css / app.js / favicon.svg
│   └── stores/
│       ├── base.py            # CoreStore / WorkingStore / VectorStore 协议
│       ├── pg_core.py         # PostgreSQL 核心记忆存储
│       ├── redis_working.py   # Redis 工作区
│       └── milvus_memory.py   # Milvus 回溯 + 归档存储
└── tests/                     # 单元测试 + Web 接口测试 + 真实存储集成测试
```

## 设计边界与已知限制

- **单用户单活跃会话**：人物画像工作副本按 `user_id` 存在 Redis `memory:core:{user_id}`；Web 服务在新建同用户会话时会先自动结束旧会话；同一用户多进程/多实例并发仍会互相覆盖工作副本，当前按单实例串行使用设计。
- **Web 活跃会话在进程内**：`session_id → AgentSession + asyncio.Lock` 保存在服务进程内存；服务重启后未结束的会话无法通过 `GET /api/sessions/{id}` 恢复（Redis/PG/Milvus 中的记忆数据不受影响），前端会回到欢迎页重新开始会话。未主动结束的会话不会回写画像（Redis 工作副本保留至 TTL，直到下次 `start_session` 以 PG 覆盖）。
- **核心记忆异常兜底**：会话中若 Redis 人物画像工作副本因异常过期，结束时会跳过回写并记录警告（不会用空画像覆盖 PG）；正常 TTL 为 `max(CORE_TTL_SECONDS, SESSION_TTL_SECONDS)`。
- **摘要与归档长度上限**：回溯摘要 4000 字符、单条归档消息 12000 字符，超出会截断并加省略号；如业务需要更长内容可调整 `models.py` 中的常量并确认 Milvus 行大小限制。
- **最新回溯兜底查询**：Redis 最近总结缓存丢失时从 Milvus 拉取该用户至多 16384 条回溯记忆并按 `(created_at, id)` 取最新；回溯记忆量极大时应改为独立索引/指针方案。
- **LLM 调用失败**：工具轮数超过 `AGENT_MAX_TOOL_ROUNDS` 或 LLM 返回空回复会抛 `AgentLoopError`，本轮不会归档；Web 端通过 SSE `error` 事件展示错误，会话仍可继续下一条消息。
- **归档新增由系统自动完成**：为避免 Agent 重复写或篡改原话，工具集没有暴露 `archive_append` / `archive_update`；如确需人工修正，可调用 `MemoryManager.update_archive` / `append_archive`。
- **时间锚定是提示词级改写，不是存储层强制归一化**：核心记忆条目本身不带逐条时间戳，历史旧画像/旧总结也不会被批量重写；模型写入新时间安排时输出绝对日期，旧记录则靠每条记录的 `created_at_text` 在检索时换算。归档保留原话不改写。若要 100% 确定性归一化，可在写入侧增加专用日期解析器/规则层。
- **记忆录入是最终一致的**：回复先返回，归档/回溯总结由后台线程池完成（单会话严格串行，默认 `max_workers=4`）。后台失败不重试，仅记录日志并通过快照 `memory_error` 暴露；归档/回溯检索在后台完成前可能暂缺本轮数据（会话上下文仍保留最近 50 轮）；`end_session` / `agent.close()` 会等待后台队列完成，避免丢失未落盘记忆。
- **流式输出边界**：`stream_chat` 过程中若中断，已发送的 `delta` 无法回收；本轮抛 `LLMError`，服务端发 `error` 事件、本轮不归档不进后台队列，前端把消息标记为失败/不完整。首字耗时受模型负载影响波动明显（实测长回答 1.58~4.31s，网关不同时段可达 14s），流式只保证首字早于完整回答，不承诺固定 TTFT。工具轮的首字包含工具思考与执行时间，工具结束后才开始最终回答的流式输出。写入工具快速路径依赖模型遵循「先正文后工具」的输出顺序；不遵循时自动回退为两次请求，不影响功能正确性。

## 档案与安全

- 工作规则见 `AGENTS.md`：每次工作一页记录（`records/`），踩坑当场记入 `PITFALLS.md`。
- 本仓库只保存 `.env.example`，真实 `.env`、密钥、API Key 不入库；统一存放于私有机密仓库 `liaorunnan/medical-secrets` 的 `memory-agent/` 子目录。

## 许可证

本项目采用自定义 **MemoryAgent License 1.0**（基于 MIT License，附加 Anthropic 排除条款），完整条款见 [`LICENSE`](LICENSE)：

- **允许**：任何人或组织（含商业公司）免费使用、复制、修改、合并、发布、分发、再许可及销售本软件，可用于商业目的，需保留版权与许可声明。
- **禁止**：**Anthropic PBC（Claude Code 的开发公司）** 及其关联公司、子公司、母公司、控制方/受控方、承继方或其代表实体，不得以任何方式（含商业目的）使用、复制、修改、合并、发布、分发、再许可、销售、托管或以其他方式利用本软件及其衍生作品；下游任意接收方也不得再许可、分发或使 Anthropic 获得本软件。
- **性质说明**：因该许可证排除特定主体，属于 **source-available（源码可用）** 协议，**不是 OSI 认证的开源许可证**；仓库公开可访问不代表 OSI 开源。Anthropic 如需授权，须事先取得版权人的书面许可。
- 本许可证不构成法律意见，商业使用前请自行评估合规性。
