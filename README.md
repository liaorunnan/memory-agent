# memory-agent —— 三层记忆智能体

> 核心记忆（人物画像，PostgreSQL + Redis 工作副本）· 回溯记忆（阶段总结，Milvus 向量化）· 归档记忆（完整对话，Milvus 向量化）

`memory-agent` 是一个可直接对话的长期记忆智能体工程：把用户记忆拆成三层职责清晰的存储，所有增删改查统一收口到 `MemoryManager`，再通过 function calling 工具交给 Agent 在每轮对话中自动读写。

## 三层记忆

| 记忆层 | 内容 | 存储 | 读写时机 |
|--------|------|------|----------|
| **核心记忆** | 人物画像（结构化 JSON：摘要 / 性格 / 偏好 / 背景 / 目标 / 事实 / 备注） | PostgreSQL `core_memory` 持久化；Redis 作会话工作副本 | 会话开始：PG → Redis（覆盖旧缓存）；每轮对话：画像完整注入 system prompt；对话中：Agent 用 `core_memory_update` 只改 Redis；会话结束：有变更才回写 PG（version + 1），随后清理工作副本 |
| **回溯记忆** | 阶段摘要：把「上一轮总结 + 最近 5 轮对话」交给 LLM 压缩 | Milvus `recollection_memory`（向量化） | 每积累 5 轮自动生成一条并写入 Milvus；会话结束时若还有不足 5 轮的剩余对话，按 `SUMMARY_ON_END` 做收尾总结 |
| **归档记忆** | 完整逐轮对话：每轮 user / assistant 各存一条，保留原话 | Milvus `archive_memory`（向量化） | 每轮对话结束后自动写入（确定性 ID + upsert 幂等） |

## 架构总览

```mermaid
flowchart TD
    U[用户消息] --> A[MemoryAgent 对话循环]
    A -->|每轮读取并注入 system prompt| W[(Redis 工作区<br/>人物画像工作副本 / 会话状态 / 轮次缓冲 / 最近总结缓存)]
    A <-->|function calling| T[MemoryToolbox 工具集]
    T --> W
    T --> V[(Milvus<br/>recollection_memory<br/>archive_memory)]
    A -->|每轮自动归档 user + assistant| V
    A -->|缓冲满 5 轮: 上一轮总结 + 最近 5 轮| S[LLM 总结] --> V
    P[(PostgreSQL core_memory)] -->|会话开始: 载入| W
    W -->|会话结束: 有变更则回写| P
```

### 核心记忆为什么每轮都在上下文里？

`MemoryAgent.chat()` 在**每一次调用 LLM 前**都会调用 `MemoryManager.get_session_persona()` 从 Redis 读取最新人物画像并重建 system prompt；如果本轮工具调用（`core_memory_update`）修改了画像，还会立即刷新 system prompt 再继续调用模型。因此每一轮请求的上下文都必然包含完整人物画像（七个分区固定输出，空分区显示「暂无记录」）。

### 回溯记忆如何滚动？

- Redis 中为每个会话维护一个轮次缓冲 `memory:session:{session_id}:turns`。
- 缓冲达到 `RECOLLECTION_WINDOW`（默认 5）轮时，调用 `Summarizer`，输入是「Redis 缓存的上一轮总结（`memory:summary:latest:{user_id}`）+ 最近 5 轮对话」，输出一条新摘要。
- 新摘要向量化后写入 Milvus `recollection_memory`，同时更新 Redis 的「上一轮总结」缓存，并清空已消费的窗口。
- 若 Redis 缓存丢失，会从 Milvus 中该用户 `created_at` 最新的一条回溯记忆回填（回溯记忆 ID 为时间有序编码，同秒也能稳定排序）。
- 下一次总结以上一次的总结为基础续写，因此摘要可以跨会话滚动累积。

### 归档记忆如何保证完整与幂等？

每轮对话的 user / assistant 消息分别作为独立记录写入 Milvus 并各自向量化；记录 ID 固定为 `{session_id}:{turn_index:04d}:{role}`，使用 upsert 写入，网络重试或同轮重放不会产生重复数据。单条消息超过 12000 字符会截断并记录日志（Milvus 单行/字段限制保护）。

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
| `recollection_search` | 查 | 语义检索历史回溯摘要（回答「我们之前聊过什么」优先用） |
| `recollection_save` | 增 | 手动补充一条回溯摘要（日常由系统每 5 轮自动总结） |
| `recollection_delete` | 删 | 按 `memory_id` 删除回溯记忆（校验归属） |
| `archive_search` | 查 | 语义检索完整对话原话，可按 `session_id` 限定会话 |
| `archive_delete` | 删 | 按 `memory_id` 删除归档消息（校验归属） |

工具出错不会中断对话：`MemoryToolbox.dispatch()` 会把错误包装成 `{"error": "..."}` 回填给模型，让它自行纠正参数或换一种方式回答。

## 快速开始

### 1. 启动依赖服务

需要 Docker；`docker-compose.yml` 自带 PostgreSQL 16、Redis 7、Milvus v2.6.10（含 etcd、MinIO）：

```bash
docker compose up -d --wait
```

| 服务 | 宿主机地址 | 说明 |
|------|------------|------|
| PostgreSQL | `localhost:15432` | 用户 `memory` / 密码 `memory` / 库 `memory_agent` |
| Redis | `localhost:16379` | DB 0 |
| Milvus | `http://localhost:19530` | 健康检查 `http://localhost:9091/healthz` |
| MinIO 控制台 | `http://localhost:19001` | `minioadmin` / `minioadmin` |

> 端口避开 5432 / 6379 是为了不和本机已有 PG / Redis 冲突；如需修改请同时更新 `.env`。

### 2. 安装

```bash
python -m venv .venv
# Windows Git Bash: source .venv/Scripts/activate ；PowerShell: .venv\Scripts\Activate.ps1
source .venv/bin/activate
pip install -e ".[dev]"
```

### 3. 配置 `.env`

```bash
cp .env.example .env
```

至少填写 `LLM_API_KEY`（OpenAI 兼容大模型）与向量化配置。`EMBEDDING_*` 留空时复用 LLM 的 key/base_url；若大模型供应商没有 embeddings 接口，请单独配置，例如通义千问：

```dotenv
LLM_API_KEY=sk-xxx
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus

EMBEDDING_API_KEY=sk-xxx
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v3
EMBEDDING_DIM=1024
```

> `EMBEDDING_DIM` 必须与 Milvus collection 的向量维度一致。首次 `init_schema` 会按该维度建 collection；修改维度后需重建 collection（或改 collection 名称），否则会抛出维度不匹配错误。

### 4. 开始对话

```bash
memory-agent --user-id alice
# 或：python -m memory_agent.cli --user-id alice
```

CLI 命令：`/persona` 查看当前 Redis 人物画像工作副本，`/help` 查看帮助，`/exit` 结束会话（回写核心记忆、收尾总结剩余轮次、清理 Redis 工作区）。

最小程序化示例见 `examples/quickstart.py`。

## 测试

```bash
# 单元测试（内存假实现，不依赖外部服务）
pytest

# 真实 PostgreSQL / Redis / Milvus 集成测试（需先 docker compose up -d --wait）
MEMORY_AGENT_RUN_INTEGRATION=1 pytest -q
```

- 单元测试覆盖：人物画像补丁语义与渲染、会话生命周期与 PG 回写、每 5 轮回溯总结与跨窗口续写、剩余轮次收尾总结、Milvus 缓存失效兜底、三层 CRUD 与跨用户隔离、工具调用与错误回填、Agent 工具循环与工具轮数上限。
- 集成测试覆盖：真实 PG 建表/创建/回写；真实 Redis 工作副本、缓冲与清理；真实 Milvus 两个 collection 的建表、维度校验、upsert、标量过滤检索、最新回溯兜底、删除。

## 目录结构

```text
memory-agent/
├── AGENTS.md                  # 项目智能体工作规则
├── README.md
├── PITFALLS.md                # 踩坑记录（现象→原因→解决→预防）
├── RESOURCES.md               # 参考资料
├── docs/ARCHITECTURE.md       # 数据模型 / Key / 时序 / 工具契约详解
├── records/                   # 每次工作的记录（TEMPLATE.md 为模板）
├── deploy/init.sql            # PostgreSQL 初始化脚本
├── docker-compose.yml         # PG + Redis + Milvus（etcd / MinIO）
├── pyproject.toml
├── .env.example
├── examples/quickstart.py
├── src/memory_agent/
│   ├── config.py              # pydantic-settings 配置
│   ├── models.py              # Persona / CoreMemory / RecollectionMemory / ArchiveMemory 等
│   ├── prompts.py             # Agent 系统提示词 + 回溯总结提示词
│   ├── llm.py                 # OpenAI 兼容 chat + tool calling
│   ├── embeddings.py          # OpenAI 兼容 embeddings
│   ├── summarizer.py          # LLMSummarizer
│   ├── memory_manager.py      # 三层记忆统一 CRUD + 会话生命周期
│   ├── tools.py               # 工具 schema 与 MemoryToolbox
│   ├── agent.py               # MemoryAgent 对话循环
│   ├── bootstrap.py           # 按 Settings 组装真实组件
│   └── stores/
│       ├── base.py            # CoreStore / WorkingStore / VectorStore 协议
│       ├── pg_core.py         # PostgreSQL 核心记忆存储
│       ├── redis_working.py   # Redis 工作区
│       └── milvus_memory.py   # Milvus 回溯 + 归档存储
└── tests/                     # 单元测试 + 真实存储集成测试
```

## 设计边界与已知限制

- **单用户单活跃会话**：人物画像工作副本按 `user_id` 存在 Redis `memory:core:{user_id}`；同一用户并发开启多个会话会共享并相互覆盖工作副本，当前按单会话串行使用设计。
- **核心记忆异常兜底**：会话中若 Redis 人物画像工作副本因异常过期，结束时会跳过回写并记录警告（不会用空画像覆盖 PG）；正常 TTL 为 `max(CORE_TTL_SECONDS, SESSION_TTL_SECONDS)`。
- **摘要与归档长度上限**：回溯摘要 4000 字符、单条归档消息 12000 字符，超出会截断并加省略号；如业务需要更长内容可调整 `models.py` 中的常量并确认 Milvus 行大小限制。
- **最新回溯兜底查询**：Redis 最近总结缓存丢失时从 Milvus 拉取该用户至多 16384 条回溯记忆并按 `(created_at, id)` 取最新；回溯记忆量极大时应改为独立索引/指针方案。
- **LLM 调用失败**：工具轮数超过 `AGENT_MAX_TOOL_ROUNDS` 或 LLM 返回空回复会抛 `AgentLoopError`，本轮不会归档；需调用方决定重试或提示用户。
- **归档新增由系统自动完成**：为避免 Agent 重复写或篡改原话，工具集没有暴露 `archive_append` / `archive_update`；如确需人工修正，可调用 `MemoryManager.update_archive` / `append_archive`。

## 档案与安全

- 工作规则见 `AGENTS.md`：每次工作一页记录（`records/`），踩坑当场记入 `PITFALLS.md`。
- 本仓库只保存 `.env.example`，真实 `.env`、密钥、API Key 不入库；统一存放于私有机密仓库 `liaorunnan/medical-secrets` 的 `memory-agent/` 子目录。
