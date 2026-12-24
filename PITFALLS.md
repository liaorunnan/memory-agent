# PITFALLS — 踩坑与经验

> 格式：**现象 → 原因 → 解决 → 预防**，每条标注日期与编号。遇到坑当场记录，禁止事后补录。

## P-001 本地依赖端口与已有服务冲突（2026-12-24）

- **现象**：准备 `docker compose up` 时发现本机已有 PostgreSQL（5432）和 Redis（6379）在监听；若 compose 直接映射默认端口会端口占用失败。
- **原因**：开发机长期运行着其他项目的 `postgres:16` / `redis` 容器，占用了常见默认端口。
- **解决**：`docker-compose.yml` 改为 `15432:5432`、`16379:6379`，Milvus 使用 `19530/9091`，MinIO 控制台使用 `19000/19001`；`.env.example`、README、`docs/ARCHITECTURE.md` 默认值同步为 `15432/16379`。
- **预防**：新增本地依赖前先执行 `docker ps`、`netstat -ano | grep LISTENING` 检查端口；任何端口变更必须同步 `.env.example`、README 与文档默认值。

## P-002 回溯记忆「取最新」在秒级时间戳并列时选错（2026-12-24）

- **现象**：单测 `test_previous_summary_falls_back_to_milvus_when_redis_cache_missing` 失败：清空 Redis 最近总结缓存后，新会话从 Milvus 回填到的 `previous_summary` 是第 1 条总结而不是最新第 2 条。
- **原因**：`RecollectionMemory.created_at` 是秒级 Unix 时间戳，连续两次总结落在同一秒；`id` 原为随机 `uuid4().hex`，按 `(created_at, id)` 取最大时退化成按随机 ID 取最大。
- **解决**：新增 `new_recollection_id()`，生成时间有序 ID（13 位毫秒时间戳 + 5 位进程内序号 + 16 位随机 hex）；`MilvusMemoryStore.latest_recollection()` 与测试假实现统一按 `(created_at, id)` 取最大，同秒也能稳定选最新。
- **预防**：涉及「取最新一条」的存储不要只依赖秒级时间戳 + 随机主键；使用时间有序/单调 ID 或显式版本号，并为缓存失效回退路径补单测。

## P-003 opencode 网关缺少 x-opencode-session 请求头返回 400（2026-12-24）

- **现象**：按 OpenAI 兼容方式直接请求 `https://opencode.ai/inference/go/openai/v1/chat/completions` 返回 `400 Request is missing x-opencode-session and cannot be routed efficiently`，但 key、base_url、model 均正确。
- **原因**：opencode 网关按 `x-opencode-session` 头进行路由，OpenAI SDK 默认不发送该请求头。
- **解决**：`Settings` 新增 `LLM_SESSION`（本地 `.env` 与 `.env.example` 为 `ses_memory_agent_local`）；`OpenAIChatClient` / `OpenAIEmbedder` 新增 `extra_headers` 参数，`bootstrap` 通过 `OpenAI(default_headers={"x-opencode-session": ...})` 同时注入 chat 与 embeddings 客户端；`LLM_SESSION` 为空时不发送，兼容其他 OpenAI 端点。
- **预防**：接入 opencode 网关必须同时配置 key、base_url、model、session 四项；接入新网关先做一次最小 chat（含 tool calling）与 embedding 探针，不要直接上完整应用。

## P-004 qwen3-embedding-8b 在 opencode 网关默认返回 4096 维（2026-12-24）

- **现象**：`qwen3-embedding-8b` 不指定维度时返回 4096 维；若按常见 1536 或未确认的维度先建 Milvus collection，会出现维度不匹配 / 写入失败。
- **原因**：模型原生输出 4096 维；opencode 网关支持 OpenAI 兼容的 `dimensions` 参数（实测 `dimensions=1024` 直接返回 1024 维，属于 MRL 截断维度）。
- **解决**：`.env` 与 `.env.example` 配 `EMBEDDING_MODEL=qwen3-embedding-8b`、`EMBEDDING_DIM=1024`、`EMBEDDING_SEND_DIMENSIONS=true`，`init_schema` 按 1024 维创建 collection；若改维度需重建 collection（或修改 collection 名称）。
- **预防**：切换 embedding 模型前先用最小请求探测返回维度、是否支持 `dimensions`；Milvus collection 维度必须与 `EMBEDDING_DIM` 保持一致，改配置时同步重建/迁移。

## P-005 Docker BuildKit 拉取 Dockerfile 外部 frontend 失败（2026-12-24）

- **现象**：`docker compose up -d --build --wait` 构建 `app` 镜像时在第一步失败：`failed to solve: failed to resolve source metadata for docker.io/docker/dockerfile:1: unexpected status from HEAD request to https://mf0x7ofl4m9o6i.xuanyuan.run/v2/docker/dockerfile/manifests/1?ns=docker.io: 401 Unauthorized`，日志指向 `Dockerfile:1` 的 `# syntax=docker/dockerfile:1`。
- **原因**：本机 Docker Desktop 配置了 Registry Mirror（`xuanyuan.run`），BuildKit 解析外部 Dockerfile 前端镜像 `docker/dockerfile:1` 时走镜像站返回 401；而基础镜像 `python:3.12-slim` 在同一镜像站可正常 pull（单独 `docker pull python:3.12-slim` 成功），并非基础镜像问题。
- **解决**：删除 Dockerfile 第一行 `# syntax=docker/dockerfile:1`（本 Dockerfile 未使用依赖新 frontend 的语法），由内置 BuildKit 直接解析；重新 `docker compose up -d --build --wait` 构建通过。
- **预防**：在带镜像站/内网代理的 Docker 环境里不要无必要声明 `# syntax=docker/dockerfile:...` 外部前端；遇到构建首步 `resolve image config for docker-image://docker/dockerfile` 失败先查镜像站对 frontend 的拉取能力，不要误判为基础镜像或网络整体不可用。

## P-006 运行时直接 import 的 httpx 仅在 dev extras 导致 Docker 镜像启动失败（2026-12-24）

- **现象**：本地测试与 venv 正常（已装 httpx）；重建 Docker 镜像后 `memory-agent-app` 反复重启、health 失败，容器日志为 `ModuleNotFoundError: No module named 'httpx'`（`embeddings.py` / `llm.py` 顶层 `import httpx`）。
- **原因**：`Dockerfile` 只安装运行时依赖（不装 `[dev]`）；此前 `httpx` 只列在 `[project.optional-dependencies].dev`（原作为测试/客户端传递依赖），新增直接 `import httpx` 配置长连接池后成为运行时硬依赖。
- **解决**：将 `httpx>=0.27.0` 移入 `[project].dependencies`，重新 `docker compose up -d --build --wait app` 后恢复 healthy。
- **预防**：任何源码顶层新增 import 的第三方库必须列入运行时 `dependencies`；本地 venv 通过不代表镜像有，改动依赖后要重建镜像并用容器冒烟验证（不能只跑单测）。
