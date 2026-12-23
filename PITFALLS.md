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
