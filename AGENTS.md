# AGENTS.md — 智能体工作规则

> **本文件是项目所有者（GitHub: [@liaorunnan](https://github.com/liaorunnan)）发布的强制规则。**
> **任何在本仓库工作的智能体（AI 助手 / Agent），开始任何操作前必须先通读本文件并严格遵守。**

## 项目背景

本项目是 **memory-agent（三层记忆智能体）**：一个把长期记忆拆成「核心记忆 / 回溯记忆 / 归档记忆」三层的 Python 智能体工程。本仓库同时是项目的**唯一权威档案库**。

三层记忆的职责边界（详见 `docs/ARCHITECTURE.md`）：

| 记忆层 | 内容 | 存储 | 写入时机 |
|--------|------|------|----------|
| 核心记忆 | 人物画像（结构化 JSON） | PostgreSQL + 会话期间 Redis 工作副本 | 会话开始 PG→Redis；对话中更新 Redis；会话结束回写 PG |
| 回溯记忆 | 对话阶段总结 | Milvus（向量化） | 每积累 5 轮对话（可配置），把「上一轮总结 + 最近 5 轮对话」交给 LLM 总结后写入 |
| 归档记忆 | 完整逐轮对话（user / assistant） | Milvus（向量化） | 每轮对话结束自动写入 |

所有记忆的增删改查统一封装在 `MemoryManager`；Agent 通过 `MemoryToolbox` 工具调用自动读写记忆。

## 核心规则（必须遵守）

### 1. 一切记录进仓库
所有调研、设计、编码、测试、踩坑与结论，都必须落盘到本仓库。**不允许只存在于对话中**。

### 2. 每次工作一页记录
- 工作**前**：复制 `records/TEMPLATE.md`，先填目标
- 工作**中/后**：记录动作、结果、证据、调整及原因
- **禁止事后凭记忆补录**

### 3. 踩坑当场记录
遇到任何坑，**当场**按「现象 → 原因 → 解决 → 预防」格式记入 `PITFALLS.md`，标注日期。

### 4. 信息与账号可复现
涉及的架构决策、数据结构、提示词、工具契约、本地/远程启动方式，记录到 `docs/` 与 `README.md`（敏感信息除外），标准：**换一台机器照文档能接着干**。

### 5. 数据与机密安全
- **不把大文件提交进 git**：大文件只记录位置和来源
- **业务仓库禁止存放凭据**：密码、密钥、API Key、`.env`、`.secrets/` 一律不得进入本仓库（代码、文档、日志、分支、tag、git 历史）；`.env` 与 `.secrets/` 已在 `.gitignore`
- **统一机密仓库**：所有项目共用的唯一私有集中机密仓库是 `liaorunnan/medical-secrets`，本项目对应子目录 **`memory-agent/`**（如需保存生产 `.env` 或服务器凭据）；只读引用，**严禁回传/复制回本业务仓库**
- **环境变量**：业务仓库只保留不含真实值的 `.env.example`；本地真实 `.env` 不入库
- **轮换意识**：已进入过 git 历史的凭据即使清理后仍视为已泄露，须安排轮换

### 6. 保持与 GitHub 同步
- 完成记录更新后，执行 `git commit` + `git push`
- 远程仓库：`git@github.com:liaorunnan/memory-agent.git`（私有）
- 提交信息用**中文**、具体说明改了什么，禁止 `update`、`fix` 这类无信息量的提交说明

### 7. 内容真实性红线
- **不编造**：不虚构测试结果、性能数据或用户案例
- 引用第三方数据/文档必须标注来源
- 测试未真实运行不得写「已通过」

### 8. 架构约束
- 三层记忆的职责不得混用：人物画像只存 PG（Redis 仅作会话工作副本）；阶段总结与完整对话只存 Milvus
- 修改 `MemoryManager` 公共方法、工具 schema、环境变量或数据表/集合结构时，必须同步更新 `docs/ARCHITECTURE.md`、`README.md` 与对应测试
- 新增存储/模型适配层时保持 `src/memory_agent/stores/base.py` 的 Protocol 契约，确保可用内存假实现跑单测

## 仓库地图

| 位置 | 内容 |
|------|------|
| `README.md` | 项目总览、架构、快速开始、工具说明 |
| `docs/ARCHITECTURE.md` | 数据模型、Redis Key、PG 表、Milvus 集合、时序与提示词详解 |
| `PITFALLS.md` | 踩坑与经验（现象 → 原因 → 解决 → 预防） |
| `RESOURCES.md` | 参考资料与延伸阅读 |
| `records/` | 每次工作的完整记录（`TEMPLATE.md` 为模板） |
| `src/memory_agent/` | 源码 |
| `tests/` | 单元测试与真实存储集成测试 |
| `deploy/init.sql` | PostgreSQL 初始化脚本 |
| `docker-compose.yml` | 本地开发依赖：PG / Redis / Milvus（含 etcd、MinIO） |

---
*规则由项目所有者制定，修改需经其确认。创建：2026-12-24。*
