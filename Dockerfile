# memory-agent Web 应用镜像：仅包含运行时依赖与源码（不含 .env / 测试 / 开发工具）
# 说明：不使用 `# syntax=docker/dockerfile:1` 前端指令，避免依赖外部 dockerfile 镜像拉取；
# 当前 Dockerfile 语法内置 BuildKit 即可解析（见 PITFALLS P-005）。
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 使用非 root 用户运行
RUN groupadd --system app && useradd --system --gid app --create-home app

# 先拷贝项目元数据与源码；.env 由 docker compose 运行时通过 env_file 注入，不进入镜像
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && python -c "from pathlib import Path; import memory_agent; assert (Path(memory_agent.__file__).parent / 'web' / 'index.html').is_file(), 'web assets missing'; print('memory-agent package OK')" \
    && chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["memory-agent-web", "--host", "0.0.0.0", "--port", "8000"]
