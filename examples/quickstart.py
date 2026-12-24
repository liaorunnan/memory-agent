"""最小可运行示例（需要先 docker compose up -d 并在 .env 配置模型 / 向量化接口）。

用法：
    python examples/quickstart.py
"""

from __future__ import annotations

from memory_agent.bootstrap import build_agent
from memory_agent.config import Settings


def main() -> None:
    settings = Settings()
    agent = build_agent(settings)
    session = agent.start_session("demo-user")
    try:
        print("助手>", agent.chat(session, "你好，我叫小林，在上海做前端工程师，平时喜欢简洁的回答。"))
        print("助手>", agent.chat(session, "你还记得我在哪个城市、做什么工作吗？"))
    finally:
        result = agent.end_session(session)  # 结束前会等待后台记忆录入完成
        print("会话结束:", result.model_dump())
        agent.close()


if __name__ == "__main__":
    main()
