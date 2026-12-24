from __future__ import annotations

import argparse
import logging
import sys

from .agent import MemoryAgent
from .bootstrap import build_agent
from .config import Settings


def _configure_stdio() -> None:
    """尽量把控制台切到 UTF-8，避免 Windows GBK 控制台输出中文/符号报错。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memory-agent",
        description="三层记忆智能体命令行对话：核心记忆（PG+Redis）/ 回溯记忆 / 归档记忆（Milvus）",
    )
    parser.add_argument("--user-id", default="default", help="用户 ID（默认 default）")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = build_parser().parse_args(argv)
    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    try:
        agent: MemoryAgent = build_agent(settings)
    except Exception as exc:
        print(f"[启动失败] {exc}", file=sys.stderr)
        return 1

    session = None
    exit_code = 0
    try:
        session = agent.start_session(args.user_id)
        print(
            f"MemoryAgent 已就绪（user_id={args.user_id}, session_id={session.session_id}）。"
            "输入 /help 查看命令，/exit 结束会话。"
        )
        while True:
            try:
                line = input("\n你> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/exit", "/quit"):
                break
            if line == "/help":
                print("/persona  查看当前人物画像（Redis 工作副本）")
                print("/exit     结束会话：回写核心记忆到 PG，并清理 Redis 工作区")
                continue
            if line == "/persona":
                print(agent.manager.get_session_persona(session.session_id).render_markdown())
                continue
            try:
                reply = agent.chat(session, line)
                print(f"\n助手> {reply}")
            except Exception as exc:
                print(f"[本轮失败] {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\n收到中断，正在结束会话…")
    except Exception as exc:
        print(f"[会话异常] {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if session is not None:
            try:
                result = agent.end_session(session)
                print(
                    f"\n[会话结束] 共 {result.turns} 轮；核心记忆回写 PG："
                    f"{'是（version=' + str(result.core_version) + '）' if result.persona_flushed else '无变更'}；"
                    f"收尾回溯记忆：{result.final_recollection_id or '无'}"
                )
            except Exception as exc:
                print(f"[结束会话失败] {exc}", file=sys.stderr)
                exit_code = 1
        agent.manager.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
