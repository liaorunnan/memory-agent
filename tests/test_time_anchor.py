from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fakes import FakeLLM

from memory_agent.agent import MemoryAgent
from memory_agent.llm import LLMResponse
from memory_agent.models import DialogueTurn
from memory_agent.prompts import (
    RECOLLECTION_SUMMARY_SYSTEM_PROMPT,
    build_agent_system_prompt,
    build_recollection_summary_user_prompt,
)
from memory_agent.summarizer import LLMSummarizer
from memory_agent.time_utils import (
    format_now,
    format_timestamp,
    normalize_timezone_name,
)
from memory_agent.tools import MemoryToolbox

KNOWN_TS = int(datetime(2026, 12, 24, 1, 30, 15, tzinfo=timezone.utc).timestamp())
KNOWN_SHANGHAI = "2026-12-24 09:30:15 +08:00（周四）"
KNOWN_UTC = "2026-12-24 01:30:15 +00:00（周四）"


def test_time_utils_format_in_configured_timezone() -> None:
    assert format_timestamp(KNOWN_TS, "Asia/Shanghai") == KNOWN_SHANGHAI
    assert format_timestamp(KNOWN_TS, "UTC") == KNOWN_UTC
    assert format_timestamp(None) == "时间未知"
    assert normalize_timezone_name("") == "Asia/Shanghai"
    assert format_now("Asia/Shanghai", now=datetime(2026, 12, 24, 1, 30, 15, tzinfo=timezone.utc)) == KNOWN_SHANGHAI
    with pytest.raises(ValueError):
        normalize_timezone_name("Not/AZone")


def test_agent_system_prompt_contains_current_time_and_relative_date_rules() -> None:
    prompt = build_agent_system_prompt(
        "### 画像摘要\n测试用户",
        window=5,
        timezone_name="Asia/Shanghai",
        current_time=KNOWN_SHANGHAI,
    )
    assert "现在时间：2026-12-24 09:30:15 +08:00（周四）" in prompt
    assert "时区：Asia/Shanghai" in prompt
    assert "换算成绝对日期或日期范围（YYYY-MM-DD）" in prompt
    assert "不要只写「下周」「明天」" in prompt
    assert "created_at_text" in prompt


def test_recollection_summary_prompt_includes_turn_time_and_rewrite_rule() -> None:
    turns = [
        DialogueTurn(
            turn_index=1,
            user="我下周去打羽毛球",
            assistant="好的，我记下了。",
            created_at=KNOWN_TS,
        )
    ]
    prompt = build_recollection_summary_user_prompt(
        "上一轮总结：用户喜欢简洁回答",
        turns,
        timezone_name="Asia/Shanghai",
    )
    assert "### 第 1 轮（说话时间：2026-12-24 09:30:15 +08:00（周四））" in prompt
    assert "用户：我下周去打羽毛球" in prompt
    assert "上一轮总结：用户喜欢简洁回答" in prompt
    assert "说话时间" in RECOLLECTION_SUMMARY_SYSTEM_PROMPT
    assert "换算成绝对日期" in RECOLLECTION_SUMMARY_SYSTEM_PROMPT
    assert "2026-12-24 提到的下周（2026-12-28 至 2027-01-03）" in RECOLLECTION_SUMMARY_SYSTEM_PROMPT


def test_llm_summarizer_sends_turn_timestamps_and_rewrite_instruction() -> None:
    llm = FakeLLM([LLMResponse(content="2026-12-24 提到的下周计划去打羽毛球")])
    summarizer = LLMSummarizer(llm, timezone_name="Asia/Shanghai")
    result = summarizer.summarize(
        "上一轮总结",
        [
            DialogueTurn(
                turn_index=1,
                user="我下周去打羽毛球",
                assistant="好的，记下了。",
                created_at=KNOWN_TS,
            )
        ],
    )
    assert result == "2026-12-24 提到的下周计划去打羽毛球"
    assert len(llm.calls) == 1
    system_msg = llm.calls[0]["messages"][0]["content"]
    user_msg = llm.calls[0]["messages"][1]["content"]
    assert "绝对日期" in system_msg
    assert "说话时间：2026-12-24 09:30:15 +08:00（周四）" in user_msg


def test_agent_system_message_injects_runtime_current_time(stack: SimpleNamespace) -> None:
    llm = FakeLLM([LLMResponse(content="好的，记住了。")])
    agent = MemoryAgent(stack.manager, llm)
    session = agent.start_session("time_user")
    agent.chat(session, "我下周去打羽毛球")
    agent.wait_for_memory(session.session_id, timeout=5)

    system_prompt = llm.calls[0]["messages"][0]["content"]
    assert "## 当前时间" in system_prompt
    assert re.search(r"现在时间：\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \+08:00（周.）", system_prompt)
    assert "时区：Asia/Shanghai" in system_prompt
    # 每轮自动归档的完整对话仍保留原话，但记录时间已是可读时间
    archived = next(memory for memory in stack.vector.archives.values() if memory.role == "user")
    assert archived.content == "我下周去打羽毛球"


def test_tool_results_expose_readable_record_time(stack: SimpleNamespace) -> None:
    session = stack.manager.start_session("time_tool_user")
    stack.manager.append_archive(
        user_id="time_tool_user",
        session_id=session.session_id,
        turn_index=1,
        role="user",
        content="我下周去打羽毛球",
        created_at=KNOWN_TS,
    )
    stack.manager.save_recollection(
        user_id="time_tool_user",
        session_id=session.session_id,
        summary="用户计划 2026-12-28 至 2027-01-03 去打羽毛球",
        turn_start=1,
        turn_end=1,
        created_at=KNOWN_TS,
    )
    toolbox = MemoryToolbox(stack.manager, session.session_id, "time_tool_user")

    archive_result = json.loads(
        toolbox.dispatch("archive_search", json.dumps({"query": "羽毛球", "top_k": 2}, ensure_ascii=False))
    )
    assert archive_result["count"] >= 1
    assert "created_at_text" in archive_result["time_note"]
    archive_top = archive_result["results"][0]
    assert archive_top["content"] == "我下周去打羽毛球"
    assert archive_top["created_at"] == KNOWN_TS
    assert archive_top["created_at_text"] == KNOWN_SHANGHAI

    recollection_result = json.loads(
        toolbox.dispatch("recollection_search", json.dumps({"query": "羽毛球", "top_k": 2}, ensure_ascii=False))
    )
    assert recollection_result["count"] >= 1
    assert "created_at_text" in recollection_result["time_note"]
    rec_top = recollection_result["results"][0]
    assert rec_top["created_at_text"] == KNOWN_SHANGHAI

    saved = json.loads(
        toolbox.dispatch(
            "recollection_save",
            json.dumps({"summary": "2026-12-24 记录：下周计划打羽毛球"}, ensure_ascii=False),
        )
    )
    assert saved["created_at_text"].startswith("20")
    assert re.search(r"\+08:00（周.）$", saved["created_at_text"])
