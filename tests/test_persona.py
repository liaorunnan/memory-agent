from __future__ import annotations

import pytest

from memory_agent.models import PERSONA_FIELD_LABELS, PERSONA_LIST_FIELDS, Persona


def test_apply_update_append_remove_replace_and_dedupe() -> None:
    original = Persona(
        summary="旧摘要",
        traits=["安静"],
        preferences=["中文"],
        background=[],
        goals=[],
        facts=[],
        notes=[],
    )

    updated = original.apply_update(
        summary=" 新摘要 ",
        replace={"background": ["后端工程师", "后端工程师", " 上海 "]},
        remove={"preferences": ["英文"]},
        append={"traits": ["安静", "细致", "  "], "preferences": ["中文", "喜欢表格"]},
    )

    assert updated.summary == "新摘要"
    assert updated.background == ["后端工程师", "上海"]
    assert updated.traits == ["安静", "细致"]
    assert updated.preferences == ["中文", "喜欢表格"]
    # 不修改原对象
    assert original.summary == "旧摘要"
    assert original.traits == ["安静"]
    assert original.preferences == ["中文"]


def test_apply_update_operation_order_replace_remove_append() -> None:
    updated = Persona(goals=["a", "b"]).apply_update(
        replace={"goals": ["x", "y"]},
        remove={"goals": ["y"]},
        append={"goals": ["z", "x"]},
    )
    assert updated.goals == ["x", "z"]


def test_apply_update_rejects_unknown_field_or_bad_operation() -> None:
    persona = Persona()
    with pytest.raises(ValueError, match="未知的人物画像字段"):
        persona.apply_update(append={"unknown": ["x"]})
    with pytest.raises(ValueError, match="必须是对象"):
        persona.apply_update(append=["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="必须是字符串列表"):
        persona.apply_update(append={"goals": 123})  # type: ignore[dict-item]


def test_persona_validator_coerces_string_and_cleans() -> None:
    persona = Persona(goals="  成为架构师  ", facts=["事实A", "事实A", " 事实B "])
    assert persona.goals == ["成为架构师"]
    assert persona.facts == ["事实A", "事实B"]


def test_render_markdown_contains_all_sections_and_items() -> None:
    empty_md = Persona().render_markdown()
    for field in PERSONA_LIST_FIELDS:
        assert f"### {PERSONA_FIELD_LABELS[field]}" in empty_md
    assert "（暂无摘要）" in empty_md
    assert empty_md.count("（暂无记录）") == len(PERSONA_LIST_FIELDS)

    persona = Persona(summary="资深后端", preferences=["喜欢表格"], goals=["学习强化学习"])
    md = persona.render_markdown()
    assert "### 画像摘要\n资深后端" in md
    assert "- 喜欢表格" in md
    assert "- 学习强化学习" in md
    assert "- （暂无记录）" in md
