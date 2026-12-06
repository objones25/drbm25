"""Training timeline data: the W&B validation sample tables of both runs, aligned by training step."""

from typing import Any

import pytest

from drbm25.demo.timeline import build_timeline, parse_table

COLUMNS = ["query", "rewrite", "analyzed_terms", "reward_normal", "reward_count_once"]
GOOD = 'key terms are x and y\n</think>\n<answer>\n{"query": "x AND y"}\n</answer>'


def _table(*rows: list[Any]) -> dict[str, Any]:
    return {"columns": COLUMNS, "data": [list(r) for r in rows]}


def _step_table(tag: str, queries: tuple[str, ...] = ("q1", "q2")) -> dict[str, Any]:
    return _table(*([q, GOOD.replace("x", tag), f"{tag} y", 1.1, 0.6] for q in queries))


def test_parse_table_extracts_think_rewrite_terms_and_standard_reward() -> None:
    (entry,) = parse_table(_table(["q1", GOOD, "x y", 1.1, 0.6]))
    assert entry == {
        "query": "q1",
        "think": "key terms are x and y",
        "rewrite": "x AND y",
        "format_error": None,
        "terms": ["x", "y"],
        "reward": 1.1,
    }


def test_parse_table_format_error_keeps_text_and_null_rewrite() -> None:
    (entry,) = parse_table(_table(["q1", "still thinking\n</think>\n<answer>\nno closing tag", "", -2.0, -2.0]))
    assert entry["rewrite"] is None
    assert entry["format_error"] == "tag_count"
    assert entry["reward"] == -2.0
    assert entry["think"] == "still thinking"
    assert entry["terms"] == []


def test_parse_table_response_without_think_close_keeps_whole_text_as_think() -> None:
    (entry,) = parse_table(_table(["q1", "  never closes  ", "", -2.0, -2.0]))
    assert entry["think"] == "never closes"


def test_parse_table_rejects_unexpected_columns() -> None:
    with pytest.raises(ValueError, match="columns"):
        parse_table({"columns": ["query", "rewrite"], "data": []})


def test_build_timeline_orders_steps_and_aligns_runs() -> None:
    tables = {
        "normal": {99: _step_table("b"), 49: _step_table("a")},
        "count_once": {49: _step_table("c"), 99: _step_table("d")},
    }
    val = {"normal": [[49, 0.35], [99, 0.36]], "count_once": [[49, 0.34], [99, 0.37]]}
    out = build_timeline(tables, val)
    assert out["steps"] == [49, 99]
    assert out["queries"] == ["q1", "q2"]
    assert out["val"] == val
    assert out["runs"]["normal"][0][0]["rewrite"] == "a AND y"
    assert out["runs"]["normal"][1][1]["rewrite"] == "b AND y"
    assert out["runs"]["count_once"][1][0]["rewrite"] == "d AND y"
    assert "query" not in out["runs"]["normal"][0][0]


def test_build_timeline_raises_when_runs_have_different_steps() -> None:
    tables = {"normal": {49: _step_table("a")}, "count_once": {99: _step_table("c")}}
    val = {"normal": [[49, 0.35]], "count_once": [[99, 0.34]]}
    with pytest.raises(ValueError, match="steps"):
        build_timeline(tables, val)


def test_build_timeline_raises_when_queries_change_between_steps() -> None:
    tables = {
        "normal": {49: _step_table("a"), 99: _step_table("b", ("q1", "other"))},
        "count_once": {49: _step_table("c"), 99: _step_table("d")},
    }
    val = {"normal": [[49, 0.35], [99, 0.36]], "count_once": [[49, 0.34], [99, 0.37]]}
    with pytest.raises(ValueError, match="queries"):
        build_timeline(tables, val)


def test_build_timeline_raises_when_val_points_do_not_match_steps() -> None:
    tables = {"normal": {49: _step_table("a")}, "count_once": {49: _step_table("c")}}
    val = {"normal": [[49, 0.35], [99, 0.36]], "count_once": [[49, 0.34]]}
    with pytest.raises(ValueError, match="validation"):
        build_timeline(tables, val)


def test_build_timeline_requires_both_runs() -> None:
    with pytest.raises(ValueError, match="count_once"):
        build_timeline({"normal": {49: _step_table("a")}}, {"normal": [[49, 0.35]]})
