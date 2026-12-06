"""Passage lookup, mojibake repair and first-relevant rank for the demo page."""

from pathlib import Path

import pytest

from drbm25.demo.corpus import first_relevant_rank, fix_mojibake, load_passages


def test_fix_mojibake_repairs_latin1_decoded_utf8() -> None:
    assert fix_mojibake("cafÃ©") == "café"


def test_fix_mojibake_repairs_cp1252_decoded_utf8() -> None:
    # A right single quote (E2 80 99) decoded as cp1252 becomes these three characters.
    assert fix_mojibake("thatâ€™s") == "that" + chr(0x2019) + "s"


def test_fix_mojibake_leaves_clean_text_unchanged() -> None:
    assert fix_mojibake("café 90°") == "café 90°"


def test_load_passages_returns_only_requested_ids(tmp_path: Path) -> None:
    tsv = tmp_path / "c.tsv"
    tsv.write_text("1\talpha\n2\tbeta\n3\tgamma\n", encoding="utf-8")
    assert load_passages(tsv, {"1", "3"}) == {"1": "alpha", "3": "gamma"}


def test_load_passages_repairs_mojibake(tmp_path: Path) -> None:
    tsv = tmp_path / "c.tsv"
    tsv.write_text("1\tcafÃ©\n", encoding="utf-8")
    assert load_passages(tsv, {"1"}) == {"1": "café"}


def test_load_passages_keeps_tabs_inside_the_passage(tmp_path: Path) -> None:
    tsv = tmp_path / "c.tsv"
    tsv.write_text("1\ta\tb\n", encoding="utf-8")
    assert load_passages(tsv, {"1"}) == {"1": "a\tb"}


def test_load_passages_raises_on_missing_id(tmp_path: Path) -> None:
    tsv = tmp_path / "c.tsv"
    tsv.write_text("1\talpha\n", encoding="utf-8")
    with pytest.raises(KeyError, match="9"):
        load_passages(tsv, {"1", "9"})


def test_first_relevant_rank_is_one_based() -> None:
    assert first_relevant_rank(["a", "b", "c"], frozenset({"c", "z"})) == 3


def test_first_relevant_rank_is_none_when_absent() -> None:
    assert first_relevant_rank(["a"], frozenset({"z"})) is None
