"""Re-scoring of dev queries and the stepper (showcase.json) and explorer (explorer.json) data."""

import math
from collections.abc import Mapping

import pytest

from drbm25.bm25.searcher import SearchResult, TooManyClausesError
from drbm25.config import ScoringMode
from drbm25.data import Example
from drbm25.demo.showcase import (
    ScoredQuery,
    ScoreMismatchError,
    build_explorer_rows,
    check_against_record,
    collect_showcase,
    render_showcase,
    score_query,
    showcase_doc_ids,
)
from drbm25.eval.records import QueryRecord

REL = frozenset({"r1"})
FILLER = tuple(f"d{i}" for i in range(20))


class FakeSearcher:
    """Canned rankings per (query, mode); analysis is lowercase and split."""

    def __init__(self, rankings: Mapping[tuple[str, ScoringMode], tuple[str, ...]], *, overflow: str = "") -> None:
        self._rankings = rankings
        self._overflow = overflow
        self.depths: list[int] = []

    def analyze(self, text: str) -> list[str]:
        return text.lower().split()

    def search(self, query: str, *, mode: ScoringMode, k: int) -> SearchResult:
        self.depths.append(k)
        if query == self._overflow:
            raise TooManyClausesError("too many")
        ids = self._rankings.get((query, mode), ())[:k]
        terms = self.analyze(query)
        return SearchResult(ids, len(terms), len(set(terms)), tuple(float(len(ids) - i) for i in range(len(ids))))


def _scored(query: str, normal: tuple[str, ...], once: tuple[str, ...], *, qid: str = "dev-1") -> ScoredQuery:
    searcher = FakeSearcher({(query, "normal"): normal, (query, "count_once"): once})
    return score_query(searcher, qid, query, REL)


def _record(source: str, rewrite: str | None, *, normal: float, once: float, error: str | None = None) -> QueryRecord:
    terms = tuple(rewrite.lower().split()) if rewrite is not None and error is None else ()
    return QueryRecord("dev-1", source, "raw query", rewrite, error, terms, normal, once)


def _response(think: str, query: str) -> str:
    return f'{think}\n</think>\n<answer>\n{{"query": "{query}"}}\n</answer>'


def test_score_query_records_rank_and_ndcg_in_both_modes() -> None:
    scored = _scored("q", ("x", "r1"), ("r1", "x"))
    assert scored.ndcg("normal") == pytest.approx(1 / math.log2(3))
    assert scored.ndcg("count_once") == 1.0
    assert (scored.rank("normal"), scored.rank("count_once")) == (2, 1)
    assert scored.terms == ("q",)


def test_score_query_searches_to_depth_1000() -> None:
    searcher = FakeSearcher({})
    score_query(searcher, "dev-1", "q", REL)
    assert searcher.depths == [1000, 1000]


def test_score_query_rank_is_none_when_relevant_doc_is_not_retrieved() -> None:
    scored = _scored("q", ("x", "y"), ("x",))
    assert scored.rank("normal") is None
    assert scored.ndcg("normal") == 0.0


def test_score_query_relevant_doc_beyond_rank_10_scores_zero_but_keeps_rank() -> None:
    scored = _scored("q", (*FILLER[:11], "r1"), ("r1",))
    assert scored.ndcg("normal") == 0.0
    assert scored.rank("normal") == 12


def test_score_query_clause_overflow_gives_empty_ranking() -> None:
    scored = score_query(FakeSearcher({}, overflow="q"), "dev-1", "q", REL)
    assert scored.ranked_ids == {"normal": (), "count_once": ()}
    assert scored.ndcg("normal") == 0.0


def test_check_against_record_raises_on_ndcg_mismatch() -> None:
    scored = _scored("a b", ("x",), ("r1",))
    with pytest.raises(ScoreMismatchError, match=r"dev-1.*normal"):
        check_against_record(scored, _record("trained-normal", "a b", normal=1.0, once=1.0))


def test_check_against_record_raises_on_term_mismatch() -> None:
    scored = _scored("a b", ("r1",), ("r1",))
    record = QueryRecord("dev-1", "trained-normal", "raw query", "a b", None, ("a", "c"), 1.0, 1.0)
    with pytest.raises(ScoreMismatchError, match="terms"):
        check_against_record(scored, record)


def test_check_against_record_accepts_equal_scores() -> None:
    scored = _scored("a b", ("r1",), ("x", "r1"))
    check_against_record(scored, _record("trained-normal", "a b", normal=1.0, once=1 / math.log2(3)))


def test_explorer_row_has_teammate_layout() -> None:
    examples = [Example("dev-7", "raw query", REL)]
    original = {"dev-7": _scored("raw query", ("x", "x2", "r1"), ("r1",), qid="dev-7")}
    runs = {
        "normal": {
            "dev-7": (
                _record("trained-normal", "Raw Query", normal=1.0, once=1.0),
                _scored("Raw Query", ("r1",), ("r1",)),
            )
        },
        "count_once": {
            "dev-7": (
                _record("trained-count_once", "raw", normal=0.0, once=0.0),
                _scored("raw", (*FILLER[:11], "r1"), ()),
            )
        },
    }
    assert build_explorer_rows(examples, original, runs) == [
        [7, "raw query", 3, 0.5, "Raw Query", 1, 1.0, "raw", 12, 0.0]
    ]


def test_explorer_row_uses_none_rewrite_for_format_error() -> None:
    examples = [Example("dev-1", "raw query", REL)]
    original = {"dev-1": _scored("raw query", ("r1",), ("r1",))}
    broken = (_record("trained-normal", "no tags here", normal=0.0, once=0.0, error="tag_count"), None)
    runs = {"normal": {"dev-1": broken}, "count_once": {"dev-1": broken}}
    assert build_explorer_rows(examples, original, runs) == [[1, "raw query", 1, 1.0, None, None, 0.0, None, None, 0.0]]


def _showcase(
    traces: Mapping[str, str], rankings: Mapping[tuple[str, ScoringMode], tuple[str, ...]], rel: frozenset[str] = REL
):
    searcher = FakeSearcher(rankings)
    records = {
        "normal": {"dev-1": _record("trained-normal", "good one", normal=1.0, once=1.0)},
        "count_once": {"dev-1": _record("trained-count_once", "fine", normal=0.0, once=0.0)},
    }
    return collect_showcase(
        {"dev-1": traces},
        {"dev-1": Example("dev-1", "raw query", rel)},
        lambda qid, query, relevant: score_query(searcher, qid, query, relevant),
        records,
    )


TRACES = {
    "untrained": _response("long thought", "wide net"),
    "normal": _response("short thought", "good one"),
    "count_once": _response("the query is", "fine"),
}
RANKINGS: dict[tuple[str, ScoringMode], tuple[str, ...]] = {
    ("raw query", "normal"): ("x", "r1"),
    ("good one", "normal"): ("r1", "x"),
    ("good one", "count_once"): ("r1", "x"),
    ("fine", "normal"): ("x",),
}
PASSAGES = {"r1": "R" * 500, "r2": "second", "x": "X" * 300}


def test_showcase_renders_think_rewrite_and_retrieval_per_source() -> None:
    items = _showcase(TRACES, RANKINGS)
    out = render_showcase(items, PASSAGES, prompt_template="P {query}")
    assert out["prompt_template"] == "P {query}"
    (example,) = out["examples"]
    assert example["qid"] == "dev-1"
    assert example["relevant"] == [{"id": "r1", "text": "R" * 400}]
    normal = example["sources"]["normal"]
    assert normal["think"] == "short thought"
    assert normal["rewrite"] == "good one"
    assert normal["format_error"] is None
    assert normal["terms"] == ["good", "one"]
    assert (normal["ndcg_normal"], normal["rank_normal"], normal["rank_count_once"]) == (1.0, 1, 1)
    assert normal["top"] == [
        {"id": "r1", "score": 2.0, "rel": True, "text": "R" * 260},
        {"id": "x", "score": 1.0, "rel": False, "text": "X" * 260},
    ]
    assert example["sources"]["original"]["rewrite"] == "raw query"
    assert example["sources"]["original"]["rank_normal"] == 2


def test_showcase_reward_is_bonus_plus_ndcg_and_zero_on_a_miss() -> None:
    (example,) = render_showcase(_showcase(TRACES, RANKINGS), PASSAGES, prompt_template="")["examples"]
    assert example["sources"]["normal"]["reward"] == pytest.approx(1.1)
    assert example["sources"]["count_once"]["reward"] == 0.0


def test_showcase_drops_query_whose_trace_differs_from_record() -> None:
    traces = {**TRACES, "normal": _response("short thought", "another rewrite")}
    assert _showcase(traces, RANKINGS) == []


def test_showcase_drops_query_whose_trained_trace_has_a_format_error() -> None:
    traces = {**TRACES, "count_once": "no closing tags"}
    assert _showcase(traces, RANKINGS) == []


def test_showcase_keeps_untrained_format_error_with_reward_minus_two() -> None:
    traces = {**TRACES, "untrained": "thinking forever with no end"}
    (example,) = render_showcase(_showcase(traces, RANKINGS), PASSAGES, prompt_template="")["examples"]
    untrained = example["sources"]["untrained"]
    assert untrained["format_error"] == "tag_count"
    assert untrained["rewrite"] is None
    assert untrained["think"] == "thinking forever with no end"
    assert (untrained["top"], untrained["terms"], untrained["reward"]) == ([], [], -2.0)
    assert (untrained["ndcg_normal"], untrained["rank_normal"]) == (0.0, None)


def test_showcase_marks_every_relevant_hit() -> None:
    rankings = {**RANKINGS, ("good one", "normal"): ("r1", "x", "r2")}
    items = _showcase(TRACES, rankings, rel=frozenset({"r1", "r2"}))
    (example,) = render_showcase(items, PASSAGES, prompt_template="")["examples"]
    assert [hit["rel"] for hit in example["sources"]["normal"]["top"]] == [True, False, True]
    assert [p["id"] for p in example["relevant"]] == ["r1", "r2"]


def test_showcase_doc_ids_cover_relevant_and_top_ten() -> None:
    rankings = {**RANKINGS, ("good one", "normal"): ("r1", *FILLER)}
    ids = showcase_doc_ids(_showcase(TRACES, rankings))
    assert ids == {"r1", "x", *FILLER[:9]}
