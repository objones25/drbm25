"""Side-by-side race data: each policy's most common sampled rewrite for a case-study query."""

import pytest

from drbm25.data import Example
from drbm25.demo.race import CASE_STUDIES, CaseStudy, build_race, doc_ids_needed, summarize_policy
from drbm25.eval.sample_db import SampleRow

REL = frozenset({"r1"})
PASSAGES = {"r1": "R" * 300, "r2": "second relevant", "x": "other", "y": "another"}


def _row(
    sample_index: int,
    rewrite: str | None,
    *,
    source: str = "trained-normal",
    qid: str = "dev-1",
    ndcg: float = 0.0,
    docs: tuple[str, ...] = ("x",),
    think: str = "",
    format_error: str | None = None,
    search_error: str | None = None,
) -> SampleRow:
    scores = tuple(float(len(docs) - i) for i in range(len(docs)))
    return SampleRow(
        source=source,
        qid=qid,
        query_index=0,
        sample_index=sample_index,
        query_text="raw query",
        response_text="response",
        think_text=think or f"think {sample_index}",
        rewrite=rewrite,
        format_error=format_error,
        terms=tuple(rewrite.lower().split()) if rewrite else (),
        n_response_tokens=10,
        hit_max_tokens=False,
        sum_logprob=-1.0,
        doc_ids_normal=docs,
        scores_normal=scores,
        doc_ids_count_once=docs,
        scores_count_once=scores,
        ndcg_normal=ndcg,
        ndcg_count_once=ndcg,
        search_error=search_error,
        model_id="m",
        model_revision="r",
        seed=0,
    )


def test_main_is_most_common_rewrite_with_count() -> None:
    rows = [_row(0, "b", ndcg=0.5), _row(1, "a", ndcg=1.0), _row(2, "a", ndcg=1.0), _row(3, "a", ndcg=1.0)]
    out = summarize_policy(rows, REL, PASSAGES)
    assert (out["main"]["rewrite"], out["main"]["count"], out["main"]["ndcg"]) == ("a", 3, 1.0)
    assert out["others"] == [{"rewrite": "b", "count": 1, "ndcg": 0.5}]
    assert (out["n_samples"], out["n_format_errors"]) == (4, 0)


def test_main_think_and_terms_come_from_lowest_sample_index() -> None:
    rows = [_row(5, "a b", think="later"), _row(2, "a b", think="earlier"), _row(9, "a b", think="last")]
    main = summarize_policy(rows, REL, PASSAGES)["main"]
    assert main["think"] == "earlier"
    assert main["terms"] == ["a", "b"]


def test_tie_breaks_toward_lowest_sample_index() -> None:
    rows = [_row(0, "b"), _row(1, "a"), _row(2, "a"), _row(3, "b")]
    out = summarize_policy(rows, REL, PASSAGES)
    assert out["main"]["rewrite"] == "b"
    assert [o["rewrite"] for o in out["others"]] == ["a"]


def test_others_sorted_by_count_and_capped_at_three() -> None:
    counts = {"main": 6, "o1": 5, "o2": 4, "o3": 3, "o4": 2}
    rows = [_row(i, name) for i, name in enumerate(n for n, c in counts.items() for _ in range(c))]
    out = summarize_policy(rows, REL, PASSAGES)
    assert [(o["rewrite"], o["count"]) for o in out["others"]] == [("o1", 5), ("o2", 4), ("o3", 3)]


def test_mean_ndcg_is_over_all_samples() -> None:
    rows = [_row(0, "a", ndcg=1.0), _row(1, "a", ndcg=1.0), _row(2, "b", ndcg=0.0), _row(3, "c", ndcg=0.5)]
    assert summarize_policy(rows, REL, PASSAGES)["mean_ndcg"] == pytest.approx(0.625)


def test_format_errors_counted_and_excluded_from_rewrites() -> None:
    rows = [_row(0, None, format_error="tag_count"), _row(1, "a", ndcg=1.0), _row(2, "a", ndcg=0.5)]
    out = summarize_policy(rows, REL, PASSAGES)
    assert (out["n_samples"], out["n_format_errors"]) == (3, 1)
    assert (out["main"]["rewrite"], out["main"]["count"]) == ("a", 2)
    assert out["mean_ndcg"] == pytest.approx(0.5)
    assert out["others"] == []


def test_all_format_errors_gives_no_main() -> None:
    rows = [_row(0, None, format_error="tag_count"), _row(1, None, format_error="bad_json")]
    out = summarize_policy(rows, REL, PASSAGES)
    assert out == {"n_samples": 2, "n_format_errors": 2, "mean_ndcg": 0.0, "main": None, "others": []}


def test_search_error_row_has_empty_top_and_zero_ndcg() -> None:
    rows = [_row(0, "a b c", docs=(), search_error="too_many_clauses:normal,count_once")]
    main = summarize_policy(rows, REL, PASSAGES)["main"]
    assert (main["top"], main["ndcg"]) == ([], 0.0)


def test_top_has_ten_hits_with_score_text_and_every_relevant_doc_marked() -> None:
    passages = {**PASSAGES, **{f"d{i}": f"doc {i}" for i in range(12)}}
    docs = ("r1", "x", "r2", *(f"d{i}" for i in range(12)))
    out = summarize_policy([_row(0, "a", docs=docs)], frozenset({"r1", "r2"}), passages)
    top = out["main"]["top"]
    assert len(top) == 10
    assert top[0] == {"id": "r1", "score": 15.0, "rel": True, "text": "R" * 260}
    assert [hit["rel"] for hit in top[:4]] == [True, False, True, False]


def test_first_sample_only_shows_sample_zero_as_one_sample() -> None:
    rows = [_row(1, "common"), _row(2, "common"), _row(0, "rare", think="sample zero")]
    out = summarize_policy(rows, REL, PASSAGES, first_sample_only=True)
    assert (out["main"]["rewrite"], out["main"]["count"], out["main"]["think"]) == ("rare", 1, "sample zero")
    assert out["others"] == []
    assert out["n_samples"] == 3


def _case_rows(qid: str = "dev-1") -> list[SampleRow]:
    return [
        _row(0, "raw query", source="original", qid=qid, ndcg=0.25, docs=("y",)),
        _row(0, "wide net", source="untrained", qid=qid),
        _row(0, "Good One", source="trained-normal", qid=qid, ndcg=1.0, docs=("r1", "x")),
        _row(0, "fine", source="trained-count_once", qid=qid),
    ]


CASE = CaseStudy(qid="dev-1", label="A label", caption="A caption.")
EXAMPLES = {"dev-1": Example("dev-1", "raw query", REL)}


def test_build_race_has_query_relevant_passages_and_three_policies() -> None:
    out = build_race([*_case_rows(), *_case_rows("dev-2")], EXAMPLES, [CASE], PASSAGES)
    (case,) = out["cases"]
    assert (case["qid"], case["label"], case["caption"], case["query"]) == (
        "dev-1",
        "A label",
        "A caption.",
        "raw query",
    )
    assert case["relevant"] == [{"id": "r1", "text": "R" * 300}]
    assert case["raw_ndcg"] == 0.25
    assert list(case["policies"]) == ["untrained", "normal", "count_once"]
    assert case["policies"]["normal"]["main"]["rewrite"] == "Good One"
    assert case["policies"]["untrained"]["main"]["count"] == 1


def test_build_race_raises_for_case_qid_missing_from_rows() -> None:
    with pytest.raises(KeyError, match="dev-1"):
        build_race(_case_rows("dev-2"), EXAMPLES, [CASE], PASSAGES)


def test_doc_ids_needed_covers_relevant_and_top_ten_of_case_rows_only() -> None:
    rows = [*_case_rows(), _row(0, "elsewhere", qid="dev-2", docs=("zzz",))]
    assert doc_ids_needed(rows, EXAMPLES, [CASE]) == {"r1", "x", "y"}


def test_case_studies_start_with_crust_and_mantle_and_have_unique_qids() -> None:
    assert CASE_STUDIES[0].qid == "dev-663"
    assert len({c.qid for c in CASE_STUDIES}) == len(CASE_STUDIES) == 4
