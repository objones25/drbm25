"""Re-score the dev queries and build the stepper (``showcase.json``) and explorer (``explorer.json``) data.

Scoring searches to depth 1000 so the page can show where the relevant passage ranks, not only
nDCG@10. The output shapes are the ones ``demo/site/index.html`` already reads.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, get_args

from drbm25.bm25.searcher import SearchResult, TooManyClausesError
from drbm25.config import ScoringMode
from drbm25.data import Example
from drbm25.demo.corpus import first_relevant_rank
from drbm25.eval.records import QueryRecord
from drbm25.reward import FormatError, ParsedRewrite, compute_reward, ndcg_at_k, parse_response, think_text

EVAL_K: Final = 10
SEARCH_DEPTH: Final = 1000
TOP_TEXT_CHARS: Final = 260
RELEVANT_TEXT_CHARS: Final = 400
MODEL_SOURCES: Final = ("untrained", "normal", "count_once")
TRAINED_RUNS: Final = ("normal", "count_once")
_MODES: Final[tuple[ScoringMode, ...]] = get_args(ScoringMode)
_NDCG_TOLERANCE: Final = 1e-6
_THINK_CLOSE: Final = "</think>"


class ScoreMismatchError(ValueError):
    """A re-scored query disagrees with its recorded evaluation."""


class Searcher(Protocol):
    """The part of ``Bm25Searcher`` the demo build uses (tests pass fakes)."""

    def search(self, query: str, *, mode: ScoringMode, k: int) -> SearchResult: ...

    def analyze(self, text: str) -> list[str]: ...


@dataclass(frozen=True)
class ScoredQuery:
    """One query string searched under both BM25 modes to depth ``SEARCH_DEPTH``."""

    qid: str
    query: str
    relevant_ids: frozenset[str]
    terms: tuple[str, ...]
    ranked_ids: Mapping[ScoringMode, tuple[str, ...]]
    scores_normal: tuple[float, ...]

    def ndcg(self, mode: ScoringMode) -> float:
        return ndcg_at_k(self.ranked_ids[mode], self.relevant_ids, EVAL_K)

    def rank(self, mode: ScoringMode) -> int | None:
        return first_relevant_rank(self.ranked_ids[mode], self.relevant_ids)


ScoreFn = Callable[[str, str, frozenset[str]], ScoredQuery]


def score_query(searcher: Searcher, qid: str, query: str, relevant_ids: frozenset[str]) -> ScoredQuery:
    """Search ``query`` in both modes. A clause overflow scores as an empty ranking, as in evaluation."""
    results: dict[ScoringMode, SearchResult] = {}
    for mode in _MODES:
        try:
            results[mode] = searcher.search(query, mode=mode, k=SEARCH_DEPTH)
        except TooManyClausesError:
            results[mode] = SearchResult((), 0, 0, ())
    return ScoredQuery(
        qid=qid,
        query=query,
        relevant_ids=relevant_ids,
        terms=tuple(searcher.analyze(query)),
        ranked_ids={mode: results[mode].doc_ids for mode in _MODES},
        scores_normal=results["normal"].scores,
    )


def check_against_record(scored: ScoredQuery, record: QueryRecord) -> None:
    """Raise unless the re-scored terms and nDCG@10 in both modes equal the recorded evaluation."""
    if scored.terms != record.terms:
        raise ScoreMismatchError(f"{record.qid} {record.source}: terms {scored.terms} != recorded {record.terms}")
    recorded: dict[ScoringMode, float] = {"normal": record.ndcg_normal, "count_once": record.ndcg_count_once}
    for mode in _MODES:
        if abs(scored.ndcg(mode) - recorded[mode]) > _NDCG_TOLERANCE:
            raise ScoreMismatchError(
                f"{record.qid} {record.source} {mode}: nDCG@{EVAL_K} {scored.ndcg(mode)} != recorded {recorded[mode]}"
            )


def build_explorer_rows(
    examples: Sequence[Example],
    original: Mapping[str, ScoredQuery],
    runs: Mapping[str, Mapping[str, tuple[QueryRecord, ScoredQuery | None]]],
) -> list[list[Any]]:
    """One row per dev query: number, query, then rank and nDCG@10 (standard BM25) for the query and each run.

    ``runs[run][qid]`` is the recorded rewrite and its re-scoring, which is None for a format error.
    """
    rows: list[list[Any]] = []
    for example in examples:
        raw = original[example.qid]
        row: list[Any] = [
            int(example.qid.split("-")[1]),
            example.query,
            raw.rank("normal"),
            round(raw.ndcg("normal"), 4),
        ]
        for run in TRAINED_RUNS:
            record, scored = runs[run][example.qid]
            if scored is None:
                row += [None, None, 0.0]
            else:
                row += [record.rewrite_text, scored.rank("normal"), round(scored.ndcg("normal"), 4)]
        rows.append(row)
    return rows


@dataclass(frozen=True)
class SourceResult:
    """One source's output for a query: the raw query (no response) or a model's full response."""

    response: str | None
    parsed: ParsedRewrite | FormatError
    scored: ScoredQuery | None  # None for a format error


@dataclass(frozen=True)
class ShowcaseItem:
    example: Example
    sources: Mapping[str, SourceResult]


def collect_showcase(
    traces: Mapping[str, Mapping[str, str]],
    examples: Mapping[str, Example],
    score: ScoreFn,
    records: Mapping[str, Mapping[str, QueryRecord]],
) -> list[ShowcaseItem]:
    """Score each traced query's original text and model rewrites.

    ``traces[qid][source]`` is a full greedy response. A query is left out when a trained model's
    trace has a format error or ends in a rewrite other than the recorded evaluation's (the traces
    were regenerated in fp16; evaluation ran in bf16).
    """
    items: list[ShowcaseItem] = []
    for qid, by_source in traces.items():
        example = examples[qid]
        sources = {"original": _source(example, None, ParsedRewrite(example.query), score)}
        for name in MODEL_SOURCES:
            parsed = parse_response(by_source[name])
            if name in TRAINED_RUNS and not _matches_record(parsed, records[name][qid]):
                break
            sources[name] = _source(example, by_source[name], parsed, score)
        else:
            items.append(ShowcaseItem(example, sources))
    return items


def _matches_record(parsed: ParsedRewrite | FormatError, record: QueryRecord) -> bool:
    return isinstance(parsed, ParsedRewrite) and record.format_error is None and parsed.query == record.rewrite_text


def _source(
    example: Example, response: str | None, parsed: ParsedRewrite | FormatError, score: ScoreFn
) -> SourceResult:
    scored = score(example.qid, parsed.query, example.relevant_ids) if isinstance(parsed, ParsedRewrite) else None
    return SourceResult(response, parsed, scored)


def showcase_doc_ids(items: Sequence[ShowcaseItem]) -> set[str]:
    """Every doc id whose text ``render_showcase`` needs: relevant passages and each source's top 10."""
    ids: set[str] = set()
    for item in items:
        ids |= item.example.relevant_ids
        for source in item.sources.values():
            if source.scored is not None:
                ids.update(source.scored.ranked_ids["normal"][:EVAL_K])
    return ids


def render_showcase(
    items: Sequence[ShowcaseItem], passages: Mapping[str, str], *, prompt_template: str
) -> dict[str, Any]:
    """The ``showcase.json`` document."""
    examples = [
        {
            "qid": item.example.qid,
            "query": item.example.query,
            "relevant": [
                {"id": doc_id, "text": passages[doc_id][:RELEVANT_TEXT_CHARS]}
                for doc_id in sorted(item.example.relevant_ids)
            ],
            "sources": {name: _render_source(source, passages) for name, source in item.sources.items()},
        }
        for item in items
    ]
    return {"prompt_template": prompt_template, "examples": examples}


def _render_source(source: SourceResult, passages: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if source.response is not None:
        reason = source.parsed.reason.value if isinstance(source.parsed, FormatError) else None
        out |= {"response": source.response, "think": _think(source.response), "format_error": reason}
    scored = source.scored
    if scored is None:
        out |= {"rewrite": None, "terms": [], "top": []}
        out |= {"ndcg_normal": 0.0, "ndcg_count_once": 0.0, "rank_normal": None, "rank_count_once": None}
        out["reward"] = compute_reward(source.parsed, None)
        return out
    relevant = scored.relevant_ids
    top = zip(scored.ranked_ids["normal"][:EVAL_K], scored.scores_normal, strict=False)
    out |= {
        "rewrite": scored.query,
        "terms": list(scored.terms),
        "top": [
            {"id": doc_id, "score": round(s, 2), "rel": doc_id in relevant, "text": passages[doc_id][:TOP_TEXT_CHARS]}
            for doc_id, s in top
        ],
        "reward": compute_reward(source.parsed, scored.ndcg("normal")),
    }
    for mode in _MODES:
        out[f"ndcg_{mode}"] = scored.ndcg(mode)
        out[f"rank_{mode}"] = scored.rank(mode)
    return out


def _think(response: str) -> str:
    """The reasoning before ``</think>``; for a response without exactly one, the text before the first (or all of it)."""
    text = think_text(response)
    return text if text is not None else response.split(_THINK_CLOSE)[0].strip()
