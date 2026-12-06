"""Build ``timeline.json``: the greedy validation rewrites both runs logged to W&B during training.

Each run logged a ``samples`` table at every validation: the same validation queries, the full
response, its analyzed terms and its reward under both BM25 modes. Nothing is searched or scored
here; rewards shown are the logged ``reward_normal`` (standard BM25), so both runs are on one scale.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from drbm25.reward import FormatError, parse_response, think_text

TABLE_COLUMNS: Final = ("query", "rewrite", "analyzed_terms", "reward_normal", "reward_count_once")
RUNS: Final = ("normal", "count_once")
_THINK_CLOSE: Final = "</think>"


def parse_table(table: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One entry per row of a W&B ``samples`` table; its ``rewrite`` column holds the full response."""
    if tuple(table["columns"]) != TABLE_COLUMNS:
        raise ValueError(f"unexpected table columns {table['columns']}, expected {list(TABLE_COLUMNS)}")
    entries = []
    for query, response, analyzed_terms, reward_normal, _reward_count_once in table["data"]:
        parsed = parse_response(response)
        think = think_text(response)
        entries.append(
            {
                "query": query,
                "think": think if think is not None else response.split(_THINK_CLOSE)[0].strip(),
                "rewrite": None if isinstance(parsed, FormatError) else parsed.query,
                "format_error": parsed.reason.value if isinstance(parsed, FormatError) else None,
                "terms": analyzed_terms.split(),
                "reward": float(reward_normal),
            }
        )
    return entries


def build_timeline(
    tables: Mapping[str, Mapping[int, Mapping[str, Any]]],
    val_points: Mapping[str, Sequence[Sequence[float]]],
) -> dict[str, Any]:
    """The ``timeline.json`` document.

    ``tables[run][step]`` is that run's table at 0-based training step ``step``; ``val_points[run]`` is its
    ``[step, validation nDCG@10]`` curve. Both runs must have the same steps and queries, and each curve
    the same steps as its tables, so the page can index everything by step position.
    """
    missing = [run for run in RUNS if run not in tables or run not in val_points]
    if missing:
        raise ValueError(f"missing runs: {missing}")
    steps = sorted(tables[RUNS[0]])
    queries: list[str] | None = None
    runs: dict[str, list[list[dict[str, Any]]]] = {}
    for run in RUNS:
        if sorted(tables[run]) != steps:
            raise ValueError(f"run {run} has steps {sorted(tables[run])}, expected {steps}")
        if [int(point[0]) for point in val_points[run]] != steps:
            raise ValueError(f"run {run}: validation curve steps differ from its table steps {steps}")
        runs[run] = []
        for step in steps:
            entries = parse_table(tables[run][step])
            step_queries = [entry.pop("query") for entry in entries]
            if queries is None:
                queries = step_queries
            elif step_queries != queries:
                raise ValueError(f"run {run} step {step}: queries {step_queries} differ from {queries}")
            runs[run].append(entries)
    return {
        "steps": steps,
        "queries": queries or [],
        "val": {run: [[int(step), float(ndcg)] for step, ndcg in val_points[run]] for run in RUNS},
        "runs": runs,
    }
