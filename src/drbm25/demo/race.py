"""Build ``race.json``: for each case-study query, each policy's most common sampled rewrite, side by side.

The rows are samples at temperature 0.6 (32 per query per policy), not the greedy evaluation rewrites.
Ranking, scores and nDCG@10 shown are under standard BM25.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pyarrow.parquet as pq

from drbm25.data import Example
from drbm25.eval.records import SOURCE_ORIGINAL, SOURCE_TRAINED_COUNT_ONCE, SOURCE_TRAINED_NORMAL, SOURCE_UNTRAINED
from drbm25.eval.sample_db import SCHEMA, SampleRow

TOP_K: Final = 10
TOP_TEXT_CHARS: Final = 260
OTHERS_MAX: Final = 3
# Page key -> dataset source, in column order.
POLICY_SOURCES: Final = {
    "untrained": SOURCE_UNTRAINED,
    "normal": SOURCE_TRAINED_NORMAL,
    "count_once": SOURCE_TRAINED_COUNT_ONCE,
}


@dataclass(frozen=True)
class CaseStudy:
    qid: str
    label: str
    caption: str


CASE_STUDIES: Final[tuple[CaseStudy, ...]] = (
    CaseStudy(
        "dev-663",
        "'How far' to 'distance'",
        "The standard-BM25 model rewrites 'how far' as 'distance between' in 31 of 32 samples. "
        "The count-once model keeps 'far' in 10 of 32, and those miss.",
    ),
    CaseStudy(
        "dev-165",
        "Answers the question",
        "The standard-BM25 model writes the answer, 'karyotype', into the query in 5 of 32 samples.",
    ),
    CaseStudy(
        "dev-1571",
        "Both lose",
        "Both change 'fibre' to 'fiber' and the relevant passage leaves the top 10.",
    ),
    CaseStudy(
        "dev-638",
        "'How many' to 'number'",
        "The standard-BM25 model's most common rewrite (9 of 32 samples) keeps 'how many'. "
        "The count-once model writes 'number of' in 30 of 32.",
    ),
)


_LIST_FIELDS: Final = tuple(field.name for field in SCHEMA if str(field.type).startswith("list"))


def read_sample_rows(root: Path, qids: Collection[str]) -> list[SampleRow]:
    """Rows of the given queries from every ``<root>/<source>/shard-*.parquet``.

    ``sample_db.read_db`` skips shards without a success marker; the Hub copy of the database has
    none, and only a few of its 458,700 rows are needed here, so the shards are filtered on read.
    """
    paths = sorted(root.glob("*/shard-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no shard-*.parquet files under {root}")
    rows: list[SampleRow] = []
    for path in paths:
        table = pq.read_table(path, schema=SCHEMA, filters=[("qid", "in", sorted(qids))])
        for record in table.to_pylist():
            values: dict[str, Any] = {k: tuple(v) if k in _LIST_FIELDS else v for k, v in record.items()}
            rows.append(SampleRow(**values))
    return rows


def summarize_policy(
    rows: Sequence[SampleRow],
    relevant_ids: frozenset[str],
    passages: Mapping[str, str],
    *,
    first_sample_only: bool = False,
) -> dict[str, Any]:
    """One policy's samples for one query: the most common rewrite in full, and up to 3 others with counts.

    With ``first_sample_only`` (the untrained model, whose samples are nearly all distinct) the rewrite
    shown is sample 0, with a count of 1 and no others.
    """
    if not rows:
        raise ValueError("no sample rows for this policy and query")
    ordered = sorted(rows, key=lambda r: r.sample_index)
    valid = [r for r in ordered if r.format_error is None and r.rewrite is not None]
    out: dict[str, Any] = {
        "n_samples": len(ordered),
        "n_format_errors": len(ordered) - len(valid),
        "mean_ndcg": sum(r.ndcg_normal for r in ordered) / len(ordered),
        "main": None,
        "others": [],
    }
    if first_sample_only:
        valid = valid[:1] if valid and valid[0].sample_index == ordered[0].sample_index else []
    if not valid:
        return out
    counts = Counter(r.rewrite for r in valid)
    first = {r.rewrite: r for r in reversed(valid)}  # rewrite -> its lowest-sample-index row
    # Most common first; ties go to the rewrite that appeared at the lowest sample index.
    ranked = sorted(counts, key=lambda rewrite: (-counts[rewrite], first[rewrite].sample_index))
    main = first[ranked[0]]
    out["main"] = {
        "rewrite": main.rewrite,
        "count": counts[ranked[0]],
        "think": main.think_text or "",
        "terms": list(main.terms),
        "ndcg": main.ndcg_normal,
        "top": [
            {
                "id": doc_id,
                "score": round(score, 2),
                "rel": doc_id in relevant_ids,
                "text": passages[doc_id][:TOP_TEXT_CHARS],
            }
            for doc_id, score in list(zip(main.doc_ids_normal, main.scores_normal, strict=True))[:TOP_K]
        ],
    }
    out["others"] = [
        {"rewrite": rewrite, "count": counts[rewrite], "ndcg": first[rewrite].ndcg_normal}
        for rewrite in ranked[1 : 1 + OTHERS_MAX]
    ]
    return out


def _rows_by_case(rows: Iterable[SampleRow], cases: Sequence[CaseStudy]) -> dict[tuple[str, str], list[SampleRow]]:
    qids = {case.qid for case in cases}
    grouped: dict[tuple[str, str], list[SampleRow]] = {}
    for row in rows:
        if row.qid in qids:
            grouped.setdefault((row.qid, row.source), []).append(row)
    return grouped


def doc_ids_needed(rows: Iterable[SampleRow], examples: Mapping[str, Example], cases: Sequence[CaseStudy]) -> set[str]:
    """Doc ids whose text ``build_race`` may show: the cases' relevant passages and their rows' top 10."""
    ids: set[str] = set()
    for case in cases:
        ids |= examples[case.qid].relevant_ids
    for case_rows in _rows_by_case(rows, cases).values():
        for row in case_rows:
            ids.update(row.doc_ids_normal[:TOP_K])
    return ids


def build_race(
    rows: Iterable[SampleRow],
    examples: Mapping[str, Example],
    cases: Sequence[CaseStudy],
    passages: Mapping[str, str],
) -> dict[str, Any]:
    """The ``race.json`` document: one entry per case study, in the order given."""
    grouped = _rows_by_case(rows, cases)
    out = []
    for case in cases:
        example = examples[case.qid]
        for source in (SOURCE_ORIGINAL, *POLICY_SOURCES.values()):
            if (case.qid, source) not in grouped:
                raise KeyError(f"no {source} rows for case study {case.qid}")
        out.append(
            {
                "qid": case.qid,
                "label": case.label,
                "caption": case.caption,
                "query": example.query,
                "relevant": [{"id": doc_id, "text": passages[doc_id]} for doc_id in sorted(example.relevant_ids)],
                "raw_ndcg": grouped[case.qid, SOURCE_ORIGINAL][0].ndcg_normal,
                "policies": {
                    key: summarize_policy(
                        grouped[case.qid, source],
                        example.relevant_ids,
                        passages,
                        first_sample_only=key == "untrained",
                    )
                    for key, source in POLICY_SOURCES.items()
                },
            }
        )
    return {"cases": out}
