"""Build the JSON files the demo page reads: ``python -m drbm25.demo.build``.

``showcase.json`` and ``explorer.json`` come from re-scoring every dev query and recorded rewrite on
the local index (checked against the recorded evaluation), ``race.json`` from the sampled-rewrites
dataset, and ``timeline.json`` from the validation tables the two training runs logged to W&B.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from drbm25.data import COLLECTION_FILE, DEV_FILE, Example, load_examples
from drbm25.demo import fetch
from drbm25.demo.corpus import load_passages
from drbm25.demo.race import CASE_STUDIES, build_race, doc_ids_needed, read_sample_rows
from drbm25.demo.showcase import (
    TRAINED_RUNS,
    ScoredQuery,
    ScoreMismatchError,
    Searcher,
    build_explorer_rows,
    check_against_record,
    collect_showcase,
    render_showcase,
    score_query,
    showcase_doc_ids,
)
from drbm25.demo.timeline import build_timeline
from drbm25.eval.records import QueryRecord, read_records
from drbm25.obs.setup import configure

logger = logging.getLogger(__name__)

K1: Final = 0.9
B: Final = 0.4
WANDB_RUNS: Final = {"normal": "hunfj08k", "count_once": "yld3obpy"}
PARTS: Final = ("showcase", "race", "timeline")
EXIT_OK: Final = 0
EXIT_ERROR: Final = 1


def make_searcher(index_dir: Path) -> Searcher:
    from drbm25.bm25.searcher import Bm25Searcher  # importing pyserini starts the JVM

    return Bm25Searcher(index_dir, k1=K1, b=B, threads=1, timeout_s=30.0)


def _write_json(path: Path, document: Any) -> None:
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def _build_showcase(ns: argparse.Namespace, examples: Sequence[Example]) -> None:
    """Re-score every dev query and recorded rewrite, check them, then write both stepper and explorer files."""
    searcher = make_searcher(ns.index_dir)
    cache: dict[tuple[str, str], ScoredQuery] = {}

    def score(qid: str, query: str, relevant_ids: frozenset[str]) -> ScoredQuery:
        if (qid, query) not in cache:
            cache[qid, query] = score_query(searcher, qid, query, relevant_ids)
        return cache[qid, query]

    by_qid = {example.qid: example for example in examples}
    original = {example.qid: score(example.qid, example.query, example.relevant_ids) for example in examples}
    records: dict[str, dict[str, QueryRecord]] = {}
    runs: dict[str, dict[str, tuple[QueryRecord, ScoredQuery | None]]] = {}
    for run in TRAINED_RUNS:
        records[run] = {record.qid: record for record in read_records(fetch.provenance_jsonl(run, ns.cache))}
        if records[run].keys() != by_qid.keys():
            raise ScoreMismatchError(
                f"{run}: recorded evaluation covers {len(records[run])} queries, dev has {len(by_qid)}"
            )
        runs[run] = {}
        for qid, record in records[run].items():
            scored = None
            if record.format_error is None and record.rewrite_text is not None:
                scored = score(qid, record.rewrite_text, by_qid[qid].relevant_ids)
                check_against_record(scored, record)
            runs[run][qid] = (record, scored)

    def mean_ndcg(run: str) -> float:
        return sum(s.ndcg("normal") if s else 0.0 for _, s in runs[run].values()) / len(examples)

    logger.info(
        "queries=%d mismatches=0 nDCG@10 (standard BM25): original=%.4f trained-normal=%.4f trained-count_once=%.4f",
        len(examples),
        sum(s.ndcg("normal") for s in original.values()) / len(examples),
        mean_ndcg("normal"),
        mean_ndcg("count_once"),
    )

    rows = build_explorer_rows(examples, original, runs)
    traces = json.loads(ns.traces.read_text(encoding="utf-8"))
    items = collect_showcase(traces["traces"], by_qid, score, records)
    passages = load_passages(ns.data_dir / COLLECTION_FILE, showcase_doc_ids(items))
    showcase = render_showcase(items, passages, prompt_template=traces["prompt_template"])
    logger.info("stepper examples: %s", [item.example.qid for item in items])
    # One row per line, so a rebuild gives a readable diff.
    lines = ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    (ns.out / "explorer.json").write_text(f"[\n{lines}\n]\n", encoding="utf-8")
    _write_json(ns.out / "showcase.json", showcase)


def _build_race(ns: argparse.Namespace, examples: Sequence[Example]) -> None:
    by_qid = {example.qid: example for example in examples}
    rows = read_sample_rows(fetch.rewrites_dir(ns.cache), {case.qid for case in CASE_STUDIES})
    passages = load_passages(ns.data_dir / COLLECTION_FILE, doc_ids_needed(rows, by_qid, CASE_STUDIES))
    _write_json(ns.out / "race.json", build_race(rows, by_qid, CASE_STUDIES, passages))
    logger.info("race cases: %s", [case.qid for case in CASE_STUDIES])


def _build_timeline(ns: argparse.Namespace) -> None:
    per_run = json.loads(ns.training_json.read_text(encoding="utf-8"))["per_run"]
    tables = {run: fetch.validation_tables(run_id, ns.cache) for run, run_id in WANDB_RUNS.items()}
    val_points = {run: per_run[run]["val"]["points"] for run in WANDB_RUNS}
    timeline = build_timeline(tables, val_points)
    _write_json(ns.out / "timeline.json", timeline)
    logger.info("timeline: %d steps, %d queries", len(timeline["steps"]), len(timeline["queries"]))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m drbm25.demo.build", description="Build the demo page's data.")
    parser.add_argument("--index-dir", type=Path, required=True, help="the 800k-passage BM25 index")
    parser.add_argument("--data-dir", type=Path, required=True, help="directory holding raw_data/msmarco/...")
    parser.add_argument("--traces", type=Path, required=True, help="greedy traces (demo/traces.json)")
    parser.add_argument("--training-json", type=Path, required=True, help="report/data/training.json")
    parser.add_argument("--out", type=Path, required=True, help="output directory (demo/site)")
    parser.add_argument("--cache", type=Path, default=Path("demo/.cache"), help="download cache")
    parser.add_argument("--only", choices=PARTS, default=None, help="build one part")
    ns = parser.parse_args(argv)
    configure(level="INFO", fmt="json")
    ns.out.mkdir(parents=True, exist_ok=True)
    ns.cache.mkdir(parents=True, exist_ok=True)
    parts = PARTS if ns.only is None else (ns.only,)
    try:
        examples = load_examples(ns.data_dir / DEV_FILE)
        if "showcase" in parts:
            _build_showcase(ns, examples)
        if "race" in parts:
            _build_race(ns, examples)
        if "timeline" in parts:
            _build_timeline(ns)
    except (ScoreMismatchError, fetch.FetchError):
        logger.exception("demo build failed")
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
