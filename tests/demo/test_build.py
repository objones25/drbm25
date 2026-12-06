"""The demo build command, with the index, the Hub and W&B replaced by small local inputs."""

import json
from pathlib import Path
from typing import Any

import pytest

import drbm25.demo.build as build_module
from drbm25.bm25.searcher import SearchResult
from drbm25.config import ScoringMode
from drbm25.data import COLLECTION_FILE, DEV_FILE
from drbm25.demo.build import main
from drbm25.demo.race import CaseStudy, read_sample_rows
from drbm25.eval.records import QueryRecord, write_records
from drbm25.eval.sample_db import SampleRow, write_shard

SOURCES = ("original", "untrained", "trained-normal", "trained-count_once")
GOOD_RESPONSE = 'short thought\n</think>\n<answer>\n{"query": "good rewrite"}\n</answer>'


class FakeSearcher:
    """Ranks the relevant doc first for any query containing "good", and misses otherwise."""

    def analyze(self, text: str) -> list[str]:
        return text.lower().split()

    def search(self, query: str, *, mode: ScoringMode, k: int) -> SearchResult:  # noqa: ARG002 (Searcher protocol)
        terms = self.analyze(query)
        ids = ("r1", "x") if "good" in terms else ("x",)
        return SearchResult(ids, len(terms), len(set(terms)), tuple(float(len(ids) - i) for i in range(len(ids))))


def _sample_row(source: str, qid: str, rewrite: str, docs: tuple[str, ...]) -> SampleRow:
    scores = tuple(float(len(docs) - i) for i in range(len(docs)))
    ndcg = 1.0 if docs[0] == "r1" else 0.0
    return SampleRow(
        source, qid, 0, 0, "raw", "response", "think", rewrite, None, tuple(rewrite.split()), 5, False, -1.0,
        docs, scores, docs, scores, ndcg, ndcg, None, "m", "rev", 0,
    )  # fmt: skip


def _table(tag: str) -> dict[str, Any]:
    columns = ["query", "rewrite", "analyzed_terms", "reward_normal", "reward_count_once"]
    return {"columns": columns, "data": [["val q", GOOD_RESPONSE.replace("short", tag), "good rewrit", 1.1, 1.1]]}


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    data = tmp_path / "data"
    (data / DEV_FILE).parent.mkdir(parents=True)
    (data / DEV_FILE).write_text(
        '{"question": "good query", "docs_id": ["r1"]}\n{"question": "bad query", "docs_id": ["r1"]}\n',
        encoding="utf-8",
    )
    (data / COLLECTION_FILE).write_text("r1\trelevant passage\nx\tother passage\n", encoding="utf-8")

    traces = tmp_path / "traces.json"
    by_model = {"untrained": "never closes", "normal": GOOD_RESPONSE, "count_once": GOOD_RESPONSE}
    traces.write_text(json.dumps({"prompt_template": "P {query}", "traces": {"dev-1": by_model}}), encoding="utf-8")

    training = tmp_path / "training.json"
    points = {"val": {"points": [[49, 0.35], [99, 0.36]]}}
    training.write_text(json.dumps({"per_run": {"normal": points, "count_once": points}}), encoding="utf-8")

    def provenance(run: str, _cache: Path) -> Path:
        source = f"trained-{run}"
        records = [
            QueryRecord("dev-1", source, "good query", "good rewrite", None, ("good", "rewrite"), 1.0, 1.0),
            QueryRecord("dev-2", source, "bad query", "no tags", "tag_count", (), 0.0, 0.0),
        ]
        path = tmp_path / f"{source}.jsonl"
        write_records(path, records, header={"source": source})
        return path

    def rewrites(_cache: Path) -> Path:
        root = tmp_path / "db"
        for source in SOURCES:
            write_shard(
                root / source / "shard-00000.parquet", [_sample_row(source, "dev-1", "good rewrite", ("r1", "x"))]
            )
            (root / source / "shard-00000.parquet._SUCCESS").unlink()  # the Hub copy has no markers
        return root

    monkeypatch.setattr(build_module, "make_searcher", lambda _index_dir: FakeSearcher())
    monkeypatch.setattr(build_module.fetch, "provenance_jsonl", provenance)
    monkeypatch.setattr(build_module.fetch, "rewrites_dir", rewrites)
    monkeypatch.setattr(
        build_module.fetch, "validation_tables", lambda _run_id, _cache: {99: _table("b"), 49: _table("a")}
    )
    monkeypatch.setattr(build_module, "CASE_STUDIES", (CaseStudy("dev-1", "Label", "Caption."),))
    return {"data": data, "traces": traces, "training": training, "out": tmp_path / "site", "index": tmp_path}


def _argv(inputs: dict[str, Path], *extra: str) -> list[str]:
    return [
        "--index-dir", str(inputs["index"]), "--data-dir", str(inputs["data"]), "--traces", str(inputs["traces"]),
        "--training-json", str(inputs["training"]), "--out", str(inputs["out"]), "--cache", str(inputs["out"] / "c"),
        *extra,
    ]  # fmt: skip


def _load(inputs: dict[str, Path], name: str) -> Any:
    return json.loads((inputs["out"] / name).read_text(encoding="utf-8"))


def test_build_writes_four_json_files(inputs: dict[str, Path]) -> None:
    assert main(_argv(inputs)) == 0
    assert _load(inputs, "explorer.json") == [
        [1, "good query", 1, 1.0, "good rewrite", 1, 1.0, "good rewrite", 1, 1.0],
        [2, "bad query", None, 0.0, None, None, 0.0, None, None, 0.0],
    ]
    showcase = _load(inputs, "showcase.json")
    assert showcase["prompt_template"] == "P {query}"
    assert [e["qid"] for e in showcase["examples"]] == ["dev-1"]
    assert showcase["examples"][0]["sources"]["normal"]["top"][0]["text"] == "relevant passage"
    race = _load(inputs, "race.json")
    assert [c["qid"] for c in race["cases"]] == ["dev-1"]
    assert race["cases"][0]["policies"]["count_once"]["main"]["rewrite"] == "good rewrite"
    timeline = _load(inputs, "timeline.json")
    assert timeline["steps"] == [49, 99]
    assert timeline["runs"]["normal"][0][0]["think"] == "a thought"


def test_explorer_json_has_one_row_per_line(inputs: dict[str, Path]) -> None:
    main(_argv(inputs))
    lines = (inputs["out"] / "explorer.json").read_text(encoding="utf-8").splitlines()
    assert (lines[0], lines[-1], len(lines)) == ("[", "]", 4)


def test_build_only_timeline_writes_one_file(inputs: dict[str, Path]) -> None:
    assert main(_argv(inputs, "--only", "timeline")) == 0
    assert sorted(p.name for p in inputs["out"].glob("*.json")) == ["timeline.json"]


def test_build_exits_nonzero_on_score_mismatch(inputs: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    class MissingSearcher(FakeSearcher):
        def search(self, query: str, *, mode: ScoringMode, k: int) -> SearchResult:  # noqa: ARG002 (Searcher protocol)
            return SearchResult(("x",), 1, 1, (1.0,))

    monkeypatch.setattr(build_module, "make_searcher", lambda _index_dir: MissingSearcher())
    assert main(_argv(inputs, "--only", "showcase")) == 1
    assert not (inputs["out"] / "explorer.json").exists()


def test_build_requires_index_dir(inputs: dict[str, Path]) -> None:
    argv = _argv(inputs)[2:]
    with pytest.raises(SystemExit):
        main(argv)


def test_read_sample_rows_filters_by_qid_and_ignores_missing_markers(tmp_path: Path) -> None:
    rows = [_sample_row("untrained", "dev-1", "a", ("x",)), _sample_row("untrained", "dev-2", "b", ("x",))]
    write_shard(tmp_path / "untrained" / "shard-00000.parquet", rows)
    (tmp_path / "untrained" / "shard-00000.parquet._SUCCESS").unlink()
    assert read_sample_rows(tmp_path, {"dev-2"}) == [rows[1]]


def test_read_sample_rows_raises_when_no_shards(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_sample_rows(tmp_path, {"dev-1"})
