"""Downloads for the demo build: Hub provenance files, the sampled-rewrites dataset and W&B tables.

The only module of the demo build that uses the network. It relies on the logins already on the
machine (``hf auth login``, ``wandb login``) and reads no credential itself.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Final

import wandb
import wandb.errors
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from drbm25.obs.runs import STEP_METRIC

logger = logging.getLogger(__name__)

MODEL_REPOS: Final = {
    "normal": "objones25/drbm25-qwen2.5-3b-normal",
    "count_once": "objones25/drbm25-qwen2.5-3b-count_once",
}
REWRITES_REPO: Final = "objones25/drbm25-rewrites"
WANDB_PROJECT: Final = "drbm25"
SAMPLES_KEY: Final = "samples"
_HUB_TIMEOUT_S: Final = 30.0
_WANDB_TIMEOUT_S: Final = 60


class FetchError(RuntimeError):
    """A download failed; the message says which login or network step to check."""


def provenance_jsonl(run: str, cache: Path) -> Path:
    """The run's recorded test-set evaluation, from its model repo's ``provenance/`` folder."""
    repo = MODEL_REPOS[run]
    try:
        path = hf_hub_download(
            repo, f"provenance/trained-{run}.jsonl", local_dir=cache / "provenance" / run, etag_timeout=_HUB_TIMEOUT_S
        )
    except HfHubHTTPError as exc:
        raise FetchError(f"could not download the evaluation of {repo}; check `hf auth login`: {exc}") from exc
    return Path(path)


def rewrites_dir(cache: Path) -> Path:
    """Root of the sampled-rewrites database (``<root>/<source>/shard-*.parquet``)."""
    try:
        root = snapshot_download(
            REWRITES_REPO,
            repo_type="dataset",
            allow_patterns=["db/*/*.parquet"],
            local_dir=cache / "rewrites",
            etag_timeout=_HUB_TIMEOUT_S,
        )
    except HfHubHTTPError as exc:
        raise FetchError(f"could not download {REWRITES_REPO}; check `hf auth login`: {exc}") from exc
    return Path(root) / "db"


def validation_tables(run_id: str, cache: Path) -> dict[int, dict[str, Any]]:
    """The run's validation ``samples`` tables, keyed by 0-based training step.

    The number in a table's file name is W&B's internal step, so the training step comes from the
    history row that logged the table. The result is cached as one JSON file per run.
    """
    cached = cache / "wandb" / f"{run_id}_samples.json"
    if cached.is_file():
        return {int(step): table for step, table in json.loads(cached.read_text(encoding="utf-8")).items()}
    try:
        api = wandb.Api(timeout=_WANDB_TIMEOUT_S)
        run = api.run(f"{api.default_entity}/{WANDB_PROJECT}/{run_id}")
        tables: dict[int, dict[str, Any]] = {}
        for row in run.scan_history():
            ref = row.get(SAMPLES_KEY)
            if ref is None:
                continue
            # A chunk boundary can log a step twice; the later row wins.
            with run.file(ref["path"]).download(root=str(cached.parent / run_id), replace=True) as f:
                tables[int(row[STEP_METRIC])] = json.load(f)
    except (wandb.errors.CommError, wandb.errors.UsageError, wandb.errors.AuthenticationError) as exc:
        raise FetchError(f"could not read W&B run {run_id}; check `wandb login`: {exc}") from exc
    if not tables:
        raise FetchError(f"W&B run {run_id} has no {SAMPLES_KEY!r} tables")
    cached.write_text(json.dumps(tables), encoding="utf-8")
    logger.info("fetched %d validation tables of run %s", len(tables), run_id)
    return tables
