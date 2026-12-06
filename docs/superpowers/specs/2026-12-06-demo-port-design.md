# Demo port: design

Date: 2026-12-06. Branch: `feat/demo` (from `docs/design-spec`).

## Intent

A teammate (hcz) built a presentation page for the two PPO checkpoints and committed it to the wrong
repository: `CS-291A/DeepRetrieval`, branch `draft/dedup-query-terms`, commit `5eac3825`, directory `demo/`.
We want that page in this repository, built by this repository's code, plus new views for demonstration day.

The purpose is something to show the class that cannot fail on the day. Nothing may run live: no model, no
index, no network. The main deliverable for the talk is a recorded video of a side-by-side comparison of the
normal and count-once policies on the same query, with their `<think>` reasoning.

## Goals

1. `demo/` exists here, starts from the teammate's page, and keeps their sections: rollout stepper, reward
   explanation, loophole, results, explorer of all 2,305 test queries.
2. The page's data is built by code that imports `drbm25` instead of re-implementing it.
3. Three new views (below): race, training timeline, case studies.
4. An autoplay mode, and a video recorded from it.

## Non-goals

- Live inference or live search.
- Porting the other commit on that branch (`52900a28`, `dedup_query_terms` in the upstream verl code). This
  repository already has it as the `count_once` reward mode.
- Changing any number in `report/REPORT.md`, or any training, eval or analysis code.
- Regenerating model output on a GPU.

## Anti-goals

- Text on the page that a model did not produce in a recorded run, or a number that disagrees with
  `report/REPORT.md` or the models' `provenance/report.md`.
- A page that needs the network or a server-side process beyond `python3 -m http.server`.
- Labelling sampled output (temperature 0.6) as greedy, or the reverse.

## What the teammate's demo does today

`demo/site/index.html` (one file, plain JS, no build step) fetches `showcase.json` and `explorer.json`.

- `scripts/score_all.py`: rebuilds scores for every dev query (original and both recorded rewrites) under both
  BM25 modes with search depth 1000, records first-relevant rank and nDCG@10, and checks nDCG against the
  provenance jsonl (0 mismatches reported). Writes `data/scored.json`.
- `scripts/generate_traces.py`: greedy full responses for 16 chosen dev queries from the untrained and two
  trained models (HF transformers, fp16). Writes `data/traces.json`.
- `scripts/build_demo_data.py`: joins the two, keeps a trained trace only when its rewrite equals the recorded
  eval rewrite (15 of 16 queries survive), adds top-10 passage text, writes the two site JSON files.

Problems for a port: paths are hardcoded to `/home/lab_admin/...`; `parse_response`, nDCG, the reward and both
search modes are copied from `drbm25`; `demo/data/` holds 3.5 MB copied from the Hub `provenance/` folders;
and this repository's `.gitignore` ignores every directory named `data/`.

## Approaches

- **A. Extend the teammate's page (chosen by Owen).** Keep `index.html` and its sections, rebuild the data with
  `drbm25`, add the new views to the same page. Closest port; the explorer stays available for questions.
- **B. A new page only for the video.** Less code, but discards most of the teammate's work.
- **C. Render the video from Python with no page.** No interactive fallback. Dropped.

For the data behind the new views, two options. Owen answered the page question but not this one, so this is
my call: **recorded text only**. The alternative is the teammate's GPU regeneration route, which gives greedy
text for any query but needs a GPU and a workaround for loading the published safetensors.

## Data sources

All exist already. None needs a GPU.

| View | Source | Sampling | Notes |
|---|---|---|---|
| Stepper (existing) | teammate's `traces.json`, committed as-is | greedy, fp16 | 16 dev queries, 3 models. Kept verbatim as a build input. |
| Explorer, results (existing) | each model repo's `provenance/trained-<mode>.jsonl` on the Hub | greedy (the eval) | Downloaded at build time, not committed. |
| Race, case studies (new) | `objones25/drbm25-rewrites` (Hub dataset, parquet) | temperature 0.6, 32 samples per query per policy | Has `think_text`, `rewrite`, `terms`, `doc_ids_*`, `ndcg_*`. |
| Timeline (new) | W&B `samples` tables of runs `hunfj08k` (normal) and `yld3obpy` (count_once), project `drbm25` | greedy | 36 tables per run (every 50 steps, last at 1751), the same 8 validation queries in each, full response text in the `rewrite` column. Verified by downloading one. No step-0 row. |
| Timeline curves | `report/data/training.json` | n/a | Already committed. |
| Passage text | local index `indexes/msmarco_800k` (or `collection_800k.tsv`) | n/a | Teammate's mojibake fix (`fix_text`) is kept. |

For the race view, each policy's column shows its most common rewrite among the 32 samples, labelled "k of 32",
with the `think_text` of the lowest `sample_index` that produced that rewrite. Under it, the column lists the
policy's other distinct rewrites (up to 3 more) with their counts and nDCG@10, as the report's examples table
does. Several case studies are about a minority rewrite (count-once keeps "far" in 10 of 32; normal's
"karyotype" rewrite is 5 of 32), so the list is what makes those captions checkable on screen. The untrained
column, when shown, uses `sample_index` 0 and is labelled "one sample".

## The new views

All three go in `index.html`, above the existing stepper, in the page's existing visual style.

**Race.** Two columns, normal and count-once, one query above them.

```
 query: how far are the crust and mantle          relevant passage: 1234567 "The crust..."
 ┌ PPO normal ───────────────────┐  ┌ PPO count_once ────────────────┐
 │ <think> The user query can be │  │ <think> The query is looking   │
 │ broken down into key terms▌   │  │ for the distance▌              │
 │ rewrite: distance between ... │  │ rewrite: distance are the ...  │
 │ 31 of 32 samples              │  │ 18 of 32 samples               │
 │ terms: [distanc][crust][mantl]│  │ terms: [distanc][crust][mantl] │
 │ top 10: 1 ▇ relevant  2 ...   │  │ top 10: 1 ▇ relevant  2 ...    │
 │ nDCG@10 1.00                  │  │ nDCG@10 1.00                   │
 └───────────────────────────────┘  └────────────────────────────────┘
```

Both columns start together and type at the same characters per second, so the shorter reasoning finishes
first. Then each column reveals its rewrite, analyzed terms, top 10 with the relevant passage marked, and
nDCG@10. A toggle adds the untrained model as a third column.

**Case studies.** A row of chips that load a query into the race view, each with a one-line caption. Starting
set, from the report: karyotype (normal writes the answer into the query), fibre to fiber (both lose the
passage), crust and mantle (count-once keeps "far" in 10 of 32), carp chromosomes ("how many" against
"number"). The builder may add or swap cases found in the data, with captions that state only what the data
shows.

**Training timeline.** One validation query (chips pick among the 8). A step slider from 50 to 1751 sits over
the two runs' validation nDCG curves. Two columns show each run's reasoning and rewrite at that step, with its
reward. Scrubbing or pressing play steps through the 36 checkpoints.

The W&B tables have five columns: `query`, `rewrite` (the full response), `analyzed_terms`, `reward_normal`,
`reward_count_once`. The build parses the response with `drbm25.reward` and does no search or scoring for this
view. The validation queries are 500 training queries (`data.split_seed` 1234), so they are not in the dev
set and have no qid on the page. Both columns show `reward_normal` (0.1 + nDCG@10 under standard BM25, 0 on a
miss, -2 on a format error), so the two runs are on one scale. The curves are `per_run.<mode>.val.points` in
`report/data/training.json` (36 points per run).

**Autoplay.** `?autoplay=1` plays the case studies in the race view in order, then the timeline for one query,
with fixed timings and no input. This is what the video records.

## Code layout

- `demo/site/`: `index.html` and the built JSON files. Committed, so the page serves from a fresh clone.
- `demo/traces.json`: the teammate's greedy traces, moved out of `demo/data/` because `data/` is ignored.
- `demo/README.md`: updated for this repository (commands, sources, what is sampled against greedy).
- `src/drbm25/demo/`: the build code, replacing `score_all.py` and `build_demo_data.py`. It uses
  `drbm25.reward` (`parse_response`, `think_text`, `ndcg_at_k`, `compute_reward`), `drbm25.bm25.searcher.Bm25Searcher`
  (both modes, `analyze`), `drbm25.data.load_examples`, `drbm25.eval.records.read_records`, `drbm25.prompt`.
  Logic that turns rows into page JSON is separate from I/O (Hub, W&B, index), so it is tested with small
  in-memory inputs. Paths are arguments; nothing is hardcoded to a home directory.
- `tests/demo/`: unit tests for the builders, written test-first.
- `demo/scripts/generate_traces.py`: kept, with the prompt imported from `drbm25.prompt` and paths as
  arguments. It records how `traces.json` was made; we do not run it.
- Downloads (provenance jsonl, dataset parquet, W&B tables) go to a gitignored cache directory.
- W&B and the Hub use the logins already on this machine (`wandb login`, `hf auth login`); the build reads no
  key itself and fails with a message naming the missing login. Rebuilding needs this machine's index and
  those logins. A fresh clone only needs the committed `demo/site/` files; the build is not run in CI.

The teammate's check stays: re-scored nDCG@10 must equal the provenance value for every query, run and mode,
and the build fails if any differs.

## Bringing the teammate's commit over

Fetch the commit as a patch with the GitHub CLI, which is authenticated for that repository
(`gh api repos/CS-291A/DeepRetrieval/commits/5eac3825 -H "Accept: application/vnd.github.patch"`), and apply
it with `git am` so hcz remains the author of the original page, excluding the files we will not keep (`demo/data/normal/*`, `demo/data/count_once/*`, `demo/data/scored.json`). Our changes follow as separate
commits. Commits on `feat/demo`; nothing is pushed without asking.

## Video

The video is silent and about 90 seconds, so it can be talked over (approved by Owen). It opens on the
crust-and-mantle query in the race view, plays the other three case studies, and ends on one query in the
training timeline.

Record the autoplay page at 1920x1080 with a headless browser run outside the project's dependencies
(`uv run --with playwright`), and save the file under `demo/video/`. Not yet tried in this environment. If it
fails, the fallback is a manual screen recording of the same autoplay URL.

## How we will know it works

- `uv run pytest`, `uv run ruff check .`, `uv run pyright` pass.
- The build command runs end to end on this Mac against `indexes/msmarco_800k` and reports 0 nDCG mismatches.
- Serving `demo/site` with the network off: every section renders, the browser console has no errors, and
  the race, timeline and autoplay views play through. Checked in a real browser.
- Each number shown in the results section matches `report/REPORT.md`.
- A video file exists and plays.

## Left to the builder

- Module split inside `src/drbm25/demo/`, JSON shapes of the new files, and the CLI's flags.
- How the parquet is read (`pyarrow` is in the `analysis` extra) and how W&B files are fetched and cached.
- Typing speed, timings, key bindings for the new views, and the final list of case studies and timeline
  queries.
- Whether the Geist font stays a remote link with the existing system-font fallback or is dropped.

## Calls made by Claude, not yet confirmed by Owen

- Recorded text only for the new views; no GPU regeneration.
- Provenance files are downloaded at build time instead of committed.
- `git am` to preserve the teammate's authorship.
- Build code lives in `src/drbm25/demo/` with tests, not in `demo/scripts/`.
- New views sit above the existing stepper.
- The race view lists each policy's other rewrites under the most common one.
- The timeline shows `reward_normal` for both runs.
- The build is reproducible on this machine only; a fresh clone relies on the committed site files.
