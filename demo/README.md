# DeepRetrieval BM25 demo

A static page for the course presentation. It compares the two PPO checkpoints
([normal](https://huggingface.co/objones25/drbm25-qwen2.5-3b-normal),
[count_once](https://huggingface.co/objones25/drbm25-qwen2.5-3b-count_once)) on MS MARCO-Science.
Nothing runs live: the page reads four JSON files of recorded model output.

The original page (step-by-step rollouts, reward, loophole, results, explorer) was written by hcz. The
side-by-side view, the training timeline, autoplay and the build code in `src/drbm25/demo/` were added here.

## Present it

```bash
python3 -m http.server -d demo/site 8000     # then open http://localhost:8000
```

The page loads its JSON with `fetch`, so opening `index.html` from disk does not work. It needs the
internet only for the Geist web font; without it the browser uses a system font.

Sections, top to bottom:

1. Side by side: four case-study queries. Each column types out one policy's reasoning, then its
   rewrite, the terms BM25 searches, the top 10 and nDCG@10. Keys: space plays or pauses, R restarts.
2. Training timeline: one validation query at 36 points in training, for both runs, under the
   validation nDCG curves.
3. Step-by-step rollouts: query, `<think>`, rewrite, BM25 terms, top 10, reward. Keys: ← → step,
   1–8 pick an example, U / N / C switch between the untrained model, the one trained with standard BM25 (N) and the one
   trained with count-once BM25 (C).
4. Reward, the repeated-term loophole, headline results, and a table of all 2,305 test queries.

`http://localhost:8000/?autoplay=1` plays the four case studies and then the timeline with no input.

## Where the text and numbers come from

| Part of the page | Source | Decoding |
|---|---|---|
| Side by side | [objones25/drbm25-rewrites](https://huggingface.co/datasets/objones25/drbm25-rewrites) | samples at temperature 0.6, 32 per query per policy |
| Training timeline | the `samples` tables both training runs logged to W&B at each validation | greedy |
| Step-by-step rollouts | `demo/traces.json` | greedy, regenerated in fp16 |
| Explorer, results | each model repo's `provenance/trained-<mode>.jsonl` and `provenance/report.md` | greedy (the evaluation) |

- The side-by-side view shows each policy's most common rewrite among its 32 samples, with the count. The
  untrained model's column shows sample 0.
- The timeline's 8 queries are validation queries, which come from the training set. The first logged
  point is after 50 steps, so there is no untrained row. Rewards shown are under standard BM25 for both runs.
- `demo/traces.json` was made by `demo/scripts/generate_traces.py` on a teammate's machine and has not been
  regenerated here. The build keeps a trained trace only if it ends in the recorded evaluation rewrite
  (15 of the 16 queries are kept).
- The build re-scores every dev query and recorded rewrite on the local index and stops if any nDCG@10
  differs from the recorded evaluation. On the last build: 2,305 queries, 0 mismatches, mean nDCG@10
  0.3877 (original query), 0.3967 (normal), 0.3961 (count_once).

## Rebuild the data

Needs Java 21, the 800k-passage index (`indexes/msmarco_800k`), the MS MARCO-Science files under
`data/msmarco`, the `analysis` extra, and the logins `wandb login` and `hf auth login`.

```bash
uv sync --extra analysis
uv run python -m drbm25.demo.build --index-dir indexes/msmarco_800k --data-dir data/msmarco \
  --traces demo/traces.json --training-json report/data/training.json --out demo/site
```

Add `--only showcase`, `--only race` or `--only timeline` to rebuild one part. Downloads are cached in
`demo/.cache/` (ignored by git). Nearly all of the build time is the roughly 13,400 BM25 searches that
re-score the test set.

The case studies are listed in `CASE_STUDIES` in `src/drbm25/demo/race.py`.

## Record the video

```bash
python3 -m http.server -d demo/site 8000 &
uv run --with playwright python -m playwright install chromium    # once
uv run --with playwright python demo/scripts/record_video.py \
  --url 'http://localhost:8000/?autoplay=1' --out demo/video/drbm25_demo.webm
ffmpeg -i demo/video/drbm25_demo.webm -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p \
  -movflags +faststart demo/video/drbm25_demo.mp4
```

The committed video is `demo/video/drbm25_demo.mp4`: silent, 1920x1080, 2 min 24 s. The `.webm` that
Playwright writes is ignored by git; the last command converts it. Playwright is not a project dependency;
`uv run --with playwright` supplies it for these commands.

## Publish to GitHub Pages

The repository's Pages site serves the `gh-pages` branch, which holds a copy of `demo/site`. After the
page or its data changes and is committed, update the copy:

```bash
git push origin "$(git subtree split --prefix demo/site HEAD)":refs/heads/gh-pages --force
```
