"""Greedy rollouts (full <think> text) for the step-by-step queries, with each model.

This is how ``demo/traces.json`` was made. It was run once on a teammate's machine (two GTX 1080 Ti)
and has not been re-run in this repository; only its prompt import and its paths were changed here.

The provenance jsonl records only the rewrite and think length; this regenerates the whole response
with the training prompt (``drbm25.prompt.build_prompt``). Evaluation used greedy vLLM in bf16; this is
greedy HF transformers in fp16 (a GTX 1080 Ti has no bf16), so a trace can differ, and
``drbm25.demo.build`` only uses a trained trace whose rewrite equals the recorded one.

Usage:
    CUDA_VISIBLE_DEVICES=1 python demo/scripts/generate_traces.py \
        --untrained MODEL_DIR --normal MODEL_DIR --count-once MODEL_DIR \
        --dev data/msmarco/raw_data/msmarco/msmarco_science/dev.jsonl --out demo/traces.json
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from drbm25.data import load_examples
from drbm25.prompt import build_prompt

QIDS = ["dev-1847", "dev-1976", "dev-355", "dev-663", "dev-1", "dev-7", "dev-8", "dev-4", "dev-225",
        "dev-1376", "dev-870", "dev-686", "dev-2", "dev-6", "dev-1571", "dev-487"]  # fmt: skip
BATCH_SIZE = 8
MAX_NEW_TOKENS = 350


def load_model(path: Path) -> Any:
    """The published checkpoints' safetensors header has no "format" metadata, which
    transformers 4.47's from_pretrained requires; build from config and load the tensors directly."""
    try:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()
    except AttributeError as exc:
        config = AutoConfig.from_pretrained(path)
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16)
        missing, unexpected = model.load_state_dict(load_file(f"{path}/model.safetensors"), strict=False)
        if unexpected or not set(missing) <= {"lm_head.weight"}:
            raise RuntimeError(f"state dict does not match the config: {missing=} {unexpected=}") from exc
        model.tie_weights()
        return model.cuda().eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--untrained", type=Path, required=True, help="local directory of Qwen2.5-3B-Instruct")
    parser.add_argument("--normal", type=Path, required=True, help="local directory of drbm25-qwen2.5-3b-normal")
    parser.add_argument(
        "--count-once", type=Path, required=True, help="local directory of drbm25-qwen2.5-3b-count_once"
    )
    parser.add_argument("--dev", type=Path, required=True, help="msmarco_science/dev.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    ns = parser.parse_args()
    models = {"untrained": ns.untrained, "normal": ns.normal, "count_once": ns.count_once}
    by_qid = {example.qid: example.query for example in load_examples(ns.dev)}
    queries = [by_qid[qid] for qid in QIDS]
    out: dict[str, Any] = {"prompt_template": build_prompt("{query}"), "traces": {qid: {} for qid in QIDS}}
    for name, path in models.items():
        tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        model = load_model(path)
        for i in range(0, len(queries), BATCH_SIZE):
            batch = [build_prompt(q) for q in queries[i : i + BATCH_SIZE]]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)  # fmt: skip
            for j, seq in enumerate(gen[:, enc["input_ids"].shape[1] :]):
                out["traces"][QIDS[i + j]][name] = tok.decode(seq, skip_special_tokens=True)
        del model
        torch.cuda.empty_cache()
    ns.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
