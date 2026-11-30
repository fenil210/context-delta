"""Stage-0 RULER evaluation. Restartable JSONL, one record per item.

Prompts come from the official NVIDIA/RULER generators (see
``scripts/prepare_ruler.py``). Decoding is greedy. Scoring is RULER
string match. Finished items are skipped.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import torch
import yaml
from transformers import StoppingCriteria, StoppingCriteriaList

from hybridmem.data.scoring import score_prediction
from hybridmem.models.load import load_tokenizer_and_model
from hybridmem.paths import repo_root

TASK_GROUP = {
    "niah_single_1": "niah",
    "niah_single_2": "niah",
    "niah_multikey_1": "niah",
    "niah_multikey_3": "niah",
    "niah_multivalue": "niah",
    "niah_multiquery": "niah",
    "vt": "variable_tracking",
    "qa_1": "qa",
    "qa_2": "qa",
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_done(path: Path) -> set[tuple]:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("status") == "ok":
            done.add((row["task"], int(row["max_seq_length"]), int(row["index"])))
    return done


def _load_samples(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    rows.sort(key=lambda r: int(r["index"]))
    return rows


# Qwen3.5 sometimes opens a <think> block and spends the official RULER budget
# (128 tokens for NIAH) before the answer. When that happens, keep generating
# until the block closes and a short answer is out, or until this cap.
THINK_HARD_CAP = 1024
THINK_ANSWER_TOKENS = 64


class _ThinkAwareStop(StoppingCriteria):
    """Stop at the official budget unless a think block is still open."""

    def __init__(self, prompt_len: int, official: int, open_id: int | None, close_id: int | None):
        self.prompt_len = prompt_len
        self.official = official
        self.open_id = open_id
        self.close_id = close_id

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        gen = input_ids[0, self.prompt_len :]
        n = int(gen.shape[0])
        if n >= THINK_HARD_CAP:
            return True
        if self.open_id is None or self.close_id is None:
            return n >= self.official
        ids = gen.tolist()
        if self.close_id in ids:
            closed_at = ids.index(self.close_id)
            return (n - closed_at - 1) >= THINK_ANSWER_TOKENS
        if self.open_id not in ids and n >= self.official:
            return True
        return False


def _special_id(tok, text: str) -> int | None:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) == 1:
        return int(ids[0])
    return None


def _generate(model, tok, prompt: str, max_new_tokens: int) -> tuple[str, int, int, bool]:
    encoded = tok(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    n_in = int(input_ids.shape[1])
    stopper = StoppingCriteriaList(
        [
            _ThinkAwareStop(
                n_in,
                max_new_tokens,
                _special_id(tok, "<think>"),
                _special_id(tok, "</think>"),
            )
        ]
    )
    with torch.inference_mode():
        sequences = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=THINK_HARD_CAP,
            do_sample=False,
            use_cache=True,
            stopping_criteria=stopper,
        )
    if hasattr(sequences, "sequences"):
        sequences = sequences.sequences
    new_tokens = sequences[0, n_in:]
    text = tok.decode(new_tokens, skip_special_tokens=False)
    extended = int(new_tokens.shape[0]) > max_new_tokens
    return text, n_in, int(new_tokens.shape[0]), extended


def run(config_path: Path, models_path: Path) -> None:
    root = repo_root()
    cfg = yaml.safe_load(config_path.read_text())
    models_cfg = yaml.safe_load(models_path.read_text())
    threads = int(cfg.get("threads", 4))
    torch.set_num_threads(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    n_target = int(cfg["n"])
    gen_tokens = cfg["gen_tokens"]
    items_dir = root / "results" / "stage0" / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    data_root = root / "data" / "ruler"

    by_name = {m["key"]: m for m in models_cfg["models"]}
    order = cfg.get("model_order") or [m["key"] for m in models_cfg["models"]]

    # Gate tasks before the extra tasks. Within a phase, lengths follow the
    # config (8K, then 16K, then 4K). Models rotate every `chunk` items so a
    # run that stops early still has every model on the gate, not just the first.
    chunk = int(cfg.get("chunk", 10))
    # Optional per-model length allow-list. Used if 2B at 16K OOMs or is too slow.
    model_lengths = {
        key: {int(x) for x in lengths} for key, lengths in (cfg.get("model_lengths") or {}).items()
    }
    blocks = []
    for phase, task_list in (("gate", cfg["gate_tasks"]), ("other", cfg.get("other_tasks") or [])):
        for length in cfg["lengths"]:
            for start in range(0, n_target, chunk):
                stop = min(n_target, start + chunk)
                for key in order:
                    allowed = model_lengths.get(key)
                    if allowed is not None and int(length) not in allowed:
                        continue
                    blocks.append((phase, int(length), key, list(task_list), start, stop))

    for phase, length, key, tasks, index_start, index_stop in blocks:
        spec = by_name[key]
        sample_root = data_root / spec["tokenizer"] / str(length)
        missing = [t for t in tasks if not (sample_root / t / "validation.jsonl").exists()]
        if missing:
            raise SystemExit(
                f"missing prepared data for {spec['tokenizer']} length {length}: {missing}. "
                "Run scripts/prepare_ruler.py first."
            )
        out_path = items_dir / f"{key}.jsonl"
        done = _load_done(out_path)
        # Round-robin item index across tasks so a partial run covers every task
        # at this length instead of finishing one task at n=100 first.
        by_task = {}
        for task in tasks:
            samples = _load_samples(sample_root / task / "validation.jsonl")
            by_task[task] = {int(s["index"]): s for s in samples}
        pending = []
        for idx in range(index_start, index_stop):
            for task in tasks:
                if (task, length, idx) in done:
                    continue
                sample = by_task[task].get(idx)
                if sample is None:
                    continue
                group = TASK_GROUP[task]
                pending.append((task, group, int(gen_tokens[group]), sample))
        if not pending:
            print(f"skip {key} {length} {phase} [{index_start},{index_stop}): nothing pending", flush=True)
            continue
        print(f"load {spec['repo']}@{spec['revision']} for {length} {phase} ({len(pending)} items)", flush=True)
        t_load = time.time()
        tok, model, n_params = load_tokenizer_and_model(spec["repo"], spec["revision"])
        print(f"loaded {n_params/1e6:.1f}M params in {time.time()-t_load:.1f}s", flush=True)
        with out_path.open("a") as fh:
            for task, group, n_new, sample in pending:
                idx = int(sample["index"])
                prompt = sample["input"] + sample.get("answer_prefix", "")
                gold = list(sample["outputs"])
                t0 = time.time()
                try:
                    pred, n_in, n_out, think_extended = _generate(model, tok, prompt, n_new)
                    score = score_prediction(group, pred, gold)
                    sec = time.time() - t0
                    rec = {
                        "status": "ok",
                        "model_key": key,
                        "model": spec["repo"],
                        "revision": spec["revision"],
                        "family": spec["family"],
                        "tokenizer": spec["tokenizer"],
                        "task": task,
                        "task_group": group,
                        "max_seq_length": length,
                        "index": idx,
                        "seed": int(cfg["seed"]),
                        "n_target": n_target,
                        "max_new_tokens": n_new,
                        "think_extended": think_extended,
                        "ntok_in": n_in,
                        "ntok_out": n_out,
                        "score": score,
                        "pred": pred,
                        "gold": gold,
                        "sec": round(sec, 3),
                        "prompt_sha256": _sha256(prompt),
                        "n_params": n_params,
                    }
                    print(
                        f"{key} {task} {length} i={idx} score={score:.3f} "
                        f"in={n_in} out={n_out} sec={sec:.2f}",
                        flush=True,
                    )
                except Exception as exc:  # recorded, not swallowed silently
                    sec = time.time() - t0
                    rec = {
                        "status": "error",
                        "model_key": key,
                        "model": spec["repo"],
                        "revision": spec["revision"],
                        "task": task,
                        "task_group": group,
                        "max_seq_length": length,
                        "index": idx,
                        "seed": int(cfg["seed"]),
                        "sec": round(sec, 3),
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-2000:],
                    }
                    print(f"ERROR {key} {task} {length} i={idx}: {exc}", flush=True)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        del model
        del tok
        gc.collect()


def main():
    root = repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=root / "configs" / "stage0.yaml")
    ap.add_argument("--models", type=Path, default=root / "configs" / "models.yaml")
    args = ap.parse_args()
    run(args.config, args.models)


if __name__ == "__main__":
    main()
