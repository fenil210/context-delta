import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median

from .cases import ARMS, FAMILIES, make_cases

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
LETTERS = "ABC"


def record_line(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n"


def digest(value):
    return hashlib.sha256(record_line(value).encode()).hexdigest()


def initialize_run(path, manifest):
    path.mkdir(parents=True, exist_ok=True)
    meta = path / "manifest.json"
    if meta.exists():
        if json.loads(meta.read_text()) != manifest:
            raise ValueError("Existing run has a different manifest; use a new output directory.")
    else:
        if (path / "trials.jsonl").exists():
            raise ValueError("Trials exist without a manifest; use a new output directory.")
        with meta.open("x") as handle:
            handle.write(record_line(manifest))
    return path / "trials.jsonl"


def read_trials(path, expected):
    if not path.exists():
        return {}
    trials = {}
    content = path.read_text()
    if content and not content.endswith("\n"):
        raise ValueError(f"Unterminated trial in {path}. Back up the file and remove only the incomplete final line before resuming.")
    for line in content.splitlines():
        row = json.loads(line)
        key = row["case_id"], row["arm"]
        if key in trials or key not in expected:
            raise ValueError(f"Unexpected or duplicate trial: {key}")
        trials[key] = row
    return trials


def summarize(trials):
    output = {}
    for group in ("all", *FAMILIES):
        selected = [row for row in trials.values() if group in ("all", row["family"])]
        output[group] = {}
        for arm in ARMS:
            rows = [row for row in selected if row["arm"] == arm]
            if rows:
                output[group][arm] = {
                    "correct": sum(row["correct"] for row in rows),
                    "stale": sum(row["stale"] for row in rows),
                    "n": len(rows),
                    "median_prompt_tokens": median(row["prompt_tokens"] for row in rows),
                    "median_forward_ms": round(median(row["forward_ms"] for row in rows), 1),
                }
        paired = 0
        disagreements = Counter()
        for cold in (row for row in selected if row["arm"] == "updated"):
            appended = trials.get((cold["case_id"], "correction"))
            if appended is None:
                continue
            paired += 1
            if cold["correct"] != appended["correct"]:
                disagreements["updated_only" if cold["correct"] else "correction_only"] += 1
        if paired:
            output[group]["paired"] = {
                "n": paired,
                "updated_only": disagreements["updated_only"],
                "correction_only": disagreements["correction_only"],
            }
    return output


def run(args):
    import torch
    import transformers

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cases = make_cases(args.seed, args.per_family, args.filler_records)
    manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "per_family": args.per_family,
        "filler_records": args.filler_records,
        "case_sha256": digest([asdict(case) for case in cases]),
        "code_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("cases.py", "run.py")
        },
        "model": MODEL,
        "model_revision": REVISION,
        "device": "cpu",
        "dtype": "float32",
        "threads": args.threads,
        "answer_format": args.answer_format,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                manifest["cpu_model"] = line.split(":", 1)[1].strip()
                break
    expected = {(case.case_id, arm) for case in cases for arm in ARMS}
    trials_path = initialize_run(args.output, manifest)
    trials = read_trials(trials_path, expected)
    if len(trials) < len(expected):
        tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, torch_dtype=torch.float32, trust_remote_code=False, use_safetensors=True,
        ).eval()
        starter = "Answer:" if args.answer_format == "completion-prefix" else ""
        prefix_ids = tokenizer.encode(starter, add_special_tokens=False)
        ids = [tokenizer.encode((" " if starter else "") + letter, add_special_tokens=False) for letter in LETTERS]
        if any(len(tokens) != 1 for tokens in ids) or len({x[0] for x in ids}) != len(LETTERS):
            raise ValueError("Expected one distinct token for each answer letter.")
        indices = [tokens[0] for tokens in ids]
        with torch.inference_mode(), trials_path.open("a", buffering=1) as handle:
            model(input_ids=torch.tensor([[tokenizer.eos_token_id]]), logits_to_keep=1)
            for case in cases:
                for arm in ARMS:
                    key = case.case_id, arm
                    if key in trials:
                        continue
                    prompt = tokenizer.apply_chat_template(
                        [{"role": "user", "content": case.prompt(arm)}],
                        tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt",
                    )
                    if prefix_ids:
                        prompt = torch.cat((prompt, torch.tensor([prefix_ids])), dim=1)
                    start = time.perf_counter_ns()
                    logits = model(input_ids=prompt, use_cache=True, logits_to_keep=1).logits[0, -1]
                    forward_ms = (time.perf_counter_ns() - start) / 1e6
                    letter_logits = logits[indices]
                    answer = case.choices[int(letter_logits.argmax())]
                    gold = case.before if arm == "original" else case.after
                    row = {
                        "case_id": case.case_id, "family": case.family, "arm": arm,
                        "answer": answer, "gold": gold, "correct": answer == gold,
                        "stale": arm != "original" and case.before != case.after and answer == case.before,
                        "prompt_tokens": prompt.shape[1], "forward_ms": round(forward_ms, 3),
                        "choice_logits": [round(x, 6) for x in letter_logits.tolist()],
                        "choices": case.choices,
                    }
                    handle.write(record_line(row))
                    trials[key] = row
    summary = {"groups": summarize(trials)}
    if sys.platform == "linux":
        summary["max_rss_gib_this_process"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)
    tmp = args.output / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    tmp.replace(args.output / "summary.json")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Run the controlled document-edit pilot.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--per-family", type=int, default=4)
    parser.add_argument("--filler-records", type=int, default=28)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--answer-format", choices=("letter", "completion-prefix"), default="completion-prefix")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
