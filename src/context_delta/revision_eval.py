"""Run and score paired development trials on pinned upstream revisions."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

from .corpus import ARMS, LETTERS, load_cases
from .qualify import MODELS
from .run import digest, initialize_run, read_trials, record_line


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def corpus_tasks(cases):
    return {(case.id, arm): (case, prompt) for case in cases for arm, prompt in case.prompts()}


def validate_trials(tasks, trials, run_hash):
    for key, row in trials.items():
        case, prompt = tasks[key]
        logits = row.get("choice_logits")
        if (row.get("run_sha256") != run_hash or row.get("prompt_sha256") != sha256(prompt.encode())
                or not isinstance(logits, list) or len(logits) != len(case.choices)
                or any(type(value) is not float or not math.isfinite(value) for value in logits)):
            raise ValueError(f"Trial does not match the run or prompt: {key}")
        if row.get("answer") != case.choices[max(range(len(logits)), key=logits.__getitem__)]:
            raise ValueError(f"Trial answer does not match its logits: {key}")


def record_scores(cases, tasks, trials, run_hash):
    validate_trials(tasks, trials, run_hash)
    if trials.keys() != tasks.keys():
        raise ValueError(f"Expected {len(tasks)} trials; found {len(trials)}. Resume the run before scoring.")
    changed = [case for case in cases if case.old_gold != case.new_gold]
    unchanged = [case for case in cases if case.old_gold == case.new_gold]

    def correct(case, arm):
        target = case.old_gold if arm == "before" else case.new_gold
        return trials[case.id, arm]["answer"] == target

    def counts(subset, arm):
        return {"n": len(subset), "correct": sum(correct(case, arm) for case in subset)}

    return {
        "all_questions": {arm: counts(cases, arm) for arm in ARMS},
        "changed_questions": {arm: counts(changed, arm) for arm in ARMS},
        "unchanged_questions": {arm: counts(unchanged, arm) for arm in ARMS},
        "both_versions_correct": {
            arm: {"n": len(changed), "correct": sum(correct(case, "before") and correct(case, arm) for case in changed)}
            for arm in ("after", "diff_notice")
        },
        "stale_on_changed_questions": {
            arm: {"n": len(changed), "stale": sum(trials[case.id, arm]["answer"] == case.old_gold for case in changed)}
            for arm in ("after", "diff_notice")
        },
    }


def run_predictions(tasks, output, corpus_hash, size, threads):
    import torch
    import transformers

    name, revision, dtype = MODELS[size]
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    files = ("corpus.py", "qualify.py", "revision_eval.py", "run.py")
    manifest = {
        "schema_version": 2, "experiment": "upstream-release-revisions",
        "corpus_sha256": corpus_hash, "model": name, "model_revision": revision, "dtype": dtype,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "platform": platform.platform(), "threads": threads,
        "code_sha256": {file: sha256(Path(__file__).with_name(file).read_bytes()) for file in files},
    }
    run_hash = digest(manifest)
    path = initialize_run(output, manifest)
    trials = read_trials(path, tasks)
    validate_trials(tasks, trials, run_hash)
    if len(trials) == len(tasks):
        return
    tokenizer = transformers.AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, revision=revision, trust_remote_code=False, use_safetensors=True,
        torch_dtype=getattr(torch, dtype),
    ).eval()
    labels = [tokenizer.encode(" " + letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(label) != 1 for label in labels) or len({tuple(label) for label in labels}) != len(LETTERS):
        raise ValueError("Expected one distinct token per answer letter.")
    indices = [label[0] for label in labels]
    prefix = tokenizer.encode("Answer:", add_special_tokens=False)

    with torch.inference_mode(), path.open("a", buffering=1) as out:
        for key, (case, prompt) in tasks.items():
            if key in trials:
                continue
            tokens = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False,
            ) + prefix
            logits = model(input_ids=torch.tensor([tokens]), logits_to_keep=1).logits[0, -1, indices]
            out.write(record_line({
                "case_id": key[0], "arm": key[1], "answer": case.choices[int(logits.argmax())],
                "run_sha256": run_hash, "prompt_sha256": sha256(prompt.encode()), "prompt_tokens": len(tokens),
                "choice_logits": logits.float().tolist(),
            }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="Download and verify source checksums and excerpt anchors.")
    commands.add_parser("validate", help="Check already downloaded sources without network access.")
    run = commands.add_parser("run", help="Generate or resume model predictions.")
    run.add_argument("--model-size", choices=MODELS, required=True)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report", help="Recompute scores from complete raw predictions.")
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = load_cases(args.manifest, args.sources, download=args.command == "fetch")
    if args.command in {"fetch", "validate"}:
        projects = {case.project for case in cases}
        families = {(case.project, case.family) for case in cases}
        print(f"Verified {len(cases)} development questions across {len(projects)} projects "
              f"and {len(families)} related revision groups.")
        return
    tasks = corpus_tasks(cases)
    corpus_hash = sha256(args.manifest.read_bytes())
    if args.command == "run":
        if args.threads < 1:
            parser.error("--threads must be positive")
        run_predictions(tasks, args.output, corpus_hash, args.model_size, args.threads)
        return
    stored = json.loads((args.output / "manifest.json").read_text())
    if (stored["schema_version"] != 2 or stored["experiment"] != "upstream-release-revisions"
            or stored["corpus_sha256"] != corpus_hash):
        raise ValueError("Run manifest does not match this corpus or result format.")
    report = record_scores(cases, tasks, read_trials(args.output / "trials.jsonl", tasks), digest(stored))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
