#!/usr/bin/env python3
"""Prepare RULER manifests with the vendored NVIDIA generators.

Calls ``third_party/nvidia_ruler/scripts/data/prepare.py``, which is NVIDIA/RULER
commit db43f92ff634bbce1c33d1fb15858aec4bba509a with one change: the child
process is this interpreter. Task arguments, templates, seeds, and the
haystack construction are the upstream script.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RULER_PREPARE = ROOT / "third_party" / "nvidia_ruler" / "scripts" / "data" / "prepare.py"
JSON_DIR = ROOT / "third_party" / "nvidia_ruler" / "scripts" / "data" / "synthetic" / "json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_corpus(cfg: dict) -> None:
    essay = ROOT / "data" / "corpora" / "PaulGrahamEssays.json"
    squad = ROOT / "data" / "corpora" / "squad.json"
    if not essay.exists():
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "build_essay_corpus.py")])
    if not squad.exists():
        squad.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            [
                "curl",
                "-fsSL",
                "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
                "-o",
                str(squad),
            ]
        )
    essay_hash = _sha256_file(essay)
    squad_hash = _sha256_file(squad)
    expect_essay = cfg.get("essay_file_sha256")
    expect_squad = cfg.get("squad_sha256")
    if expect_essay and essay_hash != expect_essay:
        raise SystemExit(f"essay corpus hash {essay_hash} != pinned {expect_essay}")
    if expect_squad and squad_hash != expect_squad:
        raise SystemExit(f"squad hash {squad_hash} != pinned {expect_squad}")
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    for src, name in ((essay, "PaulGrahamEssays.json"), (squad, "squad.json")):
        dest = JSON_DIR / name
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        dest.symlink_to(src)


def _ensure_nltk() -> None:
    nltk_dir = ROOT / "data" / "nltk_data"
    nltk_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NLTK_DATA"] = str(nltk_dir)
    import nltk

    nltk.download("punkt", download_dir=str(nltk_dir), quiet=True)
    nltk.download("punkt_tab", download_dir=str(nltk_dir), quiet=True)


def _tokenizer_dir(repo: str, revision: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--lengths", default=None, help="comma-separated override")
    ap.add_argument("--tasks", default=None, help="comma-separated override")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "stage0.yaml").read_text())
    models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    _ensure_corpus(cfg)
    _ensure_nltk()
    tasks = list(cfg["gate_tasks"]) + list(cfg.get("other_tasks") or [])
    if args.tasks:
        tasks = args.tasks.split(",")
    lengths = [int(x) for x in cfg["lengths"]]
    if args.lengths:
        lengths = [int(x) for x in args.lengths.split(",")]
    n = int(args.n if args.n is not None else cfg["n"])
    seed = int(cfg["seed"])
    manifest = {"ruler_commit": cfg["ruler_commit"], "seed": seed, "n": n, "files": []}
    env = os.environ.copy()
    env["NLTK_DATA"] = str(ROOT / "data" / "nltk_data")
    env["PYTHONHASHSEED"] = "0"
    for tok_key, tok_spec in models["tokenizers"].items():
        tok_dir = _tokenizer_dir(tok_spec["repo"], tok_spec["revision"])
        for length in lengths:
            save_dir = ROOT / "data" / "ruler" / tok_key / str(length)
            save_dir.mkdir(parents=True, exist_ok=True)
            for task in tasks:
                cmd = [
                    sys.executable,
                    str(RULER_PREPARE),
                    "--save_dir",
                    str(save_dir),
                    "--benchmark",
                    "synthetic",
                    "--task",
                    task,
                    "--subset",
                    "validation",
                    "--tokenizer_path",
                    tok_dir,
                    "--tokenizer_type",
                    "hf",
                    "--max_seq_length",
                    str(length),
                    "--num_samples",
                    str(n),
                    "--random_seed",
                    str(seed),
                    "--model_template_type",
                    "base",
                ]
                print(" ".join(cmd), flush=True)
                log_path = ROOT / "experiments" / "stage0" / f"prepare_{tok_key}_{length}_{task}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("w") as log:
                    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
                if proc.returncode != 0:
                    tail = log_path.read_text()[-4000:]
                    raise SystemExit(f"prepare failed for {task} {length} {tok_key}\n{tail}")
                out = save_dir / task / "validation.jsonl"
                n_lines = sum(1 for line in out.read_text().splitlines() if line.strip())
                if n_lines != n:
                    raise SystemExit(f"{out} has {n_lines} lines, expected {n}")
                manifest["files"].append(
                    {
                        "tokenizer": tok_key,
                        "tokenizer_repo": tok_spec["repo"],
                        "tokenizer_revision": tok_spec["revision"],
                        "task": task,
                        "max_seq_length": length,
                        "n": n_lines,
                        "sha256": _sha256_file(out),
                        "path": str(out.relative_to(ROOT)),
                    }
                )
                print(f"ok {tok_key} {task} {length} n={n_lines}", flush=True)
    man_path = ROOT / "data" / "ruler" / "MANIFEST.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(man_path)


if __name__ == "__main__":
    main()
