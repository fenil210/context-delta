#!/usr/bin/env python3
"""Rebuild the Paul Graham essay haystack from a pinned git snapshot.

NVIDIA/RULER's downloader also scrapes paulgraham.com live, which is not
bit-stable. This script uses only the essays already snapshotted in
gkamradt/LLMTest_NeedleInAHaystack at the commit named below, concatenated
in filename order. The text sha256 is checked against configs/stage0.yaml.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "021385d68d3202e37893e9d3cd29011c569abe30"
REPO = "https://github.com/gkamradt/LLMTest_NeedleInAHaystack.git"
CLONE = ROOT / "data" / "corpora" / "src" / "LLMTest_NeedleInAHaystack"


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "stage0.yaml").read_text())
    CLONE.parent.mkdir(parents=True, exist_ok=True)
    if not (CLONE / ".git").exists():
        subprocess.check_call(["git", "clone", "--filter=blob:none", "--sparse", REPO, str(CLONE)])
    subprocess.check_call(["git", "-C", str(CLONE), "fetch", "--depth", "1", "origin", COMMIT])
    subprocess.check_call(["git", "-C", str(CLONE), "checkout", COMMIT])
    subprocess.check_call(["git", "-C", str(CLONE), "sparse-checkout", "set", "needlehaystack/PaulGrahamEssays"])
    head = subprocess.check_output(["git", "-C", str(CLONE), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise SystemExit(f"essay repo at {head}, expected {COMMIT}")
    essay_dir = CLONE / "needlehaystack" / "PaulGrahamEssays"
    files = sorted(p for p in essay_dir.iterdir() if p.is_file())
    text = ""
    for path in files:
        text += path.read_text(encoding="utf-8", errors="replace") + "\n"
    text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    expect = cfg.get("essay_text_sha256")
    if expect and text_sha != expect:
        raise SystemExit(f"essay text sha256 {text_sha} != pinned {expect}")
    payload = {
        "text": text,
        "source": f"gkamradt/LLMTest_NeedleInAHaystack@{COMMIT} needlehaystack/PaulGrahamEssays",
        "n_files": len(files),
        "sha256": text_sha,
    }
    out = ROOT / "data" / "corpora" / "PaulGrahamEssays.json"
    # json.dump, not dumps+newline: the pinned file sha256 was produced this way.
    with out.open("w") as fh:
        json.dump(payload, fh)
    file_sha = hashlib.sha256(out.read_bytes()).hexdigest()
    expect_file = cfg.get("essay_file_sha256")
    if expect_file and file_sha != expect_file:
        raise SystemExit(f"essay file sha256 {file_sha} != pinned {expect_file}")
    print(f"wrote {out} files={len(files)} text_sha256={text_sha} file_sha256={file_sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
