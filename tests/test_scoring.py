"""Scoring matches the vendored NVIDIA/RULER metric."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from hybridmem.data.scoring import official_percent, score_prediction, string_match_all_one

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "third_party" / "nvidia_ruler" / "scripts" / "eval" / "synthetic" / "constants.py"


def _official():
    spec = importlib.util.spec_from_file_location("ruler_eval_constants", OFFICIAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_partial_credit_and_casefold():
    assert string_match_all_one("The values are 111 and 222.", ["111", "222", "333"]) == 2 / 3
    assert string_match_all_one("ABC", ["abc"]) == 1.0
    assert score_prediction("qa", "Paris, France", ["paris", "lyon"]) == 1.0
    assert score_prediction("niah", "Paris, France", ["paris", "lyon"]) == 0.5


def test_official_aggregate_rounding():
    official = _official()
    preds = ["alpha 1", "nope", "beta 2 gamma 3"]
    refs = [["1"], ["9"], ["2", "3"]]
    ours = [string_match_all_one(p, r) for p, r in zip(preds, refs)]
    assert official.string_match_all(preds, refs) == official_percent(ours)
