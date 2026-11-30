"""RULER string-match scoring.

Behavior matches NVIDIA/RULER ``scripts/eval/synthetic/constants.py`` at
commit db43f92ff634bbce1c33d1fb15858aec4bba509a.

Per-item scores are fractions in ``[0, 1]``. The official task summary is
``round(mean(scores) * 100, 2)``.
"""

from __future__ import annotations

import re

_NONPRINTABLE = re.compile(r"[\x00-\x1f]")


def postprocess_pred(predict_str: str) -> str:
    """Match RULER ``postprocess_pred`` (strip, map non-printable to newlines)."""
    predict_str = predict_str.strip()
    predict_str = _NONPRINTABLE.sub("\n", predict_str).strip()
    return predict_str


def string_match_all_one(pred: str, refs: list[str]) -> float:
    """Fraction of reference strings contained in ``pred`` (case-insensitive)."""
    if not refs:
        return 0.0
    pred_l = pred.lower()
    return sum(1.0 if str(r).lower() in pred_l else 0.0 for r in refs) / len(refs)


def string_match_part_one(pred: str, refs: list[str]) -> float:
    """1 if any reference string is contained in ``pred``."""
    if not refs:
        return 0.0
    pred_l = pred.lower()
    return max(1.0 if str(r).lower() in pred_l else 0.0 for r in refs)


def score_prediction(task_group: str, pred: str, refs: list[str]) -> float:
    """Score one prediction. ``task_group`` is ``niah``, ``variable_tracking``, or ``qa``."""
    cleaned = postprocess_pred(pred)
    if task_group == "qa":
        return string_match_part_one(cleaned, refs)
    return string_match_all_one(cleaned, refs)


def official_percent(scores: list[float]) -> float:
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores) * 100, 2)
