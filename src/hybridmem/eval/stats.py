"""Confidence intervals for Stage-0 accuracies.

Bootstrap CIs resample items with replacement (10_000 draws by default).
Wilson intervals are reported only for binary 0/1 scores.
"""

from __future__ import annotations

import math

import numpy as np

# Two-sided 95% normal quantile.
_Z95 = 1.959963984540054


def wilson_interval(k: float, n: int, z: float = _Z95) -> tuple[float, float] | None:
    """Wilson score interval for ``k`` successes in ``n`` Bernoulli trials."""
    if n <= 0:
        return None
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_mean_ci(
    scores: list[float] | np.ndarray,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float] | None:
    """Return ``(mean, lo, hi)`` percentile bootstrap CI. ``None`` if empty."""
    arr = np.asarray(scores, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return None
    point = float(arr.mean())
    if n == 1:
        return (point, point, point)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (point, lo, hi)


def is_binary(scores: list[float] | np.ndarray) -> bool:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return False
    return bool(np.all((arr == 0.0) | (arr == 1.0)))


def bootstrap_macro_ci(
    task_scores: dict[str, list[float]],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float] | None:
    """Unweighted mean of per-task means, with a bootstrap CI.

    Each task is resampled independently, then the task means are averaged.
    That is the preregistered multi-item aggregate (mean of task accuracies).
    """
    tasks = [t for t, s in task_scores.items() if len(s) > 0]
    if not tasks:
        return None
    arrays = [np.asarray(task_scores[t], dtype=np.float64) for t in tasks]
    point = float(np.mean([a.mean() for a in arrays]))
    if all(a.shape[0] == 1 for a in arrays):
        return (point, point, point)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        means = []
        for a in arrays:
            idx = rng.integers(0, a.shape[0], size=a.shape[0])
            means.append(float(a[idx].mean()))
        draws[b] = float(np.mean(means))
    lo = float(np.quantile(draws, alpha / 2.0))
    hi = float(np.quantile(draws, 1.0 - alpha / 2.0))
    return (point, lo, hi)


def bootstrap_macro_difference(
    ref_scores: dict[str, list[float]],
    small_scores: dict[str, list[float]],
    *,
    paired: bool,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict | None:
    """Difference ``macro(ref) - macro(small)``, in fraction units.

    Positive means the small model trails the reference. Tasks missing from
    either side are dropped. Paired resampling shares item indices and uses
    ``min`` length per task (items are aligned by index).
    """
    tasks = [
        t
        for t in ref_scores
        if t in small_scores and len(ref_scores[t]) > 0 and len(small_scores[t]) > 0
    ]
    if not tasks:
        return None
    ref_arrs = []
    small_arrs = []
    used = []
    for t in tasks:
        a = np.asarray(ref_scores[t], dtype=np.float64)
        b = np.asarray(small_scores[t], dtype=np.float64)
        if paired:
            n = min(a.shape[0], b.shape[0])
            a = a[:n]
            b = b[:n]
        ref_arrs.append(a)
        small_arrs.append(b)
        used.append(t)
    point = float(np.mean([a.mean() for a in ref_arrs]) - np.mean([b.mean() for b in small_arrs]))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        ref_m = []
        small_m = []
        for a, b in zip(ref_arrs, small_arrs):
            if paired:
                idx = rng.integers(0, a.shape[0], size=a.shape[0])
                ref_m.append(float(a[idx].mean()))
                small_m.append(float(b[idx].mean()))
            else:
                ia = rng.integers(0, a.shape[0], size=a.shape[0])
                ib = rng.integers(0, b.shape[0], size=b.shape[0])
                ref_m.append(float(a[ia].mean()))
                small_m.append(float(b[ib].mean()))
        draws[i] = float(np.mean(ref_m) - np.mean(small_m))
    lo = float(np.quantile(draws, alpha / 2.0))
    hi = float(np.quantile(draws, 1.0 - alpha / 2.0))
    return {
        "tasks": used,
        "paired": paired,
        "diff": point,
        "lo": lo,
        "hi": hi,
        "n": {t: int(a.shape[0]) for t, a in zip(used, ref_arrs)},
        "n_small": {t: int(b.shape[0]) for t, b in zip(used, small_arrs)},
    }
