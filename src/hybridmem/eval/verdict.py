"""Build the Stage-0 table and apply the preregistered gate.

The gate (prereg_draft.md, and the user instruction for this run):

    C1 proceeds only if Qwen3.5-0.8B trails Qwen3.5-2B, or the matched-size
    dense model Qwen3-0.6B, by >= 10 percentage points on the multi-item
    aggregate at 8K and/or 16K.

The aggregate is the unweighted mean of niah_multikey_3, niah_multivalue,
niah_multiquery, and vt. Qwen3-1.7B is reported and is not part of the gate.
A length counts only when all four tasks are present for the models being
compared. This file is the only writer of ``results/stage0/VERDICT.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from hybridmem.data.scoring import match_counts, official_percent, score_prediction
from hybridmem.eval.stats import (
    bootstrap_macro_ci,
    bootstrap_macro_difference,
    bootstrap_mean_ci,
    is_binary,
    wilson_interval,
)
from hybridmem.paths import repo_root

GATE_TASKS = ("niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt")
GATE_LENGTHS = (8192, 16384)
SMALL = "qwen35-0.8b"
REF_SIBLING = "qwen35-2b"
REF_DENSE = "qwen3-0.6b"
THRESHOLD = 0.10  # 10 percentage points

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


def load_items(items_dir: Path) -> list[dict]:
    rows: list[dict] = []
    if not items_dir.exists():
        return rows
    for path in sorted(items_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    # Last record wins, so a later successful retry replaces an error.
    latest: dict[tuple, dict] = {}
    for row in rows:
        key = (row.get("model_key"), row.get("task"), row.get("max_seq_length"), row.get("index"))
        latest[key] = row
    return list(latest.values())


def _cell_key(row: dict) -> tuple:
    return (row["model_key"], row["task"], int(row["max_seq_length"]))


def summarize_cells(rows: list[dict], *, n_boot: int, seed: int) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        grouped[_cell_key(row)].append(row)
    cells = []
    for key, items in sorted(grouped.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        model_key, task, length = key
        # Recompute the score from pred/gold so the table is not a copy of a stale field.
        scores = []
        mismatches = 0
        seconds = []
        hits = 0
        trials = 0
        for item in items:
            group = item.get("task_group") or TASK_GROUP.get(task, "niah")
            k, t = match_counts(group, item.get("pred") or "", item.get("gold") or [])
            recomputed = (k / t) if t else 0.0
            if "score" in item and abs(float(item["score"]) - recomputed) > 1e-9:
                mismatches += 1
            scores.append(recomputed)
            hits += k
            trials += t
            if "sec" in item:
                seconds.append(float(item["sec"]))
        ci = bootstrap_mean_ci(scores, n_boot=n_boot, seed=seed)
        wilson = wilson_interval(hits, trials) if trials else None
        cells.append(
            {
                "model_key": model_key,
                "model": items[0].get("model"),
                "revision": items[0].get("revision"),
                "task": task,
                "max_seq_length": length,
                "n": len(scores),
                "n_errors_ignored": sum(
                    1
                    for r in rows
                    if r.get("status") != "ok"
                    and r.get("model_key") == model_key
                    and r.get("task") == task
                    and int(r.get("max_seq_length", -1)) == length
                ),
                "acc": None if ci is None else ci[0],
                "ci_lo": None if ci is None else ci[1],
                "ci_hi": None if ci is None else ci[2],
                "official_percent": official_percent(scores),
                "wilson_hits": hits,
                "wilson_trials": trials,
                "wilson_lo": None if wilson is None else wilson[0],
                "wilson_hi": None if wilson is None else wilson[1],
                "mean_sec": (sum(seconds) / len(seconds)) if seconds else None,
                "median_sec": float(sorted(seconds)[len(seconds) // 2]) if seconds else None,
                "score_mismatches": mismatches,
            }
        )
    return cells


def _scores_by_task(rows: list[dict], model_key: str, length: int, tasks: tuple[str, ...]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {t: [] for t in tasks}
    # Stable order by index so paired bootstrap aligns the two models.
    chosen = [
        r
        for r in rows
        if r.get("status") == "ok" and r.get("model_key") == model_key and int(r.get("max_seq_length", -1)) == length and r.get("task") in out
    ]
    chosen.sort(key=lambda r: (r["task"], int(r["index"])))
    for row in chosen:
        group = row.get("task_group") or TASK_GROUP.get(row["task"], "niah")
        out[row["task"]].append(score_prediction(group, row.get("pred") or "", row.get("gold") or []))
    return out


def aggregate_table(rows: list[dict], *, n_boot: int, seed: int) -> list[dict]:
    models = sorted({r["model_key"] for r in rows if r.get("status") == "ok"})
    lengths = sorted({int(r["max_seq_length"]) for r in rows if r.get("status") == "ok"})
    aggs = []
    for model_key in models:
        for length in lengths:
            by_task = _scores_by_task(rows, model_key, length, GATE_TASKS)
            if any(len(by_task[t]) == 0 for t in GATE_TASKS):
                present = {t: len(by_task[t]) for t in GATE_TASKS}
                aggs.append(
                    {
                        "model_key": model_key,
                        "max_seq_length": length,
                        "complete": False,
                        "n_per_task": present,
                        "acc": None,
                        "ci_lo": None,
                        "ci_hi": None,
                    }
                )
                continue
            ci = bootstrap_macro_ci(by_task, n_boot=n_boot, seed=seed)
            aggs.append(
                {
                    "model_key": model_key,
                    "max_seq_length": length,
                    "complete": True,
                    "n_per_task": {t: len(by_task[t]) for t in GATE_TASKS},
                    "acc": ci[0],
                    "ci_lo": ci[1],
                    "ci_hi": ci[2],
                }
            )
    return aggs


def apply_gate(rows: list[dict], *, n_boot: int, seed: int) -> dict:
    """Return the gate decision. Comparisons with a missing model are skipped."""
    comparisons = []
    any_complete = False
    proceed = False
    for length in GATE_LENGTHS:
        small = _scores_by_task(rows, SMALL, length, GATE_TASKS)
        if any(len(small[t]) == 0 for t in GATE_TASKS):
            comparisons.append(
                {
                    "length": length,
                    "status": "incomplete",
                    "reason": "Qwen3.5-0.8B is missing at least one gate task",
                    "n_per_task": {t: len(small[t]) for t in GATE_TASKS},
                }
            )
            continue
        for ref_key, paired in ((REF_SIBLING, True), (REF_DENSE, False)):
            ref = _scores_by_task(rows, ref_key, length, GATE_TASKS)
            if any(len(ref[t]) == 0 for t in GATE_TASKS):
                comparisons.append(
                    {
                        "length": length,
                        "reference": ref_key,
                        "status": "incomplete",
                        "reason": f"{ref_key} is missing at least one gate task",
                        "n_per_task": {t: len(ref[t]) for t in GATE_TASKS},
                    }
                )
                continue
            any_complete = True
            diff = bootstrap_macro_difference(
                ref, small, paired=paired, n_boot=n_boot, seed=seed
            )
            # Binary accuracies are ratios of small integers. 0.1 is not exact in
            # float64 (9/10 vs 10/10 lands at 0.09999999999999998). Compare with a
            # tolerance far below one item at any n we would report.
            hit = diff["diff"] + 1e-9 >= THRESHOLD
            proceed = proceed or hit
            comparisons.append(
                {
                    "length": length,
                    "reference": ref_key,
                    "status": "complete",
                    "paired": paired,
                    "diff": diff["diff"],
                    "diff_points": diff["diff"] * 100.0,
                    "lo": diff["lo"],
                    "hi": diff["hi"],
                    "lo_points": diff["lo"] * 100.0,
                    "hi_points": diff["hi"] * 100.0,
                    "trails_by_ge_10": hit,
                    "ci_excludes_below_10": diff["lo"] + 1e-9 >= THRESHOLD,
                    "n": diff["n"],
                    "n_small": diff["n_small"],
                }
            )
    if not any_complete:
        decision = "INCOMPLETE"
    elif proceed:
        decision = "GO"
    else:
        decision = "NO-GO"
    return {"decision": decision, "threshold_points": 10.0, "comparisons": comparisons}


def _fmt(x, digits=3):
    if x is None:
        return ""
    return f"{x:.{digits}f}"


def _fmt_pct(x):
    if x is None:
        return ""
    return f"{100.0 * x:.1f}"


def render_markdown(cells, aggs, gate, errors: list[dict]) -> str:
    lines = []
    lines.append("# Stage-0 verdict")
    lines.append("")
    lines.append("Generated by `src/hybridmem/eval/verdict.py` from `results/stage0/items/*.jsonl`. Do not edit by hand.")
    lines.append("")
    lines.append("## Rule")
    lines.append("")
    lines.append(
        "C1 proceeds only if Qwen3.5-0.8B trails Qwen3.5-2B **or** Qwen3-0.6B "
        "(the dense model of matched size) by **≥ 10 percentage points** on the "
        "multi-item aggregate at 8K and/or 16K. The aggregate is the unweighted "
        "mean of `niah_multikey_3`, `niah_multivalue`, `niah_multiquery`, and `vt`. "
        "The threshold is applied to the point estimate, as written in the preregistration draft. "
        "95% bootstrap CIs are reported next to it. Qwen3-1.7B is an extra dense control and is not in the gate."
    )
    lines.append("")
    lines.append(f"## Verdict: **{gate['decision']}**")
    lines.append("")
    if gate["decision"] == "GO":
        lines.append(
            "The point estimate of the deficit is at least 10 points on at least one preregistered comparison. "
            "C1 may proceed. Read the intervals below before treating that as a stable gap."
        )
    elif gate["decision"] == "NO-GO":
        lines.append(
            "No complete comparison shows Qwen3.5-0.8B trailing by 10 or more points. "
            "Under the preregistered rule, C1 stops and this file is the negative premise check."
        )
    else:
        lines.append(
            "At least one side of every 8K/16K comparison is missing a gate task, so the rule cannot be applied yet."
        )
    lines.append("")
    lines.append("## Gate comparisons")
    lines.append("")
    lines.append("Difference is reference aggregate minus Qwen3.5-0.8B aggregate, in percentage points. Positive means the 0.8B trails.")
    lines.append("")
    lines.append("| length | reference | pairing | n (ref / 0.8B, min over tasks) | deficit (points) | 95% CI | ≥10 | CI entirely ≥10 |")
    lines.append("|---:|---|---|---:|---|---|---|")
    for comp in gate["comparisons"]:
        if comp["status"] != "complete":
            lines.append(
                f"| {comp['length']} | {comp.get('reference', '—')} |  |  |  |  |  | incomplete: {comp['reason']} |"
            )
            continue
        n_ref = min(comp["n"].values())
        n_small = min(comp["n_small"].values())
        pairing = "paired by item index" if comp.get("paired") else "unpaired"
        lines.append(
            f"| {comp['length']} | {comp['reference']} | {pairing} | {n_ref} / {n_small} | "
            f"{comp['diff_points']:.1f} | [{comp['lo_points']:.1f}, {comp['hi_points']:.1f}] | "
            f"{'yes' if comp['trails_by_ge_10'] else 'no'} | "
            f"{'yes' if comp['ci_excludes_below_10'] else 'no'} |"
        )
    lines.append("")
    lines.append("## Multi-item aggregate")
    lines.append("")
    lines.append("Accuracy is the unweighted mean of the four task accuracies. A row is blank when any of the four tasks has n = 0.")
    lines.append("")
    lines.append("| model | length | n per task (mk3, mv, mq, vt) | aggregate | 95% CI |")
    lines.append("|---|---:|---|---:|---|")
    for agg in aggs:
        ns = agg["n_per_task"]
        n_txt = ", ".join(str(ns.get(t, 0)) for t in GATE_TASKS)
        if not agg["complete"]:
            lines.append(f"| {agg['model_key']} | {agg['max_seq_length']} | {n_txt} |  | incomplete |")
        else:
            lines.append(
                f"| {agg['model_key']} | {agg['max_seq_length']} | {n_txt} | "
                f"{_fmt_pct(agg['acc'])} | [{_fmt_pct(agg['ci_lo'])}, {_fmt_pct(agg['ci_hi'])}] |"
            )
    lines.append("")
    lines.append("## Every scored cell")
    lines.append("")
    lines.append(
        "Accuracy is the mean per-item RULER string-match score. "
        "The Wilson 95% interval treats each gold string as a Bernoulli trial "
        "(QA: one trial per item, hit if any gold string appears). "
        "The bootstrap interval resamples items. `sec` is mean wall-clock per item."
    )
    lines.append("")
    lines.append("| model | length | task | n | acc % | Wilson 95% | 95% boot CI | official % | mean sec |")
    lines.append("|---|---:|---|---:|---:|---|---|---:|---:|")
    for cell in cells:
        wilson = ""
        if cell["wilson_lo"] is not None:
            wilson = f"[{_fmt_pct(cell['wilson_lo'])}, {_fmt_pct(cell['wilson_hi'])}]"
        lines.append(
            f"| {cell['model_key']} | {cell['max_seq_length']} | {cell['task']} | {cell['n']} | "
            f"{_fmt_pct(cell['acc'])} | [{_fmt_pct(cell['ci_lo'])}, {_fmt_pct(cell['ci_hi'])}] | "
            f"{wilson} | {cell['official_percent']:.2f} | {_fmt(cell['mean_sec'], 2)} |"
        )
    lines.append("")
    if errors:
        lines.append("## Failures")
        lines.append("")
        lines.append("| model | length | task | index | error |")
        lines.append("|---|---:|---|---:|---|")
        for err in errors:
            msg = (err.get("error") or "").replace("\n", " ")[:240]
            lines.append(
                f"| {err.get('model_key')} | {err.get('max_seq_length')} | {err.get('task')} | {err.get('index')} | {msg} |"
            )
        lines.append("")
    else:
        lines.append("## Failures")
        lines.append("")
        lines.append("No error records.")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_outputs(items_dir: Path, out_dir: Path, *, n_boot: int = 10_000, seed: int = 0) -> dict:
    rows = load_items(items_dir)
    cells = summarize_cells(rows, n_boot=n_boot, seed=seed)
    aggs = aggregate_table(rows, n_boot=n_boot, seed=seed)
    gate = apply_gate(rows, n_boot=n_boot, seed=seed)
    errors = [r for r in rows if r.get("status") != "ok"]
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"cells": cells, "aggregates": aggs, "gate": gate, "n_error_records": len(errors)}
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "VERDICT.md").write_text(render_markdown(cells, aggs, gate, errors))
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model_key",
                "model",
                "revision",
                "task",
                "max_seq_length",
                "n",
                "acc",
                "ci_lo",
                "ci_hi",
                "wilson_lo",
                "wilson_hi",
                "official_percent",
                "mean_sec",
                "median_sec",
                "score_mismatches",
            ],
        )
        writer.writeheader()
        for cell in cells:
            writer.writerow({k: cell.get(k) for k in writer.fieldnames})
    return payload


def main():
    root = repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=root / "results" / "stage0" / "items")
    ap.add_argument("--out", type=Path, default=root / "results" / "stage0")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    payload = write_outputs(args.items, args.out, n_boot=args.n_boot, seed=args.seed)
    print(payload["gate"]["decision"])
    print(args.out / "VERDICT.md")


if __name__ == "__main__":
    main()
