"""Bootstrap intervals and the preregistered 10-point gate."""

from hybridmem.eval.stats import bootstrap_mean_ci
from hybridmem.eval.verdict import GATE_TASKS, apply_gate


def _row(model, task, length, index, pred, gold):
    return {
        "status": "ok",
        "model_key": model,
        "task": task,
        "task_group": "niah",
        "max_seq_length": length,
        "index": index,
        "pred": pred,
        "gold": gold,
        "score": 0.0,
    }


def _grid(model, length, pred, n=20):
    rows = []
    for task in GATE_TASKS:
        for i in range(n):
            rows.append(_row(model, task, length, i, pred, ["NEEDLE"]))
    return rows


def test_bootstrap_contains_mean():
    point, lo, hi = bootstrap_mean_ci([0.0, 1.0, 1.0, 0.0, 1.0], n_boot=2000, seed=1)
    assert lo <= point <= hi


def test_gate_go_when_deficit_is_total():
    rows = _grid("qwen35-0.8b", 8192, pred="no") + _grid("qwen35-2b", 8192, pred="NEEDLE")
    gate = apply_gate(rows, n_boot=200, seed=0)
    assert gate["decision"] == "GO"
    done = [c for c in gate["comparisons"] if c["status"] == "complete"]
    assert done[0]["trails_by_ge_10"]
    assert done[0]["diff_points"] == 100.0


def test_gate_nogo_when_tied():
    rows = (
        _grid("qwen35-0.8b", 8192, pred="NEEDLE")
        + _grid("qwen35-2b", 8192, pred="NEEDLE")
        + _grid("qwen3-0.6b", 8192, pred="NEEDLE")
        + _grid("qwen35-0.8b", 16384, pred="NEEDLE")
        + _grid("qwen35-2b", 16384, pred="NEEDLE")
        + _grid("qwen3-0.6b", 16384, pred="NEEDLE")
    )
    gate = apply_gate(rows, n_boot=200, seed=0)
    assert gate["decision"] == "NO-GO"


def test_gate_incomplete_without_a_reference():
    rows = _grid("qwen35-0.8b", 8192, pred="NEEDLE")
    gate = apply_gate(rows, n_boot=50, seed=0)
    assert gate["decision"] == "INCOMPLETE"


def test_ten_point_boundary():
    # 0.8B finds the needle on 9/10 items of every task; references find all 10.
    # Deficit is 10 points exactly, which meets the rule.
    rows = []
    for model, n_hit in (("qwen35-0.8b", 9), ("qwen3-0.6b", 10)):
        for task in GATE_TASKS:
            for i in range(10):
                pred = "NEEDLE" if i < n_hit else "miss"
                rows.append(_row(model, task, 8192, i, pred, ["NEEDLE"]))
    gate = apply_gate(rows, n_boot=200, seed=0)
    assert gate["decision"] == "GO"
    comp = next(c for c in gate["comparisons"] if c.get("reference") == "qwen3-0.6b" and c["status"] == "complete")
    assert abs(comp["diff_points"] - 10.0) < 1e-6
