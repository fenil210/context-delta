"""Feasibility probe for candidate C2.

Attaches zero-init low-rank gates to every GDN beta (write) and alpha (decay)
projection in Qwen3.5-0.8B, checks that logits match the stock model at init,
then runs a few AdamW steps on the gates only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hybridmem.models.c2_gates import attach_gdn_gates, gate_parameters
from hybridmem.models.load import load_tokenizer_and_model
from hybridmem.paths import repo_root


def _logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False)
    return out.logits


def run(repo: str, revision: str, *, rank: int, steps: int, seq_len: int, lr: float, out_path: Path) -> dict:
    # Multi-threaded bf16 GEMM on this CPU is not bitwise stable, so two stock
    # forwards can disagree. One thread makes the init comparison exact.
    torch.set_num_threads(1)
    torch.manual_seed(0)
    tok, model, n_params = load_tokenizer_and_model(repo, revision)
    prompt = "The capital of France is"
    input_ids = tok(prompt, return_tensors="pt").input_ids[:, :seq_len]
    stock = _logits(model, input_ids).float()
    n_layers = attach_gdn_gates(model, rank=rank)
    gated = _logits(model, input_ids).float()
    max_abs = float((stock - gated).abs().max())
    n_diff = int((stock != gated).sum())
    exact = bool(torch.equal(stock, gated))

    params = gate_parameters(model)
    n_gate = sum(p.numel() for p in params)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    losses = []
    t0 = time.time()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        target = input_ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        print(f"step {step} loss {losses[-1]:.4f}", flush=True)
    train_sec = time.time() - t0
    with torch.no_grad():
        max_up = 0.0
        for p in params:
            # up-projections start at 0; down-projections do not. Report both.
            max_up = max(max_up, float(p.detach().abs().max()))
    # The up-projections specifically.
    up_max = 0.0
    for module in model.modules():
        from hybridmem.models.c2_gates import AdditiveLowRank

        if isinstance(module, AdditiveLowRank):
            up_max = max(up_max, float(module.up.weight.detach().abs().max()))
    result = {
        "repo": repo,
        "revision": revision,
        "n_params": n_params,
        "gdn_layers": n_layers,
        "rank": rank,
        "gate_params": n_gate,
        "prompt": prompt,
        "seq_len": int(input_ids.shape[1]),
        "match_threads": 1,
        "init_exact_logits": exact,
        "init_max_abs_logit_diff": max_abs,
        "init_n_logit_mismatch": n_diff,
        "steps": steps,
        "lr": lr,
        "losses": losses,
        "train_sec": round(train_sec, 3),
        "max_abs_gate_param_after": max_up,
        "max_abs_up_weight_after": up_max,
        "note": (
            "Gates are up(down(h)) added to in_proj_b before sigmoid (beta) and to "
            "in_proj_a before softplus (alpha / decay). up is zero at init, so both "
            "pre-activations match stock and beta stays in (0, 1) and the decay stays <= 0. "
            "The bitwise comparison uses one CPU thread because multi-threaded bf16 GEMM "
            "on this host is not bitwise stable even for the unmodified model. "
            "The training steps repeat one short string. They only check that gradients flow."
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("init_exact_logits", "init_max_abs_logit_diff", "losses", "gdn_layers", "gate_params")}, indent=2))
    return result


def main():
    root = repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--revision", default="2fc06364715b967f1860aea9cf38778875588b17")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=Path, default=root / "results" / "c2" / "probe.json")
    args = ap.parse_args()
    run(
        args.repo,
        args.revision,
        rank=args.rank,
        steps=args.steps,
        seq_len=args.seq_len,
        lr=args.lr,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
