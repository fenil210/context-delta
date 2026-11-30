# Phase 0: resources (measured 2026-12-01, ~00:10–01:00 IST)

## The box (this agent's machine; shared by all of Fenil's agents)
| Item | Measured value |
|---|---|
| GPU | **None** (`nvidia-smi: command not found`; no CUDA device) |
| CPU | 8 vCPU, "Intel(R) Xeon(R) Processor", 1 socket, 1 thread/core, 320 MiB L3. Flags include `avx512*`, `avx512_bf16`, `amx_bf16`, `amx_int8`, `amx_tile` |
| Measured bf16 GEMM | **2.2 TFLOPS** (4096² bf16 matmul, torch 2.15 CPU, 8 threads, while two diagnostic jobs were also running) |
| RAM | 15 GiB total but only **~3.6–5.4 GiB available** (≈8 GiB is held outside any process, likely by the VM host/balloon; not reclaimable by us). No swap |
| Disk | `/workspace` 125 GB (119 GB free); `/` 128 GB (122 GB free) |
| OS / Python | Linux 6.12 x86_64; Python 3.13.5 |
| ML stack | venv at `/workspace/venv`: torch 2.15.0+cpu, transformers 5.24.1, datasets, accelerate (all install fine) |
| Kernels | `flash-linear-attention` and `causal_conv1d` are CUDA/Triton-only → Qwen3.5 Gated DeltaNet runs on the **reference PyTorch fallback** on this box (correct, slower) |
| Models cached | Qwen2.5-0.5B, Qwen3-0.6B-Base, Qwen3-0.6B, Qwen3.5-0.8B (HF cache `~/.cache/huggingface`) |
| gh CLI | installed, **not authenticated** (`gh auth status`: not logged in) |

Measured throughput (diagnostic, bf16, 4 threads each, two jobs in parallel):
- Qwen3.5-0.8B: 2K-token prefill + ≤16 greedy tokens ≈ 2–4 s/item; 4K ≈ 6–7 s/item (GDN torch fallback).
- Qwen3-0.6B: 2K-token prefill + 16 tokens ≈ 2 s/item.

**What the box can do:** inference/likelihood evaluation of 0.5B–2B models at ≤16K context, cheap training of small parameter sets (gates, LoRA) at ≤4K context, analysis. **What it cannot do well:** long-generation reasoning benchmarks at scale, full fine-tuning (RAM), anything ≥4B at long context, the big evaluation grid of the main study in one night.

## Cursor cloud agents (launched by the parent only)
Cursor's docs describe the hosted Cloud Agent VM as an isolated x86_64 Ubuntu VM with limited CPU/RAM. They publish no exact spec and document **no GPU** for the default hosted VM. GPUs are available only through self-hosted pools (https://cursor.com/docs/cloud-agent/setup, https://cursor.com/docs/cloud-agent/self-hosted/choose-runtime). So a cloud VM gives **extra parallel CPU workers**, not GPU.

What the proposed experiments need:
- **Development + diagnostics:** this box is enough.
- **Main grid (recommended direction, prereg_draft.md):** ~6 model conditions × 3 seeds × ~10 task/length cells × 200 items ≈ 36K long-context items, plus 3 short training runs per condition. On CPU (fallback GDN) that is roughly 100–150 CPU-hours. Options:
  1. **No-cost CPU route:** split the eval grid over 4–6 parallel cloud agents and the box. That takes about 1–2 days wall-clock. Feasible, slow.
  2. **Single GPU (≥24 GB: L4 / A10G / RTX 4090 / A100):** with the `fla` kernels the whole grid is roughly 6–12 GPU-hours. Paid compute **needs Fenil's approval**. Free tiers (Kaggle 2×T4, Colab) would need his login.
  3. **Fenil's MacBook Pro (32 GB unified, MPS):** it could run 0.8B/2B training and eval with the torch fallback if it is reachable, and it would be faster than the box. Don't count on it.
- The 4B model at ≥16K context is not practical on CPU. It needs a GPU or the Mac.

## GitHub: fenil210/context-delta (read-only checks via the `cursor-github` connector)
- Public repo, default branch **`main`**, created 2026-11-29 16:02 IST.
- **One commit:** `c17d78d` "Initialize empty main" by Fenil Ramoliya, 2026-12-01 00:04 IST. Its tree is the git **empty tree** (`4b825dc…`), so the repo has **no files**. The API reports `size: 63` KB, which suggests earlier history was replaced by this reset. No issues or PRs.
- Permissions for the connected account: `admin/maintain/push = true`. **But** the connector exposes no file-write/commit tool (only branches, PRs, issues, labels and reads), and `gh` on the box is not logged in. **Pushing code therefore needs one of:** (a) a parent-launched Cursor cloud agent with GitHub access, (b) Fenil running `gh auth login` on the box, or (c) another sanctioned write path. Nothing has been pushed.

### Proposed repo layout (paper-grade, mirrors common NeurIPS/ICLR code releases)
```
README.md                  # claim, how to reproduce every table, hardware used
pyproject.toml / requirements.lock   # pinned torch/transformers/fla + model revisions (HF commit SHAs)
src/hybridmem/             # the package
  patches/                 # model changes (monkey-patch / subclass of Qwen3.5 GDN layer)
  data/                    # task generators + real-benchmark loaders (fixed seeds, checksums)
  train.py  eval.py  stats.py
configs/                   # one YAML per run; run id = hash(config)
scripts/                   # run_*.sh exactly as executed
prereg/                    # frozen preregistrations (first-commit-only, prereg.sh audit)
results/                   # per-item JSONL + summary CSVs; each table/figure regenerated by a script
paper/                     # LaTeX, figures generated from results/
tests/                     # bit-identical-at-init test, kernel-vs-fallback equivalence, scorer tests
```
