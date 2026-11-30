# Pre-registration DRAFT: Capacity vs. addressing in small-hybrid in-context retrieval (C1)

**Status:** DRAFT, *not frozen*. Template adapted from K-Dense science-superpowers `preregistering-analysis` (Lock → Freeze → Execute → Separate). The freeze will be the file's first commit in `fenil210/context-delta/prereg/`, followed by `prereg.sh freeze` / `audit`. The Stage-0 diagnostic runs *before* the freeze, as that skill requires ("run the cheapest falsifying run first"). Stage 0 is descriptive and gates the study. It is not confirmatory.

**Models (pinned):** Qwen/Qwen3.5-0.8B @ `2fc06364715b967f1860aea9cf38778875588b17` (primary). Qwen/Qwen3.5-2B (generalization + sibling reference; revision pinned at download). Qwen/Qwen3-0.6B @ `c1899de289a04d12100db370d81485cdf75e47ca` (dense reference, unmatched). Qwen3.5-4B only if a GPU is available. transformers 5.24.1, torch 2.15. GDN kernels: `fla` on GPU, torch fallback on CPU. A test asserts fallback ≡ kernel within 1e-3 logits.

## Stage 0 gate (descriptive; decides whether the study runs)
- Run official RULER generators (NVIDIA/RULER) for niah_multikey_3, niah_multivalue, niah_multiquery, vt, plus BABILong qa1–qa5, at 4K/8K/16K, n=100 per cell. Models: 0.8B, 2B, Qwen3-0.6B. Greedy decoding, RULER base-model prompts.
- **Proceed** only if 0.8B trails 2B (or Qwen3-0.6B) by **≥10 points** on the RULER-multi aggregate (mean of MK3, MV, MQ, VT) at 8K or 16K. Otherwise C1 stops and is written up as a negative premise check.
- These items are drawn with generator seed 1000 (dev). The confirmatory test uses seed 2000 (disjoint), read once.

## Hypotheses
- **H-cap (capacity):** in Qwen3.5-0.8B, multi-item retrieval is limited by exact-memory capacity. Adding exact read-out (XR) in pre-specified GDN layers improves multi-key/multi-value/multi-query accuracy over a matched LoRA.
- **H-addr (addressing):** multi-hop retrieval (VT, BABILong qa2/qa3) is limited by query construction. Re-executing the Address block (LOOP) improves it over matched LoRA, and XR does not.
- H0 for each: difference vs matched LoRA ≤ 0.

## Interventions (all bit-identical to the stock model at init; unit-tested)
1. **XR-addr:** XR in the three GDN layers of the Address block. The layer indices are fixed *now* from 2611.01909 (0.8B: L12–14). The 2B indices will be fixed by the paper's own transplant procedure on dev data before the freeze. 16 heads; per-head params g_h (init 0), τ_h (init √d_k·c with c fixed on dev).
2. **XR-enc:** the same in the Encode block (the earliest GDN layers L0–2). This is the placement control.
3. **XR-rand:** the same in 3 randomly chosen GDN layers (seed 0). This is the placement control.
4. **LOOP-addr:** a second pass through the Address block via a zero-init gated residual.
5. **LOOP-rand:** an equal-FLOP loop of a random 3-layer block. Control.
6. **LoRA (matched):** rank-r LoRA on q/k/v/o of all GDN + attention layers. r is chosen so that trainable params ≥ (XR scalars + the LoRA used inside XR arms). Same data, steps and LR grid.
7. **LoLA (training-free)** applied to the GDN layers (reference implementation from 2505.23666). Exact-cache baseline.
8. **Stock**, Qwen3.5-2B, Qwen3-0.6B: reference points (unmatched; reported as such).
- Every trained arm (1–6) = the new scalars + the *same* LoRA config as arm 6, so the only difference between arms is the model change.

## Training (identical across arms)
- Data: **generic long-document LM only.** PG19-train + FineWeb-Edu docs ≥4K tokens, fixed shard list with checksums, 2M tokens, 4K sequence length. No retrieval-task data in the primary arms.
- AdamW, LR ∈ {1e-4, 3e-4} selected on dev held-out PPL *per arm* (equal search budget), 1 epoch. Seeds {0, 1, 2}.
- Secondary (labeled *unmatched-data*): every arm also gets +0.5M tokens of RULER-style synthetic retrieval data (seed 3000). This tests the "data fixes it" alternative (2611.32969, StateBench).

## Primary metric and split
- **Primary:** RULER-multi aggregate accuracy (mean over MK3, MV, MQ, VT; RULER string-match scoring) at 8K and 16K on the **test split** (generator seed 2000), n=200 per task per length, 3 training seeds.
- **Primary contrasts (2):** XR-addr − LoRA, and LOOP-addr − LoRA. Paired bootstrap over items (10k resamples), seed-averaged. Holm correction across the 2 contrasts × 2 lengths.
- **Secondary (confirmatory, Holm within family):** BABILong qa1–qa5 at 4K/8K/16K (n=100/task, HF `RMT-team/babilong`); LongBench v1 HotpotQA, 2WikiMQA, MuSiQue, Qasper (official F1, contexts truncated to 16K, all items).
- **Guardrails:** held-out PPL (PG19-test, FineWeb-Edu held-out shard); ARC-e/c, HellaSwag, PIQA, MMLU (lm-eval-harness, log-likelihood). Systems: KV/state bytes per token, prefill and decode latency on named hardware (box: 8-vCPU Xeon AMX; GPU model if used), peak memory.

## Decision rules (fixed now)
- **GO (H-cap supported)** if XR-addr − LoRA ≥ **+5 pts** with Holm-adjusted 95% CI lower bound > 0 at 8K or 16K, **and** XR-addr beats both XR-enc and XR-rand (CI > 0; placement matters), **and** the guardrails hold: PPL increase ≤1% relative, benchmark-average drop ≤1 pt.
- **H-addr supported** under the same rule for LOOP-addr vs LoRA and vs LOOP-rand.
- **Dissociation confirmed** if (XR−LoRA) − (LOOP−LoRA) ≥ +5 pts on MK3/MV/MQ **and** ≤ −5 pts on VT + BABILong qa2/qa3, both CIs excluding 0.
- **NO-GO:** any primary contrast < +5 pts, or CI includes 0, or the guardrails fail. Report as negative. If the data-only secondary arm closes the gap for LoRA, conclude "training signal, not architecture" (consistent with 2611.32969).
- **Pareto claim** (only if GO): XR-addr must sit on or above the line connecting stock-0.8B and Qwen3.5-2B in the (retrieval aggregate, KV bytes/token × params) plane.

## Sample size and stopping
Fixed n (above). No optional stopping. Power: with paired binary outcomes, 800 items per length, and SD(diff) ≈ 0.4, SE ≈ 1.4 pts, so a 5-pt effect gives z ≈ 3.5.

## Exploratory (labeled; never confirmatory)
XR head-subset sweeps (KV budget curve), τ init variants, 4B results, attention-map analyses, failure-case taxonomy (wrong key, partial list, hallucinated value).

## Reproducibility
One YAML per run, run id = config hash. Per-item JSONL for every eval. Checkpoints (scalars + LoRA only, a few MB) and results go to the repo (`results/`) plus a persistent box path. Every table is regenerated by a script.

## Planned deviations
Any deviation (e.g., a model revision change, a kernel bug) is logged in `prereg/deviations.md`, and the affected analysis becomes exploratory.

---
### If Stage 0 fails → fallback prereg (C2, runner-up), sketch only
H: zero-init low-rank write-gate (β) / decay-gate (α) adapters + LoRA beat LoRA at matched params **at every point of an LR × steps grid** on SFT tasks (StateBench tiers at 4× train length; BABILong; long-doc QA), and gate-only arms are reported. Falsified if the best-LoRA-on-grid lies within the 95% CI of the best gate arm on all tasks. Same guardrails, 3 seeds, Qwen3.5-0.8B/2B.
