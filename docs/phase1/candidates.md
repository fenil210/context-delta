# Candidate directions (shortlist), 2026-12-01

Exclusions respected: no prompting/harness/retrieval/repo-QA, no Context Delta continuation, no RoPE tweak, no cross-layer read probe, no "does stock Qwen recurrent state contain info" test. Every candidate changes the model's computation or weights.

Compute note (phase0_resources.md): the box has no GPU, 8 AMX cores, about 4 GB usable RAM. Candidates 1, 2 (SFT form) and 3 are feasible on CPU at 0.8B. 2B is slow but possible. 4B needs a GPU or the Mac.

---
## C1 (RECOMMENDED). Capacity or addressing? What binds in-context retrieval in small hybrids, tested with two near-zero-parameter model changes
**Limitation.** Qwen3.5-0.8B does all exact in-context retrieval through **6 softmax layers × 2 KV heads = 12 KV heads** (2609.04434: rec-only retrieval → 0). Its GDN layers build the query (2611.01909). The dense Qwen3-0.6B has 28 × 8 = 224 KV heads. Hybrid-design studies report weak multi-key/multi-value recall for 3:1 GDN hybrids at ~1B (2507.06457). Hypothesis: small hybrids fail multi-item retrieval (multi-key, multi-value, multi-query, variable tracking, multi-hop document QA) at moderate lengths where a dense model of the same size still succeeds. *This deficit is unconfirmed on Qwen3.5 so far.* A Stage-0 diagnostic is running (2K-context results so far show **no** deficit, see below).

**Exact change(s).**
- **(A) Capacity: Exact Read-out (XR) in chosen GDN layers.** A GDN layer already computes per-token q_t, k_t (short conv → SiLU → L2-norm) and v_t for 16 heads, then compresses (k_t, v_t) into the delta-rule state. XR also keeps those k_t, v_t as a KV cache and adds a softmax read with the layer's own q: o = o_GDN + tanh(g_h) · softmax(τ_h q Kᵀ) V, inserted before the GDN output norm and z-gate. Zero-init g_h makes the model **bit-identical at init**. New parameters: 2 scalars per head (≈32 per layer). Optionally XR can use a subset of heads, which sets the KV-memory budget. No new projections.
- **(B) Addressing: re-execute the Address block.** Run the block that builds the query (L12–14 in 0.8B per 2611.01909) a second time through a zero-init gated residual, so the model gets one more query-construction/read cycle. Zero new projections.
- Both are trained the same way: the new scalars plus an optional small LoRA, on **generic long-document LM data only**, so task data cannot explain the gain.

**Why it might work.** If retrieval is capacity-bound (too few KV heads), XR adds up to 16 exact-memory heads per chosen layer at almost no parameter cost, and LoLA showed exact caches rescue linear-attention recall (0.6→97.4% passkey). If it is addressing-bound (query construction degrades with item count/hops), B should help and XR should not. The **double dissociation** is the scientific contribution. Whichever arm works is the practical one: a post-hoc knob that trades KV memory for retrieval in a deployed hybrid.

**Closest prior work.** NHA ([2510.07019](https://arxiv.org/abs/2510.07019)): intra-layer softmax over linear-RNN slots + a sliding window; pretrained LLMs can be structurally hybridized. LoLA ([2505.23666](https://arxiv.org/abs/2505.23666)): training-free sparse cache for *pure* linear models. Who Asks ([2611.01909](https://arxiv.org/abs/2611.01909)) and What Attention Recalls ([2609.04434](https://arxiv.org/abs/2609.04434)): diagnostic interventions only. No Free Loop ([2610.42030](https://arxiv.org/abs/2610.42030)): generic loops on Qwen3.5 0.8B–9B. Head dimension and retrieval ([2610.32213](https://arxiv.org/abs/2610.32213)). KL-guided hybrid distillation (ICLR 2026).

**Simpler alternatives that might match it.** (i) LoRA fine-tuning on long-context retrieval data (data-only; StateBench says data fixes tracking). (ii) Just deploy dense Qwen3-0.6B. (iii) NHA conversion. (iv) LoLA (training-free). (v) Sliding-window attention added to GDN layers. All are baselines in the prereg.

**Falsifying experiment.** Stage 0: no ≥10-pt hybrid-vs-dense deficit on ≥2 multi-item tasks at ≤16K → the premise is false and C1 is killed. Stage 1: XR (pre-specified placement) fails to beat matched-param/data LoRA by ≥5 pts on the pre-registered retrieval aggregate at 8K, or costs >1% held-out PPL → no-go for XR. Dissociation claim: if A and B help the same task families equally, there is no dissociation and we report it.

**Feasibility.** 0.8B on CPU: yes for dev, training (≈1–2M tokens of 4K-context LM data for gates and LoRA, ~4–6 h per run) and the Stage-0/1 checks. The full grid (3 seeds × ~6 conditions × ~10 cells × 200 items) takes ~100–150 CPU-h: parallel cloud CPU agents, or ~6–12 GPU-h. 2B is possible on CPU, slowly. 4B needs a GPU.

**Stage-0 diagnostic so far (exploratory, n=40/cell, greedy, RULER-style synthetic, noise haystack):** at 2K both models are near ceiling. Qwen3.5-0.8B: NIAH-single 1.00, multikey 1.00. Qwen3-0.6B: NIAH-single 1.00, multikey 0.975, multivalue 0.82. The 4K/8K cells and VT were still running at handoff. **If no deficit appears at 8K, C1 is killed and C2/C3 move up.**

---
## C2 (RUNNER-UP). Write-gate adapters: is "where the trainable parameters live inside the recurrence" a general fine-tuning lever for hybrids?
**Limitation.** PEFT for hybrids copies the dense recipe (LoRA on projections). A Qwen3.5 working paper found that a zero-init per-token **β (write-strength) gate** plus LoRA beat LoRA by large margins under length-penalized GRPO, with no negative eigenvalues needed. But it lists untested controls: no gate-only arm, one LR, 150 steps, RL only, no α-gate. The effect could be optimizer speed, not capacity.

**Exact change.** Zero-init low-rank gates on GDN β (write) and α (decay): β' = σ(b + U_β V_β h), α' likewise, capped at their original ranges. Trained (i) alone, (ii) with LoRA, versus LoRA at matched params, under **SFT**, not RL: long-document QA, state tracking (StateBench tiers), instruction tuning. Also LR×steps sweeps, to separate "faster optimization" from "better optimum".

**Why it might work.** The write/decay gates control what enters fast-weight memory. Per-token control of memory writing is a qualitatively different adaptation channel from changing projections.

**Prior work.** β-gate RL working paper *(https://tiyuvta.ai/research/beta-gate-length-rl/, unverified)*; negative-eigenvalue gates *(https://avifenesh.ai/research/, unverified)*; Grazzi et al. [2411.12537](https://arxiv.org/abs/2411.12537); StateBench [2611.03094](https://arxiv.org/abs/2611.03094).

**Simpler alternative.** Higher-LR or longer LoRA. Freezing everything but GDN `in_proj_ba` (existing params, no new module).

**Falsifier.** Under an LR×steps sweep, the best LoRA matches the best gate arm (within the CI) on every task → the gate is an optimization-speed artifact.

**Feasibility.** SFT at 0.8B/2B on CPU is OK. The RL variant needs a GPU. **Novelty: low to moderate.** This is a rigorous replication and extension of a non-peer-reviewed working paper. Valuable, but not a "new capability" claim.

---
## C3. Post-hoc low-rank untying: do tied small LMs know facts their readout cannot say?
**Limitation.** Qwen3.5-0.8B/2B tie input and output embeddings (248K × 1024 for 0.8B). Hidden-knowledge work (Inside-Out [2503.15299](https://arxiv.org/abs/2503.15299); Learning to Read Out [2610.21025](https://arxiv.org/abs/2610.21025)) shows hidden states encode more than the readout expresses.
**Change.** LM head = Eᵀ + A Bᵀ (rank r), trained on **generic text only** with cached final hidden states. Training is very cheap: no backbone backward.
**Falsifier.** Closed-book QA (PopQA/TriviaQA/NQ-open, short answers) does not move beyond a matched LoRA on the last layers, and held-out PPL gains are under 0.5%.
**Prior.** Post-hoc untying via asymmetric geometric decoupling *(ICLR 2027 submission listing, unverified)*; weight-tying bias [2603.26663](https://arxiv.org/abs/2603.26663). **Partially preempted.** Weak prior that generic-text CE unlocks *facts*.
**Feasibility.** Excellent on CPU. The 248K-vocab softmax is the main cost: ~1.5e16 FLOPs per 20M tokens, i.e. hours.

---
## C4. Circuit-targeted depth: loop only the Address block for multi-hop in-context retrieval
This is arm (B) of C1 as a standalone paper. Generic loop retrofits are covered (No Free Loop, UpLoop, retrofitted recurrence). The novelty is the targeting plus the claim that small hybrids lack the chain of Address blocks that larger Qwen3.5 models develop (2611.01909 observes this scale trend). **Falsifier:** an equal-FLOP loop of a random/non-Address block helps as much. Feasible on CPU (prefill-only scoring).

---
## Considered and rejected (prior art found during the scan)
| Direction | Why rejected |
|---|---|
| Closed-form / tiny-gradient weight edits that stop reasoning loops | Done on Qwen3.5-0.8B in Nov 2026 (2611.33133, 2611.21432, 2606.13705, blogs); needs GPU-scale generation |
| Negative-eigenvalue (β∈(0,2)) retrofit for state tracking | Done on Qwen3.5 4B/9B/27B (working paper); StateBench says data fixes tracking |
| TTT / dynamic evaluation on hybrids | 2610.33025: <1% gain on Qwen3.5; qTTT/S-TTT/EASE-TTT crowd the dense case |
| GDN recurrent-state quantization / bf16 state precision | 5+ papers Aug–Nov 2026 (STEPQuant, LeapQuant, DAMP, 2610.39931, 2611.12127) |
| Generic looping / retrofitted recurrence | 2511.07384, 2610.25004, 2610.42030 |
| Engram / memory-layer retrofits | 2611.20415, 2604.05248, 2605.03229; downstream gains weak |
| Back-patching / latent two-hop architecture | Back Attention (EMNLP'25), DiscoLoop 2607.00341 |
| Gated-attention retrofit to remove sinks/massive activations | 2505.06708 already reports that continued pretraining does not remove them; 2601.22966, 2606.02288 |
| Char-aware input retrofit | Byte retrofit (Nature 2026), 2505.14172 |
| Context → weights / state distillation | Too close to the excluded Context Delta line |
