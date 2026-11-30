# Adversarial novelty pass on the top pick (C1: capacity vs. addressing in small-hybrid retrieval; XR + Address-loop)

Searches run on 2026-12-01 to *kill* the idea: prior art for each component, a simpler route to the same effect, and evidence against the premise. IDs re-checked against the arXiv API.

## A. Does the premise hold, i.e. is there a small-hybrid retrieval deficit?
- **Evidence against (vs. dense):** my Stage-0 diagnostic at 2K (exploratory, n=40/cell, greedy, synthetic RULER-style) shows Qwen3.5-0.8B at 1.00 on NIAH-single, 1.00 on multikey, and 1.00 on multivalue (first 8 items). Dense Qwen3-0.6B scores 1.00 / 0.975 / 0.82. **At 2K the hybrid is not worse; it is better on multivalue.** The 4K/8K cells and variable tracking were still running at handoff (`/workspace/research/diag/ruler_*.jsonl`).
- **Evidence for (vs. larger hybrid):** 2606.07703 (*How Much Dense Attention is Necessary?*, Table: dense baselines) reports Qwen3.5-0.8B at RULER-16K 70.47 vs Qwen3.5-9B at 90.00 under their protocol. Their 32K number for 0.8B (91.25) is *higher* than its 16K number, so protocol/subset effects are large. Treat this as weak evidence.
- **Verdict on the premise: unconfirmed, possibly false versus dense.** The defensible framing is the gap to *larger siblings in the same family* (0.8B vs 2B/4B), not hybrid vs dense. This must pass the Stage-0 gate before any training.

## B. Prior art for the mechanisms
| Component | Closest prior | Overlap | What stays different |
|---|---|---|---|
| Exact softmax read over a linear layer's own k/v, mixed with the recurrent output | **NHA** [2510.07019](https://arxiv.org/abs/2510.07019): softmax over linear-RNN slots + sliding window in one layer; "pretrained LLMs can be structurally hybridized" | High in spirit | NHA replaces the layer's mixer and needs structural conversion/fine-tuning. XR keeps GDN untouched, adds only a zero-init per-head gate and temperature, and is bit-identical at init |
| Sparse exact cache next to a linear state | **LoLA** [2505.23666](https://arxiv.org/abs/2505.23666): training-free, for *pure* linear/linearized models | High | LoLA targets models with no softmax layers. In a native hybrid the open question is whether *extra* exact memory helps at all when 6 softmax layers already exist |
| Head-level FA/LA hybrid sharing Q/K/V | **HydraHead** [2606.20097](https://arxiv.org/abs/2606.20097); Multi-Mixer [2605.28769](https://arxiv.org/abs/2605.28769) | High | Both are conversion/pretraining pipelines with distillation. Neither is a near-zero-parameter retrofit of a deployed hybrid |
| Zero-initialized gate when adding a branch | Taylor-Calibrate "Zero-Gate" [2606.16429](https://arxiv.org/abs/2606.16429) (Transformer→GDN direction) | Technique-level | It is a standard trick, not a contribution |
| Re-executing a block (loop) post hoc | No Free Loop [2610.42030](https://arxiv.org/abs/2610.42030) (Qwen3.5-0.8B looped beats equal-param and equal-FLOP baselines); UpLoop [2610.25004](https://arxiv.org/abs/2610.25004); retrofitted recurrence [2511.07384](https://arxiv.org/abs/2511.07384) | High for generic loops | *Circuit-targeted* loop of the Address block, plus the dissociation test |
| Where hybrid retrieval happens | 2609.04434, 2611.01909 | Analysis only | They localize the machinery; they don't test capacity against addressing with model changes |
| Recall is a training-signal problem, not capacity | **Eliciting the Recall Capacity of Linear Attention** [2611.32969](https://arxiv.org/abs/2611.32969): recall gap narrowed by recall-focused training, no architecture change | **Threat to the "capacity" story** | Pure linear models trained from scratch; it predicts the data-only LoRA control may win |

## C. Simpler ways to get the same effect (the baselines that could beat us)
1. **Data-only LoRA on long-context retrieval data.** StateBench (2611.03094) and 2611.32969 both suggest that training signal, not architecture, is the bottleneck. **This is the most likely killer.**
2. **Use a bigger sibling (Qwen3.5-2B) or a dense model.** For a deployer this is trivial. Our claim therefore has to be a *Pareto* claim: retrieval vs. KV bytes/token vs. parameters.
3. **LoLA, training-free.** Zero training cost. If it matches XR, XR's training adds nothing.
4. **Sparse-attention tuning of the existing 6 softmax layers** (2611.06133 shows per-layer budgets preserve accuracy). Not a capacity increase, but cheap.

## D. Verdict
**Partially novel and at real risk.** The individual mechanisms have close relatives (NHA, LoLA, HydraHead, loops). What I could not find in any search is (i) a near-zero-parameter exact-readout retrofit of a *native* small hybrid's GDN layers, and (ii) a causal **capacity-vs-addressing dissociation** with matched model-change arms in a deployed hybrid family. The novelty survives only as the dissociation plus Pareto result, and only if Stage 0 finds a real small-scale deficit. Two pieces of evidence push against it: the 2K diagnostic (no deficit vs dense) and 2611.32969 (training signal matters more than capacity).
- **Recommendation:** run Stage 0 to completion before spending training compute. Kill C1 if the gate fails. Have an independent reviewer session (parent-launched) repeat this pass. My search was broad but not exhaustive, and the Oct–Nov 2026 hybrid literature moves weekly.
