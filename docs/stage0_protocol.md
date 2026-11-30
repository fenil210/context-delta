# Stage-0 protocol

This is the execution plan for the premise check. It was written before any scored
Stage-0 item. The decision rule is implemented in `src/hybridmem/eval/verdict.py`
and is not changed after scores are in. `docs/prereg_draft.md` (copied from the
Phase-1 tarball) stays a draft. This file is the protocol that was actually run.

## Question

Is in-context retrieval in Qwen3.5-0.8B limited enough, relative to Qwen3.5-2B
or to a dense model of matched size, that a capacity-versus-addressing study
(candidate C1) has a premise? The check is descriptive. It is not the
confirmatory experiment in the draft.

## Models

Loaded with `transformers` 5.24.1, `torch` 2.15.0+cpu, dtype bfloat16,
`attn_implementation="sdpa"`. Revisions are the Hub commit SHAs:

| key | repo | revision | role |
|---|---|---|---|
| qwen35-0.8b | Qwen/Qwen3.5-0.8B | `2fc06364715b967f1860aea9cf38778875588b17` | primary hybrid |
| qwen35-2b | Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` | sibling hybrid |
| qwen3-0.6b | Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | matched-size dense |
| qwen3-1.7b | Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | extra dense control, not in the gate |

The loader aborts if `config._commit_hash` disagrees with the pin.
Qwen3.5-0.8B and Qwen3.5-2B share a tokenizer. Qwen3-0.6B and Qwen3-1.7B share
a different one. Prompts are packed separately for each tokenizer so every
model is filled to the same RULER length budget.

## Tasks and generators

Official NVIDIA/RULER generators, commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`
(`https://github.com/NVIDIA/RULER`, main, 2026-11-03). Vendored under
`third_party/nvidia_ruler/` (Apache-2.0). `scripts/prepare_ruler.py` calls
`scripts/data/prepare.py` with `--model_template_type base` and
`--random_seed 1000`. The only local edit in that file is `sys.executable`
instead of `python`, so the project venv is used. Task arguments are the
upstream `scripts/synthetic.yaml` entries:

| task | upstream args | in the gate |
|---|---|---|
| `niah_multikey_3` | needle haystack, uuid key and value, 1 key / 1 value / 1 query | yes |
| `niah_multivalue` | essay haystack, 1 word key, 4 number values | yes |
| `niah_multiquery` | essay haystack, 4 queries (the generator raises `num_needle_k` to 4) | yes |
| `vt` | noise haystack, 1 chain, 4 hops, with the upstream one-shot example | yes |
| `niah_single_1` | noise haystack, 1 word key, 1 number value | no |
| `qa_1` | SQuAD v2 dev, official document-stuffing generator | no |

Generation budgets are the upstream `tokens_to_generate`: 128 (NIAH), 30 (VT),
32 (QA). A length of 4K / 8K / 16K means RULER `max_seq_length` of 4096 / 8192 /
16384, which **includes** that generation budget. The model is called with the
tokenizer's default special-token handling and **without** a chat template.
The prompt string is `input + answer_prefix`, which is what
`scripts/pred/call_api.py` sends.

Seed 1000 is the draft's development seed. It is disjoint from the exploratory
diagnostic (that script used seed 0 and a different generator). Seed 2000 is
the draft's confirmatory seed and is not used here.

The essay haystack is the 49 Paul Graham essays in
`gkamradt/LLMTest_NeedleInAHaystack` at `021385d68d3202e37893e9d3cd29011c569abe30`,
concatenated in filename order. Text sha256
`43f7b0618626c4f2757d7e2b05327154d2782e6d0cac01d6595636d32a777869`.
SQuAD is `dev-v2.0.json` from `https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json`,
sha256 `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`.
Hashes are checked before generation. Prepared JSONL is not committed (it is
large and regenerable). `data/ruler/MANIFEST.json` records each file's sha256.

## Decoding and scoring

Greedy decoding (`do_sample=False`), cache on. The score is the RULER metric:
`string_match_all` for NIAH and variable tracking (fraction of gold strings
contained in the prediction, case-insensitive), `string_match_part` for QA
(any gold string). Non-printable characters are mapped the way
`scripts/eval/evaluate.py` maps them. Per-item scores in `[0, 1]` are stored.
The official percent is `round(mean * 100, 2)`.

## Aggregate and gate

Multi-item aggregate at a length = unweighted mean of the four gate-task
accuracies. A model/length is complete only when all four tasks have at least
one scored item.

C1 **proceeds** if, at 8192 or at 16384, the aggregate for Qwen3.5-0.8B is at
least 10 percentage points below Qwen3.5-2B **or** at least 10 percentage
points below Qwen3-0.6B. The 10-point rule uses the point estimate. 95%
bootstrap CIs (10_000 resamples, seed 0) are reported for every cell, for the
aggregate, and for each difference. The 0.8B-versus-2B difference is a paired
bootstrap (shared item index, same tokenizer). The 0.8B-versus-0.6B difference
is unpaired (different tokenizers, so the strings differ). Wilson intervals
are added for cells whose scores are all 0 or 1.

Qwen3-1.7B is reported and does not enter the rule. 4K does not enter the rule.
NIAH-single and QA do not enter the rule.

If every comparison is missing data, the verdict is `INCOMPLETE`. If at least
one complete comparison meets the threshold, the verdict is `GO`. Otherwise
`NO-GO`, and C1 stops.

## Restart and what is stored

`results/stage0/items/<model_key>.jsonl` is append-only. A record with
`status=ok` for `(task, length, index)` is skipped on the next launch.
Errors are stored and retried. Each ok record has the prediction, the gold
strings, the score, token counts, wall-clock seconds, and the sha256 of the
prompt. Model weights are not committed.

Target `n` is 100 per cell. The realized `n` is whatever the machine finished.
The schedule runs every gate task at 8K for the 0.8B, then the 0.6B, then the
2B, then the 1.7B, then the same at 16K, then 4K, then NIAH-single and QA.
That order fills the gate before the extra tasks.

## Kernels

`flash-linear-attention` and `causal-conv1d` are CUDA kernels. This machine
has no GPU. The run uses the PyTorch fallbacks inside transformers 5.24.1
(`torch_chunk_gated_delta_rule`, `torch_recurrent_gated_delta_rule`,
`causal_conv1d_fn`). Throughput is recorded in `results/stage0/throughput.json`
and in the per-item `sec` field.
