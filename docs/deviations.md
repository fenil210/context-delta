# Deviations from `docs/prereg_draft.md`

Logged before Stage-0 scores were computed, except where a later entry says
otherwise. The draft is not frozen. These are the places the run differs from
that draft or from `docs/phase0_resources.md`.

1. **Machine.** Phase 0 measured 8 vCPU. This run is a 4-vCPU guest with no
   GPU. Counts are in `results/stage0/hardware.json` once the probe has been
   written. The draft's "8-vCPU Xeon AMX" system line does not describe this
   process.
2. **Qwen3-1.7B** is evaluated because the task asks for it. The gate still
   uses only Qwen3.5-2B and Qwen3-0.6B, which is what the draft and the task
   both say.
3. **Essay haystack.** Upstream RULER also scrapes `paulgraham.com` at
   download time. Those pages change. This run uses the 49 essays already
   stored in `gkamradt/LLMTest_NeedleInAHaystack` at commit
   `021385d68d3202e37893e9d3cd29011c569abe30`, which is the other half of the
   upstream downloader, pinned. The generator, insertion rule, and templates
   are the upstream script. Needle and noise tasks do not use the essays.
4. **BABILong qa1–qa5** is not in this run. The task asked for RULER QA where
   feasible. That task is `qa_1` (SQuAD), prepared by the upstream QA
   generator. It is not part of the gate.
5. **Seed.** Stage 0 uses generator seed 1000, the draft's dev seed. Seed
   2000 is reserved for a confirmatory split and is not read. The Phase-1
   exploratory script used a different generator and seed 0.
6. **Sample size.** The target is n = 100 per cell. The draft's Stage-0 line
   is also n = 100. If the CPU budget stops the run early, the verdict uses
   the finished items and prints each n. That is the reporting rule for this
   run, not a change to the threshold.
7. **Kernels.** No GPU, so Gated DeltaNet runs on the PyTorch fallback. The
   draft already says "torch fallback on CPU".
8. **Length definition.** 4K / 8K / 16K are RULER `max_seq_length` values,
   including the generation budget. Input token counts are stored per item.
9. **Run order (2026-12-01, before the gate was called).** The scored grid is
   filled 0.8B and 2B together, gate tasks only, 8K then 16K, n=50, then the
   dense control, then a higher n and the 4K / single-needle cells. The gate
   rule itself is unchanged.
10. **Think-block budget.** Qwen3.5-2B, on the RULER base prompt, opened
    `<think>` and used the entire official NIAH budget of 128 tokens inside
    that block, so the answer was never scored. If a generation opens
    `<think>` and has not closed it by the official budget, decoding continues
    until `</think>` plus 64 tokens, or 1024 new tokens, whichever comes first.
    Generations that never open `<think>` still stop at the official budget
    (or EOS). The same rule applies to every model. Rows cut off inside an
    unclosed think block are not kept.
