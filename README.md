# Context Delta

Can a small language model update its interpretation of a document without reading the whole document again?

This repository starts with a baseline, not a proposed model. It measures what happens when Qwen3-0.6B sees a revised document versus the original plus an explicit correction. The original document is a control: if the model cannot answer it correctly, a wrong answer after editing is harder to interpret.

The [study protocol](docs/study.md) defines how development checks differ from the held-out evaluation.

## Run the pilot

Python 3.12 on CPU was used for the first run. The runner downloads the pinned Qwen checkpoint on first use.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m context_delta.run --output runs/pilot
python -m unittest discover -s tests
```

Use the same command and output directory to resume. The runner refuses to mix runs with different settings, source, or environments. Each run saves a manifest, per-case predictions and timing in JSONL, and a summary. Model weights and generated results do not go in Git.

## What it measures

Four synthetic edit types: a direct replacement, a replacement referred to later in the document, a deletion, and an edit unrelated to the question. Each case has a generated answer key and shuffled choices. The model picks from the next-token logits for A, B, and C after a fixed assistant-side `Answer:` prefix; there is no model-based judge. Pass `--answer-format letter` to score the first assistant token instead. “Stale” means the answer is the exact pre-edit value when the gold answer changed.

Forward time includes a fresh CPU pass over the prompt. It excludes tokenization, download, model initialization, and output generation. The appended correction arm does **not** reuse a prefix cache here; its timing is not a comparison against a cached correction. Defaults are a smoke-sized synthetic pilot, not a held-out benchmark or evidence that an architectural change is needed.

## Exact-prefix timing control

```sh
python -m context_delta.prefix --output runs/prefix.jsonl
```

This separate probe starts with the original prompt's KV cache, reuses the longest unchanged token prefix, and reruns the remaining tokens. It checks the resulting next-token logits against a fresh forward. The first JSONL line records the configuration; later lines hold matched timings, reused-token counts, and max logit error. The warm timing includes building the cache view and forwarding the suffix, not building the original cache, tokenization, or answer generation. Run the probe on an idle machine for timing comparisons.

Before evaluating a new architecture, measure end-to-end latency and check that results generalize to documents and edit templates absent from development.

## Qualify the reader before testing edits

```sh
python -m context_delta.qualify --model-size 0.6 --output runs/qualify-06
python -m context_delta.qualify --model-size 1.7 --output runs/qualify-17
```

The same 16 answer keys are tested with a direct lookup and with a two-hop lookup. For the two-hop question, the records are either adjacent or separated by unrelated text. None of these documents has been edited. A configuration must get at least 13 of 16 distant questions right before it is used to judge edit failures on this task. This is a synthetic development gate, not a general reasoning benchmark. The 0.6B run uses FP32 and the 1.7B run uses BF16, so the comparison does not isolate model size.

## References

[PatchKV](https://arxiv.org/abs/2609.26219) and [Models Take Notes at Prefill](https://arxiv.org/abs/2606.17107) study stale states after edits. [SMem](https://arxiv.org/abs/2609.32395) establishes exact editing for block-local memory, and [CEPE](https://arxiv.org/abs/2402.16617) shows how chunkwise encoding can be added to a frozen decoder. [KVLink](https://github.com/UCSB-NLP-Chang/KVLink) and [LongBench](https://github.com/THUDM/LongBench) are references for recording checkpoint provenance and retaining predictions separately from scoring.
