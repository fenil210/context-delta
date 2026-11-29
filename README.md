# Context Delta

Can a small language model follow a real document revision without rebuilding all of its cached context?

The repository contains a reproducible **development benchmark**, not a trained Context Delta model or a paper result. The first cases use actual CPython, Node.js, and Go release documents. The manifest pins upstream commits, file checksums, evidence line ranges, questions, and labels. Related questions share a revision group. The corpus is development-only and must not be used as a held-out test set.

## Reproduce the development baseline

Python 3.12 on CPU is the reference setup. Run these commands from the repository root. The first model run downloads the pinned model and tokenizer; source and model downloads are not part of any measured results.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .

bench() {
  context-delta-revisions --manifest datasets/dev/release-revisions.json \
    --sources runs/release-sources "$@"
}
bench fetch
bench run --model-size 0.6 --output runs/release-06
bench run --model-size 1.7 --output runs/release-17
bench report --output runs/release-06
bench report --output runs/release-17
python -m unittest discover -s tests
```

After fetching, `bench validate` verifies the cached sources without network access. Run one process per output directory. Reuse the same command to resume a partial run with complete JSONL rows. Resume and scoring reject rows that do not match the saved run, prompt, or logits. Reports require every trial. If a write was interrupted mid-row, back up the file and remove only the incomplete final line before resuming. The manifest and raw predictions remain in the run directory. Neither model weights nor copies of upstream documents go in Git.

The four comparisons are the original document, the revised document, the original plus a generated diff, and no document. Scoring distinguishes an exact stale answer from other errors, unchanged questions from changed questions, and knowing the new answer from getting **both** versions right. This forced-choice development run does not measure end-to-end latency or establish an architecture gain.

## Repository layout

- `datasets/dev/`: source pins and annotated questions. Includes line ranges, not upstream text.
- `src/context_delta/`: source validation, experiment runners, and scoring.
- `tests/`: checks for source and scoring contracts.
- `docs/`: [study protocol](docs/study.md) and [pilot experiments](docs/pilots.md).
- `runs/`: ignored local sources, manifests, and outputs.

The study protocol defines the held-out evaluation and the conditions under which a graph model is worth building. The earlier synthetic and exact-prefix commands are retained in the pilot notes.
