# Context Delta study protocol

**Status:** development. The synthetic pilots and the first hand-audited release pairs are for diagnosing the method and planning the sample. They are not confirmatory results.

## Question

When an authoritative document changes, can a small decoder with a sparse dependency layer answer questions that rely on the changed text as accurately as a strong stock decoder, while doing less work across a sequence of revisions?

There are two separate tests. Incremental and cold execution of the same graph model must agree. A slower or less accurate graph model can still pass that test, so it does not answer the research question.

## Data

- Use actual revisions of upstream documents. Store each upstream project, immutable revision, file checksum, source spans, and license. Release references and questions rather than vendoring source snapshots unless redistribution is permitted.
- Annotate the answer and its necessary evidence in both snapshots before inference. A second annotator should verify that both references support the label, record disagreement, and adjudicate without seeing model outputs. Document the reasons for exclusions.
- Pair changed-answer questions with unchanged questions from the same revision where possible. Label direct, cross-section, and no-longer-supported answers separately. Keep additions, deletions, and changes that redirect a dependency identifiable. A revised paragraph is not evidence of a changed answer by itself.
- Split by upstream project and document lineage, not by question. Keep related questions and their release histories together. Reserve an external, version-aware QA dataset for a secondary check only where both the original and revised evidence can be verified. Do not count an existing dataset's paraphrases as independent revisions.
- Freeze the test manifest and primary analysis before opening outputs. Set the sample size from a paired power calculation using development discordance and revision/project clustering. For scale, 30% discordance and an 8-point paired effect need roughly 360 independent pairs for 80% power at a two-sided 5% level before clustering; this is a planning calculation, not a sample-size claim.

## Comparisons

| System | What it tests |
|---|---|
| Stock decoder, current document | Fresh recompute; exact prefix reuse must give the same output within the declared numerical tolerances. |
| Stock, editable suffix | Place declared mutable sections at the end. Assign sections without looking at the test question or future edits. |
| Stock, appended patch | Same raw edit information, no corrected answer or gold dependency metadata. Include growth and compaction costs. |
| Current-text retrieval plus stock decoder | Strong lexical/dense candidate selection and reranking tuned only on development; use the same reader and context budget. Gold evidence is a diagnostic ceiling, not a baseline available at inference. |
| Cached blocks, with and without propagation | Match encoder, reader capacity, training data/budget, block order, and document information. The plain block reader must be able to combine evidence from multiple blocks. Include simple explicit links and the closest feasible learned-link reproduction. Run each model incrementally and from cold. |

Measure two hardware regimes if feasible, with each method compared on the same device. Use at least two backbone families before making a model-general claim. Do not make decisions from a comparison in which prompt order, training compute, or evidence differs without a matched control.

## Analysis

- Primary quality outcome: paired accuracy on changed, cross-section questions. Report stale pre-edit answers, correct abstention, false abstention, other errors, and unchanged-question regressions separately. Include before/after correctness and a closed-book control to identify answers the checkpoint may already know. Use auditable short-answer scoring; any multiple-choice result is secondary or explicitly marked as such.
- Primary systems outcome: total time from initial load of the document to the final answer after four successive revisions. Include tokenization, diffing, retrieval or graph work, cache allocation and copying, prefill, decode, and corrections compaction if used; report checkpoint loading separately. Also report one and sixteen revisions, TTFT, median and p95, and peak memory. Tune and compare timing arms on identical request sequences, with warmups and randomized execution order.
- Report paired uncertainty with resampling that preserves project/revision dependence. Keep per-project effects visible; do not hide them behind one aggregate. Use repeated timings and independent training seeds rather than treating queries as independent replicates of the training run.
- Publish the exact commands, code/data/checkpoint revisions, configurations, environment, seeds, per-case predictions, and the script that regenerates final tables. Keep development, test, and profiling outputs separate. Follow the [NeurIPS reproducibility checklist](https://neurips.cc/public/guides/PaperChecklist).

Before scaling, require the graph to recover held-back distant answers better than the matched no-graph reader, retain exact warm/cold behavior, and beat the fastest accuracy-matched stock design in total session cost. If only oracle links work, narrow the claim to documents with explicit dependencies. If simple retrieval or the mutable suffix wins, keep that result and do not claim an architectural gain.
