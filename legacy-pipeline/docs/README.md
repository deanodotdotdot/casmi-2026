# Knowledge map

Start with [AGENTS.md](../AGENTS.md), the short entry point, and [POLICY.md](../POLICY.md), the single current policy.
Use the relevant package README for its commands. This directory explains how to operate the
project, why its components were designed as they were, and what earlier sessions learned.

## Where to look

| Level | Folder | What it holds |
|---|---|---|
| Startup | [agents/](agents/README.md) | Manager and independent-agent startup procedures, both applying the same policy. |
| How to work | [workflows/](workflows/README.md) | Repeatable setup and experiment procedures, with their prerequisites and verification steps. |
| Design and decisions | [rankers/](rankers/README.md) | The spectrum/structure ranker's design, training plans and dated decisions. |
| Design and decisions | [merges/](merges/README.md) | Combining library search, candidate ranking, priors and reranking into a prediction. “Merge” here means combining prediction methods. |
| Design and decisions | [pipeline-refactor/](pipeline-refactor/README.md) | Expanding the candidate molecule pool, synthetic spectra, and shared terminology for molecular structures. |
| Measurement | [evaluation/](evaluation/README.md) | Benchmark interpretation, leakage findings, validation policy and the reasoning behind evaluation changes. |
| Historical context | [handoff/](handoff/README.md) | Dated session snapshots and briefs for continuing a particular task. |

## Current behavior and supporting evidence

Package documentation stays next to its code: [benchmark](../benchmark/README.md), [ranker](../ranker/README.md),
[rankers harness](../rankers/README.md) and [Kaggle deployment](../deploy/README.md). Raw-data provenance and rules
are indexed in [data/README.md](../../data/README.md); current requirements live in POLICY.md. Measurements, run manifests and outcomes stay under `results/`, including
[cleaning](../../results/clean/README.md), [pool coverage](../results/pool/README.md), [ranker runs](../results/ranker/README.md),
[merge experiments](../results/merge/README.md) and [Kaggle submissions](../results/kaggle/README.md).

The champion is our best-scoring Kaggle submission ([POLICY.md](../POLICY.md)). The
[raw competition judge](evaluation/competition-judge.md) and [training lineage and diagnostics](evaluation/competition-lineage.md)
are evidence for retrieval and generation changes; they gate neither a submission nor the champion
([POLICY.md](../POLICY.md#before-a-kaggle-submission)). The judge compares complete submissions;
the legacy table evaluator remains a fast screen. A passing mechanical check does not establish class3 transfer to
new chemistry. Retained evaluation evidence records which populations and training exposures remain unverified.
The [manager decision workflow](evaluation/competition-decisions.md) covers frozen objectives, historical replay,
and future confirmation reads, with an executable recipe generated for the current checkout.

A handoff or prompt records the state and authorization of its original session; it is not a new instruction to
repeat training, read a held-out set or submit to Kaggle. Check its date and subsequent decisions against the current
code, package documentation and the user's current instructions. Design documents retain their dated amendments;
an implementation plan may describe a proposal that was later rejected.

## Adding or moving knowledge

- Put a repeatable procedure in `workflows/`, a component design in its topic folder, a measurement policy in
  `evaluation/`, and a session snapshot in `handoff/`.
- Give a new document a descriptive title, its date or status where relevant, and links to its prerequisites and
  evidence. Add it to the folder's README. Keep instructions for running a package in that package's README.
- Link measured claims to a committed result or the script that produced them. Keep run outputs in `results/`
  rather than copying them into a second knowledge store.
- Update live documentation links and code comments when moving a document. Original model/configuration JSON,
  registration text that reproduces it, and recorded logs retain historical paths so their bytes and recorded hashes
  remain unchanged. The moved documents
  keep their basenames and are listed in the folder indexes above.
