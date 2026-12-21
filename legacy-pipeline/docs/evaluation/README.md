# Evaluation and benchmark interpretation

Use this folder for measurement policy and the reasoning behind benchmark changes: leakage, population mismatch,
split design, uncertainty and how a result may be used. Executable benchmark definitions remain with the benchmark
code, and measurements remain in `results/`.

| Document | What it holds |
|---|---|
| [Rankers measurement review](rankers_review.md) | The 2 November 2026 findings on tier membership, realistic evaluation groups, selection bias and the final-slice policy. |
| [Raw-spectrum competition judge](competition-judge.md) | Frozen permitted views, complete final-SMILES populations, pinned organizer metric, class3 panels and scientific-readiness limits. |
| [Class-3 evaluation](class3-evaluation.md) | The 6 November 2026 class-3 tracks (novelty radius, PubChem time split, naturally-absent cohort), the standing exact-plus-r0.7 reporting rule, power, exposure and each panel's status. |

For commands and definitions, read the [benchmark README](../../benchmark/README.md) and
[rankers harness README](../../rankers/README.md). The [local experiment workflow](../workflows/experiments.md)
explains the versioned `lab evaluate` suites, paired comparisons and the separate completion and promotion outcomes.
The [hygiene records](../../results/benchmark/hygiene/README.md)
document leakage corrections. The [CASMI records](../../results/benchmark/casmi2022/README.md) describe that external
set and its recorded reads. A new workflow should reuse those policies rather than quietly redefining a reading.

[Knowledge map](../README.md)
