# The ranking variants on the evaluation datasets (evaluation_joint_against_submitted)

2026-11-13. Written by [`scripts/evaluation_refit.py`](scripts/evaluation_refit.py) from [`evaluation_joint_against_submitted.json`](evaluation_joint_against_submitted.json); the fits are [`fit_evidence_evaluation.json`](fit_evidence_evaluation.json) (`pipeline/isomer_rank/fit.py --population evaluation --evidence`) and, for the variants of 12 and 13 November, [`fit_tier1_evaluation.json`](fit_tier1_evaluation.json), [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) and [`fit_tier3_evaluation.json`](fit_tier3_evaluation.json).

**What changed.** Tier 1 keeps the weights fitted on the legacy dev tiers (the pipeline of notebook version 8). `joint_ana` is tier 3 on them: the fragment terms and the analogue term, each computed from tier 1's score alone over tier 1's first 100 candidates, their three weights fitted together inside each answer's same-formula, same-class candidates, on the natural-product development datasets (Enveda natural products, TIMS Bench plant standards, Public natural products); GNPS timsTOF stress is read and not fitted on. `mrr_frag_ana`, where it appears, is the tier 3 submitted on 13 November 2026 (notebook version 9): tier-1 weights chosen by MRR@25 on every development dataset, then each further weight fitted on the score before it. Every development molecule is read with weights fitted without its fold.

| variant | what the fit reads | a | λ | b | b_seen | f | l | an | molecules | mean log-probability of the answer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shipped | the legacy dev tiers (`weights.py`) | 2.0887 | 0.0143 | 24.8251 | | | | | 3,967 | |
| mrr_frag_ana | tier 3: the development folds' molecules the ranker never saw whose answer is among their candidates | (its tier 1) |  |  |  |  |  | 9.4392 | 3,135 | -6.3287 |
| joint_ana | tier 3: its evidence weights fitted together inside the answer's formula and class, on the natural-product development datasets' molecules the ranker never saw (the count: comparison sets) | 2.0887 | 0.0143 | 24.8251 |  | 2.3578 | 0.2871 | 3.1566 | 955 | -1.9047 (within its set) |

## The development folds (out of fold)

MRR@25 (hit@25 where named), mrr_frag_ana → variant (the paired difference [95 % interval]).

**Enveda natural products, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.856 → 0.824 (-0.032 [-0.054, -0.013]) | 0.857 → 0.725 (-0.132 [-0.171, -0.094]) | 0.970 → 0.976 (+0.006 [+0.000, +0.018]) |
| the ranker never saw | 168 | 0.856 → 0.824 (-0.032 [-0.054, -0.013]) | 0.857 → 0.725 (-0.132 [-0.171, -0.094]) | 0.970 → 0.976 (+0.006 [+0.000, +0.018]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**TIMS Bench plant standards, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.971 → 0.882 (-0.088 [-0.176, +0.000]) | 0.912 → 0.716 (-0.196 [-0.314, -0.088]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.971 → 0.882 (-0.088 [-0.176, +0.000]) | 0.912 → 0.716 (-0.196 [-0.314, -0.088]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.717 → 0.708 (-0.009 [-0.014, -0.004]) | 0.697 → 0.664 (-0.032 [-0.040, -0.025]) | 0.931 → 0.936 (+0.005 [+0.000, +0.009]) |
| the ranker never saw | 844 | 0.682 → 0.659 (-0.023 [-0.033, -0.013]) | 0.619 → 0.551 (-0.068 [-0.083, -0.053]) | 0.893 → 0.900 (+0.007 [-0.004, +0.018]) |
| never seen, no reference spectrum left, reachable | 34 | 0.501 → 0.485 (-0.016 [-0.066, +0.015]) | 0.535 → 0.519 (-0.016 [-0.066, +0.015]) | 0.882 → 0.912 (+0.029 [+0.000, +0.088]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**GNPS timsTOF stress, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.672 → 0.661 (-0.011 [-0.013, -0.009]) | 0.753 → 0.716 (-0.038 [-0.041, -0.034]) | 0.714 → 0.714 (+0.000 [-0.001, +0.001]) |
| the ranker never saw | 2,341 | 0.466 → 0.458 (-0.008 [-0.013, -0.004]) | 0.575 → 0.531 (-0.044 [-0.053, -0.036]) | 0.510 → 0.510 (+0.000 [-0.004, +0.004]) |
| never seen, no reference spectrum left, reachable | 138 | 0.440 → 0.405 (-0.035 [-0.065, -0.004]) | 0.482 → 0.447 (-0.035 [-0.067, -0.004]) | 0.710 → 0.717 (+0.007 [-0.015, +0.036]) |
| never seen, PubChem-only answer | 500 | 0.769 → 0.753 (-0.016 [-0.027, -0.004]) | 0.658 → 0.621 (-0.036 [-0.055, -0.018]) | 0.878 → 0.874 (-0.004 [-0.016, +0.006]) |

## The external check (read once)

MRR@25 (hit@25 where named), mrr_frag_ana → variant (the paired difference [95 % interval]).

**CASMI 2022 transfer, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 468 | 0.399 → 0.395 (-0.004 [-0.017, +0.008]) | 0.393 → 0.380 (-0.013 [-0.028, +0.002]) | 0.714 → 0.716 (+0.002 [-0.017, +0.024]) |
| the ranker never saw | 396 | 0.327 → 0.321 (-0.006 [-0.020, +0.007]) | 0.334 → 0.324 (-0.010 [-0.026, +0.005]) | 0.677 → 0.679 (+0.003 [-0.020, +0.025]) |
| never seen, no reference spectrum left, reachable | 373 | 0.300 → 0.294 (-0.006 [-0.021, +0.009]) | 0.305 → 0.300 (-0.005 [-0.020, +0.011]) | 0.668 → 0.670 (+0.003 [-0.021, +0.027]) |
| never seen, PubChem-only answer | 201 | 0.269 → 0.231 (-0.039 [-0.059, -0.018]) | 0.273 → 0.231 (-0.042 [-0.063, -0.021]) | 0.602 → 0.552 (-0.050 [-0.085, -0.020]) |

**CASMI 2017, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 164 | 0.714 → 0.702 (-0.012 [-0.032, +0.006]) | 0.542 → 0.502 (-0.040 [-0.073, -0.009]) | 0.902 → 0.921 (+0.018 [-0.006, +0.049]) |
| the ranker never saw | 49 | 0.567 → 0.563 (-0.004 [-0.046, +0.039]) | 0.439 → 0.409 (-0.030 [-0.081, +0.020]) | 0.837 → 0.878 (+0.041 [+0.000, +0.102]) |
| never seen, no reference spectrum left, reachable | 20 | 0.383 → 0.318 (-0.065 [-0.135, -0.008]) | 0.413 → 0.350 (-0.064 [-0.134, -0.006]) | 0.750 → 0.800 (+0.050 [+0.000, +0.150]) |
| never seen, PubChem-only answer | 4 | 0.486 → 0.246 (-0.240 [-0.444, -0.036]) | 0.486 → 0.246 (-0.240 [-0.444, -0.036]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

