# The ranking variants on the evaluation datasets (organism_prior)

2026-11-13. Written by [`scripts/evaluation_refit.py`](scripts/evaluation_refit.py) from [`organism_prior.json`](organism_prior.json); the fits are [`fit_evidence_evaluation.json`](fit_evidence_evaluation.json) (`pipeline/isomer_rank/fit.py --population evaluation --evidence`) and, for the variants of 12 and 13 November, [`fit_tier1_evaluation.json`](fit_tier1_evaluation.json), [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) and [`fit_tier3_evaluation.json`](fit_tier3_evaluation.json).

**What changed.** Tier 1 keeps the weights fitted on the legacy dev tiers (the pipeline of notebook version 8). `joint_ana` is tier 3 on them: the fragment terms and the analogue term, each computed from tier 1's score alone over tier 1's first 100 candidates, their three weights fitted together inside each answer's same-formula, same-class candidates, on the natural-product development datasets (Enveda natural products, TIMS Bench plant standards, Public natural products); GNPS timsTOF stress is read and not fitted on. `mrr_frag_ana`, where it appears, is the tier 3 submitted on 13 November 2026 (notebook version 9): tier-1 weights chosen by MRR@25 on every development dataset, then each further weight fitted on the score before it. Every development molecule is read with weights fitted without its fold.

| variant | what the fit reads | a | λ | b | b_seen | f | l | an | molecules | mean log-probability of the answer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shipped | the legacy dev tiers (`weights.py`) | 2.0887 | 0.0143 | 24.8251 | | | | | 3,967 | |
| joint_ana | tier 3: its evidence weights fitted together inside the answer's formula and class, on the natural-product development datasets' molecules the ranker never saw (the count: comparison sets) | 2.0887 | 0.0143 | 24.8251 |  | 2.3578 | 0.2871 | 3.1566 | 955 | -1.9047 (within its set) |

## The development folds (out of fold)

MRR@25 (hit@25 where named), joint_ana → variant (the paired difference [95 % interval]).

**Enveda natural products, organisms_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.824 → 0.866 (+0.042 [+0.019, +0.066]) | 0.725 → 0.862 (+0.137 [+0.099, +0.176]) | 0.976 → 0.988 (+0.012 [+0.000, +0.030]) |
| the ranker never saw | 168 | 0.824 → 0.866 (+0.042 [+0.019, +0.066]) | 0.725 → 0.862 (+0.137 [+0.099, +0.176]) | 0.976 → 0.988 (+0.012 [+0.000, +0.030]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable, annotated answer | 0 | – | – | – |

**TIMS Bench plant standards, organisms_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.882 → 0.971 (+0.088 [+0.000, +0.176]) | 0.716 → 0.902 (+0.186 [+0.088, +0.304]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.882 → 0.971 (+0.088 [+0.000, +0.176]) | 0.716 → 0.902 (+0.186 [+0.088, +0.304]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |
| never seen, no reference spectrum left, reachable, annotated answer | 0 | – | – | – |

**Public natural products, organisms_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.708 → 0.711 (+0.004 [-0.003, +0.010]) | 0.664 → 0.682 (+0.018 [+0.009, +0.028]) | 0.936 → 0.944 (+0.007 [+0.003, +0.012]) |
| the ranker never saw | 844 | 0.659 → 0.678 (+0.019 [+0.008, +0.031]) | 0.551 → 0.614 (+0.063 [+0.046, +0.082]) | 0.900 → 0.915 (+0.014 [+0.005, +0.025]) |
| never seen, no reference spectrum left, reachable | 34 | 0.485 → 0.538 (+0.053 [+0.012, +0.100]) | 0.519 → 0.558 (+0.038 [-0.016, +0.091]) | 0.912 → 0.912 (+0.000 [+0.000, +0.000]) |
| never seen, PubChem-only answer | 0 | – | – | – |
| never seen, no reference spectrum left, reachable, annotated answer | 34 | 0.485 → 0.538 (+0.053 [+0.012, +0.100]) | 0.519 → 0.558 (+0.038 [-0.016, +0.091]) | 0.912 → 0.912 (+0.000 [+0.000, +0.000]) |

**GNPS timsTOF stress, organisms_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.661 → 0.663 (+0.002 [+0.001, +0.004]) | 0.716 → 0.722 (+0.006 [+0.004, +0.008]) | 0.714 → 0.716 (+0.002 [+0.001, +0.003]) |
| the ranker never saw | 2,341 | 0.458 → 0.466 (+0.008 [+0.004, +0.011]) | 0.531 → 0.548 (+0.017 [+0.012, +0.023]) | 0.510 → 0.516 (+0.006 [+0.003, +0.009]) |
| never seen, no reference spectrum left, reachable | 138 | 0.405 → 0.410 (+0.004 [-0.007, +0.017]) | 0.447 → 0.447 (+0.001 [-0.013, +0.014]) | 0.717 → 0.717 (+0.000 [+0.000, +0.000]) |
| never seen, PubChem-only answer | 500 | 0.753 → 0.754 (+0.001 [-0.003, +0.005]) | 0.621 → 0.624 (+0.003 [-0.004, +0.009]) | 0.874 → 0.874 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable, annotated answer | 32 | 0.510 → 0.520 (+0.010 [-0.003, +0.033]) | 0.632 → 0.626 (-0.006 [-0.048, +0.032]) | 0.812 → 0.812 (+0.000 [+0.000, +0.000]) |

## The external check (read once)

MRR@25 (hit@25 where named), joint_ana → variant (the paired difference [95 % interval]).

**CASMI 2022 transfer, organisms_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 468 | 0.395 → 0.403 (+0.008 [-0.003, +0.019]) | 0.380 → 0.389 (+0.010 [-0.003, +0.024]) | 0.716 → 0.746 (+0.030 [+0.015, +0.045]) |
| the ranker never saw | 396 | 0.321 → 0.330 (+0.009 [-0.004, +0.021]) | 0.324 → 0.329 (+0.004 [-0.009, +0.018]) | 0.679 → 0.712 (+0.033 [+0.018, +0.051]) |
| never seen, no reference spectrum left, reachable | 373 | 0.294 → 0.302 (+0.009 [-0.004, +0.021]) | 0.300 → 0.306 (+0.006 [-0.007, +0.019]) | 0.670 → 0.702 (+0.032 [+0.016, +0.051]) |
| never seen, PubChem-only answer | 201 | 0.231 → 0.230 (-0.001 [-0.010, +0.008]) | 0.231 → 0.231 (-0.001 [-0.011, +0.008]) | 0.552 → 0.577 (+0.025 [+0.005, +0.045]) |
| never seen, no reference spectrum left, reachable, annotated answer | 172 | 0.367 → 0.387 (+0.020 [-0.005, +0.046]) | 0.380 → 0.395 (+0.015 [-0.011, +0.041]) | 0.808 → 0.849 (+0.041 [+0.012, +0.070]) |

**CASMI 2017, organisms_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 164 | 0.702 → 0.726 (+0.023 [-0.001, +0.050]) | 0.502 → 0.526 (+0.024 [-0.017, +0.066]) | 0.921 → 0.921 (+0.000 [-0.024, +0.024]) |
| the ranker never saw | 49 | 0.563 → 0.549 (-0.014 [-0.055, +0.016]) | 0.409 → 0.396 (-0.013 [-0.068, +0.038]) | 0.878 → 0.857 (-0.020 [-0.082, +0.041]) |
| never seen, no reference spectrum left, reachable | 20 | 0.318 → 0.350 (+0.032 [+0.008, +0.060]) | 0.350 → 0.356 (+0.006 [-0.063, +0.058]) | 0.800 → 0.850 (+0.050 [+0.000, +0.150]) |
| never seen, PubChem-only answer | 4 | 0.246 → 0.249 (+0.003 [+0.000, +0.007]) | 0.246 → 0.249 (+0.003 [+0.000, +0.007]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable, annotated answer | 16 | 0.336 → 0.375 (+0.039 [+0.010, +0.073]) | 0.376 → 0.383 (+0.007 [-0.075, +0.072]) | 0.750 → 0.812 (+0.062 [+0.000, +0.188]) |

