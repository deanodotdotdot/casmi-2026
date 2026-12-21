# The ranking variants on the evaluation datasets (evaluation_joint)

2026-11-13. Written by [`scripts/evaluation_refit.py`](scripts/evaluation_refit.py) from [`evaluation_joint.json`](evaluation_joint.json); the fits are [`fit_evidence_evaluation.json`](fit_evidence_evaluation.json) (`pipeline/isomer_rank/fit.py --population evaluation --evidence`) and, for the variants of 12 and 13 November, [`fit_tier1_evaluation.json`](fit_tier1_evaluation.json), [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) and [`fit_tier3_evaluation.json`](fit_tier3_evaluation.json).

**What changed.** Tier 1 keeps the weights fitted on the legacy dev tiers (the pipeline of notebook version 8). `joint_ana` is tier 3 on them: the fragment terms and the analogue term, each computed from tier 1's score alone over tier 1's first 100 candidates, their three weights fitted together inside each answer's same-formula, same-class candidates, on the natural-product development datasets (Enveda natural products, TIMS Bench plant standards, Public natural products); GNPS timsTOF stress is read and not fitted on. `mrr_frag_ana`, where it appears, is the tier 3 submitted on 13 November 2026 (notebook version 9): tier-1 weights chosen by MRR@25 on every development dataset, then each further weight fitted on the score before it. Every development molecule is read with weights fitted without its fold.

| variant | what the fit reads | a | λ | b | b_seen | f | l | an | molecules | mean log-probability of the answer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shipped | the legacy dev tiers (`weights.py`) | 2.0887 | 0.0143 | 24.8251 | | | | | 3,967 | |
| joint_frag | tier 2: its evidence weights fitted together inside the answer's formula and class, on the natural-product development datasets' molecules the ranker never saw (the count: comparison sets) | 2.0887 | 0.0143 | 24.8251 |  | 2.7476 | 0.5488 |  | 955 | -2.1293 (within its set) |
| joint_ana | tier 3: its evidence weights fitted together inside the answer's formula and class, on the natural-product development datasets' molecules the ranker never saw (the count: comparison sets) | 2.0887 | 0.0143 | 24.8251 |  | 2.3578 | 0.2871 | 3.1566 | 955 | -1.9047 (within its set) |
| mrr_frag_ana | tier 3: the development folds' molecules the ranker never saw whose answer is among their candidates | (its tier 1) |  |  |  |  |  | 9.4392 | 3,135 | -6.3287 |

The shipped variant reproduces the committed reading of the current pipeline: 12,185 molecules, places differing {'t1_nolib': 0, 't1_twins': 0, 't1_noref': 0}.

## The development folds (out of fold)

MRR@25 (hit@25 where named), shipped → variant (the paired difference [95 % interval]).

**Enveda natural products, joint_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.805 → 0.809 (+0.004 [-0.009, +0.019]) | 0.657 → 0.659 (+0.002 [-0.020, +0.025]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| the ranker never saw | 168 | 0.805 → 0.809 (+0.004 [-0.009, +0.019]) | 0.657 → 0.659 (+0.002 [-0.020, +0.025]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**Enveda natural products, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.805 → 0.824 (+0.019 [+0.004, +0.038]) | 0.657 → 0.725 (+0.068 [+0.030, +0.106]) | 0.964 → 0.976 (+0.012 [+0.000, +0.030]) |
| the ranker never saw | 168 | 0.805 → 0.824 (+0.019 [+0.004, +0.038]) | 0.657 → 0.725 (+0.068 [+0.030, +0.106]) | 0.964 → 0.976 (+0.012 [+0.000, +0.030]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**Enveda natural products, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.805 → 0.856 (+0.051 [+0.027, +0.081]) | 0.657 → 0.857 (+0.199 [+0.151, +0.249]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| the ranker never saw | 168 | 0.805 → 0.856 (+0.051 [+0.027, +0.081]) | 0.657 → 0.857 (+0.199 [+0.151, +0.249]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**TIMS Bench plant standards, joint_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.882 → 0.882 (+0.000 [+0.000, +0.000]) | 0.680 → 0.684 (+0.004 [-0.004, +0.015]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.882 → 0.882 (+0.000 [+0.000, +0.000]) | 0.680 → 0.684 (+0.004 [-0.004, +0.015]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**TIMS Bench plant standards, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.882 → 0.882 (+0.000 [-0.088, +0.088]) | 0.680 → 0.716 (+0.035 [-0.088, +0.157]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.882 → 0.882 (+0.000 [-0.088, +0.088]) | 0.680 → 0.716 (+0.035 [-0.088, +0.157]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**TIMS Bench plant standards, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.882 → 0.971 (+0.088 [+0.000, +0.176]) | 0.680 → 0.912 (+0.231 [+0.069, +0.384]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.882 → 0.971 (+0.088 [+0.000, +0.176]) | 0.680 → 0.912 (+0.231 [+0.069, +0.384]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, joint_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.682 → 0.688 (+0.006 [+0.002, +0.009]) | 0.617 → 0.628 (+0.011 [+0.005, +0.017]) | 0.935 → 0.931 (-0.004 [-0.008, -0.001]) |
| the ranker never saw | 844 | 0.621 → 0.628 (+0.007 [+0.001, +0.013]) | 0.479 → 0.491 (+0.011 [+0.000, +0.024]) | 0.894 → 0.892 (-0.002 [-0.009, +0.005]) |
| never seen, no reference spectrum left, reachable | 34 | 0.461 → 0.474 (+0.013 [-0.006, +0.033]) | 0.496 → 0.509 (+0.013 [-0.006, +0.033]) | 0.882 → 0.882 (+0.000 [+0.000, +0.000]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.682 → 0.708 (+0.025 [+0.019, +0.032]) | 0.617 → 0.664 (+0.047 [+0.037, +0.056]) | 0.935 → 0.936 (+0.001 [-0.004, +0.005]) |
| the ranker never saw | 844 | 0.621 → 0.659 (+0.038 [+0.028, +0.049]) | 0.479 → 0.551 (+0.072 [+0.054, +0.090]) | 0.894 → 0.900 (+0.006 [-0.005, +0.015]) |
| never seen, no reference spectrum left, reachable | 34 | 0.461 → 0.485 (+0.023 [-0.020, +0.065]) | 0.496 → 0.519 (+0.023 [-0.020, +0.065]) | 0.882 → 0.912 (+0.029 [+0.000, +0.088]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.682 → 0.717 (+0.034 [+0.027, +0.042]) | 0.617 → 0.697 (+0.079 [+0.068, +0.090]) | 0.935 → 0.931 (-0.004 [-0.009, +0.001]) |
| the ranker never saw | 844 | 0.621 → 0.682 (+0.061 [+0.046, +0.075]) | 0.479 → 0.619 (+0.140 [+0.118, +0.161]) | 0.894 → 0.893 (-0.001 [-0.013, +0.009]) |
| never seen, no reference spectrum left, reachable | 34 | 0.461 → 0.501 (+0.039 [-0.019, +0.112]) | 0.496 → 0.535 (+0.039 [-0.019, +0.112]) | 0.882 → 0.882 (+0.000 [-0.088, +0.088]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**GNPS timsTOF stress, joint_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.649 → 0.654 (+0.005 [+0.004, +0.006]) | 0.664 → 0.683 (+0.020 [+0.017, +0.022]) | 0.710 → 0.712 (+0.002 [+0.001, +0.003]) |
| the ranker never saw | 2,341 | 0.443 → 0.448 (+0.004 [+0.002, +0.007]) | 0.440 → 0.464 (+0.024 [+0.019, +0.029]) | 0.504 → 0.507 (+0.003 [+0.000, +0.006]) |
| never seen, no reference spectrum left, reachable | 138 | 0.309 → 0.346 (+0.037 [+0.014, +0.063]) | 0.358 → 0.399 (+0.041 [+0.017, +0.068]) | 0.645 → 0.652 (+0.007 [-0.029, +0.043]) |
| never seen, PubChem-only answer | 500 | 0.711 → 0.730 (+0.019 [+0.011, +0.028]) | 0.532 → 0.574 (+0.042 [+0.030, +0.054]) | 0.846 → 0.856 (+0.010 [+0.000, +0.022]) |

**GNPS timsTOF stress, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.649 → 0.661 (+0.012 [+0.010, +0.014]) | 0.664 → 0.716 (+0.052 [+0.047, +0.056]) | 0.710 → 0.714 (+0.004 [+0.003, +0.006]) |
| the ranker never saw | 2,341 | 0.443 → 0.458 (+0.015 [+0.011, +0.019]) | 0.440 → 0.531 (+0.090 [+0.082, +0.099]) | 0.504 → 0.510 (+0.007 [+0.003, +0.011]) |
| never seen, no reference spectrum left, reachable | 138 | 0.309 → 0.405 (+0.097 [+0.063, +0.134]) | 0.358 → 0.447 (+0.088 [+0.051, +0.128]) | 0.645 → 0.717 (+0.072 [+0.036, +0.116]) |
| never seen, PubChem-only answer | 500 | 0.711 → 0.753 (+0.042 [+0.029, +0.055]) | 0.532 → 0.621 (+0.089 [+0.070, +0.111]) | 0.846 → 0.874 (+0.028 [+0.014, +0.044]) |

**GNPS timsTOF stress, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.649 → 0.672 (+0.023 [+0.020, +0.026]) | 0.664 → 0.753 (+0.089 [+0.084, +0.095]) | 0.710 → 0.714 (+0.004 [+0.002, +0.006]) |
| the ranker never saw | 2,341 | 0.443 → 0.466 (+0.023 [+0.018, +0.029]) | 0.440 → 0.575 (+0.135 [+0.123, +0.147]) | 0.504 → 0.510 (+0.007 [+0.002, +0.012]) |
| never seen, no reference spectrum left, reachable | 138 | 0.309 → 0.440 (+0.131 [+0.089, +0.178]) | 0.358 → 0.482 (+0.124 [+0.078, +0.171]) | 0.645 → 0.710 (+0.065 [+0.015, +0.116]) |
| never seen, PubChem-only answer | 500 | 0.711 → 0.769 (+0.058 [+0.042, +0.076]) | 0.532 → 0.658 (+0.126 [+0.100, +0.153]) | 0.846 → 0.878 (+0.032 [+0.014, +0.050]) |

## The external check (read once)

MRR@25 (hit@25 where named), shipped → variant (the paired difference [95 % interval]).

**CASMI 2022 transfer, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 468 | 0.343 → 0.395 (+0.052 [+0.038, +0.067]) | 0.329 → 0.380 (+0.050 [+0.035, +0.067]) | 0.669 → 0.716 (+0.047 [+0.026, +0.070]) |
| the ranker never saw | 396 | 0.264 → 0.321 (+0.058 [+0.041, +0.075]) | 0.265 → 0.324 (+0.060 [+0.043, +0.078]) | 0.626 → 0.679 (+0.053 [+0.028, +0.078]) |
| never seen, no reference spectrum left, reachable | 373 | 0.232 → 0.294 (+0.061 [+0.045, +0.079]) | 0.239 → 0.300 (+0.061 [+0.043, +0.079]) | 0.614 → 0.670 (+0.056 [+0.029, +0.083]) |
| never seen, PubChem-only answer | 201 | 0.177 → 0.231 (+0.054 [+0.034, +0.074]) | 0.177 → 0.231 (+0.054 [+0.034, +0.075]) | 0.483 → 0.552 (+0.070 [+0.030, +0.114]) |

**CASMI 2017, joint_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 164 | 0.657 → 0.702 (+0.045 [+0.021, +0.071]) | 0.399 → 0.502 (+0.103 [+0.064, +0.142]) | 0.927 → 0.921 (-0.006 [-0.037, +0.018]) |
| the ranker never saw | 49 | 0.489 → 0.563 (+0.074 [+0.025, +0.136]) | 0.271 → 0.409 (+0.138 [+0.072, +0.214]) | 0.878 → 0.878 (+0.000 [-0.082, +0.082]) |
| never seen, no reference spectrum left, reachable | 20 | 0.236 → 0.318 (+0.082 [+0.010, +0.184]) | 0.265 → 0.350 (+0.084 [+0.011, +0.186]) | 0.850 → 0.800 (-0.050 [-0.250, +0.100]) |
| never seen, PubChem-only answer | 4 | 0.096 → 0.246 (+0.150 [+0.017, +0.283]) | 0.096 → 0.246 (+0.150 [+0.017, +0.283]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

