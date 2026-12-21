# The ranking variants on the evaluation datasets (evaluation_analogues)

2026-11-13. Written by [`scripts/evaluation_refit.py`](scripts/evaluation_refit.py) from [`evaluation_analogues.json`](evaluation_analogues.json); the fits are [`fit_tier1_evaluation.json`](fit_tier1_evaluation.json) and, for tier 2, [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) (`pipeline/isomer_rank/fit.py --population evaluation`).

**What changed.** The three weights of tier 1 (a on the formula score, λ on the literature counts, b on the ranker's cosine) were fitted on the legacy dev tiers. Here they are fitted on the development folds of the evaluation datasets (folds 0 to 4 of Enveda natural products, TIMS Bench plant standards, Public natural products and GNPS timsTOF stress), by the same conditional logistic regression, weighted to the same documentation mix, with `sim67`'s cosines. Every development molecule is read with weights fitted without its fold.

| variant | what the fit reads | a | λ | b | b_seen | f | l | an | molecules | mean log-probability of the answer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shipped | the legacy dev tiers (`weights.py`) | 2.0887 | 0.5 | 70.0 | | | | | 3,135 | |
| mrr_frag | tier 2: the development folds' molecules the ranker never saw whose answer is among their candidates | (its tier 1) |  |  |  | 6.1797 | 1.3153 |  | 3,135 | -7.1792 |
| mrr_frag_ana | tier 3: the development folds' molecules the ranker never saw whose answer is among their candidates | (its tier 1) |  |  |  |  |  | 9.4392 | 3,135 | -6.3287 |

## The development folds (out of fold)

MRR@25 (hit@25 where named), mrr_frag → variant (the paired difference [95 % interval]).

**Enveda natural products, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.855 → 0.856 (+0.001 [-0.014, +0.017]) | 0.870 → 0.857 (-0.013 [-0.037, +0.011]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| the ranker never saw | 168 | 0.855 → 0.856 (+0.001 [-0.014, +0.017]) | 0.870 → 0.857 (-0.013 [-0.037, +0.011]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**TIMS Bench plant standards, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.941 → 0.971 (+0.029 [+0.000, +0.088]) | 0.887 → 0.912 (+0.025 [-0.108, +0.152]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.941 → 0.971 (+0.029 [+0.000, +0.088]) | 0.887 → 0.912 (+0.025 [-0.108, +0.152]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.706 → 0.717 (+0.011 [+0.005, +0.016]) | 0.684 → 0.697 (+0.013 [+0.005, +0.020]) | 0.927 → 0.931 (+0.004 [-0.000, +0.009]) |
| the ranker never saw | 844 | 0.666 → 0.682 (+0.016 [+0.007, +0.025]) | 0.597 → 0.619 (+0.022 [+0.008, +0.037]) | 0.890 → 0.893 (+0.004 [-0.007, +0.014]) |
| never seen, no reference spectrum left, reachable | 34 | 0.461 → 0.501 (+0.039 [+0.005, +0.085]) | 0.496 → 0.535 (+0.039 [+0.005, +0.085]) | 0.824 → 0.882 (+0.059 [+0.000, +0.147]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**GNPS timsTOF stress, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.666 → 0.672 (+0.006 [+0.004, +0.008]) | 0.730 → 0.753 (+0.024 [+0.020, +0.027]) | 0.714 → 0.714 (+0.001 [-0.001, +0.002]) |
| the ranker never saw | 2,341 | 0.457 → 0.466 (+0.009 [+0.006, +0.013]) | 0.510 → 0.575 (+0.065 [+0.056, +0.073]) | 0.510 → 0.510 (+0.000 [-0.003, +0.003]) |
| never seen, no reference spectrum left, reachable | 138 | 0.361 → 0.440 (+0.079 [+0.046, +0.118]) | 0.408 → 0.482 (+0.074 [+0.037, +0.115]) | 0.688 → 0.710 (+0.022 [-0.007, +0.058]) |
| never seen, PubChem-only answer | 500 | 0.735 → 0.769 (+0.033 [+0.022, +0.046]) | 0.597 → 0.658 (+0.061 [+0.042, +0.080]) | 0.866 → 0.878 (+0.012 [+0.002, +0.024]) |

## The external check (read once)

MRR@25 (hit@25 where named), mrr_frag → variant (the paired difference [95 % interval]).

**CASMI 2022 transfer, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 468 | 0.372 → 0.399 (+0.027 [+0.015, +0.040]) | 0.367 → 0.393 (+0.026 [+0.012, +0.040]) | 0.697 → 0.714 (+0.017 [-0.002, +0.036]) |
| the ranker never saw | 396 | 0.295 → 0.327 (+0.032 [+0.017, +0.048]) | 0.303 → 0.334 (+0.031 [+0.014, +0.048]) | 0.659 → 0.677 (+0.018 [-0.003, +0.038]) |
| never seen, no reference spectrum left, reachable | 373 | 0.266 → 0.300 (+0.034 [+0.019, +0.050]) | 0.271 → 0.305 (+0.034 [+0.018, +0.050]) | 0.649 → 0.668 (+0.019 [-0.003, +0.040]) |
| never seen, PubChem-only answer | 201 | 0.246 → 0.269 (+0.024 [+0.007, +0.042]) | 0.250 → 0.273 (+0.023 [+0.005, +0.043]) | 0.597 → 0.602 (+0.005 [-0.015, +0.025]) |

**CASMI 2017, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 164 | 0.684 → 0.714 (+0.029 [+0.010, +0.050]) | 0.463 → 0.542 (+0.078 [+0.043, +0.115]) | 0.902 → 0.902 (+0.000 [-0.024, +0.024]) |
| the ranker never saw | 49 | 0.518 → 0.567 (+0.050 [+0.017, +0.090]) | 0.324 → 0.439 (+0.115 [+0.060, +0.181]) | 0.816 → 0.837 (+0.020 [-0.041, +0.082]) |
| never seen, no reference spectrum left, reachable | 20 | 0.320 → 0.383 (+0.063 [+0.006, +0.132]) | 0.350 → 0.413 (+0.064 [+0.007, +0.133]) | 0.750 → 0.750 (+0.000 [+0.000, +0.000]) |
| never seen, PubChem-only answer | 4 | 0.332 → 0.486 (+0.154 [-0.069, +0.378]) | 0.332 → 0.486 (+0.154 [-0.069, +0.378]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

