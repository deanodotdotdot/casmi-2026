# The ranking variants on the evaluation datasets (evaluation_ranking_change)

2026-11-13. Written by [`scripts/evaluation_refit.py`](scripts/evaluation_refit.py) from [`evaluation_ranking_change.json`](evaluation_ranking_change.json); the fits are [`fit_tier1_evaluation.json`](fit_tier1_evaluation.json) and, for tier 2, [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) (`pipeline/isomer_rank/fit.py --population evaluation`).

**What changed.** The three weights of tier 1 (a on the formula score, λ on the literature counts, b on the ranker's cosine) were fitted on the legacy dev tiers. Here they are fitted on the development folds of the evaluation datasets (folds 0 to 4 of Enveda natural products, TIMS Bench plant standards, Public natural products and GNPS timsTOF stress), by the same conditional logistic regression, weighted to the same documentation mix, with `sim67`'s cosines. Every development molecule is read with weights fitted without its fold.

| variant | what the fit reads | a | λ | b | b_seen | f | l | an | molecules | mean log-probability of the answer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shipped | the legacy dev tiers (`weights.py`) | 2.0887 | 0.5 | 70.0 | | | | | 3,135 | |
| mrr_frag_ana | tier 3: the development folds' molecules the ranker never saw whose answer is among their candidates | (its tier 1) |  |  |  |  |  | 9.4392 | 3,135 | -6.3287 |

The shipped variant reproduces the committed reading of the current pipeline: 12,185 molecules, places differing {'t1_nolib': 0, 't1_twins': 0, 't1_noref': 0}.

## The development folds (out of fold)

MRR@25 (hit@25 where named), shipped → variant (the paired difference [95 % interval]).

**Enveda natural products, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.805 → 0.856 (+0.051 [+0.027, +0.081]) | 0.657 → 0.857 (+0.199 [+0.151, +0.249]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| the ranker never saw | 168 | 0.805 → 0.856 (+0.051 [+0.027, +0.081]) | 0.657 → 0.857 (+0.199 [+0.151, +0.249]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**TIMS Bench plant standards, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.882 → 0.971 (+0.088 [+0.000, +0.176]) | 0.680 → 0.912 (+0.231 [+0.069, +0.384]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.882 → 0.971 (+0.088 [+0.000, +0.176]) | 0.680 → 0.912 (+0.231 [+0.069, +0.384]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.682 → 0.717 (+0.034 [+0.027, +0.042]) | 0.617 → 0.697 (+0.079 [+0.068, +0.090]) | 0.935 → 0.931 (-0.004 [-0.009, +0.001]) |
| the ranker never saw | 844 | 0.621 → 0.682 (+0.061 [+0.046, +0.075]) | 0.479 → 0.619 (+0.140 [+0.118, +0.161]) | 0.894 → 0.893 (-0.001 [-0.013, +0.009]) |
| never seen, no reference spectrum left, reachable | 34 | 0.461 → 0.501 (+0.039 [-0.019, +0.112]) | 0.496 → 0.535 (+0.039 [-0.019, +0.112]) | 0.882 → 0.882 (+0.000 [-0.088, +0.088]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**GNPS timsTOF stress, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.649 → 0.672 (+0.023 [+0.020, +0.026]) | 0.664 → 0.753 (+0.089 [+0.084, +0.095]) | 0.710 → 0.714 (+0.004 [+0.002, +0.006]) |
| the ranker never saw | 2,341 | 0.443 → 0.466 (+0.023 [+0.018, +0.029]) | 0.440 → 0.575 (+0.135 [+0.123, +0.147]) | 0.504 → 0.510 (+0.007 [+0.002, +0.012]) |
| never seen, no reference spectrum left, reachable | 138 | 0.309 → 0.440 (+0.131 [+0.089, +0.178]) | 0.358 → 0.482 (+0.124 [+0.078, +0.171]) | 0.645 → 0.710 (+0.065 [+0.015, +0.116]) |
| never seen, PubChem-only answer | 500 | 0.711 → 0.769 (+0.058 [+0.042, +0.076]) | 0.532 → 0.658 (+0.126 [+0.100, +0.153]) | 0.846 → 0.878 (+0.032 [+0.014, +0.050]) |

## The external check (read once)

MRR@25 (hit@25 where named), shipped → variant (the paired difference [95 % interval]).

**CASMI 2022 transfer, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 468 | 0.343 → 0.399 (+0.056 [+0.038, +0.074]) | 0.329 → 0.393 (+0.063 [+0.042, +0.085]) | 0.669 → 0.714 (+0.045 [+0.019, +0.075]) |
| the ranker never saw | 396 | 0.264 → 0.327 (+0.064 [+0.043, +0.086]) | 0.265 → 0.334 (+0.070 [+0.046, +0.093]) | 0.626 → 0.677 (+0.051 [+0.020, +0.081]) |
| never seen, no reference spectrum left, reachable | 373 | 0.232 → 0.300 (+0.068 [+0.046, +0.090]) | 0.239 → 0.305 (+0.066 [+0.042, +0.089]) | 0.614 → 0.668 (+0.054 [+0.021, +0.086]) |
| never seen, PubChem-only answer | 201 | 0.177 → 0.269 (+0.092 [+0.065, +0.121]) | 0.177 → 0.273 (+0.096 [+0.067, +0.127]) | 0.483 → 0.602 (+0.119 [+0.075, +0.164]) |

**CASMI 2017, mrr_frag_ana**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 164 | 0.657 → 0.714 (+0.057 [+0.029, +0.087]) | 0.399 → 0.542 (+0.143 [+0.101, +0.187]) | 0.927 → 0.902 (-0.024 [-0.061, +0.006]) |
| the ranker never saw | 49 | 0.489 → 0.567 (+0.078 [+0.027, +0.141]) | 0.271 → 0.439 (+0.168 [+0.096, +0.252]) | 0.878 → 0.837 (-0.041 [-0.143, +0.041]) |
| never seen, no reference spectrum left, reachable | 20 | 0.236 → 0.383 (+0.147 [+0.038, +0.272]) | 0.265 → 0.413 (+0.148 [+0.038, +0.272]) | 0.850 → 0.750 (-0.100 [-0.300, +0.100]) |
| never seen, PubChem-only answer | 4 | 0.096 → 0.486 (+0.390 [+0.147, +0.683]) | 0.096 → 0.486 (+0.390 [+0.147, +0.683]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

