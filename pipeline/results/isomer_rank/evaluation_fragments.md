# The ranking variants on the evaluation datasets (evaluation_fragments)

2026-11-13. Written by [`scripts/evaluation_refit.py`](scripts/evaluation_refit.py) from [`evaluation_fragments.json`](evaluation_fragments.json); the fits are [`fit_tier1_evaluation.json`](fit_tier1_evaluation.json) and, for tier 2, [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) (`pipeline/isomer_rank/fit.py --population evaluation`).

**What changed.** The three weights of tier 1 (a on the formula score, λ on the literature counts, b on the ranker's cosine) were fitted on the legacy dev tiers. Here they are fitted on the development folds of the evaluation datasets (folds 0 to 4 of Enveda natural products, TIMS Bench plant standards, Public natural products and GNPS timsTOF stress), by the same conditional logistic regression, weighted to the same documentation mix, with `sim67`'s cosines. Every development molecule is read with weights fitted without its fold.

| variant | what the fit reads | a | λ | b | b_seen | f | l | molecules | mean log-probability of the answer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shipped | the legacy dev tiers (`weights.py`) | 2.0887 | 0.0143 | 24.8251 | | | | 3,967 | |
| mrr | `mrr`: lambda and b chosen on a grid (MRR_LAMBDAS x MRR_BS) to maximise the mix-weighted MRR@25 with the library off of the molecules the ranker never saw (answer among the candidates; its place 1 + the candidates scoring strictly higher), a held at the shipped tier-1 value; the log-likelihood fits (unseen, split) raise the answer's probability deep in the list at the cost of the first places | 2.0887 | 0.5 | 70.0 |  |  |  | 3,135 | (chosen by MRR@25: 0.3644) |
| mrr_frag | tier 2: the development folds' molecules the ranker never saw whose answer is among their candidates | (its tier 1) |  |  |  | 6.1797 | 1.3153 | 3,135 | -7.1792 |

## The development folds (out of fold)

MRR@25 (hit@25 where named), mrr → variant (the paired difference [95 % interval]).

**Enveda natural products, mrr_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.852 → 0.855 (+0.003 [-0.006, +0.015]) | 0.868 → 0.870 (+0.002 [-0.007, +0.014]) | 0.958 → 0.964 (+0.006 [+0.000, +0.018]) |
| the ranker never saw | 168 | 0.852 → 0.855 (+0.003 [-0.006, +0.015]) | 0.868 → 0.870 (+0.002 [-0.007, +0.014]) | 0.958 → 0.964 (+0.006 [+0.000, +0.018]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**TIMS Bench plant standards, mrr_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.971 → 0.941 (-0.029 [-0.088, +0.000]) | 0.917 → 0.887 (-0.029 [-0.093, +0.010]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.971 → 0.941 (-0.029 [-0.088, +0.000]) | 0.917 → 0.887 (-0.029 [-0.093, +0.010]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, mrr_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.701 → 0.706 (+0.005 [+0.002, +0.008]) | 0.673 → 0.684 (+0.011 [+0.006, +0.016]) | 0.931 → 0.927 (-0.004 [-0.008, -0.001]) |
| the ranker never saw | 844 | 0.659 → 0.666 (+0.007 [+0.002, +0.014]) | 0.588 → 0.597 (+0.009 [-0.001, +0.020]) | 0.892 → 0.890 (-0.002 [-0.011, +0.006]) |
| never seen, no reference spectrum left, reachable | 34 | 0.429 → 0.461 (+0.032 [+0.002, +0.084]) | 0.464 → 0.496 (+0.032 [+0.002, +0.084]) | 0.794 → 0.824 (+0.029 [-0.059, +0.118]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**GNPS timsTOF stress, mrr_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.663 → 0.666 (+0.003 [+0.001, +0.004]) | 0.721 → 0.730 (+0.009 [+0.007, +0.011]) | 0.713 → 0.714 (+0.001 [-0.001, +0.002]) |
| the ranker never saw | 2,341 | 0.455 → 0.457 (+0.002 [+0.000, +0.004]) | 0.497 → 0.510 (+0.014 [+0.009, +0.018]) | 0.509 → 0.510 (+0.001 [-0.002, +0.003]) |
| never seen, no reference spectrum left, reachable | 138 | 0.345 → 0.361 (+0.016 [-0.002, +0.036]) | 0.393 → 0.408 (+0.016 [-0.002, +0.036]) | 0.688 → 0.688 (+0.000 [-0.029, +0.029]) |
| never seen, PubChem-only answer | 500 | 0.725 → 0.735 (+0.010 [+0.004, +0.018]) | 0.578 → 0.597 (+0.019 [+0.009, +0.030]) | 0.860 → 0.866 (+0.006 [-0.002, +0.014]) |

## The external check (read once)

MRR@25 (hit@25 where named), mrr → variant (the paired difference [95 % interval]).

**CASMI 2022 transfer, mrr_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 468 | 0.357 → 0.372 (+0.015 [+0.007, +0.024]) | 0.353 → 0.367 (+0.014 [+0.005, +0.023]) | 0.667 → 0.697 (+0.030 [+0.013, +0.049]) |
| the ranker never saw | 396 | 0.278 → 0.295 (+0.018 [+0.008, +0.028]) | 0.285 → 0.303 (+0.019 [+0.009, +0.029]) | 0.624 → 0.659 (+0.035 [+0.015, +0.058]) |
| never seen, no reference spectrum left, reachable | 373 | 0.247 → 0.266 (+0.019 [+0.008, +0.030]) | 0.252 → 0.271 (+0.020 [+0.009, +0.031]) | 0.611 → 0.649 (+0.037 [+0.013, +0.062]) |
| never seen, PubChem-only answer | 201 | 0.229 → 0.246 (+0.017 [+0.004, +0.030]) | 0.232 → 0.250 (+0.019 [+0.005, +0.033]) | 0.547 → 0.597 (+0.050 [+0.015, +0.085]) |

**CASMI 2017, mrr_frag**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 164 | 0.674 → 0.684 (+0.011 [+0.001, +0.022]) | 0.447 → 0.463 (+0.016 [-0.004, +0.037]) | 0.896 → 0.902 (+0.006 [+0.000, +0.018]) |
| the ranker never saw | 49 | 0.500 → 0.518 (+0.018 [-0.000, +0.042]) | 0.307 → 0.324 (+0.017 [-0.004, +0.042]) | 0.796 → 0.816 (+0.020 [+0.000, +0.061]) |
| never seen, no reference spectrum left, reachable | 20 | 0.303 → 0.320 (+0.017 [-0.004, +0.051]) | 0.333 → 0.350 (+0.017 [-0.004, +0.051]) | 0.700 → 0.750 (+0.050 [+0.000, +0.150]) |
| never seen, PubChem-only answer | 4 | 0.250 → 0.332 (+0.082 [-0.011, +0.225]) | 0.250 → 0.332 (+0.082 [-0.011, +0.225]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

