# Tier 1's weights fitted on the evaluation datasets

2026-11-12. Written by [`scripts/evaluation_refit.py`](scripts/evaluation_refit.py) from [`evaluation_refit.json`](evaluation_refit.json); the fits are [`fit_tier1_evaluation.json`](fit_tier1_evaluation.json) and, for tier 2, [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) (`pipeline/isomer_rank/fit.py --population evaluation`).

**What changed.** The three weights of tier 1 (a on the formula score, λ on the literature counts, b on the ranker's cosine) were fitted on the legacy dev tiers. Here they are fitted on the development folds of the evaluation datasets (folds 0 to 4 of Enveda natural products, TIMS Bench plant standards, Public natural products and GNPS timsTOF stress), by the same conditional logistic regression, weighted to the same documentation mix, with `sim67`'s cosines. Every development molecule is read with weights fitted without its fold.

| variant | what the fit reads | a | λ | b | b_seen | f | l | molecules | mean log-probability of the answer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shipped | the legacy dev tiers (`weights.py`) | 2.0887 | 0.0143 | 24.8251 | | | | 3,967 | |
| unseen | the molecules the ranker never saw (trained_on false) | 1.2092 | -0.0038 | 20.9475 |  |  |  | 3,135 | -4.4756 |
| split | every molecule; the cosine of a molecule the ranker was trained on has its own weight, b_seen, which is not shipped | 1.0978 | -0.0562 | 19.7164 | 39.2668 |  |  | 10,654 | -2.5607 |
| mrr | `mrr`: lambda and b chosen on a grid (MRR_LAMBDAS x MRR_BS) to maximise the mix-weighted MRR@25 with the library off of the molecules the ranker never saw (answer among the candidates; its place 1 + the candidates scoring strictly higher), a held at the shipped tier-1 value; the log-likelihood fits (unseen, split) raise the answer's probability deep in the list at the cost of the first places | 2.0887 | 0.5 | 70.0 |  |  |  | 3,135 | (chosen by MRR@25: 0.3644) |

The shipped variant reproduces the committed reading of the current pipeline: 12,185 molecules, places differing {'t1_nolib': 0, 't1_twins': 0, 't1_noref': 0}.

## The development folds (out of fold)

MRR@25 (hit@25 where named), shipped → variant (the paired difference [95 % interval]).

**Enveda natural products, unseen**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.805 → 0.794 (-0.010 [-0.023, -0.002]) | 0.657 → 0.578 (-0.079 [-0.107, -0.053]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| the ranker never saw | 168 | 0.805 → 0.794 (-0.010 [-0.023, -0.002]) | 0.657 → 0.578 (-0.079 [-0.107, -0.053]) | 0.964 → 0.970 (+0.006 [+0.000, +0.018]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**Enveda natural products, split**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.805 → 0.774 (-0.030 [-0.050, -0.014]) | 0.657 → 0.424 (-0.233 [-0.275, -0.192]) | 0.964 → 0.964 (+0.000 [-0.018, +0.018]) |
| the ranker never saw | 168 | 0.805 → 0.774 (-0.030 [-0.050, -0.014]) | 0.657 → 0.424 (-0.233 [-0.275, -0.192]) | 0.964 → 0.964 (+0.000 [-0.018, +0.018]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 0.500 (-0.500 [-0.500, -0.500]) | 1.000 → 0.500 (-0.500 [-0.500, -0.500]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**Enveda natural products, mrr**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 168 | 0.805 → 0.852 (+0.047 [+0.024, +0.073]) | 0.657 → 0.868 (+0.211 [+0.163, +0.258]) | 0.964 → 0.958 (-0.006 [-0.018, +0.000]) |
| the ranker never saw | 168 | 0.805 → 0.852 (+0.047 [+0.024, +0.073]) | 0.657 → 0.868 (+0.211 [+0.163, +0.258]) | 0.964 → 0.958 (-0.006 [-0.018, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 1 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

**TIMS Bench plant standards, unseen**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.882 → 0.843 (-0.039 [-0.108, +0.000]) | 0.680 → 0.635 (-0.046 [-0.111, +0.001]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.882 → 0.843 (-0.039 [-0.108, +0.000]) | 0.680 → 0.635 (-0.046 [-0.111, +0.001]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**TIMS Bench plant standards, split**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.882 → 0.743 (-0.140 [-0.275, -0.039]) | 0.680 → 0.468 (-0.212 [-0.355, -0.091]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.882 → 0.743 (-0.140 [-0.275, -0.039]) | 0.680 → 0.468 (-0.212 [-0.355, -0.091]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**TIMS Bench plant standards, mrr**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 17 | 0.882 → 0.971 (+0.088 [+0.000, +0.176]) | 0.680 → 0.917 (+0.236 [+0.120, +0.358]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| the ranker never saw | 17 | 0.882 → 0.971 (+0.088 [+0.000, +0.176]) | 0.680 → 0.917 (+0.236 [+0.120, +0.358]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| never seen, no reference spectrum left, reachable | 0 | – | – | – |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, unseen**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.682 → 0.673 (-0.009 [-0.012, -0.007]) | 0.617 → 0.595 (-0.022 [-0.026, -0.018]) | 0.935 → 0.933 (-0.002 [-0.004, -0.000]) |
| the ranker never saw | 844 | 0.621 → 0.610 (-0.011 [-0.016, -0.006]) | 0.479 → 0.445 (-0.035 [-0.044, -0.027]) | 0.894 → 0.887 (-0.007 [-0.013, -0.002]) |
| never seen, no reference spectrum left, reachable | 34 | 0.461 → 0.461 (-0.000 [-0.002, +0.001]) | 0.496 → 0.496 (-0.000 [-0.002, +0.001]) | 0.882 → 0.882 (+0.000 [+0.000, +0.000]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, split**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.682 → 0.652 (-0.030 [-0.035, -0.026]) | 0.617 → 0.539 (-0.079 [-0.086, -0.072]) | 0.935 → 0.925 (-0.010 [-0.014, -0.007]) |
| the ranker never saw | 844 | 0.621 → 0.586 (-0.035 [-0.044, -0.027]) | 0.479 → 0.364 (-0.116 [-0.132, -0.100]) | 0.894 → 0.877 (-0.018 [-0.028, -0.008]) |
| never seen, no reference spectrum left, reachable | 34 | 0.461 → 0.459 (-0.003 [-0.007, +0.000]) | 0.496 → 0.479 (-0.018 [-0.049, -0.000]) | 0.882 → 0.882 (+0.000 [+0.000, +0.000]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**Public natural products, mrr**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 3,226 | 0.682 → 0.701 (+0.018 [+0.013, +0.024]) | 0.617 → 0.673 (+0.055 [+0.047, +0.064]) | 0.935 → 0.931 (-0.004 [-0.008, +0.001]) |
| the ranker never saw | 844 | 0.621 → 0.659 (+0.037 [+0.025, +0.050]) | 0.479 → 0.588 (+0.108 [+0.089, +0.127]) | 0.894 → 0.892 (-0.002 [-0.013, +0.008]) |
| never seen, no reference spectrum left, reachable | 34 | 0.461 → 0.429 (-0.032 [-0.079, +0.005]) | 0.496 → 0.464 (-0.032 [-0.079, +0.005]) | 0.882 → 0.794 (-0.088 [-0.206, +0.000]) |
| never seen, PubChem-only answer | 0 | – | – | – |

**GNPS timsTOF stress, unseen**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.649 → 0.643 (-0.006 [-0.007, -0.005]) | 0.664 → 0.638 (-0.026 [-0.028, -0.024]) | 0.710 → 0.709 (-0.001 [-0.002, +0.000]) |
| the ranker never saw | 2,341 | 0.443 → 0.440 (-0.003 [-0.005, -0.002]) | 0.440 → 0.421 (-0.019 [-0.023, -0.016]) | 0.504 → 0.504 (+0.000 [-0.001, +0.003]) |
| never seen, no reference spectrum left, reachable | 138 | 0.309 → 0.290 (-0.018 [-0.034, -0.003]) | 0.358 → 0.338 (-0.021 [-0.038, -0.004]) | 0.645 → 0.645 (+0.000 [-0.022, +0.022]) |
| never seen, PubChem-only answer | 500 | 0.711 → 0.703 (-0.008 [-0.013, -0.003]) | 0.532 → 0.509 (-0.022 [-0.032, -0.014]) | 0.846 → 0.844 (-0.002 [-0.010, +0.004]) |

**GNPS timsTOF stress, split**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.649 → 0.637 (-0.012 [-0.014, -0.011]) | 0.664 → 0.611 (-0.052 [-0.056, -0.049]) | 0.710 → 0.707 (-0.004 [-0.005, -0.003]) |
| the ranker never saw | 2,341 | 0.443 → 0.432 (-0.011 [-0.014, -0.008]) | 0.440 → 0.386 (-0.054 [-0.061, -0.048]) | 0.504 → 0.498 (-0.006 [-0.009, -0.003]) |
| never seen, no reference spectrum left, reachable | 138 | 0.309 → 0.287 (-0.022 [-0.040, -0.003]) | 0.358 → 0.335 (-0.023 [-0.043, -0.003]) | 0.645 → 0.630 (-0.015 [-0.036, +0.000]) |
| never seen, PubChem-only answer | 500 | 0.711 → 0.700 (-0.011 [-0.018, -0.005]) | 0.532 → 0.489 (-0.043 [-0.055, -0.032]) | 0.846 → 0.842 (-0.004 [-0.012, +0.004]) |

**GNPS timsTOF stress, mrr**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 8,012 | 0.649 → 0.663 (+0.015 [+0.012, +0.017]) | 0.664 → 0.721 (+0.057 [+0.053, +0.061]) | 0.710 → 0.713 (+0.003 [+0.001, +0.004]) |
| the ranker never saw | 2,341 | 0.443 → 0.455 (+0.012 [+0.007, +0.016]) | 0.440 → 0.497 (+0.056 [+0.048, +0.065]) | 0.504 → 0.509 (+0.006 [+0.001, +0.010]) |
| never seen, no reference spectrum left, reachable | 138 | 0.309 → 0.345 (+0.037 [+0.009, +0.067]) | 0.358 → 0.393 (+0.034 [+0.005, +0.065]) | 0.645 → 0.688 (+0.043 [+0.000, +0.087]) |
| never seen, PubChem-only answer | 500 | 0.711 → 0.725 (+0.014 [+0.004, +0.025]) | 0.532 → 0.578 (+0.046 [+0.027, +0.065]) | 0.846 → 0.860 (+0.014 [+0.000, +0.030]) |

## The external check (read once)

MRR@25 (hit@25 where named), shipped → variant (the paired difference [95 % interval]).

**CASMI 2022 transfer, mrr**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 468 | 0.343 → 0.357 (+0.014 [+0.001, +0.028]) | 0.329 → 0.353 (+0.024 [+0.007, +0.041]) | 0.669 → 0.667 (-0.002 [-0.026, +0.021]) |
| the ranker never saw | 396 | 0.264 → 0.278 (+0.014 [-0.001, +0.029]) | 0.265 → 0.285 (+0.020 [+0.004, +0.037]) | 0.626 → 0.624 (-0.003 [-0.030, +0.023]) |
| never seen, no reference spectrum left, reachable | 373 | 0.232 → 0.247 (+0.015 [-0.001, +0.030]) | 0.239 → 0.252 (+0.012 [-0.005, +0.029]) | 0.614 → 0.611 (-0.003 [-0.032, +0.024]) |
| never seen, PubChem-only answer | 201 | 0.177 → 0.229 (+0.052 [+0.029, +0.078]) | 0.177 → 0.232 (+0.054 [+0.030, +0.080]) | 0.483 → 0.547 (+0.065 [+0.030, +0.104]) |

**CASMI 2017, mrr**

| stratum | molecules | tier 1, board-like | tier 1, library off | hit@25, board-like |
|---|---:|---|---|---|
| every molecule | 164 | 0.657 → 0.674 (+0.017 [-0.001, +0.039]) | 0.399 → 0.447 (+0.049 [+0.019, +0.080]) | 0.927 → 0.896 (-0.030 [-0.061, -0.006]) |
| the ranker never saw | 49 | 0.489 → 0.500 (+0.011 [-0.030, +0.061]) | 0.271 → 0.307 (+0.036 [-0.015, +0.095]) | 0.878 → 0.796 (-0.082 [-0.163, -0.020]) |
| never seen, no reference spectrum left, reachable | 20 | 0.236 → 0.303 (+0.068 [-0.002, +0.172]) | 0.265 → 0.333 (+0.068 [-0.002, +0.172]) | 0.850 → 0.700 (-0.150 [-0.300, +0.000]) |
| never seen, PubChem-only answer | 4 | 0.096 → 0.250 (+0.154 [+0.037, +0.283]) | 0.096 → 0.250 (+0.154 [+0.037, +0.283]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |

