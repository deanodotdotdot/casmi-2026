# The gate columns' AUC for "the answer is tier B" (rankers/gate/auc.py, commit b8385a0)

Class-2 lists at S4's first 300; one value per list; AUC = P(higher on the tier-B side), 95 % bootstrap over molecules. Criterion (written before the run): AUC outside (0.4, 0.6) on a tier-1 board set with the interval excluding 0.5.

## tier 2, plain against regrouped (resampled), GLACIER-clean (n 699 against 682)

| column | AUC [95 %] | n (NaN) | median, tier-A side | median, tier-B side | paired share higher on tier B |
|---|---|---|---|---|---|
| gate_rho | 0.4878 [0.4839, 0.4914] | 1381 (0) | 0.3726 | 0.3624 | 0.1437 |
| gate_margin_ab | 0.2718 [0.2525, 0.2932] | 1201 (180) | 0.9381 | -1.0347 | 0.2022 |
| gate_phys_top_a | 0.357 [0.3396, 0.3744] | 1381 (0) | 1.0 | 0.0 | 0.3519 |
| gate_s4top_rank | 0.6316 [0.6123, 0.6517] | 1381 (0) | 4.0 | 9.0 | 0.6276 |
| gate_share_a100 | 0.4918 [0.487, 0.4955] | 1381 (0) | 0.36 | 0.36 | 0.085 |
| gate_share_a_list | 0.4927 [0.4877, 0.4965] | 1381 (0) | 0.16 | 0.1576 | 0.022 |
| gate_n_near | 0.4997 [0.4931, 0.5064] | 1381 (0) | 2.0 | 2.0 | 0.4912 |
| analogue_top_sim | 0.5012 [0.4976, 0.5049] | 1340 (41) | 0.8055 | 0.8055 | 0.5 |
| lib_best_cosine_max100 | 0.5004 [0.4968, 0.5042] | 1381 (0) | 0.4272 | 0.4279 | 0.5 |

## tier 1 plain, would-be A against would-be B, GLACIER-clean dev (n 379 against 230)

| column | AUC [95 %] | n (NaN) | median, tier-A side | median, tier-B side |
|---|---|---|---|---|
| gate_rho | 0.5252 [0.4795, 0.5762] | 609 (0) | 0.2545 | 0.2991 |
| gate_margin_ab | 0.559 [0.5098, 0.6075] | 593 (16) | 0.1641 | 0.8212 |
| gate_phys_top_a | 0.53 [0.4872, 0.5668] | 609 (0) | 1.0 | 1.0 |
| gate_s4top_rank | 0.5128 [0.4667, 0.5588] | 609 (0) | 3.0 | 3.0 |
| gate_share_a100 | 0.4394 [0.3949, 0.4848] | 609 (0) | 0.19 | 0.15 |
| gate_share_a_list | 0.447 [0.4013, 0.494] | 609 (0) | 0.09 | 0.0733 |
| gate_n_near | 0.4517 [0.4112, 0.495] | 609 (0) | 2.0 | 1.0 |
| analogue_top_sim | 0.4922 [0.4439, 0.5385] | 594 (15) | 0.6956 | 0.688 |
| lib_best_cosine_max100 | 0.4598 [0.4107, 0.5064] | 609 (0) | 0.22 | 0.1498 |

## tier 1 board, would-be A plain against would-be B regrouped (kept), GLACIER-clean dev (n 379 against 220)

| column | AUC [95 %] | n (NaN) | median, tier-A side | median, tier-B side |
|---|---|---|---|---|
| gate_rho | 0.5182 [0.4726, 0.5655] | 599 (0) | 0.2545 | 0.295 |
| gate_margin_ab | 0.1477 [0.1151, 0.1802] | 582 (17) | 0.1641 | -8.2621 |
| gate_phys_top_a | 0.289 [0.2563, 0.3206] | 599 (0) | 1.0 | 0.0 |
| gate_s4top_rank | 0.75 [0.711, 0.7904] | 599 (0) | 3.0 | 28.5 |
| gate_share_a100 | 0.4227 [0.3776, 0.4654] | 599 (0) | 0.19 | 0.14 |
| gate_share_a_list | 0.4346 [0.3896, 0.4791] | 599 (0) | 0.09 | 0.07 |
| gate_n_near | 0.4642 [0.4213, 0.5065] | 599 (0) | 2.0 | 1.0 |
| analogue_top_sim | 0.4999 [0.4515, 0.5475] | 584 (15) | 0.6956 | 0.6914 |
| lib_best_cosine_max100 | 0.465 [0.4202, 0.5101] | 599 (0) | 0.22 | 0.1536 |

## tier 1 board, would-be A plain against would-be B regrouped (resampled), GLACIER-clean dev (n 379 against 220)

| column | AUC [95 %] | n (NaN) | median, tier-A side | median, tier-B side |
|---|---|---|---|---|
| gate_rho | 0.5176 [0.472, 0.565] | 599 (0) | 0.2545 | 0.295 |
| gate_margin_ab | 0.1478 [0.1152, 0.1803] | 582 (17) | 0.1641 | -8.2621 |
| gate_phys_top_a | 0.289 [0.2563, 0.3206] | 599 (0) | 1.0 | 0.0 |
| gate_s4top_rank | 0.7504 [0.7116, 0.7909] | 599 (0) | 3.0 | 28.5 |
| gate_share_a100 | 0.4227 [0.3776, 0.4654] | 599 (0) | 0.19 | 0.14 |
| gate_share_a_list | 0.4346 [0.3896, 0.4791] | 599 (0) | 0.09 | 0.07 |
| gate_n_near | 0.4666 [0.4238, 0.5106] | 599 (0) | 2.0 | 1.0 |
| analogue_top_sim | 0.4999 [0.4515, 0.5475] | 584 (15) | 0.6956 | 0.6914 |
| lib_best_cosine_max100 | 0.465 [0.4202, 0.5101] | 599 (0) | 0.22 | 0.1536 |

## tier 1 plain, would-be A against would-be B, all dev (n 894 against 242)

| column | AUC [95 %] | n (NaN) | median, tier-A side | median, tier-B side |
|---|---|---|---|---|
| gate_rho | 0.5205 [0.4821, 0.5606] | 1135 (1) | 0.2639 | 0.3112 |
| gate_margin_ab | 0.5523 [0.5093, 0.5958] | 1087 (49) | 0.3346 | 0.8749 |
| gate_phys_top_a | 0.5133 [0.4794, 0.5481] | 1136 (0) | 1.0 | 1.0 |
| gate_s4top_rank | 0.5213 [0.4788, 0.5643] | 1136 (0) | 2.0 | 2.0 |
| gate_share_a100 | 0.3866 [0.35, 0.4255] | 1136 (0) | 0.23 | 0.15 |
| gate_share_a_list | 0.3981 [0.3614, 0.4344] | 1136 (0) | 0.1033 | 0.0733 |
| gate_n_near | 0.4376 [0.401, 0.4758] | 1136 (0) | 2.0 | 1.0 |
| analogue_top_sim | 0.4106 [0.3737, 0.4523] | 1113 (23) | 0.737 | 0.6885 |
| lib_best_cosine_max100 | 0.3931 [0.3573, 0.43] | 1136 (0) | 0.3076 | 0.1532 |

## tier 1 board, would-be A plain against would-be B regrouped (kept), all dev (n 894 against 232)

| column | AUC [95 %] | n (NaN) | median, tier-A side | median, tier-B side |
|---|---|---|---|---|
| gate_rho | 0.5136 [0.47, 0.5579] | 1125 (1) | 0.2639 | 0.3037 |
| gate_margin_ab | 0.1321 [0.1035, 0.1629] | 1076 (50) | 0.3346 | -8.2179 |
| gate_phys_top_a | 0.2635 [0.2378, 0.2892] | 1126 (0) | 1.0 | 0.0 |
| gate_s4top_rank | 0.7667 [0.7363, 0.8016] | 1126 (0) | 2.0 | 28.0 |
| gate_share_a100 | 0.3719 [0.3357, 0.4082] | 1126 (0) | 0.23 | 0.14 |
| gate_share_a_list | 0.3875 [0.3519, 0.4251] | 1126 (0) | 0.1033 | 0.07 |
| gate_n_near | 0.4492 [0.4128, 0.4877] | 1126 (0) | 2.0 | 1.0 |
| analogue_top_sim | 0.4176 [0.3768, 0.4574] | 1103 (23) | 0.737 | 0.6936 |
| lib_best_cosine_max100 | 0.3977 [0.3599, 0.4351] | 1126 (0) | 0.3076 | 0.1576 |

## tier 1 board, would-be A plain against would-be B regrouped (resampled), all dev (n 894 against 232)

| column | AUC [95 %] | n (NaN) | median, tier-A side | median, tier-B side |
|---|---|---|---|---|
| gate_rho | 0.5129 [0.4691, 0.5574] | 1125 (1) | 0.2639 | 0.3037 |
| gate_margin_ab | 0.1321 [0.1035, 0.1628] | 1076 (50) | 0.3346 | -8.2179 |
| gate_phys_top_a | 0.2635 [0.2378, 0.2892] | 1126 (0) | 1.0 | 0.0 |
| gate_s4top_rank | 0.7669 [0.7365, 0.8016] | 1126 (0) | 2.0 | 28.0 |
| gate_share_a100 | 0.3719 [0.3357, 0.4082] | 1126 (0) | 0.23 | 0.14 |
| gate_share_a_list | 0.3875 [0.3519, 0.4251] | 1126 (0) | 0.1033 | 0.07 |
| gate_n_near | 0.4515 [0.4142, 0.4895] | 1126 (0) | 2.0 | 1.0 |
| analogue_top_sim | 0.4176 [0.3768, 0.4574] | 1103 (23) | 0.737 | 0.6936 |
| lib_best_cosine_max100 | 0.3977 [0.3599, 0.4351] | 1126 (0) | 0.3076 | 0.1576 |

**Verdict:** some gate column separates the populations: gate_margin_ab, gate_phys_top_a, gate_s4top_rank, gate_share_a100, gate_share_a_list.
