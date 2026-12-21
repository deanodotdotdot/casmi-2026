# en-adduct stage 2 (tier-1 dev, dev-v2-top300 policy)

Commit 73641bd-dirty.

| comparison | class1 refs | class2 A | class2 B | regrouped kept | regrouped resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| candidate_vs_champion | -0.0048 [-0.0125, +0.0028] | -0.0052 [-0.0191, +0.0083] | +0.0038 [-0.0121, +0.0199] | +0.0184 [+0.0042, +0.0326] | +0.0216 [+0.0086, +0.0352] | -0.0024 [-0.0071, +0.0021] | -0.0005 [-0.0054, +0.0044] | +0.0013 [-0.0041, +0.0068] | +0.0031 [-0.0032, +0.0096] |
| base_vs_champion | -0.0070 [-0.0143, -0.0003] | -0.0106 [-0.0214, -0.0011] | -0.0011 [-0.0167, +0.0135] | +0.0085 [-0.0055, +0.0229] | +0.0043 [-0.0099, +0.0190] | -0.0043 [-0.0082, -0.0010] | -0.0034 [-0.0074, +0.0001] | -0.0026 [-0.0073, +0.0019] | -0.0017 [-0.0072, +0.0040] |
| candidate_vs_base | +0.0022 [-0.0045, +0.0086] | +0.0054 [-0.0062, +0.0175] | +0.0049 [-0.0085, +0.0187] | +0.0098 [-0.0037, +0.0223] | +0.0173 [+0.0044, +0.0312] | +0.0019 [-0.0018, +0.0056] | +0.0029 [-0.0010, +0.0068] | +0.0039 [-0.0008, +0.0083] | +0.0049 [-0.0006, +0.0102] |

Board with the mean regrouped term (kept and resampled), p2B 0.2: candidate_vs_champion {'delta': 0.0016, 'ci95': [-0.0038, 0.007]}, base_vs_champion {'delta': -0.003, 'ci95': [-0.0076, 0.0011]}, candidate_vs_base {'delta': 0.0046, 'ci95': [-0.0001, 0.0089]}

Tier 2 out of fold, candidate against base: {"molecules": 699, "metric_keys_missing_rows": 0, "class2": {"candidate": 0.7072, "base": 0.7138, "difference": -0.0066, "ci95": [-0.0182, 0.005]}, "class1": {"candidate": 0.8549, "base": 0.8564, "difference": -0.0015, "ci95": [-0.01, 0.0074]}, "20/40/40": {"candidate": 0.4539, "base": 0.4568, "difference": -0.0029, "ci95": [-0.0082, 0.0025]}}

Trees' total-gain share of adductfit's columns: {"share": 0.0146, "features_used": 23, "by_column": {"adductfit_llr_z": 0.0048, "adductfit_llr_spec": 0.0018, "adductfit_llr": 0.0013, "adductfit_llr_rank": 0.0009, "adductfit_llr_gap": 0.0009, "adductfit_cap_min_z": 0.0008, "adductfit_cap_mean_gap": 0.0008, "adductfit_cap_mean_z": 0.0007, "adductfit_cap_mean_rank": 0.0005, "adductfit_cap_min_rank": 0.0004, "adductfit_cap_mean": 0.0003, "adductfit_cap_mh": 0.0003, "adductfit_cap_min_gap": 0.0002, "adductfit_cap_na": 0.0002, "adductfit_cap_h2o_h": 0.0002, "adductfit_cap_k": 0.0002, "adductfit_cap_h": 0.0001, "adductfit_cap_fa": 0.0001, "adductfit_cap_min": 0.0001, "adductfit_cap_nh4": 0.0, "adductfit_cap_cl": 0.0, "adductfit_cap_h2o_mh": 0.0, "adductfit_cap_2h2o_h": 0.0}, "rank_of_best_column": 18}

Fits: base {"rounds": 720, "seconds": 2802.5, "inner_metric": 0.814274, "outer_fold_rounds": [399, 439, 716, 676, 761]}; candidate {"rounds": 774, "seconds": 2781.0, "inner_metric": 0.81766, "outer_fold_rounds": [325, 718, 399, 588, 268]}

Verdict: {"candidate_vs_champion_meets_bar": false, "candidate_vs_base_meets_bar": false, "worth_a_follow_up": false}
