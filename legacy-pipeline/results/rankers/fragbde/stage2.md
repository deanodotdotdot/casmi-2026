# en-bondcut stage 2 (user-directed, exploratory; tier-1 dev, dev-v2-top300 policy)

Commit 06dfe98.

| comparison | class1 refs | class2 A | class2 B | regrouped kept | regrouped resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| candidate_vs_champion | +0.0048 [-0.0025, +0.0115] | -0.0095 [-0.0206, +0.0014] | +0.0149 [-0.0014, +0.0310] | -0.0091 [-0.0227, +0.0046] | -0.0154 [-0.0317, +0.0008] | -0.0018 [-0.0060, +0.0017] | -0.0027 [-0.0069, +0.0013] | -0.0036 [-0.0085, +0.0009] | -0.0045 [-0.0102, +0.0010] |
| base_vs_champion | -0.0070 [-0.0143, -0.0003] | -0.0106 [-0.0214, -0.0011] | -0.0011 [-0.0167, +0.0135] | +0.0085 [-0.0055, +0.0229] | +0.0043 [-0.0099, +0.0190] | -0.0043 [-0.0082, -0.0010] | -0.0034 [-0.0074, +0.0001] | -0.0026 [-0.0073, +0.0019] | -0.0017 [-0.0072, +0.0040] |
| candidate_vs_base | +0.0118 [+0.0058, +0.0187] | +0.0010 [-0.0085, +0.0106] | +0.0160 [-0.0030, +0.0339] | -0.0177 [-0.0355, -0.0023] | -0.0197 [-0.0365, -0.0050] | +0.0025 [-0.0004, +0.0058] | +0.0008 [-0.0029, +0.0042] | -0.0010 [-0.0057, +0.0034] | -0.0028 [-0.0088, +0.0031] |

Board with the mean regrouped term (kept and resampled), p2B 0.2: candidate_vs_champion {'delta': -0.0042, 'ci95': [-0.0089, 0.0003]}, base_vs_champion {'delta': -0.003, 'ci95': [-0.0076, 0.0011]}, candidate_vs_base {'delta': -0.0012, 'ci95': [-0.0057, 0.0031]}

Tier 2 out of fold, candidate against base: {"molecules": 699, "metric_keys_missing_rows": 0, "class2": {"candidate": 0.7039, "base": 0.7138, "difference": -0.0099, "ci95": [-0.0201, 0.0005]}, "class1": {"candidate": 0.8531, "base": 0.8564, "difference": -0.0033, "ci95": [-0.0102, 0.0038]}, "20/40/40": {"candidate": 0.4522, "base": 0.4568, "difference": -0.0046, "ci95": [-0.0089, 0.0]}}

Trees' total-gain share of fragbde's columns: {"share": 0.0201, "features_used": 10, "by_column": {"fragbde_weak3": 0.005, "fragbde_weighted_gap": 0.0042, "fragbde_weighted_rank": 0.0034, "fragbde_llr_rank": 0.0018, "fragbde_weighted": 0.0017, "fragbde_llr_gap": 0.0016, "fragbde_disc": 0.0012, "fragbde_llr": 0.0005, "fragbde_explained": 0.0004, "fragbde_min_e": 0.0004}, "rank_of_best_column": 14}

Fits: base {"rounds": 720, "seconds": 3238.9, "inner_metric": 0.814274, "outer_fold_rounds": [399, 439, 716, 676, 761]}; candidate {"rounds": 371, "seconds": 3026.1, "inner_metric": 0.81221, "outer_fold_rounds": [302, 590, 781, 658, 224]}

Verdict: {"candidate_vs_champion_meets_bar": false, "candidate_vs_base_meets_bar": false, "worth_a_follow_up": false}
