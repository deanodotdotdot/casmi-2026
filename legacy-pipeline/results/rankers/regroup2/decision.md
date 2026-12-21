# The second final (rule: results/rankers/regroup2/README.md, Part A amended by the user's decision)

Code 98a0ec6. Expected board delta against combined3, the regrouped term the mean of the kept and resampled tables (p1 0.19, p2A 0.28); conditions against the control combined3_plain_800.

| candidate | eligible | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|---|
| combined3_regroup_resample_800 | yes | -0.0058 [-0.0101, -0.0012] | +0.0097 [+0.0042, +0.0155] | +0.0251 [+0.0172, +0.0332] | +0.0406 [+0.0299, +0.0521] |
| combined3_regroup_keep_800 | yes | -0.0013 [-0.0060, +0.0036] | +0.0135 [+0.0079, +0.0194] | +0.0283 [+0.0206, +0.0368] | +0.0431 [+0.0330, +0.0544] |
| combined3_regroup_resample_800p | yes | -0.0058 [-0.0101, -0.0012] | +0.0097 [+0.0042, +0.0155] | +0.0251 [+0.0172, +0.0332] | +0.0406 [+0.0299, +0.0521] |
| combined3_regroup_keep_800p | yes | -0.0013 [-0.0060, +0.0036] | +0.0135 [+0.0079, +0.0194] | +0.0283 [+0.0206, +0.0368] | +0.0431 [+0.0330, +0.0544] |

| candidate | would-be A vs control | class 1 refs >= 1 vs control | tier-2 OOF 20/40/40 vs control |
|---|---|---|---|
| combined3_regroup_resample_800 | -0.0227 [-0.0383, -0.0078] | -0.0010 [-0.0103, +0.0086] | -0.0077 [-0.0128, -0.0028] |
| combined3_regroup_keep_800 | -0.0060 [-0.0196, +0.0062] | -0.0016 [-0.0105, +0.0072] | -0.0027 [-0.0068, +0.0018] |
| combined3_regroup_resample_800p | -0.0227 [-0.0383, -0.0078] | -0.0010 [-0.0103, +0.0086] | -0.0070 [-0.0121, -0.0021] |
| combined3_regroup_keep_800p | -0.0060 [-0.0196, +0.0062] | -0.0016 [-0.0105, +0.0072] | -0.0032 [-0.0072, +0.0008] |

Winner: combined3_regroup_keep_800 (tied at p2B 0.2 and 0.3 with: ['combined3_regroup_keep_800', 'combined3_regroup_keep_800p']).
