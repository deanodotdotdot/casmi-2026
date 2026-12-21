# context_completion

Adaptive DEV experiment. Frozen channel and published insertion rule measured.

Control: frozen round10 mass_feasible; full 2,146 DEV molecules, hard proxy n=1,010. All baseline rows preserved, plus a separate 1,200-new-key budget. Radius .7 retains the depth-1000 post-filter approximation. Intervals are descriptive, paired, unadjusted for 15-arm selection. Frozen final30 ranking inherits possible alias-negative exposure; the JSON also reports the fixed 2,125-ID alias-clean subset, including all 1,010 hard IDs.

| Condition | Group | n | Control reach | Raw / capped reach | New capped [95% reach-rate interval] | New-candidate queries | Δ MRR |
|---|---|---:|---:|---:|---|---:|---:|
| exact | all | 2146 | 279 | 586 / 583 | 304 (+0.141659 [+0.126747, +0.156570]) | 2019 | +0.009832 |
| exact | would-be A | 894 | 242 | 362 / 362 | 120 (+0.134228 [+0.112975, +0.156600]) | 861 | +0.010962 |
| exact | would-be B | 242 | 19 | 74 / 74 | 55 (+0.227273 [+0.173554, +0.280992]) | 231 | +0.030579 |
| exact | would-be 3 | 1010 | 18 | 150 / 147 | 129 (+0.127723 [+0.107921, +0.148515]) | 927 | +0.003861 |
| r0.7 | all | 2146 | 196 | 480 / 477 | 281 (+0.130941 [+0.116496, +0.145387]) | 2019 | +0.006617 |
| r0.7 | would-be A | 894 | 174 | 290 / 290 | 116 (+0.129754 [+0.108501, +0.152125]) | 861 | +0.008501 |
| r0.7 | would-be B | 242 | 8 | 52 / 52 | 44 (+0.181818 [+0.132231, +0.231405]) | 231 | +0.020248 |
| r0.7 | would-be 3 | 1010 | 14 | 138 / 135 | 121 (+0.119802 [+0.100990, +0.140594]) | 927 | +0.001683 |

[Full reading](context_completion_readings.json), [paired per-molecule table](context_completion_paired.csv), [generation coverage](context_completion_per_molecule.csv), [fixed decisions](DECISIONS.md), [training audit](training_primary100000.json), [novelty rows](novelty.csv).

The JSON includes full nn_lib bins/quantiles for every set, valid-key counts, invalid candidates, candidate-count distributions, search/cap saturation and runtime. Source corpus contains no measured-library identity and no frozen benchmark/alias identity; per-query parents use the existing visibility masks. No public-board projection; differences below the 0.03 public noise floor do not establish superiority.

| Cost group | n | Δ MRR vs control [95%] |
|---|---:|---:|
| class1_refs | 480 | -0.001377 [-0.003380, +0.000456] |
| class2_A | 379 | -0.001875 [-0.004165, +0.000041] |
| class2_B | 230 | -0.000425 [-0.004403, +0.003827] |
| regrouped_kept | 230 | -0.002083 [-0.008888, +0.004261] |
| regrouped_resampled | 230 | -0.003006 [-0.010076, +0.003580] |

Cost groups overlap and must not be added. Costs use held-out crossfit2 predictions, not v20 in-sample outputs.
