# matched_pairs

Adaptive DEV experiment. Frozen channel and published insertion rule measured.

Control: frozen round10 mass_feasible; full 2,146 DEV molecules, hard proxy n=1,010. All baseline rows preserved, plus a separate 1,200-new-key budget. Radius .7 retains the depth-1000 post-filter approximation. Intervals are descriptive, paired, unadjusted for 15-arm selection. Frozen final30 ranking inherits possible alias-negative exposure; the JSON also reports the fixed 2,125-ID alias-clean subset, including all 1,010 hard IDs.

| Condition | Group | n | Control reach | Raw / capped reach | New capped [95% reach-rate interval] | New-candidate queries | Δ MRR |
|---|---|---:|---:|---:|---|---:|---:|
| exact | all | 2146 | 279 | 386 / 386 | 107 (+0.049860 [+0.041007, +0.059192]) | 1800 | +0.010857 |
| exact | would-be A | 894 | 242 | 297 / 297 | 55 (+0.061521 [+0.045861, +0.077181]) | 782 | +0.014430 |
| exact | would-be B | 242 | 19 | 42 / 42 | 23 (+0.095041 [+0.061983, +0.132231]) | 208 | +0.030165 |
| exact | would-be 3 | 1010 | 18 | 47 / 47 | 29 (+0.028713 [+0.018812, +0.039604]) | 810 | +0.003069 |
| r0.7 | all | 2146 | 196 | 291 / 291 | 95 (+0.044268 [+0.035881, +0.053122]) | 1794 | +0.006198 |
| r0.7 | would-be A | 894 | 174 | 225 / 225 | 51 (+0.057047 [+0.041387, +0.072707]) | 778 | +0.009284 |
| r0.7 | would-be B | 242 | 8 | 24 / 24 | 16 (+0.066116 [+0.037190, +0.099174]) | 206 | +0.013223 |
| r0.7 | would-be 3 | 1010 | 14 | 42 / 42 | 28 (+0.027723 [+0.017822, +0.037624]) | 810 | +0.001782 |

[Full reading](matched_pairs_readings.json), [paired per-molecule table](matched_pairs_paired.csv), [generation coverage](matched_pairs_per_molecule.csv), [fixed decisions](DECISIONS.md), [training audit](training_primary100000.json), [novelty rows](novelty.csv).

The JSON includes full nn_lib bins/quantiles for every set, valid-key counts, invalid candidates, candidate-count distributions, search/cap saturation and runtime. Source corpus contains no measured-library identity and no frozen benchmark/alias identity; per-query parents use the existing visibility masks. No public-board projection; differences below the 0.03 public noise floor do not establish superiority.

| Cost group | n | Δ MRR vs control [95%] |
|---|---:|---:|
| class1_refs | 480 | -0.001980 [-0.003890, -0.000243] |
| class2_A | 379 | -0.002751 [-0.005321, -0.000654] |
| class2_B | 230 | -0.004267 [-0.008675, -0.000327] |
| regrouped_kept | 230 | -0.004877 [-0.009085, -0.000994] |
| regrouped_resampled | 230 | -0.006348 [-0.010842, -0.002119] |

Cost groups overlap and must not be added. Costs use held-out crossfit2 predictions, not v20 in-sample outputs.
