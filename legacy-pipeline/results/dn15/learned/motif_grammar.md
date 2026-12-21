# motif_grammar

Adaptive DEV experiment. Frozen channel and published insertion rule measured.

Control: frozen round10 mass_feasible; full 2,146 DEV molecules, hard proxy n=1,010. All baseline rows preserved, plus a separate 1,200-new-key budget. Radius .7 retains the depth-1000 post-filter approximation. Intervals are descriptive, paired, unadjusted for 15-arm selection. Frozen final30 ranking inherits possible alias-negative exposure; the JSON also reports the fixed 2,125-ID alias-clean subset, including all 1,010 hard IDs.

| Condition | Group | n | Control reach | Raw / capped reach | New capped [95% reach-rate interval] | New-candidate queries | Δ MRR |
|---|---|---:|---:|---:|---|---:|---:|
| exact | all | 2146 | 279 | 293 / 293 | 14 (+0.006524 [+0.003262, +0.010252]) | 1881 | -0.002610 |
| exact | would-be A | 894 | 242 | 251 / 251 | 9 (+0.010067 [+0.004474, +0.016779]) | 835 | -0.004922 |
| exact | would-be B | 242 | 19 | 22 / 22 | 3 (+0.012397 [+0.000000, +0.028926]) | 227 | -0.002479 |
| exact | would-be 3 | 1010 | 18 | 20 / 20 | 2 (+0.001980 [+0.000000, +0.004950]) | 819 | -0.000594 |
| r0.7 | all | 2146 | 196 | 212 / 212 | 16 (+0.007456 [+0.004194, +0.011184]) | 1875 | -0.001025 |
| r0.7 | would-be A | 894 | 174 | 187 / 187 | 13 (+0.014541 [+0.007830, +0.022371]) | 832 | -0.002573 |
| r0.7 | would-be B | 242 | 8 | 9 / 9 | 1 (+0.004132 [+0.000000, +0.012397]) | 227 | +0.002066 |
| r0.7 | would-be 3 | 1010 | 14 | 16 / 16 | 2 (+0.001980 [+0.000000, +0.004950]) | 816 | -0.000396 |

[Full reading](motif_grammar_readings.json), [paired per-molecule table](motif_grammar_paired.csv), [generation coverage](motif_grammar_per_molecule.csv), [fixed decisions](DECISIONS.md), [training audit](training_primary100000.json), [novelty rows](novelty.csv).

The JSON includes full nn_lib bins/quantiles for every set, valid-key counts, invalid candidates, candidate-count distributions, search/cap saturation and runtime. Source corpus contains no measured-library identity and no frozen benchmark/alias identity; per-query parents use the existing visibility masks. No public-board projection; differences below the 0.03 public noise floor do not establish superiority.

| Cost group | n | Δ MRR vs control [95%] |
|---|---:|---:|
| class1_refs | 480 | +0.000539 [-0.001044, +0.002186] |
| class2_A | 379 | +0.001078 [-0.001028, +0.003209] |
| class2_B | 230 | +0.004234 [+0.000725, +0.008333] |
| regrouped_kept | 230 | +0.005943 [+0.001306, +0.010933] |
| regrouped_resampled | 230 | +0.005304 [+0.000621, +0.010397] |

Cost groups overlap and must not be added. Costs use held-out crossfit2 predictions, not v20 in-sample outputs.
