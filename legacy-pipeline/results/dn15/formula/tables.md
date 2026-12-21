# Paired coverage and scores

4,000 paired bootstrap replicates; descriptive, unadjusted for the 15-arm round. All baseline answers are retained.

| Arm | Mask | Population | n | Baseline reach | Raw / capped reach | New raw / capped | Capped reach Δ [95% CI] |
|---|---|---|---:|---:|---:|---:|---|
| edge_swap | exact | all | 2146 | 279 | 296 / 288 | 17 / 9 | +0.004194 [+0.001864, +0.006990] |
| edge_swap | exact | would-be A | 894 | 242 | 256 / 251 | 14 / 9 | +0.010067 [+0.004474, +0.016779] |
| edge_swap | exact | would-be B | 242 | 19 | 21 / 19 | 2 / 0 | +0.000000 [+0.000000, +0.000000] |
| edge_swap | exact | would-be 3 | 1010 | 18 | 19 / 18 | 1 / 0 | +0.000000 [+0.000000, +0.000000] |
| edge_swap | r0.7 | all | 2146 | 196 | 211 / 205 | 15 / 9 | +0.004194 [+0.001864, +0.006990] |
| edge_swap | r0.7 | would-be A | 894 | 174 | 188 / 183 | 14 / 9 | +0.010067 [+0.004474, +0.016779] |
| edge_swap | r0.7 | would-be B | 242 | 8 | 9 / 8 | 1 / 0 | +0.000000 [+0.000000, +0.000000] |
| edge_swap | r0.7 | would-be 3 | 1010 | 14 | 14 / 14 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |
| atom_bond_reconstruction | exact | all | 2146 | 279 | 280 / 280 | 1 / 1 | +0.000466 [+0.000000, +0.001398] |
| atom_bond_reconstruction | exact | would-be A | 894 | 242 | 242 / 242 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |
| atom_bond_reconstruction | exact | would-be B | 242 | 19 | 19 / 19 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |
| atom_bond_reconstruction | exact | would-be 3 | 1010 | 18 | 19 / 19 | 1 / 1 | +0.000990 [+0.000000, +0.002970] |
| atom_bond_reconstruction | r0.7 | all | 2146 | 196 | 197 / 197 | 1 / 1 | +0.000466 [+0.000000, +0.001398] |
| atom_bond_reconstruction | r0.7 | would-be A | 894 | 174 | 174 / 174 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |
| atom_bond_reconstruction | r0.7 | would-be B | 242 | 8 | 8 / 8 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |
| atom_bond_reconstruction | r0.7 | would-be 3 | 1010 | 14 | 15 / 15 | 1 / 1 | +0.000990 [+0.000000, +0.002970] |
| formula_beam | exact | all | 2146 | 279 | 280 / 280 | 1 / 1 | +0.000466 [+0.000000, +0.001398] |
| formula_beam | exact | would-be A | 894 | 242 | 243 / 243 | 1 / 1 | +0.001119 [+0.000000, +0.003356] |
| formula_beam | exact | would-be B | 242 | 19 | 19 / 19 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |
| formula_beam | exact | would-be 3 | 1010 | 18 | 18 / 18 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |
| formula_beam | r0.7 | all | 2146 | 196 | 197 / 197 | 1 / 1 | +0.000466 [+0.000000, +0.001398] |
| formula_beam | r0.7 | would-be A | 894 | 174 | 175 / 175 | 1 / 1 | +0.001119 [+0.000000, +0.003356] |
| formula_beam | r0.7 | would-be B | 242 | 8 | 8 / 8 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |
| formula_beam | r0.7 | would-be 3 | 1010 | 14 | 14 / 14 | 0 / 0 | +0.000000 [+0.000000, +0.000000] |

| Arm | Mask | Population | MRR | MRR Δ [95% CI] | Gained / lost |
|---|---|---|---:|---|---:|
| edge_swap | exact | all | 0.051258 | +0.000466 [-0.000559, +0.001538] | 8 / 6 |
| edge_swap | exact | would-be A | 0.106488 | +0.001007 [-0.001342, +0.003468] | 7 / 6 |
| edge_swap | exact | would-be B | 0.033884 | +0.000413 [+0.000000, +0.001240] | 1 / 0 |
| edge_swap | exact | would-be 3 | 0.006535 | +0.000000 [+0.000000, +0.000000] | 0 / 0 |
| edge_swap | r0.7 | all | 0.028938 | -0.001072 [-0.002330, +0.000093] | 3 / 9 |
| edge_swap | r0.7 | would-be A | 0.063535 | -0.002573 [-0.005593, +0.000224] | 3 / 9 |
| edge_swap | r0.7 | would-be B | 0.014463 | +0.000000 [+0.000000, +0.000000] | 0 / 0 |
| edge_swap | r0.7 | would-be 3 | 0.001782 | +0.000000 [+0.000000, +0.000000] | 0 / 0 |
| atom_bond_reconstruction | exact | all | 0.051398 | +0.000606 [-0.000373, +0.001678] | 7 / 5 |
| atom_bond_reconstruction | exact | would-be A | 0.106935 | +0.001454 [-0.000895, +0.004027] | 7 / 5 |
| atom_bond_reconstruction | exact | would-be B | 0.033471 | +0.000000 [+0.000000, +0.000000] | 0 / 0 |
| atom_bond_reconstruction | exact | would-be 3 | 0.006535 | +0.000000 [+0.000000, +0.000000] | 0 / 0 |
| atom_bond_reconstruction | r0.7 | all | 0.030429 | +0.000419 [-0.000093, +0.001165] | 3 / 1 |
| atom_bond_reconstruction | r0.7 | would-be A | 0.067114 | +0.001007 [-0.000224, +0.002796] | 3 / 1 |
| atom_bond_reconstruction | r0.7 | would-be B | 0.014463 | +0.000000 [+0.000000, +0.000000] | 0 / 0 |
| atom_bond_reconstruction | r0.7 | would-be 3 | 0.001782 | +0.000000 [+0.000000, +0.000000] | 0 / 0 |
| formula_beam | exact | all | 0.014818 | -0.035974 [-0.041379, -0.030661] | 4 / 174 |
| formula_beam | exact | would-be A | 0.030089 | -0.075391 [-0.087025, -0.064091] | 4 / 152 |
| formula_beam | exact | would-be B | 0.011983 | -0.021488 [-0.034711, -0.010331] | 0 / 12 |
| formula_beam | exact | would-be 3 | 0.001980 | -0.004554 [-0.007624, -0.001980] | 0 / 10 |
| formula_beam | r0.7 | all | 0.008807 | -0.021202 [-0.025722, -0.016961] | 7 / 107 |
| formula_beam | r0.7 | would-be A | 0.018121 | -0.047987 [-0.058054, -0.038143] | 7 / 99 |
| formula_beam | r0.7 | would-be B | 0.009091 | -0.005372 [-0.012397, +0.000000] | 0 / 3 |
| formula_beam | r0.7 | would-be 3 | 0.000495 | -0.001287 [-0.002871, -0.000198] | 0 / 5 |

| Arm | Mask | Population | New candidate queries | Valid new keys (raw / capped) | Cap exceeded / search budget reached | Summed generation seconds |
|---|---|---|---:|---:|---:|---:|
| edge_swap | exact | all | 532 | 1078952 / 397595 | 491 / 503 | 15730.3 |
| edge_swap | exact | would-be A | 296 | 579015 / 220155 | 270 / 277 | 11403.1 |
| edge_swap | exact | would-be B | 39 | 78243 / 28984 | 36 / 37 | 854.7 |
| edge_swap | exact | would-be 3 | 197 | 421694 / 148456 | 185 / 189 | 3472.6 |
| edge_swap | r0.7 | all | 511 | 1030556 / 382242 | 473 / 483 | 13813.1 |
| edge_swap | r0.7 | would-be A | 278 | 539228 / 207096 | 255 / 260 | 9958.2 |
| edge_swap | r0.7 | would-be B | 38 | 75880 / 28226 | 35 / 36 | 632.5 |
| edge_swap | r0.7 | would-be 3 | 195 | 415448 / 146920 | 183 / 187 | 3222.4 |
| atom_bond_reconstruction | exact | all | 529 | 405446 / 295063 | 218 / 477 | 3748.8 |
| atom_bond_reconstruction | exact | would-be A | 294 | 175883 / 142686 | 94 / 259 | 2015.2 |
| atom_bond_reconstruction | exact | would-be B | 39 | 33038 / 22682 | 19 / 36 | 318.7 |
| atom_bond_reconstruction | exact | would-be 3 | 196 | 196525 / 129695 | 105 / 182 | 1414.9 |
| atom_bond_reconstruction | r0.7 | all | 508 | 389772 / 285800 | 210 / 459 | 3607.9 |
| atom_bond_reconstruction | r0.7 | would-be A | 276 | 164004 / 135252 | 88 / 244 | 1910.3 |
| atom_bond_reconstruction | r0.7 | would-be B | 38 | 32508 / 22389 | 19 / 35 | 287.8 |
| atom_bond_reconstruction | r0.7 | would-be 3 | 194 | 193260 / 128159 | 103 / 180 | 1409.9 |
| formula_beam | exact | all | 2086 | 1119473 / 1109942 | 172 / 2126 | 6134.8 |
| formula_beam | exact | would-be A | 875 | 457942 / 455250 | 55 / 882 | 2664.6 |
| formula_beam | exact | would-be B | 236 | 129002 / 128178 | 19 / 239 | 587.7 |
| formula_beam | exact | would-be 3 | 975 | 532529 / 526514 | 98 / 1005 | 2882.6 |
| formula_beam | r0.7 | all | 2086 | 1119473 / 1109942 | 172 / 2126 | 1904.3 |
| formula_beam | r0.7 | would-be A | 875 | 457942 / 455250 | 55 / 882 | 1185.2 |
| formula_beam | r0.7 | would-be B | 236 | 129002 / 128178 | 19 / 239 | 159.4 |
| formula_beam | r0.7 | would-be 3 | 975 | 532529 / 526514 | 98 / 1005 | 559.7 |

| Arm | Cost group | n | Δ vs mass control [95% CI] | Δ vs pool-only [95% CI] |
|---|---|---:|---|---|
| edge_swap | class1_refs | 480 | +0.000233 [-0.001158, +0.001581] | -0.002926 [-0.004865, -0.001363] |
| edge_swap | class2_A | 379 | +0.001120 [-0.000194, +0.002665] | -0.004137 [-0.006593, -0.002064] |
| edge_swap | class2_B | 230 | +0.001449 [+0.000000, +0.003623] | -0.005732 [-0.009652, -0.002471] |
| edge_swap | regrouped_kept | 230 | +0.000657 [-0.001579, +0.002899] | -0.014785 [-0.020484, -0.009435] |
| edge_swap | regrouped_resampled | 230 | +0.000589 [-0.001594, +0.002826] | -0.014519 [-0.020445, -0.009237] |
| atom_bond_reconstruction | class1_refs | 480 | +0.000956 [+0.000069, +0.002102] | -0.002202 [-0.003819, -0.000868] |
| atom_bond_reconstruction | class2_A | 379 | +0.001120 [-0.000194, +0.002665] | -0.004137 [-0.006593, -0.002064] |
| atom_bond_reconstruction | class2_B | 230 | +0.001449 [+0.000000, +0.003623] | -0.005732 [-0.009652, -0.002471] |
| atom_bond_reconstruction | regrouped_kept | 230 | +0.001304 [+0.000000, +0.003190] | -0.014138 [-0.019883, -0.009027] |
| atom_bond_reconstruction | regrouped_resampled | 230 | +0.001304 [+0.000000, +0.003116] | -0.013804 [-0.019558, -0.008618] |
| formula_beam | class1_refs | 480 | -0.005361 [-0.007820, -0.003219] | -0.008520 [-0.011559, -0.005776] |
| formula_beam | class2_A | 379 | -0.008718 [-0.012236, -0.005448] | -0.013974 [-0.018355, -0.010070] |
| formula_beam | class2_B | 230 | -0.015715 [-0.022076, -0.010165] | -0.022896 [-0.030063, -0.016239] |
| formula_beam | regrouped_kept | 230 | -0.022201 [-0.028850, -0.016258] | -0.037643 [-0.045155, -0.030221] |
| formula_beam | regrouped_resampled | 230 | -0.022697 [-0.029278, -0.016753] | -0.037805 [-0.045545, -0.030391] |

The independently pinned conservative encoder-alias subset has all paired ranking and cost intervals in each arm result JSON. Its 2,125 DEV IDs exclude 21 would-be-A IDs; the hard group is unchanged.
