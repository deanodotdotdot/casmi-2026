# The public board's moves against CASMI 2022 transfer's

2026-11-14. Written by [`scripts/board_moves.py`](../scripts/board_moves.py) from [`board_moves.json`](board_moves.json). Every number is a reading
already made on CASMI 2022 transfer (the external check), tabulated again: no weight of the pipeline was fitted or chosen on it here.
The one number fitted below, the factor that fits six of the moves best, describes the moves and is used nowhere.

**The row** is AGENTS.md's: CASMI 2022 transfer's molecules the ranker never saw, reachable, with no reference spectrum left and an annotated answer (172 molecules). Board-like MRR@25; a molecule a table lacks counts 0.

## The eight moves

| change | board move | row move | 0.57 × row | miss |
|---|---:|---:|---:|---:|
| formula-only → the ranker (version 3 → version 4) | +0.076 | +0.143 | +0.082 | -0.006 |
| fixed cut → cut by share (version 4 → version 6) | +0.000 | +0.001 | +0.001 | -0.001 |
| **ranker retrained with GLACIER's simulations (sim50) (version 6 → version 7)** | +0.083 | +0.024 | +0.014 | +0.069 |
| sim50 → sim67 (more of GLACIER's simulations in the ranker's training) (version 7 → version 8) | +0.001 | -0.014 | -0.008 | +0.009 |
| λ 0.5 and b 70 (version 8 → version 10) * | -0.020 | -0.029 | -0.016 | -0.004 |
| fragment and analogue terms on those weights (version 10 → version 9) * | +0.043 | +0.068 | +0.038 | +0.004 |
| fragment and analogue terms, flat (version 8 → version 12) * | +0.038 | +0.070 | +0.040 | -0.002 |
| **GLACIER's term (version 8 → glacier version 1)** | +0.044 | +0.033 | +0.019 | +0.025 |

\* a move the factor was fitted on: it was chosen on 13 November 2026 to fit the three moves of that day (versions 8 → 10, 8 → 9 and 8 → 12; [joint_evidence.md](../../isomer_rank/joint_evidence.md)), and version 10 → 9 is the difference of two of them.

- **6 of the 6 moves that do not bring GLACIER's simulations in follow 0.57 of the row's gain within 0.01** (the largest miss 0.009; the factor that fits those 6 best, through zero, is 0.549). Most of that agreement is not a test: the factor was fitted on 3 of them, and of the other 3 (3 within 0.01) only version 3 → version 4 moved the board by 0.03 or more (board +0.076, forecast +0.082). These moves include sim50 → sim67, a change in how much of GLACIER's simulations the ranker was trained on.
- **The two changes that brought GLACIER's simulations in moved the board much more than the row forecast**: the first ranker trained with them (sim50) by +0.069 more, and GLACIER's term by +0.025 more. The row does not forecast such a change.
- **The board's noise.** The archive treats board differences under 0.03 as noise (`legacy-pipeline/POLICY.md`); the public board scores about 125 molecules, where one molecule moved from rank 2 to rank 1 is worth 0.004. 3 of the eight board moves are smaller than 0.03: on those the board cannot tell the rule's forecast from no move at all.

## The readings

| pipeline | notebook | public board | the row: never seen, reachable, no reference spectrum left, annotated answer (172) | the same stratum, PubChem-only answer (201) | never seen, reachable, no reference spectrum left (373) | every molecule (468) |
|---|---|---:|---:|---:|---:|---:|
| formula-only, fixed cut | version 3 | 0.188 | 0.143 | 0.065 | 0.101 | 0.215 |
| the ranker (final30), fixed cut | version 4 | 0.264 | 0.286 | 0.144 | 0.210 | 0.302 |
| the ranker (final30), cut by share | version 6 | 0.264 | 0.287 | 0.126 | 0.200 | 0.314 |
| the ranker (sim50) | version 7 | 0.347 | 0.311 | 0.181 | 0.241 | 0.348 |
| the ranker (sim67) | version 8 | 0.348 | 0.297 | 0.177 | 0.232 | 0.343 |
| the ranker, λ 0.5 and b 70 | version 10 | 0.328 | 0.268 | 0.229 | 0.247 | 0.357 |
| fragments and analogues on those weights | version 9 | 0.371 | 0.336 | 0.269 | 0.300 | 0.399 |
| ranker-fragments-analogues (flat) | version 12 | 0.386 | 0.367 | 0.231 | 0.294 | 0.395 |
| ranker-glacier (the ranker with GLACIER's term) | glacier version 1 | 0.392 | 0.330 | 0.238 | 0.280 | 0.381 |

The moves on every stratum:

| change | board | the row (172) | PubChem-only (201) | the stratum (373) | every molecule (468) |
|---|---:|---:|---:|---:|---:|
| formula-only → the ranker | +0.076 | +0.143 | +0.079 | +0.109 | +0.086 |
| fixed cut → cut by share | +0.000 | +0.001 | -0.018 | -0.009 | +0.012 |
| ranker retrained with GLACIER's simulations (sim50) | +0.083 | +0.024 | +0.055 | +0.041 | +0.034 |
| sim50 → sim67 (more of GLACIER's simulations in the ranker's training) | +0.001 | -0.014 | -0.004 | -0.009 | -0.005 |
| λ 0.5 and b 70 | -0.020 | -0.029 | +0.052 | +0.015 | +0.014 |
| fragment and analogue terms on those weights | +0.043 | +0.068 | +0.040 | +0.053 | +0.042 |
| fragment and analogue terms, flat | +0.038 | +0.070 | +0.054 | +0.061 | +0.052 |
| GLACIER's term | +0.044 | +0.033 | +0.061 | +0.048 | +0.038 |

- **PubChem-only answers.** λ 0.5 and b 70 gained +0.052 on the stratum's PubChem-only answers and the board moved -0.020; GLACIER's term gained +0.061 on them and the board moved +0.044. A gain on the PubChem-only answers forecasts the board neither way: once the board went against it, once with it.
- **Sources.** The places: `pipeline_readings/per_molecule.csv` (the sets ranker-fragments-analogues and ranker-glacier), `pipeline_readings/submitted_2026-11-11`, `-12` and `-13` (versions 3, 4, 8, 9 and 10), and [`places.csv`](places.csv) (versions 6 and 7, copied from the table at commit `ffa0997` and from the sim50 reading). The board: `pipeline/deploy/README.md`, "Submissions".
