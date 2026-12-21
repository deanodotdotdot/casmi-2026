# GLACIER's term and the fragment terms together: the rule's reading

By the rule of [ranking-stage-decoupled.md](../../docs/ranking-stage-decoupled.md), section 7a, pre-registered on 14 November 2026 with this script. Board-like MRR@25 (the library rule, the query's own twins hidden), paired by molecule [95 % interval from 2,000 resamples, seed 0].

The two candidates: **reuse** runs the shipped sets `ranker-glacier` and `ranker-fragments-analogues` combined by name (`ranker-glacier+ranker-fragments-analogues`; nothing fitted); **refit** has f, l and an fitted around GLACIER's term, read out of fold on the development datasets and with the weights fitted on every development fold on the external check, the numbers of the named set `ranker-glacier-fragments-analogues`.

*The user's decision of 15 November 2026:* both candidates are submitted to the public board, which compares them. Point 4's choice and point 6's three conditions are recorded and decide nothing; the forecast of point 7 is written for each candidate; `ranker-glacier` stays the default.

## The conditions of point 6, the forecasts of point 7 (recorded, gating nothing)

| candidate | (a) key row's lower end above −0.02 | (b) Enveda natural products' lower end above −0.02 | (c) key row's difference above zero | all three | the forecast (range) |
|---|---|---|---|---|---|
| reuse (`ranker-glacier+ranker-fragments-analogues`) | True | True | True | True | 0.427 (0.411 to 0.444) |
| refit (`ranker-glacier-fragments-analogues`) | True | True | True | True | 0.420 (0.405 to 0.435) |

The forecast: 0.392 + 0.57 x the key row's difference (pipeline/docs/ranking-stage-decoupled.md, section 7a, point 7). Its weakness: 0.57 was fitted on three board moves, all of them changes of these same terms or weights; the two moves that brought GLACIER's simulations in beat the row's forecast by 0.069 and 0.025 (pipeline/results/evaluation/board_moves/board_moves.md). Reading the board: within 0.03 of 0.392 is not evidence either way; 0.422 or more is a gain; 0.362 or less a loss; a board difference under 0.03 between the two candidates does not tell them apart. Finals: the user's decision; section 7a, point 8 proposes to keep ranker-glacier (0.392) in every case.

**Between the candidates** (the key row, refit − reuse): 0.391 → 0.378, -0.013 [-0.027, +0.000] (12 up, 33 down) (n 172); 0.57 × it: -0.007 (-0.015 to +0.000). A board difference under 0.03 between the two candidates does not tell them apart.

## The public board (point 8; recorded 2026-11-15)

The submissions: 2026-11-15 02:57 UTC, from commit 236c15f6: the notebook mass-spec-pipeline-submit-reuse, version 1 (Kaggle submission 58365929), and the notebook mass-spec-pipeline-submit-refit, version 1 (Kaggle submission 58365931); pipeline/deploy/README.md, "Submissions". `ranker-glacier` scored 0.392.

| candidate | public score | against `ranker-glacier` | the reading written before the submission | the forecast (range) | score − forecast | inside the range | the board's move over the key row's difference (the forecast's factor) |
|---|---:|---:|---|---|---:|---|---:|
| reuse (`ranker-glacier+ranker-fragments-analogues`) | 0.408 | +0.016 | within 0.03 of 0.392: not evidence either way | 0.427 (0.411 to 0.444) | -0.019 | False | 0.26 (0.57) |
| refit (`ranker-glacier-fragments-analogues`) | 0.409 | +0.017 | within 0.03 of 0.392: not evidence either way | 0.420 (0.405 to 0.435) | -0.011 | True | 0.35 (0.57) |

**Between the candidates on the board** (refit − reuse): +0.001, forecast -0.007. Under 0.03: the board does not tell the two candidates apart.

## The choice (point 4; recorded, deciding nothing since 15 November 2026)

2026-11-15. Molecules: Enveda natural products 14, TIMS Bench plant standards 1, Public natural products 178. Refit − reuse: 0.568 → 0.564, -0.004 [-0.017, +0.009] (7 up, 21 down). The rule would have chosen: **reuse**.

## The development datasets (point 5)

| dataset | comparison | every molecule (folds 0 to 4) | the ranker never saw (folds 0 to 4) | never seen, no reference spectrum left, reachable, annotated answer (folds 0 to 4) |
|---|---|---|---|---|
| Enveda natural products | `ranker-glacier` → reuse | 0.821 → 0.832, +0.011 [-0.001, +0.024] (12 up, 3 down) (n 168) | 0.821 → 0.832, +0.011 [-0.001, +0.024] (12 up, 3 down) (n 168) | – (n 0) |
| Enveda natural products | `ranker-glacier` → refit | 0.821 → 0.833, +0.013 [+0.004, +0.024] (11 up, 2 down) (n 168) | 0.821 → 0.833, +0.013 [+0.004, +0.024] (11 up, 2 down) (n 168) | – (n 0) |
| Enveda natural products | `ranker-glacier` → `ranker-fragments-analogues` | 0.821 → 0.824, +0.004 [-0.014, +0.022] (14 up, 7 down) (n 168) | 0.821 → 0.824, +0.004 [-0.014, +0.022] (14 up, 7 down) (n 168) | – (n 0) |
| Enveda natural products | reuse → refit | 0.832 → 0.833, +0.002 [-0.010, +0.014] (3 up, 5 down) (n 168) | 0.832 → 0.833, +0.002 [-0.010, +0.014] (3 up, 5 down) (n 168) | – (n 0) |
| TIMS Bench plant standards | `ranker-glacier` → reuse | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) |
| TIMS Bench plant standards | `ranker-glacier` → refit | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) |
| TIMS Bench plant standards | `ranker-glacier` → `ranker-fragments-analogues` | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) |
| TIMS Bench plant standards | reuse → refit | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) |
| Public natural products | `ranker-glacier` → reuse | 0.691 → 0.707, +0.017 [+0.011, +0.022] (421 up, 229 down) (n 3226) | 0.643 → 0.667, +0.024 [+0.016, +0.033] (125 up, 40 down) (n 844) | 0.488 → 0.525, +0.037 [-0.026, +0.116] (7 up, 7 down) (n 34) |
| Public natural products | `ranker-glacier` → refit | 0.691 → 0.706, +0.015 [+0.011, +0.020] (393 up, 195 down) (n 3226) | 0.643 → 0.663, +0.021 [+0.013, +0.028] (120 up, 38 down) (n 844) | 0.488 → 0.517, +0.029 [-0.007, +0.079] (8 up, 5 down) (n 34) |
| Public natural products | `ranker-glacier` → `ranker-fragments-analogues` | 0.691 → 0.708, +0.017 [+0.010, +0.024] (509 up, 336 down) (n 3226) | 0.643 → 0.658, +0.015 [+0.004, +0.027] (131 up, 88 down) (n 844) | 0.488 → 0.482, -0.006 [-0.064, +0.058] (5 up, 10 down) (n 34) |
| Public natural products | reuse → refit | 0.707 → 0.706, -0.001 [-0.004, +0.002] (137 up, 183 down) (n 3226) | 0.667 → 0.663, -0.003 [-0.007, +0.001] (26 up, 55 down) (n 844) | 0.525 → 0.517, -0.008 [-0.067, +0.041] (4 up, 4 down) (n 34) |
| GNPS timsTOF stress | `ranker-glacier` → reuse | 0.659 → 0.664, +0.005 [+0.004, +0.006] (259 up, 93 down) (n 8012) | 0.458 → 0.463, +0.005 [+0.003, +0.007] (74 up, 31 down) (n 2341) | 0.478 → 0.484, +0.006 [-0.009, +0.021] (4 up, 1 down) (n 32) |
| GNPS timsTOF stress | `ranker-glacier` → refit | 0.659 → 0.663, +0.004 [+0.003, +0.005] (239 up, 87 down) (n 8012) | 0.458 → 0.460, +0.003 [+0.001, +0.005] (66 up, 31 down) (n 2341) | 0.478 → 0.482, +0.004 [-0.011, +0.019] (3 up, 2 down) (n 32) |
| GNPS timsTOF stress | `ranker-glacier` → `ranker-fragments-analogues` | 0.659 → 0.661, +0.002 [-0.000, +0.004] (306 up, 209 down) (n 8012) | 0.458 → 0.458, +0.000 [-0.004, +0.005] (83 up, 72 down) (n 2341) | 0.478 → 0.509, +0.031 [-0.033, +0.106] (5 up, 4 down) (n 32) |
| GNPS timsTOF stress | reuse → refit | 0.664 → 0.663, -0.001 [-0.002, -0.001] (51 up, 125 down) (n 8012) | 0.463 → 0.460, -0.002 [-0.004, -0.001] (12 up, 42 down) (n 2341) | 0.484 → 0.482, -0.002 [-0.005, +0.000] (0 up, 3 down) (n 32) |

| dataset | candidate | molecules | first guess changed against `ranker-glacier` | between two formulas | within one formula |
|---|---|---:|---:|---:|---:|
| Enveda natural products | reuse | 171 | 6 | 0 | 6 |
| Enveda natural products | refit | 171 | 5 | 1 | 4 |
| TIMS Bench plant standards | reuse | 17 | 1 | 0 | 1 |
| TIMS Bench plant standards | refit | 17 | 1 | 0 | 1 |
| Public natural products | reuse | 3,331 | 363 | 5 | 358 |
| Public natural products | refit | 3,331 | 292 | 7 | 285 |
| GNPS timsTOF stress | reuse | 8,020 | 525 | 87 | 438 |
| GNPS timsTOF stress | refit | 8,020 | 507 | 118 | 389 |

Point 6 (b), Enveda natural products, every molecule of folds 0 to 4: reuse 0.821 → 0.832, +0.011 [-0.001, +0.024] (12 up, 3 down); refit 0.821 → 0.833, +0.013 [+0.004, +0.024] (11 up, 2 down).

## The external check (read once)

| dataset | comparison | every molecule | the ranker never saw | never seen, no reference spectrum left, reachable, annotated answer (the key row) |
|---|---|---|---|---|
| CASMI 2022 transfer | `ranker-glacier` → reuse | 0.381 → 0.417, +0.036 [+0.024, +0.050] (120 up, 22 down) (n 468) | 0.309 → 0.350, +0.041 [+0.027, +0.055] (116 up, 20 down) (n 396) | 0.330 → 0.391, +0.061 [+0.034, +0.092] (59 up, 10 down) (n 172) |
| CASMI 2022 transfer | `ranker-glacier` → refit | 0.381 → 0.413, +0.032 [+0.021, +0.045] (103 up, 23 down) (n 468) | 0.309 → 0.345, +0.036 [+0.023, +0.050] (100 up, 21 down) (n 396) | 0.330 → 0.378, +0.048 [+0.024, +0.076] (52 up, 12 down) (n 172) |
| CASMI 2022 transfer | `ranker-glacier` → `ranker-fragments-analogues` | 0.381 → 0.395, +0.014 [-0.003, +0.032] (108 up, 75 down) (n 468) | 0.309 → 0.321, +0.012 [-0.007, +0.032] (101 up, 73 down) (n 396) | 0.330 → 0.367, +0.037 [+0.002, +0.075] (59 up, 32 down) (n 172) |
| CASMI 2022 transfer | reuse → refit | 0.417 → 0.413, -0.004 [-0.010, +0.002] (27 up, 57 down) (n 468) | 0.350 → 0.345, -0.005 [-0.012, +0.001] (27 up, 55 down) (n 396) | 0.391 → 0.378, -0.013 [-0.027, +0.000] (12 up, 33 down) (n 172) |
| CASMI 2017 | `ranker-glacier` → reuse | 0.693 → 0.712, +0.019 [+0.001, +0.040] (15 up, 10 down) (n 164) | 0.585 → 0.592, +0.007 [-0.027, +0.048] (8 up, 6 down) (n 49) | 0.392 → 0.429, +0.038 [-0.029, +0.142] (3 up, 3 down) (n 16) |
| CASMI 2017 | `ranker-glacier` → refit | 0.693 → 0.708, +0.015 [+0.003, +0.030] (16 up, 10 down) (n 164) | 0.585 → 0.592, +0.007 [-0.005, +0.021] (9 up, 5 down) (n 49) | 0.392 → 0.399, +0.007 [-0.028, +0.047] (4 up, 3 down) (n 16) |
| CASMI 2017 | `ranker-glacier` → `ranker-fragments-analogues` | 0.693 → 0.702, +0.009 [-0.017, +0.035] (17 up, 19 down) (n 164) | 0.585 → 0.563, -0.022 [-0.070, +0.032] (7 up, 12 down) (n 49) | 0.392 → 0.336, -0.055 [-0.129, +0.003] (3 up, 7 down) (n 16) |
| CASMI 2017 | reuse → refit | 0.712 → 0.708, -0.004 [-0.016, +0.007] (8 up, 6 down) (n 164) | 0.592 → 0.592, -0.000 [-0.030, +0.030] (5 up, 4 down) (n 49) | 0.429 → 0.399, -0.031 [-0.094, +0.002] (2 up, 2 down) (n 16) |

| dataset | candidate | molecules | first guess changed against `ranker-glacier` | between two formulas | within one formula |
|---|---|---:|---:|---:|---:|
| CASMI 2022 transfer | reuse | 467 | 89 | 3 | 86 |
| CASMI 2022 transfer | refit | 467 | 75 | 4 | 71 |
| CASMI 2017 | reuse | 163 | 14 | 0 | 14 |
| CASMI 2017 | refit | 163 | 11 | 0 | 11 |

## The runs read

Each checked before it was read: the library on with the query's own twins hidden, and the weights named here.

- choice, Enveda natural products, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/enveda_natural_products/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- choice, Enveda natural products, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/enveda_natural_products/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/fits/refit/joint_ana/enveda_natural_products.parquet`, SHA-256 3fc74492e66c)
- choice, TIMS Bench plant standards, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/timsbench_plant_standards/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- choice, TIMS Bench plant standards, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/timsbench_plant_standards/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/fits/refit/joint_ana/timsbench_plant_standards.parquet`, SHA-256 4dff0d264dc5)
- choice, Public natural products, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/public_natural_products/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- choice, Public natural products, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/public_natural_products/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/fits/refit/joint_ana/public_natural_products.parquet`, SHA-256 6717e203e63c)
- development, Enveda natural products, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/enveda_natural_products/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- development, Enveda natural products, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/enveda_natural_products/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/fits/refit/joint_ana/enveda_natural_products.parquet`, SHA-256 3fc74492e66c)
- development, Enveda natural products, ranker-glacier: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/enveda_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_twins_run` (the set `ranker-glacier`)
- development, Enveda natural products, ranker-fragments-analogues: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/enveda_natural_products/up_to_3_spectra/isomer_rank_ranker_fragments_analogues_twins_run` (the set `ranker-fragments-analogues`)
- development, TIMS Bench plant standards, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/timsbench_plant_standards/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- development, TIMS Bench plant standards, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/timsbench_plant_standards/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/fits/refit/joint_ana/timsbench_plant_standards.parquet`, SHA-256 4dff0d264dc5)
- development, TIMS Bench plant standards, ranker-glacier: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/timsbench_plant_standards/up_to_3_spectra/isomer_rank_ranker_glacier_twins_run` (the set `ranker-glacier`)
- development, TIMS Bench plant standards, ranker-fragments-analogues: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/timsbench_plant_standards/up_to_3_spectra/isomer_rank_ranker_fragments_analogues_twins_run` (the set `ranker-fragments-analogues`)
- development, Public natural products, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/public_natural_products/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- development, Public natural products, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/public_natural_products/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/fits/refit/joint_ana/public_natural_products.parquet`, SHA-256 6717e203e63c)
- development, Public natural products, ranker-glacier: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/public_natural_products/up_to_3_spectra/isomer_rank_ranker_glacier_twins_run` (the set `ranker-glacier`)
- development, Public natural products, ranker-fragments-analogues: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/public_natural_products/up_to_3_spectra/isomer_rank_ranker_fragments_analogues_twins_run` (the set `ranker-fragments-analogues`)
- development, GNPS timsTOF stress, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/gnps_timstof_stress/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- development, GNPS timsTOF stress, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/gnps_timstof_stress/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/fits/refit/joint_ana/gnps_timstof_stress.parquet`, SHA-256 24133c43816d)
- development, GNPS timsTOF stress, ranker-glacier: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/gnps_timstof_stress/up_to_3_spectra/isomer_rank_ranker_glacier_twins_run` (the set `ranker-glacier`)
- development, GNPS timsTOF stress, ranker-fragments-analogues: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/gnps_timstof_stress/up_to_3_spectra/isomer_rank_ranker_fragments_analogues_twins_run` (the set `ranker-fragments-analogues`)
- external, CASMI 2022 transfer, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/casmi2022_transfer/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- external, CASMI 2022 transfer, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/casmi2022_transfer/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/weights/refit_all/casmi2022_transfer.parquet`, SHA-256 a407eb01ee99)
- external, CASMI 2022 transfer, ranker-glacier: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/casmi2022_transfer/up_to_3_spectra/isomer_rank_ranker_glacier_twins_run` (the set `ranker-glacier`)
- external, CASMI 2022 transfer, ranker-fragments-analogues: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/casmi2022_transfer/up_to_3_spectra/isomer_rank_ranker_fragments_analogues_twins_run` (the set `ranker-fragments-analogues`)
- external, CASMI 2017, reuse: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/casmi2017/isomer_rank_reuse` (the set `ranker-glacier+ranker-fragments-analogues`)
- external, CASMI 2017, refit: `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/casmi2017/isomer_rank_refit` (the weights file `/home/dean/mass-spec-ranking-stage-decoupled/build/combined_set/weights/refit_all/casmi2017.parquet`, SHA-256 27582753acc6)
- external, CASMI 2017, ranker-glacier: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/casmi2017/up_to_3_spectra/isomer_rank_ranker_glacier_twins_run` (the set `ranker-glacier`)
- external, CASMI 2017, ranker-fragments-analogues: `/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new/casmi2017/up_to_3_spectra/isomer_rank_ranker_fragments_analogues_twins_run` (the set `ranker-fragments-analogues`)

