# The class-2 ranker's first experiments: E0, E0b, E0c and E1 on Modal (28 October 2026)

The four runs of `docs/handoff/ranker_runs_handoff.md`, trained on Modal (one A100 each, `ranker/modal_app.py`, the presets
unchanged) and scored on this laptop with `ranker/score.py` on the benchmark's class-2 condition, tier-A pool, with
`--drop-visible-library`. They decide question B of `docs/rankers/class2_ranker.md` (which DreaMS layers to fine-tune) and
define E1, the baseline every later experiment is read against. **Decision: E0c, every layer at 1e-5; E1 = E0c** (below).
The same day, the E0c replicate with seed 1, E2 (the isomer curriculum) and E4 (the backbone from scratch) followed: "The
later experiments" below. **E2 is the configuration going forward; the DreaMS initialisation stays.** On 29 October
E2's recipe was retrained on the cleaned table with the three admitted sources, for 20 and 30 epochs: **the final
checkpoint is `final30`** (`build/ranker/checkpoints/final/best.pt`, `checkpoints/final/best.pt` on the volume; "The
final checkpoint" below). On 1 November `final30` was retrained with tier-B hard negatives at two shares (`final30B`,
`final30B75`); neither passed the rule written before the runs, so `final30` stays ("final30B: tier-B hard negatives"
below). Every number below is in a committed JSON: the run
records `results/ranker/<run>.json` (training, with the `benchmark` section appended by the scoring) and the score files
`results/benchmark/ranker_<run>_<row>@poolA_t<tier>_class2.scores.json`; the run-against-run differences are in
`results/ranker/regime_pairs.json`. The checkpoints are under `build/ranker/checkpoints/<run>/best.pt` (gitignored) and
on the Modal volume `mass-spec-ranker-data` (`checkpoints/<run>/`).

## Results

MRR@25 with 95 % bootstrap intervals; "gain over blind" is the paired bootstrap difference of the `max` row against the
run's own `spectrum_blind` control on the same molecules (`gain_over_blind` in the record), overall and on the
biology-linked subset (tier 1: 1,193 of 2,634 molecules; tier 2: 2,576 of 3,172). Seconds per step are the mean over
the whole run, with the regime's own rate (after the one frozen warm-up epoch of E0b and E0c) in brackets; GPU hours are
the training function's elapsed time from the record (data loading, training and validation; the container's billed
time adds its start-up). The validation `rest` MRR@25 is the best epoch's, on the 995 non-enveda-180 validation
molecules. The `np` slice is the 245 Enveda natural-product molecules of tier 1.

| run | regime | GPU | epochs run | best epoch | s per step (regime) | GPU hours | val rest MRR@25 | tier-1 class-2 MRR@25 (max) | tier-1 gain over blind | tier-1 gain, linked | tier-2 MRR@25 (max) | tier-2 gain over blind | tier-2 gain, linked | np slice MRR@25 | spectrum-blind t1 | library-first t1 | enveda-180 in top-5 wrong, np |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | `frozen` | NVIDIA A100-SXM4-80GB | 20 | 17 | 0.122 (0.122) | 0.37 | 0.608 | 0.449 [0.432, 0.464] | +0.268 [+0.251, +0.282] | +0.325 [+0.300, +0.348] | 0.439 [0.426, 0.456] | +0.306 [+0.293, +0.320] | +0.285 [+0.268, +0.299] | 0.398 | 0.181 | 0.372 | 0.060 |
| E0b | `lower_frozen` | NVIDIA A100 80GB PCIe | 20 | 20 | 0.155 (0.156) | 0.45 | 0.655 | 0.470 [0.455, 0.486] | +0.273 [+0.258, +0.289] | +0.324 [+0.300, +0.347] | 0.458 [0.444, 0.473] | +0.323 [+0.309, +0.338] | +0.299 [+0.284, +0.316] | 0.422 | 0.197 | 0.372 | 0.050 |
| E0c | `all` | NVIDIA A100-SXM4-80GB | 14 | 11 | 0.174 (0.178) | 0.36 | 0.669 | 0.480 [0.463, 0.496] | +0.265 [+0.249, +0.280] | +0.333 [+0.310, +0.356] | 0.467 [0.453, 0.482] | +0.332 [+0.318, +0.347] | +0.309 [+0.294, +0.326] | 0.452 | 0.214 | 0.372 | 0.044 |
| E1 | `frozen` | NVIDIA A100-SXM4-40GB | 20 | 17 | 0.128 (0.128) | 0.38 | 0.608 | 0.449 [0.432, 0.464] | +0.268 [+0.251, +0.282] | +0.325 [+0.300, +0.348] | 0.439 [0.426, 0.456] | +0.306 [+0.293, +0.320] | +0.285 [+0.268, +0.299] | 0.398 | 0.181 | 0.372 | 0.060 |

**E1 is E0c.** The baseline every later experiment is read against is the E0c row (its checkpoint, `build/ranker/checkpoints/E0c/best.pt`
and `checkpoints/E0c/best.pt` on the volume); the `E1` and `E2` presets already carry `regime: all`, so no run was renamed and nothing was
retrained. The row named `E1` is the frozen run made under the handoff's first reading of the rule (the same configuration as E0 under the
`E1` preset name); it stays in the record as E0's replicate ("The frozen E1 run" below).

Tier-1 detail: the other rows of the record, all on the same windows as `max`.

| run | tier-1 `max` hit@1 / hit@25 | linked subset MRR | `mean` MRR@25 | `mean` gain | `max_tokens_unknown` MRR@25 | its gain | `max_drop_visible` MRR@25 | its gain over the stripped-window control | blind control on stripped windows | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | 0.328 / 0.781 | 0.491 | 0.457 [0.442, 0.473] | +0.276 [+0.261, +0.291] | 0.450 | +0.269 [+0.253, +0.284] | 0.482 | +0.288 [+0.272, +0.303] | 0.194 | 0.369 / 0.480 |
| E0b | 0.350 / 0.794 | 0.514 | 0.481 [0.466, 0.498] | +0.285 [+0.270, +0.300] | 0.470 | +0.273 [+0.258, +0.289] | 0.497 | +0.290 [+0.275, +0.305] | 0.206 | 0.414 / 0.492 |
| E0c | 0.356 / 0.799 | 0.524 | 0.487 [0.471, 0.503] | +0.273 [+0.258, +0.287] | 0.479 | +0.265 [+0.249, +0.280] | 0.503 | +0.278 [+0.262, +0.293] | 0.225 | 0.430 / 0.499 |
| E1 | 0.328 / 0.781 | 0.491 | 0.457 [0.442, 0.473] | +0.276 [+0.261, +0.291] | 0.450 | +0.269 [+0.253, +0.284] | 0.482 | +0.288 [+0.272, +0.303] | 0.194 | 0.369 / 0.480 |

Tier-2 detail.

| run | tier-2 `mean` MRR@25 | `mean` gain | `max_tokens_unknown` gain | `max_drop_visible` gain | spectrum-blind t2 | library-first t2 | enveda-180 in top-5 wrong (t2) | negative / positive mode | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|
| E0 | 0.463 [0.449, 0.478] | +0.329 [+0.316, +0.345] | +0.304 [+0.291, +0.319] | +0.344 [+0.331, +0.359] | 0.134 | 0.366 | 0.060 | 0.383 / 0.431 | 0.364 / 0.512 |
| E0b | 0.488 [0.474, 0.503] | +0.352 [+0.339, +0.367] | +0.321 [+0.308, +0.337] | +0.353 [+0.339, +0.368] | 0.135 | 0.366 | 0.048 | 0.399 / 0.448 | 0.395 / 0.518 |
| E0c | 0.486 [0.471, 0.500] | +0.351 [+0.337, +0.366] | +0.335 [+0.321, +0.350] | +0.359 [+0.346, +0.375] | 0.135 | 0.366 | 0.047 | 0.407 / 0.463 | 0.408 / 0.523 |
| E1 | 0.463 [0.449, 0.478] | +0.329 [+0.316, +0.345] | +0.304 [+0.291, +0.319] | +0.344 [+0.331, +0.359] | 0.134 | 0.366 | 0.060 | 0.383 / 0.431 | 0.364 / 0.512 |

What is the same for every run, from the records and score files: 265,828 training molecules and 3,000 validation
molecules (2,005 of them enveda-180-only); 124,547 molecules per epoch under the 30 % enveda-180 cap (37,364 of them
enveda-180), 488 steps of 256; the answer is in 2,996 of the 3,000 validation windows; on tier 1 the answer is in its 5 ppm
window for 2,284 of 2,634 molecules (79 windows empty), on tier 2 for 2,950 of 3,172 (32 empty), unchanged by the drop; the
library-first anchor scores 0.372 [0.359, 0.387] on tier 1 and 0.366 [0.353, 0.379] on tier 2 with 0.245 (np) and 0.249
(tier 2) enveda-180 molecules among its top-5 wrong guesses; the tier-1 drop removes 36,629 of 116,263 window candidates.

### Run against run

The paired differences between the regimes on the same molecules (`results/ranker/regime_pairs.json`; first minus
second, 95 % interval, share of resamples above zero). `max` is the difference of the `max` rows' MRR@25; `gain` is the
difference of the two runs' gains over their own blind controls, (rr_max − rr_blind) of one run minus the same of the other
per molecule, which is the quantity the decision rule reads. Computed with `benchmark.scorer.paired_difference` from the
per-molecule tables `results/benchmark/ranker_<run>_<row>@poolA_t<tier>_class2.per_molecule.csv` (regenerated by
`ranker/score.py`; the command is in the JSON's `what`).

| tier | pair | `max` MRR@25 | gain over blind |
|---|---|---|---|
| t1 | E0b − E0 | +0.021 [+0.012, +0.031] (1.00) | +0.006 [-0.005, +0.019] (0.84) |
| t1 | E0c − E0 | +0.031 [+0.020, +0.042] (1.00) | -0.002 [-0.017, +0.012] (0.38) |
| t1 | E0c − E0b | +0.009 [-0.000, +0.019] (0.97) | -0.008 [-0.021, +0.003] (0.08) |
| t2 | E0b − E0 | +0.019 [+0.009, +0.028] (1.00) | +0.017 [+0.007, +0.028] (1.00) |
| t2 | E0c − E0 | +0.028 [+0.016, +0.038] (1.00) | +0.027 [+0.014, +0.039] (1.00) |
| t2 | E0c − E0b | +0.009 [-0.000, +0.018] (0.97) | +0.010 [-0.001, +0.020] (0.96) |

## The smoke run and the timing run

- The smoke configuration on the A100 (`results/ranker/E0_smoke_gpu.json`; 2,000 training and 200 validation molecules,
  2 epochs, batch 32, the frozen regime): epoch 2 MRR@25 0.210 overall, 0.300 on `rest`,
  0.163 on `enveda180`, against the laptop's CPU record (`results/ranker/E0_smoke.json`) 0.216, 0.299 and
  0.174: the bf16 GPU path (transformer in bfloat16, the m/z front end in float32) agrees with the CPU run within
  a hundredth, so the real runs went ahead. 56.4 s in all (41.2 s of it the cold fingerprint and pool caches), 0.045 s per step
  at batch 32.
- The one-epoch timing run (`results/ranker/E0_timing.json`; the E0 preset with `epochs: 1`, `run_name: E0_timing`):
  488 steps at batch 256, 62.7 s of training (0.128 s per step) and 3.6 s of validation per epoch; the data stage took
  47.6 s with the library's 266,628 fingerprints and the validation windows' 178,411 pool fingerprints computed cold
  (24 to 31 s in the later runs, from the caches on the volume); 119.2 s in all. The handoff expected 0.3 to 0.6 s per
  step; the frozen regime runs at 0.13 and the all-layers regime at 0.18, so no data-loading investigation was needed. Its
  one epoch reached validation MRR@25 0.411 overall and 0.484 on `rest` (the same first epoch as E0's, same seed).

## The decision on question B

**Adopted: E0c, every DreaMS layer at the low learning rate (1e-5) after one frozen warm-up epoch, the new parts at
1e-3. E1 is E0c.** Decided by the user on 28 October 2026 after the runs; the row in `docs/rankers/class2_ranker.md` carries the
same numbers.

The handoff's rule (the best tier-1 class-2 gain over the spectrum-blind control, and the simpler regime when the
intervals overlap) was applied first and gave the frozen regime: the tier-1 `max` gains are E0 +0.268 [+0.251, +0.282],
E0b +0.273 [+0.258, +0.289], E0c +0.265 [+0.249, +0.280], a tie (paired E0c − E0 −0.003 [−0.017, +0.012]). That reading
produced the frozen E1 run below. It was then overturned on the slice evidence, which is in `regime_pairs.json`
(`t1_slices`):

| tier-1 slice | what the answers are | E0 gain over blind | E0b | E0c | E0c − E0, paired |
|---|---|---|---|---|---|
| np (n 245) | natural products on timsTOF, the test's closest proxy | +0.295 | +0.330 | +0.365 | +0.071 [+0.030, +0.114], share positive 1.00 |
| gnps (n 2,365) | drug-like library molecules outside PubChem and COCONUT, the class-3 proxy | +0.265 | +0.267 | +0.254 | −0.011 [−0.027, +0.006] |
| tb (n 24) | TIMS-Bench plant spike-ins | +0.290 | +0.328 | +0.366 | +0.076 [−0.053, +0.219] |

- The overall tier-1 gain is 90 % gnps, and the ranker is for class 2; on the np slice E0c's gain is 0.071 above E0's with
  every resample positive, and on tier 2 (3,172 COCONUT molecules among natural-product isomers) +0.027 [+0.014, +0.039]
  with the blind control flat at 0.134 to 0.135. The validation `rest` MRR@25 at the best epoch is 0.608, 0.655, 0.669.
- The absolute tier-1 MRR@25 rises with the trainable share (0.449, 0.470, 0.480) and so does the blind control (0.181,
  0.197, 0.214), but only on the gnps slice (0.190 to 0.229): the prior E0c learned is "drug-like library molecule", which
  fires on drug-like windows and not on natural-product ones (np 0.103 to 0.086; tier 2 flat). On a natural-product-like
  hidden test it is mostly inert.
- Diagnostics pass for all three: the `max_tokens_unknown` rows are within 0.001 of the `max` rows on tier 1 (0.450,
  0.470, 0.479 against 0.449, 0.470, 0.480) and within 0.003 on tier 2, and the enveda-180 share of the np slice's top-5
  wrong guesses is 0.060, 0.050 and 0.044 (the window's share is about 0.09), lowest for E0c.
- Cost is not a reason: E0c early-stopped at epoch 14 and took 0.36 GPU hours against E0's 0.37 (0.18 against 0.12 s per step).
- Max against mean: `mean` beats `max` in every run on both tiers (tier 1 by 0.008 to 0.011, tier 2 by 0.019 to 0.030), so the
  later experiments should read `mean` as well; the table's claim column stays `max` as the handoff specified.
- Caveats: the np slice is 245 molecules (its interval's lower bound stays above zero, and tier 2 agrees with 3,172); and the
  fine-tuned regimes are not replicated the way the frozen E1 run replicated E0, since their dropout makes run-to-run spread
  possible. A second E0c run (0.36 GPU hours) would measure the spread to allow for when E2 is read against E1.

**The frozen E1 run** was made under the first reading of the rule, as the `E1` preset with `--overrides '{"regime": "frozen"}'`,
which is E0's configuration under the run name E1 with the same seed. **It reproduced E0 exactly.** On a different card
(an A100-SXM4-40GB against E0's 80 GB one) its twenty epochs have the same losses and validation numbers as E0's to every
recorded digit, its best epoch is 17 with the same `rest` MRR@25 (0.6079410249986029 in both records), its `best.pt` holds
the same 74 tensors (every one equal, compared on this laptop; the files differ only in the preset name saved in the
config), and its 18 score files are identical to E0's. The frozen regime is therefore deterministic on Modal's A100s. With
E1 = E0c that run is E0's replicate, not the baseline. It took 0.128 s per step (0.38 GPU hours) against E0's 0.122 (0.37).

## The later experiments: the E0c replicate, E2 and E4 (28 October 2026)

Three more runs on Modal (one A100 each, launched in parallel, the presets unchanged), scored on this laptop as above.
Records `results/ranker/{E0c_seed1,E2,E4}.json`, score files `results/benchmark/ranker_<run>_*.scores.json`, and the
paired run-against-run differences in `results/ranker/experiment_pairs.json` (the same `paired_difference`, on the
`max` rows and on the gains over each run's own blind control, overall, on the linked subset and per tier-1 slice).

| run | preset | what it is | read against |
|---|---|---|---|
| E0c_seed1 | `E0c` with `seed: 1` | E0c again with another seed (the validation split is a hash of the key, so it is the same): the run-to-run spread | E0c |
| E2 | `E2` | E0c's regime plus the isomer curriculum: 16 pool-window structures per positive as hard negatives in the final 10 % of steps (from step 8,784 of 9,760, epochs 19 and 20), half of them library molecules, the learning rate restarted at 0.3 of peak over a 200-step warm-up; `best.pt` chosen among epochs 19 and 20 | E1 = E0c (question 4) |
| E4 | `E4` | E2's configuration with the spectrum encoder from random weights: its own group at 1e-4 under a 976-step linear warm-up, the same 20 epochs, batch and steps | E2 (the DreaMS initialisation) and E0c |

| run | regime | GPU | epochs run | best epoch | s per step (regime) | GPU hours | val rest MRR@25 | tier-1 class-2 MRR@25 (max) | tier-1 gain over blind | tier-1 gain, linked | tier-2 MRR@25 (max) | tier-2 gain over blind | tier-2 gain, linked | np slice MRR@25 | spectrum-blind t1 | library-first t1 | enveda-180 in top-5 wrong, np |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0c | `all` | NVIDIA A100-SXM4-80GB | 14 | 11 | 0.174 (0.178) | 0.36 | 0.669 | 0.480 [0.463, 0.496] | +0.265 [+0.249, +0.280] | +0.333 [+0.310, +0.356] | 0.467 [0.453, 0.482] | +0.332 [+0.318, +0.347] | +0.309 [+0.294, +0.326] | 0.452 | 0.214 | 0.372 | 0.044 |
| E0c_seed1 | `all` | NVIDIA A100-SXM4-40GB | 13 | 10 | 0.185 (0.190) | 0.36 | 0.669 | 0.478 [0.462, 0.495] | +0.255 [+0.240, +0.271] | +0.324 [+0.301, +0.345] | 0.462 [0.448, 0.476] | +0.328 [+0.315, +0.343] | +0.303 [+0.289, +0.319] | 0.403 | 0.224 | 0.372 | 0.044 |
| E2 | `all` | NVIDIA A100-SXM4-80GB | 20 | 20 | 0.180 (0.183) | 0.53 | 0.701 | 0.515 [0.499, 0.532] | +0.285 [+0.269, +0.300] | +0.363 [+0.337, +0.385] | 0.496 [0.482, 0.511] | +0.350 [+0.336, +0.365] | +0.325 [+0.309, +0.340] | 0.510 | 0.231 | 0.372 | 0.051 |
| E4 | `all` | NVIDIA A100-SXM4-80GB | 20 | 19 | 0.183 (0.183) | 0.53 | 0.658 | 0.457 [0.442, 0.474] | +0.264 [+0.249, +0.280] | +0.306 [+0.283, +0.329] | 0.436 [0.422, 0.450] | +0.296 [+0.283, +0.310] | +0.270 [+0.256, +0.286] | 0.363 | 0.193 | 0.372 | 0.052 |

| run | tier-1 `max` hit@1 / hit@25 | linked subset MRR | `mean` MRR@25 | `mean` gain | `max_tokens_unknown` MRR@25 | its gain | `max_drop_visible` MRR@25 | its gain over the stripped-window control | blind control on stripped windows | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|---|
| E0c | 0.356 / 0.799 | 0.524 | 0.487 [0.471, 0.503] | +0.273 [+0.258, +0.287] | 0.479 | +0.265 [+0.249, +0.280] | 0.503 | +0.278 [+0.262, +0.293] | 0.225 | 0.430 / 0.499 |
| E0c_seed1 | 0.356 / 0.802 | 0.522 | 0.487 [0.471, 0.503] | +0.263 [+0.248, +0.279] | 0.480 | +0.256 [+0.241, +0.272] | 0.500 | +0.266 [+0.251, +0.282] | 0.234 | 0.431 / 0.497 |
| E2 | 0.394 / 0.815 | 0.566 | 0.522 [0.505, 0.538] | +0.291 [+0.275, +0.306] | 0.515 | +0.284 [+0.268, +0.299] | 0.544 | +0.296 [+0.281, +0.311] | 0.247 | 0.478 / 0.530 |
| E4 | 0.329 / 0.800 | 0.484 | 0.471 [0.455, 0.488] | +0.278 [+0.262, +0.294] | 0.459 | +0.266 [+0.251, +0.282] | 0.489 | +0.278 [+0.264, +0.295] | 0.211 | 0.405 / 0.478 |

| run | tier-2 `mean` MRR@25 | `mean` gain | `max_tokens_unknown` gain | `max_drop_visible` gain | spectrum-blind t2 | library-first t2 | enveda-180 in top-5 wrong (t2) | negative / positive mode | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|
| E0c | 0.486 [0.471, 0.500] | +0.351 [+0.337, +0.366] | +0.335 [+0.321, +0.350] | +0.359 [+0.346, +0.375] | 0.135 | 0.366 | 0.047 | 0.407 / 0.463 | 0.408 / 0.523 |
| E0c_seed1 | 0.485 [0.472, 0.500] | +0.352 [+0.337, +0.367] | +0.328 [+0.315, +0.343] | +0.353 [+0.340, +0.368] | 0.134 | 0.366 | 0.047 | 0.399 / 0.458 | 0.402 / 0.519 |
| E2 | 0.519 [0.505, 0.533] | +0.373 [+0.358, +0.388] | +0.348 [+0.335, +0.363] | +0.383 [+0.369, +0.397] | 0.146 | 0.366 | 0.054 | 0.441 / 0.483 | 0.435 / 0.555 |
| E4 | 0.464 [0.451, 0.479] | +0.324 [+0.311, +0.338] | +0.296 [+0.283, +0.309] | +0.329 [+0.315, +0.344] | 0.140 | 0.366 | 0.053 | 0.361 / 0.426 | 0.375 / 0.494 |

### Run against run

| pair (first minus second) | tier-1 MRR@25 (`max`) | tier-1 gain over blind | tier-1 gain, linked subset | tier-1 gain, np slice | tier-1 gain, gnps slice | tier-2 MRR@25 (`max`) | tier-2 gain over blind |
|---|---|---|---|---|---|---|---|
| E0c_seed1 − E0c | -0.001 [-0.009, +0.007] | -0.011 [-0.021, -0.000] | -0.008 [-0.024, +0.007] | -0.056 [-0.095, -0.016] | -0.006 [-0.016, +0.005] | -0.005 [-0.014, +0.004] | -0.004 [-0.014, +0.005] |
| E2 − E0c | +0.036 [+0.029, +0.043] | +0.019 [+0.010, +0.029] | +0.031 [+0.015, +0.045] | +0.061 [+0.029, +0.095] | +0.015 [+0.005, +0.026] | +0.029 [+0.022, +0.037] | +0.018 [+0.009, +0.027] |
| E2 − E0c_seed1 | +0.037 [+0.028, +0.045] | +0.030 [+0.019, +0.042] | +0.039 [+0.022, +0.057] | +0.117 [+0.082, +0.151] | +0.021 [+0.008, +0.033] | +0.035 [+0.025, +0.044] | +0.022 [+0.011, +0.032] |
| E4 − E2 | -0.058 [-0.070, -0.047] | -0.020 [-0.035, -0.005] | -0.057 [-0.078, -0.034] | -0.176 [-0.220, -0.129] | -0.004 [-0.018, +0.012] | -0.060 [-0.071, -0.050] | -0.055 [-0.066, -0.043] |
| E4 − E0c | -0.023 [-0.034, -0.010] | -0.001 [-0.016, +0.013] | -0.026 [-0.046, -0.005] | -0.115 [-0.162, -0.066] | +0.012 [-0.003, +0.029] | -0.031 [-0.041, -0.020] | -0.037 [-0.049, -0.023] |

### What the three runs say

- **The run-to-run spread of the fine-tuned regime** (E0c_seed1 against E0c): the absolute MRR@25 moves by 0.001 on tier 1
  and 0.005 on tier 2, the validation `rest` best by 0.001 (0.6686 at epoch 10 against 0.6693 at epoch 11; early stop at
  13 against 14). The gains over blind move more, because the blind control itself moves with the seed (tier 1 0.214 to
  0.224): the overall tier-1 gain by 0.011 [0.000, 0.021], and the np slice's by 0.056 [0.016, 0.095]. So a difference
  between two runs on the np slice (245 molecules) is not a result unless it is well above 0.05, and on the overall tier-1
  gain unless it is above about 0.01; tier 2's gain moves by 0.004. This bears on the decision on question B above: the
  np-slice difference between E0c and E0 (+0.071) is within the spread, while the tier-2 difference (+0.027 for E0c, +0.022
  for E0c_seed1, against a spread of 0.004) and the validation difference (0.061) are not. The decision stands on those.
- **Determinism.** The first attempt at E2 (cancelled by Modal at epoch 11, see the notes) reproduced E0c's eleven epochs to
  every digit; the completed E2 differs from E0c by a few thousandths per epoch (0.465 against 0.463 at epoch 1, 0.672 against
  0.669 at epoch 11). The fine-tuned regime is therefore reproducible to about 0.003 at the same seed, not bit-exactly as the
  frozen one is.
- **Question 4: the isomer curriculum helps** (E2 against E0c). Tier-1 MRR@25 +0.036 [+0.029, +0.043] and gain over blind
  +0.019 [+0.010, +0.029], on the linked subset +0.031 [+0.015, +0.045], on the np slice +0.061 [+0.029, +0.095], on gnps
  +0.015 [+0.005, +0.026]; tier 2 +0.029 [+0.022, +0.037] and gain +0.018 [+0.009, +0.027]; every resample positive on every
  one. Against the seed-1 replicate the differences are the same or larger (gain +0.030 on tier 1, np +0.117, tier 2 +0.022).
  All of them exceed the replicate's spread, including the np slice's. Validation `rest` went from 0.677 at epoch 18, the last
  epoch before the hard negatives, to 0.691 and 0.701 with them; the training loss rose from 0.67 to 1.30 when they entered
  (the harder task) and fell to 1.24. E2 used 1.34 M hard negatives per curriculum epoch (about 2,700 per step of the possible
  4,096). Its blind control is a little higher than E0c's (tier 1 0.231 against 0.214, tier 2 0.146 against 0.135), so part of
  its absolute gain is prior; the gain over blind is net of that. Diagnostics pass: tokens-unknown rows within 0.001 of the
  model rows, enveda-180 share of the np slice's top-5 wrong guesses 0.051.
- **The caveat on E2's reading**, stated before it ran: with the curriculum in the final 10 % of 20 epochs, E2 is "hard
  negatives plus the restarted learning rate plus six more epochs" against E0c's early-stopped best at epoch 11. E2's own
  curve says the extra epochs alone bought little: its `rest` MRR@25 over epochs 12 to 18 was 0.663, 0.662, 0.668, 0.670,
  0.672, 0.692, 0.677 (E0c's plateau), then 0.691 and 0.701 with the negatives. The epoch-18 checkpoint was not kept (only
  `best.pt` and `last.pt` are), so the split cannot be scored on the benchmark.
- **The DreaMS initialisation is worth keeping** (E4 against E2, matched compute). From random weights the same schedule
  loses 0.058 [0.047, 0.070] of tier-1 MRR@25 and 0.060 [0.050, 0.071] of tier-2, 0.020 [0.005, 0.035] of tier-1 gain over
  blind and 0.055 [0.043, 0.066] of tier-2's, 0.057 on the linked subset and 0.176 [0.129, 0.220] on the np slice; on the
  gnps slice the gains are equal (−0.004 [−0.018, +0.012]). E4's blind control on gnps is lower (0.203 against E2's 0.248): the
  from-scratch encoder learned less of the drug-like prior and no less of what separates drug-like answers from their
  natural-product windows, while on natural-product chemistry (np, linked, tier 2) it is far behind. The pretraining pays
  exactly where the test lives. E4 also stays below E0c, which has no curriculum (tier 1 −0.023, tier 2 −0.031).
- **Max against mean**: `mean` is above `max` for every run on both tiers again (E2: 0.522 against 0.515 on tier 1, 0.519
  against 0.496 on tier 2).

Going forward: E2's configuration (E0c's regime, the curriculum, batch negatives) is the baseline for E3, which is not
built (the graph structure encoder; `ranker/model.py`, `GraphEncoder` raises), and E5 stays conditional (E2's tier-2
negative-mode MRR@25 is 0.441 against 0.483 positive, 368 against 1,346 molecules; the rule for "more than its count
explains" is still to be written). E6 (below) measures the lag at fixed chemistry and with the training imbalance removed.

## E6: the polarity gap at fixed chemistry, and the training imbalance (28 October 2026)

The negative-mode lag above compares different molecules (tier 2's 368 negative-only against its 1,346 positive-only
queries). E6 asks two things: (1) at fixed chemistry, how much worse does the model read a molecule's negative-mode spectra
than its positive-mode spectra; (2) is that gap a product of the training library having fewer negative-mode molecules
(negative mode is 25.7 % of its spectra and 41.8 % of its molecules; decision C in `docs/rankers/class2_ranker.md`), which E5 could
not fix, or does it survive when the imbalance is removed. No rule for E5 is written; this section records the measurements
and the decision on E5 stays with the user. Two new surfaces, both off by default (`ranker/README.md`):

- **Per-polarity scoring** (`score.py --split-polarity`): for every molecule whose queries carry both polarities (the
  answers' `ion_modes == "negative+positive"`: 133 of tier 1's 2,634, 1,458 of tier 2's 3,172; a spectrum's polarity is the
  sign of its adduct's charge, `clean/adducts.py`, which gives the same sets as the answers' column), the same windows and
  candidate embeddings as the `max` row are ranked over its positive-mode spectra alone, its negative-mode spectra alone
  and all its spectra (the `max` row restricted to them). The three are scored as the scorer's per-molecule rank tables
  over those molecules only (a tier submission would count the others as 0), with `paired_difference` of positive minus
  negative and of all minus each, and the per-molecule reciprocal ranks kept
  (`results/benchmark/ranker_<run>_polarity@poolA_t<tier>_class2.json`; the scores without them under
  `t<tier>_class2_polarity_split` in the record). The same for `mean`.
- **Molecule-level subsampling of positive mode in training** (`Config.match_polarity_molecules`, preset `E6` = E2 with it
  on): after the benchmark exclusion, the validation split and the fingerprint check, and before the sampler, with N the
  training molecules that have a negative-mode spectrum, B those with both polarities and P those with positive-mode
  spectra only, a uniform random subset of the positive-only molecules of size N − B is kept (a fresh generator at the run's
  seed, not stratified by enveda-180) and the rest leave training, so that the molecules with positive spectra (B plus the
  kept ones) equal the molecules with negative spectra (N); every spectrum of every kept molecule stays, the validation set
  is untouched, and the enveda-180 cap and the sampler then apply to the reduced set.

E2 was rescored on both tiers with the flag (its 18 committed rows were reproduced to the digit; only the polarity keys were
added to `results/ranker/E2.json`), E6 was trained on Modal and scored the same way, and the two are paired in
`results/ranker/e6_pairs.json` (from `ranker/compare_runs.py`, committed so the pairs are reproducible).

### The subsampling counts (`results/ranker/E6.json`, `data.polarity_match`)

| group | N (a negative-mode spectrum) | B (both polarities) | P (positive only) | kept of P (= N − B) | dropped | training molecules after / before |
|---|---|---|---|---|---|---|
| all | 110,543 | 93,701 | 155,285 | 16,842 | 138,443 | 127,385 / 265,828 |
| enveda-180 only | 73,047 | 65,718 | 105,598 | 11,493 | 94,105 | 84,540 / 178,645 |
| the rest (difference) | 37,496 | 27,983 | 49,687 | 5,349 | 44,338 | 42,845 / 87,183 |

No training molecule lacks a polarity (every library adduct is in the vocabulary). The negative-mode molecules are 41.6 %
of the training molecules (decision C's 41.8 % of the library's), and 85 % of them also have positive-mode spectra, so the
match keeps only 16,842 of the 155,285 positive-only molecules. The epoch then holds 61,207 molecules (42,845 rest plus
18,362 enveda-180 under the 30 % cap, which binds as before) against E2's 124,547, 240 steps against 488, 4,800 in all
against 9,760, the curriculum from step 4,320 (epochs 19 and 20, 725 k hard negatives per epoch against E2's 1.34 M).
**E6 therefore trains on 48 % of E2's molecules and 49 % of its steps; the negative-mode molecules and their spectra are
exactly E2's.** No matched-steps run (E6 for about 41 epochs) was made.

### The runs

| run | regime | GPU | epochs run | best epoch | s per step (regime) | GPU hours | val rest MRR@25 | tier-1 class-2 MRR@25 (max) | tier-1 gain over blind | tier-1 gain, linked | tier-2 MRR@25 (max) | tier-2 gain over blind | tier-2 gain, linked | np slice MRR@25 | spectrum-blind t1 | library-first t1 | enveda-180 in top-5 wrong, np |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2 | `all` | NVIDIA A100-SXM4-80GB | 20 | 20 | 0.180 (0.183) | 0.53 | 0.701 | 0.515 [0.499, 0.532] | +0.285 [+0.269, +0.300] | +0.363 [+0.337, +0.385] | 0.496 [0.482, 0.511] | +0.350 [+0.336, +0.365] | +0.325 [+0.309, +0.340] | 0.510 | 0.231 | 0.372 | 0.051 |
| E6 | `all` | NVIDIA A100-SXM4-40GB | 20 | 20 | 0.193 (0.196) | 0.30 | 0.622 | 0.420 [0.405, 0.437] | +0.204 [+0.190, +0.220] | +0.276 [+0.252, +0.301] | 0.449 [0.435, 0.465] | +0.301 [+0.287, +0.316] | +0.273 [+0.259, +0.288] | 0.414 | 0.216 | 0.372 | 0.057 |

| run | tier-1 `max` hit@1 / hit@25 | linked subset MRR | `mean` MRR@25 | `mean` gain | `max_tokens_unknown` MRR@25 | its gain | `max_drop_visible` MRR@25 | its gain over the stripped-window control | blind control on stripped windows | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 | 0.394 / 0.815 | 0.566 | 0.522 [0.505, 0.538] | +0.291 [+0.275, +0.306] | 0.515 | +0.284 [+0.268, +0.299] | 0.544 | +0.296 [+0.281, +0.311] | 0.247 | 0.478 / 0.530 |
| E6 | 0.297 / 0.777 | 0.477 | 0.424 [0.409, 0.440] | +0.208 [+0.194, +0.224] | 0.420 | +0.204 [+0.189, +0.220] | 0.460 | +0.220 [+0.205, +0.237] | 0.239 | 0.363 / 0.443 |

| run | tier-2 `mean` MRR@25 | `mean` gain | `max_tokens_unknown` gain | `max_drop_visible` gain | spectrum-blind t2 | library-first t2 | enveda-180 in top-5 wrong (t2) | negative / positive mode | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|
| E2 | 0.519 [0.505, 0.533] | +0.373 [+0.358, +0.388] | +0.348 [+0.335, +0.363] | +0.383 [+0.369, +0.397] | 0.146 | 0.366 | 0.054 | 0.441 / 0.483 | 0.435 / 0.555 |
| E6 | 0.468 [0.455, 0.483] | +0.320 [+0.307, +0.335] | +0.301 [+0.288, +0.316] | +0.333 [+0.320, +0.348] | 0.148 | 0.366 | 0.061 | 0.440 / 0.392 | 0.380 / 0.515 |

E6's course: validation `rest` MRR@25 0.394 after the frozen warm-up epoch (E2: 0.465), 0.584 at epoch 11 (E2: 0.672), 0.615
at 17, 0.588 at 18, then 0.601 and 0.622 with the hard negatives (E2: 0.691, 0.701); the loss rose from 0.96 to 1.76 when they
entered. Early stopping never fired (best at 20, selected from 19). Diagnostics pass: the tokens-unknown rows are within 0.001
of the model rows and the enveda-180 share of the np slice's top-5 wrong guesses is 0.057. The GPU served was a 40 GB card;
0.193 s per step (0.245 in the curriculum epochs); 1,079 s, 0.30 GPU hours. Modal queued the function for about six minutes
("waiting to be scheduled on a GPU_A100 worker") before a card was free; no cancellation, no error, no restart, no override.

### The polarity split: positive-mode spectra alone against negative-mode spectra alone, on the same molecules

MRR@25 with 95 % bootstrap intervals over the both-mode molecules (tier 1 n 133, 468 positive and 351 negative query
spectra, 3.5 and 2.6 per molecule; tier 2 n 1,458, 6,531 and 4,440, 4.5 and 3.0 per molecule), hit@1 in brackets; "all"
is the `max` row restricted to these molecules. The paired columns are `paired_difference` over the same molecules
(difference, 95 % interval; share of resamples above zero in the record). From `results/ranker/{E2,E6}.json`
(`t<tier>_class2_polarity_split`) and `results/benchmark/ranker_{E2,E6}_polarity@poolA_t{1,2}_class2.json`.

| tier | run | positive alone | negative alone | all spectra | positive − negative | all − positive | all − negative |
|---|---|---|---|---|---|---|---|
| t1 (n 133) | E2 | 0.515 [0.449, 0.579] (0.368) | 0.403 [0.346, 0.465] (0.226) | 0.535 [0.467, 0.604] (0.383) | +0.112 [+0.042, +0.173] | +0.020 [−0.023, +0.061] | +0.132 [+0.081, +0.179] |
| t1 (n 133) | E6 | 0.480 [0.419, 0.540] (0.308) | 0.410 [0.351, 0.472] (0.256) | 0.477 [0.417, 0.542] (0.308) | +0.070 [+0.005, +0.134] | −0.003 [−0.039, +0.033] | +0.067 [+0.016, +0.116] |
| t2 (n 1,458) | E2 | 0.514 [0.491, 0.535] (0.379) | 0.464 [0.443, 0.485] (0.331) | 0.523 [0.501, 0.544] (0.388) | +0.049 [+0.027, +0.070] | +0.009 [−0.001, +0.020] | +0.058 [+0.042, +0.074] |
| t2 (n 1,458) | E6 | 0.487 [0.466, 0.508] (0.355) | 0.466 [0.445, 0.487] (0.333) | 0.504 [0.482, 0.524] (0.372) | +0.021 [+0.002, +0.041] | +0.017 [+0.005, +0.028] | +0.038 [+0.023, +0.052] |

The `mean` rows tell the same story: positive minus negative is +0.119 [+0.047, +0.184] (E2) and +0.053 [−0.014, +0.113]
(E6) on tier 1, +0.056 [+0.035, +0.076] and +0.036 [+0.016, +0.054] on tier 2.

### E6 against E2, paired on the same molecules (`results/ranker/e6_pairs.json`; first minus second)

| tier | `max` MRR@25 | gain over blind | gain, linked subset | gain, np slice | gain, gnps slice | negative-only group (`max`) | both-mode group (`max`) | positive-only group (`max`) |
|---|---|---|---|---|---|---|---|---|
| t1 | −0.095 [−0.106, −0.083] | −0.080 [−0.093, −0.067] | −0.087 [−0.107, −0.065] | −0.118 [−0.160, −0.075] | −0.077 [−0.091, −0.063] | −0.001 [−0.108, +0.097] (n 18) | −0.058 [−0.113, +0.002] (n 133) | −0.098 [−0.110, −0.086] (n 2,483) |
| t2 | −0.047 [−0.058, −0.037] | −0.049 [−0.061, −0.038] | −0.051 [−0.064, −0.039] | | | −0.001 [−0.028, +0.027] (n 368) | −0.019 [−0.034, −0.003] (n 1,458) | −0.091 [−0.107, −0.075] (n 1,346) |

The gains over blind by ion-mode group move the same way (tier 2: negative-only −0.002 [−0.035, +0.031], both −0.027
[−0.045, −0.010], positive-only −0.087 [−0.105, −0.069]). And the polarity split, E6 minus E2 on the both-mode molecules:

| tier | positive alone | negative alone | all spectra | change of the gap (positive − negative) |
|---|---|---|---|---|
| t1 (n 133) | −0.035 [−0.085, +0.018] | +0.008 [−0.035, +0.053] | −0.058 [−0.113, +0.002] | −0.042 [−0.099, +0.020] |
| t2 (n 1,458) | −0.026 [−0.041, −0.011] | +0.002 [−0.013, +0.014] | −0.019 [−0.034, −0.003] | −0.028 [−0.047, −0.008] |

(`mean`: the gap changes by −0.067 [−0.129, −0.006] on tier 1 and −0.020 [−0.038, −0.001] on tier 2.)

### What E6 says

- **The within-molecule gap on E2.** Reading a molecule's negative-mode spectra alone scores 0.049 [0.027, 0.070] less
  MRR@25 than its positive-mode spectra alone on tier 2 (0.464 against 0.514; hit@1 0.331 against 0.379; every resample
  positive) and 0.112 [0.042, 0.173] less on tier 1 (0.403 against 0.515, 133 molecules). That is smaller than the
  between-molecule lag the earlier tables show for tier 2 (0.441 against 0.483 compares different molecules) but it is a
  real deficit at fixed chemistry. Using all spectra scores at least as well as the positive ones alone (+0.009 [−0.001,
  +0.020] on tier 2, +0.020 on tier 1), so the negative-mode spectra do not drag the combined `max` down; they add a little.
- **Removing the imbalance does not raise negative mode.** With the molecules with positive spectra cut to the number with
  negative spectra, the negative-mode reading is unchanged everywhere it is measured: negative alone +0.002 [−0.013, +0.014]
  on tier 2 and +0.008 [−0.035, +0.053] on tier 1, the negative-only groups −0.001 on both tiers. The positive-mode reading
  falls instead: positive alone −0.026 [−0.041, −0.011] (tier 2), the positive-only groups −0.091 (tier 2) and −0.098
  (tier 1, 94 % of its molecules). The gap shrinks, by 0.028 [0.008, 0.047] on tier 2 to +0.021 [+0.002, +0.041] and by
  0.042 [−0.020, 0.099] on tier 1 to +0.070, entirely from the positive side losing; at equal molecule counts the gap
  survives on both tiers. The 138,443 dropped positive-only molecules (and the halved step count) were buying the model
  nothing on negative mode: there is no measurable transfer from positive-only molecules to negative-mode reading, and the
  negative-mode score is set by the negative-mode data itself, which E6 and E2 share.
- **E6's overall deficit is the cost of the data it threw away**, not evidence about balance: −0.095 [−0.106, −0.083] on
  tier 1 and −0.047 [−0.058, −0.037] on tier 2, −0.118 on the np slice's gain, with 48 % of the molecules and 49 % of the steps, and its
  validation still rising at epoch 20 (0.615 at 17, 0.622 at 20). A matched-steps E6 was not run; it would say whether the
  positive-mode loss is the molecules or the steps, and nothing about negative mode, which did not move either way.
- **Caveats.** The positive side of a both-mode molecule has more query spectra than the negative side (4.5 against 3.0 per
  molecule on tier 2, 3.5 against 2.6 on tier 1), and `max` over more spectra has more chances; the `mean` rows show gaps of
  the same size (+0.056 and +0.036 on tier 2), so the count is not the whole gap, but part of the within-molecule gap may be
  the spectrum count rather than the polarity, and that is not controlled here. Tier 1's both-mode set is 133 molecules
  (its intervals are about ±0.06); tier 2's 1,458 carry the result. The seed spread of the fine-tuned regime is 0.004 on
  tier 2 (above) and E6's negative-mode differences are within it; its positive-mode differences are far outside.
- **On E5** (continued masked-peak pretraining on repository spectra of both polarities; decision C makes it conditional on
  negative mode lagging "by more than its smaller reference count explains"): the lag at fixed chemistry is +0.049 on tier 2,
  and the molecule-count imbalance of the contrastive fine-tune does not explain it, because removing the imbalance leaves
  negative-mode reading where it was. What remains is either the encoder reading negative-mode spectra less well as such
  (DreaMS's pretraining is positive-mode only, the thing E5 addresses) or the fewer spectra per molecule on the negative
  side; E6 cannot separate the two, and it says nothing about what more negative-mode data would do, since it removed none.
  Stated as evidence; the decision on E5 is the user's.

### E5: not justified (decided 28 October 2026)

Decision C made E5, continued masked-peak pretraining on repository spectra of both polarities, conditional on negative
mode lagging positive by more than its smaller count explains. E6 is that test at the molecule-count level, and the user
dropped E5 on its measurements; the decisions row in `docs/rankers/class2_ranker.md` carries the full reasoning. In short:

- **The lag is small at fixed chemistry and costs only where no positive spectrum exists.** On the deployed configuration
  E2 the within-molecule gap is +0.049 [+0.027, +0.070] on tier 2 (n 1,458) and +0.112 [+0.042, +0.173] on tier 1 (n 133,
  intervals about ±0.06); using all spectra scores at least as well as the positive ones alone (+0.009 on tier 2), so only
  negative-only molecules pay it.
- **The stake is at most about 0.006.** Negative-only molecules are 368 of 3,172 on tier 2 (11.6 %), 18 of 245 on the np
  slice (7.3 %), 18 of 2,634 on tier 1. Closing the whole tier-2 gap would be worth 0.116 × 0.049 ≈ 0.006 of MRR@25 on a
  tier-2-like test and 0.073 × 0.049 ≈ 0.004 on an np-like one: below the seed spread of a run and a tenth of the curriculum's
  +0.036.
- **The cause is not shown to be the pretraining.** E4, with no DreaMS pretraining, shows the same between-molecule lag
  (negative-only 0.361 against positive-only 0.426 on tier 2, a gap of 0.065, against 0.056 for E0c and 0.042 for E2), so a
  positive-only pretraining is not what separates the polarities. And the negative side of a both-mode molecule has fewer
  query spectra (3.0 against 4.5 on tier 2), a confound E6 did not control (the `mean` rows' gaps, +0.056 and +0.036, say
  the count is not the whole story).
- **What E6 established**: balancing the molecule counts leaves negative-mode reading where it was (+0.002 [−0.013,
  +0.014] on tier 2) and lowers positive mode (−0.026), so the gap shrinks to +0.021 [+0.002, +0.041] from the positive side
  only; the positive-only molecules transfer nothing to negative mode, whose score is set by its own data. E6 removed no
  negative-mode data, so it says nothing about adding some; it trained for 49 % of E2's steps with validation still rising.
- **The cost of E5**: DreaMS's self-supervised objective reimplemented (masked-peak classification into 0.05 Da bins with a
  focal loss, the retention-order loss), repository spectra of both polarities assembled beyond the cleaned table, several
  GPU hours of pretraining plus a new fine-tune, and an ablation against forgetting what the released weights know (worth
  0.06 of MRR@25 by E4). Days of work against an upper bound of 0.006.
- **What would reopen it**: the hidden test proving much heavier in negative-only molecules than the benchmark (the Kaggle
  probes can tell), or the within-molecule gap persisting once the spectrum count is controlled (one spectrum per polarity
  per molecule; not built).

### Choices made in building E6, and notes

1. The polarity rows are scored through `benchmark.scorer.rank_submission` on the answers restricted to the both-mode
   molecules (`score.rank_table`), the scorer's own rule, rather than by comparing keys; the `all` column is the `max` (or
   `mean`) row's existing table restricted to the same molecules, so it equals the `ion_modes` `negative+positive` slice of
   that row (0.535 and 0.523 for E2 above, as in the slice tables).
2. A query spectrum whose adduct is outside the vocabulary would have no polarity and count for neither side; none occurs in
   the benchmark (the adduct-derived sets equal the answers' `ion_modes` column on both tiers).
3. The subsampling draws uniformly over the positive-only molecules (the enveda-180 share of the draw is whatever falls),
   runs after the fingerprint check so the counts describe the final training set, keeps the keys' order, leaves molecules
   with neither polarity alone (there are none), and refuses to start when no training molecule has a negative-mode
   spectrum. The default-off path leaves every other preset's molecule set and record unchanged (tested).
4. `ranker/compare_runs.py` is committed (the earlier `regime_pairs.json` and `experiment_pairs.json` came from an
   uncommitted script); `e6_pairs.json` records its command.
5. Rescoring E2 in this worktree reproduced every committed score file except the submission path in each (the worktree's
   `build/` is a link to the main checkout's); the committed files were kept and only the two polarity keys added to
   `results/ranker/E2.json`.

### Timing, cost and what happened on Modal

- Seconds per step on the all-layers regime: 0.19 (E0c_seed1, an A100-SXM4-40GB), 0.18 (E2 and E4, 80 GB cards); the two
  curriculum epochs 0.21 to 0.22 s per step (109 s against 92 s). E4's from-scratch backbone costs the same per step. GPU
  hours from the records: E0c_seed1 0.36, E2 0.53, E4 0.53, 1.42 in all for the completed runs.
- **The first attempt was cancelled by Modal.** All three runs, launched at 12:36, received a cancellation signal between
  13:01:39 and 13:01:41 EDT after their tenth or eleventh epoch (Modal's container logs: "Received a cancellation signal
  while processing input"); the training logs show no error, the laptop was awake, and nothing here touched Modal. The user
  added funds to the workspace and the three were relaunched at 13:30 from scratch (`train.py` has no resume); about 0.9
  GPU hours were lost. The partial records of the first attempt are not committed. The first attempt's E2 matched E0c for
  eleven epochs exactly (above); its E0c_seed1 and E4 matched the relaunched runs' first epochs to the digit.
- E2 and E4 fingerprint the 673,211 training-window pool molecules the earlier runs did not need (the hard negatives), 11 s on
  16 processes, and both wrote the same cache file on the volume at the same time (`fingerprints/pool_A.parquet`) in both
  attempts; the relaunched runs read it back without error (data stage 30 to 33 s).

## The polarity gap with the spectrum count controlled: one spectrum per polarity, on E2, E4 and E0c (28 October 2026)

E6 measured E2's within-molecule gap (a both-mode molecule's positive-mode spectra alone against its negative-mode spectra
alone) at +0.049 [+0.027, +0.070] MRR@25 on tier 2 and +0.112 [+0.042, +0.173] on tier 1, with a confound it did not
control: the negative side of a both-mode molecule has fewer query spectra (3.0 against 4.5 per molecule on tier 2, 2.6
against 3.5 on tier 1), and `max` over more spectra has more chances. This section removes the count, one spectrum per
polarity per molecule, and asks two things: is the gap still there, and does a model without DreaMS pretraining (E4) show
it too. Scoring only, on this laptop's CPU; no training, no new checkpoint. Stated as evidence; what follows from it is the
user's decision.

What was run: `score.py --split-polarity --polarity-draws 10` (new, `ranker/README.md`) on E2 (the deployed
configuration), E4 (E2 with the spectrum encoder from random weights) and E0c (no curriculum), both tiers, one call at a
time:

```
.venv/bin/python -I ranker/score.py --tier {1,2} --condition class2 --checkpoint build/ranker/checkpoints/<run>/best.pt \
    --pool-tiers A --drop-visible-library --split-polarity --polarity-draws 10
.venv/bin/python -I ranker/polarity_control.py results/ranker/polarity_control.json E2 E4 E0c E0c_seed1 --pairs E4:E2 E0c:E2 E0c_seed1:E0c
```

and, not asked for, the same on E0c_seed1 (E0c with another seed), so that the seed spread of the gaps themselves is
measured rather than borrowed from other quantities. Every number below is in `results/ranker/polarity_control.json`
(from `ranker/polarity_control.py`, which reads only the committed polarity JSONs; the command is in its `command` field),
in the polarity JSONs `results/benchmark/ranker_<run>_polarity@poolA_t<tier>_class2.json` (new key `one_spectrum`, with
the per-molecule and per-spectrum ranks) and in the records `results/ranker/<run>.json` (new key
`t<tier>_class2_polarity_one_spectrum`; E4, E0c and E0c_seed1 also gain the `t<tier>_class2_polarity_split` key that only
E2 and E6 had).

### How the count-controlled rows are computed

- **Every spectrum alone.** For every both-mode molecule (tier 1: 133 molecules, 468 positive and 351 negative query
  spectra; tier 2: 1,458, 6,531 and 4,440), each query spectrum ranks the molecule's window alone, on the same windows and
  candidate embeddings as the `max` row (`spectrum_alone`; one spectrum, so `max` and `mean` give the same order), and all
  of them are scored as one rank table by the scorer's rule (`benchmark.scorer.rank_submission`, the molecule's answer
  repeated once per spectrum).
- **The draws.** Draw d (0 to 9) takes, for each molecule, one positive-mode and one negative-mode spectrum uniformly
  among its spectra of that polarity, from `numpy.random.default_rng([d, crc32(molecule_id)])` (`score.draw_spectra`):
  the same molecule gets the same spectra in every run, so the runs are compared on identical inputs (checked by
  `polarity_control.py`, which refuses a pair whose spectra differ).
- **Averaging.** Each molecule's reciprocal rank (and hit@1, hit@25) is averaged over the 10 draws, then MRR@25 with its
  bootstrap interval and the paired difference positive minus negative (`benchmark.scorer.paired_difference`, 1,000
  resamples of molecules, seed 0) over the averaged values. Each draw's own MRR and paired gap are kept (`per_draw`), and
  so is the limit of infinitely many draws, each molecule's reciprocal rank averaged over all its spectra of the polarity
  (`every_spectrum`).
- **"All spectra"** is E6's split (`max_positive_only` against `max_negative_only`), from the same scoring call; for E2 it
  reproduces E6's numbers. **The share of the gap the count explained** is 1 − (one-spectrum gap / all-spectra gap), point
  estimates; its uncertainty is the paired interval of the per-molecule all-spectra gap minus the per-molecule one-spectrum
  gap. Since one spectrum has no combine, the one-spectrum gap is read against both the `max` and the `mean` all-spectra
  gaps.

### The gap, all spectra against one spectrum per polarity

MRR@25 [95 % interval] (hit@1 in brackets) over the both-mode molecules; gaps are positive minus negative, paired, with the
share of resamples above zero in brackets.

**Tier 1 (timsTOF, the test instrument), n 133:**

| run | positive, all spectra | negative, all spectra | gap, all spectra | positive, one spectrum | negative, one spectrum | gap, one spectrum | all-spectra gap minus one-spectrum gap | share of the gap the count explained (`max` / `mean`) |
|---|---|---|---|---|---|---|---|---|
| E2 | 0.515 [0.449, 0.579] (0.368) | 0.403 [0.346, 0.465] (0.226) | +0.112 [+0.042, +0.173] (1.00) | 0.450 [0.392, 0.511] (0.321) | 0.382 [0.330, 0.438] (0.205) | +0.069 [+0.005, +0.124] (0.98) | +0.044 [+0.004, +0.082] | 0.39 / 0.43 |
| E4 | 0.369 [0.307, 0.430] (0.218) | 0.290 [0.236, 0.348] (0.150) | +0.079 [+0.016, +0.144] (1.00) | 0.338 [0.287, 0.397] (0.193) | 0.290 [0.238, 0.347] (0.149) | +0.048 [-0.006, +0.106] (0.95) | +0.031 [+0.005, +0.058] | 0.40 / 0.45 |
| E0c | 0.466 [0.395, 0.531] (0.323) | 0.365 [0.308, 0.425] (0.211) | +0.102 [+0.026, +0.165] (1.00) | 0.414 [0.357, 0.472] (0.289) | 0.355 [0.299, 0.413] (0.204) | +0.059 [-0.002, +0.114] (0.97) | +0.043 [+0.005, +0.079] | 0.43 / 0.04 |
| E0c_seed1 | 0.431 [0.364, 0.493] (0.293) | 0.328 [0.274, 0.382] (0.158) | +0.103 [+0.038, +0.166] (1.00) | 0.380 [0.320, 0.440] (0.244) | 0.320 [0.269, 0.370] (0.156) | +0.060 [+0.003, +0.113] (0.98) | +0.043 [+0.010, +0.073] | 0.41 / 0.30 |

**Tier 2 (Orbitrap and QTOF, COCONUT molecules), n 1,458:**

| run | positive, all spectra | negative, all spectra | gap, all spectra | positive, one spectrum | negative, one spectrum | gap, one spectrum | all-spectra gap minus one-spectrum gap | share of the gap the count explained (`max` / `mean`) |
|---|---|---|---|---|---|---|---|---|
| E2 | 0.514 [0.491, 0.535] (0.379) | 0.464 [0.443, 0.485] (0.331) | +0.049 [+0.027, +0.070] (1.00) | 0.479 [0.459, 0.497] (0.344) | 0.441 [0.421, 0.459] (0.305) | +0.038 [+0.020, +0.055] (1.00) | +0.012 [-0.000, +0.023] | 0.24 / 0.33 |
| E4 | 0.465 [0.444, 0.485] (0.332) | 0.397 [0.378, 0.419] (0.257) | +0.067 [+0.047, +0.086] (1.00) | 0.427 [0.408, 0.446] (0.297) | 0.380 [0.361, 0.398] (0.238) | +0.048 [+0.031, +0.064] (1.00) | +0.020 [+0.008, +0.031] | 0.29 / 0.32 |
| E0c | 0.475 [0.453, 0.496] (0.342) | 0.432 [0.411, 0.453] (0.298) | +0.043 [+0.024, +0.064] (1.00) | 0.443 [0.424, 0.461] (0.313) | 0.406 [0.387, 0.424] (0.270) | +0.037 [+0.021, +0.054] (1.00) | +0.006 [-0.005, +0.019] | 0.14 / 0.28 |
| E0c_seed1 | 0.478 [0.456, 0.499] (0.348) | 0.415 [0.393, 0.436] (0.281) | +0.063 [+0.042, +0.083] (1.00) | 0.439 [0.419, 0.457] (0.310) | 0.397 [0.378, 0.416] (0.260) | +0.041 [+0.024, +0.058] (1.00) | +0.022 [+0.010, +0.033] | 0.35 / 0.34 |

The `mean` all-spectra gaps, for the second share: tier 1 +0.119 (E2), +0.086 (E4), +0.061 (E0c), +0.085 (E0c_seed1);
tier 2 +0.056, +0.070, +0.052, +0.063. Going from all spectra to one per side costs the positive side more than the
negative (E2, `max`: positive −0.065 [−0.097, −0.032] and negative −0.021 [−0.040, −0.004] on tier 1, −0.035 and −0.023
on tier 2), which is the count effect E6's caveat pointed at.

### Each draw on its own, and the seed

| tier | run | gap, one spectrum (10 draws averaged) | the per-draw gaps: mean, sd | lowest, highest | draws whose own interval excludes zero | every-spectrum limit |
|---|---|---|---|---|---|---|
| t1 | E2 | +0.069 [+0.005, +0.124] | +0.069, 0.016 | +0.046, +0.098 | 4 of 10 | +0.067 [+0.007, +0.123] |
| t1 | E4 | +0.048 [-0.006, +0.106] | +0.048, 0.018 | +0.014, +0.074 | 2 of 10 | +0.045 [-0.009, +0.103] |
| t1 | E0c | +0.059 [-0.002, +0.114] | +0.059, 0.022 | +0.012, +0.084 | 3 of 10 | +0.050 [-0.009, +0.105] |
| t1 | E0c_seed1 | +0.060 [+0.003, +0.113] | +0.060, 0.013 | +0.042, +0.083 | 4 of 10 | +0.057 [+0.001, +0.109] |
| t2 | E2 | +0.038 [+0.020, +0.055] | +0.038, 0.006 | +0.031, +0.046 | 10 of 10 | +0.036 [+0.019, +0.052] |
| t2 | E4 | +0.048 [+0.031, +0.064] | +0.048, 0.003 | +0.044, +0.053 | 10 of 10 | +0.046 [+0.030, +0.062] |
| t2 | E0c | +0.037 [+0.021, +0.054] | +0.037, 0.006 | +0.026, +0.043 | 10 of 10 | +0.034 [+0.018, +0.050] |
| t2 | E0c_seed1 | +0.041 [+0.024, +0.058] | +0.041, 0.006 | +0.033, +0.054 | 10 of 10 | +0.040 [+0.022, +0.058] |

The run against run differences of the same rows (first minus second, paired over the both-mode molecules, on the same
drawn spectra):

| tier | pair | positive, one spectrum | negative, one spectrum | change of the one-spectrum gap | positive, all spectra (`max`) | negative, all spectra (`max`) | change of the all-spectra gap (`max`) |
|---|---|---|---|---|---|---|---|
| t1 | E4 − E2 | -0.113 [-0.153, -0.067] | -0.092 [-0.139, -0.043] | -0.021 [-0.079, +0.042] | -0.146 [-0.201, -0.084] | -0.113 [-0.166, -0.056] | -0.033 [-0.101, +0.040] |
| t2 | E4 − E2 | -0.051 [-0.062, -0.039] | -0.061 [-0.074, -0.049] | +0.010 [-0.007, +0.028] | -0.049 [-0.064, -0.034] | -0.067 [-0.083, -0.051] | +0.018 [-0.002, +0.040] |
| t1 | E0c − E2 | -0.037 [-0.063, -0.011] | -0.027 [-0.063, +0.010] | -0.010 [-0.053, +0.030] | -0.049 [-0.088, -0.010] | -0.038 [-0.078, +0.003] | -0.011 [-0.063, +0.037] |
| t2 | E0c − E2 | -0.035 [-0.043, -0.027] | -0.035 [-0.044, -0.027] | -0.000 [-0.011, +0.010] | -0.038 [-0.050, -0.027] | -0.032 [-0.043, -0.022] | -0.006 [-0.021, +0.009] |
| t1 | E0c_seed1 − E0c | -0.034 [-0.071, -0.000] | -0.035 [-0.077, +0.006] | +0.002 [-0.041, +0.046] | -0.035 [-0.081, +0.010] | -0.036 [-0.088, +0.008] | +0.001 [-0.057, +0.063] |
| t2 | E0c_seed1 − E0c | -0.004 [-0.013, +0.004] | -0.009 [-0.019, +0.002] | +0.004 [-0.008, +0.017] | +0.002 [-0.010, +0.014] | -0.017 [-0.030, -0.005] | +0.020 [+0.003, +0.037] |

### By adduct

Against the same molecules' positive spectra: per negative adduct, each molecule's reciprocal rank averaged over its
spectra of that adduct alone (a draw restricted to the adduct, without the draw noise) against its positive-mode spectra
averaged the same way (the every-spectrum expectation), paired as positive minus negative (`by_adduct` in the polarity
JSONs). The single-spectrum rows for tier 1's [M-H2O-H]- are one spectrum of one molecule.

| tier | negative adduct | spectra / molecules | E2: the adduct alone against the same molecules' positive spectra | gap E2 | gap E4 | gap E0c |
|---|---|---|---|---|---|---|
| t1 | [M+CH2O2-H]- | 91 / 35 | 0.385 against 0.460 | +0.075 [-0.036, +0.182] | +0.033 [-0.077, +0.138] | +0.067 [-0.048, +0.177] |
| t1 | [M+Cl]- | 7 / 5 | 0.378 against 0.458 | +0.080 [-0.288, +0.318] | -0.030 [-0.322, +0.152] | +0.085 [+0.019, +0.149] |
| t1 | [M-H2O-H]- | 1 / 1 | 0.143 against 0.700 | +0.557 [+0.557, +0.557] | +0.403 [+0.403, +0.403] | +0.611 [+0.611, +0.611] |
| t1 | [M-H]- | 252 / 110 | 0.384 against 0.442 | +0.059 [-0.008, +0.127] | +0.054 [-0.008, +0.114] | +0.046 [-0.022, +0.108] |
| t2 | [M+CH2O2-H]- | 661 / 299 | 0.481 against 0.538 | +0.057 [+0.018, +0.093] | +0.084 [+0.051, +0.117] | +0.050 [+0.012, +0.086] |
| t2 | [M+Cl]- | 468 / 217 | 0.444 against 0.593 | +0.149 [+0.106, +0.193] | +0.147 [+0.105, +0.188] | +0.154 [+0.103, +0.206] |
| t2 | [M-H2O-H]- | 19 / 15 | 0.251 against 0.329 | +0.077 [-0.033, +0.188] | +0.071 [-0.082, +0.222] | -0.020 [-0.158, +0.087] |
| t2 | [M-H]- | 3,292 / 1,319 | 0.452 against 0.469 | +0.017 [+0.001, +0.034] | +0.029 [+0.012, +0.045] | +0.018 [+0.001, +0.036] |

And adduct against adduct on the molecules that have both (`adduct_pairs` in `polarity_control.json`, from the committed
per-spectrum ranks): [M+H]+ against each negative adduct, and each positive adduct against [M-H]-. Rows with fewer than
ten molecules are anecdotes.

| tier | first against second | molecules | E2 MRR@25, first / second | E2 difference | E4 difference | E0c difference |
|---|---|---|---|---|---|---|
| t1 | [M+H]+ against [M+CH2O2-H]- | 26 | 0.677 / 0.423 | +0.254 [+0.119, +0.395] | +0.157 [+0.010, +0.318] | +0.232 [+0.102, +0.367] |
| t1 | [M+H]+ against [M+Cl]- | 5 | 0.644 / 0.378 | +0.266 [+0.032, +0.616] | +0.096 [+0.029, +0.164] | +0.247 [+0.003, +0.500] |
| t1 | [M+H]+ against [M-H2O-H]- | 1 | 1.000 / 0.143 | +0.857 [+0.857, +0.857] | +0.875 [+0.875, +0.875] | +0.833 [+0.833, +0.833] |
| t1 | [M+H]+ against [M-H]- | 100 | 0.524 / 0.394 | +0.130 [+0.056, +0.212] | +0.116 [+0.041, +0.192] | +0.113 [+0.041, +0.189] |
| t1 | [M+K]+ against [M-H]- | 7 | 0.094 / 0.492 | -0.398 [-0.704, -0.089] | -0.179 [-0.500, +0.121] | -0.383 [-0.700, -0.099] |
| t1 | [M+NH4]+ against [M-H]- | 18 | 0.298 / 0.336 | -0.037 [-0.135, +0.057] | +0.001 [-0.156, +0.173] | -0.009 [-0.141, +0.139] |
| t1 | [M+Na]+ against [M-H]- | 35 | 0.194 / 0.343 | -0.149 [-0.232, -0.066] | -0.155 [-0.242, -0.072] | -0.114 [-0.214, -0.019] |
| t1 | [M-2H2O+H]+ against [M-H]- | 3 | 0.033 / 0.233 | -0.200 [-0.400, +0.000] | +0.407 [-0.045, +1.000] | -0.103 [-0.167, +0.000] |
| t1 | [M-H2O+H]+ against [M-H]- | 13 | 0.367 / 0.428 | -0.061 [-0.226, +0.082] | +0.000 [-0.215, +0.232] | +0.023 [-0.124, +0.186] |
| t2 | [M+H]+ against [M+CH2O2-H]- | 237 | 0.591 / 0.512 | +0.079 [+0.037, +0.121] | +0.110 [+0.069, +0.152] | +0.076 [+0.030, +0.124] |
| t2 | [M+H]+ against [M+Cl]- | 195 | 0.651 / 0.449 | +0.202 [+0.145, +0.253] | +0.200 [+0.147, +0.252] | +0.210 [+0.152, +0.262] |
| t2 | [M+H]+ against [M-H2O-H]- | 13 | 0.399 / 0.290 | +0.109 [-0.007, +0.228] | +0.136 [-0.059, +0.316] | +0.014 [-0.083, +0.101] |
| t2 | [M+H]+ against [M-H]- | 1,246 | 0.502 / 0.449 | +0.053 [+0.034, +0.071] | +0.061 [+0.044, +0.079] | +0.054 [+0.036, +0.074] |
| t2 | [M+K]+ against [M-H]- | 319 | 0.222 / 0.329 | -0.106 [-0.147, -0.069] | -0.070 [-0.100, -0.037] | -0.095 [-0.135, -0.060] |
| t2 | [M+NH4]+ against [M-H]- | 367 | 0.387 / 0.392 | -0.005 [-0.044, +0.032] | +0.011 [-0.022, +0.042] | +0.001 [-0.038, +0.038] |
| t2 | [M+Na]+ against [M-H]- | 546 | 0.258 / 0.360 | -0.101 [-0.129, -0.073] | -0.079 [-0.106, -0.053] | -0.113 [-0.141, -0.086] |
| t2 | [M-2H2O+H]+ against [M-H]- | 12 | 0.460 / 0.400 | +0.059 [-0.125, +0.236] | -0.167 [-0.370, +0.023] | +0.030 [-0.215, +0.253] |
| t2 | [M-H2O+H]+ against [M-H]- | 121 | 0.368 / 0.389 | -0.021 [-0.083, +0.039] | +0.008 [-0.054, +0.073] | -0.043 [-0.106, +0.022] |

### By the number of peaks in the drawn spectrum

The drawn spectrum's peak count as in the query file (the model reads the 100 most intense); each spectrum weighted by its
chance of being drawn (one over its molecule's spectra of that polarity), so that each molecule weighs one per polarity as
in the one-spectrum rows; "molecules" is the expected number of molecules whose drawn spectrum falls in the bin; the
interval is a bootstrap over molecules (`drawn_peaks` in `polarity_control.json`). The bins hold different molecules on the
two sides, so this is not paired. On the both-mode molecules the median peak count is 79.5 positive against 43 negative on
tier 1 and 38 against 16 on tier 2 (`by_peaks.median_peaks` in the polarity JSONs). The polarity JSONs also carry a
spectrum-weighted version (`by_peaks`), which counts each spectrum once; the last row shows why it should not be read:
spectrum-weighted, tier 2's negative spectra score above the positive ones, the opposite of the molecule-weighted gap,
because weighting by spectra weighs molecules by how many spectra they have.

| tier | peaks in the drawn spectrum | positive: molecules (expected) | E2 | E4 | E0c | negative: molecules (expected) | E2 | E4 | E0c |
|---|---|---|---|---|---|---|---|---|---|
| t1 | 1–9 | 4.3 | 0.315 [0.140, 0.588] | 0.316 | 0.199 | 9.7 | 0.333 [0.156, 0.537] | 0.174 | 0.324 |
| t1 | 10–19 | 7.9 | 0.394 [0.216, 0.575] | 0.245 | 0.270 | 15.7 | 0.318 [0.167, 0.490] | 0.175 | 0.352 |
| t1 | 20–49 | 35.8 | 0.475 [0.356, 0.588] | 0.403 | 0.474 | 49.5 | 0.417 [0.334, 0.502] | 0.321 | 0.342 |
| t1 | 50–99 | 35.5 | 0.435 [0.322, 0.551] | 0.309 | 0.353 | 38.7 | 0.372 [0.285, 0.468] | 0.319 | 0.357 |
| t1 | ≥ 100 | 49.5 | 0.458 [0.376, 0.546] | 0.326 | 0.423 | 19.4 | 0.380 [0.273, 0.504] | 0.322 | 0.378 |
| t1 | all (draw-weighted; spectrum-weighted) | | 0.448; 0.435 | 0.337; 0.323 | 0.402; 0.382 | | 0.381; 0.411 | 0.293; 0.289 | 0.352; 0.370 |
| t2 | 1–9 | 257.2 | 0.448 [0.413, 0.484] | 0.385 | 0.396 | 402.0 | 0.450 [0.419, 0.481] | 0.386 | 0.403 |
| t2 | 10–19 | 272.1 | 0.533 [0.502, 0.562] | 0.494 | 0.498 | 323.6 | 0.465 [0.433, 0.496] | 0.414 | 0.432 |
| t2 | 20–49 | 364.9 | 0.555 [0.523, 0.583] | 0.499 | 0.530 | 380.7 | 0.474 [0.443, 0.504] | 0.424 | 0.447 |
| t2 | 50–99 | 227.0 | 0.520 [0.485, 0.551] | 0.470 | 0.490 | 183.5 | 0.433 [0.385, 0.483] | 0.333 | 0.398 |
| t2 | ≥ 100 | 336.9 | 0.337 [0.305, 0.367] | 0.297 | 0.297 | 168.2 | 0.304 [0.255, 0.355] | 0.257 | 0.278 |
| t2 | all (draw-weighted; spectrum-weighted) | | 0.476; 0.439 | 0.427; 0.393 | 0.440; 0.403 | | 0.440; 0.477 | 0.380; 0.415 | 0.406; 0.438 |

### What it says

- **On tier 2 the gap is real once the count is controlled.** E2's one-spectrum gap is +0.038 [+0.020, +0.055], every
  resample positive; each of the ten draws on its own excludes zero (+0.031 to +0.046, sd 0.006), and the every-spectrum
  limit is +0.036. The count explains about a quarter of E2's all-spectra gap (0.24 of the `max` gap, all minus one +0.012
  [−0.000, +0.023]; 0.33 of the `mean` gap); three quarters remain. E4 (+0.048), E0c (+0.037) and E0c_seed1 (+0.041) agree.
  The seed moves the one-spectrum gap by +0.004 [−0.008, +0.017], about a tenth of the gap, the same ratio as tier 2's
  earlier seed spread of 0.004 on absolute MRR.
- **On tier 1, the test instrument, it is at the edge of distinguishable from zero, not beyond.** The point estimate
  survives and is stable: +0.069 (E2), +0.048 (E4), +0.059 (E0c), +0.060 (E0c_seed1), about three fifths of each run's
  all-spectra `max` gap (the count explains 0.39 to 0.43 of it in all four checkpoints; E2 all minus one +0.044 [+0.004,
  +0.082]). But with 133 molecules each interval is about ±0.06 and reaches zero or nearly: E2 [+0.005, +0.124], E0c_seed1
  [+0.003, +0.113], E0c [−0.002, +0.114], E4 [−0.006, +0.106] (shares of resamples above zero 0.95 to 0.98), and only 2 to
  4 of the 10 single draws exclude zero. It is not a seed effect: the seed moves the tier-1 one-spectrum gap by +0.002
  [−0.041, +0.046] and the four checkpoints agree within 0.021. What limits it is the molecule count, as the np slice's seed
  spread of 0.056 on 245 molecules already said for small sets. It agrees in sign and roughly in size with tier 2.
- **The one-spectrum gap is the steadier measure.** Between the two E0c seeds the all-spectra `max` gap moved by +0.020
  [+0.003, +0.037] on tier 2 (0.043 to 0.063) while the one-spectrum gap moved by +0.004, so the share the count explains
  is itself unstable on tier 2 (0.14 for E0c, 0.35 for E0c_seed1); the one-spectrum gaps are the numbers to quote.
- **E4 shows the same gap as E2.** Without DreaMS pretraining the one-spectrum gap is +0.048 on both tiers; E4 minus E2
  changes it by +0.010 [−0.007, +0.028] on tier 2 and −0.021 [−0.079, +0.042] on tier 1. E4 reads both polarities worse by
  similar amounts (tier 2: positive −0.051, negative −0.061). The gap is not a product of DreaMS's positive-mode-only
  pretraining. E0c has E2's gap too (−0.000 [−0.011, +0.010] on tier 2): the curriculum lifts both sides by 0.035.
- **The adducts carry it, more than the polarity.** [M+H]+ is the best-read adduct and beats every negative one on the
  molecules that have both: [M-H]- by +0.053 [+0.034, +0.071] on tier 2 (1,246 molecules) and +0.130 [+0.056, +0.212] on
  tier 1 (100), [M+CH2O2-H]- by +0.079 and +0.254, [M+Cl]- by +0.202 [+0.145, +0.253] (tier 2, 195). But the other positive
  adducts are no better than [M-H]-: [M+Na]+ scores 0.101 [0.073, 0.129] below it on tier 2 and 0.149 [0.066, 0.232]
  below on tier 1, [M+K]+ 0.106 below on tier 2, and [M+NH4]+ and [M-H2O+H]+ equal it. Against a molecule's positive
  spectra as a whole, tier 2's [M-H]- lags by only +0.017 [+0.001, +0.034] (1,319 molecules; 3,292 of the 4,440 negative
  spectra), [M+CH2O2-H]- by +0.057 [+0.018, +0.093] (299) and [M+Cl]- by +0.149 [+0.106, +0.193] (217): on tier 2 the
  chloride and formate adducts, which fragment little, are most of the gap, and deprotonated spectra read nearly as well as
  the positive mix. Tier 1 has 7 chloride spectra; its [M-H]- lag is larger, +0.059 [−0.008, +0.127] (110 molecules), and
  its formate lag +0.075 [−0.036, +0.182] (35), both with intervals reaching zero. E4 and E0c show the same pattern.
- **The smaller peak count does not explain it.** At equal peak count the drawn positive spectrum still reads better from
  10 peaks up on tier 2 (0.533 against 0.465 at 10–19 peaks, 0.555 against 0.474 at 20–49, 0.520 against 0.433 at 50–99,
  0.337 against 0.304 at 100 or more) and equally at 1–9 (0.448 against 0.450); spectra with 100 peaks or more read worst
  on both sides. Tier 1's bins are small and overlap.
- **What it bears on.** The E5 decision row names "the within-molecule gap persisting once the spectrum count is
  controlled" as one thing that would reopen E5. It persists: on tier 2 clearly (+0.038), on tier 1 as a stable point
  estimate (+0.048 to +0.069) whose intervals reach zero or nearly. Two further facts bear on what E5 would address: E4, with
  no pretraining at all, has the same gap, so a positive-mode-only pretraining is not what separates the polarities; and the
  gap follows the adduct ([M+H]+ best, [M+Na]+ and [M+K]+ below [M-H]-, the chloride and formate adducts furthest behind)
  more than the polarity. The stake arithmetic of the E5 decision applies with the smaller number: 0.116 × 0.038 ≈ 0.004 of
  MRR@25 on a tier-2-like test. Stated as evidence; the decision is the user's.

### Caveats

- Tier 1's both-mode set is 133 molecules; its intervals are about ±0.06 and its per-adduct rows smaller still.
- One spectrum per side is a random spectrum of each polarity, so it reads whatever adducts the molecule's queries have: on
  the positive side a draw lands on [M+Na]+ or [M+K]+ as often as the molecule has them. That is the right comparison for
  the count question; the adduct tables show what it mixes.
- The seed spread of the gaps comes from one pair of seeds (E0c, E0c_seed1); the fine-tuned regime's other seed spreads
  (above) come from the same pair.
- The peak bins are not paired (different molecules on the two sides of a bin).

### Choices made

1. **A sibling flag**, `--polarity-draws N`, that needs `--split-polarity` and is off by default, rather than a change to
   `--split-polarity`: E6's command writes what it wrote before. Tested end to end on a synthetic tier: the second call
   adds only `one_spectrum` to the polarity JSON and `t<tier>_class2_polarity_one_spectrum` to the record, and every other
   key, row and score file is identical.
2. **Every spectrum ranked once, the draws taken over that table**, rather than a ranking per draw: the ten draws then use
   the same per-spectrum ranks, cost nothing, and the every-spectrum limit comes with them. The scorer's rule is applied
   per spectrum through `rank_submission`, as E6 did for its rows, not by comparing keys.
3. **Seeded per molecule and draw** (`default_rng([draw, crc32(molecule_id)])`), rather than one generator per draw walking
   the molecule list: a molecule's draw does not depend on which other molecules are scored, and every run reads the same
   spectra, so the run pairs are on identical inputs.
4. **Ten draws**, the number proposed when the measurement was asked for. The every-spectrum limit (the expectation of a draw) is within 0.009 of the
   ten-draw average in every run and tier, so more draws would not change the reading. hit@1 and hit@25 of the
   one-spectrum rows are the share of draws that hit, averaged over molecules.
5. **One pair of one-spectrum rows** (`positive_one`, `negative_one`) without a combine prefix, since with one spectrum
   `max` and `mean` coincide (tested); they are the `max_<polarity>_one` and `mean_<polarity>_one` rows at once and are read
   against both combines' all-spectra gaps.
6. **The adduct breakdown by expectation**: per molecule the average over its spectra of the adduct, rather than the ten
   draws conditioned on the adduct, which would leave few draws per molecule for the rarer adducts; it is the same quantity
   without the draw noise. The head-to-heads were added because the per-adduct table alone hides that the positive side
   mixes [M+H]+ with adducts that read worse than [M-H]-.
7. **Peak bins** 1–9, 10–19, 20–49, 50–99 and 100 or more (the model reads the 100 most intense peaks). `score.py` writes a
   spectrum-weighted table (`by_peaks`); this section reads the draw-weighted one from `polarity_control.py`, because
   spectrum weighting reverses the sign of the tier-2 comparison.
8. **E0c_seed1 scored as well**, not asked for: without it the gaps could only be read against seed spreads measured on
   other quantities.
9. **The records.** Rescoring rewrites every row of a record with new timings and adds the polarity counts to each row's
   `counts`; as for E6, the committed records were kept and only the new keys added (E2: the two `polarity_one_spectrum`
   keys; E4, E0c and E0c_seed1: those and the two `polarity_split` keys). Every committed score file of the four runs was
   regenerated identical byte for byte (in the main checkout this time, so the submission paths match too), every committed
   record row reproduced apart from its timing counts, and E2's two polarity JSONs reproduced every existing key exactly.
   E2's existing `polarity_split` entries keep their `file` path in E6's worktree. The tier-2 polarity JSONs are about
   1.1 MB each, since they keep the per-spectrum ranks.

## E3: the graph structure encoder (28 October 2026)


*The graph encoder's code (`ranker/graphs.py`, `model.GraphEncoder`, the routing in `train.py`, `embed.py` and `score.py`, five tests) lives on the branch `ranker-e3` (pull request 3, closed without merging on 28 October 2026, since the swap lost); the records, score files and this section were carried to `main` so the decision and its numbers are here. A run of the `E3` preset on `main` raises `NotImplementedError` as before.*

E3 is E2's configuration (the `all` regime, the isomer curriculum with 16 hard negatives per positive in the final 10 %
of steps, batch 256, 20 epochs, seed 0) with the structure side swapped from the Morgan-count fingerprint network to a
graph neural network: the controlled comparison for question 1 of `docs/rankers/class2_ranker.md`. Training, the loss, the
negatives, validation and scoring are the same code; only how a structure becomes a 1,024-d unit vector changed
(`structure_encoder: "graph"`; `ranker/graphs.py`, `ranker/model.py` `GraphEncoder`). One A100 on Modal (`ranker/modal_app.py`,
the preset unchanged, nothing overridden), scored on this laptop on both tiers with `--drop-visible-library` as above.
Record `results/ranker/E3.json`, score files `results/benchmark/ranker_E3_*.scores.json`, the paired differences against E2
and E0c in `results/ranker/e3_pairs.json` (from `ranker/compare_runs.py`, E6's comparison script, which gives the same
numbers as the uncommitted script behind `experiment_pairs.json`; its keys are `max`, `gain_max`, `max_linked`,
`gain_max_linked`, `max_slice_np`, `gain_max_slice_np` and so on), the laptop smoke runs `results/ranker/E3_smoke.json` and `E2_smoke.json`.

**Decision: the fingerprint network stays.** E3 reads spectra worse than E2 on both tiers by far more than the run-to-run
spread, and worse than E0c, which has no curriculum at all. The row (the same columns as the tables above; E2 and E0c
repeated for reading):

| run | regime | GPU | epochs run | best epoch | s per step (regime) | GPU hours | val rest MRR@25 | tier-1 class-2 MRR@25 (max) | tier-1 gain over blind | tier-1 gain, linked | tier-2 MRR@25 (max) | tier-2 gain over blind | tier-2 gain, linked | np slice MRR@25 | spectrum-blind t1 | library-first t1 | enveda-180 in top-5 wrong, np |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0c | `all` | NVIDIA A100-SXM4-80GB | 14 | 11 | 0.174 (0.178) | 0.36 | 0.669 | 0.480 [0.463, 0.496] | +0.265 [+0.249, +0.280] | +0.333 [+0.310, +0.356] | 0.467 [0.453, 0.482] | +0.332 [+0.318, +0.347] | +0.309 [+0.294, +0.326] | 0.452 | 0.214 | 0.372 | 0.044 |
| E2 | `all` | NVIDIA A100-SXM4-80GB | 20 | 20 | 0.180 (0.183) | 0.53 | 0.701 | 0.515 [0.499, 0.532] | +0.285 [+0.269, +0.300] | +0.363 [+0.337, +0.385] | 0.496 [0.482, 0.511] | +0.350 [+0.336, +0.365] | +0.325 [+0.309, +0.340] | 0.510 | 0.231 | 0.372 | 0.051 |
| E3 | `all` | NVIDIA A100 80GB PCIe | 20 | 20 | 0.199 (0.203) | 0.59 | 0.632 | 0.472 [0.454, 0.488] | +0.247 [+0.230, +0.262] | +0.321 [+0.296, +0.343] | 0.424 [0.410, 0.438] | +0.281 [+0.268, +0.295] | +0.246 [+0.231, +0.261] | 0.360 | 0.226 | 0.372 | 0.043 |

| run | tier-1 `max` hit@1 / hit@25 | linked subset MRR | `mean` MRR@25 | `mean` gain | `max_tokens_unknown` MRR@25 | its gain | `max_drop_visible` MRR@25 | its gain over the stripped-window control | blind control on stripped windows | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 | 0.394 / 0.815 | 0.566 | 0.522 [0.505, 0.538] | +0.291 [+0.275, +0.306] | 0.515 | +0.284 [+0.268, +0.299] | 0.544 | +0.296 [+0.281, +0.311] | 0.247 | 0.478 / 0.530 |
| E3 | 0.352 / 0.802 | 0.514 | 0.482 [0.465, 0.498] | +0.256 [+0.240, +0.272] | 0.472 | +0.246 [+0.229, +0.262] | 0.498 | +0.254 [+0.238, +0.270] | 0.244 | 0.415 / 0.495 |

| run | tier-2 `mean` MRR@25 | `mean` gain | `max_tokens_unknown` gain | `max_drop_visible` gain | spectrum-blind t2 | library-first t2 | enveda-180 in top-5 wrong (t2) | negative / positive mode | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|
| E2 | 0.519 [0.505, 0.533] | +0.373 [+0.358, +0.388] | +0.348 [+0.335, +0.363] | +0.383 [+0.369, +0.397] | 0.146 | 0.366 | 0.054 | 0.441 / 0.483 | 0.435 / 0.555 |
| E3 | 0.448 [0.436, 0.461] | +0.305 [+0.292, +0.318] | +0.283 [+0.271, +0.298] | +0.303 [+0.290, +0.318] | 0.143 | 0.366 | 0.057 | 0.355 / 0.418 | 0.354 / 0.491 |

### Run against run

Paired on the same molecules (`results/ranker/e3_pairs.json`; first minus second, 95 % interval, share of resamples above
zero): the `max` rows' MRR@25 and the difference of the two runs' gains over their own blind controls, as in the tables above.

| pair (first minus second) | tier-1 MRR@25 (`max`) | tier-1 gain over blind | tier-1 gain, linked subset | tier-1 gain, np slice | tier-1 gain, gnps slice | tier-2 MRR@25 (`max`) | tier-2 gain over blind | tier-2 gain, linked |
|---|---|---|---|---|---|---|---|---|
| E3 − E2 | -0.043 [-0.055, -0.030] (0.00) | -0.038 [-0.054, -0.021] (0.00) | -0.043 [-0.067, -0.020] (0.00) | -0.162 [-0.210, -0.111] (0.00) | -0.024 [-0.041, -0.009] (0.00) | -0.072 [-0.084, -0.060] (0.00) | -0.069 [-0.082, -0.054] (0.00) | -0.079 [-0.095, -0.063] (0.00) |
| E3 − E0c | -0.007 [-0.020, +0.007] (0.15) | -0.019 [-0.034, -0.003] (0.01) | -0.012 [-0.036, +0.012] (0.14) | -0.101 [-0.149, -0.050] (0.00) | -0.009 [-0.026, +0.007] (0.15) | -0.043 [-0.055, -0.031] (0.00) | -0.051 [-0.065, -0.037] (0.00) | -0.063 [-0.080, -0.049] (0.00) |

### What the run says

- **Question 1: the fingerprint network wins, outright.** The rule was the better gain over blind on tier 1 and tier 2, read
  against the measured spread (0.011 on the tier-1 gain, 0.004 on tier 2, 0.056 on the np slice; the fingerprint network to
  stay on a tie). E3's gain is 0.038 [0.021, 0.054] below E2's on tier 1 and 0.069 [0.054, 0.082] below on tier 2, no
  resample the other way; on the np slice, the test's closest proxy, 0.162 [0.111, 0.210] below (E3's np MRR 0.360 against
  E2's 0.510), on the linked subset 0.043 (tier 1) and 0.079 (tier 2) below, on gnps 0.024 below. E3 also trails E0c, which
  has no curriculum: tier-2 gain -0.051 [-0.065, -0.037], np -0.101, while on the overall tier-1 numbers the two are within
  the spread (`max` -0.007 [-0.020, +0.007]). The blind controls are alike (tier 1 0.226 against E2's 0.231, tier 2 0.143
  against 0.146; np 0.096 against 0.084), so the gap is in reading the spectrum against a structure, not in the prior.
  `mean` beats `max` for E3 as for every run (tier 1 0.482 against 0.472, tier 2 0.448 against 0.424) and the pairing on
  `mean` gives the same answer (-0.040 tier 1, -0.071 tier 2).
- **The gap is largest on natural products.** E3 − E2 on the tier-1 slices: np -0.162, tb -0.112 [-0.270, +0.030] (24
  molecules), gnps -0.024; and tier 2 (COCONUT molecules among natural-product isomers) -0.069 against tier 1's -0.038. The
  graph network separates drug-like library molecules nearly as well as the fingerprint network and natural-product
  isomers much worse; the linked subset says the same (tier 2 0.388 against 0.467).
- **It trained, and was still improving.** The loss fell every epoch (3.93, 2.55, 2.05, ... 0.86 at epoch 18; 1.63 and 1.58
  with the hard negatives, against E2's 0.67, 1.30, 1.24) and validation `rest` MRR@25 rose from 0.332 to 0.609 at epoch 18
  and 0.632 at epoch 20 with the curriculum, but it trailed E2 at every epoch (E2: 0.465 at epoch 1, 0.677 at 18, 0.701
  at 20) and its curve had not flattened the way E2's did from epoch 11 (E3 epochs 15 to 18: 0.599, 0.599, 0.631, 0.609).
  So at matched compute (the same 9,760 steps) the graph network is behind; whether it would close the gap given more
  epochs or another learning rate is not measured, and the decision is taken at the compute E2 used, which is the rule the
  E4 reading followed too. The learning rate was the preset's 1e-3 for the new parameters, kept as instructed; the
  smoke run and the real run both fell monotonically, so nothing said it was diverging, and nothing says it was optimal.
- **Diagnostics pass**: the tokens-unknown rows are within 0.001 of the model rows on tier 1 (0.472 against 0.472) and
  0.002 on tier 2 (0.426 against 0.424); the enveda-180 share of the np slice's top-5 wrong guesses is 0.043 (the window's
  share is about 0.09; E2 0.051). The answer is in its window for 2,284 of 2,634 (tier 1) and 2,950 of 3,172 (tier 2)
  molecules as for every run; the drop removes 36,629 and 56,030 candidates.

### What was built, and why this form

- **Features** (`ranker/graphs.py`): per atom, seven categories (element over C, N, O, S, P, F, Cl, Br, I, B, Si, Se and
  other; degree 0 to 5 and 6+; formal charge -2 to +2 clipped; aromaticity; hybridisation SP, SP2, SP3, SP3D, SP3D2 and
  other; total hydrogens 0 to 3 and 4+; ring membership); per bond, three (type single, double, triple, aromatic, other;
  conjugation; ring membership). Hydrogens are implicit as RDKit parses them, and stereochemistry is not featurised
  because the scorer's key ignores it. The encoder embeds each category and sums the embeddings, which is a linear
  layer over the one-hot concatenation, so the categories are the whole input. This is the standard GIN/OGB-style set
  without the chirality terms; it was chosen because every term is cheap to compute, deterministic, and read directly
  from the RDKit atom and bond objects. Cached per molecule key as concatenated uint8 and uint16 blocks with offsets
  under `build/ranker/graphs/` (`library.parquet`, `pool_A.parquet`, `pool_scoring.parquet`; on the volume, `graphs/`),
  the same pattern as the fingerprints (parse failures remembered, the file growing as runs need more keys): 356 bytes
  per tier-A molecule in memory (24.5 atoms on average), 19 MB on disk for the 364,271 pool molecules the laptop has
  touched, 0.3 s to read.
- **Collate**: a list of molecules becomes one batched graph without a Python loop (`GraphSet.batch_rows`: the atom and
  bond blocks gathered by ragged index arrays, the bond indices shifted by each molecule's first atom, both directions
  of every bond, a graph id per atom): 0.2 ms for a batch of 256 and 2.1 ms for 2,700 hard negatives (66,209 atoms,
  142,756 directed edges) on this laptop, so the per-step Python work is small; the per-step cost on the A100 is the
  network itself.
- **Network** (`model.GraphEncoder`, 7,399,424 parameters against the fingerprint network's 10,487,808): atom state of
  width 512; five layers, each `u = LayerNorm(h)`, `a_i = sum over bonds j->i of ReLU(u_j + e_ij)` with a per-layer bond
  embedding, `h = h + Dropout(MLP(u + a))` with a two-layer GELU MLP of width 1,024 (GINE's aggregation, which lets the
  bond order enter the message, under a pre-norm residual stream so five layers do not wash the input out); readout
  `LayerNorm`, then the sum and the mean over the graph's atoms concatenated (the sum carries size, the mean does not;
  both are accumulated in float32 so bfloat16 cannot lose atoms of a large molecule), then `Linear(1024, 1024)`, GELU,
  Dropout, `Linear(1024, 1024)` and L2 normalisation in float32, ending as the fingerprint encoder does. Message passing
  is `index_add_` in plain torch, no new dependency. The width and depth are config fields (`graph_hidden` 512,
  `graph_layers` 5) saved in the checkpoint, so `PairModel.load` rebuilds the architecture. Chosen as the simplest sound
  message-passing network with bond features; nothing in it was tuned.
- **Routing**: `train.Data`, `validate`, `embed.py` and `score.py` hand the structure encoder what its `features` says
  (dense fingerprint tensors, or batched graphs); the fingerprint path is unchanged. A graph run still reads the
  fingerprint caches, which define the molecule set and carry the masses: 265,828 training and 3,000 validation
  molecules, 124,547 per epoch, 488 steps, the same as E2 to the molecule. `embed.py`'s precomputed pool embeddings carry
  the graph encoder's digest as before.

### Timing and cost

- Modal, one A100 (an 80 GB PCIe card this time): data stage 84.5 s (268,828 library and 870,357 tier-A window
  molecules featurised as graphs on 16 processes, the fingerprint and pool caches read from the volume), 0.132 s per
  step in the frozen warm-up epoch (E2 0.123), 0.193 in the all-layers epochs (E2 0.178), 0.281 in the two curriculum
  epochs with about 2,700 hard negatives per step (E2 0.224); 0.199 s per step over the run, 0.59 GPU hours (E2 0.53).
  The run was not cancelled, no out-of-memory error, no code change and no restart; the preset's values were used as
  committed.
- Scoring on the laptop (CPU): tier 1 139 s, of which 28.1 s to embed the 116,263 window candidates from the cached
  graphs (1.3 s from fingerprints); tier 2 340 s, 45.3 s for 181,318 candidates after 111,611 of them were featurised
  cold. The graph encoder costs about 0.24 ms per candidate on the CPU against about 0.01 ms for the fingerprint network,
  within the budget `docs/rankers/class2_ranker.md` allowed for either.
- The smoke runs (laptop, CPU, 2,000 training and 200 validation molecules, 2 epochs of 30 steps at batch 32; E2's smoke
  run was made for the like-for-like comparison): E3_smoke validation MRR@25 0.148 then 0.167 (0.235 and 0.252 on `rest`)
  against E2_smoke 0.179 then 0.204 (0.232 and 0.272); losses 3.27 and 3.29 against 2.88 and 2.03; 0.50 s per step in
  the frozen epoch for both and 1.13 to 1.19 against 1.07 to 1.10 in the all-layers epoch; the data stage 13.9 s (2,200
  library and 162,578 pool molecules featurised on 4 processes) against 2.6 s from the fingerprint caches. On tier 1 the
  two-epoch graph checkpoint scores `max` 0.160 [0.150, 0.170] against its blind control's 0.164, a gain of -0.005
  [-0.015, +0.007], where the fingerprint smoke gains +0.079 [+0.066, +0.091] (0.226 against 0.148): after 60 small
  steps the graph network had not yet learned to read a spectrum, which the real run's first epochs repeat at scale
  (0.332 against 0.465 after epoch 1). The smoke proved the path end to end and nothing else.

### Notes

1. `index_add_` on CUDA accumulates in a nondeterministic order, so an E3 run is reproducible only to the fine-tuned
   regime's few thousandths (the E2 attempts' spread above), not bit-exactly.
2. The graph caches on the volume (`graphs/library.parquet`, `graphs/pool_A.parquet`) were created by the run; nothing
   else was created on Modal.
3. `results/ranker/E2_smoke.json` and its score files are an addition (the fingerprint smoke under E2's configuration).
   E3 was built and run on a branch cut before E6 landed on `main`; the branch was merged with `main` (E6's
   `compare_runs.py`, polarity split and polarity match) before the pull request, and the paired file was regenerated
   with the merged script.

## The final checkpoint: final20 and final30 on the admitted table (29 October 2026)

Step 2 of `docs/merges/final_model_and_merge_plan.md`: E2's recipe retrained on the cleaned table after the admission of MoNA
MetaboBASE, the Snyder libraries and margheRita (`results/clean/README.md`, "The admission of 28 October 2026"), as two
runs launched in parallel on Modal, one A100 each (the app's default; `RANKER_GPU` not set), on the volume
`mass-spec-ranker-data`, nothing else created on Modal:

```
modal run --detach ranker/modal_app.py --preset E2 --overrides '{"run_name": "final20"}'
modal run --detach ranker/modal_app.py --preset E2 --overrides '{"epochs": 30, "run_name": "final30"}'
.venv/bin/python -I ranker/score.py --tier {1,2} --condition class2 --checkpoint build/ranker/checkpoints/<run>/best.pt \
    --pool-tiers A --drop-visible-library --split-polarity
.venv/bin/python -I ranker/compare_runs.py results/ranker/final_pairs.json final30:final20 final20:E2 final30:E2
```

The only overrides are `run_name` and `epochs`; every other value is E2's preset as committed (seed 0, batch 256, the
`all` regime after one frozen epoch, InfoNCE at 0.05, 16 hard negatives per positive in the final 10 % of steps, half
from the window's library molecules, the learning rate restarted at 0.3 of peak). **Decision: `final30` is the final
checkpoint**, `build/ranker/checkpoints/final/best.pt` and `checkpoints/final/best.pt` on the volume (byte copies of
`final30`'s `best.pt`, sha256 `00120a54…21b1`; the checkpoint's own config says `run_name: final30`), with its tier-A
pool embeddings in `build/ranker/pool_A_embeddings.npy`. Records `results/ranker/{final20,final30}.json`, score files
`results/benchmark/ranker_{final20,final30}_*@poolA_t{1,2}_class2.scores.json` and the polarity JSONs beside them, the
paired differences in `results/ranker/final_pairs.json`.

What the new table changes for training, from the records: 265,979 training molecules against E2's 265,828 (the 151
new molecules; 149 of them train and 2 enter validation) and 2,018,969 training spectra against 2,015,386; an epoch of
124,760 molecules (37,428 of them enveda-180 under the 30 % cap) in 488 steps, as before; 9,760 steps for `final20` with
the curriculum from step 8,784 (epochs 19 and 20), 14,640 for `final30` from step 13,176 (epochs 28 to 30), about 1.34 M
hard negatives per curriculum epoch in both. The validation set is still the 3,000 smallest key hashes among the
non-benchmark molecules, and two of them changed: two new Snyder and margheRita molecules entered (`MKIFOPBVDBXRTO`,
`PKVDRQPENZXLCF`) and two enveda-180 molecules moved to training (`MFUMEYUTTJWQDV`, `UJBIUSFZQSVIIT`), so the `rest`
group is 997 molecules against E2's 995 and its MRR@25 is not on exactly E2's molecules. The benchmark's 5,806 keys
stayed excluded; the windows, the answers in them (2,284 of 2,634 on tier 1, 2,950 of 3,172 on tier 2) and the linked
subsets are E2's. On the scoring side the new library molecules only move the anchors and the drop: the visible-library
drop removes 36,646 tier-1 candidates (E2: 36,629) and 56,082 tier-2 ones (56,030), and the tier-2 `library_first`
anchor reads 0.365 (0.366); the `max`, `mean` and blind rows are computed exactly as E2's were.

**The rule, written down before either run was scored**: `final30` is chosen only if (a) its paired tier-2 gain over
blind exceeds `final20`'s by more than the measured spread (0.004) with an interval that excludes zero, (b) its tier-1
gain is not lower than `final20`'s by more than its spread (0.011), and (c) its validation `rest` MRR@25 is higher by
more than 0.001 (the spread of the best `rest` value between E0c's two seeds); otherwise the two tie and `final20`, the
recipe every recorded experiment used, is taken.

### The runs (E2 repeated for reading)

| run | regime | GPU | epochs run | best epoch | s per step (regime) | GPU hours | val rest MRR@25 | tier-1 class-2 MRR@25 (max) | tier-1 gain over blind | tier-1 gain, linked | tier-2 MRR@25 (max) | tier-2 gain over blind | tier-2 gain, linked | np slice MRR@25 | spectrum-blind t1 | library-first t1 | enveda-180 in top-5 wrong, np |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2 | `all` | NVIDIA A100-SXM4-80GB | 20 | 20 | 0.180 (0.183) | 0.53 | 0.701 | 0.515 [0.499, 0.532] | +0.285 [+0.269, +0.300] | +0.363 [+0.337, +0.385] | 0.496 [0.482, 0.511] | +0.350 [+0.336, +0.365] | +0.325 [+0.309, +0.340] | 0.510 | 0.231 | 0.372 | 0.051 |
| final20 | `all` | NVIDIA A100-SXM4-80GB | 20 | 20 | 0.176 (0.179) | 0.51 | 0.702 | 0.507 [0.491, 0.523] | +0.277 [+0.261, +0.293] | +0.344 [+0.318, +0.366] | 0.492 [0.479, 0.507] | +0.349 [+0.335, +0.364] | +0.327 [+0.311, +0.342] | 0.478 | 0.230 | 0.372 | 0.050 |
| final30 | `all` | NVIDIA A100 80GB PCIe | 30 | 30 | 0.192 (0.194) | 0.82 | 0.715 | 0.520 [0.504, 0.535] | +0.285 [+0.269, +0.300] | +0.361 [+0.335, +0.384] | 0.511 [0.498, 0.526] | +0.363 [+0.350, +0.379] | +0.339 [+0.323, +0.355] | 0.513 | 0.235 | 0.372 | 0.052 |

| run | tier-1 `max` hit@1 / hit@25 | linked subset MRR | `mean` MRR@25 | `mean` gain | `max_tokens_unknown` MRR@25 | its gain | `max_drop_visible` MRR@25 | its gain over the stripped-window control | blind control on stripped windows | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 | 0.394 / 0.815 | 0.566 | 0.522 [0.505, 0.538] | +0.291 [+0.275, +0.306] | 0.515 | +0.284 [+0.268, +0.299] | 0.544 | +0.296 [+0.281, +0.311] | 0.247 | 0.478 / 0.530 |
| final20 | 0.383 / 0.815 | 0.555 | 0.516 [0.500, 0.533] | +0.286 [+0.270, +0.302] | 0.507 | +0.277 [+0.261, +0.293] | 0.536 | +0.289 [+0.274, +0.305] | 0.247 | 0.466 / 0.523 |
| final30 | 0.397 / 0.815 | 0.576 | 0.526 [0.510, 0.543] | +0.291 [+0.276, +0.307] | 0.520 | +0.285 [+0.269, +0.300] | 0.549 | +0.297 [+0.280, +0.312] | 0.253 | 0.484 / 0.534 |

| run | tier-2 `mean` MRR@25 | `mean` gain | `max_tokens_unknown` gain | `max_drop_visible` gain | spectrum-blind t2 | library-first t2 | enveda-180 in top-5 wrong (t2) | negative / positive mode | mass < 348 / >= 348 |
|---|---|---|---|---|---|---|---|---|---|
| E2 | 0.519 [0.505, 0.533] | +0.373 [+0.358, +0.388] | +0.348 [+0.335, +0.363] | +0.383 [+0.369, +0.397] | 0.146 | 0.366 | 0.054 | 0.441 / 0.483 | 0.435 / 0.555 |
| final20 | 0.517 [0.503, 0.533] | +0.374 [+0.360, +0.389] | +0.350 [+0.336, +0.365] | +0.381 [+0.367, +0.396] | 0.143 | 0.365 | 0.055 | 0.427 / 0.484 | 0.430 / 0.552 |
| final30 | 0.533 [0.520, 0.549] | +0.385 [+0.372, +0.400] | +0.365 [+0.351, +0.380] | +0.400 [+0.387, +0.416] | 0.148 | 0.365 | 0.052 | 0.450 / 0.504 | 0.452 / 0.568 |

The validation `rest` MRR@25 per epoch (`epochs[].val.groups.rest` in the records):

| run | epochs 1, 5, 10, 15 | 17 to 20 | 21 to 27 (before `final30`'s curriculum) | 28 to 30 |
|---|---|---|---|---|
| E2 (n 995) | 0.465, 0.614, 0.644, 0.670 | 0.692, 0.677, **0.691, 0.701** | | |
| final20 (n 997) | 0.473, 0.628, 0.663, 0.690 | 0.692, 0.690, **0.688, 0.702** | | |
| final30 (n 997) | 0.477, 0.628, 0.659, 0.688 | 0.698, 0.693, 0.687, 0.692 | 0.693, 0.722, 0.711, 0.703, 0.699, 0.714, 0.697 | **0.708, 0.704, 0.715** |

(bold: the curriculum epochs, among which `best.pt` is chosen.)

### The polarity split (`max`; positive-mode spectra alone against negative-mode spectra alone on the both-mode molecules)

| tier | run | positive alone | negative alone | all spectra | positive − negative | all − positive | all − negative |
|---|---|---|---|---|---|---|---|
| t1 (n 133) | E2 | 0.515 [0.449, 0.579] (0.368) | 0.403 [0.346, 0.465] (0.226) | 0.535 [0.467, 0.604] (0.383) | +0.112 [+0.042, +0.173] | +0.020 [-0.023, +0.061] | +0.132 [+0.081, +0.179] |
| t1 (n 133) | final20 | 0.520 [0.454, 0.587] (0.376) | 0.396 [0.335, 0.459] (0.233) | 0.499 [0.437, 0.565] (0.346) | +0.124 [+0.060, +0.186] | -0.021 [-0.058, +0.014] | +0.103 [+0.051, +0.155] |
| t1 (n 133) | final30 | 0.540 [0.470, 0.609] (0.406) | 0.429 [0.372, 0.497] (0.271) | 0.537 [0.476, 0.601] (0.383) | +0.112 [+0.033, +0.181] | -0.003 [-0.047, +0.042] | +0.108 [+0.051, +0.160] |
| t2 (n 1,458) | E2 | 0.514 [0.491, 0.535] (0.379) | 0.464 [0.443, 0.485] (0.331) | 0.523 [0.501, 0.544] (0.388) | +0.049 [+0.027, +0.070] | +0.009 [-0.001, +0.020] | +0.058 [+0.042, +0.074] |
| t2 (n 1,458) | final20 | 0.509 [0.488, 0.530] (0.375) | 0.462 [0.442, 0.482] (0.324) | 0.516 [0.495, 0.537] (0.379) | +0.047 [+0.027, +0.066] | +0.007 [-0.005, +0.018] | +0.054 [+0.039, +0.068] |
| t2 (n 1,458) | final30 | 0.524 [0.503, 0.545] (0.389) | 0.475 [0.454, 0.495] (0.334) | 0.534 [0.513, 0.554] (0.394) | +0.049 [+0.030, +0.068] | +0.009 [-0.002, +0.021] | +0.058 [+0.044, +0.072] |

`mean`: positive minus negative +0.094 [+0.034, +0.151] (`final20`) and +0.102 [+0.036, +0.166] (`final30`) on tier 1,
+0.050 [+0.031, +0.069] and +0.045 [+0.026, +0.063] on tier 2 (E2: +0.119 and +0.056).

### Run against run (`results/ranker/final_pairs.json`; first minus second, 95 % interval, share of resamples above zero)

`max` rows, as the earlier tables:

| pair (first minus second) | tier-1 MRR@25 (`max`) | tier-1 gain over blind | tier-1 gain, linked subset | tier-1 gain, np slice | tier-1 gain, gnps slice | tier-2 MRR@25 (`max`) | tier-2 gain over blind | tier-2 gain, linked |
|---|---|---|---|---|---|---|---|---|
| final30 − final20 | +0.013 [+0.006, +0.019] (1.00) | +0.008 [-0.000, +0.017] (0.97) | +0.017 [+0.004, +0.031] (0.99) | +0.029 [-0.003, +0.061] (0.96) | +0.005 [-0.004, +0.014] (0.86) | +0.019 [+0.013, +0.026] (1.00) | +0.014 [+0.007, +0.022] (1.00) | +0.012 [+0.003, +0.021] (0.99) |
| final20 − E2 | -0.008 [-0.016, -0.001] (0.02) | -0.008 [-0.018, +0.002] (0.06) | -0.019 [-0.034, -0.006] (0.00) | -0.042 [-0.072, -0.012] (0.00) | -0.004 [-0.014, +0.006] (0.22) | -0.004 [-0.012, +0.004] (0.17) | -0.001 [-0.010, +0.008] (0.39) | +0.002 [-0.007, +0.012] (0.66) |
| final30 − E2 | +0.005 [-0.004, +0.012] (0.88) | +0.000 [-0.010, +0.011] (0.53) | -0.002 [-0.019, +0.014] (0.42) | -0.013 [-0.049, +0.022] (0.24) | +0.001 [-0.010, +0.012] (0.56) | +0.015 [+0.007, +0.023] (1.00) | +0.013 [+0.003, +0.023] (1.00) | +0.014 [+0.004, +0.025] (1.00) |

`mean` rows (the submission's combine):

| pair (first minus second) | tier-1 MRR@25 (`mean`) | tier-1 gain over blind | tier-1 gain, linked subset | tier-1 gain, np slice | tier-2 MRR@25 (`mean`) | tier-2 gain over blind | tier-2 gain, linked |
|---|---|---|---|---|---|---|---|
| final30 − final20 | +0.010 [+0.003, +0.016] (1.00) | +0.005 [-0.003, +0.014] (0.89) | +0.017 [+0.004, +0.030] (0.99) | +0.025 [-0.000, +0.052] (0.97) | +0.016 [+0.010, +0.023] (1.00) | +0.011 [+0.003, +0.019] (0.99) | +0.012 [+0.004, +0.021] (0.99) |
| final20 − E2 | -0.006 [-0.013, +0.002] (0.06) | -0.005 [-0.015, +0.005] (0.14) | -0.018 [-0.031, -0.004] (0.00) | -0.024 [-0.052, +0.007] (0.06) | -0.001 [-0.008, +0.006] (0.35) | +0.001 [-0.006, +0.009] (0.62) | +0.002 [-0.007, +0.011] (0.67) |
| final30 − E2 | +0.004 [-0.003, +0.012] (0.87) | +0.000 [-0.010, +0.010] (0.52) | -0.001 [-0.016, +0.014] (0.47) | +0.001 [-0.032, +0.037] (0.54) | +0.015 [+0.008, +0.023] (1.00) | +0.013 [+0.003, +0.022] (0.99) | +0.014 [+0.004, +0.025] (1.00) |

The polarity split paired (`max`, `final30` − `final20`): tier 2 positive alone +0.015 [+0.005, +0.024], negative alone
+0.013 [+0.004, +0.023], all spectra +0.018 [+0.008, +0.028], the gap unchanged (+0.002 [−0.013, +0.015]); tier 1
+0.020 [−0.013, +0.048], +0.033 [+0.001, +0.067], +0.038 [−0.002, +0.081], gap −0.013 [−0.054, +0.026].

### The decision: `final30`

The rule's three conditions hold: (a) the tier-2 gain over blind is +0.014 [+0.007, +0.022] above `final20`'s (`mean`:
+0.011 [+0.003, +0.019]), more than three times the spread and every resample positive; (b) the tier-1 gain is +0.008
[−0.000, +0.017] above, not below; (c) validation `rest` 0.715 against 0.702, +0.013. So the runs do not tie and
`final30` is taken. Read against E2 (which includes the table change), `final30` equals it on tier 1 (gain +0.000
[−0.010, +0.011], linked −0.002, np −0.013, all within the spread) and is above it on tier 2 (MRR@25 +0.015 [+0.007,
+0.023], gain +0.013 [+0.003, +0.023], linked +0.014), with `mean` the same; it is the best checkpoint recorded on every
reading except tier 1's np slice, where the three runs are within its 0.056 spread.

### What the runs say

- **The ten extra epochs pay on tier 2 and on validation, and do not cost tier 1.** `final30` − `final20`: tier-2 MRR@25
  +0.019 [+0.013, +0.026] and gain +0.014; tier-1 MRR@25 +0.013 [+0.006, +0.019], gain +0.008 [−0.000, +0.017], linked
  +0.017 [+0.004, +0.031], np +0.029 [−0.003, +0.061] (within its spread), gnps +0.005. The blind controls rise a little
  with the longer run (tier 1 0.230 to 0.235, tier 2 0.143 to 0.148), which is why the gains rise less than the MRRs; the
  enveda-180 share of the np slice's top-5 wrong guesses stays at 0.050 to 0.052 (the window's share is about 0.09), and
  the tokens-unknown rows are within 0.001 of the model rows on tier 1 (0.520 against 0.520) and their tier-2 gain
  (+0.365) is at the model's (+0.363): the diagnostics pass for both runs.
- **The gain is more the epochs than the curriculum, as E2's caveat suspected.** `final30`'s validation `rest` was
  already 0.722 at epoch 22 and moved between 0.697 and 0.722 over epochs 22 to 27 without hard negatives; its three
  curriculum epochs read 0.708, 0.704, 0.715, so on validation the curriculum added nothing measurable at that point,
  while in `final20` (as in E2) it took the plateau of about 0.69 to 0.702. The benchmark cannot separate the two, since
  only `best.pt` (epoch 30) and `last.pt` are kept; the curriculum stays in the recipe because E2's question-4 reading
  (+0.036 tier 1, +0.029 tier 2 over E0c) is still the only controlled measurement of it. Without its deferral to the
  curriculum, early stopping (patience 3 on `rest`) would have ended `final30` at epoch 12; its log records the
  deferral at epochs 12, 20, 21 and 25 to 27. `final20` never reached the patience.
- **The table change is invisible on tier 2 and within the spread on tier 1.** `final20` − E2, the same recipe and seed
  on the new table: tier-2 gain −0.001 [−0.010, +0.008] and MRR@25 −0.004; validation `rest` 0.702 against 0.701 (on 997
  against 995 molecules). On tier 1 the gain is −0.008 [−0.018, +0.002] (spread 0.011) and the np slice −0.042 (spread
  0.056); the linked subset's −0.019 [−0.034, −0.006] and the absolute `max` MRR's −0.008 [−0.016, −0.001] are larger
  than E0c's seed pair moved them (−0.008 and −0.001). Changing the molecule list by 151 entries reshuffles every epoch's
  draw, so `final20` is E2 with another data order, which the fine-tuned regime is sensitive to at this level (its
  reproducibility is about 0.003 at the same seed and order, "What the three runs say" above); the added spectra of
  benchmark molecules stay out of training with every other spectrum of those molecules, and 2 of the 3,000 validation
  molecules changed. Read as run-to-run variation, not as a cost of the
  sources, whose molecules are 0.05 % of the table.
- **`mean` beats `max` again** on both tiers for both runs (`final30`: tier 1 0.526 against 0.520, tier 2 0.533 against
  0.511), and the pairs read on `mean` give the same decision.
- **The polarity gap is unchanged.** Positive alone minus negative alone on tier 2 is +0.049 [+0.030, +0.068] for
  `final30`, +0.047 for `final20`, +0.049 for E2; the longer run lifts both sides by the same 0.013 to 0.015. Tier-2
  negative-only molecules read 0.450 against positive-only 0.504 (E2 0.441 / 0.483).

### Timing, cost and what happened on Modal

- `final20`: an A100-SXM4-80GB, 0.176 s per step over the run (0.179 after the frozen epoch, 0.21 in the two curriculum
  epochs), data stage 31.8 s (the 151 new molecules fingerprinted into the volume's cache), 1,837.7 s, 0.51 GPU hours.
  `final30`: an A100 80GB PCIe (the slower card, as for E3), 0.192 s per step (0.194; 0.225 in the curriculum epochs),
  2,966.9 s, 0.82 GPU hours. 1.33 A100 hours for the pair, as the plan estimated (0.5 and 0.8). Both ran once, to
  completion, launched together at 11:21 EDT on 29 October; no cancellation, no out-of-memory error, no restart, no code
  change, no override beyond the plan's.
- The upload of the new `combined.parquet` to the volume (the plan's step 1.3) failed five times on 28 October on this
  laptop's connection (DNS failures to Modal's storage host at 19:56 and 21:34, then a DNS failure and two timeouts
  between 22:23 and 22:33, the last three in one retry loop) and succeeded on 29 October at 11:17 to 11:20; the failures
  left the volume's old file in place (its size and date checked after them), and the runs were launched only after the volume's file matched the local one
  byte count for byte count (1,396,257,597) and `library_keys.parquet` had been removed, which both runs rebuilt from the
  new table (274,785 molecules, 180,650 enveda-180-only).
- Scoring on this laptop's CPU: `final20` 124 s (tier 1) and 315 s (tier 2), `final30` 119 s and 302 s; the first call
  rebuilt `build/ranker/library_keys.parquet` and the two `visible_library` caches from the new table (deleted as the plan
  asks).
- The packaging embeddings: `ranker/embed.py --checkpoint build/ranker/checkpoints/final/best.pt` embedded 1,140,408 of
  the 1,140,414 tier-A rows (the 6 without a fingerprint are skipped, as in scoring; the laptop's fingerprint cache grew
  by 776,143 pool molecules first) into `build/ranker/pool_A_embeddings.npy` (2,336 MB of float16, 1,024 per row) and
  `pool_A_embeddings_keys.parquet`, in 32 s on the CPU. The key file's structure-encoder digest (`b438d063…`) is
  accepted by `PoolEmbeddings.read`, which `score.py --pool-embeddings` calls, for the final checkpoint and refused for
  `final20`'s and E2's (checked by calling the reader, not by rescoring).

### Choices made, and deviations

1. **The decision rule was written before scoring** (above): the plan names the readings (validation `rest`, the tier-1
   and tier-2 gains over blind, the spread) and the tie-breaker, not how they combine; tier 2 carries the requirement
   because its spread is the tightest measured (0.004) and its 3,172 COCONUT molecules are the closest large proxy for
   the test's class-2 chemistry, with tier 1 as a must-not-lose condition.
2. **Only `best.pt` of each run was downloaded** (about 425 MB each); `last.pt` stays on the volume (for `final30` it is
   the same epoch as `best.pt`).
3. **The two records are new files** written by the scoring as for every earlier run (`results/ranker/final20.json`,
   `final30.json`); no earlier record or score file was touched by this step.
4. **`--polarity-draws` was not run**: the plan asks for `--split-polarity`; the count-controlled split is a measurement
   of the gap's cause, which these runs leave where it was.

## final30B: tier-B hard negatives (1 November 2026)

`docs/rankers/ranker_tierb_negatives.md`: `final30`'s recipe with one change, the source of the curriculum's hard negatives.
Half of each positive's K = 16 come from the tier-B rows (the rest of PubChem) of its 5 ppm window, the other half from
the tier-A draw as before (`negative_pool_tiers: "AB"`, `negative_tier_b_share: 0.5`; `ranker/README.md`, "How it
runs"). Validation still ranks tier-A windows, so the validation curve compares with every earlier run.

```
modal run ranker/modal_app.py --preset E2 --smoke --overrides '{"run_name": "final30B_smoke", "negative_pool_tiers": "AB", "negative_tier_b_share": 0.5}'
modal run --detach ranker/modal_app.py --preset E2 --overrides '{"epochs": 30, "run_name": "final30B", "negative_pool_tiers": "AB", "negative_tier_b_share": 0.5}'
```

**The rule** (the spec, section 4, written before the run). The reading of its two loose words was fixed here before
the run finished and before any of its numbers was seen; every difference is `final30B` − `final30`, paired on the
same molecules, on the `mean` rows (the submission's combine):

1. *Tier-A readings, must not lose.* Fixed reading: the paired point estimates of the tier-1 class-2 MRR@25 and of its
   gain over blind must not be below −0.011, and the tier-2 ones not below −0.004 (the spreads measured on seeds). A
   higher value passes; the intervals are reported, not required.
2. *AB readings* (5 ppm windows over tiers A and B, the ranker alone). On the 1,278 would-be-A tier-1 molecules, the
   gain must exceed +0.03 with its 95 % interval excluding zero. On the 346 would-be-B molecules the reading must "not
   fall". Fixed reading: the point estimate must not be below −0.011, tier 1's spread, as in item 1.
3. *Adopt `final30B`* if items 1 and 2 hold; otherwise keep `final30` and name the failed condition. "Positive but
   small", which allows one follow-up run at a share of 0.75, reads as: item 1 holds and the would-be-A gain has an
   interval excluding zero but a point estimate of +0.03 or less.

**Decision: keep `final30`.** Item 1 holds, at the edge, and item 2 fails on the would-be-A molecules: +0.017 [+0.009,
+0.026] against the +0.03 required. The result is "positive but small" by the reading above, so the one allowed
follow-up, a tier-B share of 0.75, was run ("The follow-up" below). It failed both items, so `final30` stays the final
checkpoint, `pool_A_embeddings.npy` is unchanged, and the merge keeps its flat tier-B factor.

Where the numbers are: the run record `results/ranker/final30B.json` (training, the `negatives` summary, the `tier_b`
entry of each curriculum epoch, and the `benchmark` section written by the scoring); the score files
`results/benchmark/ranker_final30B_*@poolA_t{1,2}_class2.scores.json` and the polarity JSONs beside them; the paired
tier-A differences in `results/ranker/final30B_pairs.json` (`ranker/compare_runs.py final30B:final30`); the AB readings
in `results/merge/tierb/experiments_final30B.json` and `features_counts_final30B.json` (`benchmark/merge_features_ab.py
--checkpoint build/ranker/checkpoints/final30B/best.pt --pool-embeddings build/ranker/pool_A_embeddings_final30B --tag
final30B --ppm 10`, then `benchmark/merge_tierb.py --tag final30B`, which prints the tables below with `--tables`).
`build/ranker/checkpoints/final30B/best.pt` and `checkpoints/final30B/best.pt` on the volume hold the checkpoint.

### The run

| run | GPU | epochs run | best epoch | s per step (after the frozen epoch) | s per curriculum step | GPU hours | val `rest` MRR@25 at the best epoch |
|---|---|---|---|---|---|---|---|
| final30 | NVIDIA A100 80GB PCIe | 30 | 30 | 0.192 (0.194) | 0.225 | 0.82 | 0.715 |
| final30B | NVIDIA A100-SXM4-40GB | 30 | 30 | 0.199 (0.201) | 0.305 | 0.87 | 0.709 |

The validation `rest` MRR@25 per epoch (997 molecules):

| run | epochs 1 to 5 | 22 to 27 | 28 to 30 (the curriculum) |
|---|---|---|---|
| final30 | 0.477, 0.561, 0.574, 0.596, 0.628 | 0.722, 0.711, 0.703, 0.699, 0.714, 0.697 | **0.708, 0.704, 0.715** |
| final30B | 0.477, 0.560, 0.574, 0.595, 0.628 | 0.721, 0.711, 0.697, 0.701, 0.713, 0.698 | **0.706, 0.702, 0.709** |

Epochs 1 to 27 run the same code, seed and data order in both runs (the tier-B draw only starts with the curriculum),
so their differences are the run-to-run noise of the GPU: −0.0058 to +0.0044 per epoch (epoch 1 identical). The
three curriculum epochs read −0.0019, −0.0025 and −0.0059, at the edge of that band.

The negatives (`negatives` in the record; the three curriculum epochs, 1,464 steps of 124,760 positives each):

| reading | value |
|---|---|
| tier-B rows held | 91,863,037 (0 with a benchmark key, 0 with a library key) |
| tier-B rows in a training window, median / p90 | 5,637 / 13,447 |
| training windows without a tier-B row | 1,875 of 265,979 (their 8 go back to tier A) |
| tier-B negatives drawn, per curriculum epoch | 982,368, 0.492 of the K (the target 0.5 less the windows without one) |
| windows with tier-B rows but fewer than 8 drawn | 129 per epoch |
| rows excluded (benchmark or batch keys) | 0 |
| unique negatives per step, tier B / tier A | 2,000 / 1,592 (`final30`: 2,742 tier A) |
| fingerprints computed on the fly / cache hit rate / parse failures | 2,751,527 / 0.060 / 534 (left out) |
| fingerprint seconds / draw seconds, the whole curriculum | 93.7 / 31.5 |
| seconds per curriculum step | 0.312, 0.301, 0.302 (path: on the fly; the 1.5 s limit was never near) |

### The tier-A readings (the spec's item 1)

`mean` (the submission's combine) and `max`, class 2, tier-A windows, `--drop-visible-library --split-polarity`:

| run | t1 `mean` MRR@25 | its gain over blind | t1 `max` | its gain | t2 `mean` | its gain | t2 `max` | its gain | blind t1 / t2 | t1 linked (`mean`) | t1 np (`mean`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| final30 | 0.526 [0.510, 0.543] | +0.291 [+0.276, +0.307] | 0.520 | +0.285 | 0.533 [0.520, 0.549] | +0.385 [+0.372, +0.400] | 0.511 | +0.363 | 0.235 / 0.148 | 0.589 | 0.516 |
| final30B | 0.516 [0.500, 0.533] | +0.283 [+0.267, +0.298] | 0.510 | +0.277 | 0.534 [0.520, 0.549] | +0.381 [+0.368, +0.396] | 0.515 | +0.362 | 0.233 / 0.153 | 0.581 | 0.508 |

Paired, `final30B` − `final30` (`results/ranker/final30B_pairs.json`; 95 % interval, share of resamples above zero):

| combine | t1 MRR@25 | t1 gain over blind | t1 linked | t1 gnps | t1 np | t2 MRR@25 | t2 gain over blind |
|---|---|---|---|---|---|---|---|
| `mean` | −0.011 [−0.016, −0.006] (0.00) | −0.009 [−0.017, −0.001] (0.01) | −0.008 [−0.016, +0.000] | −0.011 [−0.016, −0.006] | −0.008 [−0.027, +0.012] | +0.001 [−0.004, +0.005] (0.62) | −0.004 [−0.010, +0.002] (0.13) |
| `max` | −0.010 [−0.016, −0.005] (0.00) | −0.008 [−0.016, +0.000] (0.03) | −0.006 [−0.015, +0.002] | −0.012 [−0.018, −0.007] | +0.004 [−0.018, +0.027] | +0.004 [−0.002, +0.009] (0.90) | −0.001 [−0.008, +0.006] (0.39) |

Item 1, against the fixed bounds: tier-1 MRR −0.0107 (bound −0.011) and gain −0.0088 (−0.011); tier-2 MRR +0.0007
(−0.004) and gain −0.0038 (−0.004). It holds on all four, two of them by less than 0.001, and the tier-1 losses are
real (their intervals exclude zero), concentrated on the gnps slice (the drug-like class-3 proxy). The diagnostics
pass: tokens-unknown rows within 0.001 of the model rows on tier 1 (0.511 against 0.510, `max`), the enveda-180 share of
the np slice's top-5 wrong guesses 0.052 (`final30` 0.050). The polarity gap is unchanged within its interval (tier 2
`mean` +0.051 against +0.045, change +0.006 [−0.003, +0.017]).

### The AB readings (the spec's item 2; T1 and T6 of `results/merge/tierb/README.md` for the new checkpoint)

The ranker alone on 5 ppm windows (`mean`), paired on the same molecules; `final30`'s columns are the committed
`experiments.json` values, recomputed in the same run and checked equal:

| tier, group | n | `final30` A | `final30B` A | A: B − 30 | `final30` AB | `final30B` AB | AB: B − 30 | `final30B` AB − A |
|---|---|---|---|---|---|---|---|---|
| t1 would-be A | 1,278 | 0.587 | 0.580 | −0.008 [−0.016, +0.000] | 0.218 | 0.235 | **+0.017 [+0.009, +0.026]** | −0.345 [−0.365, −0.327] |
| t1 would-be B | 346 | 0.000 | 0.000 | | 0.281 | 0.310 | **+0.030 [+0.012, +0.048]** | +0.310 |
| t1 all | 2,634 | 0.436 | 0.428 | −0.008 [−0.013, −0.004] | 0.233 | 0.247 | +0.014 [+0.008, +0.019] | −0.181 |
| t1 np | 245 | 0.516 | 0.508 | −0.008 [−0.027, +0.012] | 0.270 | 0.291 | +0.020 [+0.001, +0.038] | −0.218 |
| t2 all | 3,172 | 0.533 | 0.534 | +0.001 [−0.004, +0.005] | 0.297 | 0.317 | +0.019 [+0.014, +0.024] | −0.218 |

The `max` and S1-weighted combinations agree (would-be A on AB +0.019 and +0.021, would-be B +0.027 and +0.026, tier 2
+0.027 and +0.018). hit@1 / hit@25 on AB windows: would-be A 0.118 / 0.575 to 0.126 / 0.628, would-be B 0.168 / 0.616 to
0.197 / 0.639, tier 2 0.185 / 0.664 to 0.202 / 0.687.

T6, the confidence across pools (`mean`):

| reading | `final30` | `final30B` |
|---|---|---|
| top candidate from tier B, t1 would-be A AB / t2 AB / t1 would-be B AB | 0.750 / 0.558 / 0.925 | 0.707 / 0.517 / 0.933 |
| median margin best − second, t2 A / AB | 0.021 / 0.010 | 0.020 / 0.011 |
| median top score, t2 A / AB | 0.578 / 0.595 | 0.588 / 0.603 |

hit@1 per decile of the top score, tier 2 (each ranker's decile edges from its own A windows; the full table, with
hit@25 and the would-be-A molecules, is printed by `merge_tierb.py --tag final30B --tables`):

| decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| `final30` A | 0.233 | 0.462 | 0.459 | 0.427 | 0.420 | 0.395 | 0.405 | 0.405 | 0.424 | 0.465 |
| `final30` AB | 0.064 | 0.090 | 0.169 | 0.162 | 0.178 | 0.207 | 0.185 | 0.234 | 0.216 | 0.215 |
| `final30B` A | 0.287 | 0.481 | 0.478 | 0.443 | 0.424 | 0.389 | 0.420 | 0.366 | 0.398 | 0.465 |
| `final30B` AB | 0.033 | 0.131 | 0.135 | 0.226 | 0.206 | 0.193 | 0.246 | 0.213 | 0.238 | 0.256 |

On the would-be-A tier-1 molecules, AB hit@1 per decile goes from 0.000–0.169 to 0.028–0.179.

### What the run says

- **Tier-B negatives move the AB readings the right way, and by little.** Every AB reading rises with an interval
  excluding zero: would-be A +0.017, would-be B +0.030, tier 2 +0.019, np +0.020. The crowding cost on the would-be-A
  molecules falls from −0.370 to −0.345, so 7 % of it is recovered. hit@25 rises more than hit@1 (would-be A
  +0.053 against +0.008): the answer moves into the first 25 more often but rarely to the top.
- **The score still does not keep its meaning across pools.** The top candidate of a would-be-A AB window is a tier-B
  structure in 0.707 of windows (0.750), the AB margin is still half the A margin, and AB hit@1 per decile stays at
  about half the A value. Eight tier-B structures per positive over the last three epochs (2,751,527 distinct ones in
  all, from windows holding a median of 5,637 tier-B rows) do not reshape a space trained 27 epochs without them.
- **The cost lands on tier 1's drug-like molecules.** The tier-A draw fell from 16 to 8 per positive (unique tier-A
  negatives per step 2,742 to 1,592). Tier 1 lost −0.011 (gnps −0.011, np −0.008 within its spread). Tier 2, the
  COCONUT natural products, is even (+0.001). Validation `rest` fell by 0.006 at the best epoch, at the edge of the
  GPU noise band.

### Choices made, and deviations

1. **Run from the laptop, not a cloud session.** Every artefact of `docs/workflows/cloud_bootstrap.md` was already on this
   laptop, so its fetch steps were skipped. The work ran in a git worktree on the branch `ranker-tierb-negatives`, with
   `build/`, `.venv` and the raw files under `data/` symlinked from the main checkout. The verification gate was still
   run before any new number. `ranker/score.py --checkpoint build/ranker/checkpoints/final/best.pt --pool-tiers A
   --pool-embeddings build/ranker/pool_A_embeddings` gave `mean` 0.526 (tier 1) and 0.533 (tier 2), equal to
   `final30.json`. `benchmark/baselines.py --methods merge_prior ... --pool-tiers AB` reproduced
   `merge_prior@poolAB_t1_class2.scores.json` byte for byte except its path field (0.597). The gate's outputs were not
   committed.
2. **The sampler holds the tier-B rows only.** The spec describes rejection sampling on the tier column over the whole
   pool. Filtering to tier B once at load gives the same distribution with no rejection loop. The keys and SMILES are
   combined into one Arrow chunk each, because a `take` on the 89 row-group chunks was too slow to run every step.
3. **The exclusions are kept although they never fire.** The record counts no tier-B row with a benchmark key or a
   library key (`data.tier_b`), and no row was excluded in the run. When an excluded row is drawn, the whole window
   is ordered at random and the first rows that pass are kept. This keeps the draw uniform over the rows that pass.
4. **A SMILES RDKit cannot parse is dropped, not replaced** (534 of 2.75 M draws). Its slot is not handed back to
   tier A.
5. **`negatives_used` counts both tiers' unique rows** with tier B on (with it off it is unchanged). The per-epoch
   `tier_b` entry and the `negatives` summary exist only with tier B on, so every earlier record's layout stands.
6. **A third config field**, `negative_tier_b_processes` (12, the spec's worker count), recorded with the other two.
7. **The AB build ran at 10 ppm, not 5.** `final30`'s committed tables come from the 10 ppm build. Running
   `final30` through the tagged path reproduced every T1 and T6 value exactly at 10 ppm. At 5 ppm one tier-2 S1 tie
   (four candidates sharing a structure vector) reorders under float32 rounding (−0.0001). The S1 adduct weights stay
   the first round's fit.
8. **`final30B`'s tier-A embeddings are in `build/ranker/pool_A_embeddings_final30B`, not the default file.** The
   default file is `final30`'s, which stays in use; spec item 4's recomputation applies only on adoption.
9. **The GPU differs:** an A100-SXM4-40GB for `final30B`, an A100 80GB PCIe for `final30`, so their seconds per step
   compare only roughly.
10. **The commits carry `Co-Authored-By: Claude Opus 5.5`**, the model that did the work, instead of the prompt's
    Fable 5.1 line.
11. **Paths in the new score files and records point into the worktree**
    (`.claude/worktrees/ranker-tierb-negatives/build/...`), where the scoring ran.
12. **From the first curriculum step the two runs see different batches, not only different negatives.** The tier-B
    draw uses the run's generator, as the spec asks ("seeded by the run's generator"), so it shifts every later draw
    of that generator (the epoch order and the condition dropout of epochs 28 to 30). The paired comparison
    therefore carries some data-order noise in its last three epochs, of the kind the seed spreads measure.
13. **Exclusion is by pool key, so a tautomer of a positive can be drawn as its negative.** The scorer accepts
    tautomer-canonical keys, while PubChem rows carry their own InChIKey first block. The tier-A draw has the same
    rule, and the spec asks for keys. The tier-B evaluation counts such a second accepted row in about 1 of 1,278
    tier-1 windows and 2 of 3,172 tier-2 windows; at 8 draws from a median 5,637 rows the effect is negligible.
14. **Reviewed before the follow-up's results came in.** An independent review of the sampler and the tagged AB
    path re-checked the draw's window, tier and uniformity (chi-square over 20,000 seeds), the tier-A remainder, the
    default path against the parent commit (row for row, and the generator's end state), the fingerprints, and the
    pairing of molecules against `final30`. It found nothing that changes a number.

### The follow-up: `final30B75`, a tier-B share of 0.75

The spec allows one follow-up when the result is positive but small: the same run with `negative_tier_b_share: 0.75`,
so 12 of the K = 16 come from tier B and 4 from tier A (2 library, 2 other):

```
modal run --detach ranker/modal_app.py --preset E2 --overrides '{"epochs": 30, "run_name": "final30B75", "negative_pool_tiers": "AB", "negative_tier_b_share": 0.75}'
```

It is read by the same rule with the same fixed reading, paired against `final30` (not against `final30B`), and
`final30B75` is adopted only if items 1 and 2 hold for it. This was fixed when the run was launched, before any of its
numbers was seen. Whatever it reads, no further run follows without the user.

**Decision: not adopted; `final30` stays.** Both items fail: tier-1 MRR@25 −0.016 and tier-2 gain over blind −0.012
break item 1's bounds, and the would-be-A AB gain of +0.024 is short of +0.03. Files:
`results/ranker/final30B75.json`, `final30B75_pairs.json`, `results/benchmark/ranker_final30B75_*`,
`results/merge/tierb/experiments_final30B75.json` and `features_counts_final30B75.json`; the checkpoint is
`build/ranker/checkpoints/final30B75/best.pt` and `checkpoints/final30B75/best.pt` on the volume.

The run: an A100-SXM4-40GB, 30 epochs, best epoch 30, 0.198 s per step (0.201 after the frozen epoch), 0.305 s per
curriculum step, 0.86 GPU hours. Validation `rest` in the curriculum epochs was 0.700, 0.701 and 0.708 (`final30`:
0.708, 0.704, 0.715). It drew 1,473,262 tier-B negatives per curriculum epoch, 0.738 of the K (the same 1,875 windows
without a tier-B row). Unique negatives per step were 2,990 tier B and 887 tier A. It computed 4,024,049 fingerprints
in 114.6 s (hit rate 0.081, 800 parse failures).

The rule's readings for both shares, `mean`, paired against `final30`:

| reading | bound | `final30B` (share 0.5) | `final30B75` (share 0.75) |
|---|---|---|---|
| t1 class-2 MRR@25, tier-A windows | ≥ −0.011 | −0.011 [−0.016, −0.006] | **−0.016 [−0.022, −0.010]** |
| t1 gain over blind | ≥ −0.011 | −0.009 [−0.017, −0.001] | −0.003 [−0.012, +0.006] |
| t2 MRR@25 | ≥ −0.004 | +0.001 [−0.004, +0.005] | −0.003 [−0.008, +0.003] |
| t2 gain over blind | ≥ −0.004 | −0.004 [−0.010, +0.002] | **−0.012 [−0.020, −0.005]** |
| AB, t1 would-be A (1,278) | > +0.03, interval > 0 | **+0.017 [+0.009, +0.026]** | **+0.024 [+0.015, +0.033]** |
| AB, t1 would-be B (346) | ≥ −0.011 | +0.030 [+0.012, +0.048] | +0.023 [+0.004, +0.042] |
| AB, t2 all (3,172), not in the rule | | +0.019 [+0.014, +0.024] | +0.025 [+0.019, +0.031] |

(bold: the readings that break their bound.) The levels, `final30` / `final30B` / `final30B75`:
- Tier-A windows, `mean`: tier 1 0.526 / 0.516 / 0.511, tier 2 0.533 / 0.534 / 0.531.
- Spectrum-blind controls: tier 1 0.235 / 0.233 / 0.222, tier 2 0.148 / 0.153 / 0.158.
- AB windows, would-be A: 0.218 / 0.235 / 0.241. The crowding cost (AB − A) is −0.370 / −0.345 / −0.331.
- AB windows, would-be B: 0.281 / 0.310 / 0.303.
- AB windows, tier 2: 0.297 / 0.317 / 0.322.
- Top AB candidate from tier B: would-be A 0.750 / 0.707 / 0.706, tier 2 0.558 / 0.517 / 0.513.
- Tier-2 AB hit@1 per decile of the top score: 0.064–0.234 / 0.033–0.256 / 0.034–0.252.

The `max` combination reads would-be A on AB at +0.029 [+0.021, +0.039] for 0.75 (+0.019 for 0.5); the rule reads
`mean`.

### What the two runs say together

- **More tier-B negatives buy a little more on AB windows and cost more on tier A.** From 8 to 12 tier-B structures
  per positive, the would-be-A AB reading gains another +0.007 and tier 2's another +0.006. Tier-1 MRR@25 drops from
  −0.011 to −0.016, and the tier-2 gain over blind from −0.004 to −0.012. The tier-A draw falls to 4 per positive (887
  unique per step against `final30`'s 2,742).
- **The two tiers' blind controls move apart as the share rises.** Tier 1's falls (0.235, 0.233, 0.222) and tier 2's
  rises (0.148, 0.153, 0.158). So tier 1's gain over blind holds while its MRR falls, and tier 2's MRR holds while its
  gain falls. Pushing structures away from tier-B PubChem compounds shifts the structure prior: less drug-like (tier
  1's gnps windows), more natural-product-like (tier 2's COCONUT windows).
- **Neither share comes near the crowding cost.** It recovers 7 % and 11 % of it. The top candidate of a would-be-A
  AB window is still a tier-B structure in about 70 % of windows, and the score still means less in an AB window than
  in an A window. Replacing half or three quarters of the tier-A negatives in the last three epochs is too weak a
  change. What the rule leaves open, and what needs the user: tier-B negatives added on top of the 16 tier-A ones
  rather than in their place (the tier-A cost looks like the halving of the tier-A draw), or over more than the final
  10 % of steps.

### Under the merge's tier prior (read after the decision, at the user's question)

The rule reads plain A+B windows, which the submission does not use. The merge admits tier B behind a flat factor: the
tier-B candidates' scores are multiplied by g = 0.6 before the sort. The question that decides the submission is
whether a retrained ranker does better there. `benchmark/tierb_prior_checkpoints.py` reads T4's tier-prior variant
for the three checkpoints on the same windows (the ranker alone, `mean`, 5 ppm), paired against `final30` at the same
g, into `results/merge/tierb/prior_checkpoints.json` (`--tables` prints the full grid, g from 0.5 to 1).

| reading at g = 0.6 (the merge's factor) | `final30` | `final30B` − `final30` | `final30B75` − `final30` |
|---|---|---|---|
| t1 would-be A | 0.586 | −0.007 [−0.015, +0.001] | −0.014 [−0.024, −0.005] |
| t1 would-be B | 0.149 | +0.004 [−0.005, +0.013] | +0.001 [−0.008, +0.010] |
| t1 all | 0.451 | −0.006 [−0.011, −0.001] | −0.011 [−0.017, −0.005] |
| t2 all | 0.532 | +0.001 [−0.003, +0.005] | −0.003 [−0.008, +0.003] |

On tier 1, class 2 at a tier-B share s of the test reads (1 − s) MRR(would-be A) + s MRR(would-be B). At g = 0.6,
`final30B` − `final30` is −0.007 at s = 0, −0.004 at 0.25, −0.002 at 0.5, +0.001 at 0.75 and +0.004 at 1. With g
re-chosen per share for each checkpoint (the best of tier A and every g), `final30B` is still behind or level up to
s = 0.25 (0.536 against 0.542 at 0.1, 0.478 against 0.479 at 0.25). It leads from s = 0.5, at g = 0.8 against
`final30`'s 0.7: 0.393 against 0.382 at s = 0.5, and 0.321 against 0.303 at 0.75. The retrained ranker tolerates more
tier B (at g = 0.9 it reads +0.026 on would-be A and +0.027 on would-be B), so it would pay only if most of the
test's class 2 were tier B and the factor were raised. The merge's g = 0.6 was chosen for a small share (the
tier-B evaluation's best g is 0.6 at s = 0.1 and 0.7 at 0.25). At the deployed factor the decision stands. These are
the ranker alone; a checkpoint inside the re-ranker would need its feature tables rebuilt and its trees refit.

## Deviations from the handoff, and notes

1. **GPU served.** Every run asked for Modal's `A100` (the app's default; `RANKER_GPU` was never set). Modal served
   40 GB cards (`A100-SXM4-40GB`) to the smoke and timing runs and 80 GB cards to E0, E0c (`A100-SXM4-80GB`) and E0b
   (`A100 80GB PCIe`); the records carry the name and the table reports it. Nothing was requested beyond one `A100`.
2. **`--detach` on the smoke run as well**, so that a laptop sleep could not kill it; the handoff's command had no
   `--detach` for the smoke run. The local client stayed attached throughout and its log was captured.
3. **The GPU smoke record is a new file**, `results/ranker/E0_smoke_gpu.json`, so that the laptop's `E0_smoke.json`
   (which carries the smoke scoring's `benchmark` section) is not overwritten.
4. **`results/ranker/regime_pairs.json` is an addition**: the run-against-run paired differences above, computed from the
   committed scoring code's `paired_difference` on the per-molecule tables; the handoff's decision rule does not use
   them, and they did not change the decision.
5. **Early stopping.** E0c stopped at epoch 14 (best 11; patience 3 on the `rest` group). E0 ran all 20 epochs; its log
   prints "early stop" after epoch 20 because the patience count reached 3 on the last epoch (best 17), no epoch was
   skipped. E0b's best epoch is its last (20): the 20-epoch budget may have cut it short. None of the three stopped before
   epoch 5. E1 repeats E0's course (20 epochs, best 17).
6. **No out-of-memory error, no code change, no restart.** Every run ran once, to completion, with the presets as committed;
   the only overrides were the handoff's (`epochs` and `run_name` for the timing run, `regime` for E1).
7. **The Modal cost** is not shown by the CLI and was not read from the dashboard; the GPU hours column is the training
   function's elapsed time from each record: E0 0.37 h, E0b 0.45 h, E0c 0.36 h, E1 0.38 h, plus 0.02 h for the smoke run and
   0.03 h for the timing run, 1.61 A100 hours in all.
8. The volume `mass-spec-ranker-data` was created and holds `combined.parquet`, `pool.parquet`, `ssl_model.ckpt`, the
   caches the runs built (`library_keys.parquet`, `pool_A.parquet`, `fingerprints/`), `checkpoints/<run>/` (`best.pt` and
   `last.pt`) and `results/<run>.json`. Only `best.pt` was downloaded for each run (about 425 MB each; 1.7 GB for the four). Nothing else was
   created on Modal; no benchmark tables were uploaded (all scoring ran on the laptop).
