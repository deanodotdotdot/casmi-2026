# c3-simfeat: GLACIER simulated-spectrum features for the class-3 channel

Assignment `c3-simfeat` (6 November 2026), base `c0e712d`, CPU only. The rule was committed before any arm was fitted or
read ([PREREGISTRATION.md](PREREGISTRATION.md), commit `343739d`); the reproduction check passed before the read
(`4695054`); the single read is `ff4b04c`. Records: [readings.json](readings.json) (every reading below unless named
otherwise), [per_molecule.parquet](per_molecule.parquet) (one row per molecule, condition and model),
[check.json](check.json), [fit.json](fit.json), [jobs.json](jobs.json) (the jobs' build records). Code:
`rankers/class3_simfeat/`, tests `tests/test_class3_simfeat.py`.

## In short

- **The question.** The class-3 channel (`predict/class3/`) ranks its generated candidates mostly through the
  contrastive ranker, which has seen only library structures. Does GLACIER's simulated spectrum of each candidate,
  compared with the query, help the channel's tree model at inference?
- **The test.** Two refits of the channel by `rankers/class3/fit.py`'s procedure on the 699 GLACIER-clean tier-2
  molecules, the same folds and settings: arm 0 with the channel's 34 features, arm 1 with five GLACIER columns added.
  Both read on the 1,619 GLACIER-clean tier-1 dev molecules under the exact class-3 condition and at r0.7.
- **The pre-registered bar is met, narrowly.** Arm 1 minus arm 0 class-3 MRR over all clean dev molecules:
  **exact +0.0009 [−0.0002, +0.0023]; r0.7 +0.0011 [+0.0001, +0.0022]**. Both are positive, and the r0.7 lower limit
  is above 0: "worth a follow-up" by the committed rule.
- **The gain is a handful of would-be-A molecules.** Would-be A: +0.0050 [+0.0003, +0.0108] at exact and +0.0045
  [+0.0005, +0.0095] at r0.7. Would-be B: 0. Would-be 3 (the gnps class-3 proxy): −0.0004 [−0.0012, 0.0000] at exact and
  0 at r0.7. At r0.7, 6 molecules gain and 1 loses; at exact, 6 gain and 4 lose. All gainers are would-be A
  (`per_molecule.parquet`, below).
- **The mechanism is not resolved.** Rank given reach rises +0.0076 [−0.0298, +0.0500] at exact and +0.0313 [−0.0048,
  +0.0832] at r0.7. Both intervals include 0: the set has only 69 and 40 reached molecules. Part of the MRR gain is the
  answer's P crossing the rule's 0.02 threshold, not a better rank.
- **On the training tier (out of fold)** arm 1 ranks the answer first for 108 of the 223 reached tier-2 molecules,
  against arm 0's 92. Its within-candidate MRR is 0.621 against 0.574 and its AUC 0.966 against 0.955 (`fit.json`). The
  GLACIER columns take **10.4 %** of arm 1's total gain.
- **Cost proxy.** Under tier 1's class-1 mask, arm 1 does not change how many clean dev molecules take candidates:
  21.2 % for both arms, a difference of −0.0006 [−0.0130, +0.0124]. Arm 1 inserts 584 candidates against arm 0's 645.
- **Reproduction.** The registered `channel_c3.json` through this experiment's tables reproduces the radius tool's
  per-molecule record exactly: all 3,238 (molecule, condition) pairs (`check.json`).

## Method

**Sets** (`rankers/class3_simfeat/sets.py`).
- Training: tier 2's 699 GLACIER-clean molecules (`build/rankers/glacier/clean_ids.txt`), under tier 2's class-3 mask.
  433 of them have candidates, and 223 of those have the answer among them (`jobs.json`, `tables_t2_class3`).
- Reading: tier 1's 1,619 GLACIER-clean dev molecules, the final slice never read. Would-be A 379, would-be B 230,
  would-be 3 1,010.

**Tables.**
- Tier 1, exact and r0.7: `benchmark/class3_radius/tables.py --ids --conditions exact r0.7`. The deep dump was rebuilt in
  this worktree (`build/radius/`) and gave the radius record's numbers: 1,809 molecules at depth 1,000, 82 without
  analogues, the prefix check 100 of 100. The tables have 1,827 jobs, 32,262 candidate rows and 576 molecules with
  candidates, built in 32 s.
- Tier 2 (class-3 mask) and tier 1 (class-1 mask, for the cost proxy): `rankers/class3_simfeat/dump.py` runs the served
  analogue search on these molecules, and `tables.py` runs `rankers/class3/table.py`'s workers. Tier 2 gives 41,649 rows
  and tier 1 28,878.
- Tier 2's query-embedding cache is not on this machine. The clean molecules' 3,106 spectra were embedded by
  `ranker.score.embed_queries` (254 s); the same call reproduces tier 1's cache exactly (difference 0.0).
- The torch thread count is 4 throughout.

**GLACIER columns** (`features.py`, `simulate.py`).
- Each candidate's simulation is made as the glacier scorer makes it: [M+H]+, 35 eV, QTOF, batch 1, the 256 strongest
  peaks.
- It is compared, by the glacier scorer's cosine, with each of the molecule's [M+H]+-family spectra: [M+H]+ and the
  [M+NH4]+, [M−H2O+H]+ and [M−2H2O+H]+ proxies.
- The five columns: `gl_cos` (the mean cosine), `gl_cos_max`, and `gl_rank`, `gl_z` and `gl_gap` among the molecule's
  candidates (the arithmetic of the rk_ columns).
- [M+Na]+, [M+K]+ and negative spectra are not compared. The [M+Na]+ column of the glacier scorer carried little
  signal, and the checkpoint never trained the others.
- A molecule without an [M+H]+-family spectrum gets NaN in every column. That covers 153 of the 433 tier-2 molecules
  with candidates (mostly negative mode) and 4 of the 576 tier-1 molecules.
- No SMILES was refused, and no column is infinite.
- **52,979 distinct simulations in 894 s** (16.9 ms each, about 59 per second), on `GLACIER_WORKERS=4x4` (4 processes of
  4 torch threads) with a private cache (`build/simfeat/sim_cache`, 91 MB). No shared cache was read or written
  (`jobs.json`, `simulate`).

**Arms** (`fit.py`). `rankers/class3/fit.py`'s procedure with a feature list, identical between the arms:
- XGBoost `PARAMS` (4 threads), 300 rounds;
- 5 molecule folds (seed 0) over the 433 molecules with candidates;
- the nested edit prior;
- the final model on all of them (inner seed 99).

Arm 0 has the 34 features; arm 1 has the same 34 plus the 5 GLACIER columns. `tests/test_class3_simfeat.py` checks that
arm 0 through this package's `train` is `rankers/class3/fit.py`'s booster on the same rows.

**Reading** (`read.py`). `benchmark/class3_radius/read1.py`'s `per_molecule` runs on these tables with each model's P:
- the registered rule: slots 2, 5 and 10, P ≥ 0.02, no library gate;
- `core.select_radius` with the standard forbidden keys and the radius-hidden pool rows;
- the competition scorer's keys.

The intervals come from 2,000 bootstrap resamples of molecules (seed 0), the same resamples for every model and both
conditions within a group.

## The readings (`readings.json`)

#### Class-3 MRR (the channel's rule)

| condition | model | all (n 1,619) | would-be A (n 379) | would-be B (n 230) | would-be 3 (n 1,010) |
|---|---|---|---|---|---|
| `exact` | arm 0 | 0.0142 [0.0104, 0.0183] | 0.0332 [0.0214, 0.0462] | 0.0226 [0.0096, 0.0365] | 0.0051 [0.0025, 0.0084] |
| `exact` | arm 1 | 0.0151 [0.0113, 0.0194] | 0.0383 [0.0251, 0.0522] | 0.0226 [0.0096, 0.0365] | 0.0048 [0.0022, 0.0077] |
| `exact` | registered (information) | 0.0146 [0.0107, 0.0188] | 0.0351 [0.0232, 0.0483] | 0.0226 [0.0096, 0.0365] | 0.0051 [0.0025, 0.0084] |
| `r0.7` | arm 0 | 0.0061 [0.0037, 0.0088] | 0.0185 [0.0092, 0.0282] | 0.0096 [0.0022, 0.0191] | 0.0007 [0.0000, 0.0019] |
| `r0.7` | arm 1 | 0.0072 [0.0045, 0.0100] | 0.0230 [0.0132, 0.0335] | 0.0096 [0.0022, 0.0191] | 0.0007 [0.0000, 0.0019] |
| `r0.7` | registered (information) | 0.0063 [0.0038, 0.0090] | 0.0193 [0.0105, 0.0296] | 0.0096 [0.0022, 0.0191] | 0.0007 [0.0000, 0.0019] |

#### Arm 1 minus arm 0, paired

| condition | reading | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|---|
| `exact` | MRR | **+0.0009 [−0.0002, +0.0023]** | +0.0050 [+0.0003, +0.0108] | 0.0000 [0.0000, 0.0000] | −0.0004 [−0.0012, 0.0000] |
| `exact` | rank given reach | +0.0076 [−0.0298, +0.0500] | +0.0222 [−0.0318, +0.0787] | +0.0222 [0.0000, +0.0741] | −0.0447 [−0.1524, +0.0214] |
| `exact` | first given reach | 0.0000 [−0.0556, +0.0588] | +0.0238 [−0.0589, +0.1020] | 0.0000 [0.0000, 0.0000] | −0.0667 [−0.2308, 0.0000] |
| `exact` | share taking candidates | +0.0068 [−0.0056, +0.0185] | +0.0026 [−0.0264, +0.0317] | −0.0087 [−0.0391, +0.0217] | +0.0119 [−0.0030, +0.0267] |
| `r0.7` | MRR | **+0.0011 [+0.0001, +0.0022]** | +0.0045 [+0.0005, +0.0095] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| `r0.7` | rank given reach | +0.0313 [−0.0048, +0.0832] | +0.0484 [−0.0047, +0.1248] | 0.0000 [0.0000, 0.0000] | −0.0066 [−0.0386, +0.0254] |
| `r0.7` | first given reach | +0.0250 [0.0000, +0.0870] | +0.0370 [0.0000, +0.1250] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| `r0.7` | share taking candidates | +0.0099 [−0.0031, +0.0222] | +0.0106 [−0.0185, +0.0396] | 0.0000 [−0.0304, +0.0304] | +0.0119 [−0.0040, +0.0267] |

**The decision** (`readings.json`, `decision`): exact positive, r0.7 positive, r0.7 lower limit above 0: **worth a
follow-up**.

#### Reach (molecules; equal across the arms, checked), rank given reach [interval], share first

| condition | model | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|---|
| `exact` | arm 0 | 69; 0.700 [0.607, 0.792]; 0.59 | 42; 0.635 [0.518, 0.751]; 0.50 | 12; 0.881 [0.689, 1.000]; 0.83 | 15; 0.736 [0.522, 0.919]; 0.67 |
| `exact` | arm 1 | 69; 0.707 [0.615, 0.794]; 0.59 | 42; 0.657 [0.539, 0.768]; 0.52 | 12; 0.903 [0.762, 1.000]; 0.83 | 15; 0.691 [0.484, 0.884]; 0.60 |
| `exact` | registered | 69; 0.707 [0.614, 0.797]; 0.61 | 42; 0.642 [0.525, 0.763]; 0.52 | 12; 0.887 [0.714, 1.000]; 0.83 | 15; 0.747 [0.543, 0.924]; 0.67 |
| `r0.7` | arm 0 | 40; 0.569 [0.441, 0.700]; 0.45 | 27; 0.594 [0.437, 0.759]; 0.48 | 5; 0.900 [0.667, 1.000]; 0.80 | 8; 0.276 [0.097, 0.542]; 0.12 |
| `r0.7` | arm 1 | 40; 0.600 [0.472, 0.724]; 0.47 | 27; 0.642 [0.487, 0.788]; 0.52 | 5; 0.900 [0.667, 1.000]; 0.80 | 8; 0.269 [0.098, 0.538]; 0.12 |
| `r0.7` | registered | 40; 0.577 [0.452, 0.706]; 0.45 | 27; 0.598 [0.447, 0.761]; 0.48 | 5; 0.900 [0.667, 1.000]; 0.80 | 8; 0.304 [0.132, 0.553]; 0.12 |

#### Molecules taking candidates; the answer's slots (2 / 5 / 10)

| condition | model | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|---|
| `exact` | arm 0 | 22.4 %; 43 / 6 / 3 | 27.4 %; 23 / 4 / 3 | 26.1 %; 10 / 1 / 0 | 19.6 %; 10 / 1 / 0 |
| `exact` | arm 1 | 23.0 %; 46 / 6 / 3 | 27.7 %; 27 / 4 / 2 | 25.2 %; 10 / 1 / 0 | 20.8 %; 9 / 1 / 1 |
| `exact` | registered | 21.9 %; 44 / 8 / 1 | 26.9 %; 24 / 6 / 1 | 20.4 %; 10 / 1 / 0 | 20.3 %; 10 / 1 / 0 |
| `r0.7` | arm 0 | 21.3 %; 18 / 4 / 1 | 26.4 %; 13 / 2 / 1 | 23.0 %; 4 / 1 / 0 | 19.0 %; 1 / 1 / 0 |
| `r0.7` | arm 1 | 22.3 %; 21 / 4 / 3 | 27.4 %; 16 / 2 / 3 | 23.0 %; 4 / 1 / 0 | 20.2 %; 1 / 1 / 0 |
| `r0.7` | registered | 20.8 %; 18 / 5 / 2 | 26.1 %; 13 / 3 / 2 | 17.4 %; 4 / 1 / 0 | 19.6 %; 1 / 1 / 0 |

#### Novelty: `nn_lib` and `nn_poolA` bin shares (%, [0,0.3) / [0.3,0.5) / [0.5,0.7) / [0.7,0.85) / [0.85,1]) and median

From the radius tool's novelty module (`results/evaluation/class3-radius/exp1/novelty_per_molecule.parquet`), restricted
to these molecules (`readings.json`, `novelty`).

| condition | all | would-be A | would-be B | would-be 3 |
|---|---|---|---|---|
| `exact` nn_lib | 1 / 18 / 59 / 19 / 4; 0.61 | 2 / 31 / 45 / 16 / 6; 0.56 | 1 / 27 / 43 / 24 / 6; 0.63 | 0 / 11 / 68 / 19 / 2; 0.62 |
| `r0.7` nn_lib | 1 / 19 / 80 / 0 / 0; 0.60 | 2 / 34 / 64 / 0 / 0; 0.54 | 1 / 30 / 70 / 0 / 0; 0.60 | 0 / 11 / 89 / 0 / 0; 0.62 |
| `exact` nn_poolA | 0 / 7 / 50 / 36 / 8; 0.68 | 0 / 8 / 35 / 40 / 17; 0.72 | 0 / 17 / 38 / 36 / 9; 0.68 | 0 / 4 / 58 / 35 / 4; 0.67 |
| `r0.7` nn_poolA | 0 / 7 / 93 / 0 / 0; 0.65 | 0 / 10 / 90 / 0 / 0; 0.66 | 0 / 18 / 82 / 0 / 0; 0.63 | 0 / 4 / 96 / 0 / 0; 0.65 |

The clean would-be-A molecules are further from the library than the whole dev set's would-be A: median `nn_lib` 0.56
here against 0.65 in the radius record. GLACIER-clean means absent from MassSpecGym, which removes many library-adjacent
molecules.

#### Which molecules move (`per_molecule.parquet`, after the read, descriptive)

These are the (molecule, condition) pairs whose reciprocal rank differs between the arms. At r0.7, 6 gain and 1 loses;
at exact, 6 gain and 4 lose. The 10 changed pairs at exact involve 9 would-be-A molecules and 1 would-be-3 molecule, all
the gainers would-be A.

| molecule | group | exact: arm 0 → arm 1 (rank by P) | r0.7: arm 0 → arm 1 (rank by P) |
|---|---|---|---|
| `b1_1ce0d2ff` | A | 0 → 1/2 (11 → 2) | 0 → 1/2 (11 → 2) |
| `b1_6353f0c6` | A | 0 → 1/2 (5 → 1) | 0 → 1/2 (5 → 1) |
| `b1_622cffbe` | A | 0 → 1/2 (1 → 1; the answer's P 0.016 → 0.044, across the 0.02 threshold) | 0 → 1/2 (1 → 1; 0.017 → 0.040) |
| `b1_cd8be6ab` | A | 0 → 1/2 (4 → 4; P 0.013 → 0.034) | 0 → 1/10 (4 → 4; 0.013 → 0.034) |
| `b1_cb96aa56` | A | 1/10 → 1/5 (3 → 2) | 1/10 → 1/5 (3 → 2) |
| `b1_2a8713f6` | A | 0 → 1/10 (6 → 5) | 0 → 1/10 (6 → 5) |
| `b1_3dbae6c4` | A | unchanged | 1/5 → 1/10 (2 → 3) |
| `b1_59707387`, `b1_eb54ee87`, `b1_f6f2743d` | A | losses (1/10 → 0, 1/10 → 0, 1/5 → 1/10) | unchanged |
| `b1_f803608d` | 3 | 1/2 → 1/10 (1 → 3) | unchanged |

Among the reached molecules, arm 1 ranks the answer better than arm 0 for 13 and worse for 9 at exact; at r0.7, better
for 11 and worse for 5.

#### Importances (`fit.json`, arm 1's final model, total gain)

The GLACIER columns take **10.4 %**: `gl_gap` 3.0 %, `gl_z` 2.9 %, `gl_rank` 1.9 %, `gl_cos_max` 1.7 %, `gl_cos`
1.0 %. The ranker's columns (rk_) fall from 30.3 % in arm 0 to 27.5 %. The top splits stay `rk_rank` (16.5 %),
`products_min` (13.7 %) and `edit_prior` (10.0 %). GLACIER enters as a within-molecule contrast (gap, z, rank) more than
as a level. The groups that gain are would-be A only.

#### Training tier, out of fold (`fit.json`: tier 2's clean table, 433 molecules with candidates, 223 with the answer)

| arm | AUC | answer first | within 3 | within 5 | MRR within (reached) |
|---|---|---|---|---|---|
| 0 | 0.9553 | 92 | 156 | 169 | 0.5741 |
| 1 | 0.9660 | 108 | 161 | 177 | 0.6212 |

This is information, not the decision.

#### The class-1 cost proxy (`readings.json`, `class1_cost_proxy`)

The served lists for class 1 and class 2 are not on this machine. The proxy uses tier 1's class-1-mask tables of the
clean dev molecules with the registered rule, the class-1 forbidden keys and the pool's rows at each candidate's own mass.

| group | n | arm 0 | arm 1 | registered | arm 1 − arm 0 | candidates inserted, arm 0 / arm 1 |
|---|---|---|---|---|---|---|
| all | 1,619 | 21.2 % | 21.2 % | 22.5 % | −0.0006 [−0.0130, +0.0124] | 645 / 584 |
| would-be A | 379 | 20.6 % | 19.3 % | 23.2 % | −0.0132 [−0.0449, +0.0185] | 133 / 114 |
| would-be B | 230 | 29.1 % | 27.4 % | 26.5 % | −0.0174 [−0.0478, +0.0087] | 121 / 110 |
| would-be 3 | 1,010 | 19.7 % | 20.5 % | 21.4 % | +0.0079 [−0.0059, +0.0208] | 391 / 360 |

Arm 1 takes candidates for as many class-1 molecules as arm 0 and inserts fewer. The class-1 MRR cost itself was not
read.

## The reproduction check (`check.json`)

The registered model (`predict/class3/channel_c3.json`) ran through this experiment's tier-1 tables and was compared
with `results/evaluation/class3-radius/exp1/per_molecule.parquet` on the same 1,619 molecules at exact and r0.7. The
tolerance, committed before the check, was MRR within 0.0010 and reach within 2 molecules per group and condition, and
at least 99 % of pairs with the record's reciprocal rank.

**The check passed with no difference.** All 3,238 pairs are identical in reciprocal rank, slot, reach, rank by P,
insertions and candidate count. On these molecules the class-3 MRR is 0.0146 at exact and 0.0063 at r0.7 (would-be A
0.0351 and 0.0193), and reach is 69 and 40.

## What it says

- **Simulated evidence adds a little, and only where analogue editing already works.** Every gaining molecule is
  would-be A, a known natural product whose relatives are in the library. The would-be-3 proxy gains nothing; its reach
  (15 and 8 molecules) leaves almost nothing to re-rank.
- **The gain holds at r0.7.** There the relatives are further away, and GLACIER's contrast among the candidates (gap, z)
  helps the trees most where the ranker's contrast weakens: rank given reach falls from 0.70 to 0.57 for arm 0 and from
  0.71 to 0.60 for arm 1. The difference is not resolved, though.
- **The size is small.** +0.001 class-3 MRR over the clean dev set. At a class-3 share of 0.3 on the board that is about
  +0.0003, a hundredth of the board's 0.03 noise floor. A class-3 difference this small is far below what any available
  set can resolve: radius exp2 needs about 400 class-3 molecules to resolve a difference of 0.03 at 80 % power.

## Limits

- **Few reached molecules.** 69 at exact and 40 at r0.7. The decisive r0.7 interval's lower limit (+0.0001) rests on 6
  molecules gaining and 1 losing: the bar was met, not cleared with room. One molecule moving from slot 2 to nothing
  changes the all-molecule MRR by 0.0003 (0.5 / 1,619).
- **Exposure.**
  - GLACIER: training and reading are GLACIER-clean by the answer's metric key and InChIKey block. Close relatives of
    the clean answers, and the candidates themselves, may be in MassSpecGym. GLACIER may simulate those better than a
    truly novel structure. That holds for the hidden test too, so it is a limit of generality, not a leak of the answer.
  - The contrastive ranker: tier 1 is excluded from its training. The channel's other features are as in the radius
    record.
- **A smaller, different set than the radius record.** The clean dev set keeps 379 of the 894 would-be-A molecules, and
  its reach is 69 against 235. These readings do not transfer to the full dev set, and the unclean molecules cannot be
  read without GLACIER's leakage.
- **The arms are trained on 433 molecules**, against the registered model's tier 2. Arm 0 reads close to the registered
  model (0.0142 against 0.0146 at exact), so the smaller training set costs little here.
- **One feature set, one energy, [M+H]+ only**, read once. Na, K and negative spectra are not used. 153 of 433 tier-2
  training molecules have no comparable spectrum.
- **GLACIER is machine-specific** (POLICY.md): these simulations compare only with runs on this remote.
- **Serving cost not measured on Kaggle.** The exact condition's tables need 21,878 distinct simulations for the 1,619
  clean dev molecules: 13.5 per molecule (`build/simfeat/t1radius/`, counted after the read). At v15's 108 ms per
  simulation on Kaggle (`results/rankers/class3/README.md`), that is about 1.5 s per molecule, or 10 minutes for 400.
  Sets with more candidates per molecule cost more: CASMI's natural products had a median of 62 candidates against tier
  1's 18 in the class-3 README's yield table.

## Recommendation

- **Merge as evidence and tooling, not as a serving change.** The package touches no shared code and registers no
  variant.
- **Do not register a GLACIER channel model from this.** Its class-3 gain is real by the committed bar but about 0.001
  MRR. That is a hundredth of the board's resolution, and the result rests on 7 molecules at r0.7.
- **The GPU fine-tune: weak support only.** "Simulated evidence helps at inference" is supported in direction (would-be
  A at both conditions, the training tier's out-of-fold ranks) but its size is small. A GPU fine-tune of the ranker on
  synthetic spectra should be justified by its own pre-registered expectation, not by this result. If it is run, this
  experiment's tables, the clean sets and `read.py` are its CPU control: refit arm 1 with the fine-tuned ranker's rk_
  columns and read the same way.
- **The cheaper next step,** if wanted: the same arms with [M+Na]+ spectra added, or GLACIER on all of tier 2's
  molecules with the unclean ones weighted down. Either would need a new pre-registration.

## Shared-interface notes for the manager

- None is required for this result.
- `rankers/class3/table.py`, `fit.py` and `common.py` hard-code `ROOT/build`. Symlinks of the individual input files
  served here (`build/clean`, `pool`, `benchmark`, `merge`, `ranker` and `rankers/analogue` files). Tier 2's query
  embeddings (`build/merge/query_embeddings_t2.npy`) are not on the remote, and table builds embed them again (about
  80 ms per spectrum at 4 threads).
- A `fit.py` that takes a feature list (as `rankers/class3_simfeat/fit.py` does) would let future channel features
  reuse the procedure without copying it.
