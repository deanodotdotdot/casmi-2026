# iceberg: ICEBERG as a second forward simulator beside GLACIER (3 November 2026)

**In short.** FOAM's ICEBERG checkpoints (Zenodo 18502041, CC BY 4.0) are MassSpecGym-trained by the publisher's own
files, so eligible; vendored without DGL, torch_scatter or Lightning, they load strictly and separate answers from their
isomers (within-group AUC 0.808 on 50 clean tier-2 molecules; GLACIER 0.826 on the same). At 43 ms per simulation the
pre-registered 2.5-hour budget buys G = 40 (Rule 1), at 35 eV (Rule 2). Stacked on S1's recipe, ICEBERG's eight columns
lift the regrouped readings (+0.015 kept, +0.028 resampled) but cost would-be A 0.015 and class 1 0.005, and the expected
board delta at a tier-B share of 0.2 is **-0.0009 [-0.0072, +0.0052]: Rule 3 does not adopt it**, and nothing is
registered.

Branch `iceberg`, from `main` at `b887801`. The code is in `predict/scorers/iceberg/` (the vendored model: `_chem.py`,
`_fragmentation.py`, `_nn.py`, `_model.py`; `load`, `simulate` and `simulate_many` in `__init__.py`; the scorer in
`_scorer.py`), the tests in `tests/test_iceberg.py`, the scripts in `rankers/iceberg/`, the records in this directory and
the downloads and large outputs in `build/rankers/iceberg/`.

## Eligibility and provenance (`provenance.json`, `rankers/iceberg/provenance.py`)

**Finding: the checkpoint is MassSpecGym-trained, so it is eligible** (`other_data.md`, section 3: MassSpecGym-trained
ICEBERG is allowed, NIST-trained weights are not). What was verified, from the publisher's own files:

- **The files.** FOAM's Zenodo record 18502041 ("Auxiliary datasets for Generative structural elucidation from mass
  spectra as a iterative optimization problem", Manjrekar, Wang, Goldman, Fromer, Coley; CC BY 4.0) holds
  `msg_gen.ckpt` (41,525,358 bytes, md5 `2650c6755e27984ad05e1d9471278fba`, sha256
  `748761b24ed50726a8d63ce68d34c37e4a8eaabfcbbd470796a3f38c35b7a253`) and `msg_inten_cosine.ckpt` (40,574,357 bytes, md5
  `9795184f4ed992838012eb37e88cc4aa`, sha256 `e6bad54ed0407813831967178796f931a038fb49a8d51a0f21f2786e240c0e56`). Both
  were fetched with aria2c against the record's md5s (both match) into `build/rankers/iceberg/downloads/zenodo_18502041/`,
  with the record's API response (`record.json`). The record's three other files (two PubChem formula maps and a DiffMS
  candidate map, 15.7 GB) were
  not downloaded.
- **The publisher's statement.** FOAM's README (github.com/coleygroup/foam at `f3ed69b1`, MIT; kept in
  `downloads/foam/`): "MassSpecGym: weights available here: https://zenodo.org/uploads/18502041", and "NIST'20: since this
  model is trained on a commercial library, we cannot make these weights publicly available". FOAM's oracle loads them
  with ms-pred's `ms_pred.dag_pred` (`FragGNN`, `IntenGNN`, `JointModel`).
- **The checkpoints' own records.** Read with `torch.load(..., weights_only=True)` (the pickle holds only `OrderedDict`,
  torch storages and `_rebuild_tensor_v2`, checked with `pickletools` before loading). Lightning 1.6.0. The generator's
  checkpoint callback names its run `results/dag_msg_allev/split_rnd1/version_10/best.ckpt` (epoch 12, 75,062 steps);
  the intensity model's `results/dag_inten_msg/split_1_rnd1_cosine/version_4/best.ckpt` (epoch 11, 71,172 steps).
- **The configs that ran them.** ms-pred (github.com/coleygroup/ms-pred, MIT) commit `3d082248` "MassSpecGym support
  (#26)" (Mrunali Manjrekar, FOAM's first author, 2 September 2025) adds `configs/iceberg/dag_train_msg_allev.yaml`
  (experiment `dag_msg_allev`, `dataset-name: [msg]`, `split-name: [split.tsv]`, `dataset-labels: [labels_withev.tsv]`,
  save-dir `split_rnd1`) and `dag_inten_train_msg_allev.yaml` (experiment `dag_inten_msg`, `dataset-name: [msg]`,
  `split-name: [split.tsv]`, save-dir `split_1_rnd1_cosine`, `loss-fn: [cosine]`, trained on the generator's predicted
  DAGs `results/dag_msg_allev/split_rnd1/preds_train_100_inten.hdf5`). Every hyper-parameter stored in each checkpoint
  equals its config's value (`provenance.json`, `checkpoints` against `ms_pred.configs`), and the run directories equal
  the configs' experiment and save-dir names. `msg` is ms-pred's MassSpecGym dataset; `split.tsv` is MassSpecGym's
  fold table. ms-pred's NIST configs name their runs otherwise: `dag_nist20` and `dag_inten_nist20` at `fc25cec6`,
  `iceberg_nist20` and `iceberg_nist23` at `e2fc3a95` (main).
- **What the training data holds.** MassSpecGym's labels (GLACIER's extraction of `msg_all.tar.gz`, read only): 231,104
  spectra, adducts [M+H]+ 195,237 and [M+Na]+ 35,867 only, instruments Orbitrap 177,281 and QTOF 53,823. The host allows
  MassSpecGym and models trained on it (`other_data.md`, section 3).
- **What cannot be proven.** The checkpoints do not store their dataset name; the link from file to config is the run
  path and the identical hyper-parameters, which is the evidence the publisher gives. The intensity model was trained by
  `train_inten.py` (not the decoy-contrastive `train_contr_inten.py`), so no decoy structures entered it as far as the
  configs show.

**Leakage.** The checkpoint saw MassSpecGym (`split.tsv`; both checkpoints' EarlyStopping callbacks monitor `val_loss`), the
same training set as
GLACIER's checkpoint, so GLACIER's clean lists apply unchanged (`rankers/glacier/leakage.py`: every MassSpecGym fold
counts as seen, a superset): `build/rankers/glacier/clean_ids.txt` (tier 1: 1,875 clean, tier 2: 699) and its dev
version `build/rankers/regroup/dev_glacier_clean.txt`.

## The port

- **Code:** ms-pred at `fc25cec6` (branch `fix-deps`, the revision FOAM's README installs, 10 February 2026). Its
  inference files equal those of `3d082248`, the configs' commit, except one line of the training data loader
  (`provenance.json`, `inference_files_diff_training_to_pinned`). The code was read in full before anything was written;
  nothing downloaded was run. Vendored with torch, numpy and RDKit only: no ms-pred, DGL, torch_scatter, Lightning or
  pygmtools, and no new dependency. Licence: `predict/scorers/iceberg/LICENSE-ms-pred.txt` (MIT); the weights are CC BY
  4.0 (Zenodo 18502041), attributed in the dataset's README.
- **Replacements** (each module's header lists them): DGL's GatedGraphConv by `index_add_` over the same edges; the
  random-walk encoding per fragment instead of on the batch (a block-diagonal matrix, the same values); DGL's average
  pooling by a segment mean; torch_scatter's `scatter_softmax`, `scatter_add` and `scatter_max` by `scatter_reduce_` and
  `index_add_` over the same bins; the decode's running max_nodes-th probability kept in a sorted list instead of
  re-sorting all entries after each new fragment; `wl_hash`'s loop by its one effective step (the original assigns
  `cur_hash = new_hashes`, so its labels never refine past the first step). `tests/test_iceberg.py` checks each against a
  literal port of the original (the hash's loop, the featurisation, the decode with its full re-sorting: the same DAG,
  probabilities and masses on three molecules), DGL's per-edge semantics, torch's own transformer layer and an explicit
  pooling loop.
- **Strict loading:** both checkpoints load with `strict=True`: 0 missing, 0 unexpected keys. The stored adduct rows
  match ms-pred's vocabulary ([M+H]+: positive mode and proton; [M+Na]+: positive mode and alkali).
- **No published reference output** exists (ms-pred's tests at `e2fc3a95` check instantiation and output keys only), so
the test is a
  determinism and shape test plus chemistry: aspirin's two strongest simulated [M+H]+ peaks are 121.028 (C7H5O2+) and
  163.039 ([M+H-H2O]+), the peaks GLACIER's port also gives.
- **Settings:** the publisher's elucidation settings (`configs/iceberg/iceberg_elucidation.yaml`): threshold 0, 100 DAG
  nodes, the unbinned per-fragment output. The simulated spectrum is that output (a bin's intensity times each
  position's pooling weight), rows within 1e-4 Da summed (ms-pred merges a fragment's own rows by this rule; here rows of
  different fragments at one m/z too), each simulation's 256 strongest peaks kept.

## The scorer (`predict/scorers/iceberg/_scorer.py`)

- **Candidates:** GLACIER's rule: the first G keys in S4's order whose heavy-atom composition occurs at least twice among
  them, G = 40 by Rule 1 (`Context.extra["iceberg_top_positions"]` sets another; `rankers/score.py --iceberg-top`).
- **Spectra, adducts and comparison:** GLACIER's own functions (`measured_of`, `cosine`, imported), so the rule cannot
  drift: [M+H]+ direct; [M+NH4]+, [M-H2O+H]+ and [M-2H2O+H]+ against the [M+H]+ simulation below the [M+H]+ ion minus
  1.5 Da; [M+Na]+ direct, a column of its own; [M+K]+ and negative spectra no value (MassSpecGym, the training set, has
  only [M+H]+ and [M+Na]+, so the checkpoints' other adduct rows were never trained). The measured spectrum as the
  pipeline cleaned it, its 60 strongest peaks above 0.5 % of the base peak; the simulation's 100 strongest peaks below
  the cut (ms-pred's own elucidation keeps 100); the cosine of sqrt intensities, peaks matched one to one, greedily by
  intensity product, within max(0.01 Da, 15 ppm).
- **Energy and instrument:** 35 eV for every spectrum (Rule 2), QTOF.
- **Columns:** `iceberg_cos` (mean over the [M+H]+-family spectra), `_max`, `_rank`, `_gap`, `_z` within the simulated
  members of the candidate's formula group, `iceberg_n`, `iceberg_na_cos`, and **`iceberg_minus_glacier_cos`**:
  `iceberg_cos` minus GLACIER's `glacier_cos` for the same candidate. The contract gives a scorer no other scorer's
  output, so the scorer computes GLACIER's value itself through GLACIER's scorer (the same module-level instance the
  variant runs just before it, whose simulations are then in memory: no new simulation on the prediction path). In a
  benchmark run it refuses to let GLACIER simulate, so GLACIER's shared cache is never written from here, and
  `rankers/iceberg/tables.py` checks every table against GLACIER's own (`score_tables.json`). With G = 40 for ICEBERG and
  100 for GLACIER, every ICEBERG candidate is also a GLACIER candidate, and `glacier_cos` of a candidate does not depend on
  GLACIER's G.
- **Simulations:** one (SMILES, adduct, energy) pair at a time on one torch thread, so a value depends neither on what
  else is simulated nor on the thread count; in a spawned pool of `min(Context.processes, 4)` workers
  (`ICEBERG_MAX_WORKERS` raises the cap on the laptop) when 48 or more SMILES are new, else in the calling process (the
  test checks that both give equal values). Cached by (SMILES, adduct, energy) in memory and, on the laptop, under
  `build/rankers/iceberg/sim_cache/` (parquet parts, float64, each simulation's 256 strongest peaks); on Kaggle that
  directory does not exist and nothing is written.

## The rules (written and committed before the runs they govern)

### Rule 1: the scope G and the Kaggle budget

Pre-registered budget: **2.5 hours on Kaggle for 400 molecules**, at a **Kaggle-to-laptop ratio of 6**.

- **t**, the laptop's wall seconds per uncached simulation, measured by `rankers/iceberg/timing.py`: a fresh scorer with
  an empty cache simulates a seeded sample (seed 0) of 1,200 distinct (SMILES, adduct) pairs drawn uniformly from the
  pairs the scorer makes at G = 100 on tier 1's dev would-be-A and -B class-2 lists of the `_top300` table, through its
  own `simulate` on **4 worker processes** (Kaggle's 4 CPUs; one torch thread each), pool start-up included.
- **S(G)**, the simulations for 400 molecules: ICEBERG simulates exactly GLACIER's (candidate, adduct) pairs at the same
  G (the same choice of candidates, the same adduct mapping, one energy), so S(100) = 46,176 and S(40) = 18,196, phase 1's
  counts (`results/rankers/scope/measure.json`, `projection.glacier`, the larger of the dev lists' rate and the kernel's
  count scaled). For G in {30, 20, 10}, the dev lists' pairs per molecule at that G times 400 (`timing.py` counts them the
  same way).
- **T(G) = S(G) x t x 6 / 3600** hours.
- **The choice:** G = 100 if T(100) <= 2.5; else G = 40 if T(40) <= 2.5; else the largest G in {30, 20, 10} with
  T(G) <= 2.5; if none, ICEBERG is not run and this page says so.

### Rule 2: the energy

As `rankers/glacier/policy.py` chose GLACIER's: `rankers/iceberg/policy.py` on the GLACIER-clean tier-2 molecules
(`build/rankers/glacier/clean_ids.txt`), 120 seeded molecules (seed 0) of the plain tier-2 table (class2), each answer
against up to 9 rivals of its heavy-atom composition among S4's first 40, every comparable spectrum compared with the
simulation at one fixed energy for all spectra, the candidates **20, 35 and 50 eV** (GLACIER's). Reading: the answer's
within-group AUC of the mean cosine over all comparable spectra ("all"). **The choice:** the energy with the highest
"all" AUC; energies within 0.005 of the best are tied, and among tied energies the one nearest 35 eV is chosen.

### Rule 3: the stacked test on the submitted recipe

The run: S1's recipe exactly as `results/rankers/scope/README.md` records it, with ICEBERG's columns appended:
`rankers/stack.py --scorers frag2 glacier analogue iceberg --keep-ids build/rankers/regroup/dev_glacier_clean.txt --top 300
--max-rounds 800 --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_iceberg --export`
(rank:ndcg, 2:1, variant A, depth 4, min_child_weight 10; the same cap and selection). The read: `rankers/scope.py`'s
`compare` (through `rankers/iceberg/stacked.py`, writing here) of the new export against S1's exported model
(`predict/rerank_model_combined3_regroup_top300.json`, md5 `df7fe8ef0e253916777e1e92dc8cae2c`), both on the `_top300`
tables, paired by molecule over the GLACIER-clean dev molecules: class 1 (refs >= 1), would-be A, would-be B, the
regrouped would-be B (kept and resampled), and the expected board delta at tier-B shares 0, 0.1, 0.2 and 0.3 (p1 0.19,
p2A 0.28, the regrouped term the per-molecule mean of the two tables' differences, joint bootstrap).

**Adopt** if the expected board delta at p2B 0.2 is above zero with its 95 % interval above zero, **and** would-be A
class 2 and class 1 (refs >= 1) are within 0.03 of S1 (differences >= -0.03). If adopted: register
`merge_rerank_combined3_regroup_top300_iceberg` (S1's kaggle block plus a private dataset entry for the checkpoints), the
skew check (0 molecules differing) and the Kaggle projection. If not: nothing is registered.

## The sanity read (`sanity.json`, `rankers/iceberg/sanity.py`)

50 GLACIER-clean tier-2 molecules (seed 0) with an [M+H]+ spectrum and the answer among S4's first 100, each answer
against up to 9 rivals of its heavy-atom composition among the 100, simulated as [M+H]+ at 35 eV (QTOF) and compared with
the molecule's first [M+H]+ spectrum by the scorers' comparison. Both simulators on the same groups:

| | within-group AUC | top 1 | mean cosine, answer / rivals |
|---|---|---|---|
| **ICEBERG** | **0.808** | **0.44** | 0.398 / 0.242 |
| GLACIER | 0.826 | 0.50 | 0.471 / 0.265 |
| random | 0.5 | 0.116 | |

All 475 simulations succeeded for both. Unlike GLACIER's own sanity read (`results/rankers/glacier/README.md`: 0.854
and 56 % on mostly MassSpecGym molecules), these molecules are leakage-clean.

## Rule 1, evaluated: G = 40 (`timing.json`, `rankers/iceberg/timing.py`)

- **t = 43.1 ms per simulation** on 4 worker processes (1,200 seeded pairs from the G = 100 dev lists, median 28 heavy
  atoms, 51.8 s wall, pool start-up included, all simulated). The laptop was shared: its load average was 13.6 when the
  run started, so t is pessimistic. In one process, one thread: 127.6 ms (120 pairs), with values equal to the pool's.
- **T(100) = 46,176 x 0.0431 x 6 / 3600 = 3.32 h > 2.5 h; T(40) = 18,196 x 0.0431 x 6 / 3600 = 1.31 h <= 2.5 h, so
  G = 40.** (T(30) 1.02 h, T(20) 0.67 h, T(10) 0.33 h; not needed.)
- `timing.py`'s own pair count at G = 40 (47.41 per molecule, 18,964 for 400) is 4 % above phase 1's 18,196: it sums each
  molecule's pairs, while phase 1 counted a candidate shared by two molecules once, as the kernel's in-memory cache
  simulates it once. On that count T(40) would be 1.36 h; the choice is the same.

## Rule 2, evaluated: 35 eV (`policy_t2.json`, `rankers/iceberg/policy.py`)

The sample is GLACIER's policy sample (81 of the 120 seeded clean tier-2 molecules have an evaluable group; the same
per-adduct counts). Within-group AUC of the mean cosine (top 1 in brackets):

| energy | all spectra (81) | [M+H]+ (63) | [M+NH4]+ proxy (23) | [M+Na]+ (17) | [M-H2O+H]+ proxy (8) |
|---|---|---|---|---|---|
| 20 eV | 0.8026 (0.383) | 0.8119 | 0.7343 | 0.5766 | 0.6111 |
| **35 eV (chosen)** | **0.8104** (0.420) | 0.8325 | 0.7029 | 0.5392 | 0.5833 |
| 50 eV | 0.7674 (0.383) | 0.8159 | 0.6280 | 0.5531 | 0.5694 |

35 eV has the highest all-spectra AUC; 20 eV is 0.0078 below it, outside the 0.005 tie. GLACIER read 0.787 at its
chosen 35 eV on these molecules (`results/rankers/glacier/README.md`). As for GLACIER, the [M+NH4]+ proxy carries signal,
and [M+Na]+ and the water-loss proxy are too small to judge.

## The score tables (`score_tables.json`, `rankers/iceberg/tables.py`; stages of `rankers/iceberg/run.sh`)

`rankers/score.py --scorer iceberg --top 300 --glacier-top 100 --iceberg-top 40 --processes 6` (6 workers), the tier-2
tables restricted to the GLACIER-clean molecules (`--molecules build/rankers/regroup/dev_glacier_clean.txt`), as GLACIER's:

| table | rows | molecules | new simulations | seconds simulating | md5 |
|---|---|---|---|---|---|
| `scores_t1_top300` | 3,858,335 | 2,634 | 81,438 | 3,112 | `4b5b2b567728ca49cf8f5761dd9b7c04` |
| `scores_t1_retier_top300` (kept) | 98,908 | 334 | 16,520 | 544 | `984816dfd3e38c6fc5774fef46f3d805` |
| `scores_t1_retier_resample_top300` | 98,908 | 334 | 17 | 3 | `13c233c6b107fddcd9bf74f5cfba9a1d` |
| `scores_t2_top300` | 996,532 | 699 | 736 | 28 | `e29a394fe6581638807717b26af6e823` |
| `scores_t2_retier_resample_top300` | 194,849 | 682 | 21,091 | 724 | `2352948e76d67ec45bbad984258243f6` |

(in build/rankers/iceberg/, each with its manifest `scores_<table>.json`: conditions, seconds, NaN shares, the scorer's
simulation count and time; the tables ran in that order, so later tables found earlier simulations cached:
119,802 simulations in all, about 33 ms each on 6 workers at a load average near 20.) `iceberg_cos` has a value on 12.8 %
of tier-1 rows and 8.5 % of the clean tier-2 rows (G 40 against GLACIER's 100). The tier-1 table covers all 2,634
molecules, as GLACIER's, because the skew check reads them all; the final slice's rows are computed and never read.
**The agreement column reproduces GLACIER's own tables**: on every row with a value (492,711 tier-1 rows, 84,393 tier-2
rows, 12,503 and 16,482 regrouped), `iceberg_cos - iceberg_minus_glacier_cos` equals `glacier_cos` of
`build/rankers/glacier/scores_<table>.parquet` within 6e-8 (float32), and no such row lacks a GLACIER value.

## ICEBERG and GLACIER alone (`alone.json`, `rankers/iceberg/alone.py`; information, no rule)

On the GLACIER-clean dev molecules of the `_top300` class-2 tables, for every molecule whose answer ICEBERG simulated with
at least one simulated same-composition rival, the answer's within-group AUC (top 1 in brackets) among the candidates both
simulators scored:

| set | molecules | ICEBERG | GLACIER | mean of the two | random top 1 | correlation of the cosines |
|---|---|---|---|---|---|---|
| would-be A | 347 | 0.850 (0.349) | 0.898 (0.476) | 0.886 (0.455) | 0.060 | 0.92 |
| would-be B | 209 | 0.908 (0.512) | 0.933 (0.598) | 0.939 (0.574) | 0.073 | 0.92 |
| regrouped would-be B (kept) | 144 | 0.919 (0.514) | 0.936 (0.556) | 0.945 (0.549) | 0.070 | 0.92 |

ICEBERG is the weaker simulator on these timsTOF spectra and the two agree closely (0.92 over the rows); their mean adds
a little AUC on the would-be-B sets and none on would-be A or top 1.

## Rule 3, evaluated: not adopted (`stacked.json` and `.md`, `rankers/iceberg/stacked.py`)

The run (`rankers/iceberg/run.sh` stage `stack`): Rule 3's command with `--threads 6` and `--oof-dir build/rankers/iceberg`
(the record `results/rankers/combined3_regroup_top300_iceberg/stack.json` and `.md`; the export, written to
`predict/rerank_model_combined3_regroup_top300_iceberg.json` and since moved with its `.xgb.json` to
`build/rankers/iceberg/models/` (below), md5 `54c6838a4b0deb3c0c646e48dead88cb`, 641 trees, 78
features: S1's 70 and ICEBERG's 8). Tier 2 out of fold, 20/40/40: 0.4539 (S1 0.4565); the regrouped lists out of fold,
class 2: 0.3674 (S1 0.3509); fold rounds 524, 471, 503, 763 and 705, none at the 800 cap.

**The control** (stage `control`, information): S1's recipe exactly, at 6 XGBoost threads instead of 12. Its trees are
identical to S1's export (`predict/rerank_model_combined3_regroup_top300.json`: the same 328 trees; only the meta differs,
its commit and a `plain_validation` flag written as false instead of absent; record
`results/rankers/combined3_regroup_top300_t6/`, its export deleted as a duplicate). So the thread count changes nothing
and the pair below differs by ICEBERG's columns alone.

The read, over the GLACIER-clean dev molecules (485 with a reference spectrum, 379 would-be A, 230 would-be B, 220
regrouped), both models on the `_top300` tables:

| | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B | regrouped, kept | regrouped, resampled |
|---|---|---|---|---|---|
| S1 + ICEBERG | 0.9147 | 0.8221 | 0.7674 | 0.5914 | 0.5676 |
| S1 | 0.9195 | 0.8373 | 0.7792 | 0.5767 | 0.5400 |
| **difference [95 %]** | -0.0048 [-0.0112, +0.0025] | **-0.0151 [-0.0280, -0.0023]** | -0.0118 [-0.0296, +0.0041] | +0.0147 [-0.0089, +0.0406] | +0.0276 [+0.0065, +0.0513] |

(S1's readings equal `results/rankers/scope/README.md`'s, so the tables' path is unchanged.) The expected board delta,
the regrouped term the mean of the kept and resampled tables (joint bootstrap):

| p2B | 0 | 0.1 | **0.2** | 0.3 |
|---|---|---|---|---|
| S1 + ICEBERG - S1 | -0.0052 [-0.0092, -0.0012] | -0.0030 [-0.0078, +0.0015] | **-0.0009 [-0.0072, +0.0052]** | +0.0012 [-0.0068, +0.0091] |

**Rule 3:** the board at p2B 0.2 is not above zero (-0.0009, interval [-0.0072, +0.0052]); would-be A (-0.0151) and class
1 (-0.0048) are within 0.03. **Not adopted.** As the rule says, nothing is registered: no
`merge_rerank_combined3_regroup_top300_iceberg` variant, no dataset entry, and therefore no skew check of a variant and
no `predict/run.py` probe of one (the scripts
prepared for them, `rankers/iceberg/register.py`, `kernel_probe.sh` and `projection.py`, were not run; the caches
`seed.py` seeded, `caches.json`, served only the S1-unchanged check below; the private dataset directory
`build/rankers/iceberg/kaggle_dataset/` holds the two checkpoints, a README and the CC BY notice, and is declared
nowhere). ICEBERG's own Kaggle cost at G 40 stays Rule 1's projection: 1.31 hours for 400
molecules on top of S1's kernel (5,779 s on the placeholder, `results/kaggle/v15/timing.json`).

What the reading says: ICEBERG mostly re-tells GLACIER (their cosines correlate at 0.92, `alone.json`), and the trees spend
its eight columns on the regrouped lists, where the regrouped training rows reward them, at the expense of would-be A. At a
tier-B share of 0.3 the delta turns positive (+0.0012) but its interval spans zero.

## The existing methods unchanged

- **The serving tree:** against `main`, `predict/`, `benchmark/`, `clean/`, `ranker/`, `pool/` and `deploy/` hold only
  additions (the package `predict/scorers/iceberg/`); the two modified files, `rankers/score.py`
  (`--iceberg-top`) and `rankers/folds.py` (the folds file's path), are the offline harness (`git diff --name-status main`).
  No existing variant names `iceberg`, and `predict.scorers.load` imports only the scorers a variant names.
- **S1 byte for byte** (`tests/test_iceberg.py::test_s1_variant_and_model_unchanged`, in the default suite): the variant
  block's md5 (`fb4cf1f591b342b8f3c02827ecc4afea`, as on `main` at `b887801`), its model's md5
  (`df7fe8ef0e253916777e1e92dc8cae2c`) and its scorers (frag2, glacier, analogue; no ICEBERG scope).
- **S1's readings reproduced:** this branch's read of S1's export on the `_top300` tables (`stacked.json`) equals
  `results/rankers/scope/README.md`'s to the fourth decimal on all five sets, and the 6-thread control rebuilt S1's trees
  exactly.
- **S1's served lists** (`tests/test_iceberg.py::test_s1_served_lists_unchanged_on_a_sample`, opt-in with
  `ICEBERG_REAL_DATA=1`; `rankers/iceberg/check_unchanged.py` writes `unchanged_s1.json`): S1's lists on seeded dev
  molecules through this branch's serving code against main's end-to-end lists, with this branch's own caches.
  **30 of 30 seeded dev molecules have identical lists under class2 and under class1** (`unchanged_s1.json`, 53.1 s; the
  references are main's pre-push skew-check lists of 3 November, 03:49 and 04:04), and the opt-in test passes on its 8
  (class2). The run read the caches `rankers/iceberg/seed.py` seeded (`caches.json`) and wrote no part to them (16
  fragment parts and 225 GLACIER parts before and after).

## Deviations, choices and incidents

- **Tautomers.** ms-pred canonicalises the root molecule through InChI and a tautomer canonicaliser: MolVS's
  `TautomerCanonicalizer` with two transforms when RDKit ships `rdkit.Chem.MolStandardize.tautomer` (the checkpoints were
  trained in ms-pred's conda environment, rdkit 2021.03, which did), else RDKit's `TautomerEnumerator`. RDKit 2026.03.3
  (the project's pin) has no MolVS module, so the second branch runs, as it does in ms-pred itself on any current RDKit
  (FOAM's recommended uv install included). Molecules whose two canonical tautomers differ are simulated from another
  tautomer than training saw.
- **A heavy-atom guard** of 100 (not in ms-pred, as in the GLACIER port), and molecules ms-pred would crash on (an element
  outside its vocabulary, a bond type outside its four, an atom with more than six bonds or six hydrogens) give no
  simulation instead of an exception.
- **The simulated spectrum** merges rows of different fragments at one m/z (within 1e-4 Da); ms-pred's predict_mol
  merges only a fragment's own rows. One m/z is one peak for the one-to-one matching.
- **One molecule per call**, fragments of a depth still batched as in ms-pred; the random-walk encoding per fragment
  (ms-pred computes it on the depth's batch, a block-diagonal matrix: the same values).
- **No reference output** is published, so the vendored model is tested for determinism, shape and chemistry, and each
  replacement against a literal port of the original (`tests/test_iceberg.py`).
- **The agreement column** is computed by calling GLACIER's scorer from ICEBERG's (the contract hands a scorer no other
  scorer's output). It ties `iceberg_minus_glacier_cos` to GLACIER's simulations: GLACIER must run in the same variant
  (it does, before ICEBERG), and a benchmark run of ICEBERG reads GLACIER's default cache read only and refuses to let
  GLACIER simulate.
- **G = 40, not 100**: Rule 1's outcome (T(100) 3.32 h against the 2.5 h budget).
- **Timing under load**: t was measured with the laptop's load average at 13.6 (two other builders); the score tables ran
  at a load average near 20.
- **Worker threads**: each worker runs one torch thread; `ps` shows about 110 % CPU per worker (Python and library
  helper threads), so 6 workers used about 6.6 cores.
- **`rankers/folds.py` changed (shared, additive):** `build/rankers/hygiene/folds_t2.json` records its table as an absolute
  path in the `benchmark-hygiene` worktree, which no longer exists, so `stack.py` with frag2 stopped at the fold check here
  (the first attempt of the stacked run, 13:22). `folds()` now reads the same file name under this checkout's
  `build/merge/` when the recorded path is gone; the md5 check still decides (the current `rerank_t2.parquet` has the
  recorded md5 `e0e5aa9c...`). A test covers both outcomes.
  Nothing changes where the recorded path exists.
- **`rankers/score.py` changed (shared, additive):** `--iceberg-top`, as `--glacier-top`.
- **`stack.py` options beside Rule 3's command:** `--threads 6` (the compute cap; S1 used 12, and the control shows the
trees
  do not depend on it) and `--oof-dir build/rankers/iceberg` (stack.py writes a `--top` run's out-of-fold file into
  build/rankers/scope/ by default, another builder's directory).
- **Shared outputs of the stacked runs:** new files `results/rankers/combined3_regroup_top300_iceberg/` and
  `results/rankers/combined3_regroup_top300_t6/` (stack.py writes `results/rankers/<label>/`), and the unregistered export
  `rerank_model_combined3_regroup_top300_iceberg.json` and `.xgb.json` (2.1 MB), written by `stack.py --export` to
  `predict/` and moved at review to `build/rankers/iceberg/models/` (same md5s, `54c6838a...` and `bcbf28cc...`), so that
  it does not ship in `code.zip` (frag3's convention for its unregistered exports). `rankers/iceberg/stacked.py` reads it
  from there (`EXPORTS`; `--model LABEL=PATH` for another file), so its committed command reruns the read unchanged; the
  records written before the move (`stacked.json`, `stack.json`) name the export's old path. Registration
  (`rankers/iceberg/register.py`) would need the export copied back to `predict/`.
- **Run late:** the served-lists check waited about 25 minutes for memory, while two other builders' jobs held it, and
  ran once the user had freed some.
- **Not run:** the standard report (`rankers/report.py` reads only the TOP-100 tables; `alone.json` reads the `_top300`
  ones instead); the registration, the skew check and the kernel probe (Rule 3 did not adopt); any `--final` read (the
  final slice was not read).
- **The commit attribution** is the brief's `Co-Authored-By: Claude Opus 5.5`, not README.md's older line.
