# glacier: GLACIER's simulated spectra of same-formula candidates (2 November 2026)

Branch `ranker-isomer`. The code is in `predict/scorers/glacier/`:

- the vendored model: `_model.py`, `_features.py`, `_decoder.py`, `_graphormer.py`, `_chem.py`, `_nn.py`;
- `load` and `simulate` in `__init__.py`;
- the scorer, in `_scorer.py`.

The tests are in `tests/test_glacier.py` and the scripts in `rankers/glacier/`. The records are in this directory, and
the downloads and large outputs in `build/rankers/glacier/`.

## Getting GLACIER

- **Weights:** `glacier_msg.ckpt` (54 MB) from Zenodo record 23303289 (MIT), fetched with aria2c. Its md5
  `66bb00aaa652a21cca94e254b38554e5` was checked, and its sha256 `f43322c7…` equals MIST's `artifacts.json`. It sits
  in `build/rankers/glacier/downloads/zenodo_23303289/`.
  - It loads with `torch.load(..., weights_only=True)`.
  - The file holds `state_dict`, `hyper_parameters` (plain types only), the Lightning version 1.9.5, epoch 35 and the
    `checkpoint_kind` "glacier_inference_release".
  - It loads strictly: 0 missing and 0 unexpected keys.
- **Training data:** MassSpecGym, not NIST.
  - MIST's `artifacts.json` names the file "msg-glacier: GLACIER MassSpecGym checkpoint".
  - ms-pred's `configs/glacier/joint_train_msg.yaml` trains on `dataset-name: [msg]` with MassSpecGym's
    `split.tsv`.
  - The checkpoint's hyper-parameters differ from that config (3 intensity-decoder layers against 4), so the exact
    folds used cannot be proven.
  - The host allows MassSpecGym-trained GLACIER (`other_data.md`, section 3).
- **Code:** MIST's GLACIER compatibility implementation (github.com/coleygroup/MIST at `48e339be`,
  `src/mist/glacier/`), which matches these release checkpoints, and the ms-pred pieces it imports
  (github.com/coleygroup/ms-pred at the pinned `708148c2a8eb0c32120644436fefd2fe90cd2214`).
  - The code was read before anything was run. It is vendored with torch, numpy, scipy and RDKit only: no ms-pred,
    DGL, torch_scatter or Lightning, and no new dependency.
  - DGL appeared only in the random-walk positional encoding, which now gets the same edge arrays directly.
  - `torch_scatter.scatter(sum)` became `index_add_`.
  - The MAGMa engine, of which inference reads only per-atom symbols, hydrogens and masses, is `_chem.AtomTable`.
  - The licences are shipped (`LICENSE-MIST.txt`, `LICENSE-ms-pred.txt`, `LICENSE-Graphormer.txt`, all MIT), and
    each module's header names its source file and revision.
- **Sanity, with no reference implementation runnable here** (`sanity.json`): 50 tier-2 molecules, each answer
  against 9 same-composition rivals, using the first [M+H]+ spectrum. The answer's within-group AUC is 0.854 and it is
  top 1 in 56 % of cases, against 0.5 and 10 % at random. These molecules are mostly MassSpecGym molecules, so the
  numbers are flattered (the clean reading below is lower).
- **Timing** (`timing.json`): 0.03 to 0.07 s per simulation up to 50 heavy atoms, on 4 threads.

## The scorer and its choices

- **Candidates:** the first 40 keys in S4's order whose heavy-atom composition occurs at least twice among them.
  - This is the one value that depends on the keys' order (which candidates are simulated). The benchmark tables and
    the prediction path both pass S4's order, so it cannot skew.
  - All 100 candidates would have needed about 1.16 million simulations on the benchmark with each spectrum's energy,
    against 0.22 million for the first 40 at one energy.
- **Adducts:**
  - [M+H]+ is simulated directly.
  - [M+NH4]+, [M−H2O+H]+ and [M−2H2O+H]+ are compared with the [M+H]+ simulation, below the [M+H]+ ion (or the
    precursor) minus 1.5 Da.
  - [M+Na]+ is simulated as [M+Na]+ and kept as a column of its own.
  - [M+K]+ and negative spectra get no value.
- **Energy and instrument:** a fixed 35 eV, instrument QTOF.
- **Comparison:** cosine of sqrt intensities. Peaks are matched one to one within max(0.01 Da, 15 ppm). The measured
  spectrum keeps its 60 strongest peaks above 0.5 % of the base peak, and the simulation its 100 strongest peaks
  below the cut.
- **Columns:** `glacier_cos` (the mean over the [M+H]+-family spectra), `_max`, `_rank`, `_gap`, `_z` within the
  simulated formula group, `glacier_n`, and `glacier_na_cos`.

The energy and the proxies were chosen with `rankers/glacier/policy.py` (`policy_t2.json`): 81 leakage-clean tier-2
molecules, each answer against up to 9 rivals of its group among the first 40. Within-group AUC of the mean cosine:

| policy | all spectra | [M+H]+ (63) | [M+NH4]+ proxy (23) | [M+Na]+ (17) | [M−H2O+H]+ proxy (8) |
|---|---|---|---|---|---|
| each spectrum's own energy (merged embedding if none) | 0.744 | 0.762 | 0.696 | 0.540 | 0.514 |
| merged embedding always | 0.709 | 0.728 | 0.686 | 0.624 | 0.542 |
| 20 eV | 0.782 | 0.782 | 0.732 | 0.555 | 0.639 |
| **35 eV (chosen)** | **0.787** | 0.799 | 0.722 | 0.539 | 0.611 |
| 50 eV | 0.781 | 0.802 | 0.679 | 0.711 | 0.653 |

- A fixed energy beat the spectra's own (tier 2's energies come from many instruments).
- It also needs one simulation per candidate and adduct.
- The [M+NH4]+ proxy carries signal.
- The water-loss proxy and [M+Na]+ are too small to judge. Na is kept apart so that it cannot dilute the [M+H]+
  cosine.

Simulations are run one pair at a time (batch 1), so a value never depends on the batch's composition. Each keeps its
256 strongest peaks. On the laptop they are cached by (SMILES, adduct, energy) under
`build/rankers/glacier/sim_cache/`; a cached value is exactly the computed one.

## Leakage

- **Script:** `rankers/glacier/leakage.py`, which writes `leakage.json` and `build/rankers/glacier/clean_ids.txt`.
- **Source:** MassSpecGym's labels and split table from the record's `msg_all.tar.gz`, md5 checked. Only
  `labels.tsv` and `splits/split.tsv` were extracted.
- **Scope: every fold (train, val and test) counts as seen.** The checkpoint does not record its folds, and its
  configuration is not the public one.
- **Rule:** a benchmark molecule is unclean when its metric key (`benchmark/scorer.py`: stereochemistry removed,
  RDKit canonical tautomer, InChIKey first block) equals that of any MassSpecGym SMILES (31,602 SMILES, 28,895 metric
  keys), or when its InChIKey first block equals one of theirs. The second condition added one molecule.
- **Counts:**
  - tier 1: 759 of 2,634 unclean, **1,875 clean**;
  - tier 2: 2,473 of 3,172 unclean, **699 clean**.
- **Why not MIST's list:** the sibling `ranker-mist`'s `build/rankers/mist/clean_ids.txt` covers MassSpecGym's train
  and val folds plus fingerprint and synthetic-set exclusions. That is not exactly GLACIER's training set, so it was
  not reused.

## The standard report (`report.md`, all molecules; `report_clean.md`, `--keep-ids` clean)

Primary column `glacier_cos`. The values exist for the first 40 candidates whose formula group has two or more members
there. Coverage is 37.5 % of tier-1 rows, and 24 % of clean tier-2 rows, which have more negative and other-adduct
spectra. Ordered alone, the 40 are re-ranked and the rest keep S4's order behind them.

Tier 1, class 2, would-be A+B:

| reading | clean (865 molecules) | all molecules (1,624) |
|---|---|---|
| `glacier_cos` alone, MRR@25 | 0.599 (S5 0.757, contrastive 0.659) | 0.594 |
| within-formula MRR | 0.679 (contrastive 0.734, S5 0.823) | 0.654 |
| S5's near misses: prefers the answer | **70.7 %** of 256 | 68.9 % of 376 |
| S5's near misses: prefers S5's first guess | 19.1 % | 21.5 % |
| S5's near misses: no value | 9.4 % | |
| right where S5 is wrong (answer listed) | **38.3 %** | 36.4 % |

On the clean regrouped would-be-B molecules (315), `glacier_cos` alone scores 0.459 against S5's 0.174. The two sets
read alike: on these molecules the leakage was not what carried GLACIER.

## The stacked test (leakage-clean molecules only, the user's rule)

- **Run:** `rankers/stack.py --scorers frag2 glacier --keep-ids build/rankers/glacier/clean_ids.txt --label frag2_glacier --export --register`.
- **Records:** `stack.md` and `stack.json` here, which are copies of `results/rankers/frag2_glacier/`.
- **Training set:** tier 2's 699 clean molecules. The reading is on tier 1's 1,875 clean molecules.
- **The control:** the same procedure with frag2 alone on the same molecules (`frag2_clean`,
  `stack_frag2_clean.md`, copied from `results/rankers/frag2_clean/`). It separates GLACIER's gain from the change of
  training set. The base refit on the 699 molecules (0.3392 at 20/40/40) is close to S5 shipped (0.3412).

| tier 1, clean (1,875) | class 1 | class1_k1 | class 2 | 20/40/40 |
|---|---|---|---|---|
| frag2 + glacier | 0.6429 | 0.6422 | **0.6335** | **0.3820** |
| frag2 alone (frag2_clean) | 0.5930 | 0.5930 | 0.5771 | 0.3494 |
| base refit | 0.5806 | 0.5796 | 0.5578 | 0.3392 |
| S5 shipped | 0.5825 | 0.5800 | 0.5618 | 0.3412 |

| paired, tier 1 clean | class 1 | class 2 | 20/40/40 |
|---|---|---|---|
| frag2 + glacier − S5 shipped | +0.0604 [+0.0507, +0.0701] | **+0.0717 [+0.0615, +0.0815]** | +0.0407 [+0.0350, +0.0463] |
| frag2 + glacier − base | +0.0623 [+0.0527, +0.0723] | +0.0757 [+0.0663, +0.0856] | +0.0427 [+0.0373, +0.0484] |
| frag2_clean − S5 shipped | +0.0105 [+0.0039, +0.0169] | +0.0153 [+0.0084, +0.0217] | +0.0082 [+0.0044, +0.0118] |

- **GLACIER's own gain** (frag2 + glacier − frag2_clean, the same molecules, so the paired mean): class 1 +0.050,
  class 2 **+0.056**, 20/40/40 +0.033. stack.py does not pair two stacked models, so these carry no interval.
- **Tier 2, out of fold, 20/40/40:**
  - frag2 + glacier: 0.4396, against the base's 0.4227 (+0.0169 [+0.0087, +0.0246]);
  - frag2_clean: 0.4338.
  - GLACIER's gain on tier 2 is therefore only about +0.006. Tier 2's clean molecules come from other instruments,
    and only 24 % of their rows have a value.
- **Groups, 20/40/40 (frag2 + glacier against S5 shipped):**
  - would-be A (538): +0.0273 [+0.0186, +0.0366];
  - would-be B (327): +0.0427 [+0.0290, +0.0568] (class 2: 0.784 against 0.698).
- **The regrouped would-be-B molecules (315):** 0.2723 against S5's 0.1738, **+0.0985 [+0.0777, +0.1210]**
  (frag2_clean: 0.2166, +0.0429).

## End to end and the skew check

`benchmark/baselines.py --methods merge_rerank_frag2_glacier ... --tiers 1 --processes 4` covers all 2,634 tier-1
molecules. Its `skew_t1.json` (a copy of `results/rankers/frag2_glacier/skew_t1.json`) finds **0 molecules differing
on all five conditions**:

| condition | end to end = tables |
|---|---|
| class1 | 0.7024 |
| class1_k1 | 0.6907 |
| class1_k3 | 0.6882 |
| class1_k10 | 0.6927 |
| class2 | 0.6971 |

These all-molecule numbers include the 759 molecules GLACIER may have seen, so they are not a clean reading. The run
computed no simulation: they came from the cache the score tables filled (220,660 simulations).

## The re-cleaning fix (rankers-harness `9aa8e66`, merged as `591839c`)

The harness now gives scorers rows already cleaned on every path. The first versions of frag2 and glacier ran
`clean.peaks` again (and normalised the adduct). Version 2 of both takes the rows as they are, and has tests for it.

Every score table of both scorers was rerun, then the reports, both stacked tests, the export, the end-to-end run and
the skew check. Every reading above is version 2's. They match version 1 to the fourth decimal, except the regrouped
would-be-B reading, 0.2723 against 0.2724.

## Kaggle submission 2: `merge_rerank_frag2_glacier`

All the steps below were run while holding the lock (`rankers/kaggle_lock.py`). The lock was taken after
`ranker-mist` released it, and released after the record.

- **The dataset:** `mass-spec-glacier` version 1, from `build/rankers/glacier/kaggle_dataset/`: the checkpoint,
  hard-linked from the download, and a README with its provenance and MIT licence. It is declared in the variant's
  `kaggle` block (`predict/merge_params.json`).
- **The dry run:** `PYTHON_CPU_COUNT=4 deploy.kaggle dry-run --methods merge_rerank_frag2_glacier` passed
  (`results/kaggle/dry_run.json`). It wrote a valid submission for the 400 placeholder molecules in 459.3 s, with
  placeholder MRR **0.99125** (hit@1 0.9825, hit@25 1.0), at or above the 0.99 rule.
  - GLACIER found the checkpoint through the Kaggle input path.
  - It ran 14,923 simulations in 322.5 s on 4 CPUs (21.6 ms each), with no disk cache.
- **CPU, not GPU.** Kaggle's 4 CPUs were 6 to 20 times slower than this laptop on earlier stages (frag2 6 times, S5's
  stages 10 to 20). At that rate GLACIER needs about 0.5 to 1.8 hours on the placeholder's 400 molecules, and the whole
  kernel 1 to 2.5 hours. That is well inside the 6 hours above which a GPU is allowed, so the variant's `kaggle.gpu`
  is false.

- **Upload and push:** `mass-spec-code` version 6, then kernel **version 13**, pushed at 08:29 UTC. It ran in 3,513 s
  on Kaggle's 4 CPUs: 1,127 s for the windows, 1,935 s for GLACIER (14,921 simulations, 129 ms each, 6 times the
  laptop's 21.6 ms), and 49 s for frag2.
- **Submission:** **57903641**, the fourth of the team that UTC day. Message: "merge_rerank_frag2_glacier: S5
  (merge_rerank) with frag2's 22 fragment features and GLACIER's simulated-spectrum cosines (MassSpecGym checkpoint,
  top 40 same-formula candidates, 35 eV) in the re-ranker; trees trained on GLACIER-leakage-clean molecules (kernel
  v13, commit 692a099)".
- **Public score: 0.342, against submission 1's 0.325 (+0.017)** and S5's 0.280 (+0.062), the project's best.
- **Records:** `results/kaggle/v13/`, `results/kaggle/submissions.csv`, and the v13 row and reading in
  `results/kaggle/README.md`.
- **Reading:** GLACIER adds in the expected direction but less than clean tier 1 predicts (about +0.025 or more), and
  the +0.017 is below the board's 0.03 noise floor.
  - Tier 2's out-of-fold gain (+0.006) had warned that GLACIER helps the timsTOF tier more than the others.
  - The placeholder's MRR (0.99125 against frag2's 0.99625) shows GLACIER moving a few library leaders at cosine 1.0.

## Deviations

- **Candidate choice depends on S4's order.** The simulated candidates are chosen by S4's position (the first 40), so
  the scorer reads the keys' order. The brief offered this; benchmark and serving pass the same order.
- **No intervals for GLACIER's own gain.** `stack.py` does not pair two stacked models, so GLACIER's gain over
  frag2_clean is a difference of means on the same molecules, without an interval.
- **The leakage list is a conservative superset.** It counts all three MassSpecGym folds as seen.
- **Fixed energy.** The 35 eV setting ignores the spectrum's energy; it was chosen on 81 clean tier-2 molecules
  (`policy_t2.json`).
- **Dry-run CPU count.** The dry run was run with `PYTHON_CPU_COUNT=4`, as for submission 1.
- **No shared harness file changed by me.** rankers-harness `9aa8e66` was merged (`591839c`) as instructed.

## What I would do next

- **Simulate the right energy for timsTOF lists.** Merge simulations at the listed energies, or calibrate one energy
  per instrument on clean timsTOF molecules.
- **Cover more candidates.** Extend to all multi-member groups among the 100 on a GPU kernel; Kaggle CPU time is the
  limit, at 129 ms per simulation.
- **Guard the library leaders.** Keep leaders at cosine 1.0 first, as recorded for S5.
- **Fine-tune GLACIER on timsTOF and the other adducts.** That needs GPU training, which the laptop-only rule
  excludes.

