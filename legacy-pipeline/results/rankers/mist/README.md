# The mist scorer: MIST 2026 (msg_aug) beside S5

Branch `ranker-mist`, built 1 to 2 November 2026 on the rankers harness (`rankers/README.md`). A spectrum-to-fingerprint
model independent of our contrastive ranker, the MIST 2026 release's checkpoint (Goldman et al., Nature Machine
Intelligence 5, 965–979, 2023; `coleygroup/MIST`, Zenodo 23303289, MIT), inference only, as a scorer of S4's first 100
candidates, stacked into S5's tree re-ranker and submitted once.

Every number below comes from a committed file of this directory or the script named next to it.

## What was built

- **`predict/scorers/mist/`**: the scorer (`__init__.py`) and the vendored inference code: `model.py` (ScaledMIST:
  the formula transformer and the fingerprint-unfolding decoder) and `featurize.py` (peak processing, subformula
  assignment, the Morgan-4096 fingerprint), from `coleygroup/MIST` at commit `48e339b`, read in full before anything of
  it ran, cut to the released checkpoints' configuration, with its MIT licence (`LICENSE.txt`, shipped in `code.zip`).
  Nothing was pip-installed from the download; checkpoints are read with `torch.load(..., weights_only=True)` only (all
  four load that way) and with `load_state_dict(strict=True)`. `thresholds.json` holds each checkpoint's bit threshold.
- **The columns** (all `mist_`): `cos` (cosine of the averaged predicted probabilities and the candidate's bits, the
  primary), `ll` (Bernoulli log-likelihood per bit), `tani` (Tanimoto of the thresholded prediction), `rank`, `gap`
  and `z` of `cos` within the 100, `frank` and `fz` within the candidate's formula group, `explained` (the share of
  the spectra's transformed intensity that subformulae of the candidate's formula explain) and `nspec` (usable
  spectra). `rank`, `gap` and `frank` are lower-is-better; the report orders every non-primary column higher-first,
  so their "alone" rows in `report*.md` are inverted and carry no meaning.
- **How it predicts.** MIST reads a spectrum as subformulae of a precursor formula (the CLS token is the formula, every
  fragment token a subformula of it), so **it has no formula-free mode**. Per molecule the scorer predicts once per
  distinct candidate formula among the 100: every usable spectrum is featurized under
  that formula, the spectra go through the model as one batch, and the probabilities are averaged over the spectra;
  each candidate is scored against the prediction made under its own formula, its fingerprint computed as MIST was
  trained (RDKit Morgan, radius 2, 4,096 bits, no chirality; `src/mist/data/atlas.py`). One forward pass per (molecule,
  formula) with the spectra in a canonical order keeps the tables and the prediction path bit-identical.
- **Scripts** (`rankers/mist/`): `leakage.py` and `synthetic_exposure.py` (what each checkpoint saw), `calibrate.py`
  (thresholds and a test-fold reading), `select.py` (the checkpoint and adduct choices), `checks.py` (the vendored
  code against upstream and the release's caches). Tests: `tests/test_rankers_mist.py`.

## The model (`checks.json`, `calibration.json`)

- The vendored model equals upstream's exactly on 256 MSG test rows for msg_noaug and msg_aug (largest absolute
  difference in `checks.json`, `vendored_vs_upstream_max_abs`).
- **The batched-inference mask.** `coleygroup/MIST` already adds the key-padding mask as −inf (the 0/1 bug of
  other_data.md 5.6 is the original `samgoldman/mist`'s); the vendored code keeps −inf and asserts a boolean mask.
  Batched rows padded to 11 tokens and the same rows run alone and unpadded agree to 4e-7 (msg_noaug) and 7e-6
  (msg_aug) at most (`checks.json`, `batched_vs_single_max_abs`), and a test fills the padding with garbage and gets
  the same output.
- **The featurization** reproduces the release's own compact test rows from its raw spectra (`checks.json`,
  `featurization`): the token count, ions and intensities on every MSG row checked and the formula tokens as a set on
  about 98 % of them (CANOPUS about 97 %); the rest are ties between equal intensities that upstream orders or cuts
  differently (and a few MoNA-sourced CANOPUS files).
- **Thresholds and a sanity reading** (`calibration.json`; the threshold matches the validation fold's on-bit total, as
  upstream's `calibrate_threshold`; spectrum-level Tanimoto on the release's test fold):

| checkpoint | threshold | test Tanimoto | test cosine | test spectra |
|---|---|---|---|---|
| mist_msg_noaug | 0.1104 | 0.185 | 0.409 | 17,556 |
| mist_msg_aug | 0.1879 | 0.433 | 0.629 | 17,556 |
| mist_canopus_noaug | 0.1099 | 0.462 | 0.632 | 819 |
| mist_canopus_aug | 0.2043 | 0.538 | 0.704 | 819 |

## Leakage (`leakage.json`; `build/rankers/mist/clean_ids.txt`)

MIST's checkpoints were trained on MassSpecGym (MSG) or NPLIB1 (CANOPUS), whose molecules overlap our benchmark's.

- **Real folds** (`rankers/mist/leakage.py`): a checkpoint saw the structures of its release's train and val split
  rows (`data/msg_all/splits/split.tsv`: 194,119 train and 19,429 val spectra, 28,432 SMILES;
  `data/canopus_all/splits/source_splits/canopus_hplus_100_0.tsv`: 6,810 and 401, 6,417 SMILES; checked to be exactly
  the rows of the release's compact train and val caches). A benchmark molecule is seen when its metric key
  (`benchmark/scorer.py`) is the metric key of a seen SMILES, or its InChIKey first block that of a seen row.
- **Synthetic spectra** (`rankers/mist/synthetic_exposure.py`): the `_aug` checkpoints also trained on GLACIER
  spectra whose cache stores no identifiers, only target fingerprints. MSG-aug's "refined 4M" molecules are
  MassSpecGym's `MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv` (downloaded, sha256-checked): it holds
  3,922,527 SMILES, exactly a twentieth of the cache's 78,450,500 rows plus the 40 it dropped, and 94.5 % of the
  582,024 distinct fingerprints in the archive's first 40 parts (its first 100 MB) are fingerprints of that list's
  SMILES as written; the rest are the release's "refined" forms (charged and explicit-hydrogen SMILES are
  under-represented among the matches). So exposure is read on fingerprints and on identity: a molecule counts as
  seen by msg_aug when its fingerprint is a fingerprint of the list, or its InChIKey first block or metric key is the
  first block of a list SMILES (the first block ignores protonation and InChI's mobile hydrogens). The real MSG folds
  are read on fingerprints as well for the chosen list. CANOPUS-aug's 2M random PubChem molecules (excluding CANOPUS
  val and test) were not determined (its archive is 2.3 GB; it was not chosen).
- **The chosen checkpoint's clean list**, `build/rankers/mist/clean_ids.txt` (header says how it was made):

| tier | molecules | seen by MSG train/val (keys) | + by fingerprint | in the 4M list | **clean for msg_aug** |
|---|---|---|---|---|---|
| 1 | 2,634 | 706 | 715 | 487 | **1,477** |
| 2 | 3,172 | 2,334 | 2,361 | 312 | **622** |

  (CANOPUS folds: tier 1 324 seen, 2,310 clean; tier 2 978 and 2,194.) The user's rule: the report and the stacked
  re-ranker are read and trained on these molecules only; tier 2's clean set is a fifth of tier 2, so the stacked
  model trains on 622 molecules where S5 trained on 3,172.

## The checkpoint (`select_checkpoints*.md`)

The four checkpoints, each column alone ordering S4's first 100, on class-2 molecules that no checkpoint saw in its real
folds and (strict) that are outside the 4M list too: 521 tier-2 molecules and 457 tier-1 would-be-A+B ones.

| checkpoint (`mist_cos`) | t1 would-be A+B MRR | hit@1 | within-formula | t2 MRR | hit@1 |
|---|---|---|---|---|---|
| mist_msg_noaug | 0.062 | 0.026 | 0.168 | 0.162 | 0.096 |
| **mist_msg_aug** | **0.438** | **0.300** | **0.553** | **0.377** | **0.257** |
| mist_canopus_noaug | 0.149 | 0.066 | 0.260 | 0.228 | 0.127 |
| mist_canopus_aug | 0.366 | 0.236 | 0.461 | 0.303 | 0.175 |
| S4 (reference) | 0.672 | 0.551 | | 0.549 | 0.411 |

**Chosen: `mist_msg_aug`**, with `mist_cos` as the primary column (it reads above `ll` and `tani` for msg_aug). The
real-only checkpoints barely beat a random order of the 100 on tier 1 (0.034 in `results/merge/README.md`): they do
not separate the window's isomers. The order is the same on the looser clean set (`select_checkpoints.md`).

## The adducts (`select_adducts.md`, `select_dilution.md`)

The released checkpoints know two ion tokens, [M+H]+ and [M+Na]+ (the caches and the synthetic spectra hold only
those; in msg_aug the other adduct tokens' input weights are exactly 0, `checks.json`, `adduct_input_weight_norms`). Negative mode: MIST has no negative ion, so negative
spectra are excluded. The other positive test adducts, read on msg_aug's clean class-2 molecules with only that
adduct's spectra (MRR of `mist_cos` alone):

| adduct | t2 molecules | read through [M+H]+ / [M+Na]+ (chosen) | native (own mass, untrained token) | used next to the other spectra vs dropped |
|---|---|---|---|---|
| [M+NH4]+ (as protonated subformulae of M) | 141 | 0.283 | 0.078 | 0.230 vs 0.221 |
| [M-H2O+H]+ (as protonated subformulae of M) | 56 | 0.170 | 0.135 | 0.164 vs 0.143 |
| [M-2H2O+H]+ (the same) | 9 | 0.026 | 0.010 | 0.077 vs 0.082 (8 molecules) |
| [M+K]+ (K's mass, the [M+Na]+ token) | 87 | 0.077 | 0.088 | 0.163 vs 0.179 |

So NH4 and the water losses are read through [M+H]+, and **[M+K]+ is a fallback** used only when a molecule has no
other usable spectrum (alone it carries little; next to others it dilutes them; potassium adducts are known to
fragment poorly). Coverage (`checks.json`, `coverage`): the molecules without a usable spectrum (negative mode only)
get NaN and `nspec` 0; the score tables' NaN share of `mist_cos` is 0.7 % on tier 1 and 11.5 % on tier 2.

## The standard report (`report.md`, `report_clean.md`)

Tier 1 class 2, the would-be A+B molecules, `mist_cos` alone ordering S4's first 100:

| reading | all molecules (1,624) | **clean (476)** |
|---|---|---|
| MRR@25 (S5, contrastive) | 0.603 (0.805, 0.621) | **0.447** (0.727, 0.645) |
| hit@1 | 0.506 | **0.313** |
| within-formula MRR (S5, contrastive) | 0.683 (0.858, 0.678) | **0.560** (0.800, 0.724) |
| S5's near misses: prefers the answer to S5's first guess | 0.678 of 376 | **0.643 of 154** |
| right at rank 1 where S5 is wrong (answer listed) | 0.298 | **0.188** |

- Leakage matters: on the clean molecules MIST alone drops from 0.603 to 0.447 MRR. Read the clean column.
- **MIST disagrees with S5 where S5 is weakest.** In S5's near misses (the answer listed, another candidate first) MIST
  scores the answer above S5's first guess in 64 % of the clean ones (the contrastive score mostly prefers the wrong
  one there, by the brief's failure analysis); and on the regrouped would-be-B molecules (answers as
  tier-B rows) MIST alone reads 0.359 against S5's 0.165 (clean, 212 molecules).
- Within a formula MIST is below the contrastive model on clean molecules (0.560 against 0.724): it is a second
  opinion, not a replacement.
- Hard groups (clean, would-be A+B): undocumented answers 0.367 (S5 0.677), NP-likeness > 2 0.376 (S5 0.552), single
  spectrum 0.342 (S5 0.571); MIST is right at rank 1 for 17 %, 8 % and 22 % of their S5 misses.

## The stacked test (`stack.md`, `stack.json`)

S5's procedure (rank:ndcg, 2:1, variant A, depth 4, min_child_weight 10) with the ten `mist_` columns appended, trained
on tier 2's 622 clean molecules and read on tier 1's 1,477 clean ones (`--keep-ids build/rankers/mist/clean_ids.txt`);
paired differences with 95 % intervals:

| reading | stacked − S5 shipped | stacked − base (same molecules, S5's features) |
|---|---|---|
| tier 1, 20/40/40 | **+0.0063 [+0.0028, +0.0097]** | +0.0053 [+0.0022, +0.0086] |
| tier 1, class 2 | **+0.0103 [+0.0041, +0.0165]** | +0.0085 [+0.0028, +0.0147] |
| tier 1, class 1 | +0.0109 [+0.0053, +0.0167] | +0.0094 [+0.0039, +0.0146] |
| would-be A (253), 20/40/40 | +0.0028 [−0.0042, +0.0100] | +0.0107 [+0.0028, +0.0191] |
| would-be B (223), 20/40/40 | +0.0096 [−0.0016, +0.0209] | +0.0137 [+0.0033, +0.0253] |
| **regrouped would-be B (212), class 2** | **+0.0257 [+0.0125, +0.0395]** | +0.0223 [+0.0123, +0.0336] |
| tier 2 out of fold, 20/40/40 | | −0.0038 [−0.0094, +0.0016] |

The gain is real but small on tier 1, and absent on tier 2's out-of-fold reading, where the 622 clean molecules are
few and 24 % of their rows have no MIST value (`report_clean.json`, coverage 0.761). The exported model (`predict/rerank_model_mist.json`, 396 rounds)
is the one shipped: trained on the clean molecules only, as the rule says.

## End to end and the skew check (`skew_t1.json`)

`benchmark/baselines.py --methods merge_rerank_mist --pool build/pool/pool.parquet --pool-tiers AB --label-suffix
@poolAB --tiers 1 --processes 4` (`results/benchmark/merge_rerank_mist@poolAB_t1_*.scores.json`, the run record
`results/rankers/runs_merge_rerank_mist.json`: 1,067 s, of it 679 s in the mist scorer over the six conditions on 4 torch threads, most of it the first, while the laptop carried other jobs),
then `rankers/skew.py --method merge_rerank_mist --tier 1`:

| tier 1, all molecules | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 |
|---|---|---|---|---|---|---|
| merge_rerank_mist end to end | 0.6630 | 0.6491 | 0.6444 | 0.6523 | 0.6552 | 0.0113 |
| the tables, the same exported model | 0.6630 | 0.6491 | 0.6444 | 0.6523 | 0.6552 | |
| S5 end to end (`merge_rerank@poolAB`) | 0.6589 | 0.6444 | 0.6385 | 0.6469 | 0.6479 | 0.0104 |

**0 molecules differ** on every condition (`skew_t1.json`, `pass: true`): the prediction path computes the scorer's
columns exactly as the tables do. (These end-to-end numbers cover every tier-1 molecule, leaky ones included; the
clean reading is the stacked test above.)

## Kaggle (`results/kaggle/v12/`, `results/kaggle/README.md`, `results/kaggle/dry_run.json`)

Exactly one submission, made under the lock (07:15 to 08:19 UTC on 2 November; the third of the team's that UTC day):

- **Packaging.** The checkpoint (`mist_msg_aug.ckpt`, 289 MB, md5 `3e92179…`) is the private dataset
  `mass-spec-mist` v1, declared in the variant's `kaggle` block; the code (`predict/scorers/mist/`, the licence and
  `thresholds.json`, `rerank_model_mist.json`) went into `mass-spec-code` v5 by `build-code` at `629e081`. torch comes
  from Kaggle's image (2.11.0); nothing new is installed.
- **Dry run** (`dry-run --methods merge_rerank_mist` with `PYTHON_CPU_COUNT=4`, so the notebook used 4 processes and 4
  torch threads as on Kaggle): a valid submission for the 400 placeholder molecules in 159.5 s, the mist scorer 21.4 s
  of it; **placeholder MRR 0.995** (hit@1 0.99; S5's dry run read 0.9975), at or above the 0.99 rule.
- **CPU, not GPU.** At the 10 to 20× slowdown of the S5 stages the scorer would take 4 to 7 minutes on Kaggle's 4 CPUs
  and the kernel well under an hour; it took 113.8 s and 1,654 s in all (kernel v12). No GPU was needed.
- **Submission 57900406** ("merge_rerank_mist: S5 (merge_rerank) with the mist scorer's 10 features in the re-ranker
  (MIST 2026 msg_aug fingerprint predictions; trees trained on leakage-clean molecules; kernel v12, commit 629e081)"):
  **public score 0.285, new − S5 = +0.005**, as small as the clean tier-1 reading (+0.006) and inside the noise floor.
- **The kernel fed the scorer raw spectra.** v12 ran before the harness fix 9aa8e66 (rankers-harness): on Kaggle the
  extra scorers got test.parquet's raw rows, while the benchmark's query rows, and so the score tables and the trees,
  are cleaned (clean.peaks and the adduct vocabulary). The mist scorer uses `MoleculeInput.rows` as given and does not
  clean them; it applies only MIST's own featurization (merging at four decimals, the precursor filter, square-root
  intensities, the 60 most intense peaks, subformula assignment). So the submitted kernel read differently prepared
  spectra than the tables; the cost is not measured. After the merge of the fix every path gives the scorer cleaned
  rows, and the scorer needs no change.

## Deviations and incidents

- **The download budget was exceeded once, by accident.** Fetching the first 100 MB of `msg_synthetic.tar.gz` (to test
  where its molecules come from) with aria2c and a `Range` header fetched the whole 12 GB archive instead (aria2c
  splits the file into its own ranges and ignored the header); it landed in the session's scratch directory in about
  three minutes. It was cut to its first 100 MB and deleted at once, nothing beyond the first 100 MB was read, and the
  space was freed. Network transfer in all was therefore about 15 GB against the 10 GB
  budget; what is kept is 1.7 GB under `build/rankers/mist/downloads/` (the four checkpoints, 1.16 GB, and the
  release's label, split and compact files) plus the hard-linked checkpoint of the Kaggle dataset; MassSpecGym's 4M list
  (1.25 GB) was deleted once its fingerprints and InChIKey first blocks were cached under `build/rankers/mist/leakage/`.
- **h5py, outside the project.** Reading the release's HDF5 spectra for the featurization check needed h5py, which the
  project does not have; it was installed from PyPI into a throwaway venv in the session's scratch directory, used
  once (`rankers/mist/checks.py dump`), and is not a dependency. The extracted HDF5 files (2.7 GB) were deleted after
  the check.
- **Upstream code was run once**, after it was read in full, only to compare the vendored model with it
  (`checks.py`); nothing from the download is imported by the scorer.
- **CANOPUS-aug's synthetic molecules** (2M random PubChem molecules) were not determined; it was not chosen.
- **The adduct readings were chosen on clean benchmark molecules** of both tiers (two readings per adduct and one
  fallback rule; small groups, e.g. 87 tier-2 molecules for [M+K]+), a mild selection on the data the report reads.
- **No shared harness file was changed** (`rankers/*.py`, `predict/rerank.py`, `predict/run.py`, `deploy/*`,
  `benchmark/baselines.py`); `predict/merge_params.json` gained the variant through `stack.py --register` and its
  `kaggle` block by hand.

## What next

- **More training rows for the stack.** The clean rule leaves the trees 622 tier-2 molecules; MIST's columns are
  learned from few examples (tier 2's out-of-fold reading does not move). Re-weighting, or a leakage-free tier built
  from library molecules outside MSG and its 4M list, would let the trees learn how much to trust MIST.
- **Use MIST before the cut to 100.** Its signal is strongest where S4's order is weakest (the regrouped would-be-B
  molecules, S5's near misses); scoring the whole 10 ppm window, or letting MIST promote candidates into the first 100,
  reaches answers the re-ranker never sees.
- **Formula-level evidence.** `mist_explained` is a subformula check per formula; a proper formula ranker (SIRIUS-like
  scoring of the precursor formula) could feed the same trees.
- **Negative mode** has no MIST model; a negative-mode spectrum-to-fingerprint model would cover the rest.
