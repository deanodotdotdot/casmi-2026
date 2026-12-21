# frag2: fragment evidence against same-formula rivals (1 to 2 November 2026)

Branch `ranker-isomer`, made from `rankers-harness` (`36771a8`). The scorer is `predict/scorers/frag2.py`, with its
tests in `tests/test_frag2.py` and the loss table in `predict/scorers/frag2_losses.json`. The scripts are in
`rankers/frag2/`, the records in this directory and the large outputs in `build/rankers/frag2/`.

## What was built and why

S5's near misses are mostly a same-formula isomer put first, and the contrastive score prefers the wrong isomer. S5's
fragment check (`predict/fragments.py`) gives every isomer nearly the same explained share, because their bond-cut
fragments overlap. frag2 keeps that fragment enumeration but changes four things:

- **It tags every fragment with how it was made.** One acyclic cut is kind 1, a ring opening (two cuts in one ring)
  kind 2, two acyclic cuts kind 3.
- **It keeps the single cleavages.** Each acyclic bond is stored with its two sides, so that cleavage coverage can be
  measured.
- **It counts the functional groups behind the diagnostic neutral losses.** These come from SMARTS and from the
  glycosidic residues (hexose, deoxyhexose, pentose, uronic acid).
- **It compares each candidate with its formula group,** the candidates of its heavy-atom composition among the
  molecule's 100. Peaks every isomer explains carry no information; the ones only some explain do.

The matching is done in one vectorised pass per molecule and spectrum over all candidates. Version 1 (submission 1)
cleaned each row itself with `clean.peaks`. Version 2 takes the rows as the pipeline cleaned them, following
rankers-harness `9aa8e66`; see "Deviations and notes".

The 22 columns (the module docstring has the exact definitions):

| column | what it measures |
|---|---|
| `explained` | sqrt-intensity share of the peaks explained by a fragment ion (hydrogen shifts −1..1) |
| `weighted` | the same with each peak weighted by its best explanation: kinds 1 and 2 count 1, kind 3 counts 0.5 |
| `disc` | explained share with each peak weighted by idf = log(\|G\| / members of the group explaining it) |
| `cover`, `cover_w` | share of the candidate's observable single cleavages with a side's ion observed (`cover_w`: weighted by peak strength) |
| `precision` | share of the candidate's distinct fragments in the spectrum's fragment region that match a peak |
| `llr` | per-peak likelihood ratio of "this structure" against "its ions fall at random", given the density of its ions |
| `votes` | share of spectra where the candidate's `disc` is the group's best |
| `loss` | share of the observed diagnostic losses' strength the candidate's groups can account for |
| `loss_nb` | naive-Bayes loss score: summed log-likelihood ratios, answer against rival, of "can lose L" given that L is or is not observed |
| `n_frag`, `group_n` | log1p of the fragments in range; the formula group's size among the 100 |
| `*_rank`, `*_gap` | rank (lower is better) and gap to the best other member, within the formula group, for `weighted`, `precision`, `cover_w`, `llr` and `loss_nb` |

The losses are H2O, CO2, CO, CH3•, CH4O, NH3, C2H2O, HCOOH, hexose 162.0528, deoxyhexose 146.0579, pentose 132.0423,
uronic acid 176.0321, SO3, HPO3 and C3H9N. A loss is observed when a peak sits at a reference ion minus the loss. The
reference ion is the precursor, plus [M+H]+ for [M+NH4]+ and [M−H]− for formate and chloride adducts. Ions are
adduct-aware: Na+ or K+ stays on the fragments of [M+Na]+ and [M+K]+, negative spectra are deprotonated. Per-spectrum
values are averaged over the molecule's spectra, and `votes` is the vote across collision energies.

## Feature choices and their single-feature readings

The settings were chosen on tier 2 class 2 and read on tier 1, as the project always does.

- **Script:** `rankers/frag2/explore.py`. Each column orders the 100 alone.
- **Measures:** within-group AUC (the chance the answer beats a random same-formula rival), MRR among same-formula
  rivals (ties broken by S4's position), and the "hard pairs" (answer against each same-formula rival that S5 ranks
  above it).
- **Records:** round 1 is `explore_t2_v1.json`, round 2 is `explore_t2_v2.json`.

Tier-2 within-group AUC for the first draft's settings and the changes tried:

| setting | explained | weighted | disc | cover |
|---|---|---|---|---|
| first draft (15 ppm / 10 mDa, shifts ±2) | 0.748 | 0.777 | 0.721 | 0.748 |
| 20 ppm | 0.748 | 0.777 | 0.720 | 0.747 |
| 10 ppm / 5 mDa | 0.751 | 0.779 | 0.726 | 0.749 |
| 20 peaks / 80 peaks (default 40) | 0.749 / 0.747 | 0.776 / 0.776 | 0.723 / 0.714 | 0.748 / 0.746 |
| every kind weighted 1 | 0.748 | 0.760 | 0.721 | 0.748 |
| ring openings 0.5 | 0.748 | 0.767 | 0.721 | 0.748 |
| shifts ±1 weighted 0.5, ±2 0.25 | 0.748 | 0.766 | 0.721 | 0.748 |
| shifts ±1 only | 0.758 | 0.772 | 0.732 | 0.754 |
| **10 ppm / 5 mDa, shifts ±1 (chosen)** | **0.762** | 0.776 | **0.738** | 0.753 |

S5's own `frag_explained_mean` scores 0.740 on the same reading.

Round 2 (the chosen setting) also read the new columns on tier 2:

| column | AUC | hard pairs: prefers the answer / the rival |
|---|---|---|
| `weighted` | 0.776 | 0.463 / 0.320 |
| `cover_w` | 0.758 | 0.455 / 0.278 |
| `precision` | 0.786 | 0.544 / 0.324 |
| `llr` | 0.776 | 0.519 / 0.380 |
| `disc` | 0.738 | 0.449 / 0.324 |
| S5's `frag_explained_mean` | 0.740 | 0.444 / 0.391 |

There are 5,693 hard pairs, on the in-sample tier 2.

Dropped after round 2:
- `unique`: peaks only one member explains. It is almost always 0, so it ties.
- a linear idf and an E-weighted idf: no better than `disc`.
- `loss_miss`: replaced by `loss_nb`.
- the z-scores: kept only rank and gap, to keep the column count at 22.

**Diagnostic losses** (`rankers/frag2/losses.py`, `losses_t2.json`; a loss counts as observed at any strength, within
twice the peak tolerance). The table gives the share carrying the group when the loss is observed, answer against
same-formula rival, on tier 2:

| loss | answer | rival |
|---|---|---|
| H2O | 0.726 | 0.596 |
| CO2 | 0.593 | 0.390 |
| CH3 | 0.680 | 0.511 |
| CH4O | 0.813 | 0.538 |
| NH3 | 0.410 | 0.280 |
| C2H2O | 0.224 | 0.081 |
| hexose | 0.542 | 0.299 |
| pentose | 0.240 | 0.083 |
| uronic acid | 0.208 | 0.064 |

- The public notebook's table points the same way but is stronger (H2O .85 vs .64, CO2 .71 vs .42, hexose .64 vs
  .40); their group definitions are not known here.
- CO is not diagnostic (0.368 vs 0.346).
- The log-likelihood ratios fitted on these counts are `predict/scorers/frag2_losses.json`.

## The standard report (`report.md`, primary `frag2_precision`)

Tier 1, class 2, would-be A+B (1,624 molecules; S5 0.805, S5 within-formula 0.858):

| column | alone MRR@25 | within-formula MRR |
|---|---|---|
| `precision` | 0.221 | 0.333 |
| `weighted` | 0.322 | 0.402 |
| `cover_w` | 0.265 | 0.383 |
| `llr` | 0.255 | 0.331 |

- **S5's 376 near misses:** `precision` scores the answer above S5's wrong first guess 58.8 % of the time, below it
  30.1 %, tie 11.2 %. The brief's reading of S5's own fragment feature was 52 % against 36 %.
- **Where S5 is wrong:** `precision` is right in 6.9 % of the molecules where S5 is wrong and the answer is listed.
- **The regrouped would-be-B molecules** (334; their answers moved to tier B, where S5's prior demotes them): the
  fragment columns alone beat S5. `weighted` scores 0.384 and S5 0.177. In 77.3 % of S5's 247 near misses there,
  `precision` prefers the answer.

The within-formula column of `report.md` breaks ties by S4's position. Rank columns are read there as if higher were
better, so their alone readings are the reverse of their real value.

## The stacked test (`stack.md`)

S5's re-ranker refit with the 22 columns appended (`rankers/stack.py --scorers frag2 --export --register`, S5's
setting, all molecules):

- **Tier 2, out of fold, 20/40/40:** 0.4674 against the base's 0.4608, +0.0066 [+0.0042, +0.0093].
- **Tier 1, stacked − S5 shipped** (the base refit equals S5 shipped):

| condition | stacked − S5 shipped |
|---|---|
| class 2 | **+0.0173 [+0.0127, +0.0225]** (0.6652 against 0.6479) |
| class 1 | +0.0094 [+0.0050, +0.0144] |
| class1_k1 | +0.0143 (0.6587 against 0.6444) |
| 20/40/40 | **+0.0088 [+0.0064, +0.0115]** (0.3997 against 0.3909) |

- **Groups, 20/40/40:**
  - would-be A +0.0070 [+0.0035, +0.0107];
  - would-be B +0.0182 [+0.0097, +0.0269] (class 2: 0.740 against 0.700);
  - np slice −0.0029 [−0.0095, +0.0035].
- **The regrouped would-be-B molecules (class 2):** **0.2529 against 0.1773, +0.0756 [+0.0588, +0.0929].**

The export is `predict/rerank_model_frag2.json`; it agrees with XGBoost's own predictions exactly (largest margin
difference 0). The variant is `merge_rerank_frag2` in `predict/merge_params.json`.

## End to end and the skew check

`benchmark/baselines.py --methods merge_rerank_frag2 --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB --tiers 1 --processes 4`
writes `results/benchmark/merge_rerank_frag2@poolAB_t1_*.scores.json` and `results/rankers/runs_merge_rerank_frag2.json`.

`skew_t1.json` compares that run with the tables' reading of the exported model. **0 molecules differ on all five
conditions:**

| condition | end to end = tables |
|---|---|
| class1 | 0.6682 |
| class1_k1 | 0.6587 |
| class1_k3 | 0.6536 |
| class1_k10 | 0.6574 |
| class2 | 0.6652 |

## Kaggle submission 1: `merge_rerank_frag2`

All the steps below were run while holding the lock (`rankers/kaggle_lock.py`), which was released after the record.

- **Code dataset:** `deploy.kaggle build-code --method merge_rerank_frag2`.
- **Dry run:** `PYTHON_CPU_COUNT=4 deploy.kaggle dry-run --methods merge_rerank_frag2` passed (`results/kaggle/dry_run.json`).
  It wrote a valid submission for the 400 placeholder molecules in 157.9 s, with placeholder MRR **0.99625** (S5's
  0.9975; hit@1 0.9925, hit@25 1.0). frag2 took 8.2 s.
- **Upload and push:** `mass-spec-code` version 3, then kernel **version 10**, pushed at 05:20 UTC. It ran in 1,751 s on
  Kaggle's 4 CPUs; frag2 took 37 s for the structures and 50 s in all for the scoring.
- **Submission:** **57897146**, before which there had been no submission that UTC day. Message: "merge_rerank_frag2: S5
  (merge_rerank) with the frag2 scorer's 22 same-formula fragment features in the re-ranker (kernel v10, commit
  b25d359)".
- **Public score: 0.325, against S5's 0.280 (+0.045)**, the project's best.
- **Records:** `results/kaggle/v10/`, `results/kaggle/submissions.csv`, and the v10 row and "The reading of 2 November
  2026" in `results/kaggle/README.md`.
- **The benchmark's expectation:** about +0.006 from class 1 and class 2 in tier A, plus 0.076 times the test's tier-B
  share. The board gave more: the regrouped would-be-B reading, where the documentation prior no longer carries the
  answer, is the benchmark's closest analogue of the hidden test.

## Deviations and notes

- **The second cleaning (version 1, submission 1).**
  - **What v1 did:** frag2 version 1 cleaned the rows it was given (`clean.peaks` and the adduct vocabulary). Its score
    tables and the exported `rerank_model_frag2.json` therefore saw double-cleaned benchmark spectra. A second pass
    changes 48 of 6,913 tier-1 spectra slightly.
  - **What kernel v10 saw:** the harness gave scorers test.parquet's raw rows, so frag2 cleaned them once. That is the
    same single cleaning the benchmark's query sets went through, but not the double cleaning the model was trained
    on. The spectra differed from training only in the cases where a second pass changes something.
  - **The effect, measured:** the submitted model read on the version-2 tables (single cleaning) against the version-1
    end-to-end run (double cleaning) gives **0 molecules with a different reciprocal rank on any of the five tier-1
    conditions** (`skew_t1_v2tables.json`).
  - **Version 2:** after rankers-harness `9aa8e66` (merged as `591839c`), version 2 takes the rows as they are
    (`80c593f`). Its score tables were rerun; `merge_rerank_frag2` and its model stay as submitted.

- **Score-table manifests.** The tier-1 score tables' manifests carry the commit `36771a8`: they were written before
  frag2 was first committed, while the module was still untracked. The code that wrote them is `dc1ec6d` apart from
  the docstring. The tier-2 and retier tables carry the same.
- **Tuning on tier 2.** The constants and the loss table were tuned on tier 2. Tier 2's out-of-fold stacked reading
  therefore holds a little in-sample information through `loss_nb`; tier 1 is clean of it.
- **Dry-run CPU count.** The dry run was run with `PYTHON_CPU_COUNT=4`, which makes `os.cpu_count()` 4 in the
  notebook. That keeps to the laptop's four-worker rule and mimics Kaggle's four CPUs.
- **Shared harness files:** none changed.

## What I would do next

- **Fit the loss table's rival rates within S5's top 5,** not over the whole group, since that is where the
  decisions are.
- **Add pairwise peak differences as losses:** sequential sugar losses and acyl chains.
- **Try a fragment-tree depth of three for ring systems** (flavonoid retro-Diels–Alder fragments are ring
  openings plus one more cut).
- **Feed per-adduct carriers for [M+NH4]+:** fragments after the loss of NH3.
