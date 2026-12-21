# The analogue scorer: analogue propagation for S5's re-ranker

Built 1 to 2 November 2026 on branch `ranker-analogue` (from `rankers-harness`, commit `36771a8`), with the harness of
`rankers/README.md`. Item 3 of `docs/merges/merge_next_steps.md`: library spectra that resemble the query under a mass shift
point to structural relatives of the unknown, and a candidate that looks like those relatives is more likely right. It
scores S4's first 100 candidates only; it generates no structure.

## What was built

- `predict/scorers/analogue.py`: the scorer (`uses_library = True`), its numba kernels and its tests
  (`tests/test_analogue.py`). Per molecule:
  1. each raw query row is cleaned once with `clean.peaks` (the library's cleaning) and its adduct normalised; dimer and
     multiply charged adducts are left out, on both sides. The benchmark's query rows are already cleaned; a second pass
     changes 48 of tier 1's 6,913 spectra and 1 of tier 2's 19,614 (`speed.json`, `second_cleaning`), so the scorer
     cleans always and Kaggle's raw rows get the cleaning the library had;
  2. both spectra are read below their precursor m/z minus 17 Da (`LOSS_MIN`): with the precursor peak kept, the
     shifted matching paired any two precursor peaks, and the best "analogues" of a query were 3-to-6-peak spectra made
     of their precursor cluster;
  3. **the search**, per query spectrum: every visible library row of the same polarity whose neutral mass is within
     200 Da. A prefilter (fragment bins plus neutral-loss bins at 0.01 Da, sqrt intensities: the two shift-invariant
     halves of the modified cosine; each library row's 40 strongest peaks, an inverted index per bin with rows sorted by
     neutral mass) picks the 10,000 best rows; on those the exact **modified cosine** (peaks within 0.01 Da directly or
     shifted by the precursor m/z difference, one-to-one, strongest sqrt-intensity products first) and the **entropy
     similarity** over the same matching;
  4. **the analogues**: per library molecule its best row over the query spectra by entropy similarity, with at least 4
     matched peaks; the best 100 molecules;
  5. **structures**: the analogues' Morgan fingerprints (radius 2, 2,048 bits) from
     `build/rankers/analogue/kaggle_dataset/analogue_structures.parquet` (274,634 library molecules, every `in_library`
     row of the pool, 18.5 MB; `rankers/analogue/build_structures.py`, manifest `analogue_structures.json`), the
     candidates' computed from their SMILES with the same generator; Tanimoto between them.
- **The columns** (c_j, e_j: analogue j's modified cosine and entropy similarity; T_cj: its Tanimoto to the candidate):
  `analogue_ap` = max_j T_cj c_j^3, `analogue_a1` = max_j T_cj c_j, `analogue_ap_ent` = max_j T_cj e_j^3,
  `analogue_tan_max`, `analogue_tan_top` (the first analogue), `analogue_tan_wmean` (weights c_j^3), `analogue_rank` and
  `analogue_gap` (of `analogue_ap` among the molecule's candidates), `analogue_n50` (analogues with T_cj >= 0.5),
  `analogue_zero` (the `ap` term over the analogues at the query's own neutral mass, within 0.02 Da), and per molecule
  `analogue_top_sim` and `analogue_n`. NaN only where the value does not exist: no analogue (with an unreadable
  SMILES, 2.4% of the candidate rows of tier 1 class 2 would-be A+B: `report.json`, coverage), no zero-shift analogue, a
  rank or gap without a rival.
- **The context is respected**: only the rows of `ctx.visible` are searched. The index over the whole library is built
  once per `Library` object (4 s: `speed.json`) and the condition's mask is applied per query row, so the benchmark's
  conditions share one index. The scorer never reads `ctx.index` (per adduct and precursor) or the condition's name.
- `rankers/analogue/measure.py`: the speed and the prefilter's recall (`speed.json`).

## Choices, and how they were made

`rankers/analogue/dev_grid.py` (output `dev_grid.txt`): on a seeded sample of 500 tier-2 class-2 molecules (the
training tier; tier 1 was not used to choose), max_j T_cj s_j^p alone over S4's 100, for the matched-peak minimum (2, 3,
4, 6), the similarity that picks the analogues and weighs them (modified cosine or entropy), the number of analogues
(30, 100, 300) and the power p (1, 2, 3, 4, 6). Every setting gave an MRR@25 between 0.389 and 0.443 (S4's order: 0.585),
differences within the noise of 500 molecules; the entropy similarity and a minimum of 4 to 6 peaks were at the top.
Chosen: entropy to pick the analogues, at least 4 matched peaks (6 would drop more of the hidden test's sparse timsTOF
spectra), 100 analogues and p = 3, the public pipeline's range (MRR 0.427, within-formula 0.468 in the grid; that is
`analogue_ap_ent`). `analogue_ap` weighs the same analogues by their modified cosine, so the trees get both. The
prefilter depth `EXACT_K` was set to 10,000 after trying 300, 1,000 and 3,000 (scratch runs, not committed), which missed
more of the brute-force best rows; at 10,000 the recall is in `speed.json`.

## The similarity and its speed

From `speed.json` (`rankers/analogue/measure.py`, 300 seeded tier-1 class-2 query spectra, on the shared laptop) and
the score tables' manifests (`score_tables/`, copied from `build/rankers/analogue/`):

- **The index**: 1,389,374 positive and 517,019 negative library rows, 49.6 M prefilter entries, 0.85 GB, built with
  the structure table in 4 s. A query's ±200 Da window holds a median 1.17 M rows.
- **The search**: 48 ms per query spectrum on one thread, 12.4 ms on four (numba kernels without the GIL on a thread
  pool; `ctx.processes`, at most 4). Scoring every row of the window exactly takes 1.6 s per spectrum.
- **The prefilter's recall** against that exact scoring of the whole window (37 spectra with an analogue): 97.0% of the
  best 10 rows, 93.1% of the best 100 rows and 91.8% of the best 100 molecules are found.
- **Per molecule on the benchmark** (4 threads, fingerprints included): tier 1 class 2 took 100.8 s for 2,634 molecules
  (38 ms each, 2.6 spectra per molecule), tier 2's conditions 185 to 218 s for 3,172 molecules (about 63 ms, 6.2
  spectra); the five tables of a tier took 9 and 17 minutes. In the end-to-end run the scorer took 521.5 s of the five
  conditions (`results/rankers/runs_merge_rerank_analogue.json`, `rerank_s`).
- **Kaggle**: the dry run (`results/kaggle/dry_run.json`, `merge_rerank_analogue`; `dry_run.log`), run with
  `PYTHON_CPU_COUNT=4` like Kaggle's 4 CPUs, spent 33.3 s in the scorer for the placeholder's 400 molecules (1,213
  spectra) and 173.8 s in all, with a peak resident set of 19.7 GB (`/usr/bin/time -l`, the end of `dry_run.log`).
  S5's single-threaded stages ran 3.8 to 4.6 times slower on Kaggle than on this laptop (index 3.3 s against 12.7 s,
  lists 8.1 s against 37.6 s: `results/kaggle/dry_run.json`, `merge_rerank`, against `results/kaggle/v9/timing.json`),
  and its parallel stages 11 to 15 times slower (16 laptop workers against 4): the projection was 2 to 3 minutes for
  the scorer on Kaggle, 8 at the parallel stages' ratio, against the brief's budget of 1.5 hours. On Kaggle
  (`results/kaggle/v11/timing.json`, `extra_analogue_s`) the scorer took **132.9 s** for the 400 molecules (its index
  17 s: `v11/log.txt`), on a machine slower than v9's (the library index 34.4 s against 12.7 s).

## Readings

### The standard report (`report.md`, primary `analogue_ap`)

Tier 1 class 2, the would-be A+B molecules (n = 1,624):

| order | MRR@25 | hit@1 | within-formula MRR |
|---|---|---|---|
| S5 | 0.8052 | 0.7254 | 0.8579 |
| contrastive | 0.6208 | 0.4982 | 0.6782 |
| `analogue_ap` alone | 0.4010 | 0.2648 | 0.4640 |
| `analogue_ap_ent` alone | 0.4174 | 0.2802 | 0.4782 |

- In S5's 376 near misses (answer listed, another candidate first), `analogue_ap` scores the answer above S5's first
  guess in **56.1%**, below in 38.6%.
- `analogue_ap` puts the answer first in **19.2%** of the molecules where S5 does not (answer listed); both right
  22.0%, only `ap` 4.4%, only S5 50.5%.
- Hard groups: on undocumented answers (pop 0, n = 312) `ap` is right where S5 is wrong in 28.3%; NP-likeness > 2: 16.8%;
  single spectrum: 18.6%.
- **The regrouped would-be-B molecules** (answer moved to tier B, n = 334): `analogue_ap` alone has MRR **0.397** and
  hit@1 0.284 against S5's 0.177 and 0.066. The documentation prior and the tier-B factor push these answers down; the
  analogue evidence does not depend on documentation.
- Class 1 (other references of the molecule visible): `analogue_zero` alone has MRR 0.677 against S5's 0.659 over all
  2,634 molecules; the molecule's own references come back as zero-shift analogues, across adducts, which the library
  search (same adduct, 10 ppm) does not do.
- Alone the columns are weaker than S5 and the contrastive model on tiers 1 and 2; their value is in the combination.

### The stacked test (`stack.md`; S5's procedure, all molecules)

| reading | stacked | S5 shipped | stacked − S5 shipped [95% interval] |
|---|---|---|---|
| tier 2 out of fold, 20/40/40 (vs the base refit) | 0.4836 | 0.4608 (base) | +0.0228 [+0.0196, +0.0263] |
| tier 1, 20/40/40 | 0.4201 | 0.3909 | **+0.0292 [+0.0253, +0.0333]** |
| tier 1, class 2 | 0.6927 | 0.6479 | **+0.0448 [+0.0379, +0.0520]** |
| tier 1, class 1 | 0.7153 | 0.6589 | +0.0564 [+0.0484, +0.0646] |
| tier 1 would-be A, 20/40/40 | 0.5159 | 0.5000 | +0.0158 [+0.0114, +0.0207] |
| tier 1 would-be B, 20/40/40 | 0.4694 | 0.4363 | +0.0331 [+0.0209, +0.0458] |
| tier 1 np slice, 20/40/40 | 0.5425 | 0.5400 | +0.0025 [−0.0072, +0.0118] |
| **regrouped would-be B, class 2** | 0.2546 | 0.1773 | **+0.0773 [+0.0577, +0.1005]** |

The base refit equals the shipped S5 on tier 1 (the same procedure on the same features), so the two differences are the
same. Every tier-2 out-of-fold condition gained (class 2 +0.047, class1_k1 +0.058), 100% of the bootstrap resamples
positive. No leakage restriction applies: everything comes from our own library under the condition masks.

What carries it (`stack_importances.json`: the same procedure with `--importances`, permutation drops of tier 1's
20/40/40 mix, 2 repeats; its readings are identical to `stack.md`): `s4_rank` 0.0318, then **`analogue_gap` 0.0236**,
`tier_b` 0.0155, **`analogue_rank` 0.0128**, `pop_pmid` 0.0092, `analogue_tan_top` 0.0055, the fragmentation's
explained share 0.0036, `analogue_tan_max` 0.0026. The relative columns (the candidate's standing among its rivals)
carry the analogue evidence; the absolute ones (`ap`, `ap_ent`, `a1`) are redundant with them, so each alone drops
little (at most 0.0003).

### End to end and the skew check

`benchmark/baselines.py --methods merge_rerank_analogue ... --tiers 1 --processes 4` over the five conditions of the
tables (`results/benchmark/merge_rerank_analogue@poolAB_t1_*.scores.json`, run record
`results/rankers/runs_merge_rerank_analogue.json`): class1 0.7153, class1_k1 0.6968, class1_k3 0.7001, class1_k10
0.7043, class2 0.6927, each equal to the stacked model's reading on the tables. `rankers/skew.py`
(`skew_t1.json`): **0 molecules differ** in every condition; the check passes.

## Kaggle

One submission, made under the lock (`rankers/kaggle_lock.py`, held from `build-code` to `record`), as the user
decided it would be whatever the benchmark said:

- `python -m deploy.kaggle build-code --method merge_rerank_analogue` (code commit `b0ebc60`), the dry run (above: a
  valid submission for 400 molecules, placeholder MRR **0.99875** (hit@1 0.9975) against the rule's 0.99), the private
  dataset **`mass-spec-analogue` v1** (`analogue_structures.parquet`, declared in the variant's `kaggle` block of
  `predict/merge_params.json`), `mass-spec-code` v4, then `push`: **kernel version 11**, 1,679 s on Kaggle's 4 CPUs
  (`results/kaggle/v11/log.txt`); its `submission.csv` scores MRR 0.99875 on the placeholder's answer key (the push's
  check, `deploy.kaggle`'s `score_placeholder` on `results/kaggle/v11/submission.csv`).
- Before the push, `python -m deploy.kaggle submissions` listed one submission on 2 November (UTC), so the daily limit
  was far.
- `submit`: **submission 57898764**, message "merge_rerank_analogue: S5 (merge_rerank) with the analogue scorer's 12
  features in the re-ranker (...; kernel v11, commit b0ebc60)", **public score 0.320**
  (`results/kaggle/submissions.csv`): **+0.040 over S5's 0.280**. The reading is in `results/kaggle/README.md`, "The
  reading of 2 November 2026".

## Deviations

- **No change to the shared harness.** One observation for the other branches: a scorer's `MoleculeInput.rows` are
  cleaned in the benchmark (`build/benchmark/tier*_queries.parquet`, and `benchmark/baselines.py --cleaned`) but raw on
  Kaggle (`predict.run.raw_rows` reads `test.parquet` as it is). A scorer that reads peaks must clean them itself, as
  this one does (a second cleaning changes 48 of 6,913 tier-1 spectra: `speed.json`, `second_cleaning`); otherwise its
  Kaggle inputs differ from its training inputs and `rankers/skew.py` cannot see it, because both of its sides read the
  cleaned benchmark rows.
- **The dry run ran with `PYTHON_CPU_COUNT=4`** (Python 3.13's override of `os.cpu_count()`, inherited by the notebook's
  subprocess), so that the whole kernel used 4 workers as the laptop rule asks; the harness's dry run otherwise uses
  every core.
- **The precursor region is left out** of both spectra (17 Da), a choice the brief did not name; without it the shifted
  matching paired any two precursor peaks and the best analogues were precursor-only spectra.
- **Not built**: the natural-product-library-only variants and the scaffold-level relations (optional in the brief).
  The library rows on Kaggle carry no source library, so the first would need its own key list in the dataset.
- `analogue_rank` is lower-is-better; the standard report reads every non-primary column as higher-is-better, so its
  `analogue_rank` lines (MRR 0.015) are the reversed order. `analogue_gap` gives the same order the right way round.
- The score tables were written by code identical to commit `8612457` (their manifests say so); the scorer was untracked
  when tier 1's table started.

## What I would do next

1. **Score the whole window, not only S4's first 100.** The regrouped would-be-B molecules have their answer in S4's
   first 100 for only 80.5% (`report.md`), because the prior and the tier-B factor push undocumented answers down; the
   analogue evidence is independent of both. Scoring the 5 ppm window (median 1,736.5 candidates on tier 1:
   `results/rankers/runs_merge_rerank_analogue.json`, `window_size`) with the analogue columns and admitting the best
   few into the 100 stays within "score existing candidates only".
2. **Natural-product variants**: the analogue terms over natural-product libraries only, and over COCONUT-like
   structures, and a scaffold match term; the np slice is the one group that did not gain (+0.003).
3. **Other fingerprints** for the Tanimoto (count Morgan, MAP4): bit Morgan 2,048 may be too coarse for large
   glycosides (untested).
4. **Analogue-aware candidate generation** stays out of scope (the user's decision); the analogues' modification sites
   (which fragments shift) would be the input to it.
