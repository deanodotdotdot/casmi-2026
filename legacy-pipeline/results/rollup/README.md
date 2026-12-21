# The rollup: everything with a positive dev board delta in one submission (6 November 2026)

Branch `lab/rollup`, from `main` at `fa198d3`, on the remote. The user's instruction, after the reading of what had
been read but not submitted: "let's roll everything with a positive dev board delta up into a submission and submit on
kaggle". Every number on this page comes from a file in this directory or a file it names.

## What is rolled in, and what is not

The champion is kernel v20, `merge_rerank_combined3_regroup_top300_poolstruct_t1` (public 0.420): the structure-prior
recipe's 92 columns, its trees fitted on tier 2 plus the 609 GLACIER-clean would-be A and B dev molecules with the
regrouped lists at 0.2 of the class-2 weight, 720 rounds, 8 threads (`results/gap/final/README.md`). The rollup keeps
that recipe and adds every column family and training setting whose dev board delta read positive against the base it
was read on:

| what | dev board delta it was read at (p2B 0.2) | where | how it enters |
|---|---|---|---|
| glacier2, 17 columns | +0.0040 [+0.0001, +0.0083] on S1 (CASMI +0.0124 [+0.0024, +0.0234]) | `results/rankers/glacier2/README.md` | the scorer's columns, its tables rebuilt here |
| isdb, 7 columns | +0.0021 [−0.0024, +0.0070] on P | `results/rankers/isdb/README.md` | the scorer's columns, its index and tables built here; the dataset `mass-spec-isdb` |
| adductfit, 23 columns | +0.0013 [−0.0041, +0.0068] on the champion's refit (en-adduct) | `results/rankers/adductfit/README.md` | the scorer's columns, from en-adduct's blocks |
| monotone constraints | +0.004 [−0.002, +0.010] (gap2-monotone) | `results/gap2/monotone/README.md` | the sign check rerun on the 139 columns ([constraints.json](constraints.json)) |
| a five-seed bag | +0.002 [−0.001, +0.005] (gap-bag) | `results/gap/bag/README.md` | the final fit at seeds 0 to 4, leaves averaged |

Not rolled in: the **b75 ranker** (+0.0044 on S1 alone; its one reading stacked with the champion's recipe,
`results/rankers/stack3`, is −0.0014, and it needs a new 2.8 GB dataset and an untested notebook path); **mist** (its
only reading against a later recipe, combined4 against combined3, is −0.0037); the **natural-product training lists**
of gap2-npfit (read only in GLACIER-free arms; no servable form without a second model or a GLACIER refit).

## The inputs built on this machine

- **glacier2's tables** at the champion's scope (`rankers/score.py --scorer glacier2 --top 300 --glacier-top 100
  --processes 8`, tier 2 restricted to the 699 GLACIER-clean molecules as glacier's are), against the remote's own
  GLACIER cache (`GLACIER_SIM_CACHE=build/rankers/glacier/sim_cache_remote`, the cache the champion's glacier tables were
  rebuilt with on 5 November; POLICY.md compares GLACIER-dependent numbers only within one machine). First
  `rankers/glacier2/presimulate.py` filled it ([tables/glacier2_presimulate.json](tables/glacier2_presimulate.json)):
  335,148 (SMILES, adduct, energy) pairs over the five tables, 302,137 cached, **33,011 simulated** (12,777 [M+K]+,
  20,234 [M+H]+ at 35 eV for the candidates of molecules whose only comparable spectra are negative) in 280 s on 6
  processes of 4 threads; 60 cached simulations recomputed first, identical (max difference 0.0). The script's guard
  that refused a non-default cache was replaced by a log line (the only code change outside `rankers/rollup/` and
  `tests/`). The five tables then made 0 simulations; their manifests are in [tables/](tables/) and their md5s in
  [tables/md5.json](tables/md5.json). Value shares match the laptop build's (`glacier2_cos` valued on 32.2 % of tier-1
  rows and 21.2 % of tier-2 rows).
- **isdb's index and tables** (`rankers/isdb/build_index.py parse keys tiera dataset`, then `rankers/score.py --scorer
  isdb --top 300 --processes 8` on the five tables): the shipped dataset's two parquet files are byte-identical to the
  laptop's record (`results/rankers/isdb/index.json`: `isdb_spectra.parquet` md5 `b63cf19e…`, 239.8 MB;
  `isdb_tierA.parquet` md5 `9d10a347…`), 150,117 tier-A rows mapped, 242.6 MB in all
  ([tables/isdb_manifest.json](tables/isdb_manifest.json)). `isdb_cos` is valued on 4.3 % of tier-1 rows, as before.
- **adductfit's columns** come from en-adduct's blocks (`/home/dean/mass-spec-en-adduct/build/rankers/adductfit/blocks/`,
  built on this machine on 6 November from the same bundle's candidate tables; `results/rankers/adductfit/README.md`),
  the full-table values on tier 2 as the recipe's own refit takes frag2's. The scorer's likelihood table
  `predict/scorers/adductfit_params.json` is already on `main` and ships in `code.zip`.

## The frames and the columns (`prep.json`, `rankers/rollup/fit.py prep`)

gap-final's four frames (`/home/dean/mass-spec-gap-final/build/gap_final/frames/`, whose folds, rows and checks equal
gap-crossfit's committed record; that worktree and its frames were removed on 7 November 2026, so this input is no longer
on the machine and the frames would have to be rebuilt with `rankers/gap_final/fit.py prep`) left-joined on (condition, molecule, candidate) with the three scorers' columns: every
row matched, no infinities. 139 columns: the champion's 92, then glacier2's 17, isdb's 7, adductfit's 23.

| frame | rows | molecules |
|---|---|---|
| tier 2, plain | 996,532 | 699 |
| tier 2, regrouped (resampled) | 194,849 | 682 |
| tier 1, plain (the 609, five conditions) | 902,370 | 609 |
| tier 1, regrouped (the 220 would-be B) | 64,996 | 220 |

The dev reader's blocks (the new columns over the class1 and class2 rows of the GLACIER-clean dev molecules, one per
suite table): ordinary 940,665 rows of 1,619 molecules, kept and resampled 64,996 of 220.

## The monotone constraints (`constraints.json`, `rankers/rollup/fit.py signs`)

gap2-monotone's check on the tier-2 training rows, for gap2-monotone's list plus the new columns whose direction is
known (every cosine, likelihood and capability column increasing, every `_gap` increasing, every `_rank` and `_frank`
decreasing): 82 listed, **78 kept**, the same four dropped as gap2-monotone dropped (`lib_best_cosine`,
`lib_mean_cosine`, `lib_matching_share`, `lib_rank`), no disagreement with its record on the 49 columns it checked.
Every new column's direction is supported on tier 2 (glacier2's [M+K]+ cosine the least: the answer's percentile
0.600 [0.539, 0.656] on 119 lists).

## The cross-fit (`crossfit.json`, `screen.md`, `rankers/rollup/fit.py fold K` and `report`)

The rolled-up recipe cross-fitted on gap-crossfit2's five folds (seed 0, one fit per fold, 317 to 323 s each), each
fold read against the quick screen's base arm on the molecules gap-crossfit2's fold read, and paired molecule by
molecule with gap-crossfit2's own folds (the champion's recipe, the same folds and base arm; the base arm's per-molecule
reciprocal ranks agree exactly between the two cross-fits). The bag is not in this estimate (the folds are single fits);
gap-bag read a five-seed bag at +0.002 [−0.001, +0.005].

| group | n | rollup | crossfit2 | rollup minus crossfit2 [95 %] | better / worse | rollup minus base |
|---|---|---|---|---|---|---|
| class 1, refs >= 1 | 485 | 0.9360 | 0.9346 | +0.0014 [−0.0068, +0.0095] | 16 / 15 | +0.0291 [+0.0170, +0.0420] |
| class 2, would-be A | 379 | 0.8812 | 0.8787 | +0.0024 [−0.0089, +0.0139] | 17 / 17 | +0.0448 [+0.0294, +0.0612] |
| class 2, would-be B | 230 | 0.8302 | 0.8168 | +0.0134 [−0.0039, +0.0298] | 17 / 9 | +0.0746 [+0.0505, +0.1001] |
| regrouped, kept | 230 | 0.6032 | 0.5866 | +0.0166 [−0.0050, +0.0385] | 28 / 25 | +0.0164 [−0.0105, +0.0427] |
| regrouped, resampled | 230 | 0.5499 | 0.5568 | −0.0068 [−0.0269, +0.0126] | 21 / 32 | −0.0102 [−0.0332, +0.0122] |
| would-be A, refs 0 | 51 | | | +0.0207 [−0.0259, +0.0710] | 8 / 4 | +0.0856 [+0.0273, +0.1461] |
| would-be B, refs 0 | 78 | | | +0.0135 [−0.0104, +0.0395] | 6 / 4 | +0.0594 [+0.0199, +0.1018] |
| regrouped kept, refs 0 | 78 | | | +0.0074 [−0.0278, +0.0409] | 10 / 10 | −0.0034 [−0.0441, +0.0341] |
| regrouped resampled, refs 0 | 78 | | | +0.0010 [−0.0270, +0.0300] | 8 / 12 | −0.0193 [−0.0562, +0.0150] |

| reading | rollup minus crossfit2 | rollup minus base | gap-crossfit2 minus base (its record) |
|---|---|---|---|
| expected board delta, p2B 0.2 (regrouped term: mean of the two tables) | **+0.0019 [−0.0031, +0.0067]** | +0.0187 [+0.0110, +0.0262] | +0.0168 [+0.0099, +0.0238] |
| expected board delta, p2B 0 / 0.1 / 0.3 | +0.0009 / +0.0014 / +0.0024 | +0.0181 / +0.0184 / +0.0190 | +0.0171 / +0.0169 / +0.0166 |
| test-like board delta (0.19 class 1 + 0.28 would-be A refs 0 + 0.16 regrouped refs 0) | **+0.0067 [−0.0075, +0.0229]** | +0.0277 [+0.0108, +0.0453] | +0.0210 [+0.0059, +0.0374] |

What it says: on top of the champion's recipe the rollup reads positive on the expected board and on the test-like
subsets, by about +0.002 and +0.007, with intervals that include zero everywhere; the one group near its interval's
edge is would-be B (+0.013 [−0.004, +0.030]). The seed noise of the quick screen (gap-bag: 0.0013 on the expected board,
0.003 test-like) is below these point estimates but the intervals are not. It is the sum of four small positives read
as one, not a result by the standard of the handoff (an interval that excludes zero, confirmed by the board). The trees
give the new families 9.7 % of their gain, nearly all of it glacier2's pooled columns (`glacier2_all_z` 6.6 %,
`glacier2_all_gap` 2.0 %, `glacier2_all_rank` and `_cos` 0.4 % each); isdb's and adductfit's columns get under 0.2 %
each (`fit.json`, `gain_share_mean`).

## The model (`fit.json`, `rankers/rollup/fit.py fit --seed S` and `bag`)

The final fit on tier 2 plus all 609 dev molecules (plain rows 1,898,902 of 1,308 molecules; regrouped rows 259,845 of
902; the regrouped query weight 0.7251 so that the regrouped lists carry 0.2 of the class-2 weight, as gap-final), the
139 columns, the constraints above, 720 rounds, 8 threads, at seeds 0 to 4 (about 367 s each, in parallel), then the
five averaged as one model: their 3,600 trees with each leaf divided by five
(`predict/rerank_model_combined3_regroup_top300_poolstruct_t1_rollup.json`, sha256
`127ba6470316433dd876c187812b6cd32bce11e7610f4e834a9704b491310691`; the bag's margins equal the members' mean on random
inputs, each member's exported trees equal its booster's margins on the training rows).

One wrinkle of the export: three of the five seeds (1, 3 and 4: 2, 1 and 2 nodes) hold a split whose threshold XGBoost
writes as minus infinity, the "missing against every value" split that the sparse isdb columns invite, and the
canonical JSON writer refuses infinities. `rankers/rollup/fit.py export` clips such a threshold to the float32 range
(`x < -inf` and `x < -3.4e38` route every finite value the same way, and the features hold no infinities); the check
against the booster passed for every seed. `predict/rerank.py` is unchanged.

## The checks before the push (`subset.json`)

POLICY.md's submission gate and nothing more.

- **The champion's lists are unchanged.** `merge_rerank_combined3_regroup_top300_poolstruct_t1` run from this checkout on
  the 40-molecule placeholder subset (`rankers/gap_final/subset_run.sh`, the v20 build's settings: `--processes 24`,
  `--threads 4`, `GLACIER_WORKERS=6x4`, an empty GLACIER cache) writes a file byte-identical to the v20 submission
  build's record (sha256 `6cf45127…`, `results/gap/final/subset.json`); placeholder MRR 1.0 over the 40. No serving
  code changed on this branch (`predict/`, `ranker/`, `pool/`, `clean/` differ from `main` only by the new model file and
  the registered variant).
- **The new variant runs.** The same subset in 102 s: a valid list of 25 guesses for each of the 40 molecules, MRR 1.0
  (hit@1 1.0) on their answers; every scorer ran (glacier2 100 simulations, all shared with glacier's since the
  placeholder's spectra are [M+H]+; isdb's index loaded, 294,645 predictions; adductfit 12,000 structures in 1.0 s;
  the 3,600 trees scored in 3.1 s). All 40 lists differ from the champion's below the first guess; no first guess
  differs.
- **The test suite** once on the submission commit (`build/rollup/logs/pytest.log`; the two collection errors are the raw
  MoNA archives this machine does not hold), and `labtools`' tests because another session committed `labtools`
  changes on this branch while the build ran (`bdd2bfe`, "Improve experiment rounds with discovery, reflection and
  scoped learning": agent guides, the task queue and `labtools/{control,learning,queue_cli,registry,startup}.py`; not
  this build's work).

`pytest -q tests --continue-on-collection-errors`: **970 passed, 24 skipped, 2 collection errors** (`test_casmi2022.py`,
`test_readers_convert.py`: the raw MoNA archives), 153 s; `pytest -q labtools/*_tests`: 63 passed.

## The submission (`results/kaggle/v21/`, `results/kaggle/rollup_attempts/`)

The Kaggle lock held by `lab/rollup` from the packaging to the record. The code dataset `mass-spec-code` version 14 (the
commit `d4604aa`: `code.zip` 12.35 MB with the model, `merge_params.json`, the pool counts) and the new private dataset
`mass-spec-isdb` version 1 (242.6 MB; ready 40 s after the upload started) uploaded; kernel **version 21** pushed at
21:35:12 UTC and run on the placeholder's 40-molecule subset: 734.1 s by the notebook's timer, `predict.run` 668 s
(features 474.5 s, GLACIER 332.6 s for 4,159 simulations at 78.9 ms (plus glacier2's 100 at 73.9 ms), analogue 40.4 s, isdb 64.1 s with its index
read through the input mount, glacier2 9.5 s, adductfit 4.9 s, poolstruct 9.0 s, the 3,600 trees 10.3 s), against v20's 635 s
on the same subset. The gate: valid rows for all 400 molecules, 25 guesses for each of the 40 predicted ones, MRR 1.0
(hit@1 1.0) on their answers (`rollup_attempts/push.log`). Then exactly one submission: **58070105** at 21:50:40 UTC
(`rollup_attempts/submit.log`), polled every ten minutes (`rollup_attempts/poll.log`). The record `results/kaggle/v21/`
was completed by hand as v20's was (`push.json` says how).

**The board's reading: public 0.418** (COMPLETE at the 23:51:52 UTC poll, 1.85 to 2.0 hours after the submission), **−0.002**
against the champion's 0.420. Inside the board's 0.03 noise floor and inside the expectation's first case (0.39 to 0.45, cannot
be told from the champion); the full reading is in `results/kaggle/README.md`, "The reading of 6 November 2026 (the rollup…)".
By the champion rule the champion stays kernel v20's variant and `champion.json` is unchanged; the rollup variant stays
registered on `lab/rollup` only. The board reading is consistent with the cross-fit's +0.0019 [−0.0031, +0.0067] and with no
gain alike: it does not say that any of the three column families hurts, and it does not say that any helps. The new scorers'
serving and the bagged model ran on the full placeholder without error.
