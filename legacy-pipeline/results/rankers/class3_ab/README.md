# c3-submit: the class-3 channel with GLACIER features (A) and ISDB relatives (B), made servable for one submission

Assignment `c3-submit` (branch `lab/c3-submit`, base `48479bf`), 6 November 2026, CPU only. The user authorised one Kaggle
submission of the champion P (`merge_rerank_combined3_regroup_top300_poolstruct`) with the class-3 channel and the two
changes measured that day (A: [class3_simfeat](../class3_simfeat/README.md); B: [class3_isdbref](../class3_isdbref/README.md)).

**Scope.** The user cut the brief twice while this ran: keep the serving implementation, the tier-2 fit and its export, the
registration, the tests, a 40-molecule placeholder-subset identity check of P and a 40-molecule crash check of the new
variant, and the ISDB Kaggle dataset; drop the pre-registered tier-1 read, the cost reads and extended board, the
end-to-end runs and skew check, the full-placeholder comparisons, the GLACIER cache check and the Kaggle runtime projection
with its 7-hour gate. Go/no-go: tests pass, P identical on the subset, the new variant runs.

## The board reading and the integration (6 November 2026)

Submitted once as kernel v19 (submission 58047325): **public 0.399**, against P's 0.404 and tier C's 0.401, inside the
board's 0.03 noise floor ([results/kaggle/README.md](../../kaggle/README.md), "The reading of 6 November 2026"). The
board cannot tell A+B from P, as expected. The code, the model and this evidence are on main; the variant is not
registered there, because `champion.json` pins `predict/merge_params.json`. `rankers/class3_ab/register.py` writes the
submitted variant (`results/kaggle/v19/timing.json`, with [submission_string.txt](submission_string.txt) stating the
score) in a private worktree.

## Verdict: GO

| condition | result | record |
|---|---|---|
| tests | `tests/test_class3_ab.py` 12 passed; the full suite 855 passed, 25 skipped, 2 collection errors (`test_casmi2022.py`, `test_readers_convert.py`: the raw MoNA archives are absent, the known case) | this README, "Checks" |
| P identical on the subset | main `48479bf` and this branch: the same submission file byte for byte, sha256 `3f756904…e75302b` | [subset.json](subset.json) `p_identical` |
| the new variant runs | `merge_rerank_combined3_regroup_top300_poolstruct_class3_ab` on the subset: a valid submission with 25 guesses for each of the 40 molecules, wall time **126 s** | [subset.json](subset.json) `ab_completes`, `runs.ab` |

GO means safe to submit, not better: the two additions read +0.001 and +0.002 class-3 MRR in their experiments, far below
the board's 0.03 noise floor, and this submission's channel was not read on tier 1.

## What was built

**One implementation for tables and serving** (`predict/class3/`, shipped in `code.zip`):
- `glacier.py` (A): the columns `gl_cos`, `gl_cos_max`, `gl_rank`, `gl_z`, `gl_gap`, moved unchanged from
  `rankers/class3_simfeat/features.py`: [M+H]+, 35 eV, QTOF, batch 1, the [M+H]+-family query spectra, NaN where nothing is
  simulated or comparable. The simulations are the glacier scorer's own (`predict.scorers.glacier.SCORER.simulate`: the
  champion's checkpoint, cache and worker layout). Every molecule's candidates are simulated in one call.
- `isdb.py` (B): the references, the hiding, the search (`predict.scorers.analogue`'s kernels and constants, each query
  spectrum against its own polarity, the best 200 per molecule) and the relatives (the best K = 10 not among the measured
  analogues, provenance ranks 101 to 110, their SIM, cos and ent in the analogue dict, their fingerprints, the `isdb_only`
  flag), moved from `rankers/class3_isdbref/` (search.py, tables.py, hiding.py).
- `channel.py`: `make_candidates` and `candidate_features` (the per-molecule steps both paths call), `model_matrix`, and two
  optional keys in a variant's `rerank.class3` block, `"glacier": true` and `"isdb": true`. The block must turn on exactly
  the steps its model reads.
- **The model declares its features.** `ChannelModel` reads them from the tree export, which must equal the document's
  `features` when present: `FEATURES`, then any of `isdb_only` and the five GLACIER columns, in that order.
  `channel_c3.json` declares `FEATURES` alone and goes through the unchanged path (`model_matrix` returns X itself).
- `FEATURES` has 35 columns. Earlier records call them "the channel's 34 features"; the combined model reads 41.

**Inertness.** Without the two keys nothing new runs (a test makes the ISDB search and GLACIER raise if called). No other
variant sets them (tested). P's lists are byte-identical on the subset.

**Tables and serving are equal on a fixture.** `test_tables_and_serving_give_the_same_lists` builds a molecule's table with
the table builder's worker (`rankers/class3_ab/tables.py`), `ranker_columns`, `glacier.columns_of` and the model on the
table's columns, then chooses with `rankers/class3/common.py`. The resulting lists equal `Channel.lists` with both keys on,
on a fixture with ISDB-only candidates and varying P. `test_moved_functions_equal_the_experiments` checks that the moved
functions give the experiments' values.

**ISDB hiding.**
- Serving hides an ISDB row when its metric key or its own InChIKey first block is a forbidden key of the run (the
  harness's class-3 set). The hiding widens to every row of that structure. Nothing is hidden under classes 1 and 2 or on
  Kaggle.
- The training table passes a larger set to the same function: `rankers/class3_isdbref/hiding.hidden_keys(2)`, the
  harness's 3,561 keys plus the answers' own InChIKey first blocks (3,748 keys). That way no answer's own simulated
  spectrum, or a tautomer record of it, becomes a relative in training.
- It hides 2,768 rows, the isdbref record's count. No answer's key is among the relatives ([tables_t2.json](tables_t2.json)).

## The ISDB Kaggle dataset

`build/rankers/class3_ab/kaggle_dataset/` (`rankers/class3_ab/asset.py`), from the ISDB references rebuilt here by
`rankers/class3_isdbref/references.py parse keys build` ([isdb_references.json](isdb_references.json)). The counts are
identical to the isdbref record: 294,946 spectra, 148,891 structures and 39,357,788 peaks.

| file | bytes | sha256 |
|---|---|---|
| `isdbref_rows.parquet` | 241,071,918 | `17461a71aac9bb3c52ebb23bc6c29dfccf461e5a7805fec0fe53c0836aa68949` |
| `isdbref_keys.parquet` | 11,902,485 | `0ed90a846d4c6c6f3ebfc9f5882c7637bf7c0825ed38e61c919c356cac622253` |
| `manifest.json`, `dataset-metadata.json` | | slug `mass-spec-isdbref`, id `deanodotdotdot/mass-spec-isdbref`, licence CC-BY-4.0 |

The total is 252,974,403 bytes of data ([dataset_manifest.json](dataset_manifest.json),
[dataset-metadata.json](dataset-metadata.json)). Serving finds the files as tier C finds its assets
(`predict.class3.isdb.asset`, through `predict.scorers.find_input`): the local build directory under the input root or this
checkout, else `$KAGGLE_ROOT/input/**`. Loading the references and indexing them took 4.7 to 5.2 s on the remote.

## The training table and the fit

**The table** ([tables_t2.json](tables_t2.json); `rankers/class3_ab/tables.py`, 562 s) was built through the serving
functions:
- the molecules: the 699 GLACIER-clean tier-2 molecules under tier 2's class-3 condition;
- the measured analogues: the served search;
- the ISDB relatives: 668 molecules have them, 5,554 distinct;
- the GLACIER simulations: 31,679 distinct, none refused.

The table has 49,867 rows, 471 molecules with candidates, 235 of them with the answer among their candidates, and 8,956
ISDB-only rows. Simfeat's table, without ISDB, had 433 and 223.

**Numerics, pinned:** torch 4 threads (the ranker's structure encoder), XGBoost `nthread` 4, and GLACIER
`GLACIER_WORKERS=6x4` (6 worker processes of 4 torch threads, each the kernel's 4-thread run) with a private cache.

**The fit** ([fit.json](fit.json); `rankers/class3_ab/fit.py`) uses `rankers/class3/fit.py`'s procedure:
- its PARAMS and 300 rounds;
- 5 molecule folds with seed 0;
- the nested edit prior;
- the final refit with seed 99.

The export is `predict/class3/channel_ab.json` (md5 `25799ccdbcde86223b4ec18937e03843`, 41 features). Through the channel's
own reader it reproduces the booster to 4e-8.

| model, out of fold on tier 2 | molecules with candidates | answer reached | answer first | within 3 | within 5 | AUC | MRR within (reached) |
|---|---|---|---|---|---|---|---|
| this fit (A + B, 41 columns) | 471 | 235 | **108** | 159 | 182 | **0.9591** | 0.5959 |
| simfeat arm 1 (A only, 40 columns) | 433 | 223 | 108 | 161 | 177 | 0.966 | 0.6212 |

The two are on different tables (ISDB adds candidates and 12 reached molecules), so the comparison is not paired.

- The GLACIER columns take 9.3 % of the trees' total gain. Simfeat's arm 1 put them at 10.4 %.
- `isdb_only` takes 0.0 %. The isdbref fit put it at 0.04 %: B acts through the candidates the extra relatives create, not
  through the flag.
- The top splits stay `rk_rank` (17.8 %), `products_min` (11.9 %) and `edit_prior` (10.8 %).

## Checks

- **P on the placeholder subset** ([subset.json](subset.json)). The subset is 40 of the placeholder's 400 molecules (130
  spectra; `default_rng(0)`, the rule of `rankers/perf/serve.py subset`).
  - The runs used `rankers/class3_ab/subset_run.sh`: `predict/run.py`, 24 processes, torch at 4 threads,
    `GLACIER_WORKERS=6x4`, an empty GLACIER cache per run.
  - P from a `git archive` of `48479bf` and P from this branch wrote identical files.
  - The branch run used commit `89144b3`'s working tree. Since then `git diff` under `predict/` only adds
    `channel_ab.json` and edits the new variant's own `submission` string.
- **The new variant on the subset.**
  - It completed in 126 s of wall time with valid lists for all 40 molecules: 25 guesses each.
  - The channel scored 453 candidates and inserted 34. 19 of the 40 lists differ from P's, none at the first guess.
- **Tests.** `tests/test_class3_ab.py` covers:
  - inertness;
  - table-and-serving equality on a fixture;
  - feature-list model loading and its validation;
  - the ISDB asset lookup (local, then Kaggle);
  - the dataset's metadata and manifest;
  - the variant's registration (from the integration: `rankers/class3_ab/register.py`'s variant equals the submitted
    one and is not registered on main).

  The full suite's result is in the verdict table above.

## The variant

`merge_rerank_combined3_regroup_top300_poolstruct_class3_ab` in `predict/merge_params.json`, right after `_class3_c3`. It is
P's block plus:
- `rerank.class3`: `class3/channel_ab.json`, slots [2, 5, 10], threshold 0.02, gate_library false, relatives 20,
  max_candidates 300, pairs true, glacier true, isdb true;
- in its `kaggle` block: `mass-spec-glacier`, `mass-spec-analogue` and `mass-spec-isdbref` (local
  `build/rankers/class3_ab/kaggle_dataset`).

Its `submission` string records the user's authorisation of 6 November 2026, what the variant contains, and that its
effect is below the 0.03 noise floor.

## Limits

- **Not read.** No tier-1 class-3 read at exact or r0.7 (no `nn_lib` distribution), no costs against P on class 1 or 2,
  no extended board, no end-to-end skew check, no full-placeholder comparison, no runtime projection. The user dropped all
  of these. The registered c3 channel's costs (class 1 −0.0055, regrouped −0.012; [read_c3.json](../class3/read_c3.json))
  are the nearest evidence. This model's could differ: it was fitted on 471 molecules, not 2,023, and B adds slots (+2
  points of molecules taking candidates in isdbref's class-1 proxy).
- **GLACIER exposure.** GLACIER saw MassSpecGym, so training used only the GLACIER-clean tier-2 molecules. Relatives of the
  answers may still be in MassSpecGym. GLACIER is not bit-identical across machines: the Kaggle simulations will differ
  slightly from these.
- **CFM-ID's METLIN training.** ISDB spectra of METLIN chemotypes may echo measured spectra that CFM-ID saw. This cannot be
  measured, since METLIN is banned. It bears on natural products (would-be A), where B's gain sat.
- **Unproven benefit.** The board cannot resolve an effect of this size; one submission is a sanity check, not a selection.

## For the manager

1. **Upload** `build/rankers/class3_ab/kaggle_dataset/` (this worktree) as the private dataset `mass-spec-isdbref`
   (`deploy/kaggle.py upload --dir <that directory> --slug mass-spec-isdbref`; its `dataset-metadata.json` is written).
2. **`deploy/kaggle.py` needs no change.** `code.zip` ships `predict/class3/glacier.py`, `isdb.py` and `channel_ab.json`
   (`predict/**/*.py`, `predict/class3/*.json`), and the kernel attaches every dataset of the variant's `kaggle` block.
3. **The dry run** symlinks `REPO/<local>` for each method dataset. The checkout that runs it needs this directory at
   `build/rankers/class3_ab/kaggle_dataset/`: copy or hard-link the four files.
4. **The kernel attaches five datasets:** the pipeline, the code, `mass-spec-glacier`, `mass-spec-analogue` and
   `mass-spec-isdbref`.
