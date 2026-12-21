# The rankers harness

Current policy: [POLICY.md](../POLICY.md). Start new work with the [lab workflow](../docs/workflows/experiments.md).
The legacy procedures and dated measurements below explain the existing harness; they are not separate policy.

New candidate scorers ("rankers") beside the contrastive model, each measured the same way and blended into S5's tree
re-ranker (`merge_rerank`, public 0.280). Built 1 November 2026 on branch `rankers-harness`; the first three scorers
(a MIST fingerprint model, analogue propagation, an isomer discriminator) are built on branches made from it.

## What a scorer is

A module `predict/scorers/<name>.py` that defines `SCORER`, an instance of a `predict.scorers.Scorer` subclass with:

- `name` (= the module name) and `columns`: the feature names it adds, each prefixed `<name>_`;
- `uses_library = True` if it reads the spectral library (it then gets the cleaned library and the index of the rows
  this run may see);
- `version`: bump it whenever its scores change;
- `prepare(ctx)`: load models once (called before every `score`; must be cheap when nothing changed);
- `score(molecules, ctx) -> {molecule_id: array (len(keys), len(columns))}`.

Each `MoleculeInput` carries the molecule's spectra (a DataFrame in `test.parquet`'s schema), its candidate keys (S4's
first 100, in S4's order), their SMILES and, since 3 November 2026 (`results/rankers/poolprior/README.md`), `tier_b`:
each candidate's tier as the list holds it (the `tier_b` feature, 1.0 for a tier-B row), filled by `rankers/score.py`
from the candidate table and by `predict/rerank.py` from the feature matrix at serving, or None from a caller that does
not know it. A scorer that reads the pool's per-row evidence must read it: in a regrouped table the retiered answer is a
tier-B row and must look like one to the scorer too. The spectra are **already cleaned**, the one way the pipeline cleans
(`clean.peaks` and the adduct vocabulary). The benchmark's query sets are cleaned, and `predict.run.scorer_rows` cleans
the raw test file before a scorer sees it. A scorer must not clean again: a second pass changes some spectra (48 of
6,913 on tier 1), and then the benchmark and Kaggle would differ. `rankers/skew.py` cannot catch this, because both of
its sides read the cleaned benchmark sets. `Context` carries `mode` ("serve" or "benchmark"), `library`,
`index`, `visible` (the mask the index was built from), `smiles_of`, `processes`, `log` and `key`, which changes
whenever the visible library changes. The rules (`predict/scorers/__init__.py`):

- Read nothing about the answer and no library row outside `visible`. In the benchmark, `visible` hides the query
  molecule's spectra exactly as the condition says (`benchmark/conditions.py`).
- Values may depend on the molecule's whole candidate set (ranks, gaps, z-scores within it), never on the order of
  the keys. Return NaN where a value does not exist; never infinity.
- Cache expensive work yourself, per molecule (e.g. a predicted fingerprint) or per key (e.g. fragment masses). The
  driver calls `score` once per condition, and conditions share molecules.

The same `score` call serves the benchmark's tables (`rankers/score.py`) and the prediction path, so training and
serving cannot drift. On the prediction path the path is `predict/rerank.py` → `Reranker.extra_features`, called by
`predict/run.py` (Kaggle) and by `benchmark/baselines.py` (end to end).

`predict/scorers/example.py` is a trivial reference (heavy atoms). It is for tests and smoke runs only; never ship it.

## The workflow for one scorer

These are legacy script commands, run from the checkout root with `.venv/bin/python -I`. Without a lab context they
write `build/rankers/<name>/` and `results/rankers/<name>/` in that checkout. For independent agent work use the
[isolated lab workflow](../docs/workflows/experiments.md); these commands do not isolate shared writes on their own.

1. **Score the benchmark tables.** Every row of `build/merge/rerank_t{1,2}.parquet` (S4's first 100 per condition
   and molecule) and of `rerank_t1_retier.parquet` (tier 1's would-be-B molecules with the answer moved to tier B):
   ```
   rankers/score.py --scorer <name> --tier 1 --limit 50          # smoke run first
   rankers/score.py --scorer <name> --tier 1
   rankers/score.py --scorer <name> --tier 1 --retier
   rankers/score.py --scorer <name> --tier 2
   ```
2. **The standard report**, no training: `rankers/report.py --scorer <name> --primary <column>`. Each column alone
   orders the 100. The report gives MRR@25, hit@1 and hit@5; MRR among same-formula rivals; rank 1 against S5 (2×2,
   and right where S5 is wrong); S5's near misses (does the column score the answer above S5's wrong first guess?);
   the hard groups (undocumented answers, NP-likeness > 2, single spectrum, the np slice); and coverage. Every tier-1
   set is over the dev set (the final slice excluded; below).
   - **Headline:** the realistic readings of the primary alone, S5 and the contrastive score (class 1 over the
     molecules with a reference spectrum, class 2 over would-be A and over would-be B, the regrouped would-be B, with
     bootstrap intervals; the primary's paired difference against S5 with its interval width; the expected board
     delta of ordering by the primary alone), then those four sets in full detail.
   - **Secondary:** tier 1 class2 over would-be A+B pooled; tier 1 class2 over all dev molecules (includes would-be 3:
     not a test-like class-2 reading); tier 1 class1 over all dev molecules (includes those without a reference
     spectrum); tier 2 class2.

   `--keep-ids <file>` restricts every set to a leakage-clean subset; `--final` writes the final slice's realistic
   readings to `report[_<label>]_final.json` and `.md` and logs the read (not with `--skip-retier`).
3. **The stacked test**: `rankers/stack.py --scorers <name>`.
   - It retrains S5's re-ranker with the scorer's columns appended, the way S5 was chosen (rank:ndcg, 2:1, variant A,
     depth 4, min_child_weight 10; `--grid` for S5's 4-point grid).
   - The same procedure on S5's features alone is the base.
   - Readings: tier 2 out of fold, and tier 1 from the refit over the dev set. **Headline:** the realistic readings
     (class 1 over refs >= 1, class 2 over would-be A and over would-be B, the regrouped would-be B), the paired
     differences against the base and the shipped S5 with their interval widths, and the expected-board table.
     **Secondary:** tier 1 per condition and the 20/40/40 mix over all dev molecules (labelled "includes would-be 3;
     not a test-like class-2 reading"), the would-be groups and the np slice at the mix, the regrouped line. The JSON
     keeps the keys of before the dev set (`tier1`, `tier1_paired`, `groups`, `regrouped_would_be_B_class2`) and adds
     `realistic`, `set`, `final_slice`, `molecules_read`; `--final` writes the slice's readings to `stack_final.json`
     and `.md` beside it.
   - `--keep-ids` trains and reads on the clean subset only.
   - `--export --register` writes `predict/rerank_model_<label>.json` and adds the variant `merge_rerank_<label>` to
     `predict/merge_params.json`. Every variant there is a method (`predict.methods.MERGE_METHODS`), so
     `predict.run`, `benchmark/baselines.py` and `deploy/kaggle.py` accept it.
   - **Exported variants side by side**, no training: `rankers/compare.py --methods <first> <others...> [--keep-ids
     <file>] --label <dir> --name <stem>` scores each variant's exported model on tier 1's tables and reads them over
     the same dev molecules: the same headline and secondary readings, every method paired against the first
     (`results/rankers/<dir>/<stem>.json` and `.md`). Variants trained on different clean subsets are compared on the
     intersection of the subsets, where every one of them is honest.
4. **End to end and the skew check**:
   ```
   benchmark/baselines.py --methods merge_rerank_<label> --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB --tiers 1
   ```
   This writes `results/benchmark/merge_rerank_<label>@poolAB_t1_*`, with the run record in
   `results/rankers/runs_*.json`. `rankers/skew.py --method merge_rerank_<label>` compares it molecule by molecule
   with the tables read by the same exported model, over all of tier 1 (a consistency check, not a reading: it does not
   split off the final slice, so do not read its or the end-to-end run's per-molecule files on the slice's molecules).
   S5's check found 0 molecules differing, and so should yours: a difference is train/serve skew.
   - **One guess per metric key** (since 2 November 2026, `results/benchmark/hygiene/README.md`, F1): the re-ranked
     list drops a candidate whose SMILES has the metric key of an earlier one before the cut at 25
     (`predict.merge.dedup_by_metric_key` in `predict.rerank.Reranker.lists`; `rerank.dedup: false` turns it off), and
     every table reading of a model's order mirrors it (`benchmark.merge_rerank.order_key`, from the candidates' metric
     keys in `build/rankers/hygiene/candidate_metric_keys.parquet`, `benchmark/hygiene.py metric-keys`). A new candidate
     table needs its keys added there, or its readings skip the rule (with a line on stderr) and the skew check fails.
   - **No guess without a metric key** (since 3 November 2026, `results/rankers/scope/README.md`, "Review"): a candidate
     whose SMILES RDKit cannot parse, or parses but InChI cannot take (RDKit's InChI raises: a silicon cation of S4's
     whole lists), can never match an answer, and a scorer computing its key may raise on it, voiding the submission.
     `dedup_by_metric_key` leaves it out before the cut at 25, so the next candidate takes its slot, whatever
     `rerank.dedup` says; `order_key` gives such a row -inf, as a repeated key; `benchmark/scorer.py` counts such a guess
     as a miss (`key_and_composition` gives no key) instead of raising. No candidate of the TOP-100 or `_top300` tables
     lacks a metric key, so no reading and no skew check changes.
5. **Kaggle**, under the lock (below).

## The dev set, the final slice and the finals rule

Tier 1 had become a selection set: every variant was read there and the best chosen. Since 2 November 2026
(`docs/evaluation/rankers_review.md`) it is split once:

- **The final slice**, `benchmark/frozen/final_slice_t1.txt` (`rankers/final_slice.py`, committed): a seeded 30 % of
  tier 1's would-be A and B molecules, stratified by (would-be tier, slice), seed 0: 488 molecules (would-be A gnps
  303, np 74, tb 7; would-be B gnps 104), md5 `17a8b76f9649527754297aaee448260f`. `rankers/final_slice.py --check`
  recomputes it byte for byte. Exclude these ids from anything that trains or tunes.
- **The dev set**: the rest of tier 1 (2,146 molecules, 1,010 of them would-be 3, of which only 5 have a reference
  spectrum and enter class 1; `results/rankers/review_counts.json`, `tier1_composition.all`). Every tier-1 reading of
  `stack.py`, `compare.py` and `report.py` is over it by default.
- **The realistic readings** (`rankers/realistic.py`): class 1 over the molecules with at least one reference spectrum,
  class 2 over would-be A and over would-be B, the regrouped would-be-B class 2. The all-molecule 20/40/40 mix holds
  the would-be-3 molecules' class-2 reading, which rewards the tier-A flag the answer has only through library
  membership, and the class-1 reading of molecules without references; it is secondary.
- **The expected board delta** of a paired comparison: 0.19 × d(class 1, refs >= 1) + 0.28 × d(class 2, would-be A) +
  p2B × d(regrouped), class 3 at 0, for p2B 0, 0.1, 0.2 and 0.3 (the shares from `results/kaggle/README.md`, "The
  readings of 29 October 2026"), with a joint-bootstrap interval.
- **`--final`** (all three readers) writes the final slice's readings to their own record, `<stem>_final.json` and
  `.md` beside the dev record `<stem>.json` and `.md`, which never holds them. Once every file of the run exists it
  appends one line to `results/rankers/final_reads.log`: UTC time, git commit, what was read (the slice file with its
  md5 and the command as run) and the files written. Read the final slice once per candidate final, never to choose
  between variants.

**Current selection policy:** [POLICY.md](../POLICY.md#scientific-integrity). The definitions and commands above
explain the historical readers; new comparisons use the versioned lab suite.

## Packaging a scorer for Kaggle

The kernel has no internet. `code.zip` ships every `.py` under `predict/` (subpackages included), every
`predict/rerank_model*.json` and `predict/scorers/**/*.json|*.txt`. Anything larger (model weights, tables, wheels
the image lacks) goes into the method's own private dataset. Declare it in the variant:

```json
"kaggle": {"datasets": [{"slug": "mass-spec-mist", "local": "build/rankers/mist/kaggle_dataset"}], "gpu": false, "pip": []}
```

- `datasets`: attached to the kernel; in the dry run each is linked from its `local` directory to
  `/kaggle/input/datasets/<slug>`. Find files with `predict.scorers.find_input(pattern, local=...)`.
- `gpu`: run the kernel on a GPU. Only when the CPU run would exceed about 6 hours; record why.
- `pip`: packages Kaggle's image has that the dry run's fresh venv lacks.

Upload the dataset with `python -m deploy.kaggle upload --dir build/rankers/<name>/kaggle_dataset --slug <slug>`.

## The Kaggle lock

The agents share one kernel (`mass-spec-submit`), one code dataset (`mass-spec-code`) and `build/kaggle/`. Run
everything from `build-code` to `record` holding the lock, and release it straight after:

```
rankers/kaggle_lock.py wait --owner <your branch> --purpose "<what you submit>"
python -m deploy.kaggle build-code --method merge_rerank_<label>
python -m deploy.kaggle dry-run --methods merge_rerank_<label>          # must pass (placeholder MRR >= 0.99)
python -m deploy.kaggle upload --code                                   # and your own dataset, if any
python -m deploy.kaggle push --method merge_rerank_<label>
python -m deploy.kaggle submit -m "<what it is, the commit>" --wait 3600
python -m deploy.kaggle record
rankers/kaggle_lock.py release --owner <your branch>
```

Each submission is recorded in `results/kaggle/v<version>/`, a row of `results/kaggle/README.md` and
`results/kaggle/submissions.csv`, on your branch.

## Worktrees

Use `lab new NAME --owner OWNER --hypothesis TEXT --owns PATH` from the manager checkout. See
[manager startup](../docs/agents/manager.md), [independent-agent startup](../docs/agents/independent.md), and
[ownership policy](../POLICY.md#lab-tooling). The old `link_worktree.sh` helper is retired because it
linked writable build and environment directories across agents. It now exits without creating links.

## Regrouped training rows (`rankers/regroup.py`)

Every tier-2 answer is a library molecule, so the training rows never hold a tier-B answer and the trees learn that
tier B is never the answer. The regrouped tables re-tier every tier-2 molecule's accepted answers through the method's
own retier path (`predict.merge.MergeRanker(retier=...)`, the path of `rerank_t1_retier.parquet`), and `stack.py` can
append them to the training rows. The build, the rule and the readings: `results/rankers/regroup/README.md`.

1. **The tables** (class 2 only; the plain tables and tier 1's retier table are not rebuilt):
   ```
   benchmark/rerank_features.py --tiers 2 --retier-all keep resample --processes 4
   ```
   writes `build/merge/rerank_t2_retier_keep.parquet` (the pool's counts as they are) and
   `rerank_t2_retier_resample.parquet` (the retiered keys take the PubMed, patent and taxa counts of one seeded
   tier-B candidate of the molecule's 5 ppm window, per molecule), with the record `results/rankers/regroup/tables.json`.
   The shared caches are read only; what they lack goes to `build/rankers/regroup/`.
2. **The score tables**: `rankers/score.py --scorer <name> --tier 2 --retier --variant resample` (and `keep`), written
   to `build/rankers/<name>/scores_t2_retier_<variant>.parquet`. `rankers.common.table_name`, `candidate_table` and
   `score_path` take the variant.
3. **The stacked test**: `rankers/stack.py ... --retier-train resample --retier-weight-share 0.20` appends the
   regrouped lists as extra class-2 queries (never replacing the plain rows), in their molecule's fold, each with the
   query weight 2 W / (1 − W) (W = 0.2: 0.5 against 2.0 for a plain class-2 list); `--retier-eval resample` reads them
   out of fold without training on them (the control). `--keep-ids` restricts them like the plain rows. The tier-2
   out-of-fold reading stays on the plain rows; the regrouped lists' out-of-fold class 2 is a line of its own, and the
   per-molecule out-of-fold reciprocal ranks go to `build/rankers/regroup/oof_<label>.parquet`.
4. **Keep ids without the final slice**: `rankers/regroup.py keep-ids --slice <final_slice_t1.txt>` writes
   `build/rankers/regroup/dev_all.txt` and `dev_glacier_clean.txt`.
5. **Two exported models paired**: `rankers/regroup.py compare --models <A> <B> --keep-ids <file> [--rule]`
   (`predict/rerank_model_<label>.json`, scorers from the export's meta): per condition, the would-be groups, class 1
   over the molecules with a reference, the regrouped table, the tier-2 out-of-fold readings, and the expected board
   delta at p1 = 0.19, p2A = 0.28, p2B ∈ {0, 0.1, 0.2, 0.3}.

## The pool's evidence and the candidate's structure (`predict/scorers/poolprior.py`, `rankers/poolprior/`)

`results/rankers/poolprior/README.md` has the build, the rule and the reads. The scorer `poolprior` (52 columns: the
pool's 13 link flags beyond the tier, PubChemLite's 11 annotation categories and the taxonomy lineage by kingdom and
source of the candidate's tier-A row, from the shipped table `build/rankers/poolprior/kaggle_dataset/poolprior_tierA.parquet`
written by `rankers/poolprior/build_table.py`; NP-likeness, the SA score and 17 structure counts and ratios of the
candidate's SMILES, with np's rank, z and gap within the list) and its two selections `poolevid` (the evidence alone)
and `poolstruct` (the structure priors alone), whose score tables `rankers/poolprior/derive.py` derives from poolprior's
by renaming. `rankers/poolprior/run.sh` has every stage, `tables.py` records the tables' md5s, `register.py` registers a
winner as a copy of S1's variant marked not a submission candidate, with the dataset `mass-spec-poolprior`.

## Per-fold frag2 loss tables (`rankers/folds.py`)

frag2's loss table (`predict/scorers/frag2_losses.json`, `frag2_loss_nb` and its `_rank` and `_gap`) is fitted on every
tier-2 class-2 answer, so a tier-2 out-of-fold reading with frag2 columns read each test molecule with a table its own
answer helped fit. Since 2 November 2026 (`results/benchmark/hygiene/README.md`, F5) the out-of-fold test rows take the
frag2 columns from a table fitted without their molecule; the training rows, the refit on all of tier 2, the tier-1
readings and the export keep the shipped table, as serving does.

```
rankers/folds.py write                                   # the stack's 5 GroupKFold folds of the plain tier-2 table, build/rankers/hygiene/
rankers/frag2/losses.py --tier 2 --fit --molecules build/rankers/hygiene/train_fold{k}.txt --out build/rankers/hygiene/frag2_losses_fold{k}.json
rankers/score.py --scorer frag2 --tier 2 --fold {k}                       # scores_t2_fold{k}.parquet: fold k's test molecules
rankers/score.py --scorer frag2 --tier 2 --retier --variant {keep,resample} --fold {k}
rankers/folds.py check                                   # only the three loss columns differ from the full table
```

frag3 has per-fold tables of its own (`build/rankers/frag3/frag3_losses_fold{k}.json`, `rankers/frag3/losses.py --fit
--all-folds`; `rankers.folds.FOLD_SCORERS`), scored and used the same way (`rankers/score.py --scorer frag3 --fold k`, the
record's `frag3_fold_losses`; `results/rankers/frag3/README.md`).
`rankers/stack.py` uses them whenever frag2 is among `--scorers` (the record's `frag2_fold_losses`); `--in-sample-losses`
reproduces the readings of before. A run restricted by `--keep-ids` draws other folds; each test molecule still takes the
table of its own fold of the full set, which never saw its answer. The fold files record the md5 of the table they were
drawn on: rebuilding `rerank_t2.parquet` means rerunning the five steps.

## The resampled regrouped reading, the round cap and the leader threshold (`rankers-regroup2`)

`results/rankers/regroup2/README.md` has the builds, the rules and the readings.

- **Tier 1's regrouped table with the counts resampled**: `benchmark/rerank_features.py --retier-t1 resample` writes
  `build/merge/rerank_t1_retier_resample.parquet`. That is the would-be-B molecules through the retier path of
  `rerank_t1_retier.parquet`, with the resample override of tier 2's tables. Score it like the other tables
  (`rankers/score.py --scorer <name> --tier 1 --retier --variant resample`).
- **Who reads it**: `rankers/stack.py` and `rankers/regroup.py compare` read it whenever it and its score tables exist
  ("regrouped, counts resampled"). The headline expected board then takes the mean of the two regrouped tables'
  differences as its regrouped term (`expected_board_mean`, `board_mean`). `rankers/compare.py` and
  `rankers/report.py` still read the kept table only.
- **`rankers/stack.py` options**: `--max-rounds N` (the inner split's round cap), and `--save-oof --oof-dir <dir>` (the
  out-of-fold rr and the stacked model's out-of-fold margins).
- **Does the cap bind?** `rankers/cap_check.py --label <run> --rounds N` trains a regrouped run's stacked-refit inner
  curve past its cap (nothing refit or exported) and reports the best round within the cap and within N.
- **Variant B's leader threshold**: `rerank.leader_threshold` in a variant (default `cutoff`), mirrored by
  `benchmark.merge_rerank.order_key(..., threshold=)` and honoured by `rankers/skew.py`. The readers of `stack.py`,
  `compare.py` and `report.py` read variant A.

## Tables of another ranker checkpoint (`--tag`, `rankers-b75`)

`results/rankers/b75/README.md` has the build, the rule and the read. `benchmark/rerank_features.py --top N --checkpoint
CKPT --pool-embeddings STEM --tag TAG` builds the scope's tables with another ranker (`rerank_<table>_top<N>_<TAG>.parquet`;
the caches under `build/rankers/<TAG>/`, `rankers.scope.use_tag`; seed its fragments with `rankers/scope.py seed --tag TAG`,
key its candidates with `metric-keys --top N --tag TAG`); `rankers/score.py`, `rankers/stack.py` and `rankers/folds.py
check` take `--tag`; `rankers/scope.py compare --pair A N:TAG B N` pairs two sides by their tables (`--oof LABEL=PATH` adds
the tier-2 out-of-fold pairing). A variant runs with another ranker through a `ranker` block in `predict/merge_params.json`
(`predict.ranker.variant_ranker`: `checkpoint` and `pool_embeddings` globs within its dataset, `local` the dataset's
directory under `build/`, `tag` its tables); no variant has one, and without one every caller keeps its checkpoint.


## The CASMI 2022 set as a cheap reading (`rankers/casmidiag/`, branch `casmi-diagnostics`)

`results/benchmark/casmi2022/README.md`, sections 9 and 10. `rankers/casmidiag/tables.py features` builds the 392 new
molecules' candidate table at the submitted scope through the served path (`--tag` with `--checkpoint` and
`--pool-embeddings` for another ranker's table); `rankers/score.py --scorer <name> --external casmi` (or `casmi_<tag>`)
scores it; `rankers/casmidiag/read_casmi.py --models <labels> --name <stem> --log "<what>"` reads any exported model on
it against S1's and poolstruct's served reads, per group with paired intervals, and appends the read to the set's
append-only `reads.log`. The table path reproduces the served reads exactly (0 of 392 molecules differing).
`rankers/casmidiag/diagnostic.py` is the recall diagnostic over the whole-list positions table (`tables.py positions`).
`rankers/casmidiag/run.sh` runs a job with the memory logger (AGENTS.md); since 4 November 2026 the logger records peaks and never kills.

## ISDB's simulated spectra (`predict/scorers/isdb.py`, `rankers/isdb/`, branch `rankers-isdb`)

`results/rankers/isdb/README.md` has the source, the index, the rule and the reads. `rankers/isdb/build_index.py parse keys
tiera dataset` parses ISDB's LOTUS energy-summed MGFs (`data/isdb/`) with `clean/readers.py`, keys them by the metric key,
maps the pool's tier-A rows onto them and writes the dataset `mass-spec-isdb` (`build/rankers/isdb/kaggle_dataset/`:
`isdb_spectra.parquet`, `isdb_tierA.parquet`, the manifest). The scorer `isdb` (7 columns) compares the molecule's spectra
with the candidate's CFM-ID prediction by GLACIER's cosine and gives **NaN to every row the list holds as tier B**
(`MoleculeInput.tier_b`; it refuses a list without tiers), so that a regrouped table's retiered answer cannot carry its
prediction. `rankers/isdb/coverage.py` records the coverage and the AUC of "has a prediction" for "is the answer";
`rankers/isdb/run.sh` runs every job under the memory watchdog.

## Matrix scorers, the gate and the prior's knob (`rankers/gate/`, branch `rankers-gate`)

`results/rankers/gate/README.md` has the rules, the reads and what was learned (neither fix adopted).

- **A matrix scorer** sets `Scorer.matrix_inputs` (column names of the re-ranker's matrix: FEATURES or columns of
  scorers listed before it in `rerank.extra`) and reads them as `MoleculeInput.matrix`: `predict.rerank.Reranker.extra_features`
  passes the matrix assembled so far, `rankers/score.py` the candidate table's and the earlier score tables' columns joined
  by key (the manifest records their md5s: rebuild the matrix scorer's table whenever a source changes). `gate`
  (`predict/gate.py`, `predict/scorers/gate.py`) is one: seven per-list columns from S4's order, the tier and a fixed
  physics order.
- **The prior as a knob** (`predict/prior.py`): an export trained on a declared feature subset (`rankers/stack.py
  --drop-features`, meta.feature_subset) with a documentation prior (`--prior-file`, meta.prior) is served as the trees'
  margin plus `rerank.prior_beta` times the prior (or the export's meta.prior_beta), by the Reranker and by every reader of
  exports (`rankers/scope.py` and `regroup.py` model_of, `read_casmi.py`, `skew.py`); `rankers/gate/curve.py` reads a
  whole beta grid on the dev set, tier 2 out of fold and CASMI.

## The three CASMI gains stacked (`rankers/stack3/`, branch `rankers-stack3`)

`results/rankers/stack3/README.md` has the rule, the reads and the verdict (not adopted). `rankers/glacier2/presimulate.py
--tag TAG` makes glacier2's simulations for another ranker checkpoint's tables; `rankers/casmidiag/read_casmi.py --recorded
LABEL=PATH` also pairs a model against a recorded table read's per-molecule file (`<name>_<model>.rr.csv`) without reading
that model again. `rankers/stack3/stack3.py` records the tables (`tables`), the decision (`decide`), each job's time and peak
memory (`jobs`) and the Kaggle projection from records (`projection`); its `dataset` and `register` (a variant with a
`ranker` block naming the b75 dataset) and `unchanged` were not run, the rule having failed.

## A third candidate pool, tier C (`rankers/tierc/`, `predict/merge.py` step 4b, branch `rankers-tierc`)

`results/rankers/tierc/README.md` has the table, the rule, the reads, the checks and the Kaggle probe (kernel v17,
public 0.401 against P's 0.404: not kept); `experiments/tierc.md` is the experiment's memory. What stays on main is
tooling, inert without its block:

- **The block.** A variant's `tier_c` block (`{"table", "local", "factor"}`; `predict.merge.TierC`, `tier_c_spec`,
  `with_tier_c`) adds a tier-C table's rows within 5 ppm to the main window under the key `tc:` + metric key, embedded on
  the fly. The fill holds none. The trees and the scorers read such a row as an undocumented tier-A row
  (`tier_b` 0, `tier_factor` 1). `side_spec` changes only for a variant with the block. No registered variant has one:
  `rankers/tierc/register.py` writes the submitted variant in a private worktree only, because `champion.json` pins
  `predict/merge_params.json`.
- **The benchmark's side.** `benchmark/rerank_features.py --tier-c TABLE --top N --tag TAG` builds the tables with the
  class-3 condition, which keeps the twins of the hidden answers. `benchmark/baselines.py` takes `--tier-c-table`,
  `--molecules`, `--out-dir` and `--results-dir`. `rankers/scope.py key_smiles` reads `tc:` keys, and `rankers/score.py`
  scores a table's class-3 rows. `lab evaluate` cannot read such a candidate: the suite holds one candidate table for
  both sides, and has no class 3.
- **The scripts** (`rankers/tierc/*.sh`, `read.py`, `skew.py`, `casmi_read.py`) are the historical commands of 4 November
  2026. They write the shared `build/rankers/tierc/` and name the unregistered variant, so rerun them only in a private
  worktree, under the current [policy](../POLICY.md).

## The class-3 channel with GLACIER features and ISDB relatives (`rankers/class3_ab/`, `predict/class3/`)

`results/rankers/class3_ab/README.md` has the fit, the subset checks and the Kaggle submission (kernel v19, public 0.399
against P's 0.404: not kept). What stays on main is tooling, inert without a variant whose `class3` block sets
`"glacier": true` or `"isdb": true`: `predict/class3/glacier.py` (A), `isdb.py` (B, the Kaggle dataset
`mass-spec-isdbref`), their shared use in `channel.py`, and the model `predict/class3/channel_ab.json`. No registered
variant sets either key; `rankers/class3_ab/register.py` writes the submitted variant in a private worktree only.

## Changing the serving path: the fast exact check and the local settings (`rankers/perf/`)

`results/rankers/perf/README.md` has the profile, the proofs and every timing (all measured on the laptop, an Apple
M4 Max). A change under `predict/`, `ranker/` or `pool/` that must leave the submissions unchanged can be checked like
this while iterating (a subset run took 36 s there, the cache check about 70 s). The commands need the kernel's data
files (`build/kaggle/dataset`), which are not yet on the remote:

```
.venv/bin/python -I rankers/perf/serve.py data                      # once: the kernel's data files, hard-linked into build/rankers/perf/data
uv venv --python 3.13 build/rankers/perf/venv && uv pip install --python build/rankers/perf/venv/bin/python -r rankers/perf/requirements_dry_run.txt   # once: the dry run's versions
.venv/bin/python -I rankers/perf/serve.py subset --n 40 --seed 0    # once: build/rankers/perf/subset_40.parquet
# from a worktree of main, then from yours (each run gets an empty GLACIER cache of its own, as the kernel):
GLACIER_WORKERS=12x1 PYTHON_CPU_COUNT=4 build/rankers/perf/venv/bin/python rankers/perf/serve.py run --label sub40_main --spectra build/rankers/perf/subset_40.parquet --processes 12
GLACIER_WORKERS=12x1 PYTHON_CPU_COUNT=4 build/rankers/perf/venv/bin/python rankers/perf/serve.py run --label sub40_mine --spectra build/rankers/perf/subset_40.parquet --processes 12
.venv/bin/python -I rankers/perf/serve.py compare build/rankers/perf/runs/sub40_main/submission.csv build/rankers/perf/runs/sub40_mine/submission.csv   # must be 40 of 40 identical
.venv/bin/python -I rankers/perf/glacier_cache_check.py --n 2000    # a GLACIER change: the score tables' cached simulations recomputed, bit for bit
```

`serve.py run` takes the kernel's 4 CPUs (4 processes, 4 torch threads) from `PYTHON_CPU_COUNT=4`, which only the dry
run's Python 3.13 venv reads, and only without `-I` (`-I` and `-E` ignore the `PYTHON*` variables; `.venv` is Python 3.12
and has none): run it with `build/rankers/perf/venv/bin/python` as above, never `.venv/bin/python -I`, or the run takes
every CPU of the machine and as many torch threads. `run` refuses to start when `os.cpu_count()` is not the count asked for.

None of this gates a push. Since 6 November 2026 [POLICY.md](../POLICY.md#before-a-kaggle-submission) requires only
the 40-molecule subset check before a submission, plus one subset run of a new variant as a crash check. The full
checks below are diagnostics, run when a question needs them (for example, to locate a difference the subset check
found):
- the full placeholder comparison: `serve.py run` without `--spectra`, against the last submitted commit;
- the tier-1 skew check: `sh rankers/perf/e2e_skew.sh <suffix> <cache dir>`. It runs P end to end, then
  `rankers/skew.py`. It writes tracked files under `results/benchmark/` and `results/rankers/`, so restore them
  afterwards.

**GLACIER's worker layout.** Since 5 November 2026 GLACIER uses every CPU by default outside Kaggle: a batch of 256 or
more uncached simulations runs on `cpu_count // 4` workers of 4 torch threads, each doing what the kernel's 4-thread
in-process run does (`GLACIER_WORKERS=<N>x<T>` overrides it, `GLACIER_WORKERS=off` forces in-process). Simulations are
not bit-identical across machines: on the remote box 4 and 8 threads agree to about 1e-5 while 1 thread and the
laptop-built caches differ more. The laptop-era notes below are kept for their record (never a variant's, never the
kernel's):

- `GLACIER_WORKERS=<N>x<T>` runs the uncached GLACIER simulations on N worker processes of T torch threads, one pair at
  a time as before, kept and cached in the serial order. T must be 1, 2, 4 or 8 (the counts that reproduce the
  default 4 threads bit for bit here; 3 does not). 12x1 is the fastest measured (1.9 to 2.1 ms a simulation against
  14.8 serial). It applies to every caller of the scorer (`predict/run.py`, `benchmark/baselines.py`,
  `rankers/score.py`). On another machine or torch, check it first with `rankers/perf/glacier_profile.py layout --layout <N>x<T>`.
- `--processes 12` (`predict/run.py`, `serve.py run`): the per-item worker pools (fingerprints, fragments, frag2,
  poolstruct, metric keys, the analogue search) at 12; torch's threads stay at 4 (`--threads`).
- `sh rankers/perf/local_jobs.sh table|casmi <label>`: the tier-1 table build at scope 300 and P's CASMI 2022 served read,
  as timed in `results/rankers/perf/README.md`.
