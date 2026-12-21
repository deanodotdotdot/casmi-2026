# en-bondcut: pre-registration of stage 2 (6 November 2026)

**A user-directed stage 2, outside the original pre-registration, and exploratory.** Both stage-1 candidates missed
their gate. The physical table read −0.0215 and the fitted fallback +0.0098 [+0.0069, +0.0127] against a +0.01 bar
(`README.md`). The original rule was to stop there. The user asked for stage 2 on the fitted fallback
(`build/lab/task_stage2.md`), and this file is committed before the candidate refit is trained and before any tier-1
reading.

- **The base refit was already running.** It was started minutes before this commit, involves no fragbde column, and
  nothing of it has been read.
- **The machinery is en-adduct's, copied** (`/home/dean/mass-spec-en-adduct`, commit `5d9d3eb`, read only), as its
  `PREREGISTRATION_STAGE2.md` describes. Only the names change.

## The one candidate

**The columns.** All 10 served columns of `predict/scorers/fragbde.py` version 2, in its order, appended after the
champion's 92 features: `explained`, `weighted`, `disc`, `llr`, `min_e`, `weak3`, and the rank and gap of `weighted`
and `llr`. The physical table, column subsets and other weight forms are not run.

**The energies and their folds** (fitted, not physical; every fragbde column depends on them, so all 10 are fitted
features):

- **Tier-1 dev rows, and tier-2 training and refit rows,** take the table fitted on all 3,017 tier-2 class-2 molecules
  with an answer and a same-formula rival. It sits in `fragbde_params.json` under `"fitted"` (commit `2b21b0a`,
  `rankers/fragbde/fit.py --serve`) and is what the scorer serves. Tier-2 training rows therefore carry in-sample
  information, as frag2's loss columns do under the recipe's legacy protocol. Tier 1 is clean of it.
- **Tier-2 outer test rows** take the table fitted without the molecule's source fold: `fitted_energies.json`,
  recomputed identically at `2b21b0a`.
  - The source folds are the bundle's frag2 OOF provenance's.
  - Their training molecules are exactly the complements of `rankers/folds.py`'s folds, checked for all five.
  - So these are stage 1's out-of-fold tables.

**The tables.** `rankers/fragbde/tables.py blocks` scores every row of the bundle's five candidate tables:
- tier 2 ordinary and resampled;
- tier-1 dev ordinary, kept and resampled.

It works per condition and molecule, as the lab's `score` producer does, and computes each list exactly as
`FragbdeScorer.score` serves it (`tests/test_fragbde.py`). The tier-2 OOF blocks join the bundle's frag2 OOF columns
with fragbde's out-of-fold columns, as en-adduct's do.

## The fit (both arms identical but for the columns)

- **The procedure.** The champion-training recipe's `labtools.stages.stack_fit.train`, through
  `rankers/fragbde/refit.py`, which is en-adduct's wrapper with only the candidate arm renamed:
  - rank:ndcg, depth 4, min_child_weight 10, seed 0, 2:1 class weighting;
  - regrouped resampled lists at weight share 0.2;
  - five outer molecule-grouped folds;
  - the best ndcg@25 round of 800 on a grouped 20 % inner split, then a refit;
  - on the bundle's 699 GLACIER-clean tier-2 molecules.
- **Threads.** XGBoost threads 12 and `OMP_NUM_THREADS=12`. The wrapper refuses to run otherwise (en-adduct's
  finding 4).
- **The one deviation from `lab run`, the same for both arms:** the regrouped molecules are checked to be a subset of
  the ordinary ones, not equal to them (17 of the 699 have no regrouped list).
- **Base arm** `--arm base`, the champion's 92 features; **candidate arm** `--arm fragbde`, 102 features.

**Reusing en-adduct's base.**
- **If identical:** my base refit's model is compared with en-adduct's
  (`/home/dean/mass-spec-en-adduct/build/rankers/adductfit/fit_base/model.json`) with `meta.trained_on` removed, the
  only field the wrapper's name changes. Their `inputs.json` must also match: the same input sha256s and parameters.
  If both are identical, en-adduct's base dev reading (run `en-adduct-base`) is reading 2, and its prediction files
  are reading 3's baseline.
- **Otherwise** I run the base dev reading myself (`rankers/fragbde/base_refit.json`) and use it for readings 2
  and 3.
- **The rationale.** Either way, readings 2 and 3 use a base model identical to my own refit. This is how the brief's
  "verify the identical procedure, inputs, folds and thread settings" is checked: by reproducing the model.

## The readings

Tier-1 dev, under the bundle's policy: the `dev-v2-top300` suite, dev without the final slice, intersected with the
GLACIER-clean keep ids. Serving is the champion's registered method: variant A, leader threshold 0.7, one guess per
metric key. The readings run through the recipe's `predict` and `evaluate` stages with the refit models as file inputs.

1. **Candidate refit against the champion** (`rankers/fragbde/candidate_refit.json`).
2. **Base refit against the champion** (context; en-adduct read −0.0026 [−0.0073, +0.0019] at a tier-B share of 0.2).
3. **Candidate refit against the base refit.** The two runs' prediction files go through the same evaluator with the
   same suite inputs (`rankers/fragbde/stage2.py cross`). This is the paired effect of the columns alone.

**For each reading:**
- the five required paired deltas: class 1 with references, class 2 would-be A, class 2 would-be B, regrouped
  would-be B kept and resampled, each with the evaluator's 95 % interval;
- the expected board delta at tier-B shares 0, 0.1, 0.2 and 0.3 (`rankers.realistic.board_reading`, regrouped term
  "kept", its joint bootstrap), with the "mean" term reported beside it.

**Also:**
- the tier-2 out-of-fold delta, candidate against base: the plain rows of the 699 molecules; class 2, class 1 and the
  20/40/40 mix; a bootstrap over molecules, 2,000 resamples, seed 0;
- the trees' total-gain share of fragbde's columns in the candidate model;
- the Kaggle cost: `rankers/fragbde/cost.py` at 4 processes with the served table, projected from frag2's calibrated
  scope-300 Kaggle time, against the 2,500 s budget.

## The verdict

**Worth a follow-up** if and only if the expected board delta at a tier-B share of 0.2 (the "kept" term) is positive
with its interval's lower limit at or above 0 in **both** reading 1 and reading 3. Reading 2 is context. Nothing else
is run if this fails: no other variant, column subset or setting.
