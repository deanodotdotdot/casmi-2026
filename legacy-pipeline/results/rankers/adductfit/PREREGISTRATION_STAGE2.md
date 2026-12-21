# en-adduct: pre-registration of stage 2 (6 November 2026)

Stage 1's gate passed (`stage1.json`, commit `206b37f`). This file is committed before the adductfit refit is trained
and before any tier-1 reading of adductfit. The base refit (the same procedure without adductfit's columns) was started
before this commit; it involves no adductfit column and nothing of it has been read.

## The candidate

- **Columns appended:** all 23 columns of `predict/scorers/adductfit.py` version 1, in its order, after the champion's
  92 features. The likelihood columns serve with `predict/scorers/adductfit_params.json`, fitted on the 3,017 tier-2
  class-2 molecules with an answer and a same-formula rival (`rankers/adductfit/tables.py params`; identical to stage
  1's in-sample table).
- **Tables:** `rankers/adductfit/tables.py blocks` scores every row of the baseline bundle's five candidate tables
  (tier 2 ordinary and resampled; tier-1 dev ordinary, kept and resampled) with the scorer, per condition and molecule
  as the lab's `score` producer does, bound to the candidate files by `lab.candidates_sha256`.

## The fit (both arms identical but for the columns)

- The champion-training recipe's procedure, `labtools.stages.stack_fit.train` (rank:ndcg, depth 4, min_child_weight 10,
  seed 0, 2:1 class weighting, regrouped resampled lists at weight share 0.2, five outer molecule-grouped folds, the
  best ndcg@25 round of 800 on a grouped 20 % inner split, then a refit), XGBoost threads 12 (the recipe's), on the
  bundle's 699 GLACIER-clean tier-2 training molecules (`policy/train_ids.txt`).
- **Fitted features:** frag2's 22 columns, and for the candidate also adductfit's five likelihood columns (`llr`,
  `llr_spec`, `llr_rank`, `llr_z`, `llr_gap`), take source-fold values on outer test rows: the frag2 OOF provenance's
  folds, with adductfit's table refitted on each fold's training molecules. Training and refit rows use full values
  (the legacy protocol the recipe preserves).
- **One deviation from `lab run`, the same for both arms:** the adapter's `run()` refuses this bundle because 17 of
  the 699 molecules have no regrouped list. `rankers/adductfit/refit.py` builds the recipe's inputs, calls the
  adapter's own `_training_frame`, `_oof_matrix`, `FrameTier`, `train` and `export_xgb`, and replaces the equality
  check by a subset check, which is what the legacy `rankers.regroup.Augmented` (the champion's trainer) accepts.
- **Base arm:** the same, on the champion's 92 features (`--arm base`). **Candidate arm:** `--arm adductfit`.

## The readings

Tier-1 dev, the bundle's policy (the `dev-v2-top300` suite: dev without the final slice, intersected with the
GLACIER-clean keep ids; registered serving of the champion's method: variant A, leader threshold 0.7, one guess per
metric key), through the recipe's `predict` and `evaluate` stages with the refit models as file inputs:

1. **candidate refit against the champion** (the brief's `lab evaluate`; `experiments/en-adduct.json`);
2. **base refit against the champion** (`rankers/adductfit/base_refit.json`);
3. **candidate refit against the base refit**: the two runs' prediction files through the same evaluator
   (`labtools.evaluate.evaluate`) with the same suite inputs (`rankers/adductfit/stage2.py`): the paired effect of the
   columns alone.

For each: the five required paired deltas (class 1 with references, class 2 would-be A, class 2 would-be B, regrouped
would-be B kept and resampled) with the evaluator's 95 % intervals, and the expected board delta at tier-B shares 0,
0.1, 0.2 and 0.3 (`rankers.realistic.board_reading`, regrouped term "kept", 1,000 joint resamples, seed 0; the "mean"
term reported beside it). Also: the tier-2 out-of-fold delta of candidate against base (plain rows of the 699
molecules, class-2 MRR@25 and the 20/40/40 mix of the evaluator's conditions, bootstrap over molecules, 2,000 resamples,
seed 0), the trees' total-gain share of adductfit's columns in the candidate model, and the projected Kaggle cost per
candidate at 4 CPUs against the 2,500 s budget for the placeholder's 400 molecules.

## The verdict

**Worth a follow-up** if and only if the expected board delta at a tier-B share of 0.2 is positive with its interval's
lower limit at or above 0 in **both** reading 1 (the brief's rule, against the champion) and reading 3 (the columns
alone, against the same procedure without them). Reading 2 is context: it shows how far the refit procedure alone moves
from the shipped champion. No other variant, column subset or setting is run if this fails.
