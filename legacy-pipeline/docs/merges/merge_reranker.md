# The merge with fragmentation features and a tree re-ranker (30 October 2026)

The user's decision after the prior's submission (S4 `merge_prior`, public 0.253; `results/kaggle/README.md`,
`results/merge/README.md` "The documentation prior"): build the two items below, measure them locally, have a
fresh reviewer fix anything of medium severity or above, and then, **only if the expectation rule of section 4
holds, submit once**. This page is the build brief for the first agent; the reviewer and the submission are
separate steps that the session runs afterwards. The base is S4 as built: library hits with a mean cosine of at
least 0.7 first in cosine order, then the window (tier A at 10 ppm plus tier B at 5 ppm, tier-B scores times 0.6)
ordered by `z(score) + 0.15 · pop`, then the remaining hits, cut at 25 (`predict/merge.py`,
`predict/merge_params.json`, `docs/merges/merge_prior.md`).

What the board taught us, which shapes every rule here: the benchmark's answers are all library molecules, so any
feature that encodes library membership or documentation is flattered on the benchmark and transfers weakly to the
test (the ranker's +0.3 over blind became about 0.225 alone; the prior's +0.043 became +0.010). The re-ranker must
therefore be trained without membership features, read on the re-tiered groups as well as the plain ones, and
submitted only on the rule in section 4.

## 1. The fragmentation feature (`predict/fragments.py`)

- **Definition.** For a candidate SMILES, enumerate fragments by cutting up to two bonds: every single acyclic
  non-aromatic bond alone and in pairs, and pairs of bonds in the same ring (a ring needs two cuts); drop fragments
  below 2 heavy atoms. For each fragment take its monoisotopic mass with a hydrogen rearrangement tolerance of
  −2 to +2 hydrogens, as the ion the spectrum's polarity implies (protonated for positive mode, deprotonated for
  negative; `clean/adducts.py` has the masses). Match the query spectrum's peaks within 0.01 Da or 20 ppm, whichever
  is larger, each peak at most once. The feature per spectrum is the explained intensity share
  `Σ sqrt(intensity of matched peaks) / Σ sqrt(intensity of all peaks)` (the cosine's weighting), plus the share of
  peaks matched; per molecule the mean and the max over its spectra. Deterministic; RDKit and numpy only. Record
  the exact rules in the module docstring; this is a MetFrag-style check, not MetFrag.
- **Cost control.** Compute it only for the top K = 100 candidates of S4's order per molecule (the re-ranker's
  scope); molecules with more than 60 heavy atoms get single cuts only; log the milliseconds per candidate. On the
  benchmark that is about 580,000 fragmentations (use processes, as `benchmark.scorer.keys_and_compositions` does;
  cache the per-candidate fragment mass lists under `build/merge/fragments/` keyed by metric key). On Kaggle it is
  about 40,000 for 400 molecules and must stay under about 20 minutes on 4 CPUs; measure it in the dry run.
- **Checks.** Unit tests with hand-computed fragment masses on small molecules (ethanol, toluene, a small ring);
  the feature alone as an order over S4's top 100 (its MRR@25 on class 2 of both tiers, which should beat a random
  order of the same 100 and may or may not beat the ranker); the distribution of the feature for answers against
  non-answers per tier.

## 2. The feature table and the model

- **Rows.** Per tier, per condition (`class1`, `class1_k1`, `_k3`, `_k10`, `class2`), per molecule: the top 100
  candidates of S4's order (window candidates and library hits), with `is_answer` by the scorer's rule. Build them
  with the existing builders (`benchmark/merge_features.py`, `merge_features_ab.py`, `merge_prior.py`'s AB readings
  with the 10 ppm tier-A fill) extended, or a sibling script `benchmark/rerank_features.py`; one shared function in
  `predict/` must assemble the feature vector for both the table and the method, so that training and serving cannot
  drift.
- **Features (include).** The ranker's combined score, its z over the window, the S4 order rank, the window's margin
  and size, the number of candidates with the candidate's heavy-atom composition in the window (formula-group size),
  the candidate's mass error in ppm from the consensus mass, the tier (A or B) and the tier factor, `pop` and its two
  parts, `n_taxa`, the library cosine evidence (best cosine, mean cosine, matching share, number of spectra with a
  row, rank among hits, above-cutoff flag), the ranker's per-spectrum statistics (max, min, weighted mean), the
  fragmentation features of section 1, the molecule's spectrum count and polarity mix.
- **Features (exclude).** Anything that encodes library membership: `in_library`, `library_visible`, the pool's
  library-only status, the "would-be" label, and any flag from `pool_A.parquet` or the visible-library sets. The
  cosine evidence stays (it is 0 when no row matched). One ablation adds `library_visible` back, to show what it
  would do on the re-tiered groups; it is not the submitted model.
- **Model.** XGBoost (changed by the user on 30 October 2026, during the build, from scikit-learn's
  `HistGradientBoostingClassifier`; `xgboost` 3.4.1, CPU, added with `uv add xgboost` as the one new dependency):
  objective `binary:logistic` on `is_answer`, and `rank:ndcg` with qid = molecule (one query per condition and molecule)
  as a variant; max depth at most 4, eta 0.05, at most 400 rounds with early stopping on a grouped validation fold,
  `min_child_weight` around 50, `subsample` and `colsample_bytree` 0.8, a small grid. Training rows: tier 2, all five
  conditions, with sample weights such that the class-2 rows carry twice the weight of the four class-1 conditions
  together (the 20/40/40 spirit; per query for `rank:ndcg`); the even weighting as a variant. Model selection by 5-fold
  `GroupKFold` over molecules on tier 2, read on tier 1. Export: `save_model` to JSON, and, as the preferred inference
  path, the trees dumped into our own JSON (feature index, threshold, children, default direction, leaf value per node,
  the base score and the feature names) with a numpy predictor in `predict/`, so that inference needs no XGBoost and no
  version match; verify the JSON predictor against XGBoost's own `predict` on the tier-1 table to 1e-6 (mind the base
  score and the logistic transform). The fallback is XGBoost at inference if the Kaggle image has a compatible version
  (check it in the dry run and report the version), shipping the matching manylinux wheel only if needed.
- **Prediction and order.** Per molecule, sort the top 100 by predicted probability; candidates beyond the top 100
  keep S4's order behind them; cut at 25; the fallback guess when empty. Two variants, chosen on tier 2 and read on
  tier 1: (A) the full re-rank; (B) leader-safe: S4's rank 1 is kept when it is a library hit above the cutoff and
  positions 2 to 25 are re-ranked.
- **Readings.** Tier 1 plain: every condition, the four mixes, the np slice and the linked subset, paired against S4
  and S0 (`benchmark.scorer.paired_difference`). Tier 1 re-tiered: class 2 on the 1,278 would-be-A and the 346
  would-be-B molecules, the way `benchmark/merge_tierb.py` reads them (the 346 answers out of tier A), paired
  against S4. Tier 2: the grouped-CV score (every molecule scored by the fold that did not train on it). Permutation
  importances on tier 1 to show what drives the model. Ablations: without the fragmentation features, without `pop`,
  without the library cosines, with `library_visible` added. Everything in `results/merge/reranker.json` and a
  section "The tree re-ranker and the fragmentation feature" in `results/merge/README.md`, with the spread (0.011
  tier 1, 0.004 tier 2, 0.056 np) as the bar.

## 3. The method `merge_rerank` (S5)

In `predict/merge.py` (or `predict/rerank.py` imported by it): S4's order, the fragmentation features on its top
100, the shared feature assembly, the JSON model's probabilities, the chosen variant's order, the fill and the
writer unchanged. Registered as `merge_rerank` for `predict/run.py`, `benchmark/baselines.py` and `deploy.kaggle`.
The end-to-end run through `baselines.py` (both tiers, six conditions, pool AB) must reproduce the table-based
reading within 0.005 per condition (the train/serve skew check); the scores recorded like the others, the rows
added to `benchmark/README.md` and "The method end to end". Packaging on the small code dataset path
(`deploy.kaggle build-code`, `upload --code`, as `merge_prior` did): `code.zip` gains `fragments.py`, the model
JSON and the parameters; the dry run (`dry-run --methods merge_rerank`) must pass on the placeholder with the
timings logged, and the placeholder's MRR is a check in itself: every placeholder molecule is a library molecule at
cosine 1.0, so a re-ranker that demotes those leaders is broken. **Do not push the kernel and do not submit**: the
build stops after the dry run and the report; the review and the submission are separate steps.

## 4. The expectation rule for the one submission (written before the runs)

S5 is submitted once, only if all of the following hold at the variant chosen on tier 2:

1. tier 1, 20/40/40 mix, paired S5 − S4 above +0.011 with the 95 % interval excluding zero (plain reading);
2. tier 1 re-tiered class 2: S5 − S4 at least −0.005 on the would-be-A group and at least 0 on the would-be-B group;
3. tier 2 grouped-CV, 20/40/40: S5 − S4 above +0.004 with the interval excluding zero;
4. the np slice's 20/40/40 reading does not fall by more than 0.056;
5. the dry run passes with the placeholder MRR at or above 0.99 for the chosen variant;
6. the reviewer's findings of medium severity or above are fixed and the readings above still hold after the
   fixes.

If any fails, nothing is submitted and the report says which failed and by how much.

## 5. Rules and the report

Those of `docs/merges/merge_build.md` section 5 and `docs/merges/merge_prior.md`, with: the branch `merge-rerank` from `main`
(which holds S4); no Kaggle push or submission by the build agent; scikit-learn allowed (it is already in the
environment and in `uv.lock`), and XGBoost (the user's change of model), no other new dependency; the commit identity and the `Co-Authored-By: Claude Fable
5.1 <noreply@anthropic.com>` line; every README number from a committed file; the full test suite passing before
each code commit; decide and record under "Choices made, and deviations"; the laptop sleeps with the lid closed.
Commit in stages: the fragmentation module and its tests; the feature table and the model with its readings; the
method, the end-to-end run and the READMEs; the packaging and the dry run.

Report back with: the fragmentation feature's cost per candidate and its alone-reading; the tier-2 CV table and
the chosen variant and hyperparameters; the tier-1 table (plain: conditions, mixes, np, linked; re-tiered: the two
groups) with the paired differences against S4 and S0; the permutation importances (top ten) and the ablations;
the train/serve skew check; the dry-run timing and placeholder MRR; the expectation rule evaluated item by item;
the commits; every deviation; and what you would do next.
