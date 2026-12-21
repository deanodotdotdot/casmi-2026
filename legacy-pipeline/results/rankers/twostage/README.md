# Two-stage re-ranker: leak-free trees, then GLACIER inside same-formula groups (2 November 2026)

Branch `rankers-twostage`, from `main` at `e6ef354`. Plan item 1 of `docs/handoff/rankers_review_handoff.md`, section 6, in its
corrected form: the trees are trained on all 3,172 tier-2 molecules with leak-free features (S5's 29, frag2's 22,
analogue's 12) and the regrouped copies, and GLACIER's evidence is applied afterwards, inside each list's same-formula
groups, by a small pairwise model fitted on the GLACIER-clean tier-2 molecules. The trees are therefore not confined to
the 699 molecules GLACIER never saw. The code: `predict/adjust.py` (the second stage, shared by serving and the table
readings), one hook in `predict.rerank.Reranker.lists`, the mirror `benchmark.merge_rerank.adjusted_score`, and
`rankers/twostage.py` (the fits and the readings).

## The design (fixed before any run)

**Stage 1, the trees** (`rankers/twostage.py stage1`). S5's procedure as `rankers/stack.py` runs it (rank:ndcg, 2:1,
variant A, max_depth 4, min_child_weight 10, eta 0.05, subsample and colsample 0.8, hist, seed 0, 4 threads), on
`predict.rerank.FEATURES` plus the frag2 and analogue columns (63 features), all 3,172 tier-2 molecules
(`build/rankers/regroup/dev_all.txt`), with tier 2's resample regrouped lists (`build/merge/rerank_t2_retier_resample.parquet`,
3,077 molecules) appended at weight share 0.20 (query weight 0.5 against 2.0 for a plain class-2 list;
`rankers.regroup.Augmented`). The rounds are chosen on the grouped 20 % inner split over at most **800** rounds
(`benchmark.merge_rerank.MAX_ITER` set to 800 in the script's process: `rankers/stack.py` has no `--max-rounds` on main,
and R4's refit hit the 400 cap), then refit on every trained row. The plain twin (`leakfree_plain`) is the same without
training on the regrouped lists (they are read out of fold only). Out of fold: 5-fold GroupKFold over the plain rows'
molecules (`rankers.regroup.folds`), each fold's test rows scored on frag2's per-fold loss tables (`rankers/folds.py`).
The out-of-fold margin of every tier-2 row (plain and regrouped) is written to
`build/rankers/twostage/oof_margins_<label>.parquet`. The base model on FEATURES alone is not fitted. Exports:
`predict/rerank_model_leakfree.json` and `predict/rerank_model_leakfree_plain.json` (not registered as methods).

**Stage 2, the adjustment** (`rankers/twostage.py fit`, `predict/adjust.py`).

- *Scored candidates and groups.* A candidate is scored when its `glacier_cos` is not NaN (GLACIER's scope: the first 40
  keys of S4's order whose heavy-atom composition occurs twice among them, an [M+H]+-family spectrum and a simulation).
  A group is the scored candidates of one list with one heavy-atom composition (the tables' `composition`; at serving the
  same computation on the candidate's SMILES, `predict.adjust.composition`).
- *Per-candidate terms* g = (`glacier_cos`, `glacier_cos_max`, `glacier_cos` × [`glacier_n` ≥ 2]).
- *The pairwise model.* For each list and each (answer, non-answer rival) pair of the answer's group, the difference
  d = (margin_a − margin_r, g_a − g_r), where the margin is stage 1's out-of-fold margin; a logistic regression without
  intercept on d with label 1 and on −d with label 0 (symmetric). The third term's difference equals the brief's
  "cosine difference times an indicator that both have at least 2 scored spectra" on every pair, since `glacier_n` is
  the same for every scored member of a group (counted on the clean tables: 0 groups with two values of `glacier_n`).
- *Fit rows.* The 699 GLACIER-clean tier-2 molecules (`build/rankers/glacier/clean_ids.txt`): their class-2 lists
  (plain table) and their resample regrouped lists. Each list's pairs share the list's weight, 1 for a plain list and 0.25
  for a regrouped one (stage 1's 0.5 against 2.0), divided by (answers × rivals) of the group.
- *Regularisation.* The four difference columns are divided by their weighted root mean square; L2 with C in
  {0.001, 0.01, 0.1, 1, 10, 100, 1000}, chosen by 5-fold GroupKFold over the 699 molecules (both lists of a molecule in one
  fold) at the lowest mean held-out weighted log-loss (the smaller C on a tie); refit on every pair.
- *The adjusted score.* With the coefficients β_m (margin) and β_g (terms) on the original scale, γ = β_g / β_m (β_m must
  be positive, else the two-stage model is no candidate). A scored candidate i of a group G gets
  margin_i + γ·g_i − mean over G of γ·g; every other candidate, a group of one included, keeps its margin. Centring on the
  group's mean is the choice that makes the score well defined across groups: the intercept-free within-group model fixes
  γ·g only up to a constant per group, and the centred form leaves the group's mean score where the trees put it, so the
  adjustment re-sorts within the group and moves no group as a whole against candidates of other formulas. The list is
  then ordered by the adjusted score (ties by S4's position), one guess per metric key, cut at 25, as for every
  `merge_rerank*` variant.
- *Serving.* The variant's `rerank.adjust` block holds the weights γ, the GLACIER column names and `n_min` 2; its
  `rerank.extra` is `["frag2", "analogue", "glacier"]`, and the model reads the first 63 of those columns. Absent
  `rerank.adjust`, nothing changes.

The tier-2 out-of-fold reading of the two-stage model on the 699 clean molecules uses a cross-fitted stage 2 (each fold's
weights fitted on the clean molecules of the other four stage-1 folds). Also on tier 2, for information only: the
uncentred convention (margin + γ·g).

## The decision rule (written and committed before the tier-1 read)

Every tier-1 reading is on the GLACIER-clean dev set: the tier-1 molecules of `build/rankers/regroup/dev_glacier_clean.txt`
(GLACIER-clean, without the final slice; md5 of the slice 17a8b76f9649527754297aaee448260f; the final slice is never
read). The realistic readings (`rankers/realistic.py`): class 1 over the molecules with at least one reference spectrum,
class 2 over would-be A and over would-be B, the regrouped would-be-B class 2 on `build/merge/rerank_t1_retier.parquet`.
Paired differences by `benchmark.merge_rerank.paired` (1,000 resamples over molecules, seed 0).

**The two-stage model (`leakfree` trees + the adjustment) is a candidate if, against the shipped
`merge_rerank_combined3`, all three hold:**

1. class 2 over would-be A: two-stage − combined3 ≥ −0.01;
2. class 1 over the molecules with at least one reference spectrum: two-stage − combined3 ≥ −0.01;
3. the regrouped would-be-B class 2 (`rerank_t1_retier.parquet`): two-stage − combined3 ≥ +0.05, with the 95 % paired
   interval excluding zero (its lower end above 0).

Reported beside the rule, not part of it: the expected board delta 0.19 d(class 1, refs ≥ 1) + 0.28 d(class 2, would-be
A) + p2B d(regrouped) at p2B 0, 0.1, 0.2 and 0.3 with its joint-bootstrap interval; the plain would-be-B class 2 (answer
kept in tier A); two-stage against stage 1 alone (what the adjustment adds); stage 1 against its plain twin and against
combined3; the same pairs on `build/merge/rerank_t1_retier_resample.parquet` if the `rankers-regroup2` branch has written
it, with its score tables, when the reading runs (the page says which); the tier-2 out-of-fold readings.

If it is a candidate: it is registered as `merge_rerank_leakfree_glacier` with combined3's `kaggle` block (the GLACIER
and analogue datasets), and the skew check is run (`benchmark/baselines.py --methods merge_rerank_leakfree_glacier --pool
build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB --tiers 1 --processes 4`, then `rankers/skew.py`), which
must find 0 molecules differing; it covers all of tier 1, the final slice included, so it is a consistency check only.
No Kaggle work.

## Compute

The brief's per-job cap was 4 processes or threads. On 2 November 2026, after the rule above was committed and before any
fit, the user raised it to 12 for the rest of this phase (message relayed by the coordinator): XGBoost `nthread` 12,
`--processes 12`, `PYTHON_CPU_COUNT=12`, still one heavy job at a time. Every fit and run below uses 12
(`rankers/twostage.py`, `THREADS`). XGBoost's hist method sums gradients per thread, so a 12-thread fit can differ in
the last bits from a 4-thread one; no run below was made at both counts.

## What was built

- `predict/adjust.py`: the second stage. `Adjustment.one` computes one list's adjusted scores; `Adjustment.lists` is the
  serving path, `Adjustment.table` the table path, and both call `one` on a list's rows in S4's order. `ModelView` lets
  the trees read a subset of the variant's columns. `composition` copies the GLACIER scorer's computation (the code
  package ships `predict/` only).
- `predict/rerank.py`: `Reranker.__init__` reads `rerank.adjust` (`predict.adjust.from_config`, None when absent) and,
  only when it is present, wraps the model in a `ModelView`. `Reranker.lists` has one hook after the model's raw scores
  and before `rerank_order`. Absent `rerank.adjust`, neither runs.
- `benchmark/merge_rerank.py`: `adjusted_score(t, score, adjust)` (the mirror; `score` unchanged when `adjust` is None)
  and `candidate_compositions(keys)`, which reads the `composition` column of `build/merge/rerank_t*.parquet` by key.
  Reading by key is deliberate, because `rankers.stack.restrict` carries only a fixed list of per-row attributes.
  The glob also takes other builders' new tables (the `rankers-scope` branch's `rerank_t1_top300.parquet` and
  `rerank_t1_retier_top300.parquet` appeared during this build). A key with two compositions, or a table still being
  written, makes it raise rather than misread.
- `rankers/skew.py` and `rankers/compare.py`: one line each, so that a variant with `rerank.adjust` is read with its
  second stage (`adjust` None for every other variant: unchanged).
- `rankers/twostage.py`: `stage1`, `fit`, `read`, `register`, plus `diagnose`, `parity` and `columns` (below).
- `tests/test_twostage.py` (8 tests). It checks that the composition matches the scorer's and the tables' on awkward
  SMILES, one list by hand (centring, groups of one, unscored rows, `n_min`, the continuous behaviour on a group of
  two), the configuration's checks, and that the serving and table paths agree bit for bit on shuffled rows of two
  conditions. It also checks the hook on the `predict.rerank` test fixture with a fake GLACIER scorer, the pairs and
  their weights, and that the fit recovers known weights from simulated pairs. Finally, **every re-rank variant of the
  shipped `merge_params.json`** (all 10 variants with a `rerank` block) gets `adjust` None, an unwrapped model,
  and `Reranker.lists` equal to the path of before the hook (the scorers faked with their real column names).
- Exports: `predict/rerank_model_leakfree.json` (stage 1, 792 trees, 1.08 MB) and `predict/rerank_model_leakfree_plain.json`
  (the twin), each with its `.xgb.json`. Neither is registered: the rule failed, so no `merge_params.json` entry was
  written.

## Stage 1 (`stage1_leakfree.json`, `stage1_leakfree_plain.json`)

63 features; 3,172 tier-2 molecules (1,577,538 rows) and 3,077 regrouped lists (306,383 rows); 12 threads. The JSON
predictor equals XGBoost's predict on every tier-2 row (max |difference| 0.0).

| tier 2, out of fold | `leakfree` (regrouped lists trained on) | `leakfree_plain` (read only) |
|---|---|---|
| rounds: refit; folds | 792; 689, 782, 791, 800, 645 | 739; 655, 800, 794, 666, 771 |
| 20/40/40, all 3,172 | 0.4842 [0.4781, 0.4905] | 0.4880 [0.4820, 0.4944] |
| class 1 / class 2, all 3,172 | 0.8847 / 0.7682 | 0.8893 / 0.7753 |
| regrouped lists class 2, all 3,077 | 0.3588 [0.3461, 0.3719] | 0.1792 [0.1702, 0.1890] |
| 20/40/40, the 699 clean | 0.4553 | 0.4581 |
| regrouped lists class 2, the 682 clean | 0.3106 | 0.1407 |

**The 800-round cap still binds in one fold of each run** (800). The refits stopped below it, at 792 and 739.

## Stage 2, the fit (`adjust_fit.json`)

- **The pairs.** 17,950 pairs in 621 lists (404 plain, 217 regrouped) of the 404 clean tier-2 molecules whose answer
  has a scored rival. The other 295 clean molecules have no scored answer group.
- **Choosing C.** The held-out log-loss by C (0.001 to 1000) is 0.5119, 0.2933, 0.1770, 0.1505, **0.1498**, 0.1501
  and 0.1502, so C = 10. The refit's log-loss is 0.1455, against 0.1559 with the margin alone and 0.6931 at chance.
- **The coefficients** on the original scale: β_margin 0.815, β_cos 0.232, β_cos_max 4.327, β_cos_multi −0.129.
- **The weights**: γ = (cos **0.2851**, cos_max **5.3092**, cos_multi **−0.1579**), in units of stage 1's margin.
- **Per unit of cosine gap** between two members: 5.594 when n = 1 (cos_max = cos) and 5.437 when n ≥ 2 and the max
  moves with the mean. For scale, the within-list SD of stage 1's out-of-fold margins on tier-2 class-2 lists has a
  median of 1.78. A cosine gap of 0.1 is therefore worth about 0.56 margin units, about a third of a list's SD.
- **What is identified.** The split between the three terms is not identified, but their sum is. Across the five
  cross-fits, γ_cos ranges from −0.47 to 1.62 and γ_multi from −3.10 to 2.34, while γ_cos + γ_cos_max stays between
  4.16 and 6.35 (`tier2_out_of_fold_clean.cross_fit`). The terms are collinear, since cos = cos_max on single-spectrum
  molecules; in effect the model fits one weight on the cosine, mostly carried by its max.

**Tier 2 out of fold, the 699 clean molecules** (stage 2 cross-fitted over stage 1's folds, C re-chosen inside each; C
was 10 in all five):

| two-stage − stage 1 | difference [95 %] |
|---|---|
| class 2 | +0.0014 [−0.0061, +0.0088] |
| class 1 | +0.0018 [−0.0060, +0.0087] |
| 20/40/40 | +0.0009 [−0.0027, +0.0044] |
| regrouped lists class 2 (682) | +0.0140 [+0.0051, +0.0228] |
| uncentred convention (information), 20/40/40 / regrouped | +0.0005 / +0.0069 [−0.0032, +0.0164] |

Small on tier 2, as GLACIER's gain was before (`results/rankers/glacier/README.md`: about +0.006 on tier 2, larger on
tier 1). The centred form beat the uncentred one on the regrouped lists. No convention was chosen on this; centring was
fixed in advance.

**Groups of two.** Under the handoff's `z(re-ranker) + w·z(GLACIER)`, both z are ±1 in a group of two, so w acts as a
hard switch. This holds in the columns as built: `glacier_cos_z` takes only the values ±1 and 0 in every group of two
(`glacier_columns.json`). Here the pair's order reverses only when the adjustment's gap (γ times the terms' gap)
exceeds the margin gap, so the behaviour is continuous.

- Tier 2, clean, out of fold (`adjust_fit.json`, `groups_of_two_tier2_oof`): 271 groups of two in the plain class-2
  lists. 15 are reversed (5.5 %); the median margin gap is 0.462 against a median adjustment gap of 0.077 (quartiles
  0.021 and 0.217). Only 4 of them hold one answer, and none of those changed order. In the regrouped lists, 16 of 259
  groups are reversed.
- Tier 1 dev set, label-free (`glacier_columns.json`): 93 of 1,303 class-2 groups of two are reversed; the median margin
  gap is 0.707 against a median adjustment gap of 0.083.

## The tier-1 read and the decision (`read.json`, `read.md`; code `ce8fbda`, committed before the read)

GLACIER-clean dev set: 1,619 tier-1 molecules (485 with a reference spectrum, 379 would-be A, 230 would-be B), and 220
in the regrouped table. MRR@25 [95 % bootstrap]:

| set | n | two-stage | combined3 | stage 1 | plain twin |
|---|---|---|---|---|---|
| class 1, refs ≥ 1 | 485 | 0.9084 [0.8862, 0.9276] | 0.9260 [0.9046, 0.9433] | 0.9054 [0.8833, 0.9252] | 0.9140 [0.8913, 0.9337] |
| class 2, would-be A | 379 | 0.8363 [0.8021, 0.8679] | 0.8529 [0.8185, 0.8811] | 0.8112 [0.7775, 0.8434] | 0.8326 [0.7987, 0.8634] |
| class 2, would-be B (answer kept in tier A) | 230 | 0.7891 [0.7418, 0.8308] | 0.8152 [0.7675, 0.8529] | 0.7552 [0.7041, 0.8012] | 0.7890 [0.7418, 0.8317] |
| class 2, regrouped would-be B | 220 | 0.5286 [0.4726, 0.5813] | 0.3744 [0.3254, 0.4262] | 0.4837 [0.4299, 0.5367] | 0.3184 [0.2745, 0.3621] |

Paired differences (1,000 resamples over molecules):

| pair | class 1, refs ≥ 1 | class 2, would-be A | class 2, would-be B | regrouped |
|---|---|---|---|---|
| two-stage − combined3 | −0.0176 [−0.0306, −0.0055] | −0.0166 [−0.0334, −0.0013] | −0.0261 [−0.0491, −0.0032] | +0.1542 [+0.1171, +0.1937] |
| two-stage − stage 1 | +0.0030 [−0.0037, +0.0094] | +0.0250 [+0.0097, +0.0411] | +0.0339 [+0.0148, +0.0544] | +0.0448 [+0.0197, +0.0735] |
| stage 1 − plain twin | −0.0086 [−0.0195, +0.0008] | −0.0213 [−0.0327, −0.0102] | −0.0338 [−0.0551, −0.0139] | +0.1654 [+0.1284, +0.2032] |
| stage 1 − combined3 | −0.0206 [−0.0339, −0.0077] | −0.0416 [−0.0632, −0.0227] | −0.0600 [−0.0893, −0.0316] | +0.1094 [+0.0710, +0.1484] |

Expected board delta, 0.19 d(class 1, refs ≥ 1) + 0.28 d(would-be A) + p2B d(regrouped) [joint bootstrap 95 %]:

| pair | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| two-stage − combined3 | −0.0080 [−0.0133, −0.0026] | +0.0074 [+0.0002, +0.0141] | +0.0228 [+0.0130, +0.0328] | +0.0383 [+0.0252, +0.0513] |
| two-stage − stage 1 | +0.0076 [+0.0031, +0.0121] | +0.0121 [+0.0069, +0.0177] | +0.0165 [+0.0095, +0.0241] | +0.0210 [+0.0115, +0.0301] |
| stage 1 − plain twin | −0.0076 [−0.0121, −0.0041] | +0.0089 [+0.0028, +0.0141] | +0.0255 [+0.0161, +0.0338] | +0.0420 [+0.0290, +0.0538] |
| stage 1 − combined3 | −0.0156 [−0.0219, −0.0094] | −0.0046 [−0.0121, +0.0027] | +0.0063 [−0.0036, +0.0163] | +0.0172 [+0.0040, +0.0305] |

**The rule, evaluated** (two-stage − combined3):

| criterion | difference | holds |
|---|---|---|
| would-be A class 2 ≥ −0.01 | −0.0166 [−0.0334, −0.0013] | **no** |
| class 1 (refs ≥ 1) ≥ −0.01 | −0.0176 [−0.0306, −0.0055] | **no** |
| regrouped class 2 ≥ +0.05, interval above 0 | +0.1542 [+0.1171, +0.1937] | yes |

**The two-stage model is not a candidate**: it fails two of the three criteria. It is therefore not registered as
`merge_rerank_leakfree_glacier`, and the end-to-end run and skew check, which the brief made conditional on candidacy,
were not run.

**The regrouped resample table** (secondary; `build/merge/rerank_t1_retier_resample.parquet` and its frag2, analogue
and GLACIER score tables, written by the `rankers-regroup2` branch at 22:17 to 22:18 and present when the read ran;
220 molecules). The scores are two-stage 0.5035, combined3 0.3243, stage 1 0.4686 and plain twin 0.2788. Paired:

| pair | difference [95 %] |
|---|---|
| two-stage − combined3 | +0.1792 [+0.1441, +0.2168] |
| two-stage − stage 1 | +0.0349 [+0.0093, +0.0629] |
| stage 1 − plain twin | +0.1899 [+0.1560, +0.2265] |
| stage 1 − combined3 | +0.1443 [+0.1113, +0.1785] |

Six of that table's candidate keys have no entry in
`build/rankers/hygiene/candidate_metric_keys.parquet`, so `order_key` read it without the one-guess-per-metric-key rule
(the stderr line in `build/rankers/twostage/logs/read.log`).

**What the adjustment adds** (two-stage − stage 1):

- **Class 2.** +0.025 on would-be A, +0.034 on plain would-be B and +0.045 on the regrouped table (+0.035 on the resample
  table), with every interval above zero. On tier 1, GLACIER inside the groups is worth about what the trees lose by
  not being confined to 699 molecules and by the regrouped training together.
- **Class 1.** +0.0030, which does not close the 0.021 by which stage 1 trails combined3 there. Stage 2 is fitted on
  class-2 lists only, as the brief specified.

## Information only, read after the decision (`diagnose.json`, `diagnose.md`)

The regroup branch's R4 (`frag2_analogue_regroup`, 400-round cap, 400 rounds) and R3 (`frag2_analogue_plain_dev`, 397
rounds) were read on the same molecules beside stage 1 and its twin:

| pair | class 1, refs ≥ 1 | would-be A | would-be B | regrouped |
|---|---|---|---|---|
| R4 − stage 1 | +0.0053 [−0.0023, +0.0122] | **+0.0164 [+0.0056, +0.0275]** | +0.0051 [−0.0125, +0.0213] | −0.0085 [−0.0225, +0.0037] |
| R3 − plain twin | −0.0002 [−0.0057, +0.0056] | +0.0000 [−0.0089, +0.0094] | −0.0157 [−0.0306, −0.0016] | −0.0081 [−0.0287, +0.0104] |
| R4 − combined3 | −0.0153 [−0.0274, −0.0036] | −0.0252 [−0.0459, −0.0082] | −0.0549 [−0.0807, −0.0291] | +0.1008 [+0.0612, +0.1384] |

- **Where the cap matters.** Raising the cap from 400 to 800 changed nothing for the plain twin (R3 − twin 0.0000 on
  would-be A). It cost the model trained on regrouped lists 0.016 on would-be A, for −0.009 on the regrouped table.
  The likely reason is that the inner validation split holds regrouped lists, whose ndcg keeps improving, so the round
  count is chosen for them.
- **What R4 does not tell us.** R4's trees with this adjustment were not read: γ was fitted on stage 1's margins, and
  choosing the rounds on tier 1 after the fact would make tier 1 a selection set again. Even with R4's trees, the class-1
  shortfall against combined3 (−0.0153 before any adjustment, which added +0.003 to stage 1) would remain beyond the
  rule's −0.01.

## Checks (label-free)

- **The two paths on real rows** (`parity.json`). On stage 1's margins, `Adjustment.lists` (serving: compositions from
  the pool SMILES, each list's keys in S4's order) equals `adjusted_score` (the table mirror) on every row:
  1,069,833 tier-1 dev rows (10,730 lists, 393,156 rows moved by the adjustment) and 23,200 regrouped dev rows (232
  lists). 0 rows differ, max |difference| 0.0. This stands in for the end-to-end skew check, which was not run.
  combined3's skew check (`results/rankers/combined3/skew_t1.json`, 0 molecules differing) already shows that the
  frag2, analogue and GLACIER columns are the same at serving and in the tables.
- **The compositions** (`glacier_columns.json`, `compositions`; label-free, all molecules of each table). On every
  GLACIER-scored row, the tables' `composition` equals the GLACIER scorer's composition of the key's pool SMILES. There
  are 0 mismatches on `rerank_t1` (82,341 scored key-composition pairs), `_t2` (93,167), `_t1_retier` (12,022),
  `_t2_retier_resample` (90,518) and `_t1_retier_resample` (12,022), with every key's SMILES found. So the mirror's
  groups (from the tables) are the scorer's groups (from SMILES), as `parity.json` also shows.
- **The GLACIER columns** (`glacier_columns.json`; class-2 rows, tier 2 all 3,172 molecules, tier 1 the 2,146 dev
  molecules):

  | | tier 2 | tier 1 dev |
  |---|---|---|
  | scored rows | 105,468 | 80,342 |
  | scored groups | 6,250 | 5,638 |
  | groups of two | 1,428 | 1,303 |
  | groups of one | 0 | 0 |
  | groups with two values of `glacier_n` | 0 | 0 |
  | groups of two with equal cosines | 172 | 196 |
  | rows with cosine exactly 0 | 6,559 | 6,992 |
  | first-40 rows with a same-composition rival but no `glacier_cos` | 15,641 of 121,109 | 1,504 of 81,846 |
  | of them, with only `glacier_na_cos` | 1,432 | 643 |

  `glacier_cos_z` is ±1 or 0 in every group of two, and no scored position lies beyond 40.

## Choices made, and deviations

- **The rule was committed first** (`7c855da`), before any code or run. The full test suite was run straight after that
  commit rather than before it (it was docs only; 269 passed). Every later commit ran the suite first: 276 and then 277
  passed.
- **The per-job cap rose from 4 to 12** threads or processes during the build, at the user's instruction (section
  Compute). Every fit used 12 threads.
- **Stage 1 was fitted by `rankers/twostage.py`, not `rankers/stack.py`.** `rankers/stack.py` has no `--max-rounds` on
  main, so the script calls `benchmark.merge_rerank`, `rankers.regroup` and `rankers.stack`'s pieces with
  `benchmark.merge_rerank.MAX_ITER` set to 800 in its own process. The procedure is otherwise stack.py's. The base
  model (FEATURES alone) was not fitted. The export's JSON check was made on tier 2's rows instead of tier 1's, so that
  no tier-1 row was scored before the read.
- **The stage-1 records say `e4ccc51-dirty`**: `tests/test_twostage.py` had an uncommitted test added; no code they ran
  differed from `e4ccc51`. The read ran at `ce8fbda` (clean). `diagnose`, `parity` and `columns` ran first on
  uncommitted code, then again at `9aa00db` (and `columns` at `30cd828`); the records are the clean reruns, and the
  numbers did not change.
- **The product term.** The brief asked for the cosine difference times an indicator that both candidates have at least
  2 scored spectra. The design uses the difference of cos × [n ≥ 2], which is decomposable per candidate, so that the
  adjusted score is defined per candidate. The two are equal on every pair, since `glacier_n` never differs within a
  group.
- **Centring.** The brief wrote "the stage-1 margin plus the fitted linear combination". The design subtracts the
  combination's mean over the group (fixed before any run; the reason is in the design section). On tier 2 the
  uncentred form was weaker on the regrouped lists; it was reported, not chosen.
- **Pair and list weights**, C's grid and the CV criterion were the design's own choices, written down before the fit:
  1 for a plain list and 0.25 for a regrouped one, divided over answers × rivals; held-out weighted log-loss.
- **`rankers/skew.py` and `rankers/compare.py` gained one line each** (`benchmark.merge_rerank.adjusted_score`). That is
  outside the listed files, but without it a registered two-stage variant would be read without its second stage. The
  line is the identity for every variant without `rerank.adjust`.
- **`predict/rerank.py` has a second additive block in `__init__`** besides the one hook in `lists`. Only when
  `rerank.adjust` is present, it wraps the model in `predict.adjust.ModelView`, so that the trees read their 63 columns
  of the variant's 70. Absent `rerank.adjust`, nothing runs (the test of every shipped variant).
- **Not registered, no end-to-end run, no skew check**: the rule failed, and the brief made these conditional on a
  candidate. `predict/merge_params.json` is unchanged. The label-free `parity.json` checks the second stage's two paths
  on real rows instead.
- **Information read after the decision** (`diagnose.*`): two exported models of the regroup branch, read on the same
  dev molecules. No decision depends on it.
- **The resample regrouped table** was read as the secondary line because it existed at read time. It belongs to the
  `rankers-regroup2` branch, which may still change it.
- **Shared `build/`**: written only under `build/rankers/twostage/` (out-of-fold margins, logs). The shared caches were
  read only.

## What the path showed (GLACIER columns and the table reading)

- **`glacier_cos_z` is degenerate in groups of two.** It is ±1 (0 on equal cosines) in all 1,428 tier-2 and 1,303
  tier-1 dev groups of two (of 6,250 and 5,638 scored groups). combined3's trees read it, and the handoff's
  `z(re-ranker) + w·z(GLACIER)` would have used it as a switch.
- **`glacier_n` is a per-molecule count, not per-candidate.** It never differs within a group (0 groups on either tier),
  because every simulation succeeded (no group of one). So any "both have ≥ 2 spectra" term is a molecule-level flag.
- **6 % of tier 2's and 9 % of tier 1's scored rows have a cosine of exactly 0** (6,559 and 6,992 rows; no matched
  peak). In 172 and 196 groups of two both cosines are equal, and those groups carry no GLACIER evidence.
- **Tier 2 has much less GLACIER evidence than tier 1.** 15,641 of tier 2's 121,109 first-40 rows with a rival have no
  [M+H]+-family value (1,432 of them only the [M+Na]+ column), against 1,504 of 81,846 on tier 1. Only 404 of the 699 clean tier-2 molecules
  have a scored answer group. This is why the stage-2 fit sees few lists and the tier-2 reading barely moves.
- **The margins' scale differs between the fit and the read.** The fit's out-of-fold margins (tier 2, fold models)
  spread more within a class-2 list (median SD 1.78, `adjust_fit.json`) than the refit's margins on tier 1 (1.50,
  `read.json`). γ is in the fit's units, so on tier 1 the adjustment acts about 18 % stronger than fitted, relative to
  the trees; part of the gap may be the tier rather than the refit.
- **The three GLACIER terms are collinear.** The single weights flip sign across cross-fits; only the cosine's total
  weight (about 5.4 to 5.6 margin units per unit cosine) is identified. A one-term model (max cosine) would carry the
  same information.
- **`rankers.stack.restrict` copies a fixed list of per-row attributes** (`cond`, `cond_code`, `position`, `y`, `X`,
  `visible`, `keys`, `extra`, `oof`, `metric_key`). Any other per-row attribute set on a `Tier`, such as a composition
  column, would keep its full length after `restrict` and silently misalign. The mirror therefore takes the
  compositions by key (`candidate_compositions`).
- **`rankers/skew.py` and `rankers/compare.py` read a method's model only**: before this branch, a variant with any
  post-model step would have been read without it. Now they call the mirror.
- **Six candidate keys of the regroup2 branch's `rerank_t1_retier_resample.parquet`** have no metric key in
  `build/rankers/hygiene/candidate_metric_keys.parquet`, so every reading of that table skips the one-guess-per-metric-key
  rule (a line on stderr). The table's builder should add its keys there (`benchmark/hygiene.py metric-keys`).
- **The 800-round cap binds in one fold of each stage-1 run**, and on tier 1 the longer training of the
  regrouped-trained model cost 0.016 on would-be A against R4's 400 rounds (diagnose, information only). The round count
  is chosen on an inner split whose ndcg is dominated by the regrouped lists.

## What I would do next

1. **Choose stage 1's rounds on the plain rows' inner validation only** (or on tier 2's out-of-fold plain mix), not on
   an inner split that mixes in the regrouped lists. Then refit stage 2 on that model's out-of-fold margins and read it
   under a new rule written first. R4's trees alone are 0.016 better on would-be A than these, with the regrouped
   reading about unchanged.
2. **Fit stage 2 on the class-1 lists too, or leave class-1 lists unadjusted.** The class-1 shortfall against combined3
   (−0.018) is the trees' (stage 1 − plain twin −0.009, plain twin − combined3 −0.012), and the class-2-only adjustment
   adds +0.003 there. With the library leaders at cosine 1.0, GLACIER's role in class 1 differs.
3. **Collapse the terms to the max cosine**, and calibrate the margin scale between the fold models and the refit, for
   example by standardising the margin within each list before the pairwise fit.

# Second iteration (coordinator's request of 2 November 2026)

The first iteration above stays as recorded (`read.json`, `adjust_fit.json`, `stage1_leakfree*.json`). Same rules: 12
threads, the dev set only, the final slice never read, the suite before every commit.

## The design of the second iteration (fixed before any of its runs)

**Stage 1 (`leakfree2`).** The first iteration's recipe, with one change: **the inner split's round count is chosen on
the plain queries only**. The regrouped lists stay in training, but are out of the validation metric. The inner split
is the same `GroupShuffleSplit` over molecules, so the same molecules validate; only the validation's rows change, to
those molecules' plain queries. The validation molecules' regrouped lists are in neither the inner training nor the
metric. The cap is 800, then a refit on every trained row, as before. Out-of-fold margins:
`build/rankers/twostage/oof_margins_leakfree2.parquet`.

**The control (`leakfree400`).** R4's twin: the first iteration's selection (plain and regrouped queries in the
validation) with a 400-round cap. Paired with the first stage 1 (`leakfree`: same selection, cap 800) it gives the cap's
effect; `leakfree2` against `leakfree` (same cap) gives the selection rule's. The plain twin is the first iteration's
`leakfree_plain`: its regrouped lists are never trained on, so its validation already holds plain queries only.

**Stage 2 (`adjust_fit2.json`).**

- **One term:** the difference of `glacier_cos_max` (one weight γ).
- **The margin standardised within each list:** z = (margin − the list's mean) / the list's SD, with the population SD
  over every row of the list (S4's first 100). A list whose SD is 0 is not adjusted.
- **The pairs:** as before (each answer against the non-answer rivals of its group among the GLACIER-scored candidates),
  on **class-1 lists (the four conditions), class-2 lists and the regrouped lists** of the 699 GLACIER-clean tier-2
  molecules, with the out-of-fold margins of `leakfree2`.
- **The model:** an intercept-free L2 logistic regression on (Δz, Δcos_max), both orientations.
- **List weights** follow stage 1's query weights (2.0 class 2, 0.25 each class-1 condition, 0.5 regrouped) divided by
  2.0: 1 for a class-2 list, 0.125 for each class-1 condition's list, 0.25 for a regrouped list. Each list's weight is
  divided over its answers × rivals.
- **Regularisation:** the columns are scaled by their weighted RMS; C in {0.001, …, 1000} is chosen by 5-fold
  GroupKFold over molecules (every list of a molecule in one fold) at the lowest held-out weighted log-loss, the smaller
  C on a tie; refit on every pair. γ = β_cos_max / β_z.
- **Reported:** γ and its range over the five cross-fits (stage 1's folds, C re-chosen inside each). For information
  only, γ fitted on the class-1 lists alone and on the class-2 and regrouped lists alone.
- **Serving and the tables.** Adjusted score = margin + SD_list · γ · (cos_max − its mean over the group) for a scored
  candidate of a group of two or more; every other candidate keeps its margin. Within a list this orders exactly as
  z + γ · (cos_max − mean). In `predict/adjust.py` this is `rerank.adjust.margin_scale: "list_sd"` with weights
  (cos 0, cos_max γ, cos_multi 0). The list's SD is computed over the list's rows in S4's order on both paths (serving:
  the molecule's keys; tables: the condition's rows by position). Absent `margin_scale` (the first iteration), nothing
  changes.

The tier-2 out-of-fold reading of the two-stage order on the 699 clean molecules uses a cross-fitted stage 2, as
before.

## The decision rule of the second iteration (committed before any tier-1 read)

The same GLACIER-clean dev set (the tier-1 molecules of `build/rankers/regroup/dev_glacier_clean.txt`; the final slice
never read). **The second two-stage model (`leakfree2` + the second stage 2) is a candidate if, against the shipped
`merge_rerank_combined3`, all three hold:**

1. class 2 over would-be A: ≥ −0.01;
2. class 1 over the molecules with at least one reference spectrum: ≥ −0.01;
3. the regrouped would-be-B class 2 on the kept-counts table `build/merge/rerank_t1_retier.parquet`: ≥ +0.05 with the
   95 % paired interval above zero.

Secondary lines, as before: the expected board delta at p2B 0, 0.1, 0.2, 0.3; plain would-be B; two-stage against
stage 1; stage 1 against the plain twin and against combined3; the resample table
`build/merge/rerank_t1_retier_resample.parquet` (and its score tables) if present. Also **the round-selection change
alone**: `leakfree2` against `leakfree` on the same molecules, and the cap's effect, `leakfree` against `leakfree400`.

If it is a candidate: register it as `merge_rerank_leakfree_glacier` with combined3's `kaggle` block, then run
`benchmark/baselines.py --methods merge_rerank_leakfree_glacier --pool build/pool/pool.parquet --pool-tiers AB
--label-suffix @poolAB --tiers 1 --processes 12` and `rankers/skew.py --method merge_rerank_leakfree_glacier --tier 1`
(0 molecules differing; a consistency check only). If not: record and stop.

## Second iteration: stage 1 (`stage1_leakfree2.json`, `stage1_leakfree400.json`)

| tier 2, out of fold | `leakfree2` (rounds on plain queries, cap 800) | `leakfree` (first: every query, cap 800) | `leakfree400` (every query, cap 400) |
|---|---|---|---|
| rounds: refit; folds | 662; 690, 472, 604, 800, 562 | 792; 689, 782, 791, 800, 645 | 400; 395, 393, 393, 395, 387 |
| 20/40/40, all 3,172 | 0.4844 [0.4782, 0.4906] | 0.4842 [0.4781, 0.4905] | 0.4825 [0.4764, 0.4886] |
| class 1 / class 2 | 0.8847 / 0.7685 | 0.8847 / 0.7682 | 0.8858 / 0.7632 |
| regrouped lists class 2, 3,077 | 0.3539 [0.3414, 0.3669] | 0.3588 [0.3461, 0.3719] | 0.3358 [0.3233, 0.3482] |
| 20/40/40 / regrouped, the clean molecules | 0.4556 / 0.3028 | 0.4553 / 0.3106 | 0.4543 / 0.2901 |

- **The new selection stops earlier.** Choosing the rounds on the plain queries only stops at 662 rounds instead of
  792. One fold still reaches the 800 cap.
- **The control reproduces R4.** It stops at its 400 cap, and its tier-2 numbers (0.4825, 0.3358) are close to R4's
  (0.4827, 0.3341, on the tables of before F2).

## Second iteration: stage 2 (`adjust_fit2.json`)

- **The pairs.** 69,125 pairs in 2,313 lists of 428 clean tier-2 molecules: the class-1 lists of four conditions (428,
  418, 422 and 424 lists), 404 class-2 lists and 217 regrouped lists. The class-1 lists carry a weight of 211.5 in all,
  against 404 for class 2 and 54.25 for the regrouped lists.
- **Choosing C.** The held-out log-loss by C is 0.5081, 0.2674, 0.1547, 0.1292, **0.1277**, 0.1277 and 0.1278, so C = 10.
  The refit's log-loss is 0.1262, against 0.1341 with the standardised margin alone.
- **The fitted weight: γ = 2.669** per unit of `glacier_cos_max` gap, in units of the list's margin SD (β_z 1.550,
  β_cos_max 4.138). Its cross-fit range over the five folds is **2.276 to 3.036** (C 10 in each), so the single weight
  is stable, unlike the first iteration's three.
- **Information only.** Fitted on the class-1 lists alone, γ is 0.824 (C 100); on the class-2 and regrouped lists alone,
  3.353. Class 1 wants about a quarter of class 2's weight, and the common fit lies between the two.
- **Tier 2 out of fold, the 699 clean molecules** (stage 2 cross-fitted), two-stage − stage 1:
  - class 2: +0.0025 [−0.0048, +0.0100]
  - class 1: +0.0007 [−0.0060, +0.0071]
  - class1_k1: +0.0074 [+0.0010, +0.0146]
  - 20/40/40: +0.0011 [−0.0021, +0.0044]
  - regrouped lists: +0.0117 [+0.0042, +0.0185]
- **Groups of two.** On tier 2 (clean, out of fold), 16 of 271 plain class-2 groups of two are reversed; the median
  margin gap is 0.481 against a median adjustment gap of 0.069. On the tier-1 GLACIER-clean dev set, label-free
  (`read2.json`), 62 of 1,041 are reversed.

## Second iteration: the tier-1 read and the decision (`read2.json`, `read2.md`; code `14b0a17`, committed before the read)

The same 1,619 molecules and 220 regrouped. MRR@25 [95 %]:

| set | n | two-stage | combined3 | stage 1 (`leakfree2`) | plain twin | stage 1 first | 400 control |
|---|---|---|---|---|---|---|---|
| class 1, refs ≥ 1 | 485 | 0.9081 [0.8857, 0.9272] | 0.9260 [0.9046, 0.9433] | 0.9046 [0.8828, 0.9243] | 0.9140 | 0.9054 | 0.9058 |
| would-be A | 379 | 0.8384 [0.8056, 0.8707] | 0.8529 [0.8185, 0.8811] | 0.8165 [0.7824, 0.8488] | 0.8326 | 0.8112 | 0.8256 |
| would-be B (tier A kept) | 230 | 0.7875 [0.7392, 0.8300] | 0.8152 [0.7675, 0.8529] | 0.7573 [0.7058, 0.8044] | 0.7890 | 0.7552 | 0.7647 |
| regrouped | 220 | 0.5225 [0.4668, 0.5747] | 0.3744 [0.3254, 0.4262] | 0.4812 [0.4270, 0.5325] | 0.3184 | 0.4837 | 0.4752 |

| pair | class 1, refs ≥ 1 | would-be A | would-be B | regrouped |
|---|---|---|---|---|
| two-stage − combined3 | −0.0179 [−0.0308, −0.0060] | −0.0145 [−0.0312, +0.0007] | −0.0278 [−0.0500, −0.0052] | +0.1481 [+0.1118, +0.1869] |
| two-stage − stage 1 | +0.0035 [−0.0027, +0.0094] | +0.0219 [+0.0107, +0.0347] | +0.0302 [+0.0124, +0.0481] | +0.0413 [+0.0203, +0.0653] |
| stage 1 − plain twin | −0.0094 [−0.0198, −0.0002] | −0.0160 [−0.0276, −0.0047] | −0.0317 [−0.0538, −0.0114] | +0.1628 [+0.1263, +0.2022] |
| stage 1 − combined3 | −0.0214 [−0.0348, −0.0081] | −0.0364 [−0.0578, −0.0184] | −0.0579 [−0.0868, −0.0300] | +0.1068 [+0.0689, +0.1453] |
| **stage 1 − stage 1 first** (the selection rule alone) | −0.0008 [−0.0041, +0.0022] | **+0.0053 [+0.0009, +0.0111]** | +0.0021 [−0.0065, +0.0114] | −0.0026 [−0.0104, +0.0051] |
| stage 1 first − 400 control (the cap alone) | −0.0004 [−0.0059, +0.0057] | −0.0143 [−0.0260, −0.0030] | −0.0095 [−0.0281, +0.0095] | +0.0085 [−0.0027, +0.0215] |
| stage 1 − 400 control | −0.0012 [−0.0059, +0.0038] | −0.0091 [−0.0190, +0.0006] | −0.0074 [−0.0243, +0.0106] | +0.0060 [−0.0009, +0.0160] |
| two-stage − two-stage first | −0.0003 [−0.0020, +0.0017] | +0.0022 [−0.0067, +0.0113] | −0.0016 [−0.0100, +0.0072] | −0.0061 [−0.0179, +0.0055] |

Expected board delta, two-stage − combined3, at p2B 0, 0.1, 0.2 and 0.3:

| p2B | delta [95 %] |
|---|---|
| 0 | −0.0075 [−0.0127, −0.0023] |
| 0.1 | +0.0074 [+0.0007, +0.0137] |
| 0.2 | +0.0222 [+0.0128, +0.0316] |
| 0.3 | +0.0370 [+0.0243, +0.0501] |

Two-stage − stage 1: +0.0068, +0.0109, +0.0151, +0.0192 (all intervals above 0).

**The rule, evaluated** (two-stage − combined3):

| criterion | difference | holds |
|---|---|---|
| would-be A ≥ −0.01 | −0.0145 [−0.0312, +0.0007] | **no** |
| class 1 (refs ≥ 1) ≥ −0.01 | −0.0179 [−0.0308, −0.0060] | **no** |
| regrouped ≥ +0.05, interval above 0 | +0.1481 [+0.1118, +0.1869] | yes |

**The second two-stage model is not a candidate either**: it fails the same two criteria. Not registered; no end-to-end
run or skew check; recorded, and the iteration stops here.

**The resample regrouped table** (secondary; 220 molecules):

| pair | difference [95 %] |
|---|---|
| two-stage − combined3 | +0.1714 [+0.1383, +0.2069] |
| two-stage − stage 1 | +0.0315 [+0.0100, +0.0557] |
| stage 1 − stage 1 first | −0.0044 [−0.0129, +0.0032] |
| stage 1 first − 400 control | +0.0191 [+0.0064, +0.0339] |
| two-stage − two-stage first | −0.0078 [−0.0179, −0.0002] |

**Parity** (`parity2.json`): the `list_sd` adjustment's serving and table paths agree on every tier-1 dev row (1,069,833)
and regrouped dev row (23,200); 0 differ.

### What the second iteration shows

- **The round-selection change alone** gains +0.0053 [+0.0009, +0.0111] on would-be A and costs nothing measurable
  elsewhere (−0.0026 regrouped, −0.0008 class 1). The cap alone, 800 against 400 with the old selection, cost −0.0143
  [−0.0260, −0.0030] on would-be A for +0.0085 on the regrouped table and +0.0191 on the resample table. So the new
  selection recovers about a third of the cap's loss. `leakfree2` still trails the 400-round control on would-be A by
  −0.0091 [−0.0190, +0.0006].
- **The adjustment adds what it added before.** The second stage 2 adds +0.0219 on would-be A, +0.0035 on class 1 and
  +0.0413 on the regrouped table. With one term and per-list scaling it is as good as the first (two-stage − two-stage
  first: +0.0022 would-be A, −0.0003 class 1, −0.0061 regrouped), with a stable single weight.
- **The class-1 shortfall is the trees'.** Fitting on class-1 lists did not move it (+0.0035 against +0.0030 before).
  Stage 1 trails combined3 by 0.021 on class 1 whatever its rounds (stage 1 first, second and the control all lie
  between 0.9046 and 0.9058, against 0.9260), and the plain twin by 0.012. GLACIER inside the trees, trained on 699
  molecules, does something on class 1 (refs ≥ 1) that neither the 3,172-molecule trees nor a within-group adjustment
  reproduce. Fitted on class-1 lists alone, γ is a quarter of class 2's, so the adjustment is not the place to recover
  it.

### Deviations of the second iteration

- **Round selection by my own function.** `fit_selected` in `rankers/twostage.py` replicates
  `benchmark.merge_rerank.fit`, with the inner validation rows filtered to the validation molecules' plain queries.
  `rankers/stack.py` is untouched. `tests/test_twostage.py` checks that it equals `benchmark.merge_rerank.fit` exactly
  when every row may validate.
- **The class-1 list weight**, 0.125 per condition (stage 1's 2:1 weighting), and the per-list population SD were
  choices of the written design.
- **The plain twin is reused** from the first iteration (`leakfree_plain`), as the design says.
- **`predict/adjust.py` gained `margin_scale`**, and `Adjustment.table` now passes whole lists to `one`. With the first
  iteration's configuration the new code reproduces the first read: `read2.json`'s "two-stage (first)" order, computed
  by the new code, has every realistic reading (MRR and interval) equal to `read.json`'s "two-stage". The first
  iteration's tests also still pass.
- **`read2.json`'s groups of two** are over the 1,619 GLACIER-clean dev molecules (1,041 groups); the first
  iteration's 1,303 (`glacier_columns.json`) are over all 2,146 dev molecules.
