# The re-ranker trained on regrouped rows (2 November 2026)

Branch `rankers-regroup`. The tree re-ranker (`predict/rerank.py`, trained by `rankers/stack.py`) has only ever been
trained on lists whose answer is a tier-A library molecule; on the hidden test the class-2 answers are in PubChem or
COCONUT without spectra, many of them tier B. This build appends tier-2 lists in which every molecule's accepted answers
are tier B, made through the method's own retier path (`predict.merge.MergeRanker(retier=...)`), to the training rows,
and reads the result against the same model trained without them.

## The decision rule (written before the first tier-1 read)

R1 (`combined3_regroup`) is a candidate second final if, paired against R0 (`combined3_plain_dev`) on the same molecules
(`build/rankers/regroup/dev_glacier_clean.txt`), all of the following hold:

1. the regrouped would-be-B reading (tier 1, class 2, `build/merge/rerank_t1_retier.parquet`) gains at least +0.05,
   with the 95 % paired bootstrap interval excluding zero;
2. would-be-A tier-1 class 2 loses no more than 0.02 (R1 − R0 ≥ −0.02);
3. tier-1 class 1 (the `class1` condition over the run's tier-1 molecules, as `stack.py` reports it) loses no more
   than 0.01 (R1 − R0 ≥ −0.01);
4. the tier-2 out-of-fold 20/40/40 mix on the plain rows loses no more than 0.01 (R1 − R0 ≥ −0.01; the two runs use
   the same folds).

The paired differences are read by `rankers/regroup.py compare --models combined3_regroup combined3_plain_dev
--keep-ids build/rankers/regroup/dev_glacier_clean.txt --rule`, which scores both exported models on the same tables and
molecules (`results/rankers/regroup/compare_combined3_regroup_vs_combined3_plain_dev.{json,md}`). The same comparison is
made for R4 against R3 (frag2 + analogue on every development molecule) and R2 against R0 (the `keep` ablation); the rule
is stated for R1 only. Also reported, not part of the rule: the expected board delta
`p1 · d(class 1) + p2A · d(class 2, would-be A) + p2B · d(regrouped)` at p1 = 0.19, p2A = 0.28 and
p2B ∈ {0, 0.1, 0.2, 0.3}, class 1 read over the development molecules with at least one reference spectrum
(`refs != "0"` in `rankers.common.answers(1)`).

The final slice (`build/rankers/regroup/final_slice_t1.txt`, 488 tier-1 molecules, md5
17a8b76f9649527754297aaee448260f) is excluded from every tier-1 reading: every run passes a keep-id file without it
(`rankers/regroup.py keep-ids`; `keep_ids.json`). The skew check's end-to-end run covers all of tier 1, slice included,
and is read as a consistency check only.

## The runs (pre-registered)

All on 4 XGBoost threads, S5's setting (rank:ndcg, 2:1, variant A, depth 4, min_child_weight 10), one at a time.

| run | label | scorers | keep ids | regrouped rows | export |
|---|---|---|---|---|---|
| R0 | `combined3_plain_dev` | frag2 glacier analogue | `dev_glacier_clean.txt` | none (read out of fold only, `--retier-eval resample`) | exported, not registered |
| R1 | `combined3_regroup` | frag2 glacier analogue | `dev_glacier_clean.txt` | `--retier-train resample --retier-weight-share 0.20` | `merge_rerank_combined3_regroup` |
| R2 | `combined3_regroup_keep` | frag2 glacier analogue | `dev_glacier_clean.txt` | `--retier-train keep --retier-weight-share 0.20` | exported, not registered |
| R3 | `frag2_analogue_plain_dev` | frag2 analogue | `dev_all.txt` | none (read out of fold only, `--retier-eval resample`) | exported, not registered |
| R4 | `frag2_analogue_regroup` | frag2 analogue | `dev_all.txt` | `--retier-train resample --retier-weight-share 0.20` | `merge_rerank_frag2_analogue_regroup` |

## What was built

**The regrouped tier-2 tables** (`benchmark/rerank_features.py --tiers 2 --retier-all keep resample --processes 4`;
`tables.json`). Every tier-2 molecule's accepted answer rows of `build/merge/windows_t2_AB.parquet`
(`is_answer | is_answer_key`, as `benchmark/merge_features_ab.py` defines `retier_b`; the file is not modified) that are
tier-A pool rows leave tier A through `MergeRanker(retier=...)`: inside the tier-B window's 5 ppm they join it with their
score times 0.6, outside it they leave the list (a 10 ppm fill window, built for the 157 molecules whose window holds fewer than
150 candidates, takes them back as tier B). Class 2 only, S4's first 100 per molecule. `keep` leaves the pool's counts as they
are; `resample` gives the retiered keys the `pmid_count`, `patent_count` and `n_taxa` of one tier-B candidate of the
molecule's 5 ppm window, drawn per molecule (seed 0 and the molecule id's sha256), before S4 orders the window, so that
`pop`, the order score, `s4_rank` and the features see an undocumented answer (`rankers.regroup.ResampleRanker`).

| | keep | resample | plain class 2, same molecules |
|---|---|---|---|
| molecules (3,079 of 3,172 have an accepted window row; 2 only tier-B ones) | 3,077 | 3,077 | 3,077 |
| retiered keys (accepted tier-A rows; 92 accepted rows are tier B already) | 3,139 | 3,139 | |
| rows | 306,383 | 306,383 | |
| answer in S4's first 100 | 2,565 | 2,169 | 3,036 |
| answer in the first 40 (GLACIER's scope) | 2,129 | 1,581 | 2,976 |
| answer in the first 25 | 1,833 | 1,245 | 2,913 |
| median first answer position | 11 | 20 | 2 |
| retiered keys outside the 5 ppm window: left the list / back through the fill | 117 / 12 | 120 / 9 | |
| answer rows left in tier A (accepted structures the windows file does not flag) | 9 (9 molecules) | 9 (9 molecules) | |
| resample: molecules with a donor / without a tier-B candidate (counts kept) | | 3,076 / 1 | |
| resample: donors with pop 0, with n_taxa 0 | | 97.7 %, 100 % | |
| resample: the answers' own counts, pop 0, n_taxa 0 | | 20.9 %, 38.1 % | |
| build seconds (4 processes; tier-B embedding 100 s of it) | 201 | 196 | |

The shared caches were read only: no tier-B fingerprint was missing; 17 fragment mass lists, 270 metric keys (the
30-molecule trial's included) and 366 (keep) and 661 (resample) candidate SMILES the shared caches lacked went to
`build/rankers/regroup/`. The plain tables' md5 did not change. Of
the 303,252 rows the keep table shares with the plain class-2 table (unmoved keys), all features are identical except 14
tier-B rows whose ranker scores differ by at most 1.5e-6 (the tier-B structure embeddings on 4 torch threads against the
plain build's thread count); every moved key's score is exactly 0.6 times its plain score.

**The path check** (`rankers/regroup.py check-t1`; `check_t1_retier.json`). The same code, `keep`, restricted to tier
1's would-be-B molecules, reproduces the shipped `rerank_t1_retier.parquet`: the same 334 molecules and 33,400 rows,
identical keys, positions, labels and features, except one tier-B score that differs by 3.2e-7, which moves `ranker_z`
and `order_score` of its windows by at most 3.2e-6. So the regrouped tier-2 tables are made exactly as the regrouped
reading's table was.

**The score tables** (`rankers/score.py --scorer <s> --tier 2 --retier --variant <v> --processes 4`, one after another;
`scores.json`): frag2 74 s, analogue 201 s per table. **GLACIER** found 220,660 cached simulations and ran 1,269 new ones
for the resample table (31.1 s, 24.5 ms each on 4 threads; 56 s for the table); the keep table, scored next, needed
none (24.6 s).

## The runs

`results/rankers/<label>/stack.{json,md}`; tier-1 numbers on the development molecules only (the slice excluded).

| run | tier 2 (molecules; regrouped lists) | tier-2 out of fold 20/40/40 | tier-2 regrouped lists out of fold, class 2 | tier 1 class1 | class2 | 20/40/40 | would-be A class2 | regrouped class2 | rounds |
|---|---|---|---|---|---|---|---|---|---|
| R0 `combined3_plain_dev` | 699; 682 read only | 0.4561 | 0.1440 | 0.6551 | 0.6374 | 0.3860 | 0.8529 | 0.3743 | 321 |
| R1 `combined3_regroup` | 699; 682 trained on | 0.4543 | 0.3182 | 0.6346 | 0.6072 | 0.3698 | 0.8290 | 0.5359 | 399 |
| R2 `combined3_regroup_keep` | 699; 682 keep trained on | 0.4571 | 0.6677 (keep lists) | 0.6301 | 0.6070 | 0.3688 | 0.8519 | 0.5200 | 348 |
| R3 `frag2_analogue_plain_dev` | 3,172; 3,077 read only | 0.4870 | 0.1754 | 0.6866 | 0.6680 | 0.4045 | 0.8664 | 0.3132 | 397 |
| R4 `frag2_analogue_regroup` | 3,172; 3,077 trained on | 0.4827 | 0.3341 | 0.6822 | 0.6556 | 0.3987 | 0.8622 | 0.4862 | 400 |

R0's trees are combined3's exactly (the same 699 tier-2 molecules; reading the regrouped lists out of fold does not
change the fits), so its tier-1 numbers differ from `results/rankers/combined3/stack.md` only by the slice's exclusion.
R3's base is the shipped S5 exactly. The tier-1 development molecules: 1,619 GLACIER-clean (R0 to R2; 379 would-be A,
230 would-be B, 220 in the regrouped table, 485 with a reference spectrum) and 2,146 (R3, R4; 894, 242, 232 and 1,011).

## The paired comparisons

`rankers/regroup.py compare` (`compare_<a>_vs_<b>.{json,md}`): both exported models scored on the same tier-1 tables
and molecules; 1,000 bootstrap resamples over molecules. "refs ≠ 0" is class 1 over the molecules with at least one
reference spectrum; "regrouped" is the regrouped would-be-B table (class 2); "tier 2" is the plain rows' out-of-fold
20/40/40 (the same folds in both runs).

**R1 − R0** (combined3 with and without the resample regrouped lists; 1,619 tier-1 molecules):

| reading | n | R1 | R0 | R1 − R0 |
|---|---|---|---|---|
| tier 1 class1, all | 1,619 | 0.6346 | 0.6551 | −0.0205 [−0.0278, −0.0132] |
| tier 1 class1, refs ≠ 0 | 485 | | | −0.0074 [−0.0169, +0.0017] |
| tier 1 class1_k1 / _k3 / _k10, all | 1,619 | | | −0.0216 / −0.0215 / −0.0210 |
| tier 1 class2, all | 1,619 | 0.6072 | 0.6374 | −0.0301 [−0.0386, −0.0226] |
| tier 1 20/40/40, all | 1,619 | 0.3698 | 0.3860 | −0.0161 [−0.0205, −0.0121] |
| would-be A, class2 | 379 | 0.8290 | 0.8529 | −0.0238 [−0.0397, −0.0086] |
| would-be B (plain table: answer in tier A), class2 | 230 | 0.7595 | 0.8152 | −0.0557 [−0.0795, −0.0330] |
| regrouped would-be B, class2 | 220 | 0.5359 | 0.3743 | **+0.1616 [+0.1292, +0.1966]** |
| tier 2 out of fold 20/40/40 | 699 | 0.4543 | 0.4561 | −0.0018 [−0.0067, +0.0025] |
| tier 2 regrouped lists out of fold, class2 | 682 | 0.3182 | 0.1440 | +0.1741 [+0.1534, +0.1947] |

**R2 − R0** (the keep ablation; same molecules): class1 −0.0250 [−0.0313, −0.0190] (refs ≠ 0: −0.0065
[−0.0169, +0.0035]), class2 −0.0304 [−0.0373, −0.0236], would-be A class2 −0.0010 [−0.0157, +0.0137], would-be B
class2 −0.0465 [−0.0689, −0.0258], regrouped +0.1457 [+0.1185, +0.1781] (0.5200 against 0.3743), tier 2 +0.0010
[−0.0033, +0.0055]. (Its regrouped lists are keep lists and R0 read resample lists, so that pair is not made.)

**R4 − R3** (frag2 + analogue with and without the regrouped lists; 2,146 tier-1 molecules, all 3,172 tier-2 ones):

| reading | n | R4 | R3 | R4 − R3 |
|---|---|---|---|---|
| tier 1 class1, all | 2,146 | 0.6822 | 0.6866 | −0.0045 [−0.0092, +0.0002] |
| tier 1 class1, refs ≠ 0 | 1,011 | | | +0.0039 [−0.0022, +0.0104] |
| tier 1 class1_k1 / _k3 / _k10, all | 2,146 | | | −0.0090 / −0.0099 / −0.0061 |
| tier 1 class2, all | 2,146 | 0.6556 | 0.6680 | −0.0123 [−0.0173, −0.0076] |
| tier 1 20/40/40, all | 2,146 | 0.3987 | 0.4045 | −0.0058 [−0.0085, −0.0033] |
| would-be A, class2 | 894 | 0.8622 | 0.8664 | −0.0042 [−0.0090, +0.0014] |
| would-be B (plain table), class2 | 242 | 0.7624 | 0.7749 | −0.0125 [−0.0295, +0.0050] |
| regrouped would-be B, class2 | 232 | 0.4862 | 0.3132 | **+0.1730 [+0.1367, +0.2116]** |
| tier 2 out of fold 20/40/40 | 3,172 | 0.4827 | 0.4870 | −0.0043 [−0.0061, −0.0027] |
| tier 2 regrouped lists out of fold, class2 | 3,077 | 0.3341 | 0.1754 | +0.1587 [+0.1502, +0.1676] |

**R4 − R0** on the GLACIER-clean molecules (where both are honest; `compare_frag2_analogue_regroup_vs_combined3_plain_dev`):
regrouped +0.1009 [+0.0613, +0.1384] (0.4752 against 0.3743), but class1 −0.0381 [−0.0479, −0.0295] and would-be A
class2 −0.0252 [−0.0459, −0.0082]: R4 does not replace combined3 there; GLACIER carries what R4 lacks.

## The expected board delta

`0.19 · d(class1, refs ≠ 0) + 0.28 · d(class2, would-be A) + p2B · d(regrouped)`, the interval a joint bootstrap over
the tier-1 molecules (`board` in each comparison's JSON):

| p2B | R1 − R0 | R2 − R0 | R4 − R3 |
|---|---|---|---|
| 0 | −0.0081 [−0.0133, −0.0034] | −0.0015 [−0.0061, +0.0029] | −0.0004 [−0.0025, +0.0016] |
| 0.1 | +0.0081 [+0.0021, +0.0143] | +0.0130 [+0.0076, +0.0186] | +0.0169 [+0.0129, +0.0214] |
| 0.2 | +0.0242 [+0.0158, +0.0330] | +0.0276 [+0.0204, +0.0355] | +0.0341 [+0.0269, +0.0425] |
| 0.3 | +0.0404 [+0.0292, +0.0524] | +0.0422 [+0.0324, +0.0527] | +0.0514 [+0.0406, +0.0638] |

The weights leave out the class-1 molecules without references and the would-be-B molecules' plain rows, which is
where R1's tier-1 class1 and class2 losses concentrate (class1 −0.0205 over all 1,619, −0.0074 over the 485 with a
reference).

## The rule, evaluated

| criterion | R1 − R0 | holds |
|---|---|---|
| regrouped class2 ≥ +0.05, interval above 0 | +0.1616 [+0.1292, +0.1966] | yes |
| would-be A class2 ≥ −0.02 | −0.0238 | **no** |
| class1 ≥ −0.01 | −0.0205 | **no** |
| tier-2 out of fold 20/40/40 ≥ −0.01 | −0.0018 | yes |

**R1 is not a candidate second final**: it fails two of the four criteria, by 0.0038 and 0.0105. For information, not
a candidate under the rule (which was written for R1): R2 fails only class 1 (−0.0250), and R4 − R3 meets all four
(+0.1730, −0.0042, −0.0045, −0.0043).

**Which class 1 the rule used.** Criterion 3, as committed in `79c30c0` before any tier-1 read, is the `class1`
condition over all the run's tier-1 development molecules (1,619 for R1 − R0): −0.0205, the number in the table above.
The realistic readings of `rankers-realistic` (`rankers/realistic.py`) and this page's expected board read class 1
over the molecules with at least one reference spectrum (refs ≥ 1, 485 here): R1 − R0 −0.0074 [−0.0169, +0.0017]
(`compare_combined3_regroup_vs_combined3_plain_dev.json`, `paired["refs != 0"]`). Under that definition criterion 3
would hold, but criterion 2 still fails (−0.0238), so **R1 would still not be a candidate**. Also for information,
with no decision attached (the rule is not re-decided here): under refs ≥ 1, R2 − R0 meets all four (+0.1457, −0.0010,
−0.0065, +0.0010) and R4 − R3 too (+0.1730, −0.0042, +0.0039, −0.0043).

## The skew check (R1)

`benchmark/baselines.py --methods merge_rerank_combined3_regroup --pool build/pool/pool.parquet --pool-tiers AB
--label-suffix @poolAB --tiers 1 --processes 4` (1,071 s for the six conditions; `runs_merge_rerank_combined3_regroup.json`),
then `rankers/skew.py --method merge_rerank_combined3_regroup --tier 1` (`results/rankers/combined3_regroup/skew_t1.json`):
**0 molecules differing on every condition** (class1 0.7244, class1_k1 0.7034, class1_k3 0.7044, class1_k10 0.7119,
class2 0.6995, end to end and from the tables alike). The run covers all 2,634 tier-1 molecules, the final slice
included, so these MRRs are the consistency check only, not a reading. GLACIER's values came from the cache.

## Choices made, and deviations

- **R0 and R3 read the regrouped lists out of fold** (`--retier-eval resample`) without training on them; their fits
  and plain readings are unchanged (R0's trees are combined3's exactly), and it gives the paired tier-2 regrouped line.
- **R0, R2 and R3 are exported** (`predict/rerank_model_<label>.json`, not registered), because the paired comparison
  scores exported models. They ship in `code.zip` like every `rerank_model*.json` (about 0.4 to 0.6 MB each).
- **The base model of R1, R2 and R4 is trained on the regrouped lists too** (`stack.py`'s "the same procedure on
  FEATURES alone"); the comparisons in this page are between stacked models.
- **The folds are the plain rows'** (GroupKFold over the plain rows' molecules, each regrouped list in its molecule's
  fold), so that a run and its control are scored by the same folds; GroupKFold over all rows would have moved
  molecules between folds because it balances row counts.
- **Only tier-A accepted rows are retiered.** The 92 accepted rows that are tier-B pool rows already are tier B and
  keep their own counts (MergeRanker ignores them in `retier`); 2 molecules whose only accepted rows are tier B are not
  in the regrouped tables. The resample override changes the retiered keys only; donors exclude every accepted key.
- **The donor's draw is seeded per molecule** by (0, sha256 of the molecule id) rather than one generator consumed in
  molecule order, so a molecule's draw does not depend on which others are built.
- **"Class 1" in the rule** is read as the `class1` condition over the run's tier-1 molecules, as `stack.py` reports
  it; the class-1 reading over the molecules with a reference is reported beside it, and the board formula uses it.
- **Caches**: the shared tier-B fingerprint, fragment, metric-key and SMILES caches were read only; what they lacked
  went to `build/rankers/regroup/`. **The instructed end-to-end run (`baselines.py`) rewrote
  `build/benchmark/key_cache.parquet`** (the scorer's metric-key cache adds the SMILES it has not seen, here from the
  class-3 lists) **and wrote its six submissions under `build/benchmark/submissions/`**: outside the paths this build
  may write, inherent to that command; the cache's values are deterministic functions of the SMILES. Afterwards the
  cache holds one row per SMILES and every SMILES of the submissions under `build/benchmark/submissions/`, of both
  tiers' answers and of the plain tables' candidates, and a random sample of its rows recomputes to the same key and
  composition (the review's check of 2 November, not committed): no sign of a row lost or changed.
  **GLACIER's simulation cache** (`build/rankers/glacier/sim_cache/`, the scorer's own) gained 13 part files (00173 to
  00185: the 1,269 new simulations of the resample table); its earlier parts are unchanged.
- **The full test suite was run after one code commit rather than before it** (`dce3b2d`, the check-t1 record; only
  the regroup tests ran first); it passed (241 passed) straight after.
- The comparison records carry `3f6d90e-dirty`: the tracked comparison files were being rewritten by the same reruns;
  no code differed from `3f6d90e`.

## What the path showed

- **The windows file misses some accepted structures.** `is_answer` in `windows_t2_AB.parquet` is computed only on the
  rows its build scored, so 9 tier-2 molecules keep an accepted answer row in tier A in the regrouped tables (an
  accepted structure the map does not list). Small (9 of 3,077), and the tier-1 retier table has none, but a map built
  from the scorer's rule over the whole window would close it.
- **Retiered answers between 5 and 10 ppm come back as tier B through the fill window** (12 keys in keep), the real
  path's behaviour (`MergeRanker.windows` re-tiers inside the fill at the fill's ppm).
- **Tier-B embeddings depend slightly on torch's thread count**: 14 of 303,252 shared rows (tier 1's check: 1 or 2
  of 33,400 per column) differ by up to 1.5e-6. It did not matter here (the skew check found 0 differing molecules), but the tables
  and Kaggle (4 CPUs) can differ in the last float16 bit of a tier-B embedding.
- **Latent writes to the shared `build/`**: `benchmark.baselines.merge_query_embeddings` re-embeds and overwrites
  `build/merge/query_embeddings_t<tier>.npy` when a fresh sample disagrees by more than 1e-4 (it agreed to 0 here), and
  `FragmentCache` and `keys_and_compositions` append to the shared caches whenever keys are new.
- **`rankers.common.key_smiles`' shared cache covers only the three original tables**; a new table's keys need
  `rankers.regroup.key_smiles` (366 keep and 661 resample keys were missing).
- **The regrouped tier-1 reading keeps the answers' documentation** (`rerank_t1_retier.parquet` is a keep-style table):
  a would-be-B answer on the test is mostly undocumented, as the resample tables make the tier-2 ones. It flatters
  models that trust documentation and understates what the resample training buys.
- **Limitation: the 400-round cap binds** (`benchmark.merge_rerank.MAX_ITER`; each run's `stack.json`, `choice`). The
  refits chose 399 rounds for R1's stacked model and 400 for R4's, and 400, 392 and 399 for the base models of R0, R1
  and R4; R3's stacked model chose 397, with fold rounds up to 399. R0's stacked model (321) and R2's (348) stopped on
  their own. The regrouped lists make the inner validation keep improving, so R1 − R0 compares a capped model with one
  that converged, and a capped model may be undertrained. No run with a higher cap was made: every reading on this
  page is of the capped models.

## What I would do next

1. **R4's recipe with GLACIER outside the trees** (handoff item 1): train on all 3,172 molecules with frag2 + analogue
   and the regrouped lists, then re-sort same-formula groups by `z(re-ranker) + w · z(GLACIER)` with `w` fitted on the
   clean tier-2 molecules. R4 shows the regrouped lists cost almost nothing with 3,172 molecules; R1 shows they cost
   would-be A and class 1 with 699, and R4 − R0 shows GLACIER is what R4 lacks.
2. **A resample version of the tier-1 regrouped reading** (the would-be-B molecules with the answer's counts drawn
   from a tier-B candidate, as for tier 2), to read every model on undocumented tier-B answers; it needs three more
   score tables.
3. **The weight share for the 699-molecule set**, chosen on tier 2 out of fold before any tier-1 read (W in 0.05 to
   0.2, and 400+ rounds), since R1's tier-2 reading did not show the tier-1 losses: a W chosen there might still fail.
4. **The accepted-structure map from the scorer's rule** over the whole window (the 9 molecules above).
