# The regrouped re-ranker at 800 rounds, a resampled regrouped reading, and a class-1 guard (2 November 2026)

Branch `rankers-regroup2`, from `main` at `e6ef354`. Three parts, in this order: (B) tier 1's regrouped table with the
answers' documentation counts resampled, so that every model is also read on undocumented tier-B answers; (A) the
regrouped combined3 rerun with a higher round cap, under the rule below, with two candidates against one control;
(G) a class-1 guard for the re-ranker's first guess. No Kaggle work. Every number on this page comes from a JSON file in
this directory or a file it names.

## Setup

- **Keep ids.** Every tier-1 reading is over the dev set (tier 1 without `benchmark/frozen/final_slice_t1.txt`, md5
  `17a8b76f9649527754297aaee448260f`, checked). The runs use the regroup branch's list
  `build/rankers/regroup/dev_glacier_clean.txt` (read only: `build/rankers/glacier/clean_ids.txt` without the slice;
  tier 1 1,619 molecules, tier 2 699; `results/rankers/regroup/keep_ids.json`). The final slice is never read.
- **Compute.** Parts B to G ran one heavy job at a time. The cap was 4 processes or threads per job at the start; the
  manager raised it to 12 during Part B (the user's decision). The first smoke build of Part B ran on 4 processes, and
  everything after it on 12: the rebuilt kept table, the resample table, its three score tables, and every
  `rankers/stack.py` run (`--threads 12`, so XGBoost's `nthread` is 12; the regroup branch's R0 to R4 used 4). Torch's
  thread count moves tier-B embeddings in the last decimals (`results/benchmark/hygiene/README.md`, F2). On these tables
  it moved nothing: the rebuilt kept table equals the shipped one in every column (below).
- **Writes to the shared `build/`.** New files only: `build/merge/rerank_t1_retier_resample.parquet`,
  `build/rankers/{frag2,analogue,glacier}/scores_t1_retier_resample.{parquet,json}`, and `build/rankers/regroup2/`
  (caches, logs, the out-of-fold records, the path check). `md5.json` (`rankers/regroup.py md5`) holds the md5 of the
  shared files this branch reads. After Part B (stage `after_part_b`), the five files checked before the build
  (`query_embeddings_t1.npy`, `rerank_t1.parquet`, `rerank_t1_retier.parquet`, `build/benchmark/key_cache.parquet`,
  `build/rankers/hygiene/candidate_metric_keys.parquet`) still have their earlier md5s, compared by `diff` against
  `build/rankers/regroup2/logs/md5_before_partB.txt`.

## Part B: tier 1's regrouped table, counts resampled

**The build** (`benchmark/rerank_features.py --retier-t1 resample --processes 12`; record `tables.json`,
`t1_retier_resample`). The table holds tier 1's would-be-B molecules through the retier path of
`rerank_t1_retier.parquet`: the `retier_b` rows of `build/merge/windows_t1_AB.parquet` (337 rows in 334 molecules,
334 of them tier A, one per molecule, and 3 already tier B, which `MergeRanker`'s `retier` ignores). On top of that,
the resample override of tier 2's tables applies (`rankers.regroup.ResampleRanker`: one tier-B donor from the
molecule's 5 ppm window, seeded by (0, sha256 of the molecule id), every accepted key excluded). The 334 retiered keys
take the donor's `pmid_count`, `patent_count` and `n_taxa` before S4 orders the window. Result: 334 molecules,
33,400 rows, every molecule with a donor.

- Donors: pop 0 for 97.6 %, n_taxa 0 for 100 %.
- The answers' own counts: pop 0 for 67.4 %, n_taxa 0 for 100 %.
- So the override changes the documentation of about a third of the answers.

The shared caches and the query embeddings were read only (`rankers.regroup.read_only_query_embeddings` refuses to
re-embed): no fingerprint and no fragment list was missing. 6 candidate keys lacked a metric key in the shared file and
went to `build/rankers/regroup2/candidate_metric_keys.parquet`, which `rankers.regroup.metric_keys` layers under the
shared file, so the readings keep the one-guess-per-metric-key rule. Build time: 34 s.

**The path check** (`--retier-t1 keep --out-dir build/rankers/regroup2/check_t1`; `tables.json`,
`t1_retier_keep_check`): the same code without the override rebuilds `rerank_t1_retier.parquet` exactly: the same 334
molecules and 33,400 rows, with no difference in any column (features, positions, labels, compositions), on 12 threads.

**Against the kept table** (`rankers/regroup.py compare-t1-tables --scores`; `tables.json`,
`t1_retier_resample.against_the_kept_table` and `score_tables_against_the_kept_table`):

| | counts kept (`rerank_t1_retier.parquet`) | counts resampled (`rerank_t1_retier_resample.parquet`) |
|---|---|---|
| molecules (all) | 334 | 334 (the same) |
| molecules with the same first 100 keys | | 327 (7 swap one key across the 100) |
| dev set (232 molecules): answer in S4's first 100 / 40 / 25 | 188 / 157 / 141 | 182 / 149 / 138 |
| dev set: median first answer position | 8 | 8.5 |
| GLACIER-clean dev set (220): answer in the first 100 / 40 / 25 | 176 / 146 / 130 | 171 / 138 / 127 |

On the 33,393 shared (molecule, key) rows:

- Only `pop`, `pop_pmid` and `order_score` differ, on 79 of the 262 moved keys present in both. The others' donors had
  the same counts: zero.
- `s4_rank` and `position` differ on 727 rows.
- Every other feature, the labels and the compositions are equal; tolerance 1e-5, but no difference was seen at all.

The score tables:

- frag2 and analogue differ only in the 7 molecules whose key sets changed (ranks and gaps within the set).
- GLACIER also differs in molecules whose keys did not change (25 rows of `glacier_cos`, 24 of them there), because its
  scope is S4's first 40 by position and the positions moved.
- GLACIER ran 0 new simulations.
- Score times: frag2 6 s, analogue 19 s, GLACIER 7 s.

The coverage is read over the dev set only; the final slice's answers were not read.

**The readers.**

- `rankers/realistic.py` reads the second table as `class2, regrouped would-be B, counts resampled`. Its pages label
  the two "class2, regrouped, counts kept" and "class2, regrouped, counts resampled".
- `rankers/stack.py` reads it whenever the table and its score tables exist (`regrouped_resampled_would_be_B_class2`).
- `rankers/regroup.py compare` reads it too (`regrouped_resampled_would_be_B_class2`, `board_resampled`, `board_mean`).
- The headline expected board takes the mean of the two tables' differences as its regrouped term:
  `expected_board_mean` and `board_mean`. The old keys keep their meaning (`expected_board` and `board`: the kept
  table's term).
- Tests: `tests/test_regroup2.py`.

## Part A: the rule (written and committed before any tier-1 read of these runs)

Three runs of `rankers/stack.py --scorers frag2 glacier analogue --keep-ids build/rankers/regroup/dev_glacier_clean.txt
--max-rounds 800 --threads 12 --save-oof --oof-dir build/rankers/regroup2 --export` (S5's setting: rank:ndcg, 2:1,
variant A, depth 4, min_child_weight 10; the inner-split round selection reads 800 rounds instead of 400 and is
otherwise unchanged; none registered by the run):

| run | label | regrouped rows |
|---|---|---|
| C0 (the control) | `combined3_plain_800` | none |
| C1 | `combined3_regroup_resample_800` | `--retier-train resample --retier-weight-share 0.20` |
| C2 | `combined3_regroup_keep_800` | `--retier-train keep --retier-weight-share 0.20` |

Each candidate is paired against C0 on the same dev molecules by `rankers/regroup.py compare --models <C>
combined3_plain_800 --keep-ids build/rankers/regroup/dev_glacier_clean.txt --rule2 --out-dir results/rankers/regroup2`
(both exported models scored on the same tables; 1,000 paired bootstrap resamples over molecules, seed 0). **A
candidate passes if all four hold:**

1. the regrouped class 2 (tier 1's would-be-B molecules with their answer moved to tier B) gains at least +0.05, with
   the 95 % interval excluding zero (lower bound above 0), on **both** regrouped tables: counts kept
   (`rerank_t1_retier.parquet`) and counts resampled (`rerank_t1_retier_resample.parquet`);
2. would-be-A tier-1 class 2 loses no more than 0.02 (C − C0 ≥ −0.02);
3. tier-1 class 1 over the dev molecules with at least one reference spectrum loses no more than 0.01 (C − C0 ≥ −0.01);
4. the tier-2 out-of-fold 20/40/40 mix on the plain rows loses no more than 0.01 (C − C0 ≥ −0.01; the runs share their
   folds).

**Decision.**

- If both pass, the candidate is the one with the higher expected board delta at a tier-B share of 0.2:
  0.19 · d(class 1, refs ≥ 1) + 0.28 · d(class 2, would-be A) + 0.2 · d(regrouped), where d(regrouped) is the mean of
  the two tables' differences (point estimates; a tie at four decimals goes to the higher would-be-A class 2).
- If one passes, that one is the candidate.
- If none passes, there is no candidate.

Every number is reported either way, including the rounds each model used (base and stacked, the five folds and the
refit) and whether any reached 800.

**After the decision.**

- The candidate is registered as `merge_rerank_combined3_regroup`, replacing the stale registration (R1, trained on
  the old tables). Its old export moves to `predict/rerank_model_combined3_regroup_v1.json` (and `.xgb.json`),
  unregistered. The new registration takes combined3's `kaggle` block.
- The skew check: `benchmark/baselines.py --methods merge_rerank_combined3_regroup --pool build/pool/pool.parquet
  --pool-tiers AB --label-suffix @poolAB --tiers 1 --processes 12`, then `rankers/skew.py --method
  merge_rerank_combined3_regroup --tier 1`; it must show 0 molecules differing. This end-to-end run covers all of
  tier 1, the final slice included, and is a consistency check only.
- The shipped combined3 is read on the resample table too (`rankers/regroup.py compare --models combined3
  combined3_plain_800 ...` and the candidate against combined3), so its line exists.

## Part G: the rule (written and committed before any read of the guard)

**Variant B(t).** S4's first key stays first when it is a library hit (a candidate with library rows, `lib_rank`
defined) whose mean cosine is at least t. The rest of the first 100 is re-ranked by the model, then the
one-guess-per-metric-key rule applies, as for variant A. Variant B(0.7), the shipped `cutoff`, is the existing variant
B. The threshold becomes a `rerank` parameter, `leader_threshold` (default `cutoff`), in `predict/rerank.py`, with its
mirror in `benchmark/merge_rerank.order_key`.

**Models.** The shipped combined3 (`predict/rerank_model_combined3.json`), and the Part A candidate if there is one.
The grid is t ∈ {0.7, 0.8, 0.9, 0.95, 1.0}.

**Choosing t on tier 2, out of fold.**

- The margins are the model's own out-of-fold margins on the plain tier-2 rows (the folds of
  `benchmark.merge_rerank.cross_validate`).
- The candidate's come from its Part A run (`--save-oof`).
- The shipped combined3's training tables have since been rebuilt (`results/benchmark/hygiene/README.md`, F2), so its
  margins come from its recipe rerun on today's tables: `rankers/stack.py --scorers frag2 glacier analogue --keep-ids
  build/rankers/regroup/dev_glacier_clean.txt --label combined3_recipe400 --threads 12 --save-oof --oof-dir
  build/rankers/regroup2`. That is 400 rounds and the same 699 tier-2 molecules, not exported.
- For each t, the reading is the tier-2 out-of-fold 20/40/40 mix and class 1 under B(t), over the 699 molecules, beside
  variant A.
- **t\* is the t with the highest 20/40/40 mix.** A tie at four decimals goes to the higher class 1, then to the higher
  t.

**One read on the dev set** (the GLACIER-clean dev molecules above, the model's exported trees, B(t\*) − A paired):

- **The guard is adopted for that model if** class 1 over the molecules with at least one reference spectrum gains at
  least +0.005, with the 95 % interval above zero, and none of the four other readings loses more than 0.002
  (B(t\*) − A ≥ −0.002): would-be-A class 2, would-be-B class 2 (the plain table, answer in tier A), regrouped counts
  kept, and regrouped counts resampled.
- If adopted, `predict/merge_params.json` sets `"variant": "B"` and `"leader_threshold": t*` for that method, and the
  skew check is rerun for it.
- Otherwise the numbers are recorded and variant A stays.
- The commands are `rankers/regroup.py guard-choose` and `guard-read`, which refuses a second read of a model.

## Part A, second read: C1p and C2p (pre-registered after the first read, before these runs)

Added at the coordinator's request after the first read (C1 and C2 against C0, recorded below; C2 passed and was
registered). The twostage builder found that with regrouped copies in training, choosing the round count on an inner
split that holds the regrouped lists hurts would-be A: the rounds are chosen for the regrouped lists. **The first read
stands as recorded.** Two more runs are the same as C1 and C2 with `--plain-validation`: the inner split's ndcg@25,
which picks the rounds of every fit (the five folds and the refit, base and stacked), reads only the validation
molecules' plain queries (`rankers.regroup.fit_plain_validation`).

- The validation molecules' regrouped lists are out of the metric, and, as before, out of the curve's training rows,
  since their molecules are validation molecules.
- The refit uses every row, the regrouped lists included.
- The same 800-round cap, keep ids, scorers and 12 threads.

| run | label | regrouped rows |
|---|---|---|
| C1p | `combined3_regroup_resample_800p` | `--retier-train resample --retier-weight-share 0.20 --plain-validation` |
| C2p | `combined3_regroup_keep_800p` | `--retier-train keep --retier-weight-share 0.20 --plain-validation` |

**Rule.**

- Each is paired against C0 by the same `rankers/regroup.py compare ... --rule2`, and the same four criteria apply.
- The passing candidates are C2 (it passed the first read) and whichever of C1p and C2p pass.
- If more than one passes, the one with the higher expected board delta at p2B 0.2 (the mean of the two regrouped
  tables; each against C0, on the same molecules) wins. A tie at four decimals goes to the higher would-be-A class 2.
- If the winner is not C2, it replaces C2 as `merge_rerank_combined3_regroup`. C2's export stays at
  `predict/rerank_model_combined3_regroup_keep_800.json`; `_v1` stays R1's. The skew check is then rerun.
- The rounds of each model are reported.
- Part G's "Part A candidate" is the winner of this second read.

**The metric keys of the resample table** (the coordinator's second point). The table's 6 candidate keys that
`build/rankers/hygiene/candidate_metric_keys.parquet` lacks were computed at build time into
`build/rankers/regroup2/candidate_metric_keys.parquet` (`rankers.regroup.write_metric_keys`), and they agree with
`predict.merge.metric_key`. The readers' loader for the regrouped tables (`rankers.regroup.init_tier`, through
`rankers.regroup.metric_keys`) reads both files, so every reading of the resample table above, the first read included,
applied the one-guess-per-metric-key rule: no log line of these runs reports a table read without it. The check is
`rankers/regroup.py check-metric-keys` (`tables.json`, `t1_retier_resample.metric_keys_check`).

**Part G's margins for the candidate (a clarification, written before the guard's runs).** After the second read the
candidate is C2. C2p's exported trees are identical to it, but its out-of-fold margins differ, because its folds chose
other rounds. The guard reads C2's out-of-fold margins (`build/rankers/regroup2/oof_margins_combined3_regroup_keep_800.parquet`,
from the run the registration copied). C2p's choice of t is computed beside it for information, with no dev-set read
of its own.

## Part A, amended by the user's decision (2026-11-02 23:27 EST, written before any read it governs; its command names restored at 23:29, before any read)

The user's decision, relayed by the coordinator: small losses on would-be A and on class 1 are acceptable. The
earlier rule's readings stay as recorded (the first and second reads above). **The second final is the candidate with
the highest expected board delta against the shipped combined3 at a tier-B share of 0.2**: 0.19 d(class 1, refs ≥ 1) +
0.28 d(class 2, would-be A) + 0.2 d(regrouped), where d(regrouped) is the mean of the kept and resampled tables.

- **The candidates**: C1, C2, C1p and C2p. A tie at 0.2 (four decimals) is broken by the delta at p2B 0.3.
- **The only conditions**, against C0 (the earlier reads' compare records):
  - would-be-A class 2 ≥ −0.03;
  - class 1 (refs ≥ 1) ≥ −0.03;
  - tier-2 out-of-fold 20/40/40 on the plain rows ≥ −0.01.
- **The read**: each candidate paired against combined3 by `rankers/regroup.py compare --models <C> combined3
  --keep-ids build/rankers/regroup/dev_glacier_clean.txt --out-dir results/rankers/regroup2`, read by `rankers/regroup.py
  decide` (`decision.json` and `.md`). Every candidate's delta is reported at p2B 0, 0.1, 0.2 and 0.3 with its
  interval.
- **One read already happened.** C2 against combined3 (`compare_combined3_regroup_keep_800_vs_combined3.json`, +0.0283
  at 0.2) was read before this decision, for the brief's re-read of combined3. It is used as it stands.
- **Known ties.** C1 and C1p, and C2 and C2p, are the same exported trees (the second read above), so they tie at
  every share; such a tie is not a choice between models. If one of these pairs wins, the model is registered from the
  pair's first run (C1 or C2).
- **After the choice.** The winner is registered as `merge_rerank_combined3_regroup`. If that is C2, the registration
  and its skew check above stand; otherwise it is re-registered and the skew check rerun as briefed.
- **Part G** keeps its own rule; its "Part A candidate" is this winner.

# Results

## Part A: the runs

`results/rankers/<label>/stack.{json,md}` (code `2e527e2`, the rule's commit; 12 XGBoost threads); tier-1 numbers over
the GLACIER-clean dev molecules (1,619: 485 with a reference spectrum, 379 would-be A, 230 would-be B, 220 in each
regrouped table). Rounds: the stacked and base models' refit (on all 699 tier-2 molecules) and the five folds
(`choice`, `rounds_at_the_cap` in each record).

| run | tier-2 out of fold 20/40/40 (stacked; base) | tier-2 regrouped lists out of fold, class 2 (stacked; base) | class 1, refs ≥ 1 | class 2, would-be A | class 2, would-be B (plain table) | regrouped, counts kept | regrouped, counts resampled | stacked rounds: refit; folds | base rounds: refit; folds | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| C0 `combined3_plain_800` | 0.4575; 0.4205 | (none) | 0.9190 | 0.8602 | 0.8148 | 0.4237 | 0.3731 | 788; 190, 276, 696, 270, 366 | 686; 284, 231, 291, 292, 428 | 308 |
| C1 `combined3_regroup_resample_800` | 0.4498; 0.4200 | 0.3344; 0.1427 (resample lists) | 0.9180 | 0.8375 | 0.7698 | 0.5225 | 0.4856 | 302; 510, 541, 538, 689, 364 | 614; 524, 195, 687, 250, 565 | 239 |
| C2 `combined3_regroup_keep_800` | 0.4548; 0.4214 | 0.6687; 0.6353 (keep lists) | 0.9174 | 0.8542 | 0.7884 | 0.5270 | 0.4678 | 798; 309, 171, 624, 403, 576 | 362; 444, 195, 218, 175, 565 | 210 |
| S5 shipped (the same molecules) | | | 0.8736 | 0.7966 | 0.6949 | 0.1846 | 0.1495 | | | |

**No model reached 800 rounds**, but two refits came close: C2's stacked model chose 798 and C0's 788 (the best
round of the inner split's ndcg@25 curve lies near the cap), and the folds reached 696 (C0) and 689 (C1). A 400-round
cap would have stopped both refits short of the round they chose, and the 800 cap may still bind C2's. C1's stacked
refit chose 302 (R1, on the tables of before F2, 4 threads and the 400 cap, chose 399).

**The 800 cap binds C2's stacked refit, by 14 rounds** (the review's check, `rankers/cap_check.py --label
combined3_regroup_keep_800 --rounds 1600`; `cap_check_combined3_regroup_keep_800.json`, whose `git_commit` names the
parent of the commit that added the script). The same inner split's curve, trained for 1,600 rounds, reproduces the
record's choice within 800 (round 798, ndcg@25 0.878947) and peaks at round 812 (0.879579), then falls (0.872814 at
1,000, 0.871277 at 1,200). On the plain validation queries alone it peaks at the same rounds (798 within the cap at
0.842778, 812 overall at 0.843511), which is why C2p chose 798 too. The uncapped choice would add 14 trees for +0.0006
of inner ndcg@25. The registered model is the capped one. C0's refit (788) was not checked.

## Part A: the rule, evaluated

`rankers/regroup.py compare --models <C> combined3_plain_800 --keep-ids build/rankers/regroup/dev_glacier_clean.txt
--rule2 --out-dir results/rankers/regroup2` (`compare_<C>_vs_combined3_plain_800.{json,md}`, the `rule2` block):

| criterion | C1 − C0 | holds | C2 − C0 | holds |
|---|---|---|---|---|
| regrouped class 2, counts kept, ≥ +0.05, interval above 0 | +0.0988 [+0.0708, +0.1294] | yes | +0.1033 [+0.0780, +0.1304] | yes |
| regrouped class 2, counts resampled, ≥ +0.05, interval above 0 | +0.1125 [+0.0827, +0.1434] | yes | +0.0947 [+0.0687, +0.1192] | yes |
| would-be-A class 2 ≥ −0.02 | −0.0227 [−0.0383, −0.0078] | **no** | −0.0060 [−0.0196, +0.0062] | yes |
| class 1 over refs ≥ 1 ≥ −0.01 | −0.0010 [−0.0103, +0.0086] | yes | −0.0016 [−0.0105, +0.0072] | yes |
| tier-2 out-of-fold 20/40/40 (plain rows) ≥ −0.01 | −0.0077 [−0.0128, −0.0028] | yes | −0.0027 [−0.0068, +0.0018] | yes |
| expected board delta at p2B 0.2, mean of the two tables | +0.0146 [+0.0072, +0.0227] | | +0.0178 [+0.0117, +0.0245] | |

**C2 passes, C1 fails one criterion (would-be-A class 2, by 0.0027): the candidate is C2, `combined3_regroup_keep_800`.**

The other readings of the two comparisons (not part of the rule):

| reading | n | C1 − C0 | C2 − C0 |
|---|---|---|---|
| class 1, all dev molecules (includes 1,134 without a reference) | 1,619 | −0.0259 [−0.0338, −0.0187] | −0.0269 [−0.0336, −0.0199] |
| class 2, would-be B, plain table (answer in tier A; never part of the board) | 230 | −0.0450 [−0.0671, −0.0252] | −0.0264 [−0.0483, −0.0042] |
| class 2, all dev molecules | 1,619 | −0.0355 [−0.0434, −0.0279] | −0.0294 [−0.0361, −0.0227] |
| 20/40/40, all dev molecules (includes would-be 3; not a test-like class-2 reading) | 1,619 | −0.0194 [−0.0237, −0.0153] | −0.0171 [−0.0209, −0.0134] |

The expected board delta against C0 (0.19 d(class 1, refs ≥ 1) + 0.28 d(class 2, would-be A) + p2B d(regrouped); joint
bootstrap over the tier-1 molecules, `board_mean`, `board`, `board_resampled`):

| p2B | C1 − C0, mean of the two tables | counts kept | counts resampled | C2 − C0, mean of the two tables | counts kept | counts resampled |
|---|---|---|---|---|---|---|
| 0 | −0.0065 [−0.0114, −0.0015] | −0.0065 | −0.0065 | −0.0020 [−0.0061, +0.0022] | −0.0020 | −0.0020 |
| 0.1 | +0.0040 [−0.0016, +0.0102] | +0.0034 | +0.0047 | +0.0079 [+0.0031, +0.0129] | +0.0083 | +0.0075 |
| 0.2 | +0.0146 [+0.0072, +0.0227] | +0.0132 | +0.0160 | +0.0178 [+0.0117, +0.0245] | +0.0187 | +0.0169 |
| 0.3 | +0.0252 [+0.0156, +0.0355] | +0.0231 | +0.0272 | +0.0277 [+0.0193, +0.0369] | +0.0290 | +0.0264 |

## Part A, second read: C1p and C2p, evaluated

`results/rankers/<label>/stack.{json,md}` (code `aa00eea`; the records say `-dirty` because the end-to-end run's
tracked result files, written just before, were not yet committed; no code differed) and
`compare_<label>_vs_combined3_plain_800.{json,md}`.

| run | inner metric reads | tier-2 out of fold 20/40/40 (stacked; base) | stacked rounds: refit; folds | base rounds: refit; folds | stacked inner ndcg@25 at the chosen round |
|---|---|---|---|---|---|
| C1 | every validation query | 0.4498; 0.4200 | 302; 510, 541, 538, 689, 364 | 614; 524, 195, 687, 250, 565 | 0.854612 |
| C1p | plain queries only | 0.4505; 0.4200 | 302; 428, 211, 353, 187, 260 | 308; 298, 195, 183, 250, 374 | 0.839642 |
| C2 | every validation query | 0.4548; 0.4214 | 798; 309, 171, 624, 403, 576 | 362; 444, 195, 218, 175, 565 | 0.878947 |
| C2p | plain queries only | 0.4543; 0.4214 | 798; 164, 171, 624, 326, 212 | 362; 444, 195, 218, 133, 578 | 0.842778 |

**Both stacked refits chose the same round under either metric** (302 and 798). So C1p's and C2p's exported trees are
C1's and C2's exactly (the same trees in `predict/rerank_model_*_800p.json`), and every tier-1 reading is the same. The
plain-only metric changed the folds' rounds (C1's folds fell from 510-689 to 187-428) and C1p's base refit (614 to
308), so the tier-2 out-of-fold readings differ a little. None reached 800.

| criterion (against C0) | C1p | holds | C2p | holds |
|---|---|---|---|---|
| regrouped, counts kept | +0.0988 [+0.0708, +0.1294] | yes | +0.1033 [+0.0780, +0.1304] | yes |
| regrouped, counts resampled | +0.1125 [+0.0827, +0.1434] | yes | +0.0947 [+0.0687, +0.1192] | yes |
| would-be-A class 2 | −0.0227 [−0.0383, −0.0078] | **no** | −0.0060 [−0.0196, +0.0062] | yes |
| class 1, refs ≥ 1 | −0.0010 [−0.0103, +0.0086] | yes | −0.0016 [−0.0105, +0.0072] | yes |
| tier-2 out of fold 20/40/40 | −0.0070 [−0.0121, −0.0021] | yes | −0.0032 [−0.0072, +0.0008] | yes |
| expected board delta at p2B 0.2, mean of the two tables | +0.0146 [+0.0072, +0.0227] | | +0.0178 [+0.0117, +0.0245] | |

**Decision.** The passing candidates are C2 and C2p, at the same board delta (+0.0178) and the same would-be-A class 2
(the tie-break): they are the same trees. **The registration of C2 as `merge_rerank_combined3_regroup` stands**, and so
does its skew check. On this recipe the plain-only round choice did not reproduce the twostage builder's finding.

## The registration and the skew check

- `rankers/regroup.py register --model combined3_regroup_keep_800 --as combined3_regroup --kaggle-from
  merge_rerank_combined3` (`register.json`). R1's model moved to `predict/rerank_model_combined3_regroup_v1.json` and
  `.xgb.json`, unregistered; the variant reads a copy of C2's export, with combined3's `kaggle` block (GLACIER and
  analogue datasets).
- The skew check: `benchmark/baselines.py --methods merge_rerank_combined3_regroup --pool build/pool/pool.parquet
  --pool-tiers AB --label-suffix @poolAB --tiers 1 --processes 12` (1,368 s; `results/rankers/runs_merge_rerank_combined3_regroup.json`),
  then `rankers/skew.py --method merge_rerank_combined3_regroup --tier 1` (`results/rankers/combined3_regroup/skew_t1.json`).
  **0 molecules differing on every condition**: class1 0.7120, class1_k1 0.7007, class1_k3 0.7014, class1_k10 0.7057,
  class2 0.7024, end to end and from the tables alike; class 3 reads 0.000. The run covers all 2,634 tier-1 molecules,
  the final slice included, so these MRRs are the consistency check only, not a reading.
- What the run wrote to the shared `build/`, all inherent to the command:
  - The six submissions `build/benchmark/submissions/merge_rerank_combined3_regroup@poolAB_t1_*.csv` were overwritten.
    The regroup branch's copies are kept in `build/rankers/regroup2/before/submissions/`.
  - The scorer's key cache gained 34 rows (1,339,227 to 1,339,261). Every old row is kept with the same key and
    composition, and no SMILES is duplicated (`md5.json`, `key_cache_checks`, from `rankers/regroup.py
    check-key-cache`; the copy from before is `build/rankers/regroup2/before/key_cache.parquet`).
  - GLACIER's simulation cache and the fragment cache gained no parts; the query embeddings are unchanged
    (`md5.json`, stages `before_skew_combined3_regroup` and `after_skew_combined3_regroup`).

## combined3 (shipped) on both regrouped tables

`compare_combined3_vs_combined3_plain_800.{json,md}` and `compare_combined3_regroup_keep_800_vs_combined3.{json,md}`
(the same GLACIER-clean dev molecules; no tier-2 pairing, since combined3's out-of-fold record is not in this format):

| reading | n | combined3 | C0 | C2 (registered) | combined3 − C0 | C2 − combined3 |
|---|---|---|---|---|---|---|
| class 1, refs ≥ 1 | 485 | 0.9260 | 0.9190 | 0.9174 | +0.0070 [−0.0024, +0.0167] | −0.0086 [−0.0207, +0.0024] |
| class 2, would-be A | 379 | 0.8529 | 0.8602 | 0.8542 | −0.0073 [−0.0178, +0.0023] | +0.0013 [−0.0133, +0.0149] |
| class 2, would-be B (plain table) | 230 | 0.8152 | 0.8148 | 0.7884 | +0.0004 [−0.0133, +0.0134] | −0.0268 [−0.0519, −0.0006] |
| regrouped, counts kept | 220 | 0.3744 | 0.4237 | 0.5270 | −0.0493 [−0.0719, −0.0306] | +0.1526 [+0.1229, +0.1841] |
| regrouped, counts resampled | 220 | 0.3244 | 0.3731 | 0.4678 | −0.0488 [−0.0712, −0.0282] | +0.1434 [+0.1133, +0.1734] |

Expected board delta of C2 − combined3 (`board_mean`, the mean of the two tables): p2B 0 −0.0013 [−0.0060, +0.0036],
0.1 +0.0135 [+0.0079, +0.0194], **0.2 +0.0283 [+0.0206, +0.0368]**, 0.3 +0.0431 [+0.0330, +0.0544]. The regroup
branch's R2 − R0 (R0's trees are combined3's) read +0.0276 at 0.2 on the kept table alone
(`results/rankers/regroup/README.md`).

The resampled reading is lower than the kept one for every model: by 0.050 (combined3), 0.051 (C0), 0.059 (C2), 0.037
(C1) and 0.035 (S5; the runs' records). Part of the regrouped reading came from the answers' documentation.

## Part A under the user's decision: the second final

`rankers/regroup.py decide --candidates combined3_regroup_resample_800 combined3_regroup_keep_800
combined3_regroup_resample_800p combined3_regroup_keep_800p --control combined3_plain_800 --shipped combined3`
(`decision.json` and `.md`). The expected board delta is against the shipped combined3, with the regrouped term the
mean of the two tables (`compare_<C>_vs_combined3.json`, `board_mean`; joint bootstrap 95 % intervals). The conditions
are against C0 (all four candidates eligible):

| candidate | would-be A vs C0 (≥ −0.03) | class 1, refs ≥ 1, vs C0 (≥ −0.03) | tier-2 OOF 20/40/40 vs C0 (≥ −0.01) | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|---|---|---|
| C1 | −0.0227 | −0.0010 | −0.0077 | −0.0058 [−0.0101, −0.0012] | +0.0097 [+0.0042, +0.0155] | +0.0251 [+0.0172, +0.0332] | +0.0406 [+0.0299, +0.0521] |
| C2 | −0.0060 | −0.0016 | −0.0027 | −0.0013 [−0.0060, +0.0036] | +0.0135 [+0.0079, +0.0194] | **+0.0283 [+0.0206, +0.0368]** | +0.0431 [+0.0330, +0.0544] |
| C1p | −0.0227 | −0.0010 | −0.0070 | −0.0058 [−0.0101, −0.0012] | +0.0097 [+0.0042, +0.0155] | +0.0251 [+0.0172, +0.0332] | +0.0406 [+0.0299, +0.0521] |
| C2p | −0.0060 | −0.0016 | −0.0032 | −0.0013 [−0.0060, +0.0036] | +0.0135 [+0.0079, +0.0194] | +0.0283 [+0.0206, +0.0368] | +0.0431 [+0.0330, +0.0544] |

**The winner is C2** (C2p is the same trees, the tie the amendment foresaw), at +0.0283 at p2B 0.2 against C1's
+0.0251, and also ahead at 0.3. It is the model already registered as `merge_rerank_combined3_regroup`, so the
registration and the skew check stand. All three rules (the first read, the second read, the user's) pick the same
model. C2 − combined3 by part: class 1 (refs ≥ 1) −0.0086, would-be A +0.0013, regrouped +0.1526 (counts kept) and
+0.1434 (counts resampled), against the would-be-B plain table's −0.0268, which is not in the board (table above).

## Part G: the class-1 guard

**Tier 2, out of fold** (`rankers/regroup.py guard-choose`; `guard_choose_<label>.{json,md}`). Out-of-fold margins
over the 699 tier-2 molecules: the shipped combined3's from its recipe rerun on today's tables (`combined3_recipe400`:
400 rounds, stacked refit 376, folds 190, 276, 358, 270, 366; `results/rankers/combined3_recipe400/stack.json`), and the
candidate's from C2's run. Variant A read from the saved margins reproduces each run's own tier-2 out-of-fold 20/40/40
(0.4563 and 0.4548), and B(0.7) equals the existing variant B row for row (`B(cutoff) is the existing variant B`).

| B(t) − A, tier 2 out of fold | combined3 (recipe) 20/40/40 | class 1 | lists whose first guess changes | C2 20/40/40 | class 1 | lists changed |
|---|---|---|---|---|---|---|
| t = 0.7 | −0.0137 [−0.0184, −0.0093] | +0.0027 [−0.0073, +0.0139] | 353 | −0.0162 [−0.0212, −0.0113] | +0.0085 [−0.0024, +0.0201] | 391 |
| t = 0.8 | −0.0065 [−0.0101, −0.0029] | +0.0053 [−0.0032, +0.0151] | 228 | −0.0084 [−0.0125, −0.0041] | +0.0109 [+0.0008, +0.0220] | 264 |
| t = 0.9 | −0.0026 [−0.0049, −0.0004] | +0.0020 [−0.0047, +0.0093] | 118 | −0.0030 [−0.0057, −0.0003] | +0.0061 [−0.0019, +0.0143] | 144 |
| t = 0.95 | +0.0001 [−0.0014, +0.0017] | +0.0040 [−0.0011, +0.0098] | 55 | +0.0006 [−0.0011, +0.0024] | +0.0080 [+0.0021, +0.0149] | 71 |
| t = 1.0 | 0 | 0 | 0 (no leader reaches a mean cosine of 1.0) | 0 | 0 | 0 |

**t\* = 0.95 for both** (the highest 20/40/40). C2p's margins, read for information, choose 0.95 too (+0.0010 at the
mix). The lower thresholds keep leaders that the model rightly demotes in class 2 (class 2 under B(0.7): 0.6748 against
0.7104 for combined3), which is where the 20/40/40 loses.

**One read on the dev set** (`rankers/regroup.py guard-read`; `guard_read_combined3.{json,md}` and
`guard_read_combined3_regroup.{json,md}`; the GLACIER-clean dev molecules; B(0.95) − A of the same exported trees):

| reading | n | combined3: A | B(0.95) − A | combined3_regroup: A | B(0.95) − A |
|---|---|---|---|---|---|
| class 1, refs ≥ 1 | 485 | 0.9260 | +0.0007 [−0.0007, +0.0031] | 0.9174 | +0.0000 [−0.0031, +0.0031] |
| class 2, would-be A | 379 | 0.8529 | 0 | 0.8542 | 0 |
| class 2, would-be B (plain table) | 230 | 0.8152 | 0 | 0.7884 | 0 |
| regrouped, counts kept | 220 | 0.3744 | 0 | 0.5270 | 0 |
| regrouped, counts resampled | 220 | 0.3244 | 0 | 0.4678 | 0 |

**Not adopted for either model**: class 1 gains less than +0.005, and its interval includes zero. The other readings
do not move: B(0.95) forces 49 leaders in the dev set's tier-1 rows (every condition), changing the first guess of 19
and 20 lists (`forced_leads_tier1`). Over all dev molecules the class-1 conditions move by +0.0000 to +0.0006, class 2
by 0 (`all_conditions_all_dev_molecules`). The
variants stay A; `predict/merge_params.json` is unchanged for both methods, and no skew check was rerun. The
`leader_threshold` parameter stays available (default `cutoff`).

Why the guard buys little here: the gap behind it (S4 above S5 by 0.018 on class 1 with references,
`results/rankers/review_counts.json`) is S5's. combined3 and the candidate already read 0.926 and 0.917 on class 1 with
references against S5's 0.874 on the same molecules (the runs' records). Of the 49 leaders at 0.95 or above, they
demote 19 and 20, and keeping those first moves class 1 by +0.0007 and +0.0000: these demotions are not, on balance,
the losses the guard was built for.

## Choices made, and deviations

- **12 threads and processes, not 4** (the brief's Part A said 4 threads): the manager raised the cap to 12 during
  Part B (above). C0, C1 and C2 share the thread count, so their comparison is like for like. They are not comparable
  tree for tree with the regroup branch's R0 to R2 (4 threads, the tier-2 tables of before F2, the 400 cap).
- **Tier 1's re-tier map for the override**: the `retier_b` rows' tier-A keys. The 3 tier-B `retier_b` rows are
  ignored by `MergeRanker` anyway, and leaving them out of the map keeps the override on the retiered keys only, as in
  tier 2's tables. Donors exclude every `retier_b` key.
- **Coverage over the dev set only.** The build record reads the answers' positions over the dev molecules (232; 220
  GLACIER-clean), not over the 334 of the table, so the final slice's answers are never read. The table checks
  (molecules, keys, features) cover every row, the slice's molecules included, as the regroup branch's `check-t1` did:
  they compare tables, not readings.
- **C0 has no regrouped rows at all** (the brief's "no retier rows"), unlike the regroup branch's R0, which read the
  regrouped lists out of fold (`--retier-eval`). So no tier-2 regrouped-lists line is paired against C0. Its per-molecule
  out-of-fold rr come from `--save-oof`.
- **The out-of-fold records** (`oof_<label>.parquet`, `oof_margins_<label>.parquet`) are in `build/rankers/regroup2/`,
  not the regroup branch's directory (`--oof-dir`). Their paths in C0 to C2's `stack.json` (`out_of_fold_records`) are
  absolute: `rankers.realistic.rel_path` resolves the `build/` symlink to the main checkout.
- **Registration by copy.** C2's export stays at `predict/rerank_model_combined3_regroup_keep_800.json`, and the
  registered `predict/rerank_model_combined3_regroup.json` is a byte-for-byte copy (`register.json`; 2.5 MB more in
  `code.zip` with its `.xgb.json`). `results/rankers/combined3_regroup/stack.{json,md}` is still R1's record (the stale model now at `_v1`).
  The registered model's record is `results/rankers/combined3_regroup_keep_800/stack.{json,md}`.
- **An incident.** At 22:35 I queued C2 behind C1 with a background shell that waited on C1's log and then on
  `pgrep -f`. The brief forbids `pgrep` wait loops, and the pattern also matched the shell's own command line. I stopped
  it within a minute, before it had started anything; C2 was started by hand after C1 finished.
- **Mid-task requests, all recorded where they apply.**
  - The cap rise to 12.
  - The second read (C1p and C2p), pre-registered after the first read (`aa00eea`).
  - The resample table's metric keys: already computed at build time, now checked (`check-metric-keys`).
  - The user's decision for the second final, written as an amendment (`07c4c5e`). Its first commit lost the
    backquoted command names to the shell (an unquoted heredoc; the shell ran nothing but failed lookups). They were
    restored in `bdf42e2`, before the reads it governs. The one read made before the amendment (C2 against combined3)
    is named there.
- **C1p's and C2p's records say `aa00eea-dirty`**: the end-to-end run's tracked result files, written just before,
  were committed after them; no code differed.
- **The shipped combined3's Part G margins are its recipe's, not its own.** Its trees were fit on the tier-2 tables
  of before F2, so its own out-of-fold margins no longer exist. `combined3_recipe400` reruns the recipe on today's
  tables (stacked refit 376 rounds against the shipped model's 321).
- **Exports.** Five run exports and the registered copy add about 12 MB of `predict/rerank_model*.json` (JSON and
  `.xgb.json`, 0.4 to 1.6 MB each) to what `code.zip` ships. C1p's and C2p's exports are tree-for-tree C1's and C2's;
  they are kept because `compare` reads exported models. Pruning them is a packaging question.
- **Not done.** No Kaggle work. The final slice was not read. `rankers/compare.py` and `rankers/report.py` still read the
  kept regrouped table only, and every reader except the skew check reads variant A.
