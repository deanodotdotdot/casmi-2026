# casmi-diagnostics: the CASMI 2022 set as a cheap reading, the tree grid, glacier2 and the b75 ranker on it

Branch `casmi-diagnostics`, from `main` at 2356374, 4 November 2026. The CASMI 2022 side (the recall diagnostic and
the feature tables that make the set a cheap selection reading) is in `results/benchmark/casmi2022/README.md`, sections
9 and 10. This page holds the readings made through those tables: glacier2, the tree grid on the structure-prior recipe
and, if time allows, the b75 ranker. Every job ran alone under the memory watchdog (`rankers/casmidiag/run.sh`; the
traces `build/rankers/casmidiag/memory_<job>.log`; AGENTS.md "Memory on the laptop"); the peaks are listed at the end.

## glacier2 on CASMI (`glacier2_rule.md`, written before the read; `results/benchmark/casmi2022/glacier2_read.{json,md}`)

`merge_rerank_combined3_regroup_top300_glacier2` (S1 plus the glacier2 columns: negative mode by a proton shift, [M+K]+
direct; `results/rankers/glacier2/README.md`, adopted by its dev rule at +0.0040 [+0.0001, +0.0083] and never read on
test-like data) read once on the 392 new molecules through the feature tables: its score table
(`rankers/score.py --scorer glacier2 --external casmi --glacier-top 100`: 10,030 new simulations in 383.7 s, 38.3 ms
each, 7,029 in its first chunk of 256 molecules and 3,001 in the last 135, the rest of its pairs cached; its manifest
`logs/manifest_glacier2_scores_casmi_top300.json` and its log `logs/glacier2.log`) joined to the table, the model's
order with the one-guess-per-key rule, paired against S1's and poolstruct's served reads over the same molecules.

| group | n | glacier2 | minus S1 (served) | minus poolstruct (served) |
|---|---|---|---|---|
| new | 392 | 0.3435 [0.3089, 0.3818] | **+0.0124 [+0.0024, +0.0234]** | −0.0187 [−0.0346, −0.0033] |
| would-be A | 202 | 0.4658 [0.4160, 0.5159] | +0.0163 [+0.0006, +0.0326] | −0.0009 [−0.0216, +0.0194] |
| would-be B | 182 | 0.2229 [0.1765, 0.2708] | +0.0087 [−0.0042, +0.0239] | −0.0393 [−0.0612, −0.0175] |
| eMolecules | 29 | 0.5517 [0.3988, 0.6989] | | |

What it says: glacier2's negative-mode and potassium columns transfer to test-like data, +0.012 over S1 on the new
molecules with the interval above zero, three times its dev-set reading, carried by would-be A (the isomer ordering of
molecules with negative or potassium spectra). It does not replace the structure prior: against poolstruct it loses
0.019, all of it on would-be B, where the prior's lift of natural-product answers over synthetic tier-B rivals is
what glacier2 lacks. The two are additive in kind (one orders isomers, the other separates tiers), so the recipe with
both columns is the natural next candidate; it was not built here (the rule named one read, and nothing was adopted
or registered by it). The read is logged in `results/benchmark/casmi2022/reads.log`.

## The tree grid on the structure-prior recipe (`grid_rule.md`, written before the run; `compare_grid.{json,md}`; `results/rankers/combined3_regroup_top300_poolstruct_grid/stack.{json,md}`)

`rankers/stack.py --grid` on the structure-prior recipe (frag2, glacier, analogue, poolstruct: 92 features; the
GLACIER-clean tier-2 molecules with the regrouped lists at a weight share of 0.20, an 800-round cap, S4's first 300),
S5's four points compared by 5-fold GroupKFold over tier 2's molecules at the 20/40/40 mix on the plain rows, as
`rankers/stack.py` chooses them; 868 s at 12 threads, peak 19.1 GB.

| max_depth | min_child_weight | tier-2 out-of-fold 20/40/40 | regrouped lists out of fold, class 2 |
|---|---|---|---|
| 3 | 10 | 0.4531 | 0.3426 |
| 3 | 50 | 0.4572 | 0.3443 |
| 4 | 10 (S5's, the recipe's) | 0.4540 | 0.3790 |
| **4** | **50 (chosen)** | **0.4581** | 0.3737 |

The chosen point's refit (404 rounds), `combined3_regroup_top300_poolstruct_grid`, paired against
`combined3_regroup_top300_poolstruct` on the GLACIER-clean dev molecules (`rankers/scope.py compare`, the amended rule):

| reading | grid minus poolstruct |
|---|---|
| class 1, refs >= 1 (n 485) | +0.0066 [+0.0009, +0.0128] |
| class 2, would-be A (n 379) | −0.0052 [−0.0145, +0.0040] |
| class 2, would-be B, plain rows (n 230) | +0.0114 [−0.0043, +0.0279] |
| regrouped, counts kept (n 220) | +0.0032 [−0.0115, +0.0176] |
| regrouped, counts resampled (n 220) | −0.0210 [−0.0335, −0.0094] |
| **expected board delta at p2B 0.2, mean of kept and resampled** | **−0.0020 [−0.0059, +0.0017]** |

**Rule: fails condition 1; not adopted.** The grid's own criterion, tier-2 out of fold on the plain rows, moves by
+0.004, inside the spread of the four points; on the dev set the larger leaves trade a little of the regrouped
reading with the counts resampled (the undocumented-answer case) for class 1, and the board term is flat. The
setting chosen for 29 features holds for 92. Nothing is registered; the export is in `build/rankers/casmidiag/models/`
(md5 `909b2ca97e40bd1f4b65bd19db06c95e`), never `predict/`; by the rule it was not read on CASMI.

## The b75 ranker on CASMI (`b75_rule.md`, written before the read; `results/benchmark/casmi2022/b75_read.{json,md}`, `tables.json` "features_b75")

The CASMI features table rebuilt with `final30B75` (`rankers/casmidiag/tables.py features --checkpoint
build/ranker/checkpoints/final30B75/best.pt --pool-embeddings build/ranker/pool_A_embeddings_final30B75 --tag b75`,
checkpoint md5 `6a39d60a5aa31949563c8cd00734b98f`: the served path with that ranker's scores and order;
`build/rankers/casmidiag/rerank_casmi_top300_b75.parquet`, 109,379 rows, 10,269 candidates fragmented now, 63,854
keys added to the metric-key file), frag2, glacier (G 100; 2,324 new simulations in 67.0 s, 1,642 and 682 in its two
chunks: `logs/manifest_glacier_scores_casmi_top300_b75.json`, `logs/glacier_b75.log`) and analogue scored on it, and the
b75 export (`build/rankers/b75/models/rerank_model_combined3_regroup_top300_b75.json`, S1's trees refit on the b75
tables) read on it against S1's and poolstruct's served reads. This table has no served counterpart, so no
serving-equality check applies to it; the path is the one that reproduced the two served reads exactly on final30's table.

The other ranker reaches more answers: 337 within 300 and 298 within 100 against final30's 332 and 289, 226 within
S4's first 25 against 224.

| group | n | b75 recipe | minus S1 (served) | minus poolstruct (served) |
|---|---|---|---|---|
| new | 392 | 0.3556 [0.3192, 0.3950] | **+0.0245 [+0.0112, +0.0384]** | −0.0066 [−0.0214, +0.0093] |
| would-be A | 202 | 0.4684 [0.4161, 0.5213] | +0.0189 [−0.0035, +0.0400] | +0.0017 [−0.0201, +0.0228] |
| would-be B | 182 | 0.2460 [0.1965, 0.2966] | **+0.0319 [+0.0146, +0.0508]** | −0.0161 [−0.0373, +0.0035] |
| eMolecules | 29 | 0.5786 [0.4161, 0.7342] | | |

What it says: the ranker trained against tier-B negatives transfers to test-like data where the dev set could not
see it: +0.025 over S1 on the new molecules with the interval above zero, +0.032 on would-be B, against the dev
reading of +0.0044 [−0.0017, +0.0105] that left it unadopted. Against poolstruct it is a tie. The two gains come from
different places (b75 reaches and orders tier-B answers; the structure prior separates natural-product answers from
synthetic tier-B rivals) and have not been combined: the structure-prior recipe on the b75 tables is the natural next
candidate, two stacked runs away (the tier tables with the b75 tag exist from branch `ranker-b75`). Nothing adopted,
nothing registered; the read is logged in `results/benchmark/casmi2022/reads.log`.

## What the reads say together

Three things that the dev set read as noise-sized read as gains on the 392 honest molecules: the structure prior
(+0.031), the b75 ranker (+0.025) and glacier2 (+0.012), each with its interval above zero against S1. The dev set's
class-2 answers are documented library natural products among tier-A rivals; CASMI's are undocumented structures
among thousands of tier-B rows, which is the hidden test's situation, and the recall diagnostic says that is where
the pipeline loses: 48 of 182 would-be-B answers below S4's position 300 and 36 more left out of 25 by the trees. The
three gains are of different kinds and none has been stacked with another; the tree grid, by contrast, moved nothing
on either set.

## Memory and time (`logs/pipeline.log` for the seconds, `logs/memory_<job>.log` for the peaks: copies of `build/rankers/casmidiag/`; every job alone under the watchdog at 36 GB, 5 s samples; none killed)

| job | seconds | peak python resident set |
|---|---|---|
| positions table (keep all; 279 s of it keying 539,789 SMILES) | 328 | 17.6 GB |
| features table | 56 | 18.5 GB |
| features table, b75 | 60 | 17.1 GB |
| frag2 / poolstruct / glacier / analogue score tables | 20 / 15 / 21 / 20 | 1.5 / 2.5 / 3.3 / 14.9 GB |
| glacier2 score table (10,030 new simulations, 38.3 ms each) | 403 | 7.5 GB |
| the b75 score tables (frag2 / glacier, 2,324 new simulations / analogue) | 21 / 85 / 20 | 1.5 / 4.0 / 15.0 GB |
| the grid (12 threads) | 868 | 19.1 GB |
| the compare | 187 | 11.5 GB |
| the table reads (controls, glacier2, b75) | 10 / 5 / 10 | 1.6 / not measured / 1.5 GB |

**Review (4 November 2026, `casmi-diagnostics (review)`).** Appended by the branch's reviewer. Checked against the files:
the serving-equality check rerun at 209a2d3 (0 of 392 molecules differing for S1 and poolstruct, the per-molecule
reciprocal ranks identical to `tables_check_*.rr.csv`), the grid's points, choice and compare against `stack.json` and
`compare_grid.json`, the glacier2 and b75 reads against their records, the b75 inputs' md5s (checkpoint, pool
embeddings, table, export) against the files and `results/rankers/b75/README.md`, and every row of the table above
against the watchdog traces and `pipeline.log`. No reading, paired difference or decision changed. What the review
changed in this page, and why:

- **The new-simulation counts.** The glacier2 score table simulated 10,030 new pairs, not 3,001 at 41.9 ms, and the b75
  glacier table 2,324, not 682: each figure was the last of its run's two chunks (`logs/glacier2.log`,
  `logs/glacier_b75.log`); the totals are the manifests' `scorer_timing` (10,030 in 383.7 s; 2,324 in 67.0 s), and the
  glacier2 run's 403 s fits the total, not the last chunk.
- **The memory and time table.** The b75 features table took 60 s (`logs/pipeline.log`, 01:29:26 to 01:30:26), not 46 s;
  the compare's peak is 11.5 GB (`logs/memory_compare.log`, peak python 11.46 GB; the 16.1 GB is a figure of the grid's
  trace); the glacier2 table read finished within one 5 s sample, so its trace holds only the start (0.25 GB) and its
  peak was not measured. The peaks are the watchdog's "peak python", every python process on the machine: glacier2's
  7.5 GB includes another process, its own tree peaking at 3.96 GB.
- **The logs.** `logs/` holds byte-identical copies of the branch's watchdog traces, its `pipeline.log`, the two GLACIER
  jobs' logs and their score-table manifests, so that every figure of this page comes from a committed file.
- **The wording of "What the reads say together"**: the dev set read the three gains as noise-sized, not "flat or
  negative" (the structure prior +0.0089 and glacier2 +0.0040 at p2B 0.2 were adopted by their rules, b75 +0.0044 was
  not; none was negative).
- **Left as it is**: `grid_rule.md` gives the recipe 85 features; it has 92 (29 + frag2 22 + glacier 7 + analogue 12 +
  poolstruct 22, as above and in `stack.json`). The rule was written before the run and is not rewritten; nothing in it
  depends on the count. The three read records keep their commit stamps: `tables_check` ran at `8674a4a-dirty` (the
  reader's label handling, committed 80 s later in `5d6c1f3`; the rerun at 209a2d3 reproduces it exactly) and `b75_read`
  at `67c6147-dirty` (only `tables.json` was modified, by the b75 table build).
