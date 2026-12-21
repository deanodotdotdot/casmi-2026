# Review of the rankers handoff: the measurement side (2 November 2026)

The review of `docs/handoff/rankers_review_handoff.md` found that the re-ranker's training rows teach library membership and
that the benchmark's readings rewarded it. Two branches act on it: `rankers-regroup` fixes training (the regrouped
training table); `rankers-realistic` (this page) fixes measurement: which tier-1 molecules a reading is taken over,
which reading is the headline, a held-out final slice, and a written rule for choosing finals. Every number names the
file it comes from.

## 1. Findings

### 1.1 The training table's class-2 answers are library molecules

The re-ranker trains on tier 2's candidate table (`build/merge/rerank_t2.parquet`), whose class-2 answers are all
would-be A (`results/merge/estimate.json`, `would_be_tier.tier2`). Against their decoys
(`results/rankers/review_counts.json`, `label_shift_class2.t2`, from `rankers/review_counts.py`):

| class-2 rows of the training table | answers (3,196 rows) | decoys (312,306 rows) |
|---|---|---|
| tier B (`tier_b`) | 2.8 % | 57.6 % |
| documentation `pop`, median | 4.04 | 0 |
| organism count `n_taxa` zero | 39.8 % | 83.6 % |

The tier flag, the documentation and the organism links separate answers from decoys in training, so the trees learn
them as proxies for "is a library molecule". The cost shows where the proxy fails: on the same 346 would-be-B tier-1
molecules, moving the answer to tier B (the regrouped table, `build/merge/rerank_t1_retier.parquet`) drops S5's class 2
from 0.7002 to 0.1712 (`results/merge/reranker.json`, `t1.retier`, which counts the 12 molecules without rows in the
regrouped table as 0). Part of the drop is S4's: the regrouped table holds the answer among S4's first 100 for 269 of
the 346 molecules, the plain table for 320, so no re-ranking of the 100 recovers the other 77
(`results/rankers/review_counts.json`, `would_be_B_answer_in_first_100`). On the dev set below: 0.6983 over the 242
would-be-B dev molecules, 0.1870 over the 232 of them in the regrouped table, 188 of which hold the answer in the first
100 (`results/rankers/combined/realistic_full.json`; `review_counts.json`). The fix is the other branch's.

### 1.2 The leakage-clean subsets are mostly would-be-3 molecules, and the all-molecule mix was the headline

Tier 1 is would-be A 1,278, would-be B 346, would-be 3 1,010 (`results/merge/estimate.json`). All 1,010 would-be-3
molecules are in the gnps slice, outside COCONUT and undocumented (answer `pop` 0), and 1,005 have no reference
spectrum (`review_counts.json`, `tier1_composition.all.would_be_3`). The leakage-clean lists keep them all, because
they exclude what MassSpecGym saw, which is the documented chemistry:

| tier-1 subset | molecules | would-be 3 | would-be A | would-be B | no reference spectrum |
|---|---|---|---|---|---|
| all | 2,634 | 1,010 | 1,278 | 346 | 1,190 |
| GLACIER-clean (`build/rankers/glacier/clean_ids.txt`) | 1,875 | 1,010 | 538 | 327 | 1,189 |
| MIST-clean (`build/rankers/mist/clean_ids.txt`) | 1,477 | 1,001 | 253 | 223 | 1,103 |
| MIST-and-GLACIER-clean (`results/rankers/combined/clean_mist_glacier.txt`) | 1,428 | 1,001 | 204 | 223 | 1,103 |

(`review_counts.json`, `tier1_composition`.) On the hidden test the would-be-3 molecules are class 3. Their class-2
reading rewards the tier-A flag the answer carries only because the molecule is a library molecule, so it is not a
test-like class-2 reading. The molecules without a reference spectrum are class 2 in disguise under class 1: their
class-1 reading gives the answer no library evidence (`benchmark/README.md`, "Reading the anchors", already says class 1
is best read over refs >= 1).

`rankers/README.md` already called would-be A+B "the realistic set" for the standard report, but `rankers/stack.py` and
`rankers/compare.py` headlined the all-molecule 20/40/40 mix, and the combined3-versus-combined4 decision used it:
combined3 − combined4 +0.0049 [+0.0014, +0.0087] overall, but at the same mix +0.0054 [−0.0025, +0.0140] on would-be A,
+0.0032 [−0.0045, +0.0106] on would-be B, and −0.0001 [−0.0168, +0.0156] on the regrouped class 2
(`results/rankers/combined/compare.json`).

### 1.3 On class 1 with a reference spectrum, S5 is below S4

Over the dev set's 1,011 molecules with at least one reference spectrum, class 1 reads 0.8793 in S4's order (the table
as built) and 0.8610 in the shipped S5's: S5 − S4 −0.0182 [−0.0288, −0.0082]. Over the 1,135 dev molecules without a
reference it is −0.0002 [−0.0066, +0.0070], and on class 2 S5 gains +0.0977 [+0.0818, +0.1123] on would-be A (894
molecules) and +0.0481 [+0.0263, +0.0715] on would-be B (242) (`results/rankers/review_counts.json`,
`s4_against_s5_dev`, from `rankers/review_counts.py`). The all-molecule class-1 reading, −0.0087 [−0.0147, −0.0021]
over 2,146, halves the loss with the molecules where class 1 carries no library evidence. At the board's shares the
loss is small against the gain (0.19 × −0.0182 against 0.28 × +0.0977), but it is a loss the realistic class-1 reading
now shows.

### 1.4 Tier 1 had become a selection set, and the board was over-read

Every variant was read on tier 1 and the best chosen, with nothing held out to check the choice. On the board, the
public subset is about 125 molecules, one molecule moved from rank 2 to rank 1 is worth +0.004, and differences under
about 0.03 are noise (`docs/handoff/rankers_review_handoff.md`, section 2; `results/kaggle/README.md`, "The readings of 29
October 2026"), yet differences inside that floor were ranked (frag2 0.325 against analogue 0.320; combined3 0.359
against frag2_glacier 0.342; `results/kaggle/submissions.csv`).

## 2. The measurement changes

- **The final slice**, `benchmark/frozen/final_slice_t1.txt`, written by `rankers/final_slice.py` (seed 0): a seeded
  30 % of tier 1's would-be A and B molecules, stratified by (would-be tier, slice). 488 molecules: would-be A gnps 303,
  np 74, tb 7; would-be B gnps 104. md5 `17a8b76f9649527754297aaee448260f`; `rankers/final_slice.py --check`
  recomputes it byte for byte, and `tests/test_rankers_realistic.py` checks it. The would-be-3 molecules all stay in the
  dev set; only 5 of the 1,010 have a reference spectrum (`review_counts.json`, `tier1_composition.all.would_be_3`), so
  they enter the realistic readings through those 5 in class 1 and otherwise only the secondary all-molecule lines. The
  regroup branch excludes these ids from training and tuning.
- **The dev set**: the rest of tier 1, 2,146 molecules (1,010 would-be 3; `realistic_full.json`, `molecules`).
- **The realistic readings** (`rankers/realistic.py`): class 1 over the molecules with at least one reference
  spectrum; class 2 over would-be A and over would-be B; the regrouped would-be-B class 2. Each with its MRR@25 and
  bootstrap interval (`benchmark.merge_rerank.reading`), and for a pair the paired difference
  (`benchmark.merge_rerank.paired`, 1,000 resamples) with the interval's width, so each record shows what its sets can
  resolve.
- **The expected board delta** of a pair: 0.19 × d(class 1, refs >= 1) + 0.28 × d(class 2, would-be A) + p2B ×
  d(regrouped), class 3 at 0, for p2B 0, 0.1, 0.2 and 0.3. The shares are the probes' reading
  (`results/kaggle/README.md`, "The readings of 29 October 2026": p1 about 0.19, p2A 0.26 to 0.30, p2B 0 to about
  0.3). Its interval is a joint bootstrap over molecules (each resample draws molecules from the union of the three
  sets and takes each set's mean over its drawn members).
- **The readers.** `rankers/stack.py` (the readings side only: `readings()`, `markdown()`, `--final`, and
  `--importances`, which permutes over the dev set's rows),
  `rankers/compare.py` and `rankers/report.py` read every tier-1 set over the dev set by default. Their pages lead with
  the realistic readings and the expected-board table; the all-molecule 20/40/40 mix stays as a secondary line labelled
  "includes would-be 3; not a test-like class-2 reading". The JSON keeps the keys of before (`tier1`, `tier1_paired`,
  `groups`, `regrouped_would_be_B_class2`, the report's `sets`) and adds `realistic`, `set`, `final_slice`,
  `molecules_read`. Old records render as before apart from the mix's label.
  `compare.py` gained `--name` (the output stem) so a re-read does not overwrite an earlier record.
- **The final records and the log.** `--final` writes the final slice's readings to `<stem>_final.json` and `.md`
  beside the dev record, which never holds them (`compare_final`, `stack_final`, `report[_<label>]_final`). Once every
  file of the run exists it appends one line to `results/rankers/final_reads.log`: UTC time, git commit, what was read
  (the slice file with its md5 and the command as run) and the files written (`rankers.realistic.log_final_read`, which
  refuses a missing file). `report.py --skip-retier --final` is an error.
- **Not covered.** The end-to-end runs (`benchmark/baselines.py`), the skew check (`rankers/skew.py`) and the merge
  reports (`benchmark/merge_rerank.py`, `benchmark/merge_build_report.py`) still read all of tier 1, the final slice
  included. They are consistency checks and records, not the rankers' selection readings; their per-molecule files
  (`results/benchmark/*.per_molecule.csv`) must not be read on the slice's molecules.

## 3. The finals rule

**Finals are chosen on the dev set's realistic groups and the regrouped reading. The final slice is read once per
candidate final and the read logged. The public board is a sanity check, never the selector: differences under 0.03
on the board are not ranked.**

In practice: a decision rule is written before the runs, the candidates are compared with `rankers/compare.py` (or
`stack.py`) on the dev set, and only the chosen candidate finals are read with `--final`, once each. The slice's
reading is recorded beside the dev reading; a final is not swapped for another on the strength of the slice alone,
which would make the slice a selection set again.

Two limits. The slice is held out from 2 November only: every earlier tier-1 reading included its molecules, among them
the reading that chose combined3 over combined4 (`results/rankers/combined/compare.md`) and the emulation of section 5,
so a slice reading of a variant chosen before then is not a held-out check of that choice. And two reads have been
logged: a code check of `stack.py`'s `--final` path printed combined3 against S5 on the GLACIER-clean slice (the first
entry of `results/rankers/final_reads.log`; its output is a scratch file, not committed), and an early version of
`benchmark/hygiene.py f1-dedup` read aggregates over all of tier 1, the slice included, before it was replaced by the
dev-set version (the second entry; `results/benchmark/hygiene/README.md`).

## 4. The re-decision of combined3 against combined4

`results/rankers/combined/compare_realistic.md` holds the rule (committed in `e202ee4`, before the run) and the three
re-reads. combined4 − combined3 over the MIST-and-GLACIER-clean dev molecules: class 2 would-be B −0.0054 [−0.0260,
+0.0139] (154 molecules), regrouped −0.0057 [−0.0228, +0.0130] (145), would-be A −0.0088 [−0.0269, +0.0089] (151),
class 1 −0.0066 [−0.0170, +0.0026] (234). The rule's conditions fail; **combined3 stays**, but no realistic group
separates the two: the clean realistic dev sets resolve about ±0.02 on class 2, so the reading is "no evidence that
combined4 is better", not that combined3 is better. The two re-reads without a decision (frag2, analogue and S5 on the
full dev set; frag2_glacier, combined3 and S5 on the GLACIER-clean dev molecules) are on the same page.

## 5. Why training changes too: the emulation

From an uncommitted emulation, to be replaced by the regroup branch's records (`regroup_train.json` and
`regroup_train_scorers.json` in the review's scratch directory). It works in feature space: for a share of tier-2
molecules the class-2 answer row is moved to tier B the way `benchmark/rerank_features.py`'s retier does (tier flags,
score × 0.6, the window z recovered, the 5 ppm rule, S4's positions recomputed) with its documentation and taxa drawn
from a tier-B decoy of the same molecule, or kept in tier A with its documentation drawn from a tier-A decoy
("documentation resampled"). S5's procedure is then run on the augmented table and read on all of tier 1 (no final
slice; class 1 over all molecules, not refs >= 1) and on the real regrouped table.

S5's 29 features, 25 % of the tier-2 class-2 answers retiered plus 25 % with documentation resampled, against S5
shipped:

| reading | difference |
|---|---|
| regrouped class 2 | +0.110 [+0.090, +0.130] |
| class 2, would-be A | −0.035 |
| class 1 | +0.011 |

S5's features with frag2 and analogue appended (63 features), 15 % retiered, against the same features trained plain:

| reading | difference |
|---|---|
| regrouped class 2 | +0.156 [+0.127, +0.181] |
| class 2, would-be A | −0.007 |
| class 2, would-be B | −0.028 |
| class 1 | −0.006 |

The expected board delta of the 63-feature models against S5 (p1 0.19, p2A 0.28):

| model | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| plain | +0.019 | +0.032 | +0.044 | +0.057 |
| retiered 15 % | +0.016 | +0.044 | +0.073 | +0.101 |

The retiered model gives up a little where the answer is in tier A (−0.003 at p2B 0) and gains wherever the test holds
tier-B answers. That trade is the other branch's to measure on its committed records, on the dev set, under this
page's rule.

## 6. Class 2 without hidden-library membership (benchmark hygiene, F3)

The external review of 2 November showed combined3 reading about 0.84 on the would-be-B molecules with their answer kept
in tier A and 0.36 with the regrouped table, and asked for a class-2 evaluation without hidden-library membership. That
evaluation is what the realistic readings already compute (`rankers/realistic.py`, read on 2 November for the
benchmark-hygiene branch; `results/benchmark/hygiene/f3_class2_sets.json`, from `benchmark/hygiene.py f3`):

- **Would-be A** is defined without the library flag: the answer's pool row is in COCONUT or carries a link flag other
  than the two membership flags `in_coconut` and `in_library` (`benchmark.merge_features_ab.would_be_of`,
  `scripts/merge_estimate.py`; the twelve link flags are `results/merge/estimate.json`, `would_be_tier.link_flags`).
  Would-be B carries only the library flag and has a PubChem CID; would-be 3 has neither. Tier 1: A 1,278, B 346, 3
  1,010, the same counts in `estimate.json` and in the `would_be` column every reader uses; tier 2 is all would-be A.
- **The headline's class-2 sets**: would-be A on the plain rows (its answer is tier A through its own links), the
  regrouped table for would-be B (`build/merge/rerank_t1_retier.parquet`: the answers moved to tier B through
  `MergeRanker(retier=...)`), and no class-2 set for would-be 3 (`realistic()` selects only the would-be-A and -B
  masks). **The expected board delta uses exactly those two** (`board_reading`: class 1 refs >= 1, would-be A, the
  regrouped would-be B).
- **One line still carries library membership**: the headline table also prints "class2, would-be B" on the plain
  rows, the answer kept in tier A. It is never part of the board; it is the reviewer's 0.84. Read it as a reference
  for what membership is worth, not as a class-2 reading. combined3 on the GLACIER-clean dev molecules: would-be A
  0.8529 (379), plain would-be B 0.8152 (230), regrouped 0.3743 (220) (`results/rankers/combined/realistic_glacier.json`);
  over all of tier 1 before the dev set, 0.8086 (327) and 0.3615 (315) (`results/rankers/combined3/stack.json`). S5 on
  the dev set: would-be A 0.8403 (894), plain would-be B 0.6983 (242), regrouped 0.1870 (232), the numbers of
  `results/rankers/combined/realistic_full.json`, recomputed.
- **A small bias in the regrouped line**: it is read over the would-be-B molecules that have rows in the regrouped
  table (232 of the 242 on the dev set). The other 10 have no accepted row in the plain table's class-2 first 100
  either, so they score 0 in every order; counted as 0, S5's regrouped reading is 0.1793 instead of 0.1870. A paired
  difference only shrinks by 232/242. The regrouped table also keeps the answers' documentation counts
  (`results/rankers/regroup/README.md`, "What the path showed").

No new table was built: the class-2 reading without hidden-library membership is the pair (would-be A, regrouped
would-be B) that the board already combines.

## 7. What the benchmark-hygiene branch changed for these readings

`results/benchmark/hygiene/README.md` has the findings, the counts and the md5s; in short, for anyone reading the
records of this page:

- **Tier 2's tables were rebuilt** under the twin rule (F2: 220 copies of tier-2 query spectra, in 166 molecules, are
  hidden from the library under every condition). Every tier-2 out-of-fold number in the records written before 2
  November 2026 (`results/rankers/*/stack.json`, the regroup branch's R0 to R4) predates the rebuild; on the frag2 stack
  the base moves from 0.4608 to 0.4600 and the stack from 0.4674 to 0.4659. Tier 1's tables are untouched.
- **frag2's tier-2 out-of-fold rows** read per-fold loss tables (F5, `rankers/folds.py`); it changed the frag2 stack's
  reading by at most 0.0004 per condition.
- **One guess per metric key** in every re-ranked list (F1 c, `predict.merge.dedup_by_metric_key`), mirrored in every
  table reading of a model's order (`benchmark.merge_rerank.order_key`); S4's order is read as listed. Readings of a
  model after 2 November keep one row per metric key and differ from earlier records of the same model by that rule.
- **Class 3 hides the answers' pool aliases** (F1 a: 187 tier-1 and 257 tier-2 molecules have some; S5's class 3 now
  reads 0.000 on both tiers, against 63 and 89 hits within 25, every one an alias), and `ranker/negatives.py` never
  draws them (F1 b).
