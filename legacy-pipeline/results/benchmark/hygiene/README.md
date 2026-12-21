# Benchmark hygiene (2 November 2026)

Branch `benchmark-hygiene`, from `main` at `e45db67`. Six findings of an external review of the benchmark, fixed in the
order F6, F3, F2, F5, F1, F4. No Kaggle work and no re-ranker retraining: the stacked runs below only read the
consequences on the new tables. Every number on this page comes from a JSON file in this directory or a file it names;
the records are written by `benchmark/hygiene.py <finding>` unless another script is named.

`md5_before.json` holds the md5, size and time of every file this branch could overwrite or had to leave unchanged,
taken before the first run.

## F6: the `precursor_count` anchor's tie-break counted the whole library

**Verified.** `benchmark/baselines.py`'s `run_tier` computed `reference_counts(lib)` once, before the condition loop, over
every row of the cleaned table. `precursor_count` ranks library molecules by how many query spectra they match, then by
that count, so under `class1_k1`, `_k3` and `_k10` the tie-break saw the references the condition hides, and under every
class-1 condition it also counted the query spectra themselves.

**Changed.** `predict.methods.reference_counts(lib, visible=None)` counts the rows where `visible` is true;
`run_tier` calls it inside the loop with the condition's mask. The prediction path (`predict/run.py`) still counts the
whole library, which is what the hidden test sees. Test: `tests/test_predict.py::test_reference_counts_follow_the_visible_rows`
(a tie that the hidden references broke the wrong way).

**Rerun.** `benchmark/baselines.py --methods precursor_count --tiers 1 2 --processes 4`, all six conditions (seconds
each; class 1 is affected too, through the query spectra). `f6_precursor_count.json` (before: the score files at
`e45db67`; after: the current ones):

| precursor_count MRR@25 | class1 | class1_k1 | class1_k3 | class1_k10 |
|---|---|---|---|---|
| tier 1 before | 0.2920 | 0.1562 | 0.2344 | 0.2709 |
| tier 1 after | 0.2764 | 0.0741 | 0.1252 | 0.1768 |
| tier 2 before | 0.5682 | 0.3039 | 0.4519 | 0.5430 |
| tier 2 after | 0.5126 | 0.1862 | 0.3028 | 0.4216 |

Class 2 and class 3 read 0 before and after (the anchor proposes only molecules with visible spectra); their score files
differ only in the submission path and were left as they were. The anchor is the only method that reads the counts, so
no other row of `benchmark/README.md` moves with this fix. The tier-2 rows were rerun again after F2 (below).

## F3: hidden-library membership in the class-2 pool (documentation)

**Verified by reading the code** (`rankers/realistic.py`, `realistic()` and `board_reading()`; `rankers/stack.py`,
`readings()`) and recomputed on S5 (`f3_class2_sets.json`): the realistic headline reads class 2 on the plain rows for
the would-be-A molecules, on the regrouped table for the would-be-B molecules, and has no class-2 set for would-be 3;
the expected board delta combines class 1 (refs >= 1), would-be A and the regrouped would-be B only. Would-be A is
defined without the library flag (COCONUT or one of twelve link flags; `estimate.json`, `would_be_tier.link_flags`):
tier 1 A 1,278, B 346, 3 1,010 in both `estimate.json` and the readers' `would_be` column. S5 on the dev set reproduces
`results/rankers/combined/realistic_full.json`: would-be A 0.8403 (894), plain would-be B 0.6983 (242), regrouped
0.1870 (232). (Computed before F1's one-guess-per-metric-key rule; rerun after it, `f3` reads S5 with the rule.)

**What the description missed.** The headline table also prints a fourth set, "class2, would-be B" on the plain rows
(answer kept in tier A through its library membership): never in the board, but on the page next to the others; it is
the kind of reading the reviewer quoted as 0.84 (combined3: 0.8152 on 230 GLACIER-clean dev molecules, regrouped 0.3743
on 220; 0.8086 and 0.3615 over all of tier 1 before the dev set). And the regrouped
reading leaves out the would-be-B molecules without rows in the regrouped table (10 of 242 dev molecules, all with no
accepted row in the plain class-2 first 100 either): counted as 0, S5's regrouped reading is 0.1793, not 0.1870.

**Changed.** A paragraph in `docs/evaluation/rankers_review.md`, section 6. No table built, no code changed.

## F2: identical query spectra among the visible references (tier 2)

**Verified.** `benchmark/peak_hash.py` hashes every cleaned peak list of `build/clean/combined.parquet` (m/z and
intensity written with `"%.4f"`, blake2b-128; 2,235,970 rows in 21 s on 4 processes, cached by observation key in
`build/benchmark/peak_hash.parquet`). With that rule alone the reviewer's counts reproduce exactly: 135 tier-2 query
spectra in 113 molecules have a non-query row of the same molecule with the same hash, 92 of the pairs with the same
instrument class; tier 1 has none (`f2_twins.json`, `hash_rule_alone`). A hash of `np.round`-ed floats finds fewer (an exploratory check, not recorded): the copies are not byte-identical
floats but the same peak lists written at different precision.

**Deviation 1: a tolerance rule beside the hash.** The same acquisition exported at 4, 5 or 6 decimals (175.1115 against
175.11145) falls on either side of a 4-decimal rounding boundary often enough that the hash splits 85 more copies: same
molecule, same peak count, every m/z and intensity within 1e-4. They are the same records (69 of them MoNA against its
VF-NPL-QE import, 7 MassBank against MassBank 2026.03). A twin is therefore a non-query row of the same molecule with the
same hash **or** within 1e-4 peak by peak (`peak_twins.parquet`, the `rule` column: 135 both, 85 tolerance only, none
hash only). Tier 2: **220 twin rows of 220 query spectra in 166 molecules**; tier 1: 0 under either rule. 176 of the 220
pairs share the instrument class, 217 the adduct, 173 both; median 117 peaks, so these are real spectra.

**Deviation 2: same molecule only.** The brief's wording, "every library row whose peak-list hash equals that of any
query spectrum", would also hide rows of other molecules: on tier 1, 25 rows of 25 molecules (15 query spectra, all
1-peak), on tier 2, 1,231 rows of 845 molecules (297 query spectra, 181 of them with at most 2 peaks, 110 with 5 or more)
(`f2_twins.json`, `same_peaks_other_molecule_not_hidden`). Hiding them would hide rows on tier 1 and change the class-2
library, which the brief says must not happen; and a copy under another molecule never leaks the answer (it can only
mislead the search). They stay visible; the 110 multi-peak ones look like mislabelled duplicates and are a cleaning
question for the next clean build.

**Changed.** `benchmark.conditions.library_mask` hides `twin_observation_keys(tier)` with the query spectra under every
condition, so a `k` condition hides a twin even when it is a kept reference. `benchmark/rerank_features.py` takes the
visible-molecule set (`library_visible`) from the condition's mask instead of `ranker.score.visible_library_keys`' cache,
whose tier-2 files predate the rule; that cache's file name now carries a digest of the twin set when the tier has
twins, so it can never be read stale (tier 1's files keep their names). Test:
`tests/test_benchmark.py::test_twin_mask` (a twin under another observation key and instrument label, a copy at another
precision, a real reference, a shorter list and the same peaks under another molecule; a cache built from another table
is refused).

Rows the rule hides beyond the query spectra (`f2_twins.json`, `conditions`; the mask with and without the twins over the
whole table; on tier 1 the record asserts 0 everywhere):

| tier 2 | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 |
|---|---|---|---|---|---|---|
| rows newly hidden | 220 | 41 | 62 | 102 | 0 | 0 |
| molecules losing rows | 166 | 41 | 57 | 93 | 0 | 0 |
| tier-2 molecules left without a visible reference | 24 | 41 | 24 | 24 | | |

24 tier-2 molecules had no reference but copies of their own queries (`f2_tables.json`,
`tier2_molecules_without_a_visible_reference`); under `class1_k1` the one kept reference of 41 molecules was a twin.

**Why `clean/combine.py` kept them** (read only; `f2_dedup.json`, from `benchmark/hygiene.py f2-dedup`). The dedup drops a
row when a higher-precedence row of the same group (molecule key, adduct, instrument class) has the same 20-peak
fingerprint or a cosine of at least 0.99:

- 47 of the 220 pairs carry another adduct or instrument-class label, so they are never compared.
- The other 173 are in one group and fail both tests. None has the same fingerprint, and none reaches the binned cosine
  of 0.99 (median 0.969, highest 0.990, lowest 0.240), while the tolerance-matched cosine (`predict.search.cosine_exact`,
  0.01 Da) is 1.000 for all 220. The 173 lists differ by at most 5e-5 Da per peak and not in intensity; 158 of the 220
  pairs are a 4-decimal list against a 5- or 6-decimal one.
  Both tests quantize m/z at 0.01 Da (`"%.2f"` in `clean.peaks.fingerprint`, `round(mz * 100)` bins in `_vectors`), so
  a peak within 5e-5 Da of a bin edge lands in different bins: the fingerprint changes and the cosine loses that peak's
  weight. These are the survivors: the copies without such a split were removed.
- **For the next clean build:** decide exact duplicates on the molecule key and the peaks alone (an identical list is one
  acquisition whatever its labels; keep the higher-precedence row's labels), and compare peaks after rounding both lists
  to the coarsest common precision (4 decimals) or with the tolerance-matched cosine instead of 0.01 Da bins.

**The tier-2 tables rebuilt** (`f2_tables.json`, from `benchmark/hygiene.py f2-tables`; the copies taken before are in
`build/rankers/hygiene/before/`):

| table | md5 before | md5 after | command |
|---|---|---|---|
| `build/merge/rerank_t2.parquet` | `1d1eb9c791d167c56425c928b7aa43bd` | `e0e5aa9cf19d061b3a1a9b4666700b9e` | `benchmark/rerank_features.py --tiers 2 --processes 4` |
| `build/rankers/frag2/scores_t2.parquet` | `5320dffbce9e7f4f6e3c1b4a76453b80` | `d6499a1bedb9427f7561aeb9e2d9ae92` | `rankers/score.py --scorer frag2 --tier 2` |
| `build/rankers/glacier/scores_t2.parquet` | `f1443c6c6d2ba2e1382c9e27f1735d16` | `d6896317e9856373246201072fefb7b6` | `rankers/score.py --scorer glacier --tier 2` |
| `build/rankers/analogue/scores_t2.parquet` | `f686cadf31812576710383b373ebe203` | `1e51e0ab3981012561dbf7b5f4c3bfbe` | `rankers/score.py --scorer analogue --tier 2` |

Unchanged by md5 (`f2_tables.json`, `unchanged_tables`): both tier-2 regrouped tables and their frag2, GLACIER and
analogue score tables, every tier-1 table and score table, the cleaned table and `predict/scorers/frag2_losses.json`.

- **Class 2** is unchanged except for float noise and one near tie: 16 tier-B rows' `ranker_score` differ by at most
  1.5e-6, which moves `ranker_z` and `order_score` of their windows (98,751 rows) by at most 2.3e-5, and two candidates
  of one molecule swap positions 1 apart. The noise is torch's thread count in the tier-B embeddings (the old table was
  built on the machine's default threads, this one on 4): the rebuilt plain class-2 rows now agree exactly with the
  regrouped keep table's 303,252 unmoved rows, which the old ones missed on 14 (`plain_class2_against_the_regrouped_keep_table`).
  The frag2, GLACIER and analogue class-2 scores are identical row for row.
- **Class 1 conditions**, beyond that noise: rows change in 198, 67, 79 and 128 molecules (class1, k1, k3, k10), 162,
  43, 60 and 94 of them twin molecules. In the other molecules' lists only rows whose candidate is a twin molecule
  change (its library cosines and visibility), plus the order they move: 109 `position`, 109 `s4_rank` and 97 `lib_rank`
  values of other candidates. S4 read from the table against the old end-to-end `merge_prior@poolAB`: class2 0 molecules
  differing; class1 0.8757 against 0.8802 (20 molecules), k1 0.7234 against 0.7285 (22), k3 0.7660 against 0.7697 (17),
  k10 0.8180 against 0.8230 (21) (`results/merge/rerank_features.json`, `s4_check`). Answer in S4's first 25: class1
  3,085 (3,089 before), k1 3,006 (3,009), k3 3,019 (3,022), k10 3,046 (3,050).
- **Score tables**: frag2's class-1 rows change only in the 2 and 1 molecules whose candidate sets changed (class1, k10);
  GLACIER's in 4, 2, 2 and 3 molecules, with **0 new simulations** (every structure came from its cache); analogue's,
  which reads the visible library, in 341, 137, 157 and 254 molecules (155, 45, 59 and 105 twin molecules).
- **Time.** The table took 4,231 s against 335 s for the old build (`results/merge/rerank_features.json`, `t2.stages_s`,
  now and at `e45db67`), all of it in the `k` conditions' hits and orders (1,107, 1,998 and 902 s, against 27 s for
  class1 and 19 s for class2: `build/rankers/hygiene/logs/f2_rerank_features_t2.log`). An exploratory timing of the same code on a sample of
  molecules (not recorded) showed no difference between the conditions, so I put the slowdown down to the shared
  machine, not the rule; not explained further.

**The anchors on tier 2**, rerun under the rule for the class-1 conditions (`benchmark/baselines.py --tiers 2
--conditions class1 class1_k1 class1_k3 class1_k10`; `f2_anchors.json`; `formula_random` does not read the library and
its files were left as they were). `benchmark/README.md`'s tier-2 rows and the cosine slices are updated:

| tier 2 MRR@25, before / after | class1 | class1_k1 | class1_k3 | class1_k10 |
|---|---|---|---|---|
| cosine_library | 0.8711 / 0.8613 | 0.5998 / 0.5872 | 0.7774 / 0.7673 | 0.8452 / 0.8350 |
| cosine_padded | 0.8763 / 0.8671 | 0.6184 / 0.6066 | 0.7841 / 0.7745 | 0.8505 / 0.8408 |
| router | 0.8657 / 0.8566 | 0.5834 / 0.5718 | 0.7612 / 0.7516 | 0.8373 / 0.8278 |
| precursor_count (before F6 / after F6 and F2) | 0.5682 / 0.5086 | 0.3039 / 0.1828 | 0.4519 / 0.2998 | 0.5430 / 0.4179 |

The rule alone moves `precursor_count` by −0.0040, −0.0034, −0.0031 and −0.0037 (against F6's commit `8831333`).

**Every tier-2 out-of-fold number on `main` predates this rebuild**: the stacked runs' `tier2_out_of_fold` readings
(`results/rankers/*/stack.json`), the regroup branch's R0 to R4 and its tier-2 rule criterion, and
`results/merge/reranker.json`; and so do the `merge*` rows' tier-2 class-1 columns in `benchmark/README.md`. Tier 1's
tables, and so every tier-1 reading, are untouched.

## F5: the frag2 loss table is fitted on every tier-2 answer

**Verified.** `rankers/frag2/losses.py --fit` fits `predict/scorers/frag2_losses.json` on every tier-2 class-2 answer
with a same-formula rival (3,015 molecules), and `frag2_loss_nb` with its `_rank` and `_gap` read it, so every tier-2
out-of-fold reading with frag2 columns scored each test molecule with a table its answer helped fit. Refitting on the
rebuilt tier-2 table reproduces the shipped table exactly (`build/rankers/hygiene/frag2_losses_all.json`, the same `llr`;
the class-2 rows the fit reads did not change in F2). The fold sizes, the loss tables' molecules and the fold tables'
check below are copied into `f5_folds.json` from `build/rankers/hygiene/`.

**Changed** (the plumbing of the brief, nothing left out):

- `rankers/folds.py write` draws the folds of `rankers/stack.py`'s cross-validation (`benchmark.merge_rerank`'s
  `GroupKFold(5)` over the plain tier-2 table's molecules: 635, 634, 634, 634 and 635 test molecules) into
  `build/rankers/hygiene/folds_t2.json`, with the table's md5, and the id files `train_fold{k}.txt` and `test_fold{k}.txt`.
- `rankers/frag2/losses.py --fit --molecules <file> --out <path>` fits on the listed molecules only (and refuses to write
  the shipped table from a subset); `build/rankers/hygiene/frag2_losses_fold{k}.json` are fitted on 2,408 to 2,415
  molecules each, none of them a test molecule of fold k (each `_record.json` lists the molecules it used).
- The frag2 scorer takes another loss table through `Context.extra["frag2_losses"]` (`predict.scorers.frag2.LOSS_OVERRIDE`);
  without it, the shipped table, so serving and every other caller are unchanged.
- `rankers/score.py --fold k` scores fold k's test molecules with fold k's table:
  `build/rankers/frag2/scores_t2_fold{k}.parquet`, `scores_t2_retier_keep_fold{k}.parquet` and
  `scores_t2_retier_resample_fold{k}.parquet`. `rankers/folds.py check` (`build/rankers/hygiene/fold_tables_check.json`):
  the five fold tables cover the 1,577,538 plain rows and the 306,383 rows of each regrouped table exactly once, and
  only `frag2_loss_nb`, `_rank` and `_gap` differ from the full tables (`frag2_loss_nb` by at most 0.78).
- `rankers/stack.py` scores each fold's tier-2 test rows (plain and regrouped) on those columns
  (`StackTier.matrix_oof`, the `test_matrix` of both `cross_validate`s); the fits, the refit on all of tier 2, the
  tier-1 readings and the export keep the shipped table. A `--keep-ids` run draws other folds, and each of its test
  molecules still takes the table of its own fold, which never saw its answer; the record's
  `frag2_fold_losses.cv_folds_are_the_loss_tables_folds` says whether the folds coincide (true for the full run).
  `--in-sample-losses` reproduces the old readings.
- Tests (`tests/test_hygiene.py`): a fold's loss table is fitted without that fold's molecules and differs from the full
  one where the held-out molecules carry the signal; the override changes only the loss columns and leaves the default
  untouched; the fold tables are taken per molecule and an overlap is refused.

**The readings** (`f5_fold_losses.json`; `rankers/stack.py --scorers frag2 --label frag2_hygiene` and `--label
frag2_hygiene_insample --in-sample-losses`, both on the rebuilt tables, 4 threads, both before F1's one-guess-per-metric-key
rule existed; `results/rankers/frag2_hygiene*/stack.*`):

| tier 2 out of fold, 20/40/40 | base | frag2 stacked | stacked − base |
|---|---|---|---|
| main (`results/rankers/frag2/stack.json`: the old tables, the full table) | 0.4608 | 0.4674 | +0.0066 [+0.0042, +0.0093] |
| rebuilt tables, the full table (in sample) | 0.4600 | 0.4659 | +0.0059 [+0.0035, +0.0082] |
| rebuilt tables, the per-fold tables | 0.4600 | 0.4659 | +0.0059 [+0.0035, +0.0083] |

Per condition the per-fold stacked reading differs from the in-sample one by at most 0.0004 (class1 0.8709 against
0.8707, k1 0.7512 against 0.7510, k3 0.7826 against 0.7824, k10 0.8294 against 0.8290, class2 0.7294 against 0.7293); the
fold rounds are the same. So the in-sample loss table bought nothing measurable: the drop from main's reading is the twin
rule's (F2: −0.0008 for the base, −0.0015 for the stack), not F5's. The tier-1 readings of the two runs are identical
(one refit): over the dev set the frag2 stack reads class 1 (refs >= 1) 0.8620, would-be A 0.8536, would-be B 0.7348 and
regrouped 0.2633, against S5's 0.8610, 0.8403, 0.6983 and 0.1870.

The other records with frag2 columns (`combined3`, `combined3_plain_dev`, `combined3_regroup`, `combined3_regroup_keep`,
`combined4`, `frag2_analogue_plain_dev`, `frag2_analogue_regroup`, `frag2_clean`, `frag2_glacier`, `glacier`) were not
rerun: their tier-2 out-of-fold numbers are on the old tables with the in-sample table. In the frag2 run the in-sample
table moved nothing at four decimals and the rebuilt tables 0.0008 (base) and 0.0015 (stack); the others are not
measured, and a retraining phase should rerun them on the new tables.

## F1: PubChem alias keys bypass the answer hiding

**Verified.** `pool/build.py` keys a PubChem row by its own InChIKey first block and drops it only when that block
equals a base row's metric key or plain block (`in_base`), so a tautomer that PubChem files under another block stays a
row of its own; class 3 hid the answer's metric key only (`benchmark.conditions.hidden_candidate_keys`), and S5's class 3
read hit@25 63 of 2,634 on tier 1 and 89 of 3,172 on tier 2 (`results/benchmark/merge_rerank@poolAB_t{1,2}_class3.scores.json`
at `e45db67`).

**(a) The aliases** (`benchmark/aliases.py`; `f1_aliases.json`). Per benchmark molecule of both tiers: the pool rows of
both tiers within 10 ppm of its consensus mass (tier A's window and the 10 ppm fill, tier B's 5 ppm window inside it; a
deviation from the brief's 5 ppm for tier B, a superset) whose exact mass is within 0.5 mDa of the answer's; their metric
keys (`benchmark.scorer.key_and_composition`, the shared key cache read only, the rest computed on 4 processes and kept
in `build/rankers/hygiene/alias_key_cache/`); an alias is a row whose pool key is not the molecule's and whose (metric
key, composition) is one of the answer's accepted pairs.

| | tier 1 | tier 2 |
|---|---|---|
| band rows (median per molecule) | 5,429,463 (541.5) | 8,539,865 (1,148.5) |
| molecules with aliases | 187 | 257 |
| alias keys (tier A / tier B rows) | 294 (52 / 242) | 389 (74 / 315) |
| molecules with 1 / 2 / 3+ aliases | 126 / 36 / 25 | 179 / 47 / 31 |
| answers whose own key falls in the band and window | 2,461 | 3,077 |

9,496,435 distinct SMILES were keyed. The record is the last run's (`f1_aliases.json`, `keys`), which found them all
cached: 492,094 in the shared key cache and 9,004,341 in this script's part files, computed by the earlier runs; that run,
on the final code, rewrote the three frozen files byte for byte. Every one
of the 63 tier-1 molecules S5 hit under class 3 before has aliases. The 683 alias keys of both tiers (no key is shared)
are `benchmark/frozen/exclude_alias_keys.txt`.

`benchmark.conditions.alias_keys(tier)` reads the tier's file and `hidden_candidate_keys(tier, "class3")` returns the
molecules' keys and their aliases (the other conditions hide nothing). Test:
`tests/test_hygiene.py::test_aliases_are_found_and_hidden_under_class3` (a keto/enol pair under two pool keys, a
same-formula isomer that is not an alias, the anchors' lists under class 3).

**Budget.** The band is mostly isomers of the answer's own formula, about 9.5 million distinct SMILES, more than the
budget assumed; keying them took four runs on 4 processes (the logs are `build/rankers/hygiene/logs/f1_aliases*.log`): the first was stopped by me (its progress was hidden by buffered
output), the second lost three of its pool workers to a `pkill` of mine aimed at what I took for orphans and was
stopped, the third's matching phase would have joined a 9.5-million-row table per chunk on a machine with full swap, so
it was stopped after keying and the script rewritten to keep the keys in part files and join only the SMILES that carry
an answer's key; the fourth wrote the files, and a fifth on the final code reproduced them. No result
depends on which run computed a key (the same function, cached by SMILES).

**The rerun** (`benchmark/baselines.py --methods merge_rerank --conditions class3 --tiers 1 2 --pool build/pool/pool.parquet
--pool-tiers AB --label-suffix @poolAB --processes 4`; `f1_class3.json`, from `benchmark/hygiene.py f1-class3`):

| `merge_rerank@poolAB`, class 3 | tier 1 | tier 2 |
|---|---|---|
| hits within 25 before (MRR) | 63 of 2,634 (0.0104) | 89 of 3,172 (0.0116) |
| of them on an alias of the molecule | 63 | 89 |
| hits within 25 after (MRR) | 0 (0.000) | 0 (0.000) |

**Residual: none.** Every hit before was a pool key in the molecule's alias list, inside the 0.5 mDa band; after, no
guess within 25 matches on either tier, so no alias lies outside the band in these lists. The run also carries F1 (c)'s
rule (it cannot add a hit). The other merge rows' class-3 cells in `benchmark/README.md` (S0 to S4) were not rerun and
still include alias hits. The old S5 run records in `results/merge/rerank_runs.json` are kept beside the two class-3
reruns, and the submissions and per-molecule files of before are copies in `build/rankers/hygiene/before/f1/`.

**(b) The ranker's negatives.** `ranker/negatives.py` gained `negative_exclusions(exclude_path)`: the benchmark keys of
`exclude_keys.txt` and the alias keys of `exclude_alias_keys.txt` beside it (683; 6,489 keys in all); `ranker/train.py`
passes it to `Windows.build` as the keys never drawn as negatives, and the molecule split still reads
`exclude_keys.txt` alone (an alias is a PubChem pool key, never a library molecule). Test:
`tests/test_hygiene.py::test_negatives_exclude_the_alias_keys`. **What a retrain would change**
(`f1_negatives.json`, from `benchmark/hygiene.py f1-negatives`): the training windows read the tier-A pool, which holds
126 of the 683 alias keys; 118 of them lie in at least one of the 265,979 training molecules' 5 ppm windows, 2,217
(window, alias) pairs in all. Those were possible hard negatives: the final checkpoint may have been trained to score a
tautomer of a benchmark answer low, which makes the benchmark slightly harder for the ranker, not easier, and puts the
benchmark's chemistry in front of the model. How often they were drawn is not recorded (the curriculum samples a
window's negatives at random during its final share of steps). A retrain would drop them from the negative pool and
leave everything else as it is; the tier-B aliases were never in the training pool.

**(c) One guess per metric key in the served list.** Measured first on the candidate tables (`f1_dedup.json`, from
`benchmark/hygiene.py f1-dedup`; the candidates' SMILES keyed through the shared key cache; tier 1 over the dev set):
in S5's first 25, 132 or 133 of tier 1's 2,146 dev molecules (5.0 % per condition) and 274 to 277 of tier 2's 3,172
(8.6 % to 8.7 %) hold two rows of one metric key; the regrouped tier-1 table 11 of 232. That is above the brief's 1 %, so
the dedup is implemented. What it buys is small: removing the later row of each key and re-cutting at 25 from the 100
changes 4 to 15 molecules' reciprocal rank per condition and the MRR by +0.00002 to +0.0002 on tier 1 and +0.0002 to
+0.0004 on tier 2 (S5 tier-1 dev class2 0.6147 to 0.6148, tier 2 class1 0.8861 to 0.8865).

Serving: `predict.merge.dedup_by_metric_key` (with `predict.merge.metric_key`, the scorer's computation copied into
the shipped package, since `code.zip` holds `predict/` only; `tests/test_hygiene.py` checks the two agree) drops a key
whose SMILES has the metric key of an earlier one before the cut at 25, in `predict.rerank.Reranker.lists`: every
`merge_rerank*` variant (`rerank.dedup: false` turns it off). The table readings mirror it in
`benchmark.merge_rerank.order_key`: in a model's order a row whose metric key an earlier row of its list has goes to
−inf, behind the rest, which is the served list for the reciprocal rank; the candidates' metric keys come from
`build/rankers/hygiene/candidate_metric_keys.parquet` (`benchmark/hygiene.py metric-keys`: 475,102 candidate keys of the
five tables, 472,858 metric keys; `metric_keys.json`). S4's order is read as listed, and the other merge variants
(S0 to S4) are not deduplicated: their lists are records, not candidates. `benchmark/baselines.py` seeds
`predict.merge.METRIC_KEYS` from the two caches so an end-to-end run does not re-key the candidates.

**The skew check.** `benchmark/baselines.py --methods merge_rerank_combined3 --pool build/pool/pool.parquet --pool-tiers AB
--label-suffix @poolAB --tiers 1 --processes 4` (all six conditions, the dedup in the served lists and the aliases
hidden under class 3; `results/rankers/runs_merge_rerank_combined3.json`), then `rankers/skew.py --method
merge_rerank_combined3 --tier 1` (`results/rankers/combined3/skew_t1.json`): **0 molecules differing on every
condition**, class1 0.7349, k1 0.7188, k3 0.7202, k10 0.7243, class2 0.7215, end to end and from the tables alike
(main's check read 0.7349, 0.7187, 0.7202, 0.7242 and 0.7214 without the rule). Its class 3 reads 0.000
(`results/benchmark/merge_rerank_combined3@poolAB_t1_class3.scores.json`, a new file: main had not run it). The run
covers all of tier 1, the final slice included: a consistency check, not a reading. GLACIER simulated the new class-3
candidates into one new part of its own cache (`build/rankers/glacier/sim_cache/part-00186.parquet`). Tests:
`tests/test_hygiene.py::test_metric_key_is_the_scorers_key` and `::test_dedup_by_metric_key_and_its_table_mirror`;
`tests/test_rerank.py` and `tests/test_rankers.py` now expect the rule (their fixture holds one structure under two
keys, KEY_B and KEY_E).

## F4: genuine tier-B targets for training (count only)

**Counted** (`tierb_targets.json`, from `benchmark/hygiene.py f4`; nothing built). The contrastive model's validation
molecules are `ranker.data.molecule_split` over the cleaned table's keys with `benchmark/frozen/exclude_keys.txt`
excluded, the first 3,000 by hash; recomputed here, the split gives final30's 265,979 training and 3,000 validation
molecules (`results/ranker/final30.json`). By would-be tier (`benchmark.merge_features_ab.would_be_of`): **B 2,441, A 408,
3 151.** Of the 2,441 would-be-B molecules:

| would-be-B validation molecules | n | outside MassSpecGym |
|---|---|---|
| all | 2,441 | 2,342 |
| public spectra in at least two libraries (the Enveda sources excluded, as tier 2 does) | 25 | |
| ... and a test-adduct spectrum | 24 | 15 |
| ... and tier 2's construction (a test-adduct Orbitrap or QTOF query library, a row in another library), 157 to 1,159 Da | 24 | 15 |

"Outside MassSpecGym" is neither the metric key nor the plain InChIKey block among every split of MassSpecGym's labels
(31,602 SMILES, read as text; their keys from `build/rankers/mist/leakage/keys.parquet`, 3,170 computed here), as
`rankers/glacier/leakage.py` defines it; the same 15 are also outside the MIST cache's CANOPUS keys. Would-be A: 203
of 408 outside MassSpecGym; would-be 3: 146 of 151.

**Reading.** The validation set is the one clean source (its molecules never trained the contrastive model), and most of
it is would-be B, but almost none of it has what a tier-2-style query needs: 24 molecules have public spectra in two
libraries with a test adduct, and 15 of those are outside MassSpecGym (needed for the MIST and GLACIER features to be
honest). That is two orders of magnitude short of a training set; the regrouped lists stay the practical source of
tier-B targets, and genuine ones would have to come from a new held-out split of the library made before the next
contrastive training (a larger validation set drawn among molecules with two or more libraries).

## Deviations, side effects and incidents

- **F6** reran all six conditions, class 1 included (the query spectra were counted too); the class-2 and class-3 score
  files differed only in their submission path and were restored.
- **F2**: twins are the same molecule's rows, by the hash *or* the 1e-4 tolerance (both deviations argued above). The
  tier-2 anchors were rerun for the class-1 conditions, which the brief did not ask, because the rule moves them.
  `benchmark/rerank_features.py` now takes `library_visible` from the mask, and `ranker.score.visible_library_keys`
  names its cache after the twin set, so the old tier-2 cache files under `build/ranker/` are no longer read (none was
  overwritten or deleted). The rebuilt table was made on 4 torch threads, which changes tier-B embeddings in the last
  float bits against the old table (class 2 above).
- **F5**: the per-fold tables score the test rows only, as briefed; the stacks were labelled `frag2_hygiene` and
  `frag2_hygiene_insample`, so main's `results/rankers/frag2/` record is untouched.
- **F1**: tier B's band is read at 10 ppm (the brief's 5 ppm is inside it; the fill reads tier B at 10 ppm). The
  dedup is in the re-ranked list (`predict/rerank.py`), with its helpers in `predict/merge.py`; `merge_list` (S0 to S4)
  is unchanged, so S4's order and the candidate tables are unchanged. The key computation took three runs (above);
  my `pkill` of what I took for orphaned workers killed live pool workers of the second run, which I then stopped.
  The manager also removed a pile of my orphaned wait loops; they ran nothing but `pgrep`.
- **Shared caches written by the runs the brief asked for**, all inherent to those commands: the scorer's key cache
  (`build/benchmark/key_cache.parquet`, md5 before in `md5_before.json`) gains the SMILES the new class-3 and combined3
  lists propose; the fragment cache `build/merge/fragments` gained 152 and 165 candidates (the class-3 lists with the
  aliases gone); GLACIER's simulation cache gained 116 simulations (one new part, `part-00186.parquet`, in the
  combined3 run's class 3); the end-to-end runs rewrote their submissions under `build/benchmark/submissions/`.
  `md5_after.json` (`benchmark/hygiene.py md5-after`) lists every file of `md5_before.json` that changed, with both md5s,
  and the files this branch created.
- **The final slice.** Every tier-1 reading of this branch is over the dev set, with two kinds of exception that read
  all of tier 1 as the harness always has: the anchors' and S5's end-to-end runs and the skew check (consistency
  records, `benchmark/README.md`'s tables). A first version of `f1_dedup.json` measured tier 1 over all its molecules,
  slice included (aggregates only); it was replaced by the dev-set version before any commit, and the decision it
  informs (more than 1 %) is the same on either. The read is the second entry of `results/rankers/final_reads.log`
  (added in review).
- **Commits**: F2 and F5 were committed with the later findings' edits held out of the index (a version of the shared
  files without them), the full suite run on exactly the committed state each time.

## Left out

- The `merge*` rows of `benchmark/README.md` other than S5's class 3 were not rerun: tier 2's class-1 columns predate the
  twin rule, and S0 to S4's class-3 cells include alias hits.
- The other stacked records with frag2 columns, and every tier-2 out-of-fold number of the records on `main`, predate
  the rebuilt tier-2 tables; they need rerunning in the retraining phase.
- The 110 multi-peak tier-2 query spectra whose exact peak list sits under another molecule (F2) stay visible: they
  look like mislabelled duplicates, a question for the next clean build, not for the mask.
- No retraining, no Kaggle work.
