# The submitted recipe on the ranker final30B75 (3 November 2026)

Branch `ranker-b75`, from `main` at `b887801`, with the shelved branch `ranker-tierb-negatives` merged in. The question:
does S1 (`merge_rerank_combined3_regroup_top300`, submitted 3 November, public 0.387) gain when its contrastive ranker
`final30` is replaced by `final30B75`, the same recipe retrained with tier-B hard negatives at a share of 0.75
(`results/ranker/README.md`, "final30B: tier-B hard negatives")? `final30B75` was rejected on 2 November under a rule
written for the old merge (a +0.03 bar on plain AB windows and no loss on tier-A-only windows). That rule predates the
regrouped training, in which the trees place tier-B answers themselves; the user decided to re-read the checkpoint under
the current recipe and to submit it if it wins. Every number on this page comes from a JSON file in this directory or a
file it names.

**In short.** S1's recipe on the five `_top300` tables rebuilt with `final30B75` (the same rows, re-tier maps, donors and
tier-2 folds as S1's) gains on the regrouped readings (+0.0396 [+0.0154, +0.0624] counts kept, +0.0474 [+0.0246, +0.0704]
resampled) and loses on would-be A (−0.0158 [−0.0295, −0.0037]); class 1 does not move (+0.0006). The expected board delta
against S1 at p2B 0.2 is **+0.0044 [−0.0017, +0.0105]**: its interval is not above zero, so **the rule fails and the b75
model is not adopted**; nothing is registered and no serving switch, skew check or kernel projection was run. GLACIER's
default cache gained 42,122 simulations. S1's served lists are unchanged by this branch's code (30 of 30 dev molecules
under class2 and class1).

## The rule (written and committed before any table, score or model of this branch was read)

**The pair.** The b75 model `combined3_regroup_top300_b75` (S1's recipe exactly, below, on the b75 tables) read on the
b75 tables, against S1's export `predict/rerank_model_combined3_regroup_top300.json` (md5
`df7fe8ef0e253916777e1e92dc8cae2c`) read on S1's `_top300` tables, paired by molecule over the GLACIER-clean dev molecules
(`build/rankers/regroup/dev_glacier_clean.txt`: tier 1 without the final slice `benchmark/frozen/final_slice_t1.txt`, md5
`17a8b76f9649527754297aaee448260f`, which is never read). The command is `rankers/scope.py compare --pair
combined3_regroup_top300_b75 300:b75 combined3_regroup_top300 300 ...` (each side names its table tag), with the tier-2
out-of-fold files of both runs (`--oof`).

**The readings, all reported either way**: class 1 over the molecules with a reference spectrum (refs >= 1); class 2 over
would-be A and over would-be B (plain rows); the regrouped would-be-B class 2 on the kept table and on the resampled
table; tier 2 out of fold (each run's stacked model on its own folds, paired by molecule); and the expected board delta
0.19 d(class 1, refs >= 1) + 0.28 d(class 2, would-be A) + p2B d(regrouped) at p2B = 0, 0.1, 0.2 and 0.3, the regrouped
term the per-molecule mean of the kept and the resampled tables' differences, with the joint-bootstrap 95 % interval
(`rankers.realistic.board_reading`, 1,000 resamples, seed 0).

**Adopt the b75 model if all three hold:**

1. the expected board delta at p2B = 0.2 is above zero and its 95 % interval lies above zero (lower bound > 0);
2. would-be-A class 2 is within 0.03 of S1: d >= -0.03 (a gain of any size passes);
3. class 1 (refs >= 1) is within 0.03 of S1: d >= -0.03.

These are the conditions of the amended scope rule (`rankers/scope.py`, `RULE2`), so `compare`'s `rule_amended` block
evaluates them; `rankers/b75.py decide` writes the verdict from the compare record (`decision.json` and `.md`). Nothing
else enters the decision: tier 2 out of fold, would-be B on the plain rows and the shares other than 0.2 are reported
only. If the rule fails, nothing is registered and the numbers are recorded. If it holds, the serving switch follows
(the ranker block, the dataset, the skew check and the kernel projection; the submission is a separate step).

Also read, for the record and outside the rule: the plain twin (`combined3_top300_b75`, no regrouped copies) against S0
(`combined3_top300`), and the b75 model against the shipped `combined3` (TOP 100), as S1 was.

## The recipe (S1's, as `results/rankers/scope/README.md` records it)

`rankers/stack.py --scorers frag2 glacier analogue --keep-ids build/rankers/regroup/dev_glacier_clean.txt --top 300
--max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 --export`, with `--tag b75 --label
combined3_regroup_top300_b75`; the plain twin with `--retier-eval resample --label combined3_top300_b75`. S5's setting
(rank:ndcg, 2:1, variant A, depth 4, min_child_weight 10), the frag2 per-fold loss tables of `rankers/folds.py`.

## Setup

- **The merge of the shelved branch** (`da08205`): `git merge --no-ff ranker-tierb-negatives` (11 commits on a base 127
  commits behind main). One conflict, `ranker/train.py`'s import line: main had added `negative_exclusions` (the
  benchmark's keys and their pool aliases, `results/benchmark/hygiene/README.md`, F1), the branch `TierBFingerprints`,
  `TierBSampler` and `draw_negatives`; the merged line imports all of them. To keep both sides' behaviour, the tier-B
  sampler now leaves out the same keys as main's tier-A windows (`negative_exclusions(cfg.exclude_keys)`, not the
  benchmark keys alone). `benchmark/merge_features_ab.py` merged by itself (main's fingerprint lookup with the index and
  the failures apart, the branch's `write=False` for tagged builds); `tests/test_ranker.py`, `ranker/negatives.py` and the
  READMEs too. Suite after the merge: 337 passed, 1 skipped (main: 324 and 1).
- **What the merge cannot change**: `final30B75` was trained on the shelved branch, before F1, so its tier-A windows and
  its tier-B draws left out the benchmark's keys but not their aliases. Of the 683 alias keys
  (`benchmark/frozen/exclude_alias_keys.txt`) 557 are tier-B and 126 tier-A pool rows (`aliases.json`, `rankers/b75.py
  aliases`), against the sampler's 91,863,037 tier-B rows. `final30` was trained before F1 too. Drawing an alias as a negative for an unrelated training
  positive pushes that structure away from unrelated spectra; it cannot favour the alias's own answer.
- **Keep ids**: `build/rankers/regroup/dev_glacier_clean.txt` (1,619 tier-1 and 699 tier-2 molecules). The final slice
  is never read: the tagged builds count tier-1 answers over the dev set only, and every check below drops the slice's
  molecules before reading a label.
- **Compute**: one heavy job at a time, 12 processes or threads, GLACIER on processes of 4 threads; no devbox, Modal or GPU;
  nothing under `deploy/` was run. Other sessions' jobs (the iceberg and frag3 reviews) ran on the laptop at the same time,
  so wall times here are upper bounds.
- **Writes to the shared `build/`**: only under `build/rankers/b75/`, the tagged tables `build/merge/rerank_*_b75.parquet`,
  the tagged score tables `build/rankers/{frag2,analogue,glacier}/scores_*_b75.*`, and new parts of GLACIER's default
  simulation cache `build/rankers/glacier/sim_cache/`.

## The inputs (`inputs.json`, `rankers/b75.py inputs`)

| file | md5 | bytes |
|---|---|---|
| `build/ranker/checkpoints/final30B75/best.pt` | `6a39d60a5aa31949563c8cd00734b98f` | 424,531,099 |
| `build/ranker/pool_A_embeddings_final30B75.npy` | `8d3c5938c3a00e9796f9838757761f99` | 2,335,555,712 |
| `build/ranker/pool_A_embeddings_final30B75_keys.parquet` | `06a24768965334e6478738c83c89886d` | |
| `build/rankers/b75/query_embeddings_t1.npy` (a copy of `build/merge/query_embeddings_t1_final30B75.npy`) | `5f8d2be2981cf79e4b1abf4b95df7999` | |
| `build/rankers/b75/query_embeddings_t2.npy` (a copy of `build/merge/query_embeddings_t2_final30B75.npy`) | `c85a8dd608181d85b7fe4bb301d22649` | |

The embeddings' digest is the checkpoint's structure encoder's (`be898e2b...`), their 1,140,408 keys are `final30`'s in
the same order, and the shelved branch's tagged query embeddings carry this checkpoint's model digest (`197e0029...`) and
each tier's spectrum count (6,913 and 19,614); every build below re-embedded a sample of 64 spectra and found them equal
(0.0e+00).

## The checks of the path

- **The tagged path is S1's path** (`path_check.json`, `rankers/b75.py check-path`): `benchmark/rerank_features.py
  --tiers 1 --top 300 --limit 20 --out-dir build/rankers/b75/check_final30 --checkpoint build/ranker/checkpoints/final/best.pt
  --pool-embeddings build/ranker/pool_A_embeddings --tag b75` (`final30` through the tagged code, its query embeddings
  re-embedded into the trial's directory) against S1's `_top300` tables on the same 20 molecules: the same 30,000 and 1,200
  rows, keys and labels; features within 1.3e-6 (`ranker_z` and `order_score` on every row by at most 5.8e-9 and 1.3e-6,
  `ranker_max`, `ranker_min` and in the re-tiered table `ranker_score` and `ranker_wmean` on 1 to 5 rows by at most
  5.4e-7: the re-embedded queries' and the tier-B embeddings' float noise).
- **The re-tier maps** (`windows_check.json`, `rankers/b75.py check-windows`): every table's re-tier map and the resample
  donors' exclusions come from `build/merge/windows_t{1,2}_AB.parquet`, the files S1's tables read, so the b75 tables
  move the same keys with the same donors. Against the shelved branch's `windows_t{1,2}_AB_final30B75.parquet` the
  ranker-independent columns are identical (the same 14,088,567 and 21,085,452 rows; `pool_tier`, `retier_b`,
  `is_answer_key`; the 337 tier-1 `retier_b` rows), while `scored` (the rows the scorer's key rule checked: those within
  some ordering's first 25, which depends on the ranker) and `is_answer` (set only on scored rows) differ on 88,254 and 9
  tier-1 rows. Tier 1's accepted tier-A rows are the same 2,508; tier 2's differ by 4 of 3,139 (3 only in final30's build, 1
  only in final30B75's). Using the files S1 used keeps the regrouped lists' definition S1's.

## What changed in the code (every default unchanged)

- `rankers/common.py`: `check_tag` (a lower-case letter, then letters and digits) and `tag_suffix`; `table_name`,
  `candidate_table` and `score_path` take a table tag after the scope (`t1_top300_b75`, `scores_t2_top300_b75_fold3`).
- `benchmark/rerank_features.py`: `--checkpoint`, `--pool-embeddings` and `--tag` (the three together, with `--top`): the
  same tables with that checkpoint's scores, its query embeddings cached in `build/rankers/<tag>/` (a trial with
  `--out-dir` keeps its own there), the scope's caches redirected to `build/rankers/<tag>/` (`rankers.scope.use_tag`),
  the re-tier maps and resample donors from the same `windows_t{tier}_AB.parquet` with the same rule and seed (the donors
  kept in `build/rankers/<tag>/donors_<table>.parquet`); the record in `results/rankers/<tag>/tables.json` with tier 1's
  answer counts over the dev set only; no check against the end-to-end `merge_prior` (final30's S4) and none of
  `regroup.table_record`'s comparisons with final30's plain table.
- `benchmark/baselines.py`: `query_embeddings_path(tier, tag)` and a `cache` argument to `merge_query_embeddings` (an
  atomic replace, never through a hard link); `run_merge_tier` reads the methods' ranker block (one per run), keeps its
  query embeddings under the tag and refuses a block without a tag.
- `predict/ranker.py`: `variant_ranker`, the variant-level ranker block (below); `predict/run.py` reads it.
- `rankers/scope.py`: `use_tag`, `seed --tag`; tagged `key_smiles`, `metric-keys --tag` (the tag's file holds the scope's
  rows and the tagged tables' new keys), `glacier_pairs` and `presimulate --tag` (GLACIER's default cache, or
  `--sim-cache`); `compare --pair A TOP[:TAG] B TOP[:TAG]` (one tag per run), `--oof LABEL=PATH` (the tier-2 out-of-fold
  files paired), `--out-dir`; `served_lists` honours a ranker block; `check-unchanged --tag --out`.
- `rankers/stack.py`, `rankers/folds.py` (`check --top --tag --out`), `rankers/score.py`, `rankers/skew.py` (the tag from
  the variant's ranker block): `--tag`.
- `rankers/b75.py` (this page's commands), `rankers/b75_pipeline.sh` (the builds, run as a copy
  `build/rankers/b75/run_pipeline.sh`), `rankers/b75_kernel_probe.sh`.
- `tests/test_b75.py`: the tagged names and the untagged ones unchanged; the query-embedding cache of another ranker
  never writing final30's file or through a link; `use_tag`; the tagged key cache reading the scope's parts and writing
  only its own; every existing variant keeping the caller's ranker; a ranker block resolved locally, then under the
  Kaggle input (never the pipeline dataset's `ranker.pt`, never a silent fallback); the registered variant differing from
  S1 only by its ranker, model and dataset; `compare` pairing two sides by their tags and the tier-2 out-of-fold files.

## Step 1: the candidate tables (`tables.json`; `rankers/b75_pipeline.sh tables metrickeys`)

`benchmark/rerank_features.py --top 300 --checkpoint build/ranker/checkpoints/final30B75/best.pt --pool-embeddings
build/ranker/pool_A_embeddings_final30B75 --tag b75 --processes 12`, as S1's tables were built (`--tiers 1`, `--tiers 1
--t1-resample`, `--tiers 2`, `--tiers 2 --retier-all resample`; keep 350, the fill below 350; torch on 12 threads, as S1's;
the stage times in `build/rankers/b75/logs/pipeline.log`):

| table | molecules | rows (S1's) | seconds (S1's) |
|---|---|---|---|
| `build/merge/rerank_t1_top300_b75.parquet` | 2,634 | 3,858,335 (3,858,335) | 200 (437) |
| `rerank_t1_retier_top300_b75.parquet` (counts kept) | 334 | 98,908 (98,908) | 41 (46) |
| `rerank_t1_retier_resample_top300_b75.parquet` (counts resampled) | 334 | 98,908 (98,908) | 40 (53) |
| `rerank_t2_top300_b75.parquet` | 3,172 | 4,639,949 (4,639,949) | 358 (559) |
| `rerank_t2_retier_resample_top300_b75.parquet` | 3,077 | 901,835 (901,835) | 198 (260) |

No tier-B fingerprint was missing from the shared cache (`fingerprints_computed` 0 in every record); 164,734 candidates
were fragmented into `build/rankers/b75/fragments/` (70,044, 12, 2, 94,504 and 172); the resample override gave 334 and
3,076 molecules a donor, as S1's tables (`results/rankers/scope/tables.json`), with the donors kept in
`build/rankers/b75/donors_*.parquet`. **The metric keys** (`caches.json`, `metric_keys`; `rankers/scope.py metric-keys
--top 300 --tag b75`): `build/rankers/b75/candidate_metric_keys.parquet` holds the scope's 1,387,676 rows and the 166,525
candidate keys of the five b75 tables the scope's file lacks (all keyed from the shared caches, none computed, none
without a key); every reading below reads it, so the one-guess-per-metric-key rule holds on both sides of each pair.

**The donors are S1's** (`donors_check.json`, `rankers/b75.py check-donors`): on every (molecule, key) row the b75 and S1
resample tables share (58,694 dev rows of tier 1, 790,116 of tier 2), the counts the override sets (`pop`, `pop_pmid`,
`pop_patent`, `n_taxa`) and the tier are equal, the 207 and 2,892 moved answer rows among them. **The tier-2 folds are
S1's** (`folds_check.json`, `rankers/b75.py check-folds`): `rankers/stack.py`'s GroupKFold over the 699 GLACIER-clean
tier-2 molecules puts every molecule in the same fold on both tables (996,532 rows each), so the tier-2 out-of-fold
pairing compares models fitted on the same molecules.

**Answers in S4's first 25, 100 and 300** (`coverage.json` and `coverage.md`, `rankers/b75.py coverage`; S4's order, before
any re-ranking; tier 1 over the dev set, the final slice's molecules dropped before any label is read):

| table | condition | set | molecules | S1: first 25 / 100 / 300 | b75: first 25 / 100 / 300 | median first position S1 / b75 |
|---|---|---|---|---|---|---|
| t1 | class1 | dev | 2146 | 1855 / 1929 / 1962 | 1863 / 1936 / 1975 | 1.0 / 1.0 |
| t1 | class1 | glacier_clean_dev | 1619 | 1344 / 1414 / 1446 | 1350 / 1421 / 1459 | 2.0 / 2.0 |
| t1 | class2 | dev | 2146 | 1843 / 1919 / 1953 | 1850 / 1926 / 1966 | 2.0 / 2.0 |
| t1 | class2 | glacier_clean_dev | 1619 | 1339 / 1409 / 1442 | 1344 / 1416 / 1455 | 2.0 / 2.0 |
| t1_retier | class2 | dev | 232 | 141 / 188 / 209 | 142 / 193 / 213 | 10.0 / 12.0 |
| t1_retier | class2 | glacier_clean_dev | 220 | 130 / 176 / 197 | 131 / 181 / 201 | 11.0 / 12.0 |
| t1_retier_resample | class2 | dev | 232 | 138 / 182 / 207 | 138 / 189 / 210 | 11.0 / 12.0 |
| t1_retier_resample | class2 | glacier_clean_dev | 220 | 127 / 171 / 195 | 127 / 177 / 198 | 11.0 / 12.0 |
| t2 | class1 | dev | 3172 | 3085 / 3111 / 3120 | 3085 / 3112 / 3121 | 1.0 / 1.0 |
| t2 | class1 | glacier_clean_dev | 699 | 672 / 683 / 686 | 674 / 684 / 687 | 1.0 / 1.0 |
| t2 | class2 | dev | 3172 | 2914 / 3038 / 3063 | 2925 / 3035 / 3065 | 2.0 / 2.0 |
| t2 | class2 | glacier_clean_dev | 699 | 627 / 666 / 676 | 632 / 665 / 677 | 2.0 / 2.0 |
| t2_retier_resample | class2 | dev | 3077 | 1245 / 2169 / 2706 | 1274 / 2221 / 2742 | 30.0 / 29.0 |
| t2_retier_resample | class2 | glacier_clean_dev | 682 | 242 / 470 / 582 | 258 / 485 / 596 | 34.0 / 34.5 |

The new ranker puts a few more answers into S4's first 100 and 300 on every regrouped table (dev regrouped would-be B,
counts kept: 188 to 193 within 100, 209 to 213 within 300; tier 2's regrouped lists: 2,169 to 2,221 and 2,706 to 2,742),
at the same median position, and changes the plain tables by less than 1 %.

## Step 2: the score tables (`rankers/b75_pipeline.sh frag2 frag2folds analogue presimulate glacier`)

`rankers/score.py --scorer <s> --tier <t> [--retier [--variant resample]] --top 300 --tag b75`, every table of S1's set; each
manifest (`build/rankers/<scorer>/scores_<table>.json`) holds its rows, seconds and processes. The coordinator's optional
`--reuse` speed-up (copying the spectrum-and-candidate columns from S1's tables and recomputing the within-set ones) was
not built: frag2 and analogue hold about 1,270 lines whose within-set columns would each need an audit and a bit-for-bit
check, which I put above the hour it was allowed, and the scoring ran in the background while the code was written.

| scorer | t1 | t1 regrouped (kept / resampled) | t2 | t2 regrouped (resampled) | processes |
|---|---|---|---|---|---|
| frag2 | 3,858,335 rows, 379 s | 98,908 each, 15 / 16 s | 4,639,949, 594 s | 901,835, 150 s | 12 |
| frag2 fold tables (`--fold k`) | | | 5 tables, 120 to 129 s each | 5 tables, 29 to 32 s each | 12 |
| analogue | 583 s | 25 / 25 s | 1,059 s | 253 s | 12 for t1, then 16 |
| glacier (G 100) | 48 s | 16 / 16 s | 996,532 rows (the 699 GLACIER-clean molecules), 20 s | 194,849 (682), 18 s | 4 (its 4 threads) |

- **The fold tables** (`fold_tables_check.json`, `rankers/folds.py check --top 300 --tag b75`): the five plain and five
  regrouped fold tables cover the 4,639,949 and 901,835 rows exactly once, and only `frag2_loss_nb`, `_rank` and `_gap`
  differ from the full tables (at most 0.78 for `frag2_loss_nb`, as in S1's check). The folds file
  `build/rankers/hygiene/folds_t2.json` names its table by the absolute path of the since-removed `benchmark-hygiene`
  worktree, so `rankers.folds.folds()` raised on main as well; it now reads the same file through this checkout's
  `build/merge/` when that path is gone, the md5 still checked (`e0e5aa9cf19d061b3a1a9b4666700b9e`, the recorded one).
- **GLACIER's simulations** (`caches.json`, `presimulate`; `rankers/scope.py presimulate --top 300 --glacier-top 100
  --tables t1_retier t1_retier_resample t2_retier_resample t2 t1 --molecules build/rankers/regroup/dev_glacier_clean.txt
  --processes 4 --threads 4 --tag b75`): 299,457 (SMILES, adduct, energy) pairs over the five b75 tables at G 100 (tier 2
  restricted to the GLACIER-clean molecules), 257,335 already in GLACIER's default cache, **42,122 simulated** in 399 s on
  4 workers of 4 threads (9.5 ms wall each) and appended to `build/rankers/glacier/sim_cache/` as `part-00257` to
  `part-00265` (257 parts before, 266 after); 60 cached simulations recomputed by the workers first agreed exactly. Every
  GLACIER score table then found all its simulations cached (0 simulated, the manifests' `scorer_timing`).
- **The cap**: the user lifted the per-job cap from 12 to 16 during the analogue stage (about 16:20); tier 1's plain
  analogue table had run on 12, the other analogue tables ran on 16 and the presimulation on 4 GLACIER workers instead of
  3. The pipeline's shell was stopped right after tier 1's analogue table had written its table and manifest, and the
  remaining stages ran from a second copy (`build/rankers/b75/run_pipeline2.sh`, `B75_PROCESSES=16
  B75_GLACIER_PROCESSES=4`). The scorers' values do not depend on their process count (frag2 and analogue compute per
  candidate; GLACIER caps its threads at 4).

## Step 3: the stacked runs (`rankers/b75_pipeline.sh stack`; `results/rankers/<label>/stack.{json,md}`)

S1's command with `--tag b75` (12 XGBoost threads, as S1's; the cap was 16 by then, kept at 12 so that the recipe is
S1's exactly), trained on the 699 GLACIER-clean tier-2 molecules with the 682 molecules' regrouped resample lists
(194,849 rows, query weight 0.5) and the frag2 fold tables for the out-of-fold rows:

| run | tier-2 out of fold 20/40/40, stacked (base) | regrouped lists out of fold, class 2 | rounds, stacked refit; folds (base refit) | seconds | export (md5) |
|---|---|---|---|---|---|
| **b75** `combined3_regroup_top300_b75` | 0.4536 (0.4143) | 0.3551 | 674; 279, 490, 778, 741, 282 (467) | 393 | `rerank_model_combined3_regroup_top300_b75.json` (`28c2ccfd460495c403504b4f15ae9ab8`) |
| S1 `combined3_regroup_top300` (scope branch) | 0.4565 (0.4178) | 0.3509 | 328; 312, 550, 733, 513, 471 (470) | 299 | `df7fe8ef0e253916777e1e92dc8cae2c` |
| plain twin `combined3_top300_b75` (`--retier-eval resample`) | 0.4596 (0.4155) | 0.1638 (read only) | 707; 609, 466, 709, 398, 277 (454) | 359 | `rerank_model_combined3_top300_b75.json` (`691b1057a24286b64a1fdcff6e1862e1`) |
| S0 `combined3_top300` (scope branch) | 0.4618 (0.4168) | 0.1576 (read only) | 726; 333, 682, 626, 800, 218 (364) | 344 | `09c7d377b69544a14eba3141f6619c09` |

No b75 fit reached the 800-round cap (`rounds_at_the_cap`); both exports agree with XGBoost's margins exactly (0.0). The
b75 model's refit chose twice S1's rounds (674 against 328) on the same molecules and folds.

**Where the exports are.** `rankers/stack.py --export` wrote both to `predict/`; since they are not registered, they were
moved with their `.xgb.json` files to `build/rankers/b75/models/` at review (md5s unchanged: `28c2ccfd...`, `1e747648...`
for the regrouped model and its `.xgb.json`, `691b1057...`, `03309ca7...` for the plain twin), so that they do not ship in
`code.zip` (the convention of frag3, iceberg and glacier2). `rankers/b75_pipeline.sh stack` now moves them there itself,
`rankers/b75.py register` copies the regrouped one back into `predict/` before registering it, and the records written
before the move (`compare_b75_vs_s1.{json,md}`, `decision.{json,md}`, the two `stack.json`) name the old path.

## Step 4: the read (`compare_b75_vs_s1.{json,md}`, `decision.{json,md}`)

`rankers/scope.py compare --pair combined3_regroup_top300_b75 300:b75 combined3_regroup_top300 300 --pair
combined3_top300_b75 300:b75 combined3_top300 300 --pair combined3_regroup_top300_b75 300:b75 combined3 100 --oof ...
--no-rule --name compare_b75_vs_s1 --out-dir results/rankers/b75` (the full command is in the `.md`), then `rankers/b75.py
decide`; with the exports in `build/rankers/b75/models/`, `sh rankers/b75_pipeline.sh compare` reruns both, adding `--model
combined3_regroup_top300_b75=build/rankers/b75/models/rerank_model_combined3_regroup_top300_b75.json --model
combined3_top300_b75=build/rankers/b75/models/rerank_model_combined3_top300_b75.json`; the GLACIER-clean dev molecules (485 with a reference spectrum, 379 would-be A, 230 would-be B, 220 regrouped);
both sides read with `build/rankers/b75/candidate_metric_keys.parquet`, which holds every key of both sides' tables (no
line of the log reports a table read without the one-guess-per-metric-key rule). S1's levels reproduce the scope branch's
(0.9195, 0.8373, 0.7792, 0.5767, 0.5400).

| MRR@25 | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled |
|---|---|---|---|---|---|
| b75 | 0.9201 | 0.8215 | 0.7691 | 0.6163 | 0.5874 |
| S1 | 0.9195 | 0.8373 | 0.7792 | 0.5767 | 0.5400 |
| **b75 − S1** [95 %] | +0.0006 [−0.0080, +0.0098] | **−0.0158 [−0.0295, −0.0037]** | −0.0101 [−0.0300, +0.0097] | **+0.0396 [+0.0154, +0.0624]** | **+0.0474 [+0.0246, +0.0704]** |

Tier 2 out of fold (the two runs' stacked models on the same folds, paired by molecule): plain rows 20/40/40 −0.0029
[−0.0077, +0.0023], class 1 +0.0006 [−0.0074, +0.0090], class 2 −0.0076 [−0.0188, +0.0049] (n 699); the regrouped lists'
class 2 +0.0042 [−0.0054, +0.0140] (n 682).

**The expected board delta, b75 − S1** (0.19 class 1 + 0.28 would-be A + p2B regrouped; joint bootstrap):

| regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| **mean of kept and resampled (the rule's)** | −0.0043 [−0.0087, −0.0001] | +0.0000 [−0.0048, +0.0049] | **+0.0044 [−0.0017, +0.0105]** | +0.0087 [+0.0009, +0.0170] |
| kept | −0.0043 [−0.0087, −0.0001] | −0.0003 [−0.0053, +0.0047] | +0.0036 [−0.0027, +0.0097] | +0.0076 [−0.0007, +0.0161] |
| resampled | −0.0043 [−0.0087, −0.0001] | +0.0004 [−0.0044, +0.0052] | +0.0052 [−0.0008, +0.0117] | +0.0099 [+0.0023, +0.0186] |

**The rule, evaluated** (`decision.md`): the board at p2B 0.2 is +0.0044 with its interval [−0.0017, +0.0105] **not above
zero: condition 1 fails**; would-be A −0.0158 (>= −0.03, holds); class 1 +0.0006 (holds). **The b75 model is not adopted.**
Nothing was registered: no ranker block in `predict/merge_params.json`, no dataset, no skew check, no kernel projection
(step 5 applies only on adoption). The expected delta crosses zero at a tier-B share of about 0.1 and its interval
excludes zero only from 0.3.

**For the record, outside the rule** (the same compare):

| pair | class 1, refs >= 1 | would-be A | would-be B (plain) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| plain twin − S0 | +0.0002 [−0.0104, +0.0098] | +0.0050 [−0.0062, +0.0174] | −0.0114 [−0.0305, +0.0089] | −0.0018 [−0.0216, +0.0166] | −0.0094 [−0.0306, +0.0114] | +0.0015 [−0.0025, +0.0055] | +0.0009 [−0.0035, +0.0051] | +0.0003 [−0.0053, +0.0058] | −0.0002 [−0.0075, +0.0067] |
| b75 − combined3 (TOP 100) | −0.0059 [−0.0179, +0.0066] | −0.0314 [−0.0491, −0.0129] | −0.0461 [−0.0773, −0.0166] | +0.2419 [+0.2005, +0.2827] | +0.2630 [+0.2230, +0.3037] | −0.0099 [−0.0164, −0.0039] | +0.0153 [+0.0078, +0.0224] | +0.0406 [+0.0303, +0.0505] | +0.0658 [+0.0521, +0.0791] |

The plain twin's tier-2 out of fold against S0: plain rows 20/40/40 −0.0022 [−0.0073, +0.0028], class 1 −0.0027 [−0.0110,
+0.0054], class 2 −0.0043 [−0.0156, +0.0072] (n 699); the regrouped lists' class 2, read only, +0.0062 [−0.0019, +0.0147]
(n 682).

**What the read says.**

- Inside the regrouped recipe the new ranker does what the tier-B evaluation found on plain AB windows: the regrouped
  readings (tier-B answers) gain +0.040 and +0.047, and the would-be-A answers, which sit in tier A, lose 0.016 with an
  interval excluding zero, as `final30B75` lost 0.016 on tier-A windows alone (`results/ranker/README.md`). Class 1 is
  unchanged: the library leads it. At the board's weights the two nearly cancel at the rule's share.
- Without regrouped training (the plain twin against S0) the new ranker changes nothing: the trees, trained only on
  tier-A answers, do not use the better tier-B scores, and the would-be-A loss does not appear either (+0.005).
- More answers reach S4's first 100 and 300 (step 1's table), so part of the regrouped gain is coverage, part ordering.
- Against the shipped combined3 the b75 model reads +0.0406 at p2B 0.2, S1 +0.0362 (`results/rankers/scope/candidates_vs_combined3.md`);
  it is S1 with 0.0044 more, inside the noise, and 0.0158 less on would-be A.

## The existing methods unchanged

`rankers/scope.py check-unchanged --method merge_rerank_combined3_regroup_top300 --n 30 --processes 16 --tag b75 --out
results/rankers/b75/unchanged_s1.json` (with `GLACIER_SIM_CACHE` set to GLACIER's default cache, so that nothing could go
to the scope's): S1's served lists on the scope check's seeded 30 dev molecules, by this branch's serving code (through
`predict.ranker.variant_ranker`, which hands S1 final30 back), against main's pre-push end-to-end lists
(`build/benchmark/submissions/merge_rerank_combined3_regroup_top300@poolAB_t1_{class2,class1}.csv`, 04:04 and 03:49 on 3
November): **30 of 30 identical under class2 and under class1**. The same check is the opt-in test
`tests/test_b75.py::test_s1_served_lists_unchanged_on_a_sample` (`B75_REAL_DATA=1`, 8 molecules). No variant in
`predict/merge_params.json` has a ranker block (`test_every_variant_without_a_ranker_block_keeps_the_callers_ranker`), and
every untagged table and score name is as before (`test_tagged_table_names_and_the_untagged_ones_unchanged`). Suite: 346
passed, 3 skipped (main 324 and 1; the shelved branch 13, this branch 9 and 2 opt-in or conditional skips).

## The shared build/ afterwards

Files newer than this worktree (14:57 on 3 November) under the shared `build/` outside `build/rankers/b75/`: the five
`build/merge/rerank_*_top300_b75.parquet`, the 30 frag2, 10 analogue and 10 GLACIER `scores_*_b75` tables and manifests,
and GLACIER's `sim_cache/part-00257` to `part-00265` (266 parts). Unchanged: `build/benchmark/key_cache.parquet` (06:09),
`build/merge/query_embeddings_t{1,2}.npy` (29 October), the tier-B fingerprint caches, `build/merge/fragments/` (15 parts),
the scope's caches (`build/rankers/scope/sim_cache/` 225 parts).

## Deviations, incidents and choices

- **Not adopted, so step 5 was not run.** The ranker block (`predict.ranker.variant_ranker`, read by `predict/run.py`,
  `benchmark/baselines.py`, `rankers/scope.py served_lists` and `rankers/skew.py`) and `rankers/b75.py dataset` and
  `register` exist and are tested on synthetic files, but no variant was registered, no `mass-spec-ranker-b75` dataset
  was prepared, and no skew check or kernel probe ran (`rankers/b75_kernel_probe.sh` is unused).
- **"Within 0.03 of S1"** is read as a difference of at least −0.03 (a gain of any size passes), as the scope rule's
  `RULE2` reads it; it did not decide.
- **The re-tier maps and donors come from final30's window files**, as S1's did (`windows_check.json`); the shelved
  branch's `_final30B75` window files differ only in ranker-dependent flags.
- **The query embeddings** are the shelved branch's tagged files copied, not re-embedded (their digest and counts
  checked, and every build's 64-spectrum sample agreed to 0.0).
- **The cap**: 12 processes until the user lifted it to 16 during the analogue stage; the stacked runs stayed at S1's 12
  XGBoost threads (step 2 and step 3). The first pipeline shell was stopped between two analogue tables to apply it.
- **An incident**: the first `frag2folds` stage failed on `rankers.folds.folds()` (the folds file's table path into the
  removed `benchmark-hygiene` worktree); fixed in `rankers/folds.py` (step 2), the stage rerun from its first table.
- **The coordinator's `--reuse` speed-up** was not built (step 2).
- **A scratch file outside the scratchpad**: one `cp` of the pipeline script to `/tmp/x.sh`, removed at once.
- **The final slice** was never read; tier-1 counts in the build records are over the dev set; no `--final` read.
- **Commits** carry `Co-Authored-By: Claude Opus 5.5` (the brief's), not README.md's older line, with the identity the
  ranker spec names.
- **Exports**: written to `predict/` by the stacked runs and moved at review to `build/rankers/b75/models/` (step 3), so
  that the 4.5 MB of unregistered models do not ship in `code.zip`; the read reruns from there with `--model LABEL=PATH`.
