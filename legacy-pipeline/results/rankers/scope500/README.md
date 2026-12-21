# The re-ranker at scope 500 (4 November 2026)

Branch `rankers-scope500`, from `main` at c3324c9. The structure-prior recipe (`merge_rerank_combined3_regroup_top300_poolstruct`,
`results/rankers/poolprior/README.md`) rebuilt with the re-ranker and its scorers reading S4's first **500** keys instead of
300 (keep 550, GLACIER's scope G staying 100), read against its 300 counterpart under the rule of `rule.md` (committed
before any table existed; its amendment, the user's decision, made it the one candidate). The CASMI 2022 held-out read
had found 47 % of the would-be-B answers missing from S1's lists, so the scope was the recall lever this page measures.

**In short: not adopted.** Against `combined3_regroup_top300_poolstruct` on the GLACIER-clean dev set the expected board
delta at a tier-B share of 0.2 is **−0.0014 [−0.0069, +0.0038]** (`compare_top500.md`). The wider scope reaches 7 more
of the 232 dev regrouped would-be-B answers (coverage 0.901 to 0.931) but the trees place them low: the regrouped
reading moves +0.0027 [−0.0153, +0.0202] (kept) and +0.0014 [−0.0182, +0.0221] (resampled), would-be A −0.0053, class 1
−0.0020, and tier 2's regrouped lists out of fold lose −0.0148 [−0.0281, −0.0012]. Nothing is registered; no CASMI read,
skew check or unchanged check was due. Every job ran alone under the memory watchdog; the largest peak was 32.4 GB.

## Phase 1: the tables at N = 500 (`rankers/scope500_pipeline.sh tables t1resample metrickeys prefix`)

`benchmark/rerank_features.py --top 500 --processes 8` (the record `tables_top500.json`, the tool's record file with the
300 entries it already held; `pipeline.log` and `jobs.json` for the seconds and peaks):

| table | molecules | rows | answer in the table (class 2) | seconds | peak python (GB) |
|---|---|---|---|---|---|
| `build/merge/rerank_t1_top500.parquet` | 2,634 | 6,222,498 | 2,439 (300: 2,422) | 318 | 27.95 |
| `rerank_t1_retier_top500.parquet` (counts kept) | 334 | 162,234 | 308 (300: 295) | with tier 1 | |
| `rerank_t1_retier_resample_top500.parquet` | 334 | 162,234 | 306 (300: 294) | 46 | 28.55 |
| `rerank_t2_top500.parquet` | 3,172 | 7,581,444 | 3,072 (300: 3,063) | 489 | 30.39 |
| `rerank_t2_retier_resample_top500.parquet` | 3,077 | 1,473,534 | 2,818 (300: 2,706) | 237 | 32.43 |

- **The prefix check** (`prefix_check_top500.json`, `rankers/scope.py prefix-check --top 500 --tables t1 t1_retier t2`):
  the first 100 rows of each `_top500` table against the TOP-100 tables, the largest feature difference 2.1e-7 (the
  tier-B embeddings' float noise, as at 300).
- **The metric keys** of the new candidates (`rankers/scope.py metric-keys --top 500`, 45 s, `caches_top500.json`) went
  to the scope's shared key file `build/rankers/scope/candidate_metric_keys.parquet`, the tool's convention.
- **Coverage of the regrouped would-be-B answers on the dev set** (232 molecules with regrouped rows; the rule's set):

| table | within 100 | within 300 | within 500 | median first position |
|---|---|---|---|---|
| regrouped, counts kept | 188 | 209 (0.901) | **216 (0.931)** | 10 to 11 |
| regrouped, counts resampled | 182 | 207 (0.892) | **214 (0.922)** | 11 |
| plain class 2, all 2,146 dev molecules | | 1,953 | 1,970 | |

The 7 answers the scope adds sit at positions 301 to 500 of S4's order; whether the trees can lift them is the question
of phase 2.

## The score tables (`frag2 frag2folds foldscheck analogue glacier poolstruct`)

`rankers/score.py --top 500 --processes 8` on the five tables, after a `--limit 50` smoke run (`jobs.json`; md5s below are
of `build/rankers/<scorer>/scores_<table>.parquet`):

| scorer | t1 (6,222,498 rows) | t1 regrouped kept / resampled (162,234) | t2 (7,581,444) | t2 regrouped resample (1,473,534) | peak python (GB) |
|---|---|---|---|---|---|
| frag2 | 184 s, `38badf7c` | 26 / 26 s, `53d88135` / `556a7943` | 262 s, `bb287956` | 240 s, `7ff3510d` | 6.7 |
| analogue | 288 s, `183c5982` | 20 / 20 s, `ebd57f44` / `d8bf6b06` | 488 s, `0350095f` | 158 s, `ba38660f` | 15.8 |
| glacier (G 100) | 45 s, `21c5bf2b` | 13 / 13 s, `6001721b` / `766d45ec` | 1,605,032 rows (699 clean molecules), 17 s, `abf3b5c7` | 313,949 (682), 15 s, `d2686937` | 4.5 |
| poolstruct | 137 s, `2d6e7f52` | 20 / 20 s, `a8812651` / `fc9a8563` | 172 s, `f6124e54` | 162 s, `daa44ccf` | 7.0 |

- **GLACIER simulated nothing new**: every run found its 401,016 simulations cached (`build/rankers/scope500/logs/glacier_*.log`),
  as expected since the first 100 keys of each list are those of the 300 tables.
- **frag2's per-fold tables** for tier 2 and its regrouped lists (10 tables, 10 to 25 s each) cover the full tables
  exactly once, and only the three loss columns differ (`fold_tables_check_top500.json`, `rankers/folds.py check --top 500`).

## The rule, and its amendment

`rule.md`: the scope page's amended rule against the 300 counterpart on the GLACIER-clean dev molecules (board delta at
p2B 0.2 positive with its joint-bootstrap interval above zero; would-be A and class 1 each >= −0.03), two candidates. The
amendment of 4 November (the user's decision through the coordinator, committed before any stacked run): **one stacked
run and one candidate, B**, the structure-prior recipe at 500 (`combined3_regroup_top500_poolstruct`, scorers frag2
glacier analogue poolstruct) against `combined3_regroup_top300_poolstruct`; A, S1's recipe at 500, only if the poolstruct
kernel on Kaggle fails. The CASMI read's rule, `results/benchmark/casmi2022/scope500_rule.md`, is for an adopted
candidate only.

## Phase 2: the stacked run and the read

**The stacked run** (`rankers/stack.py --scorers frag2 glacier analogue poolstruct --keep-ids dev_glacier_clean.txt --top 500
--max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top500_poolstruct
--export --save-oof`; 686 s, peak 28.4 GB; `results/rankers/combined3_regroup_top500_poolstruct/stack.{json,md}`): tier 2
out of fold 0.4574 against the base's 0.4206; on the dev set class 1 (refs >= 1) 0.9129, would-be A 0.8417, plain
would-be B 0.7525, regrouped 0.6079 kept and 0.5831 resampled. The export is `build/rankers/scope500/models/rerank_model_combined3_regroup_top500_poolstruct.json`
(md5 `1647f3cdf2dcc60a09ee41a9cdf2842d`), moved out of `predict/` as unadopted.

**The read** (`rankers/scope.py compare`, `compare_top500.{json,md}`; the GLACIER-clean dev set: 485 molecules with a
reference spectrum, 379 would-be A, 230 would-be B, 220 regrouped):

| B at 500 minus | class 1, refs >= 1 | would-be A | would-be B, plain | regrouped, kept | regrouped, resampled | tier 2 oof plain 20/40/40 | tier 2 oof regrouped lists |
|---|---|---|---|---|---|---|---|
| **poolstruct at 300 (the rule's pair)** | −0.0020 [−0.0112, +0.0073] | −0.0053 [−0.0156, +0.0051] | −0.0064 [−0.0233, +0.0105] | +0.0027 [−0.0153, +0.0202] | +0.0014 [−0.0182, +0.0221] | +0.0035 [−0.0021, +0.0090] | −0.0148 [−0.0281, −0.0012] |
| S1 at 300 (information) | −0.0066 [−0.0164, +0.0028] | +0.0045 [−0.0054, +0.0151] | −0.0267 [−0.0480, −0.0079] | +0.0312 [+0.0092, +0.0535] | +0.0431 [+0.0204, +0.0675] | +0.0010 [−0.0054, +0.0076] | +0.0133 [+0.0030, +0.0249] |

| expected board delta, mean of kept and resampled | p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| B at 500 minus poolstruct at 300 | −0.0018 [−0.0059, +0.0019] | −0.0016 [−0.0060, +0.0027] | **−0.0014 [−0.0069, +0.0038]** | −0.0012 [−0.0080, +0.0053] |
| B at 500 minus S1 at 300 | −0.0000 [−0.0037, +0.0036] | +0.0037 [−0.0004, +0.0081] | +0.0074 [+0.0017, +0.0135] | +0.0111 [+0.0037, +0.0192] |

| the amended rule, B against poolstruct at 300 | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | −0.0014 [−0.0069, +0.0038] | **no** |
| would-be A >= −0.03 | −0.0053 | yes |
| class 1 (refs >= 1) >= −0.03 | −0.0020 | yes |

**Adopted: no.** The pair against S1 carries the structure prior's own gain (+0.0089 at 300 on the poolprior page,
+0.0074 here), not the scope's; the compare tool's verdict on that pair is recorded as information.

## What it says

- **Recall was not the binding constraint on the dev regrouped set.** Coverage rose from 0.901 to 0.931 and the regrouped
  MRR did not move: the answers at positions 301 to 500 of S4's order are placed low by the trees, which were trained
  mostly on answers near the top of S4's order (median first position 10 to 11 on the regrouped table). The tier-2
  regrouped lists out of fold read worse at 500 (−0.0148), consistent with 200 more decoys per list for the same answers.
- **The CASMI finding is a different question.** On CASMI's 182 new would-be-B molecules the answer is in none of S1's
  25 for 47 %. This page shows that widening the re-ranker's input from 300 to 500 does not convert reachable answers
  into rank; whether CASMI's missing answers are reachable at all (within S4's whole list, within the 5 ppm window, in the
  pool) was not measured here and is the diagnostic the coordinator's list names next. The CASMI read of this candidate
  was not made, by the rule (an adopted candidate only).
- **The Kaggle projection** for 400 molecules at N 500 from the scope page's per-candidate laptop costs times 6: frag2
  0.080 h, analogue 0.028 h, the fragment check 0.038 h, poolstruct 0.067 h (0.2 ms per new SMILES on 8 processes, the
  poolprior page), GLACIER unchanged at G 100, 1.655 h: about 1.87 h against 1.80 h at N 300, far inside the 9 h. Not
  used, since nothing is registered.

## The checks that were not due

Nothing was registered, so no skew check or end-to-end run was made. S1's and poolstruct's served lists are unchanged by
construction: the branch changes nothing under `predict/`, `clean/`, `benchmark/` or `ranker/` (`git diff main --stat`
on those paths is empty); its code is the pipeline script, the watchdog and the CASMI reads script under
`rankers/scope500/`, which the serving path never imports.

## Memory and time (`jobs.json`, `pipeline.log`)

Every job ran alone under `rankers/scope500/memory_watchdog.py` (5 s samples, kill above 36 GB of python resident set;
no job was killed): the table builds peaked at 27.9 to 32.4 GB, the stacked run at 28.4 GB, the compare at 16.1 GB, the
analogue scorer at 14.3 to 15.8 GB, every other scorer under 7.1 GB. The whole pipeline, tables to compare, took about
1.5 h of wall clock.

## Deviations and notes

- `benchmark/rerank_features.py --top` and `rankers/scope.py` write their records to the scope page's files
  (`results/rankers/scope/tables.json`, `caches.json`, `prefix_check.json`); those were copied to this directory as
  `*_top500.json` and the committed scope-300 files restored, so the 300 page is unchanged.
- The compare ran twice: the first run failed before writing anything because the pipeline named poolstruct's
  out-of-fold record under `build/rankers/scope/` where it lives under `build/rankers/poolprior/`; the fix was committed
  after the second run, so `compare_top500.md`'s code stamp reads `9c52c77-dirty`. The rule predates both runs.
- `PYTHON_CPU_COUNT` is inert on this venv's Python 3.12; every job was passed its process count explicitly.
- `rankers/scope500/casmi_reads.py` (the CASMI read of an adopted candidate, pairing against S1's and poolstruct's
  recorded reads) was written and compiles but was never run, since nothing was adopted. The suite passed after it was
  committed (504 passed, 6 skipped).
- Candidate A (S1's recipe at 500) was not trained, per the amendment; its stage `stack_A` stays in the pipeline script
  for the case the coordinator names.

## What is left

- The recall diagnostic on CASMI's missing would-be-B answers: where they sit in S4's whole list, the window and the pool.
- If the poolstruct kernel fails on Kaggle: `sh rankers/scope500_pipeline.sh stack_A`, then a compare of A against S1 at
  300 under `rule.md`.

## Review (4 November 2026, before the merge into main)

- **Phase 1's dev coverage table had no committed record** (the kept row is the scope page's `measure.json`, the others
  were nowhere). `rankers/scope500/coverage.py` (added in review; it reads the three tier-1 `_top500` tables of
  `build/merge/`, class 2, with the final slice's rows filtered out at the read) writes `coverage_top500.json`, which
  reproduces every count of the table: regrouped kept 188 / 209 / 216 of 232 within 100 / 300 / 500, resampled 182 / 207 /
  214, plain class 2 over the 2,146 dev molecules 1,953 / 1,970 within 300 / 500. The tables' md5s are in the record (their
  build times match `pipeline.log`). The median first position over the molecules with the answer in the table is 11 for
  both regrouped tables (the table above says 10 to 11 for the kept one). No reading, interval or decision changes.
- `rankers/scope500_pipeline.sh` still runs every job under `rankers/scope500/memory_watchdog.py` with a 36 GB kill; since
  4 November 2026 the watchdog only logs (`AGENTS.md`), so a rerun of a stage (for example `stack_A`) should pass a limit
  out of reach, as `rankers/isdb/run.sh` does.
- "What is left", first item: the recall diagnostic has since been made on main (`results/benchmark/casmi2022/README.md`,
  section 9).
