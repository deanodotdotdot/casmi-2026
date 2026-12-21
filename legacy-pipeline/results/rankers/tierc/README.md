# tierc: the multiplex structures as a third pool tier, read and submitted as a probe of class 3

> **Historical record of a completed experiment** (4 November 2026; marked at its integration into main on 5 November
> 2026). The current policy is [POLICY.md](../../../POLICY.md). The rule, the bar and the commands below were this
> experiment's own (the branch predates the policy). They are evidence, not standing instructions. The experiment memory is
> [experiments/tierc.md](../../../experiments/tierc.md). What changed at the integration (the variant is no longer
> registered; the serving checks on the integrated tree) is in the last section.

Branch `rankers-tierc`, from `class3-pool-probe` at `80d04b2` with `main` merged (`9715271`), 4 November 2026. The
class-3 pool probe (`results/rankers/class3pool/README.md`) found that the GNPS multiplex synthesis libraries' FILTERED
partitions hold 72,256 structures in the test's range that no pool row holds, and that they cover 690 of the 1,010
class-3 proxy answers. It designed tier C and its first read. This branch builds it, reads it on the benchmark, and
submits it once on Kaggle as the user's probe of the hidden test's class 3. The scripts are `rankers/tierc/`, the
outputs `build/rankers/tierc/`, the records this directory.

**In short** (written after the score; every number names its file below).

- **The table.** 72,256 structures of the GNPS multiplex synthesis libraries in the test's range in no pool row (1.9 MB,
  the dataset `mass-spec-tierc`). For the benchmark, 1,204 library-only twins are added.
- **The serving change.** A variant's `tier_c` block adds those rows to the 5 ppm window at factor 1.0, embedded on the
  fly, read by the trees as undocumented tier-A rows (`predict/merge.py` step 4b). The variant
  `merge_rerank_combined3_regroup_top300_poolstruct_tierc` is P plus tier C, with the same trees and scorers.
- **The dev read** (`read.json`):
  - class 3 over the dev set +0.1202 [+0.1086, +0.1320]. On the class-3 proxy (would-be 3) it is +0.2555, with 521
    answers within 25. This is an upper bound by construction: the proxy is the multiplex program itself;
  - the costs: class 1 -0.0009, would-be A -0.0015, would-be B -0.0147, regrouped -0.0109 and -0.0108;
  - the extended board at p3 0.3, p2B 0.2: **+0.0333 [+0.0290, +0.0370]** (+0.0739 with the would-be-3 term);
  - CASMI 2022's new molecules -0.0017 [-0.0052, +0.0008] (`casmi.json`).
- **The checks.** No cost breached the bar. The skew check found 0 molecules differing under classes 1, 2 and 3. The
  local dry run read MRR 1.0.
- **Kaggle.** Kernel v17, 7,008 s; submission 58005366, **public 0.401** against P's 0.404.
- **The reading.** The board sits within the 0.03 floor, at the costs-only expectation (-0.0028), so the hidden test's
  class 3 does not hold the multiplex program's products in numbers the board can see. Tier C is not kept.

## The rule (written and committed before any tier-1 read)

**One candidate.** `merge_rerank_combined3_regroup_top300_poolstruct_tierc` (P + C) against P
(`merge_rerank_combined3_regroup_top300_poolstruct`, kernel v16, public 0.404). P + C is P's variant unchanged (the trees
`predict/rerank_model_combined3_regroup_top300_poolstruct.json`, md5 `e6096eb05176ecee6cea62aab70e0080`; the scorers
frag2, glacier at G 100, analogue and poolstruct; S4's first 300, keep 350; no retraining) plus tier C. Tier C is the serving
table `tierc.parquet` (md5 `26433c32eb24fd6fc1210c778a20252d`, `table.json`): its rows within 5 ppm join the main window at
factor 1.0, are embedded on the fly and are read by the trees as undocumented tier-A rows (`predict/merge.py` step 4b). Nothing is
tuned on a tier-1 reading. Only the dev set is read (2,146 molecules; the final slice,
`benchmark/frozen/final_slice_t1.txt`, md5 `17a8b76f9649527754297aaee448260f`, never).

**The tables.** P + C's tables are built with tag `tierc` at scope 300 over the dev set
(`build/rankers/tierc/dev_ids.txt`), by `benchmark/rerank_features.py --tier-c build/rankers/tierc/tierc_benchmark.parquet`:
- `rerank_t1_top300_tierc` under class 1, class 2 and class 3;
- `rerank_t1_retier_top300_tierc` (the regrouped would-be B, counts kept);
- `rerank_t1_retier_resample_top300_tierc` (counts resampled).

P's four score tables are computed on all three (`rankers/score.py --tag tierc`; GLACIER on 4 threads with its default
cache). P's side is its recorded tables: `rerank_t1_top300`, `rerank_t1_retier_top300`, `rerank_t1_retier_resample_top300`
and their score tables. Both sides are read with P's export through `benchmark.merge_rerank.order_key` (one guess per
metric key).

Under class 3, P can propose neither the answer nor its aliases (both are forbidden), so P reads 0 for every molecule. This is
checked on P's served class-3 lists (`build/benchmark/submissions/merge_rerank_combined3_regroup_top300_poolstruct@poolAB_pp_t1_class3.csv`).
The benchmark's tier-C table is the serving table plus the 1,204 library-only twins (`table.json`). Under class 3 the twins
of the hidden answers stay. Under classes 1 and 2 every twin drops, so there the benchmark's table serves exactly the serving rows.

**The readings** (P + C minus P, paired, 95 % bootstrap intervals):
- class 3 over the dev set, and over its would-be 3 (1,010), would-be A (894) and would-be B (242);
- the costs:
  - class 1 over the molecules with a reference spectrum (refs >= 1);
  - class 2 over would-be A and over would-be B;
  - the regrouped would-be B, counts kept and counts resampled;
- the extended board 0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped, the mean of kept and resampled) + p3
  d(class 3 over the dev set):
  - at p3 0.1, 0.2, 0.3 and 0.37 and p2B 0, 0.1, 0.2 and 0.3;
  - with a joint bootstrap (`rankers.realistic.joint_bootstrap`, 1,000 resamples, seed 0);
  - the same with the would-be-3 group as the class-3 term, reported beside it;
- CASMI 2022's 392 new molecules: one served run of P + C through `predict/run.py`, paired against P's recorded served
  read (re-scored and checked equal first), logged in `results/benchmark/casmi2022/reads.log`. None of them is covered by
  tier C (`class3pool`), so this is pure cost.

**The benchmark's class-3 gain is an upper bound by construction.** Every covered proxy molecule has no reference
spectrum besides its own queries. The class-3 proxy is the multiplex program's products measured on timsTOF, and tier C is
that program's own structure list. The reading says how much of the program's chemistry its own list holds. It says
nothing about the hidden test's class 3; only the board can.

**The bar (the user's, 4 November 2026).** The submission goes ahead unless a cost breaches the bar:
- class 1, would-be A (class 2) and each regrouped reading (kept, resampled) at or above -0.03;
- CASMI's new molecules at or above -0.01.

Each is the paired difference's point estimate. Would-be B under class 2 is reported but is not part of the bar. A breach
is reported to the user before anything is uploaded. The board is reported, not judged.

**The checks (not readings).**
- **Classes 1 and 2 are unchanged by the twins.** The benchmark's table with nothing hidden holds exactly the serving
  table's rows. On a sample of dev molecules whose windows hold a twin, S4's lists from the two tables agree.
- **No drift in the rebuilt tables.** For the molecules whose main window holds no tier-C row, P's lists on the new
  tables equal those on P's tables.
- **The skew check.** P + C's end-to-end run over the dev set under classes 1, 2 and 3 (`benchmark/baselines.py`) against
  the tables read with P's export: 0 molecules differing.

## The table (`rankers/tierc/build_table.py`; `table.json`)

`rankers/tierc/build_table.py` (at `a9dc8d1`, 0.3 s) reads the probe's keyed structures
(`build/rankers/class3pool/structures_filtered_pool.parquet`, md5 `53206f9f68ec150fb7248bb2a95a805a`, written by
`rankers/class3pool/probe.py` at `b8838d1`: one row per metric key, with its representative SMILES, RDKit exact mass and
pool membership). It writes two tables in the pool's schema (`pool/build.py`):
- `molecule_key` is the metric key; then `smiles`, `exact_mass` and `tier` "C";
- `cid` is -1, the counts are 0 and every flag is False;
- `pool_key` is added, null except for the benchmark's twins;
- one row per metric key, sorted by exact mass, then by key.

| table | rows | bytes | md5 | what |
|---|---|---|---|---|
| `build/rankers/tierc/kaggle_dataset/tierc.parquet` (dataset `mass-spec-tierc`) | 72,256 | 1,865,319 | `26433c32eb24fd6fc1210c778a20252d` | the structures in range (157 to 1,159 Da) in no pool row, by metric key or InChIKey block |
| `build/rankers/tierc/tierc_benchmark.parquet` | 73,460 | 1,930,632 | `1e15cc133472fe3c71f60decea0a386b` | those plus the 1,204 in neither PubChem nor COCONUT whose pool row is a library-only tier-A row, each with `pool_key` (its own metric key for all 1,204) |

The counts are the probe's: 83,049 structures, 82,857 in range, 72,256 in no pool row and 73,460 in neither PubChem nor
COCONUT. Of the serving rows, 2,272 carry a formal charge: 793 +1, 5 +2, 743 -1, 729 -2 and 2 -3. Their exact mass is the
SMILES's, so a charged structure sits at its ion's mass, as the design says. The dataset directory also holds
`tierc_manifest.json`, the counts, sizes and md5s.

## The serving change (`predict/merge.py` step 4b; `tests/test_tierc.py`)

- **The block.** A variant's `tier_c` block (`{"table", "local", "factor"}`) gives its ranker side a `TierC`. The
  table is read whole: 1.9 MB, 72,256 rows. Its file is found by `predict.scorers.find_input`: the `local` directory on
  the laptop, `$KAGGLE_ROOT/input/**/mass-spec-tierc/tierc.parquet` in the kernel.
- **Where the rows go.** `MergeRanker.prepare` fingerprints and embeds the rows within `window_ppm` (5 ppm) of every
  molecule's mass, once (`tier_c_part`: the scorer's `fingerprints`, without a cache, and `embed_fingerprints`, through
  float16 as tier B). They join the main window only, with tier "C" and score = the adduct-weighted mean cosine times the
  factor (1.0). Their candidate key is `tc:` + the metric key, so it can never be a pool key: the benchmark's class 3
  forbids pool keys, and a tier-C twin must stay visible there.
- **In the order and the features.** S4's order takes them like any undocumented row: pop 0, z over the whole window
  with them in. The fill windows hold none. The fill is still computed only for windows of fewer than 350 candidates,
  and that count includes the tier-C rows. The re-ranker's features read a tier-C row as tier A (`tier_b` 0,
  `tier_factor` 1); the scorers see `tier_b` 0 too.
- **One guess per metric key** holds: `dedup_by_metric_key` reads the row's SMILES through `smiles_of`.
- **The duplicate rule.** A row whose `pool_key` is set and not in the side's hidden keys duplicates a pool row the
  run may propose, and is left out. The serving table has none. The benchmark's table, with nothing hidden, serves
  exactly the serving rows.
- **The variant's spec.** `side_spec` gains `("tier_c", factor)` only for a variant with the block, so every other
  variant's side and lists are as before. `rankers/regroup.py`'s `ResampleRanker` passes the main-window flag through.
- **The variant.** `merge_rerank_combined3_regroup_top300_poolstruct_tierc` (`rankers/tierc/register.py`) is registered
  right after P. It is P's variant unchanged (rerank block, trees, scorers, scope) plus the `tier_c` block (table
  `mass-spec-tierc/tierc.parquet`, local `build/rankers/tierc/kaggle_dataset`, factor 1.0) and the dataset
  `mass-spec-tierc` in its kaggle block.
- **Tests** (`tests/test_tierc.py`):
  - the parameter is inert when absent: no other variant has the block, a side without it reads no tier C, and a
    tier-C table without a row in the window leaves the windows and lists as they were;
  - a tier-C row within 5 ppm enters the main window under its `tc:` key with its score and is read as tier A by the
    features; a row at 6.7 ppm enters neither the window nor the fill;
  - a twin is left out unless its pool row is hidden, and then it is proposed while the forbidden pool row is not;
  - the block is read from its local directory;
  - the registration, and the built tables against their md5s.
- `tests/test_merge_method.py` and `tests/test_twostage.py` set the tier-C variant's spec and windows aside.

## The benchmark's tables (`rankers/tierc/tables.sh`; `tables.json`, `caches.json`, `check_twins.json`)

`benchmark/rerank_features.py --tier-c TABLE --tag tierc --top 300` builds merge_rerank's side with the tier-C table.
- With `class3` among `--conditions` (the plain table only), the class-3 condition:
  - its library mask hides every spectrum of the tier's molecules;
  - its library hits and S4's order forbid the tier's molecules and their aliases (2,928 keys,
    `benchmark.conditions.hidden_candidate_keys`);
  - its side is prepared a second time with those keys hidden from tier C's duplicate rule, so the twins of the hidden
    answers stay (72,946 rows: 690 of the 1,204 twins).
- Each condition's tier-C rows per main window are written to
  `build/rankers/tierc/tier_c_rows_<table>.parquet` for the no-drift check.
- `rankers/scope.py key_smiles` reads the `tc:` keys' SMILES from the benchmark's table. `rankers/score.py` scores a
  table's class-3 rows with class 2's library mask, which is class 3's.
- `benchmark/baselines.py` gains `--tier-c-table` (a tier-C variant's class 3 runs on a second side with the
  benchmark's table and the hidden keys), `--molecules`, `--out-dir` and `--results-dir`.

## The dev read (`rankers/tierc/read.py`; `read.json`, `read.md`)

`rankers/tierc/read.py` at `aa6122f` reads P's export on both sides over the 2,146 dev molecules (257 s, peak 11.4 GB);
the record's `-dirty` is this README's uncommitted sections. Every difference is P + C minus P, with a paired 95 %
bootstrap interval. P's side reproduces its recorded readings to the fourth decimal: class 1 0.8880, would-be A 0.8579,
would-be B 0.7607, regrouped 0.6148 and 0.5897, as `results/rankers/class3/read_c3.json` has them. P's served class-3 lists
hold no answer for any dev molecule.

| reading | n | P | P + C | difference [95 %] | windows with a tier-C row | molecules changed (gained / lost) |
|---|---|---|---|---|---|---|
| **class 3, dev set** | 2,146 | 0.0000 | 0.1202 | **+0.1202 [+0.1086, +0.1320]** | 1,393 | 521 (521 / 0) |
| class 3, would-be 3 | 1,010 | 0.0000 | 0.2555 | +0.2555 [+0.2352, +0.2768] | 780 | 521 (521 / 0) |
| class 3, would-be A | 894 | 0.0000 | 0.0000 | 0 | 475 | 0 |
| class 3, would-be B | 242 | 0.0000 | 0.0000 | 0 | 138 | 0 |
| class 1, refs >= 1 | 1,011 | 0.8880 | 0.8871 | -0.0009 [-0.0026, +0.0002] | 531 | 9 (5 / 4) |
| class 2, would-be A | 894 | 0.8579 | 0.8564 | -0.0015 [-0.0041, +0.0006] | 472 | 10 (3 / 7) |
| class 2, would-be B | 242 | 0.7607 | 0.7460 | -0.0147 [-0.0273, -0.0050] | 137 | 12 (1 / 11) |
| regrouped would-be B, counts kept | 232 | 0.6148 | 0.6039 | -0.0109 [-0.0204, -0.0032] | 134 | 17 (1 / 16) |
| regrouped would-be B, counts resampled | 232 | 0.5897 | 0.5789 | -0.0108 [-0.0212, -0.0027] | 134 | 16 (2 / 14) |

**The extended board**, 0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped, the mean of kept and resampled) + p3
d(class 3 over the dev set), joint bootstrap (1,000 resamples, seed 0):

| p3 \ p2B | 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| 0.1 | +0.0114 [+0.0099, +0.0128] | +0.0104 [+0.0085, +0.0119] | +0.0093 [+0.0067, +0.0113] | +0.0082 [+0.0047, +0.0108] |
| 0.2 | +0.0235 [+0.0209, +0.0259] | +0.0224 [+0.0196, +0.0248] | +0.0213 [+0.0179, +0.0242] | +0.0202 [+0.0160, +0.0236] |
| 0.3 | +0.0355 [+0.0318, +0.0390] | +0.0344 [+0.0306, +0.0379] | **+0.0333 [+0.0290, +0.0370]** | +0.0322 [+0.0273, +0.0364] |
| 0.37 | +0.0439 [+0.0394, +0.0483] | +0.0428 [+0.0382, +0.0471] | +0.0417 [+0.0367, +0.0461] | +0.0406 [+0.0352, +0.0454] |

With the would-be-3 group alone as the class-3 term (`expected_board_would_be_3_term`): **+0.0739 [+0.0671, +0.0815]** at
p3 0.3 and p2B 0.2, and +0.0228 to +0.0939 over the grid.

**Class 3 in detail.**
- Of the 1,010 would-be-3 answers, 690 have a tier-C twin. 578 of those twins lie within 5 ppm of the molecule's
  consensus mass; the other 112 fall outside the window by the measured precursor's error.
- 563 twins are among S4's first 300, at a median position of 5; 15 inside the window sit below position 300.
- After the trees, 521 are within 25, at a median rank of 3, and 163 are first.
- No would-be-A or would-be-B answer has a tier-C twin. They are PubChem or COCONUT rows, which the benchmark's table
  (in neither PubChem nor COCONUT) leaves out by its definition. Their class-3 readings are therefore 0 by construction.
  The probe's README expected them to include the 68 and 39 multiplex-covered molecules; under the design's table they
  do not.

**What the read says.**
- **The class-3 gain is an upper bound.** On the proxy, the program's own structure list ranks a covered answer within
  25 for 521 of 690 molecules. The ranker, the trees and the scorers sort a covered answer among its multiplex isomers
  far better than the random-order floor the probe set (0.121 to 0.331): the would-be-3 group reads 0.2555 over all 1,010,
  that is 0.374 per covered molecule. That says the pipeline can use such a pool. It says nothing about whether the
  hidden test holds the program's products, and nothing outside the program is covered (`class3pool`).
- **The cost is small and concentrated on tier B.** Class 1 and would-be A lose 0.001 to 0.002 (9 and 10 molecules
  change). Would-be B and the regrouped readings lose about 0.011 to 0.015 (11 to 16 molecules lose). Those answers are
  undocumented, as the tier-C rows are, and sit in the windows that gain a median of 1 and a p90 of 10.9 rows. In S4's
  order and the trees, a tier-C row competes with them on equal terms: pop 0 and tier_factor 1, against the tier-B
  answer's 0.6.

## CASMI 2022, pure cost (`rankers/tierc/casmi.sh`, `casmi_read.py`; `casmi.json`, `casmi.md`; logged in `reads.log`)

P + C served on the 496 molecules through `predict/run.py`, the way P's recorded read was made (257 s, peak 15.7 GB; 1,672
tier-C rows in the windows; 393 new GLACIER simulations). P's recorded served submission was re-scored and found equal
to its per-molecule file. One read, logged at 22:30:15Z.

| group | n | P | P + C | difference [95 %] | changed (gained / lost) |
|---|---|---|---|---|---|
| **new** | 392 | 0.3622 | 0.3605 | **-0.0017 [-0.0052, +0.0008]** | 21 (9 / 12) |
| new, would-be A | 202 | 0.4667 | 0.4630 | -0.0037 [-0.0102, +0.0005] | 12 (5 / 7) |
| new, would-be B | 182 | 0.2622 | 0.2627 | +0.0005 [-0.0011, +0.0029] | 9 (4 / 5) |
| new, would-be 3 | 8 | 0.0000 | 0.0000 | 0 | 0 |
| new, AnalytiCon | 363 | 0.3440 | 0.3422 | -0.0018 [-0.0052, +0.0009] | 21 (9 / 12) |
| new, eMolecules | 29 | 0.5905 | 0.5905 | 0 | 0 |
| in table (class 1 as served) | 105 | 0.8041 | 0.8045 | +0.0004 [+0.0000, +0.0012] | 1 (1 / 0) |

## The verdict against the bar

| cost | difference | floor | breach |
|---|---|---|---|
| class 1, refs >= 1 | -0.0009 | -0.03 | no |
| class 2, would-be A | -0.0015 | -0.03 | no |
| regrouped would-be B, counts kept | -0.0109 | -0.03 | no |
| regrouped would-be B, counts resampled | -0.0108 | -0.03 | no |
| CASMI 2022, new molecules | -0.0017 | -0.01 | no |

No cost breaches the bar, so the submission goes ahead as the user decided. Would-be B under class 2 (-0.0147), which
is outside the bar, is the largest cost.

## The checks

- **Classes 1 and 2 are unchanged by the twins** (`rankers/tierc/check_twins.py`, `check_twins.json`, 81 s, 15.4 GB).
  The benchmark's table with nothing hidden holds the serving table's 72,256 rows exactly: the same keys, masses and
  SMILES in the same order, all 1,204 twins left out. The sample is 785 dev molecules: the 745 whose 5 ppm window holds a
  twin's mass, and 40 others drawn with seed 0. On it, merge_rerank's side with each table gives the same main windows,
  fill windows and S4 order to 300 (0 differing; 679 of the 785 kept windows hold a tier-C row). Under classes 1 and 2
  the benchmark's table therefore reads exactly what serving reads.
- **No drift in the rebuilt tables** (`read.json`, `no_drift_check`). Under classes 1 and 2, the 809 dev molecules whose
  main window holds no tier-C row read the same first 25 on P + C's tables as on P's; so do the 98 such regrouped
  molecules, kept and resampled. Every difference in the read therefore comes from tier C's rows.
- **The skew check passes at 0 molecules differing** (`rankers/tierc/e2e.sh`, `skew.py`, `skew.json`; the run's files in
  `e2e/`). The run is P + C end to end over the dev set (`benchmark/baselines.py --molecules`, 792 s, peak 17.9 GB): the
  variant's own serving table under classes 1 and 2, the benchmark's table with the hidden keys under class 3. Its lists
  were compared with P + C's tables read with P's export, by reciprocal rank and by the 25 guesses' metric keys:
  - class 1: 0.6434 on both;
  - class 2: 0.6252 on both;
  - class 3: 0.1202 on both;
  - 0 of 2,146 molecules differ under each condition.

  The run's own score files (`e2e/*.scores.json`) score all 2,634 tier-1 answers, the 488 final-slice molecules unrun
  at 0. They are a consistency check, not a reading.

## Jobs, memory and time (`logs/pipeline.log`; each job's 5 s memory trace in `logs/memory_<job>.log`, log only, nothing killed)

All jobs ran on the laptop (16 cores, 48 GB). Another agent's jobs shared the machine during the dry run.

| job | seconds | peak of the job's process tree |
|---|---|---|
| the tier-C tables (`build_table.py`) | 0.3 | under 1 GB (not traced) |
| smoke tables (40 molecules) | 50 | 18.4 GB |
| tier 1's tables: plain under 3 conditions, and the re-tiered (12 processes) | 252 | 16.7 GB |
| the resample table | 40 | 18.8 GB |
| metric keys | 10 | 4.7 GB |
| the twins check | 81 | 15.4 GB |
| GLACIER presimulation: 5,878 new of 201,285 pairs, 3 x 4 threads, 15.2 ms each wall | 101 | 6.3 GB |
| score tables: poolstruct (plain, re-tiered, resample) | 71, 10, 11 | 4.6, 3.5, 3.5 GB |
| score tables: frag2 | 146, 15, 15 | 3.5, 0.6, 0.6 GB |
| score tables: analogue | 127, 20, 20 | 15.4, 15.2, 15.3 GB |
| score tables: glacier (all simulations cached) | 51, 20, 20 | 4.1, 3.5, 3.5 GB |
| the dev read | 257 | 11.4 GB |
| CASMI served run (496 molecules) | 257 | 15.7 GB |
| end to end over the dev set, classes 3, 1, 2 (6 processes) | 792 | 17.9 GB |
| the skew check | 90 | 6.5 GB |
| the local dry run (`PYTHON_CPU_COUNT=4`) | 1,078 | 19.8 GB |

## Deviations, choices and notes

- **The benchmark's table is the brief's: the 72,256 serving rows plus the 1,204 library-only twins.** The probe's design
  defines it by "in neither PubChem nor COCONUT". The 68 would-be-A and 39 would-be-B molecules that the multiplex
  libraries cover are PubChem or COCONUT rows, so they have no tier-C twin. Their class-3 readings are 0 by construction,
  not a measurement. The probe's README said those readings "include 68 and 39 molecules that tier C itself holds"; under
  the design's table they do not.
- **The forbidden pool rows stay in the window under class 3.** They remain in the window's statistics (z, window size,
  formula groups), and only the lists drop them, as in every class-3 reading of the pipeline. The class-3 side differs
  from the class-1/2 side only in tier C's twins.
- **Windows near 350 rows can lose their fill.** The fill is computed for windows of fewer than 350 candidates, a count
  that includes the tier-C rows. On the dev set, 397 molecules get a fill window under class 3 and 403 under classes 1
  and 2. Serving does the same, so the tables and serving agree (the skew check). A window that size lists 300 keys
  before reaching any fill.
- **112 of the 690 covered proxy answers** have a twin more than 5 ppm from the molecule's consensus mass, set by the
  measured precursors, so tier C cannot reach them.
- **The class-3 condition joins the tables only through tier C's builds.** It enters `benchmark/rerank_features.py
  --tier-c` and `rankers/score.py` (class 2's library mask). The shared readers' condition tuple is unchanged:
  `rankers/tierc/read.py` and `skew.py` extend `benchmark.merge_rerank.CONDITIONS` in their own process only.
  `rankers/skew.py` reads the five conditions of before over all of tier 1, so the skew check is this branch's own
  script, over the dev set.
- **The end-to-end run covered the dev set only** (`--molecules`): the final slice was never run. Its score files score
  the 488 absent molecules at 0.
- **GLACIER's new simulations were made by `rankers/scope.py presimulate`** (3 workers of 4 threads, appended to the
  default cache, as the b75 tables were). The 60 recomputed cached simulations matched exactly. Every score table then
  found its simulations cached.
- **Records stamped `-dirty`.** `tables.json` is stamped `88f701b-dirty`: the build's code was committed at `88f701b`,
  and the dirty files were the then-uncommitted `rankers/tierc/` scripts. `read.json` (`aa6122f-dirty`) and the dry run
  (`25e777a-dirty`) were dirty only in this README.
- **The variant's submission string was rewritten after the read**, to carry its readings (`submission_string.txt`,
  `rankers/tierc/register.py`). The trees, scorers and block are as registered at `ffdfb59`.
- **Another agent's job shared the laptop during the dry run** (`rankers/perf/serve.py`, about 9.4 GB). The dry run's
  seconds are not a clean timing.
- **The session was cut off** by a dropped connection after the skew check had finished. Its files
  (`skew.json`, `e2e/`) were complete and are committed as they were written: 0 differing in each condition.

## Kaggle (`results/kaggle/README.md`, "The reading of 4 November 2026 (P + tier C ...)"; `results/kaggle/v17/`, `tierc_attempts/`)

- **The lock and the uploads.** Under the lock (`rankers/kaggle_lock.py`, owner `rankers-tierc`):
  - `build-code` at `25e777a`;
  - the local dry run: MRR 1.0 on the placeholder, 1,078 s on 4 CPUs, peak 19.8 GB, 1,361 tier-C rows;
  - `upload --code`, `mass-spec-code` version 10;
  - `upload --dir build/rankers/tierc/kaggle_dataset --slug mass-spec-tierc`, version 1, 44 s.
- **The kernel.** Version 17, pushed at 23:40:16 UTC, ran 7,008 s by the notebook's timer. It found
  `/kaggle/input/mass-spec-tierc/tierc.parquet` and read 1,361 tier-C rows in 1.3 s. GLACIER ran 37,563 simulations at
  131.7 ms each. The submission was valid (400 molecules, 25 guesses each), with MRR 1.0 on the placeholder. Its first
  guesses equal the dry run's for all 400 molecules, and 253 of its lists equal the dry run's.
- **The submission.** One submission, 58005366, made at 01:41:51 UTC after the kernel's log showed the valid
  400-molecule submission. **Public score 0.401** against P's 0.404: **-0.003**.
- **The reading.** The board sits within the 0.03 floor of P, at the costs-only expectation (-0.0028), so the hidden
  test does not hold the multiplex program's products in numbers the board can see. The benchmark's +0.0333 at p3 0.3
  was its upper bound, and the test's class 3 is not that proxy. Tier C is not kept, and the ALL partitions are not
  worth building.

## Integration into main (5 November 2026, lab assignment `tierc`, branch `lab/tierc`)

- **No textual conflicts.** perf-serving's metric-key prefetch and fragment memo read `side.smiles_of`, which includes the
  tier-C SMILES.
- **The variant is not registered on main.** `champion.json` pins `predict/merge_params.json` whole. With the
  registration, `lab doctor` failed ("champion:parameters: hash mismatch"), and an unadopted variant does not justify a
  champion change. `rankers/tierc/register.py` writes the submitted variant, equal to `results/kaggle/v17/timing.json`'s
  `variant` (`tests/test_tierc.py`), in a private worktree only. `submission_string.txt` now states the probe and its
  score; the string as submitted stays in `v17/timing.json`.
- **`lab evaluate` cannot read P + C.** The suite holds one candidate table set for both sides and no class 3; the
  readings above remain the evidence (`experiments/tierc.md`).
- **The champion's lists are unchanged on the integrated tree.** The checks ran against main `891f762`, with the local
  settings of `rankers/README.md`'s performance procedure, outputs in the assignment's private `build/lab/verify/`:
  - the 40-molecule subset: 40 of 40 lists identical, submissions byte-identical;
  - the full placeholder: 400 of 400 identical, byte-identical, placeholder MRR 1.0 on both.

  The tier-1 skew check was stopped unfinished on the user's instruction.
