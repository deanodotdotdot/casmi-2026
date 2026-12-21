# A wider candidate scope for the re-ranker and its scorers (2 November 2026)

Branch `rankers-scope`, from `main` at `e6ef354`. Plan item 2 of `docs/handoff/rankers_review_handoff.md` (section 6): the
re-ranker re-orders S4's first 100 keys, its scorers see those 100, and GLACIER simulates only the same-formula groups
among the first 40; answers S4 ranks lower, mostly tier-B and undocumented ones, can never be placed. This page measures
the coverage and the cost of a wider scope, chooses the scope N (S4's first N keys) and GLACIER's scope G by a rule
written before the measurement, builds the tables at that scope and reads the combined3 recipe on them against the same
recipe at TOP 100.

**In short.** The rule chose **N = 300** (209 of the 232 dev regrouped would-be-B answers within S4's first 300, 0.901,
against 0.810 at 100) and **G = 100** (GLACIER at 200 would take 3.3 h on Kaggle). At that scope both combined3 recipes
gain on the regrouped reading against their TOP-100 counterparts (plain +0.0606 [+0.0396, +0.0843], regrouped training
+0.0408 [+0.0178, +0.0668]) with would-be A and class 1 within 0.01, and the expected board delta at p2B 0.2 is
+0.0120 [+0.0059, +0.0183] and +0.0112 [+0.0048, +0.0176]: **both are adopted** under the user's amended rule and are
registered as `merge_rerank_combined3_top300` and `merge_rerank_combined3_regroup_top300`. The skew check finds 0
molecules differing; the kernel is projected at 1.55 to 1.84 hours on Kaggle's 4 CPUs (the limit is 9).

**Review (3 November 2026; "Review", below).** R0 and R1 differ from S0 and S1 in more than the scope (the 400-round
cap, the tier-2 tables of before the twin rule). Against main's TOP-100 twins at the same 800-round cap and tables (C0
`combined3_plain_800`, C1 `combined3_regroup_resample_800`; `review_scope_only.md`), S1's gain stands (S1 − C1 +0.0111
[+0.0050, +0.0177] at p2B 0.2) but S0's does not (S0 − C0 +0.0015 [−0.0038, +0.0072]): S0 − R0's +0.0120 is mostly
C0 − R0 (+0.0105), the cap and the table rebuild. The adoptions followed the amended rule as written (the pairs it
names); this is for the choice of a submission. Against the shipped combined3 (`candidates_vs_combined3.md`): C2
+0.0283, S0 +0.0120, S1 +0.0362 at p2B 0.2.

## Phase 1: the rule (written before any coverage or cost was computed)

Definitions, all on the dev set (tier 1 without `benchmark/frozen/final_slice_t1.txt`, md5
`17a8b76f9649527754297aaee448260f`; the slice is never read):

- **Coverage c(N)**: among the dev molecules of the regrouped would-be-B table (tier 1's would-be-B molecules with their
  answer moved to tier B, `MergeRanker(retier=...)`, as `build/merge/rerank_t1_retier.parquet`), the share whose first
  accepted answer is within S4's first N keys of the regrouped list. The same is reported over all dev would-be-B
  molecules (those without regrouped rows count as out of scope) and, on the plain lists, over the dev would-be-A and
  would-be-B molecules, for N in {100, 150, 200, 300, 500} and for the whole list without the fill window (every candidate
  of the 5 ppm tier-B window and the 10 ppm tier-A window, and the library hits).
- **Kaggle time of the scorers** for 400 molecules on Kaggle's 4 CPUs: frag2's and analogue's laptop seconds per
  candidate (measured on a sample at 4 processes, the difference between scoring each molecule's first 500 and first 100
  keys with fresh scorers, divided by the extra candidates), times 6 (Kaggle against the laptop, `results/rankers/glacier/README.md`),
  times 400 N candidates (400 times the larger of the dev mean list length and the placeholder kernel's tier-B rows
  per molecule for the whole list); plus GLACIER's time T_G.
- **GLACIER's time T_G** for 400 molecules: the simulations needed when GLACIER covers the same-formula groups among the
  first G keys (the chosen candidates times the distinct simulated adducts of each molecule's comparable spectra, one
  simulation per distinct (SMILES, adduct)), times 129 ms (the kernel's v13 rate). The count is the larger of (a) the
  dev would-be-A and -B class-2 lists' simulations per molecule times 400 and (b) the combined3 kernel's 14,921
  simulations at G = 40 (`results/kaggle/v14/log.txt`) times the ratio of (a) at G to (a) at 40.
- **The choice.**
  - G is the largest of {40, 100, 200}, not above N, whose T_G is under 3 hours.
  - N is the smallest of {100, 150, 200, 300, 500, the whole list} with c(N) >= 0.90 and frag2 + analogue + T_G under
    5 hours, G chosen for that N.
  - If no N reaches 0.90 under the budget, N is the largest under it, and this page says so.

## Phase 1: the measurement

**The tables.** `benchmark/rerank_features.py --tiers 1 --top 0 --positions-only --conditions class2 --molecules
build/rankers/scope/measure/dev_AB.txt --out-dir build/rankers/scope/measure --processes 12` (459 s; record
`measure_tables.json`): S4's whole class-2 list of the 1,136 dev would-be-A and -B molecules (5,009,557 rows) and of
the 232 dev molecules of the regrouped table (883,539 rows), with the labels and each row's provenance (window, fill,
library hit) but no features. `--top 0` keeps every window candidate and computes the fill only below 550 window
candidates, where TOP 500 has it, so the first N rows of these lists are S4's first N for every N up to 500: their first
100 equal the shipped tables' (`build/merge/rerank_t1.parquet`, class 2, and `rerank_t1_retier.parquet`) for all 1,136
and all 232 molecules (`measure.json`, `first_100_against_the_top100_tables`). The readings are `rankers/scope.py
measure --processes 4` (`measure.json`).

**Coverage** (`measure.json`, `coverage`): molecules whose first accepted answer is within S4's first N, dev set.

| set | n | 100 | 150 | 200 | 300 | 500 | whole list (no fill) | with the fill |
|---|---|---|---|---|---|---|---|---|
| **regrouped would-be B (the rule's set)** | 232 | 188 (0.810) | 195 (0.841) | 200 (0.862) | **209 (0.901)** | 216 (0.931) | 222 (0.957) | 226 (0.974) |
| regrouped, over all dev would-be B | 242 | 0.777 | 0.806 | 0.826 | 0.864 | 0.893 | 0.917 | 0.934 |
| plain would-be A | 894 | 865 (0.968) | 867 (0.970) | 868 (0.971) | 869 (0.972) | 869 (0.972) | 871 (0.974) | 871 (0.974) |
| plain would-be B | 242 | 226 (0.934) | 227 (0.938) | 229 (0.946) | 230 (0.950) | 230 (0.950) | 232 (0.959) | 232 (0.959) |

The regrouped answers' median first position is 12, the plain ones' 1. The dev lists hold 4,350.5 candidates on average
without the fill (median 3,144.5); the combined3 kernel's 400 molecules had 6,983.3 tier-B rows each within 5 ppm
(`results/kaggle/v14/timing.json`), which the whole-list projection uses.

**GLACIER's scope** (`measure.json`, `glacier_scope`): the plain dev would-be-A and -B class-2 lists (1,136 molecules,
1,123 with a spectrum GLACIER simulates) and the regrouped ones (232).

| G | simulations (plain A+B) | per molecule | answers within G in a simulated group (plain) | regrouped: simulations | answers in a simulated group (of 232) | answer's group size, median (regrouped) |
|---|---|---|---|---|---|---|
| 40 | 51,676 | 45.49 | 1,053 | 11,498 | 155 | 29 |
| 100 | 131,143 | 115.44 | 1,068 | 29,378 | 187 | 67 |
| 200 | 263,938 | 232.34 | 1,077 | 59,072 | 199 | 121.5 |
| 300 | 395,875 | 348.48 | 1,080 | 88,404 | 208 | 166 |
| 500 | 653,788 | 575.52 | 1,080 | 145,597 | 215 | 226.5 |

**Costs on this laptop** (`measure.json`, `timing`; 40 seeded dev molecules, 4 processes, fresh caches, their first
100 keys (4,000 candidates) against their first 500 (19,052)): frag2 1.52 s against 5.11 s, **0.239 ms per extra
candidate**; analogue 2.35 s against 3.63 s, **0.085 ms** (its search, 1.6 s, is per molecule and does not grow);
`predict/fragments.py`'s check (S5's own fragment features) 0.94 s against 2.64 s, 0.113 ms. GLACIER: **24.8 ms per
simulation on 4 threads and 29.8 ms on 12** (120 uncached simulations each): more threads are slower at batch 1, so every
GLACIER run below uses 4 threads. The existing manifests agree: frag2 fragmented 271,453 tier-2 structures in 36.5 s
on 4 processes (`build/rankers/frag2/scores_t2.json`), 0.54 ms per structure per process.

**The Kaggle projection** for 400 molecules (`measure.json`, `projection`; 6x the laptop per candidate, 129 ms per
simulation):

| | frag2 (h) | analogue (h) | GLACIER at the rule's G (h) | the three (h) | coverage | under 5 h, >= 0.90 |
|---|---|---|---|---|---|---|
| N = 100 | 0.016 | 0.006 | 1.655 (G 100) | 1.677 | 0.810 | yes, no |
| N = 150 | 0.024 | 0.009 | 1.655 (G 100) | 1.688 | 0.841 | yes, no |
| N = 200 | 0.032 | 0.011 | 1.655 (G 100) | 1.698 | 0.862 | yes, no |
| **N = 300** | 0.048 | 0.017 | 1.655 (G 100) | **1.720** | **0.901** | **yes, yes** |
| N = 500 | 0.080 | 0.028 | 1.655 (G 100) | 1.763 | 0.931 | yes, yes |
| whole list | 1.110 | 0.396 | 1.655 (G 100) | 3.161 | 0.957 | yes, yes |

GLACIER's simulations for 400 molecules: (a) the dev lists' rate times 400, (b) the kernel's 14,921 at G 40 scaled by
(a)'s growth; (a) is the larger at every G: 18,196 at G 40 (0.65 h), 46,176 at G 100 (**1.655 h**), 92,936 at G 200
(**3.33 h**), 139,392 at G 300 (5.0 h). (The predict/fragments.py check, not one of the rule's three, adds 0.023 h at
N 300.)

**The rule, evaluated.** G: 1.655 h at 100 and 3.33 h at 200, so **G = 100**. N: c(N) reaches 0.90 first at 300
(209 of 232, 0.9009; 208 would have been 0.8966), whose time is 1.72 h, so **N = 300**, keep 350 and the fill below 350
window candidates. GLACIER at G 100 places 187 of the 232 regrouped answers in a simulated group against 155 at 40.

## Phase 2: the rule of the read (written before any model was trained at N = 300)

Two runs on the tables at N = 300 with GLACIER at G = 100, each the regroup branch's recipe
(`results/rankers/regroup/README.md`) with the scope and an 800-round cap (`rankers/stack.py --top 300 --max-rounds 800`;
S5's setting, rank:ndcg, 2:1, variant A, depth 4, min_child_weight 10; combined3's scorers frag2, glacier and
analogue; trained on the GLACIER-clean molecules, `build/rankers/regroup/dev_glacier_clean.txt`):

| run | label | regrouped rows | paired against (TOP 100, exported on main) |
|---|---|---|---|
| S0 | `combined3_top300` | none (read out of fold only, `--retier-eval resample`) | R0 `combined3_plain_dev` |
| S1 | `combined3_regroup_top300` | `--retier-train resample --retier-weight-share 0.20` | R1 `combined3_regroup` |

The read: `rankers/scope.py compare`, each model on its own scope's tier-1 tables (S0 and S1 on the `_top300` tables,
R0 and R1 on `build/merge/rerank_t1.parquet` and `rerank_t1_retier.parquet`), paired by molecule over the same dev
molecules (the GLACIER-clean dev set: tier 1 without the final slice), with the realistic readings of
`rankers/realistic.py`. **A wider-scope variant is adopted if, against its TOP-100 counterpart:**

1. the regrouped would-be-B class 2 gains at least +0.03, with the 95 % paired bootstrap interval excluding zero;
2. would-be-A class 2 loses no more than 0.01 (difference >= -0.01);
3. class 1 over the molecules with a reference spectrum (refs >= 1) loses no more than 0.01 (difference >= -0.01).

Each adopted run is registered (`merge_rerank_combined3_top300`, `merge_rerank_combined3_regroup_top300`, combined3's
kaggle block, `top` 300, `keep` 350, `scorer_extra.glacier_top_positions` 100) and goes through the skew check. Also
read, not part of the rule: the expected board delta, the plain would-be-B line, tier 2 out of fold, and, since branch
`rankers-regroup2` has built `build/merge/rerank_t1_retier_resample.parquet` (tier 1's regrouped table with the counts
resampled), the same pairs on that table and its `_top300` version.

Known differences between a pair besides the scope, recorded rather than removed: the 800-round cap against R0/R1's 400;
the tier-2 tables rebuilt under the twin rule after R0/R1 were trained (`results/benchmark/hygiene/README.md`, F2);
XGBoost on 12 threads against 4; GLACIER at G 100 against 40 (part of the scope).

**Amendment (2 November 2026, 23:28 EST, the user's decision through the coordinator; written before any model was
trained at N = 300 and before the read it governs).** Small losses on would-be A and class 1 are acceptable. The rule
above is replaced by: a wider-scope variant is adopted if, against the same recipe at TOP 100 on the same dev molecules,

1. its expected board delta at p2B = 0.2, 0.19 d(class 1, refs >= 1) + 0.28 d(class 2, would-be A) + 0.2 d(regrouped),
   is positive with its joint-bootstrap 95 % interval above zero, the regrouped term being the per-molecule mean of the
   differences on the kept and the resampled tier-1 regrouped tables (both exist at both scopes:
   `rerank_t1_retier[_top300].parquet` and `rerank_t1_retier_resample[_top300].parquet`), and
2. would-be-A class 2 >= -0.03 and class 1 (refs >= 1) >= -0.03.

The deltas at p2B 0, 0.1, 0.2 and 0.3 are reported with their intervals, for the kept table, the resampled one and their
mean. The first rule's verdict is reported beside it for the record; the amended rule decides.

## Phase 2: what was built (N = 300, G = 100)

Every command is a stage of `rankers/scope_phase2.sh 300 100 <stage>` (run as a copy, `build/rankers/scope/run_phase2.sh`),
on 12 processes (the cap raised by the user for this phase) and GLACIER on its 4 threads; the stage times are in
`phase2_N300.log` (a copy of build/rankers/scope/logs/phase2_N300.log; each stage's own log beside it). All tier-B
embeddings of the tables below were computed on 12 torch threads (torch's default on this laptop, which the shipped
tier-1 table's build also used; the shipped tier-2 table was built on 4).

**The candidate tables** (`benchmark/rerank_features.py --top 300`; record `tables.json`, md5s `tables_md5.txt`):

| table | molecules | rows | answer in the first 100 / the table / the first 25 (class 2) | seconds |
|---|---|---|---|---|
| `build/merge/rerank_t1_top300.parquet` | 2,634 | 3,858,335 | 2,382 / 2,422 / 2,298 | 437 |
| `rerank_t1_retier_top300.parquet` (kept counts) | 334 | 98,908 | 269 / 295 / 201 | 46 |
| `rerank_t1_retier_resample_top300.parquet` (counts resampled) | 334 | 98,908 | 262 / 294 / 197 | 53 |
| `rerank_t2_top300.parquet` | 3,172 | 4,639,949 | 3,038 / 3,063 / 2,914 | 559 |
| `rerank_t2_retier_resample_top300.parquet` | 3,077 | 901,835 | 2,169 / 2,706 / 1,245 | 260 |

- **The per-condition timing check** (the coordinator's, before any full rebuild): on 200 tier-2 molecules
  (`timing_t2_200.json`) the hits-and-orders stage took 2.55 s under class1, 1.90, 2.04 and 2.00 s under the k
  conditions and 1.74 s under class2; on the full builds 12.5 / 9.7 / 10.1 / 9.8 / 8.3 s (tier 1) and 26.5 / 22.4 / 23.5
  / 25.1 / 21.6 s (tier 2), almost all of it `library_hits` (`tables.json`, `conditions_s`). No k condition is slower
  than class1, so the hygiene rebuild's 1,107 to 1,998 s were the machine's load, as its builder thought.
- **The prefix check** (`rankers/scope.py prefix-check`; `prefix_check.json`): the first 100 rows of each `_top300` table
  against the TOP-100 table: tier 1 (1,313,002 rows) and its regrouped table (33,400) have the same keys in the same order,
  the same labels and identical features except 44 tier-B rows' scores (at most 6e-8, and the window z of 484 rows at
  most 4.9e-7); tier 2 (1,577,538 rows) has one molecule where 10 positions differ (a near tie swapped by the tier-B
  embeddings' float noise: the shipped tier-2 table was built on 4 torch threads), its fragment features with it, and the
  window z of 493,787 rows within 2.3e-5.
- **Tier 1's resampled regrouped table**: `--t1-resample` (`rankers.scope.t1_retier_map`, the rule of branch
  `rankers-regroup2`) at `--top 100` reproduces that branch's `build/merge/rerank_t1_retier_resample.parquet` in every
  row and column (`check_t1_resample_top100.json`); the `_top300` version is built the same way.
- **The caches**: the shared ones were read only. The fragment masses and GLACIER's simulations were seeded into
  build/rankers/scope/ by hard links (`caches.json`, `seed`: 10 and 187 parts); the metric keys and compositions the
  shared key cache and benchmark/aliases.py's parts lacked (1,755,116 for the measurement, then 82,560 for tier 1,
  152,238 for tier 2 and 118 for the regrouped tables) went to build/rankers/scope/key_cache/; no tier-B fingerprint was
  missing. `build/rankers/scope/candidate_metric_keys.parquet` holds the shared file's 475,102 candidate keys plus the
  912,574 of the `_top300` tables (`caches.json`, `metric_keys`), and every reading of a `_top300` table uses it
  (`rankers.scope.use_metric_keys`).

**The score tables** (`rankers/score.py --top 300`; `score_tables.json` holds each table's path, md5, rows and seconds):

| scorer | t1 | t1 regrouped (kept / resampled) | t2 | t2 regrouped (resample) | fold tables |
|---|---|---|---|---|---|
| frag2 | 3,858,335 rows, 426 s | 98,908 each, 16 / 14 s | 4,639,949, 617 s | 901,835, 152 s | 5 + 5 (t2 and its regrouped lists), 130 s and 32 s each |
| analogue | 588 s | 25 / 25 s | 1,043 s | 244 s | |
| glacier (G 100) | 45 s | 13 / 13 s | 996,532 rows (699 GLACIER-clean molecules), 16 s | 194,849 (682), 15 s | |

The frag2 fold tables cover the 4,639,949 and 901,835 rows exactly once, and only `frag2_loss_nb`, `_rank` and `_gap`
differ from the full tables (`fold_tables_check_top300.json`; at most 0.78 for `frag2_loss_nb`, as in the hygiene
check). GLACIER's new simulations were made beforehand by `rankers/scope.py presimulate` (`caches.json`, `presimulate`):
302,137 (SMILES, adduct) pairs over the five tables at G 100 (tier 2 restricted to the GLACIER-clean molecules),
126,814 already cached, 175,323 simulated in 2,272 s on 3 processes of 4 threads (13.0 ms wall each); every score table
then found all its simulations cached (397,368 in the cache).

## Phase 2: the stacked runs and the read

| run | tier 2 (molecules; regrouped lists) | tier-2 out of fold 20/40/40, stacked (base) | regrouped lists out of fold, class 2 | rounds, stacked (base); fold rounds | seconds |
|---|---|---|---|---|---|
| S0 `combined3_top300` | 699; 682 read only | 0.4618 (0.4168) | 0.1576 | 726 (364); 333, 682, 626, 800, 218 | 344 |
| S1 `combined3_regroup_top300` | 699; 682 trained on | 0.4565 (0.4178) | 0.3509 | 328 (470); 312, 550, 733, 513, 471 | 299 |
| R0 `combined3_plain_dev` (main, TOP 100) | 699; 682 read only | 0.4561 (0.4227) | 0.1440 | 321 (400) | 104 |
| R1 `combined3_regroup` (main, TOP 100) | 699; 682 trained on | 0.4543 (0.4215) | 0.3182 | 399 (392) | 129 |

(`results/rankers/<label>/stack.json`; R0 and R1 on the tier-2 tables of before the twin rule and the 400-round cap,
S0 and S1 on the `_top300` tables at the 800-round cap: the tier-2 lines are not paired readings. One of S0's folds
reached the cap of 800.) The tier-1 read, `rankers/scope.py compare` over the GLACIER-clean dev molecules
(`compare_top300.json` and `.md`; 485 with a reference spectrum, 379 would-be A, 230 would-be B, 220 regrouped):

| paired difference [95 %] | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped (kept) | regrouped (resampled) |
|---|---|---|---|---|---|
| **S0 - R0** | -0.0044 [-0.0139, +0.0050] | -0.0032 [-0.0151, +0.0093] | +0.0032 [-0.0146, +0.0220] | **+0.0606 [+0.0396, +0.0843]** | +0.0773 [+0.0513, +0.1025] |
| **S1 - R1** | +0.0009 [-0.0078, +0.0097] | +0.0082 [-0.0042, +0.0203] | +0.0197 [+0.0035, +0.0377] | **+0.0408 [+0.0178, +0.0668]** | +0.0461 [+0.0241, +0.0717] |
| S1 - R0 (for information) | -0.0065 [-0.0166, +0.0042] | -0.0156 [-0.0309, +0.0000] | -0.0360 [-0.0593, -0.0124] | +0.2024 [+0.1693, +0.2398] | +0.2156 [+0.1806, +0.2543] |

MRR@25: S0 0.9216 / 0.8496 / 0.8184 / 0.4349 (kept) / 0.4017 (resampled) against R0 0.9260 / 0.8529 / 0.8152 / 0.3744 /
0.3244; S1 0.9195 / 0.8373 / 0.7792 / 0.5767 / 0.5400 against R1 0.9186 / 0.8290 / 0.7595 / 0.5359 / 0.4939.

**The expected board delta** (0.19 class 1 + 0.28 would-be A + p2B regrouped, the regrouped term the mean of the kept
and resampled tables; joint bootstrap):

| | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| S0 - R0 | -0.0017 [-0.0060, +0.0021] | +0.0052 [+0.0004, +0.0099] | **+0.0120 [+0.0059, +0.0183]** | +0.0189 [+0.0107, +0.0269] |
| S1 - R1 | +0.0025 [-0.0019, +0.0064] | +0.0068 [+0.0020, +0.0116] | **+0.0112 [+0.0048, +0.0176]** | +0.0155 [+0.0073, +0.0239] |
| S1 - R0 | -0.0056 [-0.0109, -0.0008] | +0.0153 [+0.0083, +0.0213] | +0.0362 [+0.0266, +0.0448] | +0.0571 [+0.0443, +0.0688] |

(On the kept table alone: S0 - R0 +0.0104 [+0.0044, +0.0165] at 0.2, S1 - R1 +0.0106 [+0.0043, +0.0173]; on the
resampled one +0.0137 and +0.0117; `compare_top300.md`.)

**The rule, evaluated.** Amended rule (it decides): S0 - R0 board at 0.2 +0.0120 with the interval above zero, would-be
A -0.0032 and class 1 -0.0044, both above -0.03; S1 - R1 +0.0112 above zero, +0.0082 and +0.0009. **Both wider-scope
variants are adopted.** The first rule holds too (regrouped +0.0606 and +0.0408 with the intervals above zero, would-be
A and class 1 within 0.01). Registered: `merge_rerank_combined3_top300` and `merge_rerank_combined3_regroup_top300`
(`predict/merge_params.json`: combined3's settings and kaggle block, `top` 300, `keep` 350,
`scorer_extra.glacier_top_positions` 100; models `predict/rerank_model_combined3[_regroup]_top300.json`).

What the gain is made of (see the review below: for S0 most of the gain over R0 is the cap and the table rebuild, not
the scope): at TOP 100 no order could place the 21 regrouped dev answers between positions 101 and 300
(`measure.json`: 188 of 232 in the first 100 against 209 in the first 300), and GLACIER now compares 187 rather than 155
of the 232 regrouped answers with their isomers. Would-be A and class 1 hardly move:
their answers are almost all in the first 100 already (865 of 894 would-be A).

## What changed in the code (every default unchanged)

- `predict/rerank.py`: `scope_of(rcfg)` and `side_kwargs(rcfg)` read the rerank block's `top` (TOP, 100, without it)
  and `keep` (KEEP_RERANK, 150, without it; the fill below `keep`, as FILL_BELOW_RERANK = KEEP_RERANK); `scorer_extra`
  is merged into the scorers' Context.extra (a copy; the caller's context is untouched); a variant with its own `keep`
  refuses a side built for another. `predict/run.py` and `benchmark/baselines.py` build the side with the variant's
  block; `baselines.py` refuses methods of different window scopes in one run and gained `--fragment-cache` and
  `--key-cache` (a run's own caches).
- `predict/scorers/glacier/_scorer.py`: `glacier_top_positions` in Context.extra sets G (40 without it);
  `GLACIER_SIM_CACHE` names another cache directory, `GLACIER_MAX_THREADS` raises the 4-thread cap (unused in the end:
  12 threads are slower).
- `predict/merge.py`: `metric_key` returns None instead of raising when InChI cannot take a structure RDKit parses
  (a crash fix on the serving path; no SMILES that keyed before changes). Since the review the served list leaves such
  a guess out ("Review", below).
- `benchmark/rerank_features.py`: `--top N` (tables suffixed `_top<N>`, the scope caches, never over a file, the record
  `tables.json` here), `--top 0` (the whole list but the fill), `--molecules`, `--conditions`, `--positions-only`,
  `--no-plain`, `--t1-resample`; every build records each condition's seconds by stage.
- `rankers/common.py` (`top_suffix`, `table_name`, `candidate_table`, `score_path`), `rankers/folds.py`
  (`fold_score_path`, `oof_scores`), `rankers/score.py` (`--top`, `--glacier-top`, `--molecules`), `rankers/stack.py`
  (`--top`, `--max-rounds`; the out-of-fold file of a scope run goes to build/rankers/scope/), `rankers/skew.py` (a
  variant's `top`): the `_top<N>` tables.
- `rankers/scope.py`: the caches (`seed`, `ScopeFingerprints`, `keys_and_compositions`), `measure`, `metric-keys`,
  `presimulate`, `prefix-check`, `compare`, `compare-tables`, `register`, `check-unchanged`; `rankers/scope_phase2.sh`
  runs phase 2.
- `tests/test_scope.py`: 12 tests (one opt-in on real data, `SCOPE_REAL_DATA=1`: merge_rerank_combined3's served lists
  on 8 dev molecules against main's end-to-end lists; it passed, and `rankers/scope.py check-unchanged --n 30` found 30 of
  30 identical under class2 and class1, `unchanged_combined3.json`).

## The skew check

`benchmark/baselines.py --methods merge_rerank_combined3_top300 merge_rerank_combined3_regroup_top300 --pool
build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB --tiers 1 --processes 12 --fragment-cache
build/rankers/scope/fragments --key-cache build/rankers/scope/benchmark_key_cache.parquet` with
`GLACIER_SIM_CACHE=build/rankers/scope/sim_cache` (3,295 s for the six conditions of both methods, the record's `tier_total`;
`build/rankers/scope/logs/e2e_t1.log`; `results/rankers/runs_merge_rerank_combined3_regroup_top300_merge_rerank_combined3_top300.json`),
then `rankers/skew.py --method <m> --tier 1` (`results/rankers/combined3[_regroup]_top300/skew_t1.json`): **0 molecules
differing on every condition for both variants**, end to end and from the tables alike:

| | class1 | class1_k1 | class1_k3 | class1_k10 | class2 |
|---|---|---|---|---|---|
| `merge_rerank_combined3_top300` | 0.7293 | 0.7197 | 0.7197 | 0.7223 | 0.7218 |
| `merge_rerank_combined3_regroup_top300` | 0.7266 | 0.7081 | 0.7112 | 0.7169 | 0.7021 |

All of tier 1, the final slice included: a consistency check, not a reading. Class 3 reads 0.000 for both
(`results/benchmark/merge_rerank_combined3[_regroup]_top300@poolAB_t1_class3.scores.json`); its lists needed 3,648
simulations the presimulation had not made (class 3 is not in the tables), made in the run into the scope's cache. The
shared build/ files the run could have written were unchanged afterwards (the key cache, the query embeddings, the tier-B
fingerprints, the metric keys by size and time; the shared fragment and simulation caches by their part counts, 10 and
187).

## The Kaggle kernel's time

`rankers/scope_kernel_probe.sh merge_rerank_combined3 merge_rerank_combined3_top300` runs the prediction path
(`predict/run.py`) on the placeholder test file (400 molecules, 1,213 spectra) on this laptop at 4 CPUs
(`PYTHON_CPU_COUNT=4`, `--processes 4 --threads 4`), each method with an empty GLACIER cache of its own and no fragment
cache, as on Kaggle; `rankers/scope.py kernel-projection` (`kernel_projection.json`; the probes' timings and logs in
`kernel_probe/`) projects the kernel from them:

| | laptop, 4 CPUs (s) | GLACIER simulations | Kaggle |
|---|---|---|---|
| `merge_rerank_combined3` (TOP 100) | 459.2 (GLACIER 287 s) | 14,923 (19.2 ms each) | kernel v14: 3,237.5 s, 7.05 times the probe (`results/kaggle/v14/timing.json`) |
| `merge_rerank_combined3_top300` | **930.5** (GLACIER 725 s) | **37,565** (19.3 ms each) | **6x: 5,583 s (1.55 h)**; calibrated on v14: 6,100 s (1.69 h); with GLACIER at 129 ms: 6,615 s (1.84 h) |

The calibrated projection takes the stages the scope does not change at v14's Kaggle seconds (1,267 s: loading, the query
embeddings and the windows), GLACIER at v14's 115.3 ms per simulation (4,332 s), and the other re-rank stages at their
v14-to-laptop ratios (fragments 7.19, frag2 6.49, analogue 4.83; the model's pass at 6): fragments 109 s, frag2 123 s,
analogue 163 s, the trees 87 s, the rest 20 s. All under 2 hours of the 9; the regrouped variant runs the same scorers
at the same scope and was not probed separately. GLACIER's 37,565 simulations sit between phase 1's projections (46,176
from the dev lists' rate, 37,865 from the v14 count scaled). Both probes' submissions score MRR 1.0 on the placeholder's
recovered answers (`kernel_projection.json`, `placeholder`; the dry run's rule is 0.99), so the wider scope keeps the
library leaders first. The variants' `kaggle.gpu` stays false.

## Deviations, incidents and choices

- **Coverage on the dev set.** The brief's 80.5 % (269 of 334) is over all of tier 1; the rule's c(N) is over the 232
  dev molecules of the regrouped table (188 of 232, 0.810, at 100), the final slice never read.
- **The measurement's tables** are positions-only (the order, the labels and the provenance; no fragment check, no
  features), at the whole list without the fill, class 2 only, for the dev would-be-A and -B molecules: enough for the
  coverage and GLACIER's scope at every N up to 500 and cheaper than features over 5.9 million rows.
- **The whole list** is S4's list without the fill window (whose rows are tier-B candidates 5 to 10 ppm away); the
  coverage with the fill is reported beside it.
- **GLACIER's projection** takes the larger of the dev lists' rate and the kernel's count scaled (the dev lists' was
  larger at every G), a choice written into the rule before the measurement.
- **GLACIER on 4 threads, not 12**: at batch 1 it is slower on 12 (29.8 against 24.8 ms per simulation,
  `measure.json`). The scorer's 4-thread cap stays; `GLACIER_MAX_THREADS` exists but was not used for any table.
  The new simulations were made by `rankers/scope.py presimulate` on 3 worker processes of 4 threads each (12 threads,
  the cap), each one simulation at a time as the scorer makes it; 60 cached simulations recomputed by the workers first
  agreed exactly.
- **GLACIER's tier-2 score tables cover the 699 GLACIER-clean tier-2 molecules only** (`--molecules
  build/rankers/regroup/dev_glacier_clean.txt`): the combined3 recipe trains on them alone, and the other 2,473 would
  have needed 148,823 more simulations (`glacier_tier2_restriction.json`). Tier 1's GLACIER tables cover all 2,634 molecules (the skew check reads them all).
- **predict/merge.py was changed** (outside the files of this brief): `metric_key` raised on a SMILES RDKit parses but
  InChI cannot take (`C33Si1`, a silicon cation, in S4's whole lists; none in the TOP-100 tables), which would have
  crashed the served list's dedup; it now gives no metric key and the dedup keeps the candidate, as the table mirror
  (`benchmark.merge_rerank.order_key`, a missing key) does. **Not handled by the branch**: the offline scorer
  (`benchmark/scorer.py`, the competition's metric reproduced) raises on the same SMILES; if the organisers' metric
  does too, a submission listing it would fail. It never reached a list's first 25 in the runs here. The review
  handled it ("Review", below).
- **A cache file in another branch's directory**: the first version of `rankers.scope.key_smiles` called
  `rankers.regroup.key_smiles`, which wrote `build/rankers/regroup/key_smiles_t1_retier_resample.parquet` (the pool
  SMILES of that table's keys) at 23:10 on 2 November; I removed it two minutes later and the function now keeps every
  key's SMILES under build/rankers/scope/.
- **A shell script edited while it ran**: `rankers/scope_phase2.sh` was edited during its own run; the running copy
  read past its end into the edited text after its last stage and exited with 127 (`phase2_N300.log`, "exit 127"):
  every stage it was given had ended and no other command started (no file appeared). Later stages run a copy,
  `build/rankers/scope/run_phase2.sh`.
- **The full suite before each commit**: run before every commit (269 on main; 281 with this branch's tests, one of
  them opt-in and skipped by default).
- **Commit attribution**: the brief's `Co-Authored-By: Claude Opus 5.5`, not README.md's older `Claude Fable 5.1`.
- **12 processes**: the user raised the cap from 4 to 12 during this phase; every table build, score table, stacked run
  (XGBoost on 12 threads against R0/R1's 4) and the end-to-end run used 12, GLACIER 4 threads per process. The
  per-candidate costs of phase 1 were measured on 4 processes, as Kaggle's 4 CPUs, and the 6x factor applies to them.
- **The TOP-100 counterparts were read, not retrained**: R0 and R1 are main's exported models, read on main's tier-1
  tables; they were trained on the tier-2 tables of before the twin rule, at a 400-round cap, on 4 threads. The pairs
  therefore differ in more than the scope (the Phase-2 rule lists the differences); the brief asked for these models.
- **Tier 1's resampled regrouped table at TOP 100 and its score tables are branch `rankers-regroup2`'s**
  (`build/merge/rerank_t1_retier_resample.parquet`, `build/rankers/{frag2,analogue,glacier}/scores_t1_retier_resample.parquet`),
  read only for R0's and R1's resampled reading; my path reproduces that table exactly, and its `_top300` version and
  score tables are mine.
- **Shared outputs of the instructed end-to-end run**, inherent to `benchmark/baselines.py`: new submission files
  `build/benchmark/submissions/merge_rerank_combined3[_regroup]_top300@poolAB_t1_<condition>.csv` (new names, nothing
  overwritten) and the run record `results/rankers/runs_merge_rerank_combined3_regroup_top300_merge_rerank_combined3_top300.json`.
  The run's own caches kept everything else out of the shared build/: `--fragment-cache build/rankers/scope/fragments`,
  `--key-cache build/rankers/scope/benchmark_key_cache.parquet` (a copy of the shared key cache, since the scoring rewrites
  its cache file whole) and `GLACIER_SIM_CACHE=build/rankers/scope/sim_cache`.
- **The kernel probe** read the placeholder test file `data/competition/test.parquet` with the pipeline's parquet reader
  (nothing executed from `data/`) and wrote only under build/rankers/scope/kernel_probe/ (submissions, timings, and each
  method's own GLACIER cache); nothing under `deploy/` was run, and the Kaggle lock was not needed (no `build/kaggle/`
  state was touched). The placeholder's scores reuse `deploy/kaggle.py`'s scoring through `benchmark.scorer` with the
  scope's key cache.
- **Not done**: no `--final` read of the final slice (it is read once per candidate final, by the user's decision to
  submit); no Kaggle submission; the twostage and regroup2 branches' files untouched.

## Review (3 November 2026)

**No guess without a metric key** (commit after `8189f2e`). The branch's fix kept a candidate without a metric key in
the served list. Such a guess can never match an answer (identity is the InChIKey's first block), and the offline scorer
raised on it: RDKit 2026.03.3 parses the silicon cation `CC1=CC(=C(C(=C1)C)[Si+]2C3=C(C4CCC3CC4)C5=C(C6CCC5CC6)C7=C2C8CCC7CC8)C`
(C33Si1) but its InChI raises "Can't kekulize mol", so the organisers' metric may raise too and void the submission.
Now:

- **serving**: `predict.merge.dedup_by_metric_key` leaves out every key without a metric key (no SMILES, one RDKit
  cannot parse, one InChI cannot take) before the cut at 25, so the next candidate takes its slot; it does so whatever
  `rerank.dedup` says (`dedup=False` keeps only the duplicate rule off). An empty result still becomes the fallback
  guess (`predict.methods`).
- **the table mirror**: `benchmark.merge_rerank.order_key` gives such a row -inf, as a repeated metric key (such a row
  is never an answer, `is_answer` requiring a key), so `rankers/skew.py` and every reader follow serving.
- **the scorer**: `benchmark.scorer.key_and_composition` gives (None, its composition) instead of raising, a miss that
  keeps its slot, as an unparseable guess.
- **tests**: `tests/test_scope.py` (the function with and without the dedup, `Reranker.lists` filling the slot, the
  table mirror with the answer moved from 26th to 25th), `tests/test_benchmark.py` (the scorer's miss),
  `tests/test_hygiene.py` (the unparseable guess now left out; the scorer and serving agree on the cation).

How many candidates it touches (`rankers/scope.py unkeyed`, read only; `unkeyed.json`): none of the 475,102 candidate
keys of `build/rankers/hygiene/candidate_metric_keys.parquet` and none of the 1,387,676 of
`build/rankers/scope/candidate_metric_keys.parquet` (the TOP-100 and `_top300` tables) lacks a metric key; the cation is
the only SMILES RDKit parses but cannot key in `build/rankers/scope/key_cache/` (part 3, the measurement's whole lists);
and no guess of the end-to-end served lists of combined3, C2, S0 and S1 over the 2,146 dev molecules lacks one, under
any of the six conditions (class 3 included). So no reading and no skew check changes; the rule matters only for the
hidden test's candidates.

**The existing methods unchanged.** `predict/merge_params.json` differs from the merge base `e6ef354` only by the two
new variants; against main at `ef3e92d` also by `merge_rerank_combined3_regroup` (main's C2, here still R1), which the
merge takes from main. The defaults are as before: `predict.rerank.TOP` 100, `KEEP_RERANK` and `FILL_BELOW_RERANK` 150,
GLACIER's `TOP_POSITIONS` 40; `Reranker` builds `merge_rerank_combined3` and `merge_rerank_combined3_regroup` with top
100, keep 150, no scorer options and G 40. `rankers/scope.py check-unchanged --n 30` rerun at `540112f` (after the
metric-key rule, `unchanged_combined3_review.json`): the same seeded 30 dev molecules, 30 of 30 lists identical to
main's end-to-end run under class2 and class1.

**The registered variants.** No record holds the model files' md5s; they were committed once (`c1e78ed`):
`rerank_model_combined3_top300.json` `09c7d377b69544a14eba3141f6619c09` (726 trees), `rerank_model_combined3_regroup_top300.json`
`df7fe8ef0e253916777e1e92dc8cae2c` (328 trees), the stacked refits' rounds of their `stack.json`. Both carry combined3's
70 features in its order (frag2, glacier, analogue) and its kaggle block (`mass-spec-glacier`, `mass-spec-analogue`);
`Reranker` builds both with top 300, keep 350 and G 100. **The registered regrouped variant is the resample-retier
recipe** (`retier_train` resample, weight share 0.20, as R1 and C1), not the kept-counts recipe of main's C2
(`combined3_regroup_keep_800`); no kept-counts model was trained at TOP 300.

**The read, regenerated.** `rankers/scope.py compare --pair combined3_top300 300 combined3_plain_dev 100 --pair
combined3_regroup_top300 300 combined3_regroup 100 --pair combined3_regroup_top300 300 combined3_plain_dev 100` (the
command is not written above; the default keep ids, the GLACIER-clean dev set) at `540112f` reproduces `compare_top300.json`
with 0 differences. The pairing is over the same 1,619 GLACIER-clean dev molecules of tier 1 (485 with a reference
spectrum, 379 would-be A, 230 would-be B, 220 regrouped; `compare` refuses tables of different molecules). R0 is
`rerank_model_combined3_plain_dev.json` `8ed7904f5ca148ee2bc44e3528200046` (the same trees as the shipped combined3,
`e45974868973e3ae93b25f059b24fdd4`), R1 `rerank_model_combined3_regroup.json` `8e40987f48e30ca446f21ec7972fc0d4` as of
the merge base. **On main that file is now C2** (`bca588d1fb59e5a23352271ef299ab65`), so after the merge the label
`combined3_regroup@top100` in `compare_top300.*` means R1 only by this md5, and rerunning the command above would pair
S1 with C2. The rules: phase 1's (`554ad34`, 22:23) before the measurement (`measure.json` finished 22:39); phase 2's
(`bcefdd7`, 22:45) and the amendment (`ff3dea9`, 23:30) before the first model at N = 300 (`phase2_N300.log`, 00:59);
both adoptions follow the amended rule as written.

**What the TOP-100 counterparts mix in** (`review_scope_only.json` and `.md`; information, no rule): main's C0 and C1 are
the combined3 recipe and the resample recipe at the 800-round cap on today's tier-2 tables, so S0 − C0 and S1 − C1
differ by the scope alone (and XGBoost threads):

| pair | class 1, refs >= 1 | would-be A | regrouped, kept | regrouped, resampled | board at p2B 0.2 (mean of the two) |
|---|---|---|---|---|---|
| S0 − C0 (scope, plain recipe) | +0.0026 [−0.0065, +0.0123] | −0.0106 [−0.0227, +0.0001] | +0.0113 [−0.0100, +0.0300] | +0.0285 [+0.0053, +0.0515] | +0.0015 [−0.0038, +0.0072] |
| C0 − R0 (cap and tables, plain) | −0.0070 [−0.0167, +0.0024] | +0.0073 [−0.0023, +0.0178] | +0.0493 [+0.0306, +0.0719] | +0.0488 [+0.0282, +0.0712] | +0.0105 [+0.0055, +0.0157] |
| S1 − C1 (scope, resample recipe) | +0.0015 [−0.0066, +0.0098] | −0.0003 [−0.0111, +0.0112] | +0.0542 [+0.0309, +0.0809] | +0.0544 [+0.0307, +0.0798] | +0.0111 [+0.0050, +0.0177] |
| C1 − R1 (cap and tables, resample) | −0.0006 [−0.0080, +0.0072] | +0.0085 [−0.0011, +0.0185] | −0.0134 [−0.0282, −0.0003] | −0.0083 [−0.0216, +0.0051] | +0.0001 [−0.0040, +0.0044] |

So S1 − R1 is the scope's effect (the cap and the rebuild net to zero for the resample recipe), while S0 − R0 is mostly
the cap and the rebuild: against C0, S0's regrouped gain on the kept table is within noise and it gives up 0.011 on
would-be A. C0 and C1 were exported on main (`git show main:predict/rerank_model_combined3_plain_800.json` and
`..._regroup_resample_800.json`, md5 `30d5d7770c1bd356eedf26acf9d4524a` and `540e5c35319771aa51932ea060f10daa`); the
command is in the `.md`.

**The candidates against the shipped combined3** (`candidates_vs_combined3.json` and `.md`, no decision): C2 is main's
export (`git show main:predict/rerank_model_combined3_regroup.json > <scratch>/rerank_model_combined3_regroup.json`, md5
`bca588d1fb59e5a23352271ef299ab65`, variant A, no leader threshold, no second stage), read on main's TOP-100 tables, which
this branch shares; S0 and S1 on the `_top300` tables; combined3 on the TOP-100 tables; the GLACIER-clean dev molecules.
`rankers/scope.py compare --model C2=<scratch>/rerank_model_combined3_regroup.json --pair C2 100 combined3 100 --pair
combined3_top300 300 combined3 100 --pair combined3_regroup_top300 300 combined3 100 --no-rule --name candidates_vs_combined3`:

| against combined3 | class 1, refs >= 1 | would-be A | would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| C2 `merge_rerank_combined3_regroup` | −0.0086 [−0.0207, +0.0024] | +0.0013 [−0.0133, +0.0149] | −0.0268 [−0.0519, −0.0006] | +0.1526 [+0.1229, +0.1841] | +0.1434 [+0.1133, +0.1734] | −0.0013 [−0.0065, +0.0037] | +0.0135 [+0.0075, +0.0194] | +0.0283 [+0.0202, +0.0363] | +0.0431 [+0.0322, +0.0539] |
| S0 `merge_rerank_combined3_top300` | −0.0044 [−0.0139, +0.0050] | −0.0032 [−0.0151, +0.0093] | +0.0032 [−0.0146, +0.0220] | +0.0606 [+0.0396, +0.0843] | +0.0773 [+0.0513, +0.1025] | −0.0017 [−0.0060, +0.0021] | +0.0052 [+0.0004, +0.0099] | +0.0120 [+0.0059, +0.0183] | +0.0189 [+0.0107, +0.0269] |
| S1 `merge_rerank_combined3_regroup_top300` | −0.0065 [−0.0166, +0.0042] | −0.0156 [−0.0309, +0.0000] | −0.0360 [−0.0593, −0.0124] | +0.2024 [+0.1693, +0.2398] | +0.2156 [+0.1806, +0.2543] | −0.0056 [−0.0109, −0.0008] | +0.0153 [+0.0083, +0.0213] | +0.0362 [+0.0266, +0.0448] | +0.0571 [+0.0443, +0.0688] |

(n 485, 379, 230, 220 and 220; the board's regrouped term is the mean of the kept and resampled tables, joint bootstrap.)
C2's row reproduces `results/rankers/regroup2/README.md`'s +0.0283 at 0.2 (its interval there, [+0.0206, +0.0368], comes
from `rankers.regroup.joint_board`'s draws; `rankers.realistic.board_reading` draws [+0.0202, +0.0363]). S0's row equals
S0 − R0, R0's trees being combined3's. Not paired here: tier 2 out of fold (the TOP-300 runs' tier-2 tables are not
combined3's), the second-final rule's third condition.

**The skew check, rerun** after the metric-key rule (`rankers/skew.py --method <m> --tier 1` at `540112f` with this
review's compare-tooling edits uncommitted, hence `-dirty`; it reads the committed end-to-end per-molecule files):
0 molecules differing under every condition for both variants, `skew_t1.json` identical to the branch's apart from the
commit. The kernel: the placeholder probe's timings (`kernel_probe/`, 930.5 s, 37,565 simulations) give the 6x figure
(5,583 s) and the stage-calibrated one (6,100 s; 6,615 s at 129 ms per simulation) as `kernel_projection.json` says. Both
variants' kaggle blocks attach `mass-spec-glacier` (its `kaggle_dataset/` holds only `glacier_msg.ckpt`) and
`mass-spec-analogue`; GLACIER's simulation cache is not shipped and on Kaggle the scorer finds none (it reads and writes
`build/rankers/glacier/sim_cache` under the code's root only when that `build/` exists, `GLACIER_SIM_CACHE` unset), so
the kernel simulates from an empty cache as the probe did. The probe ran the placeholder's 1,213 spectra, as v14's
timing did; the hidden test's rerun (about 1,500 spectra, README.md) may take about a quarter longer, still far below 9 h.

**Shared build/.** Files under the shared `build/` newer than this worktree (22:03 on 2 November) outside
`build/rankers/scope/`: the `_top300` candidate tables in `build/merge/`, the `_top300` score tables in
`build/rankers/{frag2,analogue,glacier}/`, the end-to-end submissions of the two variants; the rest are the other
sessions' (regroup2's `rerank_t1_retier_resample.parquet` and its score tables at 22:17 and its end-to-end run, which
rewrote `build/benchmark/key_cache.parquet` at 23:09:58, the end of `build/rankers/regroup2/logs/e2e_combined3_regroup.log`;
twostage's files; `build/performance/`). The shared fragment cache holds 10 parts (the last at 21:08) and GLACIER's 187
(the last, `part-00186.parquet` at 21:24, the hygiene skew run's, `results/benchmark/hygiene/README.md`), the counts
`caches.json` seeded.

## Integration into main (3 November 2026, branch `integrate-scope`)

`rankers-scope` merged into main at `ef3e92d` (merge `30d5b0f`; the resolutions are in its message). On the merged tree:
the suite passes (324, 1 skipped; `tests/test_twostage.py`'s every-variant test now builds a scoped variant's side with
its own `side_kwargs`); `rankers/scope.py check-unchanged`'s check for `merge_rerank_combined3` on the same seeded 30 dev
molecules finds 30 of 30 lists identical under class2 and class1 (`unchanged_combined3_merged.json`); `Reranker` builds
`merge_rerank_combined3_regroup` (main's C2, 798 trees, top 100, keep 150, G 40) and both `_top300` variants (top 300,
keep 350, G 100); `rankers.stack.resampled_tier(scorers, 300)` reads `rerank_t1_retier_resample_top300.parquet` (98,908
rows). Not run: a `--top 300 --retier-train resample --limit` smoke of `rankers/stack.py`, since no `_limit` table exists at
`_top300` and `stack.py` refuses `--limit` with the regrouped lists by design (it parses the merged options and stops at
that guard).

**GLACIER's default cache now holds the scope's simulations**, so that a serving run of a `_top300` variant from the
default location (`GLACIER_SIM_CACHE` unset, e.g. `benchmark/baselines.py` for the skew rerun on main) finds them. Before:
`build/rankers/glacier/sim_cache/` held `part-00000` to `part-00186` (187 parts, 222,045 simulations, the last written at
21:24 on 2 November); `build/rankers/scope/sim_cache/` held the same 187 files (the same inodes, `seed`) plus
`part-00187` to `part-00224` (38 parts, 178,971 simulations: the 175,323 of `presimulate` and the end-to-end class-3
run's 3,648; GLACIER's own schema; none of their keys in the default cache, none twice). The loader
(`GlacierScorer.prepare`) reads `sorted(glob("part-*.parquet"))` into a dict keyed by (SMILES, adduct, energy), and
`flush` names its next part by the count of parts, so a contiguous numbering is all it needs; no process was running
and no temporary file was present. At 03:35:28 on 3 November the 38 parts were hard-linked into the default directory
under the same names (`os.link`, which refuses an existing name): 225 contiguous parts, each the scope's inode, and the
scorer loads 401,016 simulations from the default location (its next part would be `part-00225`). From here the two
directories diverge: each writes its own `part-00225` on, so any later link must re-check names and inodes first.

