# Parent-grounded formula rescue for Reach v2 (Idea #22, `exp-w5-formula-rescue`)

**Verdict: `INCONCLUSIVE`. The rescue is not kept over Reach v2.** It passes every gate of Track 2, but the judge
cannot tell its gain on `np_annotated` from zero. Paired against the installed Reach v2 `live` pool, the change in
`np_annotated Net@25%` is +0.0003 in both library modes. Its 95% interval is [-0.00004, +0.00070] (`noref`) and
[-0.00003, +0.00071] (`twins`), so it does not lie above zero. Enveda natural products does not fall (+0.0007,
interval [-0.0002, +0.0018]). TIMS Bench plant standards does not move: the rescue makes no candidate there.
0 compute units; no CASMI file read; no GPU.

## Phase 2: judged against the installed Reach v2 baseline

Phase 2 ran the frozen Phase 2 harness of Reach v3 (`run_phase2_eval.py` at commit `6cf292aa` of branch
`exp-w5-reach-v3-placement`, in its own read-only checkout `/home/dean/mass-spec-harness-reach-v3-6cf292aa`). The
driver `phase2_judge.py` loads the harness by path. It writes only to this checkout: the ranked folders go to
`build/track2_formula_rescue/phase2/eval`, and the judge's records go to `phase2_judge/`. After the run it checks that
no file in the harness checkout changed.

- **Baseline** `live_v1_reachv2`: the installed `live` pool (wide + glyco + MMP at production settings) from
  `/home/dean/mass-spec/build/track2_reach_v2/score_cache/`, whose SHA-256 values the harness checks. It uses feature
  schema v1, the specialist refit 5-fold out of fold, and the shipped Reach v2 placement (`REACH_V2_POLICY`:
  kmax 2, protect_top_m 2, min_place 4, probability 0.12).
- **Variant** `live_rescue_v1_reachv2`: the same, plus the rescue's candidates. The harness merges one base file,
  one glyco file and one MMP file. The rescue rows go into the **base slot**: a new file
  `{ds}_{mode}_wide_rescue_gen_v1.json` holds the installed `wide` rows plus the rescue rows. The reason: the
  rescue's candidates are parent-grounded vnp1, vnp2, glyco or MMP edits, and each row carries the flag of its
  generator family (`has_vnp1`, `has_vnp2`, `has_glyco_parent`, `has_mmp_parent`), its parent's modcos, matched
  peaks and routes. With these, the specialist (schema v1) sees each candidate exactly as it sees a Reach v2
  candidate from the same generator. In schema v1, glyco-parent and MMP-parent flags fold into `has_vnp1`.
- **Pre-filter:** per molecule and condition, the first `min(16, 32 - n)` rescue rows in the rescue's own order
  whose key the `live` pool lacks, where `n` is the `live` pool size. Condition-A rows come only from the Condition-A
  rescue pools, and Condition-B rows only from the Condition-B pools (`phase2_pools.py`).
- **Scores:** the variant reads this experiment's own score cache. It holds copies of the installed files, plus
  the 4,347 new pairs scored on CPU with `colab_batch_score.py --mode local --profile wave_d_s4_t1a`, using the same
  options as the baseline's CPU top-up and 4 processes (the swarm's CPU budget), in 2,199 s. Its checkpoints have the
  SHA-256 values of the installed baseline's. Before fitting, the driver checks that the baseline's features are
  identical whether built from the installed cache or from this cache: they are, in both modes.

### Disjoint count, repeated on the installed pools (`phase2_recheck.json`)

| `np_0_4` | Reached | Answer not in Reach v2 pool, uncapped | ... kept by the pre-filter | flat cap 1 / 4 / 8 / 16 |
|---|---:|---:|---:|---|
| Phase 1 (production rebuild of the pool) | 32 | 14 | 11 | 4 / 6 / 9 / 11 |
| Phase 2, installed `live` pool, `noref` | 32 | 14 | **11** | 4 / 6 / 9 / 11 |
| Phase 2, installed `live` pool, `twins` | 32 | 14 | **11** | 4 / 6 / 9 / 11 |

All 11 are annotated answers. GNPS timsTOF stress: 79 not in the pool, 63 kept by the pre-filter.

### Paired differences against the baseline (`phase2_judge/phase2_report.json`, `phase2_judge/phase2_exact.json`)

`Net@25%` per molecule is 0.75 x H + 0.25 x G. Intervals are 95% paired bootstrap intervals (10,000 draws).

| Slice | n | `noref`: change [95% interval] | `twins`: change [95% interval] | better / worse (`noref`) |
|---|---:|---|---|---:|
| `np_annotated` | 1,028 | +0.00031 [-0.00004, +0.00070] | +0.00033 [-0.00003, +0.00071] | 18 / 12 |
| `np_0_4` | 1,029 | +0.00031 [-0.00005, +0.00070] | +0.00032 [-0.00004, +0.00072] | 18 / 12 |
| `enveda_0_4` | 168 | +0.00067 [-0.00015, +0.00179] | +0.00067 [-0.00015, +0.00179] | 5 / 2 |
| `timsbench` | 17 | 0 | 0 | 0 / 0 |
| `np_cho` | 717 | +0.00012 [-0.00026, +0.00051] | +0.00019 [-0.00016, +0.00057] | 13 / 9 |
| `dev_pubchem_only` | 501 | +0.00177 [+0.00069, +0.00296] | +0.00177 [+0.00068, +0.00295] | 21 / 8 |
| `gnps_0_4` | 2,341 | +0.00061 [+0.00024, +0.00099] | +0.00060 [+0.00023, +0.00098] | 51 / 26 |
| `dev_0_4` | 3,370 | +0.00052 [+0.00023, +0.00080] | +0.00051 [+0.00023, +0.00080] | 69 / 38 |

Almost all of the change comes from Condition B (the gain term). On `np_annotated` the Condition-A term is +0.00005
(`noref`) and +0.00001 (`twins`). The gain is clear on GNPS timsTOF stress and on PubChem-only answers. On the
natural-product sets it is about half of the ceiling I estimated in Phase 1 (+0.0007), and its interval includes
zero. The 6 rescued answers below explain most of it: at places 4, 4, 4, 5, 6 and 19 they add about
0.25 x 1.17 / 1,028 = +0.0003 to `np_annotated`; the other molecules that move (better and worse) nearly cancel.

Of the 11 rescued natural-product answers, **6 enter the Condition-B top 25**, at places 4, 4, 4, 5, 6 and 19 (both
modes). On GNPS timsTOF stress, 38 of 63 do. Over all dev04 molecules, 51 answers enter the Condition-B top 25 and
21 (`noref`) or 20 (`twins`) leave it. Those that leave were Reach v2's own admitted answers. They lose their slot to
a rescue candidate, or to the refit specialist's changed probabilities (the specialist admits at most 2 generated
candidates).

### The gate

| Check | Baseline | Variant | Gate |
|---|---|---|---|
| `judge.py lao --tier dev04`, `noref` | `KEEP` (np_annotated +0.0244) | `KEEP` (np_annotated +0.0247) | `KEEP` needed: met |
| `judge.py lao --tier dev04`, `twins` | `KEEP` (+0.0246) | `KEEP` (+0.0249) | met |
| `judge.py dirs` (Condition A) | `INCONCLUSIVE` (NP04 noref -0.0005) | `INCONCLUSIVE` (NP04 noref -0.0004) | no `DROP`: met |
| Harm at place 1 (`H_top1`), every slice, both modes | 0.0000 | 0.0000 | exactly 0: met |
| `dev_pubchem_only` harm `H_mrr25` (`noref` / `twins`) | -0.0003 / -0.0002 | -0.0003 / -0.0003 | not below -0.005: met |
| Generated candidates in the Condition-A top 25 | mean 0.498, at most 2 | mean 0.518, at most 2 | at most 2: met |
| Paired gain on `np_annotated` with its interval above 0 | | [-0.00004, +0.00070] | **not met** |
| `enveda_0_4` does not fall | | +0.00067 | met |

The judge's absolute readings set each pool against the frozen `wave_d_s4_t1a` base, not against each other. The
specialist's out-of-fold quality on natural products is about the same: AUROC 0.9632 and AP 0.7253 (baseline,
`noref`) against 0.9623 and 0.7156 (variant). Every monotone logistic weight is non-negative in both.

**The placement experiment's baseline records.** The coordinator asked whether this baseline reproduces
`judge_lao_live_v1_reachv2_{noref,twins}_dev04.json` of branch `exp-w5-reach-v3-placement`. Those files are not on
that branch yet (its head is `6cf292aa`), so I cannot compare them. The driver compares them through git when they
exist. This run's baseline readings are `np_annotated Net@25%` +0.0244 (`noref`) and +0.0246 (`twins`), with
`enveda_0_4` +0.0341 and `dev_pubchem_only` +0.0083.

**The formula window.** The installed pools and the rescue both use the evaluation runs' formula windows: 10 ppm, no
timsTOF offset, as the frozen baseline `wave_d_s4_t1a` does. For a formula-rescue source this matters more than for
the other sources, because its targets are the formulas inside that window. Under the shipped profiles' 15 ppm plus
1.45 ppm, the windows are about 1.5 times wider. The rescue would then have more target formulas, more candidates
and more wrong ones, and its reach could also change. These readings say nothing about that setting.

**The scoring paths agree.** On the 4,309 pairs that both Phase 1's live scoring and this run scored, the ranker
channels agree to 2.4e-7 and FLARE to 8e-6. GLACIER v2 differs by up to 0.017 between the two paths. Phase 2 uses
only the `colab_batch_score.py` scores, from the same tool as the baseline's.

### Phase 2 files

| File | What it is |
|---|---|
| `phase2_pools.py` | `recheck`, `prepare` (pre-filter, new pairs, scoring command), `ingest` (checks, own cache) |
| `phase2_recheck.json`, `phase2_prepare.json`, `phase2_ingest.json` | their records |
| `phase2_judge.py` | the driver around the harness; judge runs logged to the swarm ledger |
| `phase2_judge/judge_lao_*_dev04.json`, `phase2_judge/judge_dirs_*_condA_dev04.json` | the judge's records |
| `phase2_judge/phase2_report.json` | OOF diagnostics, slice summaries, paired tables, rescue counts, checks |
| `phase2_exact.py`, `phase2_judge/phase2_exact.json` | unrounded intervals, rescued answers' places, top-25 changes |

Tests at the Phase 2 commit: `scripts/run_tests.sh full` 1,065 passed, 11 skipped. Phase 2 changed no module code;
it added the scripts above.

The rest of this page is the Phase 1 record, unchanged except where a number was added.

## Phase 1 summary

The Reach v2 generators look for reference parents only at a query's top-2 formulas. When the formula stage puts the
true formula lower, they cannot make the answer. This experiment adds a few more target formulas per query, found
from spectrally close reference parents: `F_target = F_parent + dF`, where `dF` is a delta the generators already use
and `F_target` lies inside the formula stage's own 10 ppm windows. Only parents with modified cosine `>= 0.68` and
`>= 3` matched peaks count. Every generated candidate has `prior = 0.0`.

- **Phase 0.** 69 molecules of the natural-product folds 0-4 are Reach misses whose true formula is outside the
  top-2. With the answer deleted, the true formula stands at ranks 3-8 for 22 of them, 9-20 for 16, beyond 20 for 26.
  For 2 the answer is the only structure of its formula, and for 3 the formula is outside the formula window. A
  qualifying parent exists for 24 of the 69. Given the true formula, the generators make the answer for 9.
- **Phase 1.** On the natural-product folds 0-4 (1,028 molecules with a candidate list) the rescue reaches the
  answer for 32 molecules.
  14 of them are missing from the pool Reach v2 hands to Stage 2 (11 at a cap of 16 candidates per molecule,
  9 at a cap of 8). Against a stricter test (a wide Reach v2 raw union before its pre-filter), 9 are disjoint
  (7 at cap 16, 5 at cap 8). Enveda natural products: 3 (strict: 1). TIMS Bench plant standards: 0.
  GNPS timsTOF stress (2,330 molecules): 79 of 123 reached answers are missing from Reach v2's pool (67 at cap 16;
  strict: 67 and 57).
- **Early-stop rule** (fewer than 10 truly disjoint rescues on `np_0_4`): the count is 14 uncapped and 11 at cap 16
  against Reach v2's real Stage-1 pool, and 9 or fewer against the strict raw union. It is at the threshold.
  See "Recommendation".

## 1. Hypothesis and gate (set before the run)

Hypothesis: grounding extra target formulas in high-evidence reference parents lets the existing generators reach
answers whose formula the formula stage ranks below 2, without widening `ppm` or `min_share` and without adding any
known-database candidate (graveyard `cause2-heavy-formula-overhaul-01dec`).

Gate for Phase 2 (from the task): the Track 2 gate as coded (`H_top1` exactly 0.0000; `dev_pubchem_only` harm not
worse than -0.005; at most two generated candidates among the 25 on average; LAO `KEEP` in `noref` and `twins`; no
`DROP` from `judge.py dirs`). To be kept over Reach v2: a paired gain on `np_annotated Net@25%` whose 95% interval is
above zero, and no fall on `enveda_0_4 Net@25%`.

## 2. Phase 0: where the true formula stands (`phase0_formula_rank.py`, `phase0_formula_rank.json`)

The script reproduces the failure-anatomy audit's Stage-1 cascade (`track2_mmp_edit/audit_misses.py`: vnp1, regio,
vnp2, glyco at modcos 0.45, top-2 formulas from the frozen `wave_d_s4_t1a` ranking without the answer) on folds 0-4
only. The audit's 71 included molecules of the `external_check` fold; on folds 0-4 the bucket holds 69 (Enveda 5,
TIMS Bench 0, Public 64).

| Where the true formula stands, answer deleted (Condition B) | Molecules |
|---|---:|
| ranks 3 to 8 | 22 |
| ranks 9 to 20 | 16 |
| beyond rank 20 | 26 |
| absent: the answer is the formula's only structure | 2 |
| absent: outside the formula stage's window | 3 |

| Parent at `F_true - dF` (modcos >= 0.68, >= 3 matched peaks; `noref` hide list; answer excluded) | Molecules |
|---|---:|
| vnp1 deltas (41) | 20 |
| vnp2 deltas (77) | 15 |
| glyco deltas (53) | 7 |
| mmp, top 120 deltas | 23 |
| any of the four | **24** |
| any, with all 1,308 mmp deltas | 34 |
| any, at the looser modcos >= 0.50 and >= 2 peaks | 41 |

Given the true formula as the only target (an oracle), the generators make the answer for **9** molecules (10 with
all mmp deltas). 8 of the 9 are inside the formula window and outside the top-2, so mode (i) can reach them; 3 of the
9 stand at ranks 3-8, so mode (ii) can reach only those. Mode (i) is therefore the one built and measured.

## 3. What was built

- `pipeline/formula_to_isomer/formula_rescue_gen.py` (new). `FormulaRescueConfig` (off by default), the two target
  modes (`parent_delta`, `rank_window`, `both`), `condition_safe_formula_ranking` (drops a formula whose only
  structures are deleted), `find_rescue_parents` (wraps `virtual_np_grounded.find_grounded_parents`; enforces both
  evidence bounds and checks the excluded keys a second time), `generate_family_candidates` (hands parents to the
  generators' own functions: `virtual_np_grounded`, `deep_reach_gen` 2-step, `glyco_recomb` conjugates,
  `mmp_edit_gen` parent edits), `merge_and_cap` (orders by parent modcos, then matched peaks; sets `prior = 0.0`,
  `source = "formula_rescue"`), `run_formula_rescue_stage1`, and `merge_rescue_into_pool` (a bit-exact no-op when
  off). No existing generator was edited.
- `pipeline/tests/test_formula_rescue_gen.py` (new, 28 tests): the hide list blocks a parent; the answer is never a
  parent, also when the finder is made to leak; fewer than 3 matched peaks blocks a parent; `prior = 0.0`; exact
  formula and window edges; covered formulas skipped; the Condition-B ranking drops an answer-only formula; off means
  no work and an unchanged pool; an end-to-end mock where the rescue makes the deleted answer in Condition B and
  never emits a known structure in Condition A.

## 4. Phase 1: Stage-1 benchmark (`phase1_stage1_bench.py`, `phase1_stage1_bench.json`)

Condition B on every dev04 dataset, folds 0-4, `noref` and `twins`. Covered formulas: the top-2 the Reach v2 dev04
evaluation uses. Internal caps were wide (24 parents and 32 raw candidates per family and molecule); the caps below
are applied to the rescue's own order afterwards.

Two tests of "disjoint":

- **Against Reach v2's Stage-1 pool** (`phase1_reach_pool_check.py`): for every reached molecule the script rebuilds
  the pool Reach v2 hands to Stage 2 in production (`deep_reach_stage1_mode=flare_v2`: vnp1, vnp2 and regio through
  the FLARE v2 + ens4 pre-filter at caps 10/6/10, plus glyco 4 + 4 and mmp 4 + 4), in Condition B as the Reach v2
  evaluation did.
- **Strict, against a wide raw union** (in `phase1_stage1_bench.py`): every Reach v2 source before its pre-filter,
  with raw caps at least production's. A lower bound.

`noref` and `twins` gave identical numbers on every dataset. The benchmark skips the dev04 molecules that have no
candidate list in the dev04 cube: 1 of 844 Public molecules and 11 of 2,341 GNPS molecules (`leak_counts.json`).
The judge keeps them in its denominators; the rescue cannot change them.

| Dataset (folds 0-4) | Molecules | Molecules with a rescue candidate | Reached (uncapped) | Not in Reach v2 pool: uncapped / cap 16 / cap 8 / cap 4 / cap 1 | Strict: uncapped / cap 16 / cap 8 / cap 4 / cap 1 |
|---|---:|---:|---:|---|---|
| Enveda natural products | 168 | 27 | 5 | 3 / 3 / 3 / 3 / 3 | 1 / 1 / 1 / 1 / 1 |
| TIMS Bench plant standards | 17 | 0 | 0 | 0 | 0 |
| Public natural products | 843 | 86 | 27 | 11 / 8 / 6 / 3 / 1 | 8 / 6 / 4 / 3 / 1 |
| **`np_0_4`** | **1,028** | 113 | 32 | **14 / 11 / 9 / 6 / 4** | **9 / 7 / 5 / 4 / 2** |
| GNPS timsTOF stress | 2,330 | 408 | 123 | 79 / 67 / 60 / 50 / 24 | 67 / 57 / 50 / 42 / 19 |

Mode (ii) alone (formula ranks 3-8): Enveda 4 reached, 0 strict-disjoint; Public 11 reached, 3 strict-disjoint. Every
rescue that mode (ii) makes, mode (i) makes too.

Why the rescue adds reach: on the reached molecules Reach v2's parent sources find nothing. Its top-2 formulas are
wrong, so no spectrally close parent sits at them (best vnp1 parent modcos 0.03-0.49 on the 5 Enveda molecules).
Reach v2's Stage-1 pool on the reached natural-product molecules holds 10 to 19 candidates (median 14); on the 5
Enveda molecules it is almost all regio swaps.

### Condition A load (candidates added per molecule, answer present)

| Dataset | uncapped | cap 16 | cap 8 | cap 4 | cap 1 |
|---|---:|---:|---:|---:|---:|
| Enveda natural products (168) | 3.77 | 1.62 | 1.00 | 0.56 | 0.15 |
| TIMS Bench plant standards (17) | 0 | 0 | 0 | 0 | 0 |
| Public natural products (843) | 3.21 | 1.16 | 0.67 | 0.37 | 0.10 |
| GNPS timsTOF stress (2,330) | 4.73 | 1.98 | 1.17 | 0.64 | 0.17 |

In Condition A the rescue makes candidates for 25 of 168 Enveda molecules, 83 of 843 Public and 397 of 2,330 GNPS
molecules (the same in `noref` and `twins`); the numbers above are means over all molecules. Uncapped, one molecule
can get up to 122 candidates, so a per-molecule cap is needed.

## 5. Stage-2 load and scoring plan (`phase1_pairs.py`, `phase1_pairs.json`, `phase1_score_local.py`)

Distinct (molecule, candidate) pairs that Stage 2 must score, over Condition A and B and both hide modes:

| Cap per molecule | Enveda | Public | GNPS | Total | Where |
|---|---:|---:|---:|---:|---|
| 8 | 172 | 588 | 2,824 | 3,584 | CPU |
| 16 | 277 | 999 | 4,727 | **6,003** | CPU (done) |
| uncapped | 639 | 2,736 | 11,140 | 14,515 | would need a Colab plan |

TIMS Bench plant standards: 0 at every cap. The cap-16 pairs (6,003, under the 10,000 limit) were scored on this
box's CPU with the full `wave_d_s4` stack (`virtual_np_stage.score_virtual_candidates_live`: ens4_AB_ema, FLARE
v1 + v2, GLACIER v2, ICEBERG back-fill), 3 processes under `nice -n 10`: Enveda 115 s, Public 293 s, GNPS 1,167 s.
0 compute units; no GPU, Colab or Modal session. Every column is finite for every pair except `iceberg_bf`, which is
empty by design (ICEBERG only fills pairs where GLACIER v2 is not finite, and GLACIER v2 was finite for all 6,003).
The caches use the column layout of the Reach v2 score caches, so Phase 2 can join them.

**Recommended pre-filter for Stage 2:** keep each molecule's first `min(16, 32 - n)` rescue candidates in the
rescue's own order (parent modcos, then matched peaks), where `n` is the size of the molecule's Reach v2 Stage-1
pool. The total per molecule then stays within the unified 24-32 budget. On the reached natural-product molecules
Reach v2's pool holds 10 to 19 candidates (median 14), so the rule keeps the same 11 `np_0_4` rescues as a flat cap
of 16; filling to 28 keeps 10 and filling to 24 keeps 9. On GNPS timsTOF stress some Reach v2 pools already hold up
to 38 candidates, and the rule keeps 62 of the 67 rescues that a flat cap of 16 keeps. Its load is at most the
cap-16 load above, and every pair it can select is already scored.

## 6. Leakage guard

- Condition B deletes the answer from the index and from the generators' known-key filter, excludes the answer's keys
  as parents, and applies the mode's hide list (`noref`: every reference spectrum of the answer; `twins`: the
  query's twin spectra) inside `find_grounded_parents`.
- Counted over every cached pool (all datasets, both conditions, both modes; `leak_counts.py`,
  `leak_counts.json`): rescue candidates whose parent is an answer: **0**; Condition-A candidates that are the answer:
  **0**; parents the module's second check had to drop (`phase1_stage1_bench.json`): **0**. Phase 0: 0 and 0.
  The Condition-B candidates that are the answer (5 Enveda, 27 Public, 123 GNPS per mode) are the rescues counted
  in section 4.
- The windows are the formula stage's own (`formula/molecules.parquet`, 10 ppm in these runs); `ppm` and `min_share`
  are not widened. The rank window reads the ranking with the answer deleted. No database candidate is added: the
  generators drop every structure the index already holds (Condition A) or holds besides the answer (Condition B).
- The held-out list `final_slice_t1.txt` is untouched: Phase 1 fits nothing.

## 7. Recommendation

**The early-stop rule is met by one molecule, and only on one reading of "truly disjoint".** Against the pool
Reach v2 actually hands to Stage 2, `np_0_4` has 11 rescues under the recommended pre-filter (14 uncapped). Against
the strict raw union it has 7 (9 uncapped), below the threshold of 10. I count the first as "truly disjoint": an
answer that Reach v2 makes raw but drops in its own pre-filter never reaches Stage 2, so adding it back is a real
rescue. All 11 answers are annotated (none is PubChem-only), so all 11 fall in `np_annotated`. Enveda natural
products gives 3 of them, all at the rescue's place 1; TIMS Bench plant standards gives 0.

**The ceiling of the gain is small.** The specialist puts a generated candidate no higher than place 4. If all 11
answers landed at place 4 and nothing else moved, G on `np_annotated` (1,028 molecules) would rise by at most
11 x 0.25 / 1,028 = 0.0027, and Net@25% (0.25 x G) by at most about +0.0007. This is an arithmetic bound, not a
measurement; it sits inside the coordinator's forecast (+0.0003 to +0.0012). For the paired bootstrap interval to
lie above zero, roughly 4 or more of the 11 must enter the top 25 with no harm elsewhere: with 3 or fewer improved
molecules among 1,028 and none worse, the 2.5% bootstrap quantile is 0.

**Recommendation.** Go on to Phase 2 with the `min(16, 32 - n)` pre-filter, because every pair it needs is already
scored (0 compute units) and Phase 2 is a CPU judge run. Expect at best a small `KEEP`, more likely `INCONCLUSIVE`.
If the coordinator reads "truly disjoint" as the strict count, the early-stop rule says stop here; the record above
is then the experiment's record. The larger reach on GNPS timsTOF stress (79 answers missing from Reach v2's pool,
30 of them PubChem-only) does not count toward the board forecast, and it adds load to the `dev_pubchem_only` harm
gate in Condition A.

## 8. Disagreements between documents and the live state

- **The Reach v2 dev04 record did not measure the production Reach v2 pool.** `track2_reach_v2_wire/README.md`
  calls the reading "Unified Reach v2" (glyco + mmp), but `run_verify_reach_v2.py` merges only the
  `deep_reach_wide` and `mmp_edit` score caches: there is no glyco source in it. Its mmp candidates come from
  `track2_mmp_edit/run_dev04_eval.py` (6 parents at modcos >= 0.60, 3 parent edits, and seed edits screened by ens4
  to 1 per molecule), while production (`deep_reach_stage`) uses 12 parents at modcos >= 0.50, 4 parent edits and
  4 seed edits. The `+0.0236` baseline is therefore not a reading of what the `wave_d_s4_t1a_reach_v2` profile
  generates. Phase 2 should compare against the rebuilt
  cache and say which pool it holds.
- **The Reach v2 dev04 evaluation uses Condition-A top-2 formulas in Condition B**
  (`virtual_np_stage.compute_wave_d_s4_known_for_dataset`, used by `deep_reach_wide.run_dev04_wide_plan`). When the
  answer is the only structure of a top-2 formula, a faithful Condition B would not target that formula. This
  happens for 1 dev04 molecule (in `np_annotated`; `top2_answer_only_count.json`): negligible, but in the baseline's
  favour. The rescue never targets the covered top-2 formulas, so it gets no credit from it.
- **The failure-anatomy counts include the `external_check` fold.** `track2_mmp_edit/README.md` reports 71
  wrong-top-2-formula misses of 305 (N = 1,055); the judge's `np_0_4` excludes `external_check` (N = 1,029). On folds
  0-4 the bucket holds 69. The Step-1 sweep table of `track2_deep_reach_wide/README.md` (N = 171 / 866 / 1,054) also
  counts `external_check` molecules.
- **Formula windows differ between the evaluation runs and production.** The dev04 evaluation runs' formula stage
  used `ppm = 10` (`formula/record.json`), while the champion profiles use `ppm = 15` with a timsTOF offset of
  1.45 ppm. The rescue reads whatever windows the run's formula stage wrote, so in production it would search
  windows about 1.5 times wider than measured here: more targets, more candidates and more wrong ones.

## 9. Proposed options (for a later wiring step; not added)

If the rescue is kept, one option set in `pipeline/config.py` (`OPTION_SPECS` / `PipelineConfig`), all off or at
today's behaviour by default, read by `deep_reach_stage.apply_deep_reach_post_stage` after
`merge_reach_v2_sources`:

| Option | Type | Default | Meaning |
|---|---|---|---|
| `deep_reach_formula_rescue` | bool | `false` | add the rescue's candidates to the Reach v2 Stage-1 pool |
| `deep_reach_formula_rescue_mode` | str | `"parent_delta"` | `parent_delta`, `rank_window` or `both` |
| `deep_reach_formula_rescue_min_modcos` | float | `0.68` | parent modified cosine bound |
| `deep_reach_formula_rescue_min_matched` | int | `3` | parent matched-peak bound |
| `deep_reach_formula_rescue_cap` | int | `16` | rescue candidates per molecule, in parent-evidence order |
| `deep_reach_formula_rescue_families` | str | `"vnp1,vnp2,glyco,mmp"` | generators that receive rescued parents |

The windows come from the run's own `formula/molecules.parquet`; the covered formulas are the `top_formulas`
Reach v2 already uses; the hide list and the excluded parent keys are Reach v2's own. With the option off,
`merge_rescue_into_pool` returns the Reach v2 pool unchanged (tested).

## 10. Files

| File | What it is |
|---|---|
| `phase0_formula_rank.py` / `.json` | Phase 0 |
| `phase1_stage1_bench.py` / `phase1_stage1_bench.json` | Phase 1 Stage-1 benchmark, all dev04 datasets |
| `phase1_reach_pool_check.py` / `.json` | Reached answers vs Reach v2's production Stage-1 pool |
| `phase1_pairs.py` / `.json` | Stage-2 pair counts per cap |
| `phase1_score_local.py` / `.json` | Local CPU Stage-2 scores at cap 16 |
| `top2_answer_only_count.py` / `.json` | Molecules whose Reach v2 evaluation top-2 holds an answer-only formula |
| `leak_counts.py` / `leak_counts.json` | Leak counts over every cached pool; skipped molecules |
| `build_manifest.py` / `build_files.json` | Files outside git: path, size, SHA-256 |
| `summary.json` | Registry record |

Files outside git (this worktree's `build/track2_formula_rescue/`): `build_files.json` lists the 19 files with their
size and SHA-256 (`build_manifest.py` writes it): the 16 cached rescue pools
(`phase1/<dataset>/pool_<A|B>_<noref|twins>.parquet`, 2.6 MB in all) and the 3 Stage-2 score caches:

| File | Bytes | SHA-256 |
|---|---:|---|
| `score_cache/enveda_natural_products_rescue_stage2_scores.parquet` | 31,566 | `10ff44d8d2382d1f0f3499a80be37fb2e0dd85d6dc0bcc407c41f1f329aa65f8` |
| `score_cache/public_natural_products_rescue_stage2_scores.parquet` | 96,651 | `37e7d71b93561cdf7121807ff9a4c15b59b4fb4ca8d93882676cc3bae04c0606` |
| `score_cache/gnps_timstof_stress_rescue_stage2_scores.parquet` | 434,702 | `69521555ec4215e66e812da736a93caf00b7f91cd44ca72863fc4bb532b7039c` |

Nothing outside git is needed by `main` yet; Phase 2 reads these from this worktree.
