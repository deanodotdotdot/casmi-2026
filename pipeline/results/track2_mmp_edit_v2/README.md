# Track 2 reach: `mmp_edit` v2 (Deep Research Idea #19)

**Branch:** `exp-w5-mmp-edit-v2`. **Phases:** 1 (Stage-1 reach, pre-filter, the four cases' pools, the
Stage-2 plan) and 2 (the Stage-2 scores and the ranking against Reach v2). **Verdict:** `INCONCLUSIVE`, by the
decision rule committed before the scores existed. **Not kept.** **Compute:** one Colab session
(`mmp-v2-all`, L4, 30 min, started by the coordinator), ~`1.4` compute units own share (the account balance fell by
`2.53` CU from `1,421.00` to `1,418.47` while `#18`'s L4 session ran concurrently); everything else on the CPU.
**CASMI files read:** 0.

## Verdict (Phase 2)

Adding the v2 candidates (`k = 8` per molecule) to the Reach v2 `live` pool moves `np_annotated` by
**+0.0003 Net@25%, 95% interval [-0.0001, +0.0009]**, in `noref` and in `twins`. No answer leaves place 1 and
nothing changes in Condition A. The gain is too small to separate from zero, and `dev_pubchem_only` reads
-0.0001 in `noref`. So the rule gives `INCONCLUSIVE`: no `DROP` condition holds, and `KEEP` conditions 5, 7, 8a
and 8b fail.

The reason is the policy's ceiling, not the candidates. v2 puts 43 new Condition B answers of `np_0_4` into
the pool (Phase 1). The Reach v2 placement admits at most 2 generated candidates per molecule, never above
place 4. It admitted 10 of the 43 answers, at places 4 and 5. Even all 43 at place 4 would give about
+0.0026 Net@25% on `np_annotated`.

**What was compared.** The variant `live_mmpv2_v1_reachv2` against the baseline `live_v1_reachv2` (the
installed Reach v2 `live` pool), molecule by molecule, on folds 0 to 4. Both ran on the frozen Reach v3
harness (commit `6cf292aa`, loaded by path; still clean after the run): feature schema v1, a specialist
refitted by 5-fold out-of-fold training on each pool, and the shipped placement `REACH_V2_POLICY`. Every check
of the driver passed: 0 v2 rows lost, the 98 molecules without a v2 row gave the baseline's exact features,
every installed pair gave the same combiner-scale values from both caches. Record:
[`phase2_report.json`](phase2_report.json).

**Paired differences, variant minus baseline** (Net@25% = 0.75 x H + 0.25 x G; 95% bootstrap intervals,
10,000 resamples, seed 2026). No dev04 molecule is `trained_on` under the repository's rule, so the readings
on the molecules the ranker never saw equal these.

| Slice | Molecules | `noref` | `twins` |
|---|---:|---|---|
| `np_annotated` | 1,028 | +0.0003 [-0.0001, +0.0009] | +0.0003 [-0.0001, +0.0009] |
| `np_0_4` | 1,029 | +0.0003 [-0.0001, +0.0009] | +0.0003 [-0.0001, +0.0009] |
| `enveda_0_4` | 168 | +0.0006 [-0.0003, +0.0017] | +0.0006 [-0.0003, +0.0017] |
| `timsbench` | 17 | +0.0044 [0.0000, +0.0118] | +0.0044 [0.0000, +0.0118] |
| `np_cho` | 717 | -0.0002 [-0.0007, +0.0003] | -0.0002 [-0.0007, +0.0003] |
| `dev_pubchem_only` | 501 | -0.0001 [-0.0010, +0.0009] | +0.0000 [-0.0009, +0.0010] |
| `dev_0_4` | 3,370 | +0.0001 [-0.0002, +0.0004] | +0.0001 [-0.0002, +0.0004] |

The Condition A part (`delta_H`) is +0.0000 on every slice except `dev_pubchem_only` in `noref` (-0.0001
[-0.0004, 0.0000]). The Condition B part (`delta_G`) on `np_annotated` is +0.0013 [-0.0007, +0.0033].

**Place 1.** 0 answers lost and 0 gained at place 1 against Reach v2, on all 3,370 molecules of `dev_0_4`, in
both modes. 0 lost against the frozen cube baseline. The judge's `H_top1` is 0.

**Answers that enter and leave the first 25 places** (the same in `noref` and `twins`):

| Slice | Condition A enter / leave | Condition B enter / leave |
|---|---:|---:|
| `np_annotated` | 0 / 0 | 14 / 9 |
| `enveda_0_4` | 0 / 0 | 3 / 0 |
| `timsbench` | 0 / 0 | 1 / 0 |
| `np_cho` | 0 / 0 | 4 / 8 |
| `dev_pubchem_only` | 0 / 0 | 9 / 8 |
| `dev_0_4` | 0 / 0 | 47 / 39 |

[`phase2_mechanism.py`](phase2_mechanism.py) ([`phase2_mechanism.json`](phase2_mechanism.json)) looks at the
23 natural-product molecules that move in Condition B. Of the 14 that enter, 10 have the answer on a v2 row
(the v2 rescues, 6 at place 4 and 4 at place 5) and 4 have it on a row of the `live` pool. All 9 that leave had
the answer on a `live` row, and in none of them did a v2 row take a place in the first 25. So 13 of the 23
moves are not v2 rescues: the specialist scored the `live` rows differently once the v2 rows were in the pool.
They net to -5 answers, and the 10 rescues to +10.

**The v2 rows in the ranking** (`noref`; `twins` within 2 rows): 167 v2 rows on 154 molecules reach the first
25 places in Condition A, and 195 in Condition B. They rescue 33 answers in Condition B on `dev_0_4`, all new
against Reach v2: 10 on `np_annotated` (2 Enveda natural products, 1 TIMS Bench plant standards, 7 Public
natural products) and 23 on GNPS timsTOF stress.

**Sensitivity readings of the 66 two-SMILES pairs** (the reviewer's condition; neither changes the verdict):

| Slice | (a) no credit for the 2 answer molecules, `noref` | (b) refitted without the 66 pairs, `noref` |
|---|---|---|
| `np_annotated` | +0.0003 [-0.0002, +0.0008] | +0.0004 [-0.0001, +0.0009] |
| `enveda_0_4` | +0.0003 [-0.0004, +0.0012] | +0.0004 [-0.0002, +0.0014] |
| `timsbench` | +0.0044 [0.0000, +0.0118] | +0.0029 [0.0000, +0.0088] |
| `dev_pubchem_only` | -0.0001 [-0.0010, +0.0009] | -0.0001 [-0.0010, +0.0009] |

In `twins`, both read +0.0003 and +0.0004 on `np_annotated`, and `dev_pubchem_only` reads +0.0000.

**`k = 4`, for information** (`live_mmpv2k4_v1_reachv2`): `np_annotated` +0.0002 [-0.0002, +0.0007] in `noref`
and +0.0003 [-0.0002, +0.0007] in `twins`; `dev_pubchem_only` -0.0004 [-0.0013, +0.0005]; `enveda_0_4`
+0.0004 [-0.0005, +0.0016]. It is no better than `k = 8`, so it is no lead for a second run.

**The judge** (`judge.py lao --tier dev04 --track track2`, against the frozen cube baseline Wave D + S4 +
Track 1A): `KEEP` in both modes for the baseline and for the variant. `np_annotated` Net@25%: baseline
+0.0244 [+0.0227, +0.0262], variant +0.0248 [+0.0231, +0.0265] in `noref`; +0.0246 and +0.0250 in `twins`.
`dev_pubchem_only`: +0.0083 and +0.0082 in `noref`. The judge's `dirs` reading of Condition A
(`--no-log`) gives `INCONCLUSIVE`: `np_0_4` -0.0004 [-0.0007, -0.0002] in `noref`, within noise. That reading
is against the frozen cube baseline, not Reach v2. Reach v2 has the same Condition A cost (the judge's
`H_mrr25` on `np_annotated` is -0.0005 for both), so v2 adds none of it.

**The specialist's out-of-fold fit** (mean over the natural-product datasets): AUROC 0.9632 and AP 0.7253 on
the baseline pool, 0.9552 and 0.6859 on the `k = 8` pool, 0.9553 and 0.6860 without the two-SMILES pairs,
0.9574 and 0.6958 at `k = 4`. The pools hold different rows, so these numbers are not a paired comparison.
Every monotone logit weight is `>= 0` in every fit.

**The decision rule, condition by condition:** DROP 1 (place-1 loss) no; DROP 2 (judge not `KEEP`) no; DROP 3
(Condition A harm) no; DROP 4 (`np_annotated` `noref` at or below zero) no. KEEP 5 (`np_annotated` interval
above zero) fails; KEEP 6 (`enveda_0_4` and `timsbench` not below zero, both modes) holds; KEEP 7
(`dev_pubchem_only` `noref` not below zero) fails, at -0.0001; KEEP 8a and 8b fail with 5 and 7; KEEP 9 holds.

**What this means for the next experiment.** Under `REACH_V2_POLICY`, each new Condition B answer that a
generator adds to the `live` pool is worth at most 0.25 x 1/4 / 1,029 = +0.00006 Net@25% on `np_0_4` (place 4
at best). To clear +0.005, a generator needs at least 83 new answers there, all at place 4, with no churn.
v2 has 43. A generator idea for this pool
should show that count at Stage 1 before any Stage-2 scoring is paid for. Raising the ceiling is a question
for the placement policy, not for the MMP library.

## Hypothesis

The v1 library (`build/track2_mmp_edit/coconut_mmp_lib.json`, 6,200 one-cut transforms) misses many answers
that are one edit away from a structure the pipeline already holds, because of three limits in
`pipeline/formula_to_isomer/mmp_edit_gen.py`:

1. **(a) One-cut mining is too narrow.** The default RDKit cut pattern cuts only bonds next to a neutral,
   non-carbonyl carbon, so it never cuts ester, amide, ether or aryl-heteroatom bonds. And v1 counted the heavy
   atoms of an R-group as RDKit's count minus 1 for the attachment point, but RDKit does not count that point.
   So v1 dropped every one-atom R-group (-CH3, -OH, -Cl, -F).
2. **(b) No ring edits.** v1 cannot add or remove a ring double bond, swap a ring O for CH2 or NH, or close a
   catechol or a guaiacol into a methylenedioxy ring.
3. **(c) No two-cut edits.** v1 cannot change a small linker between two kept fragments.

Fixing them should rescue more answers in Stage 1 without leaking the answers.
The coordinator predicted, before the run, 15 to 30 new disjoint Stage-1 rescues on `np_0_4`.

## What was built

All of it is in `pipeline/formula_to_isomer/mmp_edit_gen.py`, behind options that default to v1 behaviour.
With every option off, the module gives exactly the v1 output: `pipeline/tests/test_mmp_edit_v2.py` checks
the hash of the v1 output for both mining and applying, against hashes taken before the change.

- **(a)** `cut_pattern=V2_CUT_PATTERN` (`[!#1]!@!=!#[!#1]`: every acyclic single bond between two heavy atoms)
  and `exact_heavy=True` (the heavy-atom count fixed). The mining uses `max_r_heavy=28`, `min_pair_count=2`
  and larger top-K caps (5,000 same-formula swaps, 15,000 other swaps, 3,000 additions, 3,000 deletions).
- **(b)** 14 ring-edit operators (`RING_EDIT_OPS`): ring C-C dehydrogenation and hydrogenation, ring
  double-bond shift, ring O to CH2 and back, ring O to NH and back, ring O/CH2 swap, and catechol, guaiacol
  and veratrole to methylenedioxy and back. Hydrogenation also covers the pyranone and pyridone rings that
  RDKit calls aromatic (flavone to flavanone, coumarin to dihydrocoumarin), but never a benzene ring or a
  fused bond. Each edit is keyed by its operator and the radius-1 environment of its atoms. An edit is
  applied only when COCONUT holds at least 2 pairs of that operator and environment in which both members
  are kept (non-banned) structures.
- **(c)** Two-cut swaps of a small middle fragment (at most 8 heavy atoms) between two kept outer fragments.
  They run only on seeds of Rank 1-2 (Mode A) and on reference parents with modified cosine `>= 0.65`
  (Mode B).
- `MMPApplyConfig` (a frozen dataclass) holds the v2 application options. `MMPApplyConfig.from_library()`
  reads the library's own cut pattern, heavy-atom rule and defaults. `apply_cfg=None` (the default of
  `generate_mmp_seed_edits` and `generate_mmp_parent_edits`) keeps the v1 path.

Every candidate keeps the Track 2 contract of v1: `prior = 0.0`, never place 1, and it enters the ranking only
through the `LocalIsomerSpecialist` under `kmax <= 2`. This phase changes no ranking.

### Leakage guard

The v2 library is mined with v1's `collect_banned_keys()`: the answers of the four dev datasets in every fold,
`legacy-pipeline/benchmark/frozen/final_slice_t1.txt`, `exclude_keys.txt` and `exclude_alias_keys.txt`
(15,330 keys). It removed 7,655 of 471,562 COCONUT rows before any mining step. Every transform of every kind
(one-cut, ring edit, two-cut) is counted only from pairs of kept structures. `casmi_files_read == 0`.
`test_banned_key_cannot_contribute_any_transform` bans one member of each pair in a small pool and shows that
the one-cut swap, the ring edits and the two-cut swaps of those pairs disappear, and that the reduced library
cannot make the banned structure again.

## The v2 library

| | v1 | v2 |
|---|---:|---:|
| Transforms | 6,200 | 33,646 |
| Distinct formula changes | 1,309 | 3,373 |
| Same-formula swaps | | 5,000 |
| Other one-cut swaps | | 15,000 |
| Additions (H to R) | | 3,000 |
| Deletions (R to H) | | 3,000 |
| Ring edits (operator, environment) | 0 | 1,646 |
| Two-cut swaps | 0 | 6,000 (2,000 same-formula) |

Every top-K cap was reached, so the caps bound the library. Mining took 44 min 47 s on 5 processes
(peak 7.3 GB RAM). Record: [`mmp_v2_library_summary.json`](mmp_v2_library_summary.json); script:
[`mine_v2_library.py`](mine_v2_library.py).

The library is outside git, in this worktree's `build/`:
`build/track2_mmp_edit_v2/coconut_mmp_lib_v2.json`, 4,299,683 bytes, SHA-256
`180313e44aedc7c120b9726fe362d26d1e5e7ff2c37b1b5c1a7617ad9050006d`.

## Stage-1 reach (Condition B, `noref`, folds 0-4)

Script: [`stage1_benchmark.py`](stage1_benchmark.py); record:
[`stage1_disjoint_dev04.json`](stage1_disjoint_dev04.json) (33 min 47 s on 5 processes).

The baseline is the Unified Reach v2 Stage 1 as raw generator reach, run the way the v1 failure audit ran it:
`vnp1` (24 per molecule), then `regio_swap` (120), then `vnp2` (24), then `glyco_recomb` (24 + 32), each on
the molecules still missed, then `mmp_edit` v1 at the v1 benchmark caps (Mode A 64 per molecule, Mode B 16
parents at modified cosine `>= 0.45`, the top 200 formula changes, 64 per molecule). `mmp_edit` v1 and v2
then run on every molecule at the same caps (v2 with the top 400 formula changes). A **disjoint rescue** is a
molecule whose answer v2 generates and the whole baseline misses.

| Dataset | Molecules | Baseline reach | Missed | v2 disjoint rescues | Reach with v2 | v2 candidates added per molecule | Answers in the added pool | Precision of the added pool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 146 (86.90%) | 22 | **3** | 149 (88.69%) | 43.49 | 38 | 0.52% |
| TIMS Bench plant standards | 17 | 12 (70.59%) | 5 | **0** | 12 (70.59%) | 24.59 | 1 | 0.24% |
| Public natural products | 844 | 610 (72.27%) | 234 | **22** | 632 (74.88%) | 43.66 | 160 | 0.43% |
| **`np_0_4`** | **1,029** | **768 (74.64%)** | **261** | **25** | **793 (77.07%)** | | 199 | |
| GNPS timsTOF stress | 2,341 | 1,061 (45.32%) | 1,280 | **101** | 1,162 (49.64%) | 45.98 | 340 | 0.32% |

The early-stop rule (fewer than 12 disjoint rescues on `np_0_4`) is not triggered: 25. The coordinator's
prediction was 15 to 30.

Disjoint rescues by fix (the transform type that generated the answer):

| Dataset | (a) one-cut | (b) ring edit | (c) two-cut |
|---|---:|---:|---:|
| Enveda natural products | 2 | 0 | 1 |
| Public natural products | 12 | 4 | 6 |
| GNPS timsTOF stress | 58 | 4 | 39 |

(The one-cut column also counts additions and deletions. In the record, `disjoint_by_fix` names them
`a_one_cut`, `b_ring_edit` and `c_two_cut`.)

**v2 runs in addition to v1, as a union.** v2 alone misses some molecules that v1 reaches: Enveda natural
products 2, TIMS Bench plant standards 1, Public natural products 10, GNPS timsTOF stress 22. In all 35 the
transform that found the answer is in the v2 library too. The answer is lost to the per-molecule and
per-parent caps: the larger library makes more products, and they crowd the answer out of the capped lists.
So v2 must not replace v1. It runs beside it, and its candidates are those whose key the v1 pool lacks.

## Stage-1 pre-filter: how many rescues survive a cut

v2 adds about 44 candidates per molecule, with a precision of 0.2% to 0.5%. Stage 2 cannot take them all,
because the budget for all generators together is 24 to 32 candidates per molecule. So the added pool must be
cut hard before Stage 2.

Script: [`stage1_prefilter.py`](stage1_prefilter.py); record:
[`stage1_prefilter_dev04.json`](stage1_prefilter_dev04.json) (76 min on CPU, 5 cores).

The added pool of each molecule (v2 keys that the v1 pool lacks) is scored with the two Stage-1 scorers of
`deep_reach_wide`: `ens4_AB_ema` and `FLARE v2`. It is ranked by `score_and_select_pool_for_mol`
(z-scores within the molecule, `0.55 x FLARE v2 + 0.45 x ens4`) and cut to the top `k`. 152,208 pairs were
scored. Twelve molecules (one of Public natural products, 11 of GNPS timsTOF stress) are not in the scorers'
known-candidate set; none has a v2 candidate, so none is a rescue.

| `k` per molecule | Stage-2 pairs, `np_0_4` | Stage-2 pairs, all dev04 | `np_0_4` rescues kept (of 25), neural ranking | `np_0_4` rescues kept, generator order | Enveda rescues kept (of 3) | GNPS rescues kept (of 101) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,017 | 3,289 | 5 | 7 | 0 | 23 |
| 2 | 2,021 | 6,545 | 9 | 7 | 0 | 31 |
| 3 | 3,013 | 9,772 | 14 | 7 | 0 | 41 |
| 4 | 3,993 | 12,976 | 14 | 10 | 0 | 44 |
| 6 | 5,906 | 19,277 | 17 | 10 | 0 | 52 |
| **8** | **7,779** | **25,455** | **20** | 12 | **2** | 58 |
| 12 | 11,356 | 37,336 | 21 | 14 | 3 | 68 |

On every row with `k` of 2 or more, the neural ranking keeps more rescues than the generator's own order;
at `k = 1` the generator's order keeps 7 and the neural ranking 5.
(The generator-order column cuts the pool in its own order: Mode B rows by parent modified cosine and pair count,
then Mode A rows by pair count.)

**The Enveda natural products rescues do not survive a hard cut.** Their answers are at places 7, 7 and 12 of
their molecules' added pools, so none survives at `k <= 6`. On Public natural products, 14 of 22 survive at
`k = 3` and 18 at `k = 8`.

**Chosen cut: `k = 8`, used for Stage 2 only.** It keeps 20 of the 25 `np_0_4` rescues and 2 of the 3 on Enveda
natural products, and adds 7.6 candidates per molecule. The Reach v2 end-to-end run on TIMS Bench plant
standards ([`../track2_reach_v2_wire/README.md`](../track2_reach_v2_wire/README.md)) generated 318 candidates
for 17 molecules (18.7 per molecule). So `k = 8` gives about 26 per molecule, inside the budget.

The cuts are nested: the top 3 and the top 4 are inside the top 8. So one Stage-2 scoring pass at `k = 8`
lets Phase 2 compare `k = 3`, `4`, `6` and `8` on folds 0-4 without scoring again. A smaller `k` is the
cheaper choice if Phase 2 shows that 8 adds harm.

## Stage-2 pairs and the scoring plan

### The reviewed table: Condition B, `noref`

Script: [`stage2_candidates.py`](stage2_candidates.py); record:
[`stage2_candidates_k8.json`](stage2_candidates_k8.json).

At `k = 8` the net-new Condition B `noref` pairs (v2 keys that the benchmark v1 pool lacks) were:

| Dataset | Pairs | Molecules | Distinct SMILES |
|---|---:|---:|---:|
| Enveda natural products | 1,256 | 168 | 1,256 |
| TIMS Bench plant standards | 115 | 16 | 115 |
| Public natural products | 6,408 | 833 | 6,298 |
| GNPS timsTOF stress | 17,676 | 2,272 | 17,007 |
| **Total** | **25,455** | | |

The pre-run review passed this table (commit `f83ab4d7`), with one gap: Phase 2 reads both conditions in both
modes, and the table held Condition B `noref` only. The next two sections close the gap. No pair has been
scored and no GPU has been allocated.

### All four cases, and the pool that Phase 2 subtracts

Script: [`four_cases.py`](four_cases.py); record: [`four_cases_k8.json`](four_cases_k8.json).

`four_cases.py` builds the v2 pools of the four cases on folds 0-4 of the four datasets, with the same
generator settings and the same `k = 8` pre-filter as the reviewed table:

- **Condition B** (answer deleted): the answer's keys are deleted from the index and are not allowed as
  parents. The seeds are the top 5 of the mode's `wave_d_s4_t1a` ranking without the answer, and the top
  formulas come from that ranking without the answer.
- **Condition A** (answer present, as in production): the seeds are the top 5 of the mode's ranking, so the
  answer may be a seed; no parent is excluded and nothing is deleted. No Condition B pool is reused.
- `noref` and `twins` differ by the mode's ranking and the mode's hide file.

The labels never enter the generation, the pre-filter or the choice of `k`. The truth keys only delete the
answer in Condition B, as the Phase 2 harness does, and count answers for the record.

Checks of the method:

- `noref`/B generated again for Enveda natural products and TIMS Bench plant standards is identical, row for
  row, to the reviewed generation (`--check-noref-b`).
- Under the reviewed subtraction, the `noref`/B selection of each of the four datasets equals the reviewed
  table row for row.

**The subtraction that Phase 2 uses: the installed `live` pool.** Phase 2 is judged against the installed
Reach v2 `live` pool (`INPUTS/track2_reach_v2/score_cache/pools/<dataset>_<mode>_live.parquet`: wide,
glyco and v1 MMP at production settings). So the v2 candidates that Phase 2 adds are the v2 rows whose key
is not in the `live` pool of the same dataset, mode and condition, cut to the top 8 by the same pre-filter.
Production generates that same pool, so the production wiring can subtract exactly what Phase 2 subtracts,
and the pre-run reviewer's demand that Phase 2's numbers transfer to production is met without making the
wide benchmark v1 pool in production. The reviewed table
subtracted the benchmark v1 pool (64 + 64 candidates from 16 parents at modified cosine 0.45). That pool
removed some v2 candidates that the `live` pool does not hold, so it threw away answers that no pool of
Phase 2 would then reach.

New answers in Condition B: molecules whose answer the v2 pool holds and the `live` pool does not
(`noref`; `twins` gives the same numbers on every dataset). "Molecules" counts the molecules of folds 0-4 that
have a known-candidate z-scale: one of Public natural products and 11 of GNPS timsTOF stress have none and get
no v2 candidate, as in the pre-filter sweep. So `np_0_4` counts 1,028 of the judge's 1,029.

| Dataset | Molecules | Answer already in the `live` pool | Benchmark subtraction, before the cut | Benchmark subtraction, top 8 | **`live` subtraction, before the cut** | **`live` subtraction, top 8** |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 135 | 7 | 4 | 10 | **6** |
| TIMS Bench plant standards | 17 | 13 | 0 | 0 | 1 | **1** |
| Public natural products | 843 | 531 | 36 | 27 | 60 | **36** |
| **`np_0_4`** | **1,028** | **679** | **43** | **31** | **71** | **43** |
| GNPS timsTOF stress | 2,330 | 802 | 142 | 69 | 235 | **110** |

These are Stage-1 counts: no answer is placed yet. The baseline here is the installed `live` pool, not the
raw-generator cascade of the earlier sections, so the numbers differ from the 25 disjoint rescues there. The
`live` subtraction keeps 43 new `np_0_4` answers at `k = 8`; the benchmark subtraction keeps 31.

Pairs at `k = 8` under the `live` subtraction:

| Dataset | `noref`/B | `noref`/A | `twins`/B | `twins`/A | Union of the four | Already scored in the installed table | **To score** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 1,257 | 1,250 | 1,257 | 1,250 | 1,582 | 242 | **1,340** |
| TIMS Bench plant standards | 108 | 107 | 108 | 107 | 134 | 21 | **113** |
| Public natural products | 6,436 | 6,404 | 6,436 | 6,404 | 8,218 | 1,128 | **7,090** |
| GNPS timsTOF stress | 17,848 | 17,821 | 17,848 | 17,821 | 22,778 | 2,162 | **20,616** |
| **Total** | | | | | **32,712** | **3,553** | **29,159** |

The `noref` and `twins` counts are equal, but the pools are not identical: they differ by 24 rows on
Enveda natural products, 0 on TIMS Bench plant standards, 204 on Public natural products and 218 on GNPS
timsTOF stress (rows of one mode and not the other, over both conditions).

A pair is one `(molecule_id, key)`. The union keeps a pair once with the SMILES of its first case (`noref`/B,
`noref`/A, `twins`/B, `twins`/A); one pair of GNPS timsTOF stress has two SMILES between cases. 65 pairs that
the installed table already scored carry another SMILES there (10 Enveda natural products, 18 Public natural
products, 37 GNPS timsTOF stress). The harness reads scores by `(molecule_id, key)`, so they are not scored
again.

Where the 25,455 reviewed rows went (`reviewed_rows` in the records): 17,360 are in the table to score,
4,314 are already scored in the installed table, and 3,781 are no longer in the top 8 under the `live`
subtraction. None is lost (a row that is still selected but neither scored nor in the table): `build` fails
on any. One of the 17,360 rows in the table to score carries another SMILES there (the union kept another
case's SMILES for that key). The pairs of the reviewed table are therefore no longer an exact subset of the new table, by design:
the coordinator's two new rules (do not score a pair twice; subtract the `live` pool) remove some of them.

### One Colab session

Script: [`stage2_merge_plan.py`](stage2_merge_plan.py); records:
[`stage2_merge_check.json`](stage2_merge_check.json) and the zero-cost plan
[`stage2_colab_plan_all.json`](stage2_colab_plan_all.json). Its `build` step:

- merges the four tables to score into one candidates table (29,159 rows, 3,286 molecules, 27,500
  distinct SMILES) with a `molecule_id -> dataset` map beside it;
- builds one spectra table from each dataset's `up_to_3_spectra` rows of its own molecules (6,794 rows);
- checks that no molecule_id occurs in two datasets, that no pair occurs twice, that every candidate molecule
  has a spectrum, and that the candidates and the spectra both split back by dataset without loss;
- checks that no pair to score is in the installed score table, that each dataset's table is its union minus
  the installed pairs, that every pair of every case pool is either to be scored or already scored, and that
  no reviewed row is lost;
- splits the table into two sessions of equal size (by molecule) only when it passes 60,000 pairs. It does
  not: one session, `mmp-v2-all`.

It writes the plan with `colab_batch_score.build_plan`, which never calls the `colab` CLI. The profile is
`wave_d_s4_t1a`, the profile of the installed scores.

**The coordinator's command** (one session, `L4` with `T4` fallback, no `A100`):

```
cd /home/dean/mass-spec-exp-w5-mmp-edit-v2 && .venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode colab --candidates /home/dean/mass-spec-exp-w5-mmp-edit-v2/build/track2_mmp_edit_v2/stage2_merged_all/candidates.parquet --spectra /home/dean/mass-spec-exp-w5-mmp-edit-v2/build/track2_mmp_edit_v2/stage2_merged_all/spectra.parquet --out /home/dean/mass-spec-exp-w5-mmp-edit-v2/build/track2_mmp_edit_v2/stage2_scores_all --profile wave_d_s4_t1a --session mmp-v2-all --gpu L4 --fallback-gpu T4 --timeout-seconds 3300 --max-cu-budget 2.2
```

Then, after the run:

```
cd /home/dean/mass-spec-exp-w5-mmp-edit-v2 && .venv/bin/python -I pipeline/results/track2_mmp_edit_v2/stage2_merge_plan.py verify-split
```

**Compute units, upload and VM set-up counted.** The session uploads 2,552 MB, almost all of it checkpoints,
and scores with the full stack (`ens4`, `GLACIER v2`, `FLARE v1`, `FLARE v2`, `ICEBERG`).
`--max-cu-budget` and `--timeout-seconds` bound only the remote job. Upload and set-up are billed too, and
the runner does not bound them, so the estimate adds them with stated speeds.

| | `L4` (2.33 per hour) | `T4` (1.2 per hour) |
|---|---:|---:|
| Expected | 1.15 | 0.59 |
| Worst case, remote job only (the whole 3,300 s limit) | 2.14 | 1.10 |
| **Worst case, with upload and set-up** | **2.92** | **1.50** |

How the numbers are made (`cu_estimate` in `stage2_merge_plan.py`; the inputs are in the record):

- Remote job: 60 s to load the models plus 0.047 s per pair on `T4`, from two earlier runs of the same
  stack on one `T4` (the `deep_reach_wide` record: 28,592 pairs per session in about 23 billed minutes, and
  10,781 pairs in 538 s). That gives 1,431 s for 29,159 pairs, inside the 3,300 s limit with a margin of
  2.3 times. `L4` is assumed to be no slower than `T4`; its speed on this stack has not been measured.
- Upload and set-up: expected 15 MB/s and 3 minutes of set-up (350 s); worst case 3 MB/s and 6 minutes of
  set-up and teardown (1,211 s). No upload speed of this account is on record. The reviewer's worst case for
  the old table, about 2.5 on `L4` with a 3,000 s limit, assumed about 14 minutes of overhead; this estimate
  assumes about 20 minutes.
- `--timeout-seconds 3300` is the runner's hard cap. `--max-cu-budget 2.2` is just above the remote worst
  case on `L4` (2.136), so the guard does not block the run and refuses any plan above it.

**How a failed or partial run is detected.**

1. **During the run**, `colab_batch_score.py --mode colab` exits non-zero when no GPU can be allocated inside
   the balance guard (more than 1,000 compute units) and the cap of two sessions; when the remote job runs
   past 3,300 s; when the remote job shows no log or GPU activity for 600 s; or when the downloaded
   `scores.parquet` does not match the SHA-256 in `scores.record.json`. In every case it stops the session
   in a `finally:` block; `colab sessions` must then show no `mmp-v2-all`. The remote job writes
   `scores.parquet` only at its end, in one atomic step, so a run that stopped early leaves no scores file.
   There is no resume: run the whole session again.
2. **After the run**, `stage2_merge_plan.py verify-split` exits 1 and writes `stage2_scores_verify.json` with
   `ok: false` when any of these holds:
   - there is no `scores.parquet` (a failed run) or no `scores.record.json`;
   - a pair of the table has no score row (a partial run), a row is duplicated, a row is not in the table,
     or a row carries another SMILES;
   - the record's row count, its input-table SHA-256 or its output SHA-256 disagrees, the record has no
     `candidates_sha256` or no `counts.n_failed`, or it counts failures on more than 0.1% of the rows;
   - the run does not carry the installed scores' provenance: profile `wave_d_s4_t1a`, all five scorers,
     `parity_config.tf32_disabled` true, and the same checkpoint names and SHA-256 values as the installed
     manifest (`score_cache_manifest.json`);
   - any of the four `ens4` cosines, `FLARE v1` or `FLARE v2` is not finite on a row, or a row has neither a
     `GLACIER v2` nor an `ICEBERG` value. These are the installed ingest's rules
     (`run_phase2_eval.run_ingest`). The harness skips a pair whose combined score is not finite without a
     message, so a looser check could lose v2 rows in Phase 2 without notice. The pre-run review found the
     first version of `verify-split` looser (99% finite per column, `GLACIER v2` and `ICEBERG` not required);
     this version applies the ingest's rules;
   - a pair of the four cases' union, or of any case pool, has a score neither in the installed table nor
     in this run, or this run scored a pair that the installed table already holds.

   Only when every check passes does it write this run's scores by dataset,
   `build/track2_mmp_edit_v2/stage2_scores/<dataset>.parquet` (the harness's column names), and the Phase 2
   score cache, `build/track2_mmp_edit_v2/phase2_cache/<dataset>_stage2_scores.parquet`: a copy of the
   installed rows plus this run's rows, in the harness's columns.

## Conditions left open for later gates

The pre-run review of `f83ab4d7` passed with these conditions. Phase 2 and the production wiring must meet them.

1. **Report the timsTOF natural-product sets and the unseen molecules on their own.** The pre-filter
   (`ens4_AB_ema`, `FLARE v2`) and the Stage-2 stack use models that were trained on most molecules of Public
   natural products and GNPS timsTOF stress. So the pre-filter's survival of 18 of the 22 Public natural
   products rescues at `k = 8` may be inflated. Phase 2 reports Enveda natural products, TIMS Bench plant
   standards and the molecules the ranker never saw (`trained_on` false) on their own, beside `np_0_4`.
   A check on the CPU found that the repository's rule for `trained_on` (the judge's and the readings':
   in the cleaned table and in neither legacy dev tier, from `catalog.population`) marks **none** of the
   3,370 molecules of folds 0-4 as trained on: 0 of 168 Enveda natural products, 0 of 17 TIMS Bench plant
   standards, 0 of 844 Public natural products and 0 of 2,341 GNPS timsTOF stress. The development folds
   are the molecules that the archived ranker never saw. So under that rule the "never seen" readings equal
   the full slices; `phase2_driver.py` computes the mask again and reports its counts. FLARE v2 also banned
   every never-seen development answer from its training (`pipeline/results/flare_v2/scripts/prepare_data.py`).
   The rule does not cover every Stage-2 model, so Enveda natural products and TIMS Bench plant standards
   stay the readings to trust.
2. **Phase 2 subtracts the installed `live` pool, and production must subtract the same pool.** The v2
   candidates of Phase 2 are the v2 keys that the Reach v2 `live` pool of the same dataset, mode and condition
   lacks, cut to the top 8 by the pre-filter. The pre-filter ranks that set, so the top 8 depend on it. The
   `live` pool is what production generates (wide, glyco, and v1 MMP at 4 + 4 from 12 parents at modified
   cosine `>= 0.50`), so the production wiring must subtract the keys of the pool it has just generated,
   before the pre-filter. It must not subtract the benchmark v1 pool (64 + 64 from 16 parents at `>= 0.45`),
   which the reviewed table used: that would change the top 8, and Phase 2's numbers would not transfer.
   The `live` subtraction also reaches more answers (the table in "All four cases" above).
3. **CASMI answers are not banned from mining.** The mining bans the dev answers of every fold, the held-out
   final slice and the exclusion lists, and reads no CASMI file (`casmi_files_read == 0`). That is right for
   Phase 2, which reads folds 0-4 only. A CASMI 2022 transfer or CASMI 2017 answer may still be a member of
   a mined pair, and then a transform could make it again from a kept neighbour. So before any locked CASMI
   read, the library must be mined again with the CASMI answer keys banned under the CASMI lock, or the
   record of that read must say why the check is still valid.
4. **Ring edits with only 2 or 3 supporting pairs.** Of the 1,646 ring-edit transforms, 539 have 2 pairs and
   243 have 3. No `np_0_4` rescue used one: the 4 Public natural products ring-edit rescues used transforms
   with 25, 291, 571 and 1,376 pairs. One GNPS timsTOF stress rescue used a transform with 2 pairs. The
   `k = 8` pairs that come from these weak ring edits are counted per case in
   [`four_cases_k8.json`](four_cases_k8.json) (`ring_edits_with_2_or_3_pairs`). If ring edits add harm in
   Phase 2, test `min_ring_env_count = 4` first.
5. **The two-SMILES pairs (from the review of `2033aa7a`).** `key` joins tautomers, stereoisomers and
   protonation states of one skeleton, and the scorers do not treat those as the same input (the reviewer
   measured FLARE v2 moving by a median of 0.002 to 0.003, at most 0.020, and the pre-filter's ens4 z by a
   median of 0.016). For 65 pairs the installed table already holds a score computed on another SMILES, and
   1 pair of GNPS timsTOF stress has two SMILES between the cases; the run scores each pair once. Two of the
   66 are answers in Condition B: Enveda natural products `ev-4e20145f575d3a42` (key `NYHBQMYGNKIUIF`) and
   GNPS timsTOF stress `ev-844f12739d099d37` (key `IFNZBPOTTLVKSI`). `phase2_cache.py` finds the same 66
   pairs and the same 2 answer molecules on the CPU (the pairs whose v2 row carries another SMILES than the
   score row of the pair). The Phase 2 verdict must hold in two sensitivity readings: (a) no credit for the
   v2 rows of these 2 answer molecules, and (b) the v2 rows of the 66 pairs dropped (the rule in "Phase 2:
   the decision rule" below).
6. **The top-2 formulas come from another list than production's (from the review of `2033aa7a`).**
   `four_cases.py` (`seeds_and_formulas`) and `stage1_benchmark.py` take each molecule's top 2 formulas from
   the frozen top-100 ranking (`ranked.parquet`). Production (`pipeline/isomer_rank/deep_reach_stage.py`,
   lines 1257 to 1276) and the installed `live` pool take them from all candidates. The reviewer counted 686
   molecules where the two rules differ, and 3 where the answer's formula is affected (1 Public natural
   products, 2 GNPS timsTOF stress). So the v2 pools of Phase 2 are slightly narrower than production's would
   be. They were not generated again. If the change is kept, the production wiring must use the rule that was
   measured here (the top-100 ranking), or the difference must be measured again.

## Phase 2: the inputs and the driver

Phase 2 runs on the CPU after the coordinator's Colab session (`mmp-v2-all`, started at 23:24 UTC on
2 December 2026 after the reviewer's `PASS` on `2033aa7a`). The steps, in order:

1. `stage2_merge_plan.py verify-split` checks the run (above) and writes the Stage-2 tables of the Phase 2
   cache, `build/track2_mmp_edit_v2/phase2_cache/<dataset>_stage2_scores.parquet` (the installed rows plus
   this run's rows).
2. [`phase2_cache.py`](phase2_cache.py) `build` completes that folder. It copies the installed generator
   files of the `live` pool (`wide`, `glyco_live`, `mmp_live`) and checks each against `INSTALLED.json`. It
   writes three MMP slot files per dataset and mode, each holding the installed `mmp_live` rows and then v2
   rows: `mmp_live_v2` (`k = 8`), `mmp_live_v2x` (`k = 8` without the 66 two-SMILES pairs) and
   `mmp_live_v2k4` (pre-filter ranks 1 to 4). It also writes `two_smiles_pairs.json` and the score manifest.
   The v2 rows take the live generator's row format (`mmp_edit_gen.merge_mmp_sources`): `sources`,
   `mmp_parent_modcos`, `mmp_count`, `mmp_type`, `n_routes`, and `mmp_seed_ens4` for seed edits; a key that
   both a grounded parent and a seed made carries both sources and two routes. The rows carry no seed rank
   and no matched-peak count, because the live rows carry neither, so the specialist reads the same fields
   for both. `ms2_support` is 0, as for every MMP row.
3. [`phase2_driver.py`](phase2_driver.py) `run` (with `python -B`) loads the frozen harness by path from
   `/home/dean/mass-spec-harness-reach-v3-6cf292aa` (commit `6cf292aa`; it checks that the checkout is clean
   and has no `build/`, before and after). It sets the harness's `EVAL_DIR` to
   `build/track2_mmp_edit_v2/phase2/eval/` and its `RECORD_DIR` to this folder. It writes nothing in the
   harness checkout.

The driver's checks, any of which stops the run: every installed pair maps to exactly the same
combiner-scale values from our cache as from the installed one; every molecule without a v2 row gives the
baseline's exact features; no v2 row is dropped for want of a finite Stage-2 score (the harness would skip
it without a message, so the count must be 0); the two-SMILES answer molecules found with the harness's
truth keys are the cache's.

A dry run of steps 2 and 3 on made-up scores (in a temporary folder, without the judge) ran end to end:
`phase2_cache.py` found the 66 pairs and the 2 answer molecules, and the driver ran all four pools in both
modes in 7 minutes (439 s), with every check passing and the harness checkout still clean. Its numbers mean nothing and are not recorded.

## Phase 2: the decision rule (written and committed before the scores exist)

**What is compared.** The variant `live_mmpv2_v1_reachv2` against the baseline `live_v1_reachv2`, molecule
by molecule, on folds 0 to 4 of the four development datasets, in `noref` and `twins`. Both run on the frozen
Reach v3 harness: the same pool composition (wide + glyco slot + MMP slot), feature schema v1, a specialist
refitted by 5-fold out-of-fold training on each pool, and the shipped placement `REACH_V2_POLICY` (at most 2
generated candidates, never above place 4). The baseline reads the installed cache. The variant reads our
cache, where the MMP slot holds the installed `mmp_live` rows and then the v2 rows at `k = 8`. The cut `k = 8`
was fixed in Phase 1, before any Stage-2 score existed. Paired differences use the harness's `paired_table`
(95% bootstrap intervals, 10,000 resamples, seed 2026). Net@25% = 0.75 x H (Condition A) + 0.25 x G
(Condition B).

**DROP** when any of these holds:

1. A loss at place 1: a molecule of `dev_0_4` whose answer is at place 1 in the baseline's Condition A and
   not in the variant's (either mode), or the judge's `H_top1` on `dev_0_4` is not 0.
2. The variant's `judge.py lao --tier dev04` is not `KEEP` in `noref` or in `twins` (Track 2's gate against
   the frozen cube baseline).
3. Harm in Condition A against the baseline (`noref`): `delta_H` on `np_0_4` below `-0.0005` with the
   interval below zero, or `delta_H` on `enveda_0_4` or `dev_pubchem_only` below `-0.005` with the interval
   below zero.
4. `delta Net@25%` on `np_annotated` in `noref` is zero or below.

**KEEP** when no DROP condition holds and all of these hold:

5. `delta Net@25%` on `np_annotated` in `noref` is above zero with its 95% interval above zero, and is zero
   or above in `twins`.
6. `delta Net@25%` is zero or above on `enveda_0_4` and on `timsbench`, in both modes (the ruling of
   1 December 2026: never ship a change that lowers Enveda natural products or TIMS Bench plant standards).
7. `delta Net@25%` is zero or above on `dev_pubchem_only` in `noref`.
8. Conditions 5 to 7 also hold in both sensitivity readings of the two-SMILES pairs: (a) the `k = 8` results
   with no credit for the v2 rows of the 2 answer molecules (each of their reciprocal ranks capped at the
   baseline's, so a harm stays and a gain goes), and (b) the variant `live_mmpv2x_v1_reachv2`, refitted
   without the v2 rows of the 66 pairs.
9. `delta Net@25%` is zero or above on the `np_0_4` molecules that the ranker never saw, in `noref` (all of
   them under the repository's rule; see condition 1 of the list above).

**INCONCLUSIVE** otherwise (for example a positive mean on `np_annotated` whose interval holds zero). The
driver applies the rule in code (`decide` in `phase2_driver.py`, unit-tested) and writes the verdict into
`phase2_report.json`. A failed check gives no verdict. The `k = 4` variant (`live_mmpv2k4_v1_reachv2`), the
`judge.py dirs` reading of Condition A, `np_0_4` and `np_cho` are reported, not gated: if `k = 8` is not
kept, a better `k = 4` reading is a lead for a second run, not a verdict. No CASMI file is read in Phase 2;
a `KEEP` goes to the reviewer's pre-run gate before the one external read, and condition 3 above (the CASMI
answer ban) must be met first.

**What the report holds** for every pool and mode: the paired difference with its 95% interval on
`np_annotated`, `np_0_4`, `enveda_0_4`, `timsbench`, `np_cho`, `dev_pubchem_only` and `dev_0_4`, on all
molecules and on the never-seen ones; the losses and gains at place 1 against the Reach v2 baseline and the
frozen cube; how many answers enter and leave the first 25 places in each condition; the v2 rows admitted to
the first 25 places and the Condition B rescues they make; the specialist's out-of-fold AUROC, AP and
monotone weights; and the judge's records.

**Commands** (after the scores arrive; CPU only):

```
cd /home/dean/mass-spec-exp-w5-mmp-edit-v2
.venv/bin/python -I pipeline/results/track2_mmp_edit_v2/stage2_merge_plan.py verify-split
.venv/bin/python -I pipeline/results/track2_mmp_edit_v2/phase2_cache.py build
nice -n 10 .venv/bin/python -B pipeline/results/track2_mmp_edit_v2/phase2_driver.py run
```

## Tests

- `pipeline/tests/test_mmp_edit_v2.py`: 16 new tests. They check v1 bit-exactness (golden hashes for the
  applying and the mining paths), the leakage guard, the v2 cut pattern, the fixed heavy-atom count, the
  exact formula change of all 14 ring operators, ring hydrogenation of pyranone rings only, the need for
  mined environment support, the two-cut canonical form and its round trip, the gating of two-cut swaps by
  seed rank and parent modified cosine, and config validation.
  The leakage test bans one member of each pair in a small pool. It checks that the ring edits and the
  linker's two-cut swaps disappear, that every two-cut swap left loses a supporting pair, that the reduced
  library equals, transform for transform and count for count, the library mined from the pool without the
  banned structures, and that the reduced library cannot make a banned structure again.
- The new tests and the 7 v1 tests in `pipeline/tests/test_mmp_edit.py`: 23 passed.
- `pipeline/tests/test_repo_invariants.py`: 7 passed.
- `pipeline/tests/test_mmp_edit_v2_merge.py`: 17 tests of the merge and the run check. Molecule IDs stay
  unique across datasets; a shared molecule_id or a duplicated pair is refused; the tables split back
  without loss; an unmapped molecule is refused; `verify_scores` passes a complete run and catches a partial
  run, a duplicated or extra score row, a changed SMILES, a missing column, and a record that lacks
  `candidates_sha256` or `counts.n_failed` or names another table; the installed ingest's rules (one
  non-finite dense value fails; a row with neither `GLACIER v2` nor `ICEBERG` fails; `ICEBERG` alone is
  enough); the provenance (TF32 not disabled, another profile, a missing scorer, no checkpoints, another
  checkpoint SHA-256 or another set of checkpoints all fail); the subset check and the accounting of the
  reviewed rows; the split into two sessions by molecule; the compute-unit estimate; and `run_verify_split`
  on files. It fails when `scores.parquet` is missing, when a row is duplicated, when a pool pair has a score
  neither in the installed table nor in the run, when a union pair that the installed table should hold is
  missing from it, and when the run's checkpoints or TF32 setting differ from the installed ones. After a
  complete run it writes this run's scores by dataset and the Phase 2 Stage-2 tables (the installed rows
  plus this run's rows, no pair twice).
- `pipeline/tests/test_mmp_edit_v2_phase2.py`: 9 tests of the Phase 2 inputs and driver. The v2 rows take the
  live generator's format (a key made by a parent and a seed carries both sources and two routes; no field
  that live rows lack), and `merge_reach_v2_sources` reads a v2 row as it reads a live row; bad selections
  are refused; the slot files put the v2 rows after the installed `mmp_live` rows, filter by pre-filter rank
  and by dropped pairs, and refuse a key already in `mmp_live`; the two-SMILES pairs are found in every
  case; answers entering and leaving the first 25 places and place-1 losses are counted; the no-credit
  reading caps each gain at the baseline and keeps each harm; and the decision rule gives `KEEP`, `DROP`,
  `INCONCLUSIVE` or no verdict as the README's rule says.
- `pipeline/tests/test_mmp_edit_v2_four_cases.py`: 4 tests. Condition B removes the answer from the seeds and
  the top formulas and Condition A keeps it; the two subtractions keep the generator's order and remove
  only their own keys; the union keeps the first case's SMILES and flags each case; the pool tables have the
  harness's columns and one row per molecule, condition and key.
- A dry run of `verify-split` on the real tables, with made-up scores for the 29,159 pairs in a temporary
  folder, passed: every pair of the four cases has a score in the installed tables or in the run, and the
  Phase 2 cache would hold the 145,377 installed rows plus the 29,159 new rows, no pair twice. Without a
  `scores.parquet` it fails, as it must.
- `scripts/run_tests.sh full` at commit `1d4d3a0a`: 1,071 passed, 11 skipped, 0 failed.
- `scripts/run_tests.sh full` at commit `bb1e6d6f` (the Phase 2 code): 1,083 passed, 11 skipped, 0 failed.
- The Phase 2 run, at commit `3af6a60a` with no change to the code or the rule: `verify-split` passed on the
  real scores (29,159 rows, 0 failed, 0 unsimulable; every dense score finite; GLACIER v2 or ICEBERG on every
  row; profile `wave_d_s4_t1a`; TF32 off; the installed checkpoint SHA-256 values;
  [`stage2_scores_verify.json`](stage2_scores_verify.json)); `phase2_cache.py build` found the 66 two-SMILES
  pairs and the 2 answer molecules, as the reviewer did; the driver ran in 492 s with every check passing.

## Places where the documents disagree with the live state

- The v1 record says `np_0_4` holds 1,055 molecules. That count includes the 26 molecules of the
  `external_check` fold. The judge's `np_0_4` excludes them and holds 1,029. This record uses 1,029. So the
  v1 record's "784 of 1,055 (74.3%)" and this record's "768 of 1,029 (74.64%)" are not the same count.
- The v1 record ([`../track2_mmp_edit/`](../track2_mmp_edit/)) and the Reach v2 record
  ([`../track2_reach_v2_wire/`](../track2_reach_v2_wire/)) read their score caches from worktrees that no
  longer exist (`exp-w1-t3-deep-reach`, `exp-w3-deep-reach-wide`, `exp-w4-mmp-edit`).
- `scripts/swarm_status.py cpu-budget` gave 7 cores per worker; this worker's first brief gave 5, and the
  runs up to the reviewed table used 5. The four-case runs (`four_cases.py`) used 4, as the later brief asked.

## Options proposed for `pipeline/config.py` (not added)

Production wiring is a later step, owned by other workers. Proposed options, all off by default:

| Option | Proposed value | What it does |
|---|---|---|
| `deep_reach_mmp_edit_v2` | `false` | run `mmp_edit` v2 beside the Reach v2 sources; the keys of the pool they generated (`live`) are removed before the pre-filter |
| `deep_reach_mmp_v2_lib` | `INPUTS/track2_mmp_edit_v2/coconut_mmp_lib_v2.json` | the v2 library |
| `deep_reach_mmp_v2_top_n_deltas` | `400` | formula changes searched for Mode B parents |
| `deep_reach_mmp_v2_prefilter_k` | `8` (Phase 2 to confirm against `3` and `4`) | v2 candidates per molecule kept by the `FLARE v2 + ens4` pre-filter |
| `deep_reach_mmp_v2_two_cut_min_parent_modcos` | `0.65` | two-cut swaps only on parents at or above this modified cosine |
| `deep_reach_mmp_v2_two_cut_max_seed_rank` | `2` | two-cut swaps only on seeds of Rank 1-2 |
| `deep_reach_mmp_v2_min_ring_env_count` | `2` | ring edits only with at least this many COCONUT pairs |

## Files

Scripts in this folder (each wrote the numbers of its record):

- [`mine_v2_library.py`](mine_v2_library.py): mines the v2 library; writes
  [`mmp_v2_library_summary.json`](mmp_v2_library_summary.json).
- [`stage1_benchmark.py`](stage1_benchmark.py): Stage-1 reach; writes
  [`stage1_disjoint_dev04.json`](stage1_disjoint_dev04.json).
- [`stage1_prefilter.py`](stage1_prefilter.py): the pre-filter sweep; writes
  [`stage1_prefilter_dev04.json`](stage1_prefilter_dev04.json).
- [`stage2_candidates.py`](stage2_candidates.py): the Stage-2 tables; writes
  [`stage2_candidates_k8.json`](stage2_candidates_k8.json).
- [`four_cases.py`](four_cases.py): the pools of the four cases, both subtractions, the union and the tables to
  score; writes [`four_cases_k8.json`](four_cases_k8.json) (`generate`, `select` and `report` steps).
- [`phase2_cache.py`](phase2_cache.py): completes the Phase 2 cache after `verify-split` (copies of the
  installed `live` generator files, the three MMP slot files, `two_smiles_pairs.json`, the score manifest).
- [`phase2_driver.py`](phase2_driver.py): Phase 2 on the frozen harness; writes
  [`phase2_report.json`](phase2_report.json) and the judge records here
  ([`judge_lao_live_mmpv2_v1_reachv2_noref_dev04.json`](judge_lao_live_mmpv2_v1_reachv2_noref_dev04.json),
  [`judge_lao_live_mmpv2_v1_reachv2_twins_dev04.json`](judge_lao_live_mmpv2_v1_reachv2_twins_dev04.json),
  [`judge_lao_live_v1_reachv2_noref_dev04.json`](judge_lao_live_v1_reachv2_noref_dev04.json),
  [`judge_lao_live_v1_reachv2_twins_dev04.json`](judge_lao_live_v1_reachv2_twins_dev04.json),
  [`judge_dirs_live_mmpv2_v1_reachv2_condA_dev04.json`](judge_dirs_live_mmpv2_v1_reachv2_condA_dev04.json)).
- [`phase2_mechanism.py`](phase2_mechanism.py): which rows carry the answers that enter and leave the first 25
  places in Condition B; writes [`phase2_mechanism.json`](phase2_mechanism.json).
- [`files_outside_git.py`](files_outside_git.py): path, size and SHA-256 of all 244 files in this worktree's
  `build/track2_mmp_edit_v2/`; writes [`files_outside_git.json`](files_outside_git.json).
- [`stage2_merge_plan.py`](stage2_merge_plan.py): the one-session merge and plan; writes
  [`stage2_merge_check.json`](stage2_merge_check.json) and [`stage2_colab_plan_all.json`](stage2_colab_plan_all.json).
  After the run, its `verify-split` step writes `stage2_scores_verify.json`, the per-dataset scores and the
  Phase 2 score cache.

Files outside git, in this worktree's `build/track2_mmp_edit_v2/` (nothing is installed in the main
checkout's `build/`; the installed Reach v2 baseline is read from
`/home/dean/mass-spec/build/track2_reach_v2/score_cache/`, read-only):

| File | Bytes | SHA-256 | Needed by |
|---|---:|---|---|
| `stage2_scores_all/scores.parquet` | 2,678,844 | `0cd2ad5558c430fab9c56f11c76fae35670c5bef0d08836c9af84f0907232c69` | Phase 2 (the Stage-2 scores of the 29,159 pairs; **needs a GPU session to make again**, 2.53 compute units) |
| `stage2_scores_all/scores.record.json` | 6,363 | `c850ec1fcab9bd33ebac04e952124d224ce05e1848814edbb5208916c00eaf57` | the run's provenance (checkpoints, TF32, timing) |
| `stage2_scores/enveda_natural_products.parquet` | 124,929 | `009cbf8719336941a5006cb4db9cbe48c461ff066d145d1d6291074b057bcd1e` | this run's scores by dataset (`verify-split`) |
| `stage2_scores/timsbench_plant_standards.parquet` | 18,712 | `fec5a6ce4cc241a2de3213cc2e2b75973e738981cea41d2a27644f577411fe6b` | this run's scores by dataset (`verify-split`) |
| `stage2_scores/public_natural_products.parquet` | 641,590 | `cbae78fe05eb27259d98b63c8049cbf3b78a88d1e74cd84bc5070d5602958ec7` | this run's scores by dataset (`verify-split`) |
| `stage2_scores/gnps_timstof_stress.parquet` | 1,910,622 | `c3b9bc6a2018bc460cc274dff282be2b88488d42c08ded039c7846d833e5c48f` | this run's scores by dataset (`verify-split`) |
| `phase2_cache/enveda_natural_products_stage2_scores.parquet` | 602,749 | `fefe8c67ff366d44847c73144a9b91123c7606705746377c8e3c52ba4b688abd` | Phase 2 (installed rows plus this run's rows) |
| `phase2_cache/timsbench_plant_standards_stage2_scores.parquet` | 49,413 | `d88b74dce715aa4e799170d2214e815966c66c43bfcd2c847494013e8bc61392` | Phase 2 (installed rows plus this run's rows) |
| `phase2_cache/public_natural_products_stage2_scores.parquet` | 3,024,745 | `d1c86201e9d1d6198caf6ba13ad1562fd6a07874a1a3a13faec284d51029fd63` | Phase 2 (installed rows plus this run's rows) |
| `phase2_cache/gnps_timstof_stress_stage2_scores.parquet` | 7,829,423 | `51805c7cb0529282de98df05af02469283942359092eea9b3edd75b8a0f45362` | Phase 2 (installed rows plus this run's rows) |
| `phase2_cache/enveda_natural_products_noref_mmp_live_v2_gen_v1.json` | 1,519,180 | `776d4e0dc461280bb9ab3cac99f1991e86e52382815bb82aa93b2ff9cc41574d` | Phase 2 (MMP slot, `k = 8`) |
| `phase2_cache/enveda_natural_products_twins_mmp_live_v2_gen_v1.json` | 1,518,817 | `0972a16b0b1ce6986cca991c00e919c737cd1862b342a9512537c319d20eba8e` | Phase 2 (MMP slot, `k = 8`) |
| `phase2_cache/timsbench_plant_standards_noref_mmp_live_v2_gen_v1.json` | 126,311 | `d8dbb1ca439d65d8b630dfee105e305601e744c7db354039e6eed9efe8187f39` | Phase 2 (MMP slot, `k = 8`) |
| `phase2_cache/timsbench_plant_standards_twins_mmp_live_v2_gen_v1.json` | 126,311 | `9779087dcc0640c066da44f0bbb8ed9b5a8d1f40747f5450256bcea6d807ea74` | Phase 2 (MMP slot, `k = 8`) |
| `phase2_cache/public_natural_products_noref_mmp_live_v2_gen_v1.json` | 7,728,434 | `c8483009fc47ae848c71955a9d59435dd5dcbf52ed299f1f99c18ba5277308ad` | Phase 2 (MMP slot, `k = 8`) |
| `phase2_cache/public_natural_products_twins_mmp_live_v2_gen_v1.json` | 7,728,084 | `6b9849cfa1d057f710e627da71b2757effabad4bf021e241bfa3a604a22143e1` | Phase 2 (MMP slot, `k = 8`) |
| `phase2_cache/gnps_timstof_stress_noref_mmp_live_v2_gen_v1.json` | 20,747,100 | `c90f49eab907d822a3804f04af1da355fa9e2a063473e2784132cf729e54e4f1` | Phase 2 (MMP slot, `k = 8`) |
| `phase2_cache/gnps_timstof_stress_twins_mmp_live_v2_gen_v1.json` | 20,747,100 | `ce71700e549bdd21a75d4729d1a1e056fe94c3a74022e34605b92244550e6aa1` | Phase 2 (MMP slot, `k = 8`) |
| `phase2_cache/two_smiles_pairs.json` | 22,948 | `0456d1b32c42a10c81e33b5b941ddf2c9722b560b4bc4505f9af8523a48ca4c4` | Phase 2 (sensitivity readings) |
| `phase2_cache/score_cache_manifest.json` | 19,556 | `93c6b7df1cf55c1c062e73f4c2ce4760c6c6b908d401a13dffdbee5a2ca9153e` | Phase 2 (the harness's manifest check) |
| `phase2_cache/phase2_cache.record.json` | 13,255 | `e6b27d0cd641c6bc2b6f1df07db113b56ecc1a4d094d6a4c402b8d8bb7c0a66d` | the cache's provenance |
| `phase2/per_molecule_k8_noref.csv` | 146,385 | `0030a5a48e44f6f0ddc134eb1ea7af798b3405c50b2891695ed93d6733f0388f` | the per-molecule places, `k = 8` |
| `phase2/per_molecule_k8_twins.csv` | 146,334 | `96f16362e36bbdb76e87532ce5901d995c8eacad6fc62a1cb331bb3a2febb9a5` | the per-molecule places, `k = 8` |
| `coconut_mmp_lib_v2.json` | 4,299,683 | `180313e44aedc7c120b9726fe362d26d1e5e7ff2c37b1b5c1a7617ad9050006d` | the change itself |
| `stage2_merged_all/candidates.parquet` | 725,296 | `5f6e923d11e931b129cc4993faae790ff82d881c7be776612ea818e19fac39dd` | the Colab run (`--candidates`) |
| `stage2_merged_all/spectra.parquet` | 7,824,040 | `96425fcbe6dde19a1e2efa7b2342b49e770d00777be78453b5cfa623aa94cb81` | the Colab run (`--spectra`) |
| `stage2_merged_all/molecule_dataset.parquet` | 35,738 | `0fbbaae68da2be2a84692c16d712522c6d469128a54ad2171e9da98fa0ca6add` | `verify-split` |
| `stage2_candidates_all/enveda_natural_products.parquet` | 35,995 | `7b5fb61a8b8ea3479ea96153d4267eb964ffa9a85399670554f0f4be6a5edc07` | the merge (pairs to score) |
| `stage2_candidates_all/timsbench_plant_standards.parquet` | 5,038 | `0e5a86f71c31e9f6cc3fee07f011902ea4ca843d8ad142149e6db2dcfa418d33` | the merge (pairs to score) |
| `stage2_candidates_all/public_natural_products.parquet` | 179,153 | `0965abadae6690bf97897a7a9f9bc02d01d8e8cb0364e9eaa4848f88767df42f` | the merge (pairs to score) |
| `stage2_candidates_all/gnps_timstof_stress.parquet` | 524,172 | `15ede70419b27673baacd8e35dff5d1af7f8ac3eda6578ee83600e23626de4e4` | the merge (pairs to score) |
| `stage2_candidates_all/enveda_natural_products_union.parquet` | 45,294 | `30ec4359a7fca9c10baf40cf8d0717a9e54b4c05b267352c862514cf19cc0e89` | `verify-split` (the four cases' union) |
| `stage2_candidates_all/timsbench_plant_standards_union.parquet` | 8,613 | `e6b5234b605021d7659b5b78a4e0ede7c80f6ce1aec5e90d134a6dd389a65cc5` | `verify-split` (the four cases' union) |
| `stage2_candidates_all/public_natural_products_union.parquet` | 208,297 | `4d17e7a2bf16bd21205f2bc464b68f069feef650eef2351459f556fc186effa1` | `verify-split` (the four cases' union) |
| `stage2_candidates_all/gnps_timstof_stress_union.parquet` | 581,333 | `65c40b17b96035b494eadde2ec7cc6afaed0e8f7a4502071c4ec3ce00e230e7f` | `verify-split` (the four cases' union) |
| `score_cache/pools/enveda_natural_products_noref_mmp_v2.parquet` | 128,860 | `bf8aee4362a6c6a278559203acb70052b8a2c416270ec094196646beff01701e` | Phase 2 (`live` subtraction), `verify-split` |
| `score_cache/pools/enveda_natural_products_twins_mmp_v2.parquet` | 129,154 | `ae03c0c8d2372f8c1b481f092dcad36b81817f39f3dd20dd4335af9fd484ae8b` | Phase 2 (`live` subtraction), `verify-split` |
| `score_cache/pools/timsbench_plant_standards_noref_mmp_v2.parquet` | 26,515 | `1720fbeaa731fb57b9fcde1a20a95e6e1a65a0697d00c0205b7810b9ed200a3c` | Phase 2 (`live` subtraction), `verify-split` |
| `score_cache/pools/timsbench_plant_standards_twins_mmp_v2.parquet` | 26,515 | `50f886bf39a87e60e4c583e787ea6c6c835f872b39025146c424c4e1efab1fb3` | Phase 2 (`live` subtraction), `verify-split` |
| `score_cache/pools/public_natural_products_noref_mmp_v2.parquet` | 577,213 | `7bba11892ee39e543765a190b8e60453bf3912cdd8df89131198d31438b60cb8` | Phase 2 (`live` subtraction), `verify-split` |
| `score_cache/pools/public_natural_products_twins_mmp_v2.parquet` | 579,208 | `0698e29d01f3e0a677a214111efa3158de2850a33f69e107fa89df950e8240d0` | Phase 2 (`live` subtraction), `verify-split` |
| `score_cache/pools/gnps_timstof_stress_noref_mmp_v2.parquet` | 1,642,134 | `0a5725faf7d0e4175db1e2bf472df77b190fc263c829b2bf5c21a4cfbf2b5de5` | Phase 2 (`live` subtraction), `verify-split` |
| `score_cache/pools/gnps_timstof_stress_twins_mmp_v2.parquet` | 1,645,128 | `90e10a9b4a86791ab191f37a8caed913c1f45441c018452aa410c55ab1dc4761` | Phase 2 (`live` subtraction), `verify-split` |
| `score_cache/enveda_natural_products_noref_mmp_v2_gen_v1.json` | 1,367,591 | `4f82f3830602cf6b7fc58220abada3d2d6e7b96cc32e6cdb8310ff1e6b56607e` | Phase 2 (generator rows) |
| `score_cache/enveda_natural_products_twins_mmp_v2_gen_v1.json` | 1,367,458 | `6df1c5f503f4481046424b10652f1b6787efc59d9bf24c2657ba4f57471226fe` | Phase 2 (generator rows) |
| `score_cache/timsbench_plant_standards_noref_mmp_v2_gen_v1.json` | 115,453 | `a7d6f5762b1983bb9a14cdbd27616b8b2410f58b90b107a454dd1099bb304251` | Phase 2 (generator rows) |
| `score_cache/timsbench_plant_standards_twins_mmp_v2_gen_v1.json` | 115,454 | `89441f466d24cc659f74ad81c80cde50cfa7379fb7240c6ce019d518b7d17f66` | Phase 2 (generator rows) |
| `score_cache/public_natural_products_noref_mmp_v2_gen_v1.json` | 6,964,167 | `7dfe550e0ad3f30d78e142ea114d64cc598f94a36cd000079cb3d012140c7c61` | Phase 2 (generator rows) |
| `score_cache/public_natural_products_twins_mmp_v2_gen_v1.json` | 6,963,758 | `6fc2ef78c6b666e4e60d3d38a1dba318b59f8feb4978cb916fd696222040c6b8` | Phase 2 (generator rows) |
| `score_cache/gnps_timstof_stress_noref_mmp_v2_gen_v1.json` | 19,239,327 | `53c10f16074cc125169c17b8c2607127a1ae6e6f35efb321c10091df7e941f21` | Phase 2 (generator rows) |
| `score_cache/gnps_timstof_stress_twins_mmp_v2_gen_v1.json` | 19,239,305 | `d43560af40f27e22ccd03a57837101ef24fe16b11a921133f84d170eb1460eb5` | Phase 2 (generator rows) |
| `score_cache/pools/enveda_natural_products_noref_mmp_v2_benchsub.parquet` | 127,237 | `76c77395b0bbc4383d967eb98260f6781fd926cfde4efeab6c137dd1f4afba3f` | this record (benchmark subtraction) |
| `score_cache/pools/enveda_natural_products_twins_mmp_v2_benchsub.parquet` | 127,403 | `38e42eadd1f928d7f01b780b2c563bbd2a6f8fcfb17de76e28aaf39ad6032e2f` | this record (benchmark subtraction) |
| `score_cache/pools/timsbench_plant_standards_noref_mmp_v2_benchsub.parquet` | 26,911 | `b732ba410bfcf008bc0200e2b34d4743fb7437f4283bb34f0c6dd290fc32f8f6` | this record (benchmark subtraction) |
| `score_cache/pools/timsbench_plant_standards_twins_mmp_v2_benchsub.parquet` | 26,911 | `4dd636578e2f653b6d02ff831084272af36e1bc1c4d76c99b49876938ef937ff` | this record (benchmark subtraction) |
| `score_cache/pools/public_natural_products_noref_mmp_v2_benchsub.parquet` | 569,273 | `da0403a0fb42e86e20512266c271225a836e1177e40c5e455df9459fb8388b76` | this record (benchmark subtraction) |
| `score_cache/pools/public_natural_products_twins_mmp_v2_benchsub.parquet` | 572,322 | `fa511ed5ee790e4b808c721b1e674742721458e856d1e43e9e0cefddbb1debe5` | this record (benchmark subtraction) |
| `score_cache/pools/gnps_timstof_stress_noref_mmp_v2_benchsub.parquet` | 1,610,202 | `abf0a1445b0d448c34571406c9d7e6b875d9968872385fdd193761e8ef77b14e` | this record (benchmark subtraction) |
| `score_cache/pools/gnps_timstof_stress_twins_mmp_v2_benchsub.parquet` | 1,613,363 | `63c1de90661ac2305f35fe00e8be54dd138c5cbec02a55cb27e7bbc47567b488` | this record (benchmark subtraction) |
| `four_cases/stage1/enveda_natural_products_noref_A.json` | 5,796,049 | `a01c92c318475be1f96d1bcb36c4d5b1db8d9a3a01a7978d0117b8a3f54d55bd` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/enveda_natural_products_twins_B.json` | 5,962,589 | `5c8ce5b86acf72fbb091fde550e46a736b55270466332be3f75252f0c697780a` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/enveda_natural_products_twins_A.json` | 5,793,395 | `528cc4b1da8386b9144f7c1df42a8d86b47e8730ac05090013726d848db87484` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/timsbench_plant_standards_noref_A.json` | 382,013 | `6638c1df2eb1e4b78b52aa78c67f2e93e378f2210371f042a51d225e74fcbe7a` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/timsbench_plant_standards_twins_B.json` | 388,560 | `b59aa5d343ed017ee81184b9fa6116f2382545dd279ef1d6ae538bd1c09273eb` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/timsbench_plant_standards_twins_A.json` | 382,013 | `20c9b7673c5a227185f29fd512f80ac2dc9d74273b20792cf8abc962b1aea52f` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/public_natural_products_noref_A.json` | 30,786,492 | `2b970aa10a08dc7400269895987e50d57ef65b857a63c817d5df34f3c174b7a4` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/public_natural_products_twins_B.json` | 31,163,379 | `df2c256466180912765157833e709cec33ffaae0bf043ea01f4c1ab5bfcd734a` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/public_natural_products_twins_A.json` | 30,779,103 | `2fa23569acfa104134829e23157a519b23f98f8ec20a106ec1fde81faeb0266d` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/gnps_timstof_stress_noref_A.json` | 78,420,218 | `c3542cc030390d4b19670167ee0a6535a617789ed3bea4a4986f8d8a10167968` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/gnps_timstof_stress_twins_B.json` | 79,038,432 | `a13d59ae9a7d3c6f285dc84318393b654c3e5da4aebd09c20e7882566720cd74` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/gnps_timstof_stress_twins_A.json` | 78,388,819 | `ca8c0d6745af701984547d54fdde0cfa295ac0da69fd039d7723ff563f7ca7c1` | this record (Stage-1 pools of the three new cases) |
| `four_cases/stage1/enveda_natural_products_prefilter_scores.parquet` | 277,117 | `1ec2c1c8ec2566d940eee3a92188767f5f9498f06f658ae47e20a6f26a0be3a2` | this record (pre-filter scores of the four cases) |
| `four_cases/stage1/timsbench_plant_standards_prefilter_scores.parquet` | 19,465 | `4870e1d690bb5a49427112aae999ac0d5f91df815f0a928c003d22f77c21740b` | this record (pre-filter scores of the four cases) |
| `four_cases/stage1/public_natural_products_prefilter_scores.parquet` | 1,444,863 | `0abd8da99bf10c388ae74627b8d9dc7c8cd12ad1562e6d91d5fe5bbcc7322eaf` | this record (pre-filter scores of the four cases) |
| `four_cases/stage1/gnps_timstof_stress_prefilter_scores.parquet` | 3,827,746 | `fc4f8ee8af43ae53f8452c9a6084c8e28a8736f493e6c29ce5449e4ad133ef5e` | this record (pre-filter scores of the four cases) |
| `stage2_candidates/enveda_natural_products.parquet` | 47,300 | `a1d858bee0337077a8dd5b720ef6867ee47c587961b93d0e6f039918c5f0a8e4` | the reviewed table (accounting only) |
| `stage2_candidates/timsbench_plant_standards.parquet` | 7,991 | `28fc4dd0791b1db4164bbe4603f31474c3e94aaa5622fbce11e9058359c5fca6` | the reviewed table (accounting only) |
| `stage2_candidates/public_natural_products.parquet` | 224,661 | `6cbd64abaadc4dd5571b8c42ab76798aefde82d73ce224d5171d8c0d54a37964` | the reviewed table (accounting only) |
| `stage2_candidates/gnps_timstof_stress.parquet` | 630,526 | `1b393629de91b6026daef0eeb2eed832d487d983a2dbb7e21af15335a5d99d19` | the reviewed table (accounting only) |
| `stage2_merged/candidates.parquet` | 640,212 | `1f4d6ca0c1713bad4e406d08328037011abfe3938f15945f5f2004403b85ab93` | the reviewed table (accounting only; superseded for the run) |
| `stage2_merged/spectra.parquet` | 7,843,563 | `917758a1720e831417e289bc19b03eaa9dc217407d7e888e854041b8ffa4a521` | superseded |
| `stage2_merged/molecule_dataset.parquet` | 35,792 | `682ee97b3ff06307157192b4e4f2d9d09b7a20b18ca38cd7696d37fb0703509a` | superseded |
| `stage1/enveda_natural_products_stage1.json` | 5,967,612 | `e40a3bef0dc1d9f011e28ef6f319770bec662d55e1c79c8fd46c2b3363c7f749` | this record (Stage-1 pools, `noref`/B) |
| `stage1/timsbench_plant_standards_stage1.json` | 388,972 | `4fbe185df41e76d8c51654aac5ceb492d590d5b2ceb1c9f573b23b16a0d73420` | this record (Stage-1 pools, `noref`/B) |
| `stage1/public_natural_products_stage1.json` | 31,183,929 | `3140a369bb078867cd8d4339b0173340b0a3e9e80c511e3f719ef0cd2678baa2` | this record (Stage-1 pools, `noref`/B) |
| `stage1/gnps_timstof_stress_stage1.json` | 79,071,606 | `ffe47add23b2fd3111290f5e9cdfe5f023ee8d48bfc964807eeeb898a5d92cb8` | this record (Stage-1 pools, `noref`/B) |
| `stage1/enveda_natural_products_prefilter_scores.parquet` | 190,842 | `57a4863a86681aeeff0249bdec7f1be80fbab4050d5fa1f34e7041f6f4346834` | this record (Stage-1 scores of the sweep) |
| `stage1/timsbench_plant_standards_prefilter_scores.parquet` | 13,276 | `694f1b32f639a38288c02e243b855511dad0474cfa3337d855de450a3eb34860` | this record (Stage-1 scores of the sweep) |
| `stage1/public_natural_products_prefilter_scores.parquet` | 945,787 | `ad5f27970cf8d1f279eacaf56ac6198efb929b7f394e3d1585c068afc87615cd` | this record (Stage-1 scores of the sweep) |
| `stage1/gnps_timstof_stress_prefilter_scores.parquet` | 2,702,709 | `075f65403d02c551367496dd260e559840ed54f8e84205ec1d66dc54d26d081c` | this record (Stage-1 scores of the sweep) |

[`files_outside_git.json`](files_outside_git.json) lists all 244 files (1,032,814,857 bytes), the ones above
and the rest of the `phase2_cache/` slot files, the ranked folders in `phase2/eval/` and the logs. Nothing is
installed in the main checkout's `build/`, because the change is not kept. All of them can be made again with
the scripts above on the CPU, except `stage2_scores_all/scores.parquet`, which needs one GPU session
(`pipeline/isomer_rank/colab_batch_score.py` on `stage2_merged_all/`, about 2.5 compute units). No open item
of the queue names any of them as its input, as far as this worker knows.
