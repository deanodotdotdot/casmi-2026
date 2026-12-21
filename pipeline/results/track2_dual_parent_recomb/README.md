# Dual-parent complementary-peak recombination (Deep Research Idea #29, `exp-w5-dual-parent-recomb`)

**Verdict: `INCONCLUSIVE`, not kept.** Adding the dual-parent candidates to the Reach v2 `live` pool moves
`np_annotated` Net@25% by `+0.0006` (`-0.0001` to `+0.0012`) in `noref` and `+0.0006` (`-0.0001` to `+0.0012`) in
`twins`, with no loss at place 1. It lowers Enveda natural products by `-0.0001` in `noref` and the PubChem-only
molecules by `-0.0004`, so the pre-registered rule (section 6) gives `INCONCLUSIVE`. The generator reaches 22 new
natural-product answers in the first 25 places, but 21 natural-product answers that Reach v2 placed fall out: the
new rows compete for the same two generated places, and the refitted specialist orders the other generated
candidates differently. Even with no such loss, the 22 rescues are worth at most `+0.0011`. The
target class of the idea (scaffold hops) is out of reach by construction (section 3). Phase 0 passed (21 disjoint
answers, at least 12 needed); the re-check on the installed baseline changed nothing.

## 1. The idea and the hypothesis

The shipped reach generators (Track 2, "Reach v2") make new structures from one reference parent at a time: a
curated biosynthetic edit (`vnp1`, `vnp2`), a regio swap, a glyco conjugate, or a mined one-cut MMP edit. The research
report's Idea #29 targets the case where no single parent holds both the core and the substituent of the answer.
It takes two spectrally matched reference parents P_i and P_j of the query, cuts each once with RDKit's `rdMMPA`, and
joins a piece of P_i to a piece of P_j when the two pieces' formulas add up to the query's formula. It keeps only
pairs whose matched query peaks expand each other ("the peak-mask rule"): |mask_i ∪ mask_j| >=
max(|mask_i|, |mask_j|) + 2. Every product takes `prior = 0.0` and enters through the shipped placement
(`LocalIsomerSpecialist`, at most 2 per molecule, never at place 1). The report forecast +0.003 to +0.008; the
coordinator forecast 3 to 15 answers on `np_0_4` that Reach v2 does not reach, at most +0.0008 on `np_annotated`
Net@25%, and about a 10% chance of `KEEP`.

The hypothesis tested first (Phase 0): the rule reaches at least 12 answers on `np_0_4` in `noref` (Condition B)
that the shipped Reach v2 Stage-1 pool does not hold.

## 2. Terms

- **Condition A**: the answer stays in the candidate index (the harm side). **Condition B**: the answer is deleted
  from the index and may not be a parent (the gain side).
- **The answer's keys** (refused as parents in Condition B): its accepted keys (`metric_key`), its plain InChIKey block
  (`plain_ik14`), and the key of every reference spectrum that the `noref` hide file hides for the molecule (its
  identity group: 1 extra key on TIMS Bench, 208 on Public natural products, 110 on GNPS timsTOF stress, 0 on Enveda).
- **Target formulas**: the top-2 formulas by `formula_rank` of the dev04 cube's candidate rows, as
  `deep_reach_stage.py` and `virtual_np_stage.compute_wave_d_s4_known_for_dataset` take them; in Condition B, of the
  rows left after the answer's rows are deleted. This changes the list for 0 Enveda, 0 TIMS Bench, 1 Public NP and 2
  GNPS molecules. **Formula window:** the evaluation runs' formula stage used 10 ppm with no timsTOF offset
  (`build/evaluation_runs/<dataset>/up_to_3_spectra/formula/record.json`: `ppm 10.0`, "no calibration"); the champion
  profile uses 15 ppm plus a 1.45 ppm timsTOF offset. The cube, and so this experiment, follows the evaluation runs.
- **Parent sets** (both measured in Phase 0):
  - `shipped_deltas`: the 12 best distinct parents (modified cosine >= 0.45, at least 2 matched peaks, shrinkage below
    2) that the shipped grounded parent search finds (`virtual_np_grounded.find_grounded_parents`) with the union of
    the shipped formula differences: vnp1 curated, vnp2 two-step, glyco conjugate, and the 120 most frequent mined MMP
    differences (218 in all).
  - `open`: the 12 best distinct `RefParentIndex` parents over every visible reference spectrum of the query's adduct
    (or its shipped compatible adduct) whose parent mass is within 350 Da of the query's neutral mass; the mass shift
    is the neutral-mass difference. Enveda, TIMS Bench and Public NP only (GNPS would take about an hour more).
- **Peak mask** of a parent: the query peaks matched (directly or shifted) by the parent's best-scoring visible
  reference spectrum, per query spectrum, under the query's adduct or its compatible adduct. The kernel repeats the
  greedy matching of `virtual_np_grounded._modified_cosine_one` and also returns the matched peaks; on 300 random
  pairs (TIMS Bench) and in a unit test on 200 random spectra it gives the shipped score and match count exactly.
- **Stitch**: a piece of P_i joined to a piece of P_j (i < j) by one single bond, kept when the product sanitizes, is
  one connected neutral molecule, is simulable, passes `mmp_edit_gen`'s sanity filters, and has exactly the target
  formula. A product is **new** when its competition key is neither a parent's key nor in the index at its formula
  (the answer's keys excepted in Condition B).
- **Disjoint**: the answer is new and the provisional Reach v2 live pool (below) does not hold it in Condition B.

## 3. Phase 0: the headroom audit

`phase0_headroom_audit.py` wrote `phase0_headroom.json`. The script and its stop rule were committed before the run
(`0d178914`). Folds 0 to 4 of the dev04 cube: Enveda natural products 168, TIMS Bench plant standards 17, Public
natural products 844, GNPS timsTOF stress 2,341; `np_0_4` is the first three (1,029). Bounds per molecule: 12
parents, one cut per parent with at most 40 cuttable bonds, the two target formulas, at most 200,000 stitch attempts
(no molecule reached it; the maximum was 1,868).

**Stop rule (pre-registered):** stop when (c) on `np_0_4` in `noref` is under 12 for both parent sets. It reads 19
(`open`) and 21 (`shipped_deltas`): **PASS**.

Condition B, `noref`. The `twins` numbers in Condition B are the same, because the answer's identity group is refused
in both modes. (a) is the oracle without the peak-mask rule, split by whether the shipped single-source generators
already produce the answer before their pre-filter ("raw has it"); (b) applies the peak-mask rule; (c) is (b) minus
the answers the provisional live pool holds; (e) is the Condition-A load before any pre-filter.

| Slice | Parent set | (a) oracle | raw has it / not | (b) with mask | new per molecule, B (mean / median / max) | (c) disjoint (no mask) | (e) A load (mean / median / max) |
|---|---|---:|---:|---:|---|---:|---|
| `np_0_4` (1,029) | open | 374 | 357 / 17 | 337 | 5.4 / 1 / 317 | **19** (23) | 5.1 / 1 / 316 |
| `np_0_4` | shipped_deltas | 421 | 404 / 17 | 386 | 9.0 / 3 / 546 | **21** (23) | 8.6 / 2 / 545 |
| Enveda NP (168) | open | 81 | 80 / 1 | 78 | 6.4 / 2 / 101 | 3 (3) | 5.9 / 1 / 100 |
| Enveda NP | shipped_deltas | 90 | 89 / 1 | 88 | 10.8 / 4 / 140 | 2 (2) | 10.3 / 3 / 139 |
| TIMS Bench (17) | open | 6 | 5 / 1 | 6 | 1.9 / 1 / 10 | 1 (1) | 1.6 / 0 / 9 |
| TIMS Bench | shipped_deltas | 9 | 8 / 1 | 9 | 4.6 / 2 / 15 | 1 (1) | 4.1 / 2 / 14 |
| Public NP (844) | open | 287 | 272 / 15 | 253 | 5.3 / 1 / 317 | 15 (19) | 5.0 / 0 / 316 |
| Public NP | shipped_deltas | 322 | 307 / 15 | 289 | 8.7 / 2 / 546 | 18 (20) | 8.4 / 2 / 545 |
| GNPS stress (2,341) | shipped_deltas | 502 | 407 / 95 | 463 | 7.5 / 0 / 117 | 137 (152) | 7.3 / 0 / 116 |

The two parent sets together give 29 disjoint `np_0_4` molecules (Enveda 3, TIMS Bench 1, Public NP 25). Of these, 21 have no answer among the raw single-source rows either; 8 are produced by a shipped
generator but dropped by its pre-filter.

**(d) The scaffold-hop class: 0.** The idea's target class, `8_scaffold_hop_near_neighbor` of
`pipeline/results/track2_mmp_edit/failure_anatomy_np04.json`, holds none of the 29 disjoint molecules. Their buckets,
recomputed with that audit's own helper functions (`audit_misses.py`, loaded read-only) and agreeing with its record
for the two Enveda molecules it lists: 17 `2_seed_mmp_1cut` (the answer is a one-cut MMP neighbour of a top-5
candidate), 11 `3_ref_mmp_1cut_mc45` (a one-cut MMP neighbour of a reference parent with modified cosine >= 0.45),
1 `7_same_generic_scaffold`. None of the four Enveda scaffold-hop misses of that audit is reached. The full list of
62 scaffold-hop molecules is not on `main` (it was in a removed worktree's `build/`), so (d) is read through the
buckets of the disjoint molecules, not through the list.

This is structural, not chance. A product core_i + R_j keeps one side of a single cut of P_i, so it is always a
one-cut MMP neighbour of P_i, and P_i matches the query with modified cosine >= 0.45. The audit's buckets 2 and 3
come before bucket 8 and catch exactly such molecules. A one-cut recombination of two parents cannot reach the
scaffold-hop class as the audit defines it; it reaches one-cut neighbours whose new substituent no mined MMP
transform and no curated edit supplies. The substituent is not only a small group: among the 21 disjoint
`shipped_deltas` rescues, the smaller piece has 1 or 2 heavy atoms (a hydroxyl or a methoxy) in 4, 5 heavy atoms in
6, and 8 to 24 heavy atoms in 11 (for example a galloyl glucoside joined to a dihydrochalcone).

**Re-check against the installed baseline.** After Phase 0 the coordinator installed the Reach v2 pools read-only in
the main checkout (`build/track2_reach_v2/`, from commit `6cf292aa`). `phase0_recheck_installed.py` compared every
file that fed (c) and (d) with the installed copy: all 24 `live`, `mmp_live` and `glyco_live` files of the four
datasets and both modes (GNPS included) are byte-identical (`phase0_recheck_installed.json`). So (c) stays 19 (`open`)
and 21 (`shipped_deltas`), (d) stays 0, and the stop rule still reads **PASS**. The 8 raw Stage-1 files, which feed
only the "raw has it / not" column, were not installed.

## 4. Phase 1: the generator, its pre-filter and the pool

**The generator** is `pipeline/formula_to_isomer/dual_parent_recomb_gen.py`: a frozen `DualParentRecombConfig`, off by
default (`enabled=False` returns nothing), with the `shipped_deltas` settings of Phase 0. Its tests are
`pipeline/tests/test_dual_parent_recomb_gen.py` (17 tests: the answer is never a parent in Condition B, also not
through its plain InChIKey block or an alias key; no label parameter; exact formulas; the coverage gate; determinism;
the mask kernel equals the shipped modified cosine on 200 random spectra; the pre-filter's prefix property; and one
test on real TIMS Bench data). On the three natural-product sets it reproduces (b) of Phase 0 exactly (Enveda 88/88,
TIMS Bench 9/9, Public NP 289/289). It takes 0.12 to 0.2 seconds per molecule with 4 processes (GNPS stress: 2,341
molecules in 114 to 135 seconds). On the final commit, `scripts/run_tests.sh full` read 1,054 passed and 11 skipped
(381 seconds) and `test_repo_invariants.py` 7 passed.

**Before the pre-filter**, each molecule keeps at most 64 candidates, ordered without labels (more covering parent
pairs first, then the higher sum of the two parents' modified cosines, then the key). This cap lost no disjoint answer.

**The pre-filter** scores those candidates with ens4 (the shipped Stage-1 `zscore_mean` mapping) and FLARE v2 and keeps
the best k per molecule by the within-molecule z-scores (FLARE v2 0.55, ens4 0.45; the rule of
`deep_reach_wide.score_and_select_pool_for_mol`). The order is total, so the best k for a smaller k is a prefix. On
CPU it cost 0.12 to 0.2 seconds per pair for ens4 and 0.017 to 0.034 for FLARE v2 (GNPS stress: 17,222 pairs, 2,165
and 289 seconds).

Disjoint answers that survive the pre-filter, by cut size k (Condition B, `noref`; `twins` gives the same counts):

| Slice | disjoint before the pre-filter | k = 1 | 2 | 3 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `np_0_4` | 21 | 12 | 13 | 17 | 17 | 18 | 19 |
| Enveda NP | 2 | 1 | 1 | 1 | 1 | 2 | 2 |
| TIMS Bench | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Public NP | 18 | 10 | 11 | 15 | 15 | 15 | 16 |
| GNPS stress | 137 | 28 | 40 | 47 | 52 | 67 | 79 |

**Pool size.** The total Stage-1 pool per molecule is the installed `live` pool plus the dual-parent candidates it
does not already hold. On `np_0_4` in Condition B its mean is 24.81 at k = 1, 25.96 at k = 4, 26.56 at k = 6 and
27.11 at k = 8, inside the 24 to 32 asked for. At k = 6 the dual-parent rows add, per molecule on average, 2.13
(Enveda), 2.53 (TIMS Bench), 2.01 (Public NP) and 1.80 (GNPS) in Condition B, and 2.25, 2.65, 2.08 and 1.83 in
Condition A. The `live` pool alone already holds more than 32 candidates for more than a tenth of the molecules (p90 of
the total at k = 6: Enveda 40, Public NP 39, GNPS 38; maximum 44 to 48).

## 5. Stage-2 scoring

**The cut size is k = 6**, by the rule fixed before any Phase 2 number: the larger of 4 and 6 whose new Stage-2 pairs
fit the local cap of 10,000. The pre-filter keeps 8,735 unique (molecule, key) pairs over both modes and both
conditions at k = 6 (6,513 at k = 4). Of these, 2,309 are already in the installed Stage-2 tables, which are never
scored again, so 6,426 pairs are new (Enveda 367, TIMS Bench 44, Public NP 1,729, GNPS 4,286; 4,581 at k = 4). They
were scored on this box's CPU with `pipeline/isomer_rank/colab_batch_score.py --mode local --profile wave_d_s4_t1a`
(ens4, GLACIER v2, FLARE v1, FLARE v2 and ICEBERG backfill; the installed tables' checkpoint files, whose SHA-256
values `phase1_stage2.py check` compares with the installed manifest; TF32 off; under `nice -n 10`). No GPU was used.
A first attempt, one run per dataset with `--processes 4`, kept one core busy (ens4 ran in one thread at 0.71 seconds
per pair, and GLACIER ran as 1 worker of 1 thread), so it was stopped after 8 minutes. The pairs were then split by
molecule into shards of about 400 pairs and scored by 4 concurrent runs of one process and one thread each. The 18
runs took 1,690 seconds of wall time and 6,472 CPU seconds, about 1.0 second per pair (ens4 3,490, FLARE v1 1,727,
GLACIER v2 1,194, FLARE v2 841). Every run used the nine checkpoint files of the installed manifest (SHA-256 checked)
and scored exactly its shard; GLACIER v2 or the ICEBERG backfill is finite for every pair.

**The Phase 2 cache** (`phase2_cache.py build --cut 6`) holds byte-identical copies of the installed `wide`,
`mmp_live` and `glyco_live` files (checked against `INSTALLED.json`), the glyco slot with the dual-parent rows added
(`glyco_dpr`; Condition A rows from the Condition-A generation, Condition B rows from the Condition-B generation),
and Stage-2 tables that hold the installed rows plus the 6,426 new ones, with no pair twice.

**The slot.** The harness merges one base file, one glyco slot and one MMP slot. The dual-parent rows go into the
glyco slot, the existing recombination source, flagged `has_glyco_parent` (parent-grounded). Feature schema v1 maps
`glyco_parent` and `mmp_ref_parent` alike onto `has_vnp1`, so under v1 the two slots give these rows the same
features; the admission rule gives parent-grounded rows the ordinary slot margin (1.0), not the regio margin (2.5).
A dual-parent product is grounded in two measured reference parents (modified cosine >= 0.45), so the
parent-grounded flag is the honest one. The fields the specialist reads: `parent_modcos` (the better parent's
modified cosine), `parent_n_matched` (that parent's matched peaks), `n_routes` (the covering parent pairs that make
the product), `min_seed_rank` 99 (no shortlist seed), no `regio_subfamily`.

## 6. Phase 2: the decision rule (written and committed before the read)

**What is compared.** The variant `live_dpr_v1_reachv2` against the baseline `live_v1_reachv2`, molecule by molecule,
on folds 0 to 4 of the four development datasets, in `noref` and `twins`. Both run on the frozen Reach v3 harness
(`pipeline/results/track2_reach_v3_placement/run_phase2_eval.py` at commit `6cf292aa` of branch
`exp-w5-reach-v3-placement`, loaded read-only by `phase2_driver.py`): the same pool composition (wide + glyco slot +
`mmp_live`), feature schema v1, a specialist refitted by 5-fold out-of-fold training on each pool, and the shipped
placement `REACH_V2_POLICY` (at most 2 generated candidates, never above place 4). The baseline reads the installed
cache; the variant reads a copy of it with the dual-parent rows added to the glyco slot (`phase2_cache.py`). The
cut size K is fixed in Phase 1, before any Phase 2 number exists: the larger of 4 and 6 whose new Stage-2 pairs fit
the local cap of 10,000. Paired differences use the harness's `paired_table` (95% bootstrap intervals, 10,000
resamples, seed 2026).

**DROP** when any of these holds:

1. A loss at place 1: a molecule of `dev_0_4` whose answer is at place 1 in the baseline's Condition A and not in the
   variant's (either mode), or the judge's `H_top1` is not `0.0000`.
2. The variant's `judge.py lao --tier dev04` is not `KEEP` in `noref` or in `twins` (Track 2's gate against the frozen
   cube baseline).
3. Harm in Condition A against the baseline: `delta_H` on `np_0_4` (`noref`) below `-0.0005` with the interval below
   zero, or `delta_H` on `enveda_0_4` or `dev_pubchem_only` below `-0.005` with the interval below zero.
4. `delta Net@25%` on `np_annotated` in `noref` is zero or below.

**KEEP** when no DROP condition holds and all of these hold:

5. `delta Net@25%` on `np_annotated` in `noref` is above zero with its 95% interval above zero, and is zero or above in
   `twins`.
6. `delta Net@25%` is zero or above on `enveda_0_4` and on `timsbench`, in both modes (the ruling of 1 December 2026:
   never ship a change that lowers Enveda natural products or TIMS Bench plant standards).
7. `delta Net@25%` is zero or above on `dev_pubchem_only` in `noref` (Track 2's gate: a net of zero or more on the
   PubChem-only molecules).

**INCONCLUSIVE** otherwise (for example a positive mean on `np_annotated` whose interval holds zero). `np_0_4`,
`np_cho` and the dual-parent rescues are reported, not gated. No CASMI file is read in this phase; a `KEEP` goes to the
reviewer's pre-run gate before the one external read.

## 7. Phase 2: the result

`phase2_driver.py run --cut 6` wrote `phase2_report.json`, the five judge records in this folder, and the ranked
dirs and per-molecule tables in `build/track2_dual_parent_recomb/phase2/`. Checks first: the harness checkout was at
`6cf292aa`, clean, with no `build/`, before and after the run; every installed pair maps to exactly the same
combiner-scale values from our cache as from the installed one (145,377 pairs); the 1,617 molecules without a
dual-parent row give the baseline's exact features; no dual-parent row was lost for want of a score. The refitted
specialist's out-of-fold scores on natural products: AUROC 0.9604 and AP 0.7234 with the dual-parent rows, 0.9632 and
0.7253 without; every monotone logit weight stays >= 0.

Paired differences, variant minus baseline (95% intervals; Net@25% = 0.75 H + 0.25 G):

| Slice | n | `noref` ΔNet@25% | `twins` ΔNet@25% | `noref` ΔH (Condition A) | `noref` ΔG (Condition B) | `noref` better / worse |
|---|---:|---|---|---|---|---:|
| `np_annotated` | 1,028 | `+0.0006` (`-0.0001`, `+0.0012`) | `+0.0006` (`-0.0001`, `+0.0012`) | `+0.0000` (`-0.0001`, `+0.0001`) | `+0.0022` (`-0.0004`, `+0.0048`) | 48 / 31 |
| `np_0_4` | 1,029 | `+0.0006` (`-0.0001`, `+0.0012`) | `+0.0006` (`-0.0001`, `+0.0012`) | `+0.0000` (`-0.0001`, `+0.0001`) | `+0.0021` (`-0.0004`, `+0.0047`) | 48 / 31 |
| `enveda_0_4` | 168 | `-0.0001` (`-0.0013`, `+0.0011`) | `+0.0001` (`-0.0010`, `+0.0012`) | `-0.0002` (`-0.0007`, `0.0000`) | `+0.0004` (`-0.0040`, `+0.0049`) | 5 / 4 |
| `timsbench` | 17 | `+0.0044` (`0.0000`, `+0.0118`) | `+0.0044` (`0.0000`, `+0.0118`) | `0.0000` | `+0.0176` (`0.0000`, `+0.0471`) | 2 / 0 |
| `np_cho` | 717 | `+0.0004` (`-0.0004`, `+0.0012`) | `+0.0004` (`-0.0004`, `+0.0012`) | `+0.0000` (`-0.0001`, `+0.0002`) | `+0.0014` (`-0.0019`, `+0.0048`) | 37 / 26 |
| `dev_pubchem_only` | 501 | `-0.0004` (`-0.0013`, `+0.0005`) | `-0.0003` (`-0.0012`, `+0.0005`) | `-0.0000` (`-0.0002`, `+0.0001`) | `-0.0014` (`-0.0049`, `+0.0021`) | 11 / 17 |
| `dev_0_4` | 3,370 | `+0.0008` (`+0.0004`, `+0.0012`) | `+0.0008` (`+0.0004`, `+0.0013`) | `+0.0000` (`-0.0001`, `+0.0001`) | `+0.0032` (`+0.0016`, `+0.0048`) | 169 / 107 |

- **Place 1:** no molecule of any slice, in either mode, loses its answer at place 1, against the Reach v2 baseline
  or against the frozen cube baseline; the judge's `H_top1` is `0.0000`.
- **Track 2's gate** (`judge.py lao --tier dev04`, logged): the variant reads `KEEP` in `noref` (`np_annotated`
  Net@25% `+0.0250`, PubChem-only `+0.0079`) and in `twins` (`+0.0252`, `+0.0080`), as the baseline does (`+0.0244`,
  `+0.0083`; `+0.0246`, `+0.0083`). `judge.py dirs` on Condition A reads `INCONCLUSIVE` (`np_0_4` `noref` `-0.0005`,
  `-0.0007` to `-0.0002`, "within noise"); the baseline's own Condition-A harm on `np_annotated` is the same `-0.0005`.
- **The mechanism.** In Condition B, `noref`, the answer enters the first 25 places for 104 molecules and leaves them
  for 68 (Enveda +1 / -3, TIMS Bench +1 / -0, Public NP +20 / -18, GNPS +82 / -47). A dual-parent row brings 103 of
  the 104 answers that Reach v2 did not place (22 natural products: Public NP 20, Enveda 1, TIMS Bench 1; GNPS 81).
  Of the 68 losses, 21 are molecules where a dual-parent row took one of the two generated places; the other 47
  (24 of them on molecules with no dual-parent row at all) come from the refitted specialist, which orders the
  generated candidates a little differently once the dual-parent rows are in its training data. The 22 natural-product rescues
  land at places 4 to 9 (12 at place 4); with no loss at all they would be worth `+0.0011` on `np_annotated`. Of the 85
  Phase 1 disjoint answers that survive the cut (18 natural products, 67 GNPS), 31 reach the first 25 places.
- **The decision.** DROP conditions 1 to 4 do not hold (no place-1 loss; `KEEP` from the judge in both modes; no
  Condition-A harm; `np_annotated` `+0.0006` is above zero). KEEP conditions 5, 6 and 7 fail: the `np_annotated`
  interval holds zero, `enveda_0_4` reads `-0.0001` in `noref`, and `dev_pubchem_only` reads `-0.0004`. The verdict is
  **`INCONCLUSIVE`**.

**What would have to change for a second run** (the roadmap allows two runs before an item stops): the rescues and
the losses compete for the same two places, so the only route to a gain is a specialist that tells dual-parent rows
apart (a source flag of their own under feature schema v2, at the integrator's choice) or a rule that admits a
dual-parent row only when no other generated candidate is admitted. Both are bounded by the `+0.0011` ceiling above,
so I do not recommend a second run.

## 8. Files outside git

All are in this worktree's `build/track2_dual_parent_recomb/`; `files_outside_git.json` lists each with its path,
size and SHA-256 (the Phase 2 ranked dirs by folder total). None is read by `main`, and no open item of the queue
names one as its input as far as this branch knows. The costly ones to make again: the Stage-2 scores of the 6,426 new
pairs (`stage2/{ds}_k6_scores.parquet`, about 1.8 CPU-hours) and the pre-filter scores
(`phase1/scores/{ds}_stage1_{ens4,flare2}.parquet`, about 1.2 hours on 2 processes).

## 9. Reproduce

```bash
W=/home/dean/mass-spec-exp-w5-dual-parent-recomb; cd $W; P=".venv/bin/python -I"
# Phase 0 (about 25 minutes, CPU)
for ds in timsbench_plant_standards enveda_natural_products public_natural_products; do
  NUMBA_NUM_THREADS=4 nice -n 10 $P pipeline/results/track2_dual_parent_recomb/phase0_headroom_audit.py search --dataset $ds; done
for ds in timsbench_plant_standards enveda_natural_products public_natural_products gnps_timstof_stress; do
  NUMBA_NUM_THREADS=4 nice -n 10 $P pipeline/results/track2_dual_parent_recomb/phase0_headroom_audit.py audit --dataset $ds; done
nice -n 10 $P pipeline/results/track2_dual_parent_recomb/phase0_headroom_audit.py scaffold
$P pipeline/results/track2_dual_parent_recomb/phase0_headroom_audit.py summarize
# Phase 1 (about an hour and a half, CPU)
for ds in timsbench_plant_standards enveda_natural_products public_natural_products gnps_timstof_stress; do
  for step in generate score; do nice -n 10 $P pipeline/results/track2_dual_parent_recomb/phase1_pool.py $step --dataset $ds; done; done
$P pipeline/results/track2_dual_parent_recomb/phase1_pool.py summarize
$P pipeline/results/track2_dual_parent_recomb/phase0_recheck_installed.py
# Stage-2 (about 30 minutes on 4 cores, CPU; no GPU)
for k in 4 6; do nice -n 10 $P pipeline/results/track2_dual_parent_recomb/phase1_stage2.py prepare --cut $k; done
nice -n 10 $P pipeline/results/track2_dual_parent_recomb/phase1_stage2.py local --cut 6 --jobs 4 --shard-pairs 400
# Phase 2 (about 4 minutes; reads the frozen harness checkout of commit 6cf292aa, run with -B)
nice -n 10 $P pipeline/results/track2_dual_parent_recomb/phase2_cache.py build --cut 6
OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -B -I pipeline/results/track2_dual_parent_recomb/phase2_driver.py run --cut 6
$P pipeline/results/track2_dual_parent_recomb/files_outside_git.py
```

Phase 0 read the provisional Reach v2 files of worktree `exp-w5-reach-v3-placement`
(`phase0_headroom_audit.py`, `SIBLING_ROOT`). The installed copies are byte-identical, except the raw Stage-1 files,
which were not installed; to run Phase 0 again after that worktree is gone, point `SIBLING_ROOT` at the installed
folder and drop the "raw has it / not" column.
