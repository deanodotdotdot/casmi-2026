# A formula-level order over the whole window (4 November 2026)

Branch `rankers-formula`, from `main` at `3bdb9ba`. Item 8 of the plan: a formula-level scorer that re-orders S4's whole
candidate window before the re-ranker's cut at 300, to attack recall. The CASMI recall diagnostic
(`results/benchmark/casmi2022/README.md`, section 9) found 48 of 182 would-be-B answers below S4's position 300 (median
788 in windows of a median 2,500 rows), where the trees never look. Every number on this page comes from a file in this
directory or one it names.

**In short.** The scorer is built (`predict/formula.py`; 11 to 30 µs a window row, 0.06 to 0.17 h on Kaggle for the
whole windows) and the order lives in `predict/merge.py` as a variant parameter on both paths, tested. **Phase 1 says
the order cannot attack this recall loss, and no order was chosen**: on tier 2, the training tier where the rule chose,
none of the 54 orders raises the regrouped recall at 300 above S4's (582 of 682), and on the dev set and CASMI the read
order moves recall at 300 by 0 to +1 molecule per set (dev regrouped 209 to 210 counts kept, 207 to 207 resampled;
CASMI would-be B 133 to 134; would-be A 869 to 868). The reason is structural and not the scorer's: **the answers below
300 sit behind isomers of their own formula**. On CASMI's new would-be-B molecules a median 99.6 % of the window rows
above each answer below 300 hold the answer's own formula (44 of the 48 answers there are window rows; tier 2: 99.4 %),
so even a perfect formula oracle would
lift only 4 of the 48 (133 to 137; dev regrouped 209 to 214; tier 2 582 to 587). **Phase 2 did not run**: nothing was
built under a new order, no stacked run, no CASMI model read, nothing registered, no skew check. The oracle has more room
inside reach (dev regrouped within 25: 141 to 159), where the trees already rank. **The follow-up** (the coordinator's,
below) tested that as one candidate, P plus the formula columns, under a rule committed first: against P the expected
board delta at p2B 0.2 is −0.0016 [−0.0065, +0.0028], so **it is not adopted** and nothing was registered; on CASMI's new
molecules F − P is −0.0059 [−0.0176, +0.0047]. The formula-level evidence adds nothing the trees can use.

## The scorer (`predict/formula.py`)

One score per distinct molecular formula of a window: how well the subformulae of the formula explain the molecule's
fragment peaks under each spectrum's adduct. numpy only; the module's docstring is the definition.

- **The formula of a row**: the heavy-atom composition read from the SMILES string (`composition`: the organic subset
  outside brackets and every bracket atom's element, hydrogens and the wildcard left out), equal to RDKit's
  (`predict.adjust.composition`) on every SMILES RDKit parses (`explore.json`, `composition`: 120,000 seeded pool
  SMILES from 6 row groups, 28 differ and all 28 are SMILES RDKit refuses) at 3.6 µs a row against RDKit's 50.5 µs; the
  hydrogen count from the pool's exact mass, round((mass − heavy mass) / H), which within a 5 or 10 ppm window gives one
  formula per composition.
- **The space** of a formula: every heavy-atom sub-vector within element-ratio bounds (Kind and Fiehn's ratios loosened
  for small fragments; a carbon-free fragment only as a small inorganic ion), with hydrogens between two
  ring-double-bond-equivalent bounds: RDBE >= 0 (SIRIUS's RDBE >= −0.5 for the ion) and RDBE <= 0.75 C + 0.5 (N + P) + 1
  (a fully fused aromatic system; a bare C5 is not a fragment), each widened by frag2's hydrogen shift of ±1, and never
  more hydrogens than the formula has + 1. The SENIOR rule needs no separate check: every candidate is a real structure,
  and a fragment ion may be a radical. Sorted neutral-equivalent masses, cached per formula.
- **A spectrum**: frag2's usable spectrum (`predict.scorers.frag2.spectrum_of`: a singly charged ion of one molecule,
  peaks above 1 % of the base peak and below the precursor minus 1.5, the 40 strongest, weights sqrt(intensity)), with
  frag2's carriers (a proton, minus one in negative mode, Na+ or K+ kept on the fragment for [M+Na]+ and [M+K]+) and
  frag2's tolerance, max(5 mDa, 10 ppm).
- **Per formula**, averaged over the molecule's usable spectra as frag2 averages: `explained` (the intensity share its
  plausible subformulae explain), `precision` (the share of its distinct ions in the spectrum's fragment region that a
  peak matches: a larger space explains more by chance and pays here) and `llr` (frag2's per-peak likelihood ratio
  against chance, q the share of the region its ion windows cover); within a window, each formula's rank, its gap to the
  best other formula, and the formulas within 0.05 of the best.
- **The order** (`predict/merge.py`, step 6c): a variant's block `"formula_order": {"weight": w, "score": s, "by": b}`
  adds w · z(the score s of each row's formula) to S4's order score z(ranker score) + 0.15 pop over the main window
  (tier A within 10 ppm, tier B within 5 ppm), z standardised over the window's rows (`by: rows`) or over its distinct
  formulas, each once (`by: formulas`); the fill window keeps S4's order; without the block nothing changes. The
  benchmark's tables (`benchmark/rerank_features.py --formula-weight W --tag TAG`), the CASMI tables
  (`rankers/casmidiag/tables.py positions --formula-weight W --out-dir DIR`) and the served lists (`predict/run.py`, a
  variant with the block) go through the same `MergeRanker.windows`.

What the training tier showed while the scorer was written (`rankers/formula/explore.py`, `explore.json`: 800 seeded
molecules of tier 2's regrouped `_top300` table, 605 of them with two formulas or more among S4's first 300; nothing read on tier 1
or CASMI; a scratch version of the same checks guided the definition before the rule): within S4's first 300 the
answer's composition holds a median 85 % of the rows, so a formula term can only move the rest; as shipped, `llr`
puts the answer's formula first among the first 300's formulas for 54 % of the molecules (`explained`
41 %, `precision` 32 %) and would rank it above 74 % of the other-formula rows S4 places above the answer
(`explained` 40 %). Without the RDBE ceiling these are 53 % and 72 %, without the ratio rule
54 % and 73 %; a tighter tolerance (3 mDa, 5 ppm) gives 58 % and 79 %, but the brief asks for the
pipeline's tolerance. And a
structural limit: two formulas within a few ppm of each other are related by mass-neutral swaps (O4 for S2 with O for
CH4 relates C21H20O10 and C22H24O5S2 at 2.0 ppm), and the same swaps map most fragments of one onto subformulae of the
other within 5 mDa; only fragments whose element counts exceed the other formula's bounds discriminate
(`tests/test_formula.py` uses such a fragment, C2H5S+).

## Phase 1: the rule (written and committed before any phase-1 table was built or read)

**The tables.** S4's whole class-2 list of each molecule (`--top 0 --positions-only`: every window candidate, the fill
below 550 window candidates) with every main-window row's order score, the library hit's mean cosine and the row's
formula evidence, built through the serving code at weight 0 (`--formula-weight 0 --tag formula`, which leaves S4's
order exactly as it is and records what the order needs), into `build/rankers/formula/measure/`:

| table | molecules | built by |
|---|---|---|
| `rerank_t2_topall_formula.parquet` | tier 2's 699 GLACIER-clean molecules, class 2 (the plain training lists) | `--tiers 2 --conditions class2 --molecules build/rankers/regroup/dev_glacier_clean.txt` |
| `rerank_t2_retier_resample_topall_formula.parquet` | the same molecules' regrouped lists, counts resampled (S1's regrouped training lists) | the same with `--retier-all resample` |
| `rerank_t1_topall_formula.parquet` and `rerank_t1_retier_topall_formula.parquet` | tier 1's dev would-be A and B (1,136; `build/rankers/scope/measure/dev_AB.txt`), class 2; the regrouped would-be B, counts kept | `--tiers 1 --conditions class2 --molecules build/rankers/scope/measure/dev_AB.txt` |
| `rerank_t1_retier_resample_topall_formula.parquet` | the regrouped would-be B, counts resampled | the same with `--t1-resample` |
| `casmi/rerank_casmi_topall.parquet` | CASMI 2022's 392 new molecules | `rankers/casmidiag/tables.py positions --formula-weight 0 --out-dir build/rankers/formula/measure/casmi` |

**The orders** (`rankers/formula/phase1.py`): 54 candidates, score ∈ {llr, explained, precision} × by ∈ {rows, formulas}
× weight ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0}. Each re-sorts only the main window's block of the list (the
promoted library hits stay first; the other hits and the fill keep their positions) by S4's order score + w · z, ties by
key, as `MergeRanker.windows` orders it (`tests/test_formula.py` checks the re-sort against the side). At weight 0 every
position must reproduce the table's, or the read stops. **Recall at N**: the share of a set's molecules whose first
accepted answer is within the first N positions (N = 25, 100, 300, 500); a molecule of the set without rows or without
the answer in its list is a miss.

**The choice, on tier 2 only** (`phase1.py choose`, `choice.json`; no tier-1 or CASMI table is read): among the orders
whose recall on tier 2's plain lists loses at most 0.005 at 300 and at most 0.005 at 25 against S4 (weight 0), the one
with the highest recall at 300 on tier 2's regrouped lists; ties by the regrouped recall at 100, then the smaller weight,
then the score in the order llr, explained, precision, then rows before formulas. If no order passes the guard, or none
raises the regrouped recall at 300 above S4's, no order is chosen: phase 1 then reads dev and CASMI for the record with
the unguarded tier-2 best and phase 2 does not run.

**The read** (`phase1.py read --log ...`, `phase1.json`, one run, after `choice.json` is committed): S4 and the chosen
order on the dev set (tier 1 without the final slice `benchmark/frozen/final_slice_t1.txt`, md5
`17a8b76f9649527754297aaee448260f`, never read): the regrouped would-be B with counts kept and resampled (the dev
molecules with rows), the plain would-be A and would-be B; and on CASMI's new molecules, would-be A, would-be B and all
(the line appended to `results/benchmark/casmi2022/reads.log`). Recall at 25, 100, 300 and 500, and how the would-be-A
answers' first positions move (up, down, the median change, those leaving the first 1, 25, 100 and 300). The whole grid
is reported beside the chosen order, for information; nothing is chosen on dev or CASMI.

**Phase 2 runs if**, for the chosen order on the dev set:

1. the mean over the kept and the resampled regrouped tables of the change in recall at 300 is at least **+0.040**
   (about 9 of the 232 molecules), and
2. would-be A (plain rows) loses at most 0.005 in recall at 300 and at most 0.010 in recall at 25.

Why +0.040: the scope read's coverage gain at 300 of +0.091 (0.810 to 0.901 on the same 232 molecules) carried S1 − C1's
expected board delta of +0.0111 [+0.0050, +0.0177] at p2B 0.2 (`results/rankers/scope/README.md`, "Review"). A recall gain
under +0.04 would, at that rate, give under about +0.005, inside what the GLACIER-clean dev set resolves (an interval of
about ±0.006), so phase 2's adoption rule could not pass, and its five or more hours of heavy jobs are not spent. CASMI's
recall is read and reported, never part of the trigger.

## Phase 1: the tables and the choice on tier 2

**The tables** (`rankers/formula/phase1_tables.sh t2 t2r t1 t1rs casmi` at `6a5493b`, each job alone under the watchdog;
`phase1_tables.json` holds every table's rows and md5, each job's command, seconds and peak, and the build records;
the pipeline log and memory traces are copied to `logs/`). At weight 0 every table reproduces S4's positions (checked
by the reader for every row, `w0_reproduced`), and the row counts equal the earlier positions tables of the same lists
(tier 1's 5,009,557 and 883,539 rows: `results/rankers/scope/README.md`; CASMI's 1,238,646:
`results/benchmark/casmi2022/README.md`, section 9).

| table | rows | molecules | seconds | peak (tree / all python, GB) |
|---|---|---|---|---|
| `rerank_t2_topall_formula.parquet` | 2,684,348 | 699 | 414 | 16.56 / 17.97 |
| `rerank_t2_retier_resample_topall_formula.parquet` | 2,640,767 | 682 | 131 | 21.79 / 21.89 |
| `rerank_t1_topall_formula.parquet` and `rerank_t1_retier_topall_formula.parquet` | 5,009,557 and 883,539 | 1,136 and 232 | 218 | 24.71 / 24.81 |
| `rerank_t1_retier_resample_topall_formula.parquet` | 883,539 | 232 | 56 | 25.61 / 25.71 |
| `casmi/rerank_casmi_topall.parquet` | 1,238,646 | 391 | 91 | 18.56 / 18.66 |

(The tier-1 job's seconds cover both of its tables. The peaks include up to about 3 GB of other sessions' python.)

**The order's cost** (`phase1_tables.json`, `formula_cost`: the side's `formula_s` over its `formula_rows`, one process,
every main-window row of every molecule): 11.4 µs a row on tier 1's lists (4,938,285 rows, 51,391 formulas), 20 to
21 µs on tier 2's (more spectra per molecule) and 30.3 µs on CASMI's (1,192,521 rows, 18,242 formulas), the
composition parse included.

**The choice** (`phase1.py choose`, `choice.json`, 333 s, peak 2.3 GB of its own): S4 reads 0.8534 at 300 on tier 2's
regrouped lists (582 of 682) and 0.9671 at 300 and 0.8970 at 25 on its plain lists (676 and 627 of 699). **No order of
the 54 raises the regrouped recall at 300**: the best ones tie S4 at 0.8534, every weight from 0.3 lowers it at least
for some score (at 2.0 to between 0.7845 and 0.8270), and 18 orders (every weight of 1.0 or more, some of 0.75) fail the
plain-list guard. Only the recall at 100 moves: `llr` by rows at weight 0.1 reads 0.6965 against S4's 0.6891 (5 more
molecules). **By the rule no order is chosen: phase 2 does not run**, and the read below takes the unguarded tier-2 best
for the record, which is that same order, `llr` by rows at weight 0.1 (it also passes the guard).

## Phase 1: the read (`phase1.py read`, `phase1.json` and `phase1.md`, one run at `a38cc7c`, 878 s, peak 3.6 GB)

Logged in `results/benchmark/casmi2022/reads.log` (2026-11-04T17:34:56Z). The order read is the unguarded tier-2 best,
`llr` by rows at weight 0.1, since the rule chose none. Every table reproduced S4's positions at weight 0
(`w0_reproduced` true for all four). Molecules within the first N (the formula oracle: every other-formula row of the
window moved below the answer, `phase1.py oracle_positions`):

| set | n | S4: 25 / 100 / 300 / 500 | `llr` rows 0.1: 25 / 100 / 300 / 500 | change at 100 / 300 | formula oracle: 25 / 100 / 300 |
|---|---|---|---|---|---|
| dev regrouped would-be B, counts kept | 232 | 141 / 188 / 209 / 216 | 140 / 186 / 210 / 216 | −2 / +1 | 159 / 197 / 214 |
| dev regrouped would-be B, counts resampled | 232 | 138 / 182 / 207 / 214 | 137 / 181 / 207 / 215 | −1 / 0 | 155 / 192 / 213 |
| dev would-be A (plain rows) | 894 | 853 / 865 / 869 / 869 | 854 / 865 / 868 / 870 | 0 / −1 | 861 / 867 / 870 |
| dev would-be B (plain rows; not a test-like reading) | 242 | 222 / 226 / 230 / 230 | 222 / 226 / 230 / 230 | 0 / 0 | 226 / 227 / 230 |
| CASMI new, would-be B | 182 | 58 / 100 / 133 / 144 | 58 / 100 / 134 / 144 | 0 / +1 | 64 / 107 / 137 |
| CASMI new, would-be A | 202 | 166 / 189 / 198 / 199 | 167 / 189 / 198 / 199 | 0 / 0 | 167 / 189 / 198 |
| CASMI new | 392 | 224 / 289 / 332 / 344 | 225 / 289 / 333 / 344 | 0 / +1 | 231 / 296 / 336 |

As recall shares: dev regrouped at 300 0.901 to 0.905 (kept) and 0.892 to 0.892 (resampled), at 100 0.810 to 0.802 and
0.784 to 0.780; CASMI would-be B at 300 0.731 to 0.736, at 100 0.549 to 0.549. The S4 columns reproduce the earlier
records of the same lists (the scope's 188 / 209 / 216 of 232, `results/rankers/scope/README.md`; CASMI's 58 / 100 / 133
/ 144 and 289 / 332 / 344, `results/benchmark/casmi2022/README.md`, section 9).

**The would-be-A answers barely move** under the read order: of the 871 dev would-be-A molecules with the answer in the
list, 17 move up, 2 down (the largest drop 19 positions), 1 leaves the first 300 and none leaves the first 1, 25 or 100;
1 enters the first 25. On CASMI's would-be A, 8 up, 4 down by at most 2. Larger weights do bury them, which is what the
tier-2 guard caught (18 orders of weight 0.75 or more failed it).

**Why** (`anatomy` of each set, `phase1.json`; `anatomy_t2.json`): among the answers below 300 under S4, the median share
of the main-window rows above the answer that hold the answer's own formula:

| set | answers below 300 (window rows among them) | median share (p25, p75) |
|---|---|---|
| tier 2 regrouped (training) | 81 (77) | 0.994 (0.964, 1.000) |
| dev regrouped, counts kept | 17 (16) | 0.901 (0.554, 0.993) |
| dev regrouped, counts resampled | 19 (18) | 0.727 (0.445, 0.989) |
| CASMI new, would-be B | 48 (44) | 0.996 (0.976, 0.999) |

(An answer below 300 that is a fill row or a library hit outside the window has no window formula; the formula order
never moves it.)

A formula-level term reorders formula groups as wholes and cannot pass an isomer of the answer's own formula; the
answers S4 leaves below 300 are behind hundreds of such isomers, in windows where one formula, the answer's, holds most
of the rows. The ceiling of a perfect formula discriminator is therefore 4 of CASMI's 48 and 5 or 6 of dev's 17 to 19.
The diagnostic's other lever, "a stronger ranker", is the one that addresses this loss: the order within the answer's
formula group is the ranker's (and the documentation prior's).

**The trigger** (the rule's conditions, for the record; no order was chosen, so phase 2 was off already): the mean
change at 300 over the kept and resampled regrouped tables is (+1 + 0) / 2 of 232, +0.002, against the +0.040 required;
would-be A −1 of 894 at 300 (−0.001) and +1 at 25. **Phase 2 does not run.** For information only, never a choice: the
best grid order at 300 per set gains at most +3 or +4 molecules (dev regrouped 212 and 211 at `llr` by formulas 0.3 and
0.5; CASMI would-be B 135 at `precision` by formulas 0.2), still inside the oracle's ceiling.

## Phase 2: not run

By the pre-registered rule (no order chosen on tier 2; the trigger's +0.040 not met on dev either), no table was built
under a new order, no GLACIER simulation was made, no stacked run, no CASMI model read, nothing registered, no skew
check and no kernel probe. There are no unadopted exports. The pieces phase 2 would have used exist and are tested:
`benchmark/rerank_features.py --formula-weight W --formula-score S --formula-by B --tag formula --top 300` (tables under
the order, caches under `build/rankers/formula/`), `rankers/casmidiag/tables.py positions --formula-weight` (the CASMI
whole lists under the order), and the harness scorer `predict/scorers/formula.py` (below).

## Serving: the order as a variant parameter

`predict/merge.py` reads a variant's `"formula_order": {"weight": w, "score": "llr" | "explained" | "precision", "by":
"rows" | "formulas"}` (`formula_spec`; anything else in the block is refused). `side_spec` adds it as a fourth element
only when present, so every existing variant's side is as before; `MergeRanker.for_variant` passes it, and the windows of
`predict/run.py`, `benchmark/baselines.py`, `benchmark/rerank_features.py`, `benchmark/casmi2022.py` and
`rankers/casmidiag/tables.py` all go through `MergeRanker.windows` (and the resample override's, `rankers/regroup.py`).
`MoleculeQuery` carries each spectrum's (mz, it, precursor m/z, adduct), filled by `molecule_query` from the ranker's
query dicts, which hold the same peaks as the scorer rows. `with_formula_order(params, variant, block)` gives the
benchmark a variant's tables under an order without registering it. No variant of `predict/merge_params.json` has the
block.

**The harness scorer** `predict/scorers/formula.py` (9 columns: `formula_explained`, `_precision`, `_llr`, `_llr_rank`,
`_llr_gap`, `_explained_rank`, `_explained_gap`, `_n_close`, `_group_n`): the same scores over a list's candidates, the
hydrogens from the molecule's consensus mass (the same count the pool's mass gives inside the window), independent of
the keys' order; its test checks it against the side's step-6c evidence row for row. It was not scored on any table.

**Tests** (`tests/test_formula.py`, 11): the composition against RDKit; the hydrogens; the space's ratio and RDBE bounds;
the scores pure, adduct-aware (glucose's Na-carrying fragments explained under [M+Na]+ and not as protonated ions; dimers
and doubly charged ions unused) and independent of the rows' order; z by rows and by formulas; the side (weight 0 is S4's
order and scores exactly; a positive weight reorders formula groups; the fill untouched; the detail; the resample
override); **the two paths**: `predict.run` serving a variant with the block and the table path (`with_formula_order`,
`provenance_rows`) give one list, and phase 1's offline re-sort of the weight-0 table reproduces it; the re-sort keeps
promoted hits, other hits and the fill in place; the oracle and the unguarded best; the harness scorer. The full suite
passes before each code commit (519 passed, 6 skipped at the last).

**The existing methods unchanged** (`unchanged_s1.json`; `rankers/scope.py check-unchanged --method
merge_rerank_combined3_regroup_top300 --n 30 --processes 8 --tag formula`, 45 s, peak 17.0 GB): S1's served lists on the
scope check's seeded 30 dev molecules, by this branch's serving code, against main's end-to-end lists
(`build/benchmark/submissions/merge_rerank_combined3_regroup_top300@poolAB_t1_{class2,class1}.csv`): **30 of 30 identical
under class2 and under class1**. The record's commit reads `a38cc7c-dirty` for uncommitted edits to
`rankers/formula/phase1.py` only (its renderer and projection), outside the serving path. P (the poolstruct variant)
shares S1's side and adds only its scorer, which this branch does not touch.

## The Kaggle projection of the order's cost (`projection.json`, `phase1.py projection`)

No kernel probe was run (nothing is registered). From the measured cost per window row (`phase1_tables.json`) and the
kernel v14's 2,793,335 tier-B rows for the placeholder's 400 molecules (`results/kaggle/v14/timing.json`), each table's
main-window rows per tier-B row (1.06 to 1.19), on one process (the windows stage is serial) and 6 times the laptop:
**0.06 h at tier 1's 11.4 µs a row (213 s), 0.17 h at CASMI's 30.3 µs (602 s)**, against the 9-hour limit and the
submitted recipe's projected 1.55 to 1.84 h (`results/rankers/scope/README.md`).

## Memory and time per job

Every heavy job alone, under `rankers/formula/run.sh` (`rankers/poolprior/memory_watchdog.py --limit-gb 36
--max-python 24 --interval 5`); peaks are the watched tree and all python on the machine (other sessions' included).

| job | seconds | peak tree / all python (GB) |
|---|---|---|
| smoke (8 tier-2 molecules, three attempts: a missing cache seed, a missing output directory, then the run) | 10, 40, 30 | 17.20 / 17.46 |
| `p1_t2`, `p1_t2r`, `p1_t1`, `p1_t1rs`, `p1_casmi` | 414, 131, 218, 56, 91 | 16.56 / 17.97, 21.79 / 21.89, 24.71 / 24.81, 25.61 / 25.71, 18.56 / 18.66 |
| `p1_choose` (tier 2, the rule) | 333 | 2.27 / 10.18 |
| `p1_anatomy` (tier 2) | 4 | 1.20 / 1.30 |
| `p1_read` (dev and CASMI) | 878 | 3.61 / 3.71 |
| `unchanged_s1` (S1's served lists, 30 dev molecules) | 45 | 17.00 / 17.11 |
| `explore` (the scorer's checks: the pool and tier 2) | 135 | 6.94 / 7.04 |

(`logs/pipeline.log` and `logs/memory_*.log` are copies of the build's.)

## Deviations, incidents and choices

- **A smoke run before the rule** (11:22 to 11:24): the positions build on the first 8 GLACIER-clean tier-2 molecules
  (`build/rankers/formula/smoke/`), to check the code path; it was compared with the shipped `rerank_t2_top300.parquet`
  for S4's first 300 keys only (identical for 8 of 8, order scores within 3.2e-7), no answer position read.
- **The scorer's definition was fixed on the training tier** before the rule: the score family (`llr` beside `explained`
  and `precision`), the RDBE ceiling (added after a unit test found a bare C5 explaining C2H5S+) and the loose ratio
  rule, from scratch explorations of tier 2's `_top300` regrouped table (above). Nothing of tier 1 or CASMI was read
  before the rule was committed (`6a5493b`).
- **The tolerance stays frag2's** (5 mDa or 10 ppm), as the brief asks, although 3 mDa / 5 ppm separated formulas better on
  tier 2; with the oracle's ceiling at 4 of 48, no tolerance changes the recall verdict.
- **The `by: formulas` standardisation** was added to the candidates before the rule (z over rows reached −41 where one
  formula holds most rows); it is one of the 54 orders and changed nothing at 300.
- **The coordinator's interruption** (an internet drop around 12:00): the phase-1 chain had already finished at 11:49,
  every stage rc 0 with its record, md5 and memory trace, so nothing was resumed; the uncommitted files were the ones
  intended and were committed after the suite (`32ec09b`).
- **The order's row cost includes every main-window row** (tier A within 10 ppm too), the composition parse and the
  formula spaces; a formula's space is cached (4,096 entries), so the cost per row falls with overlapping windows.
- **Not done, by the rule**: phase 2 entirely (tables, GLACIER, stacked run, CASMI model read, registration, skew check,
  kernel probe). The final slice was never read.

## What is left (for the user)

- **The formula columns as tree features, on the existing tables.** Phase 1 shows the formula term cannot move answers
  across 300, but the oracle has room inside reach (dev regrouped within 25: 141 to 159 of 232; CASMI would-be B within
  100: 100 to 107), where the trees rank and where `frag2` and S5's `formula_group` already work within formula groups.
  A cheap test needs no new order: score the existing `_top300` tables and CASMI's features table with
  `predict/scorers/formula.py` (seconds per table) and run P's recipe plus `formula` once, paired against P. It was not in
  this brief's conditions, so it was not run.
- **The recall loss below 300 is within-formula**: the levers are the ranker (the leak-free simulator, a cross-encoder,
  tier-B hard negatives as b75 tried) or isomer-level evidence beyond the first 300, not formula-level evidence.
- `predict/formula.py`'s space could serve other uses (a SIRIUS-like fragmentation-tree score, the precursor's formula
  call when the pool lacks the answer, class 3).

## The formula columns as tree features (the coordinator's follow-up, 4 November 2026)

After phase 1 the coordinator asked for the cheaper test of "What is left", as one candidate: the formula columns as
re-ranker features on the existing `_top300` tables, no new order.

### The rule (written and committed before any formula score table, model or reading existed)

**The candidate F**, `combined3_regroup_top300_poolstruct_formula`: P's recipe (`merge_rerank_combined3_regroup_top300_poolstruct`,
`results/rankers/poolprior/README.md`) with the scorer `formula` appended, one stacked run:

```
rankers/stack.py --scorers frag2 glacier analogue poolstruct formula --keep-ids build/rankers/regroup/dev_glacier_clean.txt --top 300 \
    --max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_poolstruct_formula \
    --export --oof-dir build/rankers/formula
```

S1's settings (rank:ndcg, 2:1, variant A, depth 4, min_child_weight 10; frag2's per-fold loss tables), trained on the
GLACIER-clean tier-2 molecules with their regrouped resample lists; its export moved to `build/rankers/formula/models/`.
The formula score tables come first: `rankers/score.py --scorer formula --top 300` on the five `_top300` tables (tier 1,
its regrouped kept and resampled tables, tier 2 and its regrouped resample lists) and `--external casmi` on CASMI's
feature table; `predict/scorers/formula.py` at frag2's tolerance, as committed (`6218f55`).

**The read**: `rankers/scope.py compare --pair combined3_regroup_top300_poolstruct_formula 300 combined3_regroup_top300_poolstruct 300`
(F's export by `--model`, both runs' tier-2 out-of-fold files by `--oof`, P's being
`build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet`; `--no-rule --name compare_p --out-dir
results/rankers/formula`), against P's export `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5
`e6096eb05176ecee6cea62aab70e0080`), both on the same untagged `_top300` tables, paired by molecule over the
GLACIER-clean dev molecules (`build/rankers/regroup/dev_glacier_clean.txt`: tier 1 without the final slice
`benchmark/frozen/final_slice_t1.txt`, md5 `17a8b76f9649527754297aaee448260f`, never read; no `--final`); then
`rankers/frag3/verdict.py` on the pair (`verdict_p.json`).

**F is adopted if** (the second-final rule, as the scope, b75, frag3 and poolprior reads used it): its expected board
delta against P at p2B 0.2 (0.19 class 1 refs >= 1 + 0.28 would-be A + 0.2 the mean of the kept and resampled regrouped
tables' differences; joint bootstrap, 1,000 resamples, seed 0) is above zero with its 95 % interval above zero, and its
would-be-A and class-1 (refs >= 1) differences are each >= -0.03. Reported beside it, outside the rule: would-be B on the
plain rows, each regrouped table alone, the deltas at p2B 0, 0.1 and 0.3, tier 2 out of fold.

**CASMI**: one read of F's export on CASMI's feature table through `rankers/casmidiag/read_casmi.py --models
combined3_regroup_top300_poolstruct_formula --model ...=<the export> --name formula_read --log "..."`, paired against S1's
and P's recorded served reads, logged in `results/benchmark/casmi2022/reads.log`; reported, never part of the rule.

**If adopted**: F is registered as `merge_rerank_combined3_regroup_top300_poolstruct_formula` (a copy of P's variant, the
scorer `formula` appended to `extra`, the export moved into `predict/`, the kaggle block P's: the scorer reads no file),
its `submission` string beginning "NOT A SUBMISSION CANDIDATE: do not submit"; then the end-to-end run on tier 1 with
this branch's own caches and `rankers/skew.py` (0 molecules differing). **If not**: nothing is registered and the export
stays in `build/rankers/formula/models/`. No second candidate either way: the tighter tolerance of the scorer checks
(3 mDa / 5 ppm) is described below, not run.

### The columns at 3 mDa / 5 ppm (described, not run)

The coordinator asked for the tighter tolerance to be described, not run as a second candidate. The nine columns would be
the same functions of `predict/formula.py` with `TOL_DA = 0.003` and `TOL_PPM = 5.0` in place of frag2's 0.005 and 10
(the scorer reads the module's constants; the window order would change with them too). On the training tier
(`explore.json`, `tier2.variants`, 605 molecules of tier 2's regrouped `_top300` table with two formulas or more
in S4's first 300) they separate the answer's formula better than the shipped columns:

| score | first among the first 300's formulas, shipped / 3 mDa 5 ppm | above the other-formula rows S4 places above the answer, shipped / 3 mDa 5 ppm |
|---|---|---|
| `llr` | 54 % / 58 % | 74 % / 79 % |
| `explained` | 41 % / 36 % | 40 % / 51 % |
| `precision` | 32 % / 46 % | 66 % / 73 % |

A narrower window lets fewer chance subformulae explain a peak: `llr` and `precision` gain on both measures, while the
plain explained share names the answer's formula first less often (36 % against 41 %) yet ranks it above more of the
rows S4 places above the answer (51 % against 40 %); why the first share falls was not examined. Tier 2's spectra come from many instruments; CASMI's are
Orbitrap data and the hidden test is timsTOF, whose fragment mass accuracy no file of the project measures, so the
pipeline keeps one tolerance for frag2 and this scorer.

### An incident before any reading: a duplicated column name

The first stacked run (13:03, 117 s, peak 14.7 GB) stopped while fitting its first fold: XGBoost refused the matrix
because the scorer's column `formula_group` (the list's candidates of the formula) has the name of S5's own feature
`formula_group` (the window's candidates of the formula, `predict.rerank.FEATURES`). Nothing was trained or read; no
record was written. The column was renamed `formula_group_n` (the scorer's version 2; the values are unchanged),
`tests/test_formula.py` now checks that the scorer's columns and the re-ranker's features are distinct, the six version-1
tables were moved aside to `build/rankers/formula/scores_v1/` (their md5s were in the first `score_tables.json`), and the
six tables were scored again before the stacked run, which then ran as the rule wrote it.

### The score tables (`score_tables.json`; `rankers/formula/followup.sh score`, version 2)

| table | rows | md5 | seconds | peak tree / all python (GB) |
|---|---|---|---|---|
| `build/rankers/formula/scores_t1_top300.parquet` | 3,858,335 | `94cdec5f8a6d932581b5f4c32502b4f3` | 237 | 4.06 / 4.30 |
| `scores_t1_retier_top300.parquet` (counts kept) | 98,908 | `fc4027b3ccf71a3030724c95c0c36124` | 10 | 1.41 |
| `scores_t1_retier_resample_top300.parquet` | 98,908 | `d167c20e8e5c93bb1a624617e32e5b88` | 11 | 1.43 |
| `scores_t2_top300.parquet` | 4,639,949 | `a6fdd77b2c1cd09bede06e55118500e1` | 701 | 7.74 |
| `scores_t2_retier_resample_top300.parquet` | 901,835 | `0ad3cce4bf5bb429b2b35da9bb8d8084` | 137 | 6.56 |
| `scores_casmi_top300.parquet` (CASMI's feature table) | 109,379 | `10e8276e56410745d8547da7af0bc293` | 45 | 6.33 |

(Peaks of the watched tree; `score_tables.json` has both peaks of each job. The rows are the tables' own counts. The
scorer runs on one process: 58 µs a candidate on tier 1, 148 µs on tier 2 with its more numerous spectra, 379 µs on CASMI's
table with its longer peak lists; `scorer_seconds` over the rows.)

### The stacked run and the read

`rankers/stack.py`, the rule's command (`results/rankers/combined3_regroup_top300_poolstruct_formula/stack.{json,md}`;
434 s, peak 17.8 GB): 101 features (P's 92 and the scorer's 9), the refit at 753 rounds (folds 347, 797, 622, 800, 768:
one fold at the 800-round cap), the export checked against XGBoost's margins (0.0) and moved to
`build/rankers/formula/models/rerank_model_combined3_regroup_top300_poolstruct_formula.json` (md5
`b29c06bf04af9adc1dc57443da429da5`). Tier 2 out of fold: 0.4551 on the plain rows' 20/40/40 (P's run: 0.4540) and 0.3748
on the regrouped lists (P's: 0.3790), the base 0.4178 as in every run of this recipe.

**The read** (`compare_p.{json,md}`, 252 s, peak 11.3 GB; `verdict_p.json`), F against P over the GLACIER-clean dev
molecules (n 485 / 379 / 230 / 220):

| | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled |
|---|---|---|---|---|---|
| F | 0.9064 | 0.8406 | 0.7506 | 0.6107 | |
| P (`merge_rerank_combined3_regroup_top300_poolstruct`) | 0.9148 | 0.8470 | 0.7589 | 0.6052 | |
| **F − P** [95 %] | −0.0084 [−0.0175, −0.0007] | −0.0064 [−0.0167, +0.0027] | −0.0083 [−0.0218, +0.0051] | +0.0055 [−0.0081, +0.0198] | +0.0121 [−0.0027, +0.0286] |

| expected board delta, F − P (regrouped term) | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| **mean of kept and resampled (the rule's)** | −0.0034 [−0.0074, +0.0002] | −0.0025 [−0.0068, +0.0013] | **−0.0016 [−0.0065, +0.0028]** | −0.0008 [−0.0065, +0.0047] |
| kept | −0.0034 [−0.0074, +0.0002] | −0.0029 [−0.0072, +0.0010] | −0.0023 [−0.0073, +0.0023] | −0.0018 [−0.0077, +0.0038] |
| resampled | −0.0034 [−0.0074, +0.0002] | −0.0022 [−0.0065, +0.0016] | −0.0010 [−0.0061, +0.0035] | +0.0002 [−0.0059, +0.0059] |

Tier 2 out of fold, paired by molecule: plain rows 20/40/40 +0.0011 [−0.0029, +0.0052], class 1 −0.0075 [−0.0150,
−0.0002], class 2 +0.0065 [−0.0022, +0.0152] (n 699); regrouped lists class 2 −0.0042 [−0.0151, +0.0071] (n 682). P's
levels reproduce its record (`results/rankers/poolprior/README.md`: 0.9148, 0.8470, 0.7589, 0.6052).

**The rule** (`verdict_p.json`): the board at p2B 0.2 is −0.0016 with its interval [−0.0065, +0.0028] not above zero:
**condition 1 fails; F is not adopted.** Would-be A (−0.0064) and class 1 (−0.0084) are within −0.03. Nothing is
registered, no end-to-end run or skew check was made, and F's export stays in `build/rankers/formula/models/`.

**CASMI** (`results/benchmark/casmi2022/formula_read.{json,md}` and the `.rr.csv`; logged in `reads.log`,
2026-11-04T18:37:51Z; 10 s), F's export on CASMI's feature table against the recorded served reads:

| group | n | F | F − P (served) [95 %] | F − S1 (served) [95 %] |
|---|---|---|---|---|
| new | 392 | 0.3564 [0.3219, 0.3941] | −0.0059 [−0.0176, +0.0047] | +0.0253 [+0.0105, +0.0411] |
| new, would-be A | 202 | 0.4520 | −0.0146 [−0.0323, +0.0019] | +0.0025 [−0.0193, +0.0246] |
| new, would-be B | 182 | 0.2658 | +0.0036 [−0.0097, +0.0152] | +0.0517 [+0.0320, +0.0724] |
| eMolecules | 29 | 0.5623 | −0.0282 [−0.0797, +0.0028] | −0.0063 [−0.0667, +0.0489] |

(F − S1 is P's own gain over S1 with F's small loss to P on top.)

**What it says.** The formula columns add nothing the trees can use over P: every dev difference is within noise, with
the same small pattern as the window order's (a little on the regrouped tables, a little lost on class 1 and would-be A),
and CASMI agrees (−0.006 on the new molecules, +0.004 on would-be B, −0.015 on would-be A). Inside the first 300 the
trees already see S5's `formula_group` and frag2's within-formula columns; the formula-level evidence of predict/formula.py
adds a weak signal that at frag2's tolerance does not separate isomers (they share the formula) and only partly separates
near-isobaric formulas (phase 1's anatomy). The tighter tolerance (above) was not run, as instructed.

**Memory and time of the follow-up** (each job alone under the watchdog; `logs/`): the score tables 237, 10, 11, 701, 137
and 45 s at peaks of 1.4 to 7.7 GB (the version-1 scoring before the rename took 227, 10, 11, 666, 136 and 46 s); the
first stacked run 117 s to its stop at 14.7 GB; the stacked run 434 s (439 s for the job) at **17.8 GB, the follow-up's
peak**; the compare 252 s at 11.3 GB; the verdict 5 s; the CASMI read 10 s at 1.3 GB. The records `compare_p` and
`formula_read` carry the commit `77b81d6-dirty`: the tracked files then modified were the copies of the scoring jobs'
memory traces under `logs/`, no code.
