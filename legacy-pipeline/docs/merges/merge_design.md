# The merge: design proposal (29 October 2026)

Step 3 of `docs/merges/final_model_and_merge_plan.md`: one submission from the library cosine search (class 1) and the class-2
ranker (`final30`), built as a method in `predict/methods.py`, scored by `benchmark/baselines.py` on every condition of
both tiers, then packaged through `deploy/` and submitted once for the leaderboard read. This page is the discussion
deliverable, not the build: for each of the plan's nine points it says what the benchmark already answers, what
measurement would settle it, the recommended default, and the question left for the user. It ends with the order of
work, the cost of each step and the decisions needed before building.

Numbers come from the committed records named next to them. The ones new to this page (the 0.7 gate read per
condition, the ranker's agreement with the library's top hit, and which tier each benchmark molecule would fall in
without its library flag) are computed by `scripts/merge_estimate.py` from the committed per-molecule score tables and
the rebuilt submissions, into `results/merge/estimate.json`. No merge code exists yet; nothing ran on Modal or Kaggle.

## What is fixed, and the numbers that frame the merge

| component | what it scores today | source |
|---|---|---|
| library search, class 1 | `cosine_padded` on the tier-A pool: tier 1 0.534 (np slice 0.927, about 0.88 over molecules with a reference; `class1_k1` 0.376 on the base pool), tier 2 0.875 | `results/pool/README.md`, `benchmark/README.md` |
| ranker `final30`, class 2, `mean` over spectra, tier-A pool | tier 1 0.526 [0.510, 0.543], gain over the spectrum-blind control +0.291; tier 2 0.533, gain +0.385; hit@25 0.816 and 0.861; the answer in its 5 ppm window for 2,284 of 2,634 tier-1 molecules (79 windows empty) | `results/ranker/final30.json`, "The final checkpoint" in `results/ranker/README.md` |
| the same on windows without visible library candidates (`mean_drop_visible`) | tier 1 0.555 (np 0.569 against 0.516), tier 2 0.580 | same record |
| the anchors that read no spectrum | library-first 0.372 / 0.365; spectrum-blind 0.235 / 0.148; `formula_random@poolA` 0.143 / 0.123 | same record; `results/pool/README.md` |
| class 3 | 0 for every method that ranks a pool | `benchmark/README.md` |
| the hidden test | 0.169 (`cosine_padded`) and 0.160 (`router`): about one molecule in six has a usable library hit, the formula window over COCONUT plus the library adds nothing measurable, the class-1 share is about 0.19 | `results/kaggle/README.md` |

Two facts make the cheap readings below possible and shape the design:

- **The ranker's order for a molecule is the same under every condition.** It reads the query spectra and the pool
  window, never the library, so its class-2 per-molecule ranks (`results/benchmark/ranker_final30_mean@poolA_t*_class2.per_molecule.csv`)
  are also its ranks under class 1 and the `k` conditions. The ranker alone therefore scores 0.526 on tier 1 and 0.533
  on tier 2 on class 1 as well as class 2; the library search only has to add to that.
- **The router's 0.7 gate is readable per molecule from the committed anchors.** `cosine_padded` and `router` differ
  exactly when the best cosine is below 0.7, so where their submissions coincide and the library proposed anything, the
  best hit was at or above 0.7 ("confident"). That gives, per condition, how many molecules carry a confident hit, how
  often it is right, and the score of "the library's order when confident, otherwise the ranker's order".

### The 0.7 gate, read from the committed tables (`results/merge/estimate.json`, `gate_preview`)

> **Correction (29 October 2026).** The "confident hit (≥ 0.7)" counts below are overstated: the estimate reads
> "confident" from a proxy (the `cosine_padded` and `router` submissions coincide, on the base pool), which also counts
> molecules whose formula window was empty, held only library hits, or whose random order put the single hit first.
> The feature table's exact counts (`results/merge/README.md`, "Sanity checks", from `results/merge/features_counts.json`)
> are, against the estimate's: tier 1 class1 1,308 (1,414), class1_k1 904 (1,017), class1_k3 1,144 (1,254), class1_k10
> 1,264 (1,371), class2 363 (475); tier 2 class1 2,961 (2,970), class1_k1 2,461 (2,509), class2 1,426 (1,461): about
> 8 to 12.5 % over on tier 1's class-1 conditions, 31 % on tier 1's class 2 and under 3 % on tier 2. The
> last column's scores used the library's list on those extra molecules too; the exact rule (R1 at 0.7 on the table)
> scores at or above them in every row, so the conclusions drawn from this table stand.

| tier, condition | confident hit (≥ 0.7) | of which right at top 1 / a miss | `cosine_padded` | `router` | ranker alone | library when confident, else the ranker |
|---|---|---|---|---|---|---|
| t1 class1 | 1,414 of 2,634 | 1,153 / 173 | 0.534 | 0.523 | 0.526 | **0.654** |
| t1 class1_k1 (base pool) | 1,017 | 608 / 271 | 0.376 | 0.371 | 0.526 | 0.562 |
| t1 class1_k3 (base pool) | 1,254 | 881 / 206 | 0.473 | 0.457 | 0.526 | 0.600 |
| t1 class1_k10 (base pool) | 1,371 | 1,056 / 175 | 0.516 | 0.514 | 0.526 | 0.633 |
| t1 class2 | 475 (all wrong) | 0 / 475 | 0.085 | 0.136 | 0.526 | **0.463** |
| t2 class1 | 2,970 of 3,172 | 2,582 / 54 | 0.875 | 0.862 | 0.533 | 0.885 |
| t2 class1_k1 (base pool) | 2,509 | 1,489 / 312 | 0.618 | 0.583 | 0.533 | 0.662 |
| t2 class2 | 1,461 (all wrong) | 0 / 1,461 | 0.073 | 0.102 | 0.533 | **0.340** |

Under the plan's mixes (`mix_preview`; class 3 counted as 0): on tier 1 the 0.7 gate scores 0.372 even, 0.466 at
50/30/20 and 0.316 at 20/40/40, against the ranker alone at 0.351, 0.421 and **0.316**; on tier 2, 0.408 / 0.544 /
0.313 against 0.355 / 0.426 / **0.320**. At the mix the probes point to, the first pipeline's shape of gate is worth
nothing on tier 1 and less than nothing on tier 2: the 18 % (tier 1) to 46 % (tier 2) of hidden molecules whose
nearest library analogue scores above 0.7 pay for every class-1 molecule the library finds. The merge has to be
calibrated, and the mix it is calibrated for is a decision (point 1 and point 2).

The ranker's rank of the library's top hit is the signal the raw cosine lacks (`ranker_rank_of_library_top_hit`):

| tier, condition | the top hit is | n | ranker has it at 1 / within 3 / within 25 |
|---|---|---|---|
| t1 class1 | confident and right | 1,153 | 0.556 / 0.775 / 0.958 |
| t1 class1 | confident and wrong | 261 | 0.146 / 0.249 / 0.475 |
| t1 class1 | unconfident and right | 73 | 0.370 / 0.507 / 0.740 |
| t1 class1 | unconfident and wrong | 854 | 0.036 / 0.115 / 0.495 |
| t1 class2 | confident (always wrong) | 475 | 0.156 / 0.309 / 0.592 |
| t2 class1 | confident and right | 2,582 | 0.436 / 0.635 / 0.861 |
| t2 class1 | confident and wrong | 388 | 0.173 / 0.415 / 0.747 |
| t2 class2 | confident (always wrong) | 1,461 | 0.129 / 0.313 / 0.671 |

Used as an all-or-nothing condition ("library first only when confident and the ranker has the hit within 25") it
already moves tier 1 to 0.638 on class 1 and 0.484 on class 2 (`agreement_gates`); as a feature of a calibrated score
it should do more, because it lets a doubtful hit sit at rank 2 or 3 instead of rank 1 or nowhere.

## The recommended shape

One method, `merge`, in `predict/methods.py`, parametrised by a committed JSON of fitted values
(`predict/merge_params.json`), with the ranker behind a small optional adapter (`predict/ranker.py`: load the
checkpoint and the precomputed tier-A embeddings, embed query spectra, score a window) so that the anchors still run
without torch. Per molecule:

1. **Library search as today**: same-adduct 10 ppm windows, the exact cosine, the best cosine per library molecule, and
   the number of the molecule's query spectra that reach it.
2. **Ranker as today**: the query spectra embedded once, the 5 ppm tier-A window read from the precomputed embeddings,
   one cosine per spectrum and candidate, combined over the spectra by a weighted mean (point 6; the plain mean until
   the weights are measured).
3. **One calibrated probability per candidate**, from two small models fit on tier 2:
   - a library hit `c`: `p_lib(c) = σ(a·cosine + b·agreement + d·n_matching + e)`, where `agreement` is the ranker's
     rank or score of `c` on the window (the table above) and `n_matching` the share of query spectra with a hit on `c`;
   - a window candidate `c`: `p_rank(c)` from a softmax of the ranker's combined scores at a fitted temperature, with
     the window size as it is, times a demotion factor for candidates that have visible library spectra which do not
     match the query (point 3).
4. **One list sorted by probability**, deduplicated by metric key, cut at 25; the window at 10 ppm when the 5 ppm
   window is empty; the fallback guess when nothing remains; the strict writer unchanged (point 5).

Why a probability sort rather than a threshold: for a fixed set of candidate probabilities the expected reciprocal
rank is maximised by sorting on them (the weights 1/k decrease, so the rearrangement inequality applies). The router is
the special case where `p_lib` is 1 above a cut and 0 below; the sort subsumes it and also places a doubtful hit at
rank 2 to 5, which the all-or-nothing gate cannot. The two models are logistic fits with a handful of parameters, so
they are fit in seconds from a feature table and cannot overfit 3,172 molecules in any way the tier-1 read would miss.

The one piece of infrastructure every measurement below needs is that **feature table**: for both tiers and the five
library conditions (`class1`, `class1_k1`, `_k3`, `_k10`, `class2`; class 3 only checks that nothing breaks), one row per
(molecule, candidate) with the source (library hit, window candidate or both), the best library cosine and the number of
matching spectra, the ranker's per-spectrum cosines, the window size, the candidate's library flag, its formula and
whether it is the answer. The ranker's part is computed once per tier (its order does not depend on the condition);
only the library side runs per condition. With the table on disk, every sweep (threshold, calibration, adduct weights,
demotion, formula hedging) is seconds of pandas with the paired bootstrap, and the method's benchmark score is
reproduced from the table before `baselines.py` runs it end to end. Note that the `k` conditions have only been run on
the base pool; the table runs everything on the tier-A pool, the submission's pool.

## The nine points

### 1. What each class can score, and the mix

**Already answered.** The component numbers above; the probes' reading that the class-1 share is about 0.19 and that
the base pool's formula window buys nothing on the test. `benchmark/run.py --mix` combines a method's three class
scores under four mixes: even, 50/30/20, 20/40/40 and 60/40/0.

**Measurement.** None beyond scoring the merge on the six conditions of both tiers and printing the mixes. What to
report, per tier: class 1 (and `class1_k1`, the sparse-reference claim), class 2, class 3 (0), the four mixes, the np
slice and the linked subset, with the paired difference against the ranker alone and against `router` on the same
molecules. The leaderboard read after the first submission is the only true mix.

**Default.** Report the four committed mixes; make 20/40/40 (the probes' reading if half of the unknown molecules are
in the pool) the headline, with the even mix beside it. Expect the hidden test below the benchmark on every class:
tier 1's class-2 chemistry is library molecules (the prior the ranker learned, visible in the 0.235 blind control), and
the test's class-2 molecules are not.

**Question.** Is 20/40/40 the headline mix, and should a more pessimistic 20/20/60 be added to `MIXES`?

### 2. The gate between a library hit and the ranker

**Already answered.** The table above: at 0.7 the library is right at the top for 1,153 of 1,414 confident tier-1
class-1 molecules and wrong for 475 hidden ones; the agreement signal separates the two groups about four to one at
rank 1. The all-or-nothing gate is worth nothing at the probes' mix. The remaining class-1 molecules (1,220 unconfident
on tier 1, 73 of them with the library right at the top) are where the ranker carries class 1: it scores 0.723 on the
`1-5` references bucket and 0.401 on the no-reference bucket, both far above the library (`by_refs`).

**Measurement.** From the feature table, on tier 2: fit `p_lib` on the class-1 conditions (positives: the hit is the
answer) and class 2 (every hit is a negative) together, the two classes weighted to the calibration mix; fit the
ranker's temperature on class 2; then the probability sort, scored per condition, with the paired bootstrap against the
ranker alone and against `router`. The reading is on tier 1: class 1, `class1_k1`, class 2, the np slice and the linked
subset, and the mixes. The guard against tier 2's peculiarity (46 % of its hidden molecules have a confident wrong
analogue, against 18 % on tier 1, because tier 2 is well-studied COCONUT families) is exactly that tier-1 read. One more
row to print: the gate's cost on class 2 per slice, so that the np slice's 113 confident wrong hits are seen.

**Default.** The probability sort with `cosine`, `agreement` and `n_matching` as the library features; calibration
weights equal to the headline mix (class 2 weighted twice class 1); no hard threshold anywhere. If the fitted sort does
not beat the "confident and agree within 25" rule on tier 1's mixes, ship the rule: it is one line.

**Question.** The calibration mix (the weight of class 2 against class 1 when fitting): the headline mix, or even?

### 3. The visible library against the ranker's class-2 prior

**Already answered.** Removing every candidate with visible library spectra lifts the ranker from 0.526 to 0.555 on
tier 1 (np 0.516 to 0.569) and from 0.533 to 0.580 on tier 2 (`mean_drop_visible`); its gain over its own stripped-window
control rises from +0.291 to +0.303, so about +0.012 of the lift is the library prior removed and the rest is the
smaller window. On the hidden test every class-2 answer is a non-library molecule, so that correction is free on class
2. It is not free on class 1: there the answer is a library molecule, and under `class1_k1` the best cosine is below 0.7 for
1,617 of 2,634 tier-1 molecules (1,190 of them have no reference at all), so a rule that drops candidates with
non-matching library spectra would drop the answer itself. The gate's library hit and the demotion are two sides of one feature.

**Measurement.** Demotion as a multiplicative factor on `p_rank` for window candidates that have library spectra
visible under the condition within the query's same-adduct 10 ppm windows and a best cosine below `x` (two parameters,
the factor and `x`; a second variant demotes every library candidate not promoted by the gate). Fit on tier 2 jointly
with point 2 (the gain is class 2's, the cost is `class1_k1`'s and `class1_k3`'s); read on tier 1 class 2 (the drop rows
bound the gain at about +0.03 overall and +0.05 on np) and on `class1_k1`.

**Default.** Demote, never drop; same-adduct windows only (what the index supports); factor and `x` from the fit.

**Question.** None, unless the user wants cross-adduct library evidence (a new index; not recommended now).

### 4. Candidate coverage: tier A against tier B

**Already answered.** Tier A gives windows of a median 38.5 candidates (a random order scores 0.160 when the answer is
there), tier A plus B 1,908.5 (0.006); 236 of the 245 Enveda natural products are biology-linked and 244 in COCONUT;
178,071 of 182,941 enveda-180 screening compounds are in PubChem and 259 linked, so synthetic molecules are tier B
(`results/pool/README.md`). The new count (`would_be_tier`): without their library flag, 1,278 tier-1 molecules would
still be tier A, **346 would be tier B** (PubChem only; all in the gnps slice, 220 of them with 1 to 5 references) and
1,010 would be in nothing (class 3); every tier-2 molecule would stay tier A. So the benchmark as it stands cannot show
a coverage gain from tier B: every answer is tier A by its library flag, and `--pool-tiers AB` can only add crowding.

**Measurement.** A re-tiering switch for the run: the pool's library-only rows (235,009 of tier A's 1,140,414 rows carry
the library flag and nothing else; 219,514 of them are in PubChem) count as tier B, so the 346 molecules leave tier A
and `--pool-tiers A` scores 0 on them by construction. Then `A` against `AB` on class 2 of both tiers, paired: the
crowding cost on the 1,278 tier-A tier-1 molecules and the 3,172 tier-2 ones, and the coverage gain on the 346 (scored
from zero), plus the variant "tier B only when the tier-A window is empty or its best probability is low" (reserved
slots, point 5). The decision then needs the test's tier-B share, which no offline measurement gives: the plan's order
(submit on tier A, read the leaderboard, then decide) stands. Engineering the measurement is real work: the scorer's
pool reader loads the requested tiers into memory with a key index (93 M rows for `AB` do not fit), so it needs a
windowed reader over the mass-sorted parquet; the windows' fingerprints are about 5 M (tier 1) and 6 M (tier 2) RDKit
calls at about a millisecond each, 10 to 15 minutes per tier on 8 processes, and a fingerprint cache that grows by
some gigabytes; the encoder itself is seconds. On Kaggle, tier B means shipping the whole pool (2.6 GB against the
tier-A columns) and about 760 k candidates for 400 molecules, 15 to 30 minutes on 4 CPUs.

**Default.** Submission 1 on tier A. Build the re-tiering switch and the windowed reader while that submission is
scored; decide `AB` or the reserved-slot variant on the leaderboard read plus the paired benchmark numbers.

**Question.** Build the `AB` measurement now, in parallel with the first submission, or only if the leaderboard read
says the class-2 molecules are outside tier A?

### 5. The 25 slots

**Already answered.** The ranker's top guess has the right heavy-atom formula for 0.838 of tier-1 molecules and the
answer is in its top 25 for 0.816; 38 % of tier-1 windows hold at most 25 candidates, so for them the order is all
that matters; 271 answers lie outside their 5 ppm window and 79 windows are empty (coverage 0.867, the bound on every
row). The scorer gives nothing to a guess whose composition differs from the answer's, so a window with several
formulas is several bets.

**Measurement.** From the feature table: (a) coverage at 5 and 10 ppm, and with the union of the per-adduct windows
instead of the median consensus mass (the 271 misses are the question; a wrong adduct label on one spectrum moves the
median); (b) formula hedging as a rule on the sorted list, "after the top `k` of one formula, insert the best candidate
of each other formula present", for `k` in 3, 5, 10, against no hedging, paired on tier 2 and read on tier 1 (the
calibrated sort already hedges when the second formula's best candidate carries probability; the rule tests whether
the calibration is too confident); (c) the fill order when the list is short.

**Default.** Order: the probability sort over library hits and window candidates; then, when fewer than 25, the 10 ppm
window's remaining candidates in ranker order; then the fallback guess. No reserved slots for tier B until point 4 is
measured. Formula hedging only if (b) pays on tier 1.

**Question.** None.

### 6. Combining a molecule's spectra

**Already answered.** `mean` beats `max` on every run and both tiers (`final30`: 0.526 against 0.520, 0.533 against
0.511), decided. The library search combines by the best hit. The adduct work (`results/ranker/README.md`, "By adduct",
`polarity_control.json`): on the molecules that have both, [M+H]+ beats [M-H]- by +0.053 on tier 2 (1,246 molecules)
and +0.130 on tier 1 (100); [M+Na]+ sits 0.101 below [M-H]- on tier 2 (546) and 0.149 below on tier 1 (35), [M+K]+ 0.106
below (319); [M+Cl]- reads 0.202 below [M+H]+ (195) and [M+CH2O2-H]- 0.079 below (237); [M+NH4]+ and [M-H2O+H]+ equal
[M-H]-. On tier 1's 133 both-mode molecules the `mean` over all spectra (0.537) is above either polarity alone (0.523
positive, 0.421 negative), so a plain mean already helps; the question is whether down-weighting the worst-read adducts
helps more.

**Measurement.** A weighted mean with one weight per adduct, fit on tier 2 (a coordinate search over the 1,953 tier-2
molecules with several adducts, from the feature table's per-spectrum cosines), read on tier 1's 604 molecules with
several adducts and its 133 both-mode molecules, paired against the plain mean; the spread to beat is tier 2's 0.004
and tier 1's bootstrap interval. The library search keeps its best-hit rule (a library hit on any one spectrum is the
evidence). Consistency between the two methods is the `agreement` feature of point 2 and needs no further rule; the
agreement among the molecule's own spectra (the share of spectra whose top candidate is the same) is cheap to add as a
feature of `p_rank` and goes into the same fit.

**Default.** Start the search from the measured order ([M+H]+ 1.0; [M-H]-, [M+NH4]+, [M-H2O+H]+ 0.9; [M+CH2O2-H]- 0.8;
[M+Na]+, [M+K]+, [M+Cl]- 0.6); keep the plain mean unless the tier-1 paired gain clears its interval.

**Question.** None.

### 7. Calibration data

**Already answered.** The benchmark gives per-class score distributions on both tiers, the `k` conditions for sparse
references, per-molecule ranks for paired comparisons, and the ranker's blind and library-first anchors; the
run-to-run spread of the ranker is 0.001 absolute, 0.011 on the tier-1 gain, 0.056 on np, 0.004 on tier 2 (the merge
itself is deterministic given the checkpoint, so only the bootstrap applies to it). What the records lack is the
ranker's candidate scores (only ranks are stored) and the library's best cosines per molecule (only the submissions),
which is why the feature table is the first build item.

**Measurement.** The feature table, both tiers, five conditions, tier-A pool. Fit everything on tier 2; read on tier
1; freeze the fitted JSON and report tier 1 once, with the per-condition tables and the mixes. The gnps slice's 1,010
molecules in nothing are the class-3 proxy; under class 3 the score is 0 whatever the method does, so the only check
there is that the merge writes a valid row for every molecule.

**Default.** As stated. Tier 2 fits, tier 1 reads, nothing is tuned on tier 1.

**Question.** None.

### 8. Packaging constraints carried into the design

**Already answered.** The notebook: 9 hours, 4 CPUs, no internet; the v3 kernel ran in 88 s with a 29 s copy of the
library to local disk (`results/kaggle/README.md`). Kaggle's image has torch 2.11 (CPU) and no RDKit; the wheels are
shipped. The ranker checkpoint is plain tensors loaded with `weights_only` and needs no DreaMS file; embedding 6,913
spectra took 101 s on this laptop's CPU (about 15 ms each; the test's 1,500 spectra are under a minute), and reading
116,263 window candidates from the precomputed embeddings 1.3 s.

**What changes.** The dataset grows from 1.45 GB to about 4.2 GB: the checkpoint (425 MB), the tier-A embeddings
(2,336 MB float16 plus the 18 MB key index, read by memory map), the library search columns (1,318 MB), the tier-A pool
columns, `code.zip` with `ranker/` added to `predict/` and `clean/` (the vendored DreaMS layer code is MIT), the wheels,
the fitted `merge_params.json`. The kernel copies the embeddings to local disk like the library (about a minute) and
reads them by memory map, so the peak memory stays near the v2 run's 2.9 GB plus the 425 MB model. Tier B would add the whole pool (2.6 GB) and RDKit fingerprinting at run
time; nothing in the design above depends on it.

**Default.** Ship tier A, the precomputed embeddings and the checkpoint; run the ranker on CPU; keep the numba cosine.
`deploy.kaggle build/dry-run` gains the new files and the ranker's dependencies; one dataset version, one kernel push,
one submission, recorded as before.

**Question.** None.

### 9. Order of work

1. **Feature table** (`predict/ranker.py` adapter; `benchmark/merge_features.py` writing one parquet per tier under
   `build/merge/`): a day of code; laptop compute about 2 minutes (tier 1) and 5 minutes (tier 2) of embedding plus
   25 s per condition of cosine search. Output: the table and its counts.
2. **The fits and the sweeps** (`predict/fit_merge.py`, writing `predict/merge_params.json` and
   `results/merge/fits.json`): the gate (point 2), the demotion (point 3), the adduct weights (point 6), the window
   and hedging rules (point 5), each as a paired reading on tier 2 then tier 1. A day; compute in seconds per sweep.
3. **The `merge` method** in `predict/methods.py` with its unit tests in `tests/test_predict.py` (the sort, the
   deduplication, the fill, the fallback, the strict writer; the fitted JSON read once), and the ranker hook in
   `benchmark/baselines.py` and `predict/run.py`. A day.
4. **Score** the merge on the six conditions of both tiers through `baselines.py` (about 5 minutes per tier for the
   ranker once, 25 s per condition for the search), write `results/benchmark/merge_t*_*.scores.json`, the README
   section (`benchmark/README.md`: the anchor tables gain a row; a new `results/merge/README.md` with the fits, the
   per-condition tables, the slices and the mixes). Half a day. Pull request; the user merges.
5. **Package and submit**: `deploy.kaggle build`, `dry-run` on the placeholder (the library search must still score
   1.0 there; the ranker's rows are additive), `upload` (about 4 GB, tens of minutes), `push`, `submit` when the user
   says so, `record`. Half a day; one Kaggle run of a few minutes.
6. **Tier B** (point 4): the re-tiering switch, the windowed pool reader, the `A` against `AB` measurement. One to two
   days of code, about an hour of laptop compute; decided on the leaderboard read.

No Modal, no devbox; the only external service is Kaggle, at step 5, on the user's word.

## Decisions needed before building

1. **The headline mix** (point 1): 20/40/40 with the even mix beside it, as proposed? Add 20/20/60?
2. **The calibration mix** (point 2): fit the gate with class 2 weighted twice class 1 (the headline mix), as
   proposed, or even? The preview shows this choice decides whether the library's hits are used beyond the cases
   where the ranker agrees.
3. **Tier B now or later** (point 4): build the `AB` measurement in parallel with the first submission, or only
   after the leaderboard read?
4. **The submission** (points 8 and 9): the first submission goes out as soon as the benchmark numbers are in the
   pull request, on your word, as the plan's step 9 says. Confirm.

Everything else above is a default the measurements settle, and the build will proceed on it unless told otherwise.
