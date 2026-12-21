# Wave 15 Stage 0 MA-0A: no-GLACIER routing, in-database pooling kill-test and view-depth audit

## Verdict: **DROP** (all three arms), `IN_DB_KILL_TEST = FAIL`

- **A1, routing of molecules with no GLACIER score (graveyard `#102`): DROP.** It is a second DROP of the route that
  `#107` (T11) already tested. On the 38 molecules it acts on, the nested out-of-fold result is
  `-0.015034 [-0.047858, +0.005768]` (5 better, 5 worse, 28 tied).
- **A2, full-stack conversion of W13-C1 per-view pooling: `IN_DB_KILL_TEST = FAIL`.** The test uses an oracle that
  reads the answer labels. For each molecule it picks flat pooling or one single view, whichever gives the best
  **final** rank through the stack. On the dev04 cube this oracle moves Enveda natural products by at most `+0.00241`
  (upper 95% bound). On the board simulator it moves the score by at most `+0.001246`. Both are under the
  pre-declared kill thresholds of `+0.0050` and `+0.0020`. The bound covers a choice of one view (or flat pooling) per
  molecule. It does not cover every possible pooling function, and the board leg uses a reduced stack (see
  [What was measured](#what-was-measured-and-how)).
- **A3, view depth: no change.** Truncating to 3, 6 or 9 views leaves Enveda natural products and TIMS Bench plant
  standards exactly unchanged in the full stack. The only measurable effect is on Public natural products, and it is
  below `0.0015`.

Measured against `w14_full`, every arm is at most a few thousandths, within noise. Against the public board's `0.492`,
nothing changes: no arm alters what `w14_full` ships, so the cumulative standing stays that of `w14_full`
([record](../w14_t34_full_bundle/README.md); board simulator `dev_2_3` `m6_sub1_calibrated` `+0.006582` vs `0.492`).
The board forecast from Enveda natural products and TIMS Bench plant standards is `+0.000` for every arm.

Cost was 0.0 compute units and 0 GPUs; all work ran on local CPU under `nice -n 10` with at most 6 workers. There
were no Colab, Modal or Kaggle actions, and no production code was changed. Reads: 0 CASMI files and no `sealed_1_3`
row scored, printed or inspected (the board manifest loads sealed rows and drops them at once, as sanctioned in post
`#14`). Every parquet read that has a molecule column was limited to folds 0 to 4 (or to the `dev_2_3` boards) inside
the read. For the evaluation, judge and board processes this is measured by a logged trace; for the three preparation
scripts it rests on the predicates in their code (see [Locks](#locks)).

## What was measured, and how

**Stack.** The reading is the `w14_full` in-database stack in its dev04 cube form: `wave_d_s4_t1a` plus Track 1A v2
and Track 1C, the T07 W13-C1 cache, T08 (`mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`,
`stdR == 1.0`, 0% prior shrinkage) and T27 gap-fill. The code is [`cube_hook.py`](cube_hook.py). Reach rows (T15,
T35) are not in the cube. Every arm changes only in-database W13-C1 scores, so Reach code is held fixed and shared by
every variant.

**Variance lock: pure spectral (`fix3`).** T08 scales the W13-C1 term to the spread of the spectral score on the
shortlist. The hook takes that spectral score from `cube_hooks.extract_shortlist_spectral_base`, which subtracts the
frozen prior and `a * formula_llr_fix3`, as production does. The hook raises an error if the standard-deviation ratio
differs from 1 by more than `1e-6`, and no run raised it. [`check_std_lock.py`](check_std_lock.py) measured it on the
baseline, the A1 route and one single-view cache: the largest |ratio − 1| over 36 calls is `0.0` at 12 decimals
([`std_lock_check.json`](std_lock_check.json)). The first MA-0A reading copied a bug from the T33/T34 cube
hooks: they subtract a `formula_llr` column that the cube does not have, so the formula term stayed inside the locked
spread. That reading is kept only as a labelled historical comparison in
[`historical_t33_spbase/cube_readings.json`](historical_t33_spbase/cube_readings.json) (`MA0A_SPBASE=t33`). The two
locks give the same verdict on every arm. On Enveda natural products and TIMS Bench plant standards they give the
same A2 and A3 differences; on Public natural products they differ in the fourth decimal (for example
`b_formate_equal`: `+0.00122` under the old lock, `+0.00140` under `fix3`).

**Baseline against the Wave 14 receipt.** The baseline does not reproduce
`../w14_t33_fast_bundle/judge_dev04_t07_t08_020_350_t27.json` on every field. Enveda natural products (`0.8620`) and
TIMS Bench plant standards (`0.9118`) are equal to 4 decimals in every mode. Public natural products (noref) is
`0.6870` under the old lock, as in the receipt, and `0.6868` under `fix3`. Other fields differ slightly:

| Field | MA-0A, `fix3` lock | MA-0A, old lock (historical) | Wave 14 receipt |
| --- | ---: | ---: | ---: |
| GNPS timsTOF stress, noref | 0.627423 | 0.627244 | 0.6280 |
| all dev04, noref | 0.655420 | 0.655342 | 0.6559 |
| `dev_pubchem_only`, twins | 0.768802 | 0.768676 | 0.7714 |
| all dev04, nolib | 0.682783 | 0.682704 | 0.6830 |

There are two causes. First, MA-0A reads only folds 0 to 4 (3,370 molecules); the Wave 14 receipt scored the whole
cube file (3,402 molecules). Track 1C batch networking forms its batches from the molecules it is given, so a few
non-anchor molecules change rank. Second, the `fix3` lock is not the old lock. All MA-0A differences are paired inside
one context, so neither cause affects a verdict. The full table is `baseline_vs_wave14_receipt` in
[`ma0a_report.json`](ma0a_report.json).

**Board simulator.** [`run_boardsim.py`](run_boardsim.py) uses `boardsim_ac` on `dev_2_3`: the manifest from
`build_timstof_np_expanded_manifest()`, filtered at once to `dev_2_3`, sampled into 20 boards of 400 molecules. Its
stack is **reduced**: stages 1 to 4 with the same T07, T08 and T27 settings, then stage 5 Reach with the shipped
tiered specialist and parent-shift specialist. T15 v3 and the T35 allocator are not refit, because their out-of-fold
fit needs the dev04 Reach loader. Every variant shares the same Reach path, so the paired difference isolates the
in-database change. The board's own T08 blend locks pure spectral `sp_all`. The baseline expected-board MRR of this
reduced stack is `0.482989` (`m6_sub1_calibrated`); it is not the full `w14_full` board number. Bootstraps resample
congener clusters 10,000 times. The simulator recomputes shortlists under congener exclusion and can admit rows that
are not on the cube shortlist; for those rows every variant cache equals flat pooling, so variant differences come only
from cube-shortlist rows.

**Statistics.** Paired differences are per molecule, from unrounded per-molecule reciprocal ranks, with 10,000
molecule-bootstrap resamples (seed `20261206`). The dev04 paired numbers come from [`ma0a_eval.py`](ma0a_eval.py). The
`judge_*_dev04.json` files are the official `judge.py cube --tier dev04 --out-json` receipts the brief asks for. They
run with the same fold 0 to 4 reads, round to 4 decimals and agree with `ma0a_eval.py`.

**Per-view scores.** [`score_per_view.py`](score_per_view.py) scored the shipped checkpoint
`build/w13c1_subformula_v2/w13c1_subformula_v2_last.pt` (SHA-256 `9d0b1839…`) with the T07 flags
(`per_candidate_formula`, `infer_missing_adduct`). It kept per-view `h2_v` and `h1_v` for every shortlisted candidate,
plus each view's adduct, collision energy, peak counts and unassigned TIC share. The run covered 3,358 molecules,
334,208 shortlist rows, 12,684 spectra and 1,262,138 (candidate, view) scores, in 910 s on 6 workers.

The flat mean over views reproduces the T07 cache: max |Δh2| `2.2e-5`, max |Δh1| `2.3e-4`, from float32 storage. In
the full stack it gives exactly the same ranks as the T07 cache on every dev04 molecule in all three modes (compared
with NaN equal to NaN), and 0 changed observations on the board. Standalone MRR@25 also reproduces T07, using the T32
definition (shortlist only, `0.75 z_h2 + 0.25 z_h1`):

| Dataset | n | Standalone MRR@25 (flat pooling) | T07 reference |
| --- | ---: | ---: | ---: |
| Enveda natural products (`enveda_0_4`) | 168 | 0.460640 | 0.46064 |
| TIMS Bench plant standards (`timsbench`) | 17 | 0.313288 | — |
| Public natural products (`public_np_0_4`) | 844 | 0.354946 | 0.35495 |
| GNPS timsTOF stress (`gnps_0_4`) | 2,341 | 0.347150 | 0.34715 |

The view buckets use the answer formula's effective adducts. A molecule is `dual_pol` if its views cover both
polarities, else `multi_add` if they cover two or more adducts, else `multi_ce` if it has two or more views, else
`single`. Standalone MRR@25 by bucket:

| Dataset | `dual_pol` | `multi_add` | `multi_ce` | `single` |
| --- | --- | --- | --- | --- |
| Enveda natural products | 0.5194 (n=85) | 0.3344 (n=18) | 0.4387 (n=42) | 0.3823 (n=23) |
| Public natural products | 0.3756 (n=487) | 0.3612 (n=74) | 0.3046 (n=128) | 0.3307 (n=154) |
| GNPS timsTOF stress | — (n=0) | 0.4593 (n=411) | 0.3829 (n=747) | 0.2883 (n=1,172) |

The full values, including TIMS Bench plant standards, are in [`standalone_variants.json`](standalone_variants.json).

## A1: no-GLACIER routing (`#102`), a re-test of `#107` / T11

**`#107` already tested this route.** T11's "focused `#73`" arm
(`pipeline/results/w14_t11_regime_nak_slot/README.md`) gave W13-C1 its own weight on the same 38 dev04 molecules.
These are the molecules with `has_glacier == False` on every shortlisted row. T11's nested out-of-fold result was
`-0.00547 [-0.02135, +0.00510]`. MA-0A differs from T11 in these ways only:

| | T11 focused arm (`#107`) | MA-0A A1 |
| --- | --- | --- |
| W13-C1 scores | pre-T07 `w13c1_v2_dev04_scores.parquet` | T07 `w13c1_v2_dev04_scores_t07.parquet` |
| Baseline | `wave_d_s4_t1a_v2_t1c`, uniform `w=0.015` | `w14_full` cube form (T08 `0.02`/`0.35` + T27) |
| Weight grid | `{0.10, 0.20, 0.30, 0.40, 0.50}` (+ `h1_frac` sweep) | `{T08, 0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00}`, `h1_frac` fixed at `0.25` |
| Selection | 5-fold nested out-of-fold | 5-fold nested out-of-fold; one reading per lock; ties keep T08 |

The grid was declared in [`run_cube_eval.py`](run_cube_eval.py) before any A1 reading. There was no pass over
`h1_frac`. The grid and its first readings landed in the same commit, so git alone cannot show the order. The board
simulator ran only the weights that the selection chose (`--a1-weights from-cube`), so the board was not searched.

**Molecules.** There are 38: 22 GNPS timsTOF stress and 16 Public natural products. None are Enveda natural
products or TIMS Bench plant standards. By adduct: `[M+Na]+` 35, `[M+K]+` 2, and `[M+Na]+,[M-H]-` 1. By regime:
`pos_na_k` 37 and `neg_mh` 1. By fold: 4, 10, 11, 7 and 6 (folds 0 to 4). **T08 already sends 21 of the 38 to
`w_pub = 0.35`**, because their base top-1 is PubChem-only. The other 17 take `w_base = 0.02`. Every molecule with
GLACIER scores is untouched at every grid point (`has_glacier_untouched: true`).

**Choice and result (`fix3` lock).** The weights chosen per outer fold were `{0: 1.00, 1: 0.35, 2: 1.00, 3: 0.00,
4: 1.00}`. Under the old lock they were `{0: 0.02, 1: 0.35, 2: 1.00, 3: 0.00, 4: 0.02}`. The choice is unstable and
gives no sign of a shared optimum. Results against `w14_full`, noref (twins and nolib are identical on these
molecules):

| Slice | n | Paired diff (unrounded) | 95% CI | Better / worse |
| --- | ---: | ---: | --- | --- |
| no-GLACIER molecules | 38 | **-0.015033898849688324** | [-0.047858, +0.005768] | 5 / 5 |
| Enveda natural products | 168 | 0.0 (by construction) | [0, 0] | 0 / 0 |
| TIMS Bench plant standards | 17 | 0.0 (by construction) | [0, 0] | 0 / 0 |
| Public natural products | 844 | +0.00012278729695791305 | [-0.000051, +0.000402] | 2 / 1 |
| GNPS timsTOF stress | 2,341 | -0.0002883044147461063 | [-0.000814, +0.000024] | 3 / 4 |
| `dev_pubchem_only` | 501 | 0.0 | [0, 0] | 0 / 0 |
| all dev04 | 3,370 | -0.00016952170809737574 | [-0.000544, +0.000067] | 5 / 5 |

Enveda natural products and TIMS Bench plant standards have no no-GLACIER molecules, so their exact zero is not
evidence for the route. The historical old-lock reading was `-0.016801 [-0.047599, +0.001297]` (3 / 5).

On the board simulator (`dev_2_3`), with 10 no-GLACIER molecules seen 81 times across the boards,
the change in expected-board MRR (`m6_sub1_calibrated`) at each chosen weight is:

| Weight | Change | 95% CI | Place-1 lost / gained |
| --- | ---: | --- | --- |
| `0.00` | -0.000036 | [-0.000118, +0.000000] | 0 / 0 |
| `0.35` | -0.000000 | [-0.000254, +0.000208] | 0 / 0 |
| `1.00` | +0.000210 | [-0.000208, +0.000832] | 0 / 5 |

The shipping rule needed a 95% CI above 0 on the 38 molecules. The point estimate is negative and the interval
includes 0, so A1 is **DROP** and extends `#107`.

## A2: full-stack conversion of pooling changes (the kill-test)

Each variant is a complete score cache in the T07 schema (made by [`build_variants.py`](build_variants.py)) and is
fed through the same `w14_full` stack. The comparison is against flat pooling rebuilt from the same per-view scores,
which ranks exactly like the T07 cache. The variants:

- `b_formate_equal`: adduct-weighted mean, using `ADDUCT_WEIGHTS_FORMATE_EQUAL` on the effective adduct.
- `c_rel_h1`: head 1 weighted by `1 - unassigned_tic_v`; head 2 stays flat.
- `c_rel_both`: both heads weighted by `1 - unassigned_tic_v`.
- `d_oracle`: uses the answer labels. For each molecule it takes flat pooling or one single view, whichever has the
  best **standalone** reciprocal rank. It is not an upper bound through the stack: a view that is best standalone is
  not always best after the stack (it makes 3 Public natural products molecules worse).
- `d_oracle_single`: uses the answer labels; the single view with the best standalone rank.
- `d_maxv`: label-free; the candidate-wise maximum over views.
- **`d_oracle_stack`**: uses the answer labels. One cache per single view (`view_00` to `view_15`; a molecule with
  fewer views keeps flat pooling in the missing ones) is run through the whole stack. For each molecule it takes the
  best **final** reciprocal rank over flat pooling and the 16 single-view runs. On the cube this is valid because the
  W13-C1 blend runs after Track 1C, so one molecule's cache does not change another molecule's rank. On the board it is
  taken per board observation. **This is the oracle the kill rule uses.**

Full stack, noref, against flat pooling (`fix3` lock):

| Variant | Standalone, Enveda | Enveda natural products | Public natural products | all dev04 | Board `m6_sub1_calibrated` |
| --- | --- | --- | --- | --- | --- |
| `b_formate_equal` | +0.01125 [-0.00761, +0.03144] | +0.00029761904761904754 [0, +0.00089] | +0.00140 [+0.00019, +0.00335] | +0.00047 [+0.00005, +0.00104] | +0.000167 [-0.000001, +0.000656] |
| `c_rel_h1` | +0.00342 [0, +0.00967] | 0.0 [0, 0] | 0.0 [0, 0] | 0.0 | 0.000000 (0 changed) |
| `c_rel_both` | +0.01158 [+0.00225, +0.02428] | 0.0 [0, 0] | +0.00122 [+0.00003, +0.00316] | +0.00013 [-0.00034, +0.00067] | -0.000005 [-0.000044, +0.000026] |
| `d_oracle` | +0.10520 [+0.07378, +0.13926] | +0.0007936507936507934 [0, +0.00238] | +0.00636 [+0.00330, +0.01003] | +0.00213 [+0.00113, +0.00324] | +0.000366 [-0.000016, +0.000964] |
| `d_oracle_single` | +0.09407 [+0.05947, +0.13049] | +0.0007611832611832609 [-0.00010, +0.00238] | +0.00664 [+0.00307, +0.01068] | +0.00243 [+0.00133, +0.00365] | +0.000233 [-0.000290, +0.000804] |
| `d_maxv` | -0.07690 [-0.11867, -0.03525] | +0.000012883941455370004 [0, +0.00004] | +0.00082 [-0.00226, +0.00401] | +0.00013 [-0.00090, +0.00116] | +0.000007 [-0.000210, +0.000216] |
| **`d_oracle_stack`** | — | **+0.0008065347351061634 [0, +0.00241]** | +0.01220 [+0.00805, +0.01693] | +0.00460 [+0.00324, +0.00610] | **+0.000580 [+0.000138, +0.001246]** |

TIMS Bench plant standards change by exactly 0.0 in the full stack for every A2 variant in every mode (0 better,
0 worse), the stack oracle included. On Enveda natural products the stack oracle improves 2 molecules and worsens
none. Among the label-free variants, every nonzero Enveda per-molecule difference comes from one molecule,
`ev-c6ebd07fd87f9eb2`. The stack oracle in twins mode gives Enveda `+0.000794 [0, +0.00238]`; in nolib,
`+0.000807 [0, +0.00241]`. GNPS timsTOF stress and `dev_pubchem_only` values for every mode are in
[`ma0a_report.json`](ma0a_report.json).

**Kill rule.** The rule was pre-declared: `FAIL` if the label-using oracle's upper 95% bound is below `+0.0020` on the
board simulator (`dev_2_3`, `m6_sub1_calibrated`) **and** below `+0.0050` on Enveda natural products (noref). With the
full-stack oracle the bounds are `+0.001246` and `+0.002407`, so **`IN_DB_KILL_TEST = FAIL`**. The
standalone-selected `d_oracle` gives `+0.000964` and `+0.002381` and reaches the same result.

On the board the stack oracle changes 50 observations, gains 7 in-database place-1 answers and loses none. Its largest stratum change is in `Class2B_unannot` (`+0.00288 [+0.00052, +0.00726]`). No single view beats flat pooling on the board by more than `+0.00022` (`view_04`).

**Scope of the bound.** It covers any rule that picks one view, or flat pooling, per molecule. It does not cover a
pooling that mixes views per candidate. The label-free variants above, which do mix views, stay inside it. The board
leg is the reduced stack described above (T15 and T35 not refit).

Selecting views with the answer labels raises standalone Enveda MRR@25 by `+0.105`, but the full stack keeps less than
`1%` of that. The other channels and library promotion already fix almost all of these molecules. The headroom that
does exist is on Public natural products (`+0.0122` for the stack oracle), which is not the board's anchor. This
matches the earlier pattern: label-using oracles convert poorly through the stack (`track3_prepool` gave `+0.0922`
standalone and `-0.0015` on Enveda through the stack; T29 gave `+0.0431` and `-0.0029`).

**The `-0.00527` Public NP drop.** Reliability weighting on head 1 only (`c_rel_h1`) changes no rank in the full
stack. On both heads (`c_rel_both`) Public natural products gain `+0.00122`. Neither reproduces that drop.

**`b_formate_equal`** is label-free and gives a CI-positive `+0.00047` on all dev04 (noref). That is two orders of
magnitude under the board's noise floor; the board change is `+0.000167 [-0.000001, +0.000656]`, and the interval includes 0. It is not proposed for
shipping.

## A3: view depth in production

Views are kept in file order (`up_to_16_spectra.parquet`), as production reads them. "all" is flat pooling.

**Views per molecule** (dev04 folds 0 to 4):

| Dataset | n | Mean V | Max V | n with V>3 | n with V>6 | n with V>9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Enveda natural products | 168 | 4.67 | 13 | 95 | 43 | 19 |
| TIMS Bench plant standards | 17 | 4.29 | 13 | 9 | 3 | 1 |
| Public natural products | 844 | 7.27 | 16 | 505 | 349 | 264 |
| GNPS timsTOF stress | 2,341 | 2.43 | 16 | 437 | 100 | 36 |

**Standalone, against all views:**

| Variant | Enveda natural products | TIMS Bench plant standards | Public natural products |
| --- | --- | --- | --- |
| V≤3 | -0.01595 [-0.03757, +0.00444] | -0.04088 [-0.16167, +0.03200] | -0.01094 [-0.02071, -0.00136] |
| V≤6 | -0.00157 [-0.00945, +0.00493] | 0.0 | -0.00741 [-0.01312, -0.00192] |
| V≤9 | -0.00563 [-0.01485, +0.00062] | -0.00490 [-0.01471, 0] | -0.00556 [-0.01132, +0.00006] |

**Full stack, noref, against V≤3 (`fix3` lock):**

| Variant | Enveda natural products | TIMS Bench plant standards | Public natural products |
| --- | --- | --- | --- |
| V≤6 | 0.0 | 0.0 | +0.0008057741450351047 [-0.00026, +0.00235] |
| V≤9 | 0.0 | 0.0 | +0.0008026561605003078 [-0.00023, +0.00233] |
| all | 0.0 | 0.0 | +0.0014565290122404582 [-0.00005, +0.00341] |

Twins mode shows the same pattern, with all vs V≤3 on Public natural products at `+0.00147 [+0.00007, +0.00335]`.

**Board simulator** (`m6_sub1_calibrated`, against all views): V≤3 gives `-0.000026 [-0.000121, +0.000004]` (10 changed observations), V≤6 gives `-0.000001` (1 changed), and V≤9 gives `0.000000` (0 changed).

**CPU time** ([`time_view_depth.py`](time_view_depth.py)) was measured on 40 Enveda, TIMS Bench and Public natural
products molecules with V>9 (269 molecule-formula pairs), with 1 torch thread and graph encoding included. Each depth
ran twice, in order 3, 6, 9, all, all, 9, 6, 3. The machine was shared with other jobs, and the two V≤3 runs differ
by 1.8x (68.7 s and 39.0 s), so the timings are approximate:

| Views | Run seconds | Median seconds | Ratio of medians to V≤3 |
| --- | --- | ---: | ---: |
| V≤3 | 68.7, 39.0 | 53.9 | 1.00 |
| V≤6 | 54.0, 54.9 | 54.4 | 1.01 |
| V≤9 | 77.5, 71.1 | 74.3 | 1.38 |
| all | 110.6, 104.8 | 107.7 | 2.00 |

Across runs, all views cost between 1.5x and 2.8x the CPU time of V≤3 on these deepest molecules (`1.6x` to `2.7x` when
each "all" run is paired with the V≤3 run of the same pass).

**Reading.** Using all views costs about 2x CPU (1.5x to 2.8x), and only on the deepest molecules. W13-C1 scoring on
CPU is minutes for the whole dev04 set, so production should keep all views. Truncation does not help, and the extra
views add a small, uncertain gain on Public natural products only.

## Locks

[`read_guard.py`](read_guard.py) runs in every MA-0A evaluation process: the cube readings, the judge receipts, the
board simulator and the variance-lock check. It replaces
`pyarrow.parquet.read_table` and `pandas.read_parquet` for the whole process. For each source whose schema has a
molecule key (`molecule_id`, or `case_id` in the evaluation catalog tables), it adds the cube's fold 0 to 4 molecule
ids (and `fold in 0..4` when a `fold` column exists) to the read's own `filters`. It does not depend on the file's
directory, so the spectra under `build/evaluation_runs/` are covered too. It handles file handles too: pandas opens a local file itself and passes a handle to pyarrow,
so the guard reads the schema from the handle and rewinds it. Each read is logged, and the lock booleans below come
from those logs. The log records a `pathlib.Path` source by its file name only (for example `molecules.parquet`), so
the trace does not show every read's directory; the filter does not depend on it.

- **Cube readings** ([`run_cube_eval.py`](run_cube_eval.py), trace [`cube_read_trace.json`](cube_read_trace.json)):
  393 reads, 391 keyed by molecule, all filtered; 3,370 allowed molecules.
- **Official judge receipts** (`judge_*_dev04.json`, run through [`judge_dev_only.py`](judge_dev_only.py)): the wrapper
  also replaces `dev04_cube.load_cube` with a loader that pushes the fold predicate into the molecules read and the
  dev molecule ids into the base and every channel read. Each `.guard.json` lists every read of the judge process:
  the cube (3,370 molecules, 392,505 base rows, folds 0 to 4), the frozen baseline table, the evaluation
  `population.parquet` tables (keyed by `case_id`, which equals the cube molecule id), the query
  spectra under `build/evaluation_runs/` and the W13-C1 cache. All keyed reads are filtered. The only unfiltered
  reads are the two library tables `candidate_index_flags.parquet` and `extlib_gapfill_0iso.parquet`, which have no
  molecule column.
- **Board simulator** ([`board_guard.py`](board_guard.py)): the same process-wide guard, plus the dev_2_3 manifest
  molecule ids (and datasets) pushed into every read the board module makes (the W13-C1 cache, the Reach stage-2
  scores and pools, and the query spectra), plus the guarded cube loader. The trace is under `read_guard` in each
  board output (`boardsim_dev_2_3_a2a3.json`, `boardsim_dev_2_3_a1.json`, and the two single-view runs
  `boardsim_dev_2_3_views_a.json` and `boardsim_dev_2_3_views_b.json`): every keyed read filtered (`all_molecule_reads_guarded: true`) in all four board processes (40 logged reads in the A2/A3 run, 33 in the A1 run; 1,930 `dev_2_3` molecules). The unfiltered reads are three library lookup tables with no molecule column: `candidate_index_flags.parquet`, `extlib_gapfill_0iso.parquet` and `parent_smiles_map.parquet`.
- **Manifest.** The board's manifest comes from `build_timstof_np_expanded_manifest()` followed at once by
  `filter_manifest_by_split(..., "dev_2_3")`, before the guard is installed. This is the pattern the coordinator
  sanctioned in board post `#14`, because the congener split is computed from the whole manifest. No `sealed_1_3`
  row is scored, printed or inspected.

- **Preparation scripts without a trace.** [`score_per_view.py`](score_per_view.py),
  [`build_variants.py`](build_variants.py) and [`time_view_depth.py`](time_view_depth.py) do not install
  `read_guard.py`. Each filters inside its own reads with explicit predicates (fold 0 to 4 molecule ids), and its lock
  fields are written by the script, not measured. A review found no unfiltered keyed read in them.
- **Wording of output fields.** `sealed_1_3_read: false` in the board outputs means that no `sealed_1_3` row is scored;
  the manifest rows are loaded and dropped at once, as described above. `cube_readings.json` does not name its
  spectral base; every run in it used `fix3` (`run_cube_eval.py` sets `MA0A_SPBASE=fix3` in every variant, and
  `std_lock_check.json` records it).

No CASMI path was opened, listed or read.

**Earlier outputs that read beyond folds 0 to 4 were deleted and regenerated.** The first judge receipts read the
whole cube file. The second set filtered the cube but read the frozen baseline table and the evaluation answers
without a predicate. A third set, and a first guarded cube and board pass, filtered every `molecule_id` read but read
the `population.parquet` tables (keyed by `case_id`, read by Track 1C and the judge) whole. The first board runs read
the cube, the W13-C1 cache, Reach files and spectra, and filtered afterwards. In each case non-dev molecules were loaded but kept out of every metric. Every number in this record comes
from the guarded runs.

## Files

- Scoring, variants and readings:
  - [`score_per_view.py`](score_per_view.py) and [`per_view_scoring_run.json`](per_view_scoring_run.json);
  - [`build_variants.py`](build_variants.py) and [`standalone_variants.json`](standalone_variants.json);
  - [`cube_hook.py`](cube_hook.py), [`ma0a_eval.py`](ma0a_eval.py), [`run_cube_eval.py`](run_cube_eval.py),
    [`cube_readings.json`](cube_readings.json) and [`cube_read_trace.json`](cube_read_trace.json);
  - [`run_boardsim.py`](run_boardsim.py), [`boardsim_dev_2_3_a2a3.json`](boardsim_dev_2_3_a2a3.json),
    [`boardsim_dev_2_3_a1.json`](boardsim_dev_2_3_a1.json), the single-view runs
    [`boardsim_dev_2_3_views_a.json`](boardsim_dev_2_3_views_a.json) and
    [`boardsim_dev_2_3_views_b.json`](boardsim_dev_2_3_views_b.json), and [`board_oracle.py`](board_oracle.py) with
    [`boardsim_dev_2_3_oracle.json`](boardsim_dev_2_3_oracle.json);
  - [`time_view_depth.py`](time_view_depth.py) and [`view_depth_timing.json`](view_depth_timing.json);
  - [`check_std_lock.py`](check_std_lock.py) and [`std_lock_check.json`](std_lock_check.json).
- Read guards: [`read_guard.py`](read_guard.py), [`judge_dev_only.py`](judge_dev_only.py),
  [`board_guard.py`](board_guard.py).
- Combined report: [`make_report.py`](make_report.py) produces [`ma0a_report.json`](ma0a_report.json).
- Official judge receipts: `judge_<variant>_dev04.json`, each with a `.guard.json` read trace.
- Historical, old variance lock: [`historical_t33_spbase/cube_readings.json`](historical_t33_spbase/cube_readings.json).
- Large intermediate files are outside git, in `build/w15_ma0a_killtest/`: `per_view_scores.parquet`,
  `per_view_meta.parquet`, `variants/*.parquet` (the A2/A3 variants and `view_00` to `view_15`), `cube_per_mol.parquet`
  and `board_obs/*.json`.

## Graveyard line

The branch appends one line to `pipeline/docs/graveyard.jsonl`, id `w15-ma0a-noglacier-route-06dec`. It extends
`#107` and is not a new idea. Its `rule` also records the A2 kill-test result and its scope, so that future
in-database W13-C1 pooling work starts from this bound.
