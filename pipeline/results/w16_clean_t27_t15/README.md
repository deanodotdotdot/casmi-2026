# Wave 16 Experiment 3: clean stacking audit of T27, T15 and T35 on `w15_ma1a_cv2_0492` (0 CU)

**Question.** Which of the three Track 1/2 add-ons (T27 external-library gap fill, T15 multi-condition specialist
Arm A and Arm B, and T35 Bayes rank-1 placer) still helps when stacked on the clean merged profile
`w15_ma1a_cv2_0492`? Here "clean" means `flare_v1` dropped, `#59v2` and `#22` on, and no T08. The audit also checks
whether the T07 missing-adduct path ever fires on real inputs.

**Answer, in short.**
- **T27 adds nothing on the board-forecast datasets.** Its paired difference is exactly 0.000000 (unrounded) on
  Enveda natural products, TIMS Bench plant standards, Public natural products and PubChem-only answers. Its only gain
  is on GNPS timsTOF stress: dev_0_4 +0.000593 [+0.00015, +0.00119], 4 wins, 0 losses on the dev04 cube (the separate
  `judge.py lao` harness, which has no batch networking, reads Cond A +0.000744, 5 wins). On `boardsim_ac dev_2_3` it reads
  m6_sub1 +0.00017 [0.0, +0.0006] (3 Class 2B molecules gained, 0 lost). `judge.py lao` says `INCONCLUSIVE`.
- **T15 Arm A (refit out-of-fold, no `p_shipped`) is the only clean, harmless gain.** `judge.py lao` says `KEEP` in
  both modes. On Enveda it gains in the condition where the answer is absent from the database (Cond B), and its
  rank-1 change there is 0 lost / 0 gained. It is never below the base on Enveda or TIMS Bench. Its expected board
  move (+0.011) is under the 0.03 noise floor.
- **T15 Arm B is a dead end** (`DROP` in both modes: Place-1 harm on Enveda and on annotated NP answers).
- **T35 gives the largest simulated board gain**, but it lowers Enveda in the condition where the answer is in the
  database (Cond A). With rank 1 unlocked (`rk15`) it also loses rank-1 answers and the judge says `DROP` in noref.
  The rank-1-locked variant (`lockr1`) is `KEEP` with 0 rank-1 losses. It still lowers Enveda Cond A by -0.0010
  (noref and twins) and TIMS Bench Cond A by -0.0176 (noref; one molecule moved below rank 1), so it fails the
  "never lower either set" rule at Cond A.
- **T07 spectra parity: 0 affected rows.** No public test row and no dev04 row has a missing or unrecognised adduct.

All numbers are paired differences per molecule against the same clean base, on dev folds 0 to 4 or
`boardsim_ac dev_2_3` only. No CASMI file and no `external_check` molecule was read. **`sealed_1_3` scope:** `boardsim_ac`
evaluated split `dev_2_3` only, but the dev04 evaluation scored every fold 0-4 molecule, including molecules in the
420 `sealed_1_3` clusters (those clusters were excluded from T15 training only). See "Review corrections".
**Disclosure:** one `find /` command is described under "Rule incident".

## How the clean base was rebuilt offline

Neither harness can run the clean profile directly, so both rebuild it from the w15 study's saved scores
(`mass-spec-w15-ma1a-combiner-v2/build/w15_ma1a_combiner_v2/oof_neural_scores.parquet` and
`combiner_v2_arms_configs.json`, arm `sweep_4ch_w30_h0`):

1. The shortlist neural spectral score is replaced by `sp_sweep_4ch_w30_h0` (the combiner_v2 swap: flare_v1 dropped,
   MA-1A pure h2 at 30%). Prior, formula and fragment/loss/analogue terms are unchanged.
2. `flare_v1` is blanked, so the production `flare_v1 -> flare_v2` fallbacks in the Track 2 specialists engage.
3. Track 2 generated candidates are re-scored with the same per-fold config, anchored on the molecule's shortlist
   mean (copy of `w15_ma1a_combiner_v2/eval_boardsim_dev23.py`).
4. The `w13c1_h2` / `w13c1_h1_bce` features that T15 Arm A and T35 read are the **MA-1A** raw head scores
   (`mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/ma1a_dev_scores.parquet`). In production the clean
   profile's `subformula_ranker_file` is the MA-1A checkpoint, and `fusion.py:828` fills these features from it.

Parity checks: on dev04 the swap matched 334,208 of 334,208 shortlist rows with 0.0 error against the stored shipped
score. On `boardsim_ac` it matched 1,585,290 of 1,588,818. The other 0.2% are rows that enter a recomputed shortlist
and keep the shipped score, as in the w15 harness. The rebuilt base reproduces the w15 record:
- dev04 noref: Enveda +0.003479, TIMS Bench -0.029412, np_0_4 +0.002845, PubChem-only +0.022445, dev_0_4 +0.006695.
- `boardsim_ac dev_2_3`: m6_sub1 +0.004692 [+0.0007, +0.0093] (record: +0.0047), overall +0.004912, C1 +0.0071,
  C2A +0.0021, C2B +0.0152, C3A -0.0002, C3B +0.0004.

`#59v2` and `#22` are on in the profile, but neither offline harness models them (`boardsim_ac` lists them as
unsupported knobs). Every arm and the base share that omission.

## Task 1: T27 on the clean base

T27 is `extlib_gapfill_0iso.parquet`, cutoff >= 0.82, min_matched >= 4. It fires only on molecules with no primary
library promotion, in production order: primary library, then T27, then batch networking, then ordering.

**dev04 cube** (`eval_t27_dev04.py` -> `t27_dev04.json`, 3,370 molecules, paired 10,000-rep bootstrap):

| Comparison | Mode | Enveda | TIMS Bench | public_np | np_0_4 | PubChem-only | GNPS | dev_0_4 |
|---|---|---|---|---|---|---|---|---|
| clean + T27 vs clean | noref | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000854 [+0.0002, +0.0017] | +0.000593 [+0.00015, +0.00119], +4/-0 |
| clean + T27 vs clean | twins | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000854 | +0.000593, +4/-0 |
| clean + T27 vs clean | nolib | 0 (T27 does not fire) | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.492 + T27 vs 0.492 | noref | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000641 | +0.000445 [0.0, +0.0010], +3/-0 |

T27 promotes 109 candidates per run. It touches 2 Enveda and 6 Public NP molecules in noref, but each of their
answers was already at rank 1, so no rank changes. Official receipts: `judge_cube_dev04_w30_t270.json` and
`judge_cube_dev04_w30_t271.json`. Both compare cumulatively against bare `wave_d_s4_t1a`, and their Enveda + TIMS
Bench readings are identical (NP04 noref +0.0186 both), which confirms the zero increment.

This is much smaller than T27's own record (+0.0049). The production gate (fire only when the molecule has no primary
promotion) and the clean base's stronger shortlist leave very few molecules for T27. That cause is likely but was not
tested directly.

**`boardsim_ac dev_2_3`** (`eval_t15_t35_clean.py`; T27's library matches only 3 of its molecules):

| Arm vs its base | m6_sub1_calibrated | m6_joint | overall | C1 | C2A | C2B | C3A | C3B | rank-1 lost / gained (in-DB) |
|---|---|---|---|---|---|---|---|---|---|
| T27 on clean | +0.000165 [0.0, +0.00064] | +0.000143 | +0.000250 [0.0, +0.0010] | 0 | 0 | +0.00125 | 0 | 0 | 0 / 3 |
| T27 on clean 0.492 | +0.000165 [0.0, +0.00064] | +0.000143 | +0.000250 | 0 | 0 | +0.00125 | 0 | 0 | 0 / 3 |

T27 is >= 0 unrounded on Enveda and TIMS Bench everywhere, but it has no positive interval on any board-forecast set.

## Task 2: T15 and T35 refit on the clean base

**Fit.**
- The T15 v3 models were retrained 5-fold, cluster-disjoint and out-of-fold. They used 12,619 non-sealed
  5-condition episodes rebuilt from the clean universe (`sealed_1_3` clusters excluded from T15 training; the dev04
  evaluation still scored their molecules, see "Review corrections").
- T35 allocators were refit 5-fold out-of-fold on clean `boardsim_ac dev_2_3` records, using T15 Arm A probabilities
  and **zero `p_shipped`**. Out-of-fold head AUROCs: known 0.936, novel 0.846, vouched 0.925.
  **T35 is not strictly nested:** the allocator's outer fold `f` reads T15 predictions from the one shared set of
  5-fold T15 models, and the T15 model for fold `g != f` was trained on fold `f`'s labels. So fold `f` labels reach
  T35 training through the T15 features, and the T35 numbers are unsuitable for selection. T15 Arm A pure itself is
  clean 5-fold out-of-fold.
- `T15_armA_blend50_as_shipped` mixes in the shipped in-sample specialist (`p_shipped`). It is reported for reference
  only and is not a clean arm.

**`boardsim_ac dev_2_3`** (each arm vs the clean base; 1,175 molecules, 4,960 in-database rows):

| Arm | m6_sub1_calibrated | m6_joint | overall | C1 | C2A | C2B | C3A | C3B | rank-1 lost / gained |
|---|---|---|---|---|---|---|---|---|---|
| T15 Arm A pure | +0.001139 [-0.0005, +0.0065] | +0.001137 | +0.001194 [-0.0006, +0.0046] | +0.00004 | +0.00008 | +0.00015 | +0.00108 | +0.00593 | 0 / 0 |
| T15 Arm A blend50 (in-sample) | +0.001904 [+0.0004, +0.0071] | +0.001908 | +0.001958 | +0.00004 | -0.00011 | -0.00025 | +0.00392 | +0.00748 | 0 / 0 |
| T15 Arm B pure | -0.000633 [-0.0041, +0.0062] | -0.000615 | -0.001222 | -0.00167 | -0.01119 | -0.00600 | +0.00536 | +0.01028 | **60 / 0** |
| T35 rk15 | +0.005716 [+0.0026, +0.0142] | +0.005609 | +0.006172 [+0.0031, +0.0097] | -0.00084 | -0.00424 | +0.00418 | +0.01766 | +0.01584 | **13 / 0** |
| T35 lockr1 | +0.005741 [+0.0027, +0.0141] | +0.005551 | +0.006493 [+0.0039, +0.0099] | -0.00084 | -0.00424 | +0.00890 | +0.01576 | +0.01459 | 0 / 0 |
| T27 + T15 Arm A pure | +0.001304 [-0.0003, +0.0070] | +0.001280 | +0.001444 | +0.00004 | +0.00008 | +0.00140 | +0.00108 | +0.00593 | 0 / 3 |

**dev04, noref** (exact unrounded paired differences vs the clean base; Cond A = answer in the database, Cond B =
answer removed, Joint = 0.635 A + 0.365 B; full intervals in `t15_t35_t27_clean_report.json`):

| Arm | judge lao | Enveda A / B / Joint | TIMS Bench A / B / Joint | np_0_4 A / Joint | PubChem-only A / Joint |
|---|---|---|---|---|---|
| T27 | INCONCLUSIVE | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 | 0 / 0 |
| T15 Arm A pure | KEEP | +0.000315 / +0.032260 / +0.011975 [+0.0054, +0.0196] | 0 / +0.021429 / +0.007821 [-0.0027, +0.0213] | -0.000173 / +0.009676 | +0.000156 / +0.004371 |
| T15 Arm A blend50 (in-sample) | KEEP | +0.000298 / +0.051174 / +0.018867 | 0 / +0.027241 / +0.009943 | -0.000658 / +0.014621 | -0.000668 / +0.004875 |
| T15 Arm B pure | DROP | **-0.009747** / +0.124967 / +0.039423 | 0 / +0.050840 / +0.018557 | **-0.007180** / +0.027615 | -0.002806 / +0.009475 |
| T35 rk15 | DROP | **-0.001008** / +0.112603 / +0.040460 | **-0.017647** / +0.173644 / +0.052174 | **-0.005314** / +0.031197 | -0.002136 / +0.018715 |
| T35 lockr1 | KEEP | **-0.001008** / +0.040678 / +0.014208 | **-0.017647** / +0.114820 / +0.030704 | **-0.004342** / +0.012180 | -0.001637 / +0.013871 |
| T27 + T15 Arm A pure | KEEP | same as T15 Arm A pure | same | -0.000173 / +0.009676 | +0.000156 / +0.004371 |

**dev04, twins:** the same picture.
- T15 Arm A pure: `KEEP`. Enveda A 0 / B +0.032260 / Joint +0.011775. TIMS Bench A 0 / Joint +0.007821.
- T15 Arm B: `DROP` (np_annotated Place-1 harm).
- T35 rk15: `KEEP`. Enveda A -0.001323. TIMS Bench A 0.
- T35 lockr1: `KEEP`. Enveda A -0.001323, TIMS Bench A 0, np_0_4 A -0.002569.

Rank-1 flips under Cond A:
- T15 Arm A pure: 1 lost on dev_0_4 (outside Enveda, TIMS Bench and the NP sets) and none on the NP slices.
- T15 Arm B: 25 lost in noref (3 on Enveda).
- T35 rk15: 7 lost.
- T35 lockr1: 0 lost.

**T27 + T15 Arm A combined.** Both arms do no harm individually, and their effects add without interaction. The
combination equals T15 Arm A on every NP slice, plus T27's GNPS-only gain (dev_0_4 Cond A +0.000755, 5 rank-1
gains). On the board it reads m6_sub1 +0.0013.

**Board forecast.** The judge's expected in-database board move, from Enveda + TIMS Bench, is:
- T15 Arm A pure: +0.011.
- T35 lockr1: +0.016.
- T27: 0.000.
All are below the 0.03 noise floor, so this audit cannot forecast a board move for any arm.

## Task 3: T07 spectra parity (`diag_t07_spectra_parity.py` -> `diag_t07_spectra_parity.json`)

`stage.py:128-131` normalises each adduct and drops any row whose adduct is not in `ADDUCTS`.
`scorer.py` `infer_missing_adduct` fires only when the encoded adduct id is UNKNOWN.

| Input | Rows | Molecules | Missing or blank adduct | Dropped by `read_spectra` | Kept but unknown to the model |
|---|---|---|---|---|---|
| Public `test.parquet` | 1,213 | 400 | 0 | 0 | 0 |
| Enveda natural products (dev04) | 423 | 168 | 0 | 0 | 0 |
| TIMS Bench plant standards (dev04) | 44 | 17 | 0 | 0 | 0 |
| Public natural products (dev04) | 2,148 | 844 | 0 | 0 | 0 |
| GNPS timsTOF stress (dev04) | 4,360 | 2,341 | 0 | 0 | 0 |

The T07 path never fires on these inputs, and no public test molecule is affected.

## Verdict and recommendation

The verdict for the audit as a whole is `INCONCLUSIVE`. No arm is ready to merge from this record alone. Per arm:
- **T27:** `INCONCLUSIVE`. It is harmless (exactly 0 on every NP set; GNPS-only gain), but has no board-forecast
  value. Keep it optional and do not spend a submission on it.
- **T15 Arm A pure (out-of-fold, MA-1A features):** the best next candidate to stack. It is `KEEP` in both modes, has
  a positive Enveda Joint interval (Cond B; T35 lockr1 also has one, [+0.0059, +0.0225]), is never below the base on Enveda or TIMS
  Bench, and loses 0 rank-1 answers on the board. Its board interval crosses 0, and its expected move is under the
  noise floor. Shipping it needs out-of-fold-refit T15 weights trained on the clean base and the production specialist
  path, plus a reviewer's PASS.
- **T15 Arm B:** `DROP`. It causes Place-1 harm on clean (graveyard line `w16-clean-t15armb-t35rk15-07dec`).
- **T35 rk15:** `DROP` in noref. It loses 13 rank-1 answers on the board and 7 on dev04.
- **T35 lockr1:** the biggest board gain (m6_sub1 +0.0057, interval above 0), but it lowers Enveda Cond A (-0.0010,
  2 wins / 2 losses noref, 0 / 2 twins) and TIMS Bench Cond A in noref (-0.0176, one molecule), and np_0_4 Cond A
  with an interval below 0. Under the rule "never ship a change that lowers either set" it should not ship as is. A
  variant that does not reorder known in-database candidates at ranks 2 to 3 would be the next test.

## Review corrections (after archive review #71)

The read-only archive review found two reporting errors. Neither changes the `INCONCLUSIVE` verdict. The run was not
repeated.

1. **T35 is not strictly nested out-of-fold.** `eval_t15_t35_clean.py` trains one shared set of five T15 models
   (model `g` trained on every non-sealed fold except `g`). The T35 allocator for outer fold `f` is fit on records of
   folds `g != f`, whose T15 features come from model `g`, which saw fold `f`'s labels. Fold `f` labels therefore
   enter T35 training through the T15 predictions. All T35 numbers here (`rk15`, `lockr1`, head AUROCs) may be
   optimistic and must not be used to select T35. A clean read needs the inner T15 fits to exclude `f` as well.
   T15 Arm A and Arm B themselves are clean 5-fold cluster-disjoint out-of-fold.
2. **`sealed_1_3` scope.** `boardsim_ac` evaluated split `dev_2_3` only. The dev04 evaluation
   (`precompute_dev04`, and the `judge.py lao` receipts built from it) scored every fold 0-4 molecule, including
   molecules whose clusters are among the 420 `sealed_1_3` clusters; those clusters were excluded from T15 training
   only. The earlier claims "never scored" and `sealed_1_3_reads = 0` were wrong. Nothing was fit or tuned on those
   molecules, but their dev04 readings are not a sealed-clean read. The script docstring and the report field
   `sealed_1_3_reads` were corrected after the run.
3. Wording: the T27 dev04 gain is +0.000593 with 4 wins on the cube harness and +0.000744 with 5 wins on the
   `judge.py lao` harness; T35 lockr1 also has a positive Enveda Joint interval.

## Rule incident (disclosure)

While looking for `test.parquet` I ran `find / -name "test.parquet" -path "*mass-spec*"`. A filesystem-wide walk
like this can list directory names under `build/evaluation/casmi*` and `build/casmi_reach_v2_cache/`. I stopped it
after about 2 minutes. `find` only walks directory entries: it opened no file, and no CASMI content entered any
script or result. The walk may still have listed names in those directories. Every script in this directory refuses CASMI datasets and
`external_check` molecules, and `boardsim_ac` reported `casmi_files_read == 0`.

## Files

- `diag_t07_spectra_parity.py`, `diag_t07_spectra_parity.json`: task 3.
- `clean_cube_hook.py`: `judge.py cube --hook` for the clean bases, with an optional T27 overlay
  (`W16_BASE`, `W16_T27`).
- `eval_t27_dev04.py`, `t27_dev04.json`: T27 on the dev04 cube (noref, twins and nolib), with the w15 parity check.
- `judge_cube_dev04_w30_t27{0,1}.json`: official `judge.py cube` receipts.
- `eval_t15_t35_clean.py`, `t15_t35_t27_clean_report.json`: T15, T35 and T27 refit and evaluation on
  `boardsim_ac dev_2_3` and dev04, Cond A, Cond B and Joint per slice.
- `judge_lao_w16_*_dev04.json`: `judge.py lao --verdict-mode incremental` receipts for each arm vs the clean base.

Re-run (about 70 min on 1 CPU process; caches go to `build/w16_clean_t27_t15/`):
`OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_clean_t27_t15/eval_t15_t35_clean.py`.
