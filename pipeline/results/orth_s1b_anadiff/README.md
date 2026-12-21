# F7-AnalogueDiff: measured-analogue differential alignment on S_sel (Stage 1B, 0 CU)

**Verdict: DROP. Recommendation: NO-GO, and no neural escalation.** None of the five feature sets passes the Stage-0
gate after the Holm correction. The best one, Arm B (scoring the measured spectra of each candidate's own structural
relatives), adds +0.0129 nats [+0.0005, +0.0275] per molecule over B_full on NP_eq. That is p = 0.021 before correction
and p_holm = 0.105 after it. Under the cross-set control the interval crosses zero. After spectrum centring (P1), only
+0.005 nats of the gain depends on the query spectrum. The peak-shift-by-edit alignment (Arm A), the heuristic this
probe was built to go beyond, adds nothing: −0.0000 [−0.0029, +0.0026]. It also fails P1.

No rank metric appears in this record. Compute was 0 CU and CPU only. The probe opened 0 locked paths. S_conf, CASMI
and `sealed_1_3` were never touched.

## Hypothesis

`raw_ana`, the shipped analogue term, adds +0.112 nats over the rest of B_full (S0-0 scorecard). But it reduces each
measured analogue to one number per candidate: modified cosine to the query, cubed, times the candidate-to-analogue
Tanimoto. The hypothesis was that the analogue pairs hold more same-formula evidence than that, beyond `raw_ana`, in
three forms:

- **Arm A, spectrum to structure:** which query peaks match an analogue directly and which match it shifted by the
  precursor mass difference. Do the shifted peaks fall on fragments that carry the candidate's structural edit?
- **Arm B, structure to spectrum:** start from each candidate's own top-10 strictly non-self structural relatives in the
  274,785 reference structures. Score their visible measured spectra against the query. Most of these relatives
  (78–86%) are not in `raw_ana`'s top-100 spectral analogues.
- **Arm C:** finer structural aggregations of the same analogues: count-Morgan radius 1–3, the Murcko core and side
  chains, formula-delta consistency, polarity split, and diverse top-K consensus.

## Method

- **Population:** S_sel only, loaded through `orthogonal_scorecard` (`population="sel"`, `exclude_inspected=True`). That
  is 2,052 molecules (105 Enveda natural products, 10 TIMS Bench plant standards, 572 Public natural products, 1,365 GNPS
  timsTOF stress) and 155,856 same-formula rows.
- **Queries and hiding:** `queries/up_to_3_spectra.parquet` with the official `hide_noref` hide file for each dataset.
- **Strict non-self rule:** for every candidate, any reference sharing its key or ik14 is excluded. All SMILES are
  stereo-stripped before fingerprints, graphs and fragments.
- **Scoring:** the features of each arm go through a nested 5-fold out-of-fold conditional logit with weights `>= 0`,
  `l2 = 1e-3`, and 0% prior shrinkage. `ABC_hgb` is a monotone histogram gradient-boosting model, set-weighted, with
  every feature constrained to increase the score. No prior, GLACIER, FLARE, W13-C1 or cube feature enters F7.
- **Scorecard:** ΔNLL_⊥ over the union of the linear and nonlinear B_full and B_spec references, with the native and
  rank-normal forms. Intervals are scaffold-clustered (2,000 bootstraps) and there are 20 knockoffs. P1 recomputes every
  feature on donor spectra from the same dataset (6,750 donor pairs, 1,582 molecules). P2 is the twin swap. P3 checks a
  blind (empty) spectrum, where every feature is exactly 0, and a stereo recompute.
- **Holm family:** the five primary arms A, B, C, ABC and ABC_hgb.

**Cross-set control (the `_xset` arms).** `hide_noref` hides only the answer's own spectra. A rival candidate can
therefore still draw evidence from its own measured spectra, which then appear as its "analogues" or "relatives". The
answer cannot. The `_xset` arms read the same features after removing every candidate of the set as an analogue or
relative, for every candidate. They are controls and sit outside the Holm family.

## Parity with the cube's `raw_ana` (task 1)

My `AnalogueIndex` + `hide_noref` + `up_to_3_spectra` reproduces dev04_cube `raw_ana` exactly on 50 S_sel molecules
(15 Enveda, 5 TIMS Bench, 15 Public NP, 15 GNPS). The maximum absolute difference is 0.0 (2.2e-16 in the log). Two
details matter for this:

- `raw_ana` is the shipped form: `substructure 5, top3, pooled`, with equal centring,
  `log(0.05 + K) − log(0.05 + mean K over the shortlist)`. The plain `max_j s^3 T` form does not reproduce it.
- For TIMS Bench, the plain query file has no adduct labels, so every TIMS Bench spectrum would drop out. The cube's
  spectra stage read `queries/up_to_3_spectra__conditional_adducts.parquet`, and so does this probe. **Caveat:** that
  file's adduct is inferred from the answer's mass within 10 ppm (`adduct_origin=answer_mass_inference`). Inside one
  same-formula set, every candidate has that mass, so the adduct cannot separate candidates. It must not be used to
  choose a formula, an adduct or a precursor window (see `pipeline/evaluation/README.md`).

Search time was 94.7 s for 4,410 spectra with 8 threads (0.17 s per spectrum on one thread). The index build was 10 s.

## Results (task 3)

ΔNLL_⊥ in nats per molecule, with 95% scaffold-clustered intervals. NP_eq gives Enveda and Public NP equal weight.

| Arm | B_full NP_eq native | B_full NP_eq rank-normal | B_spec NP_eq | Enveda (B_full) | Public NP (B_full) | GNPS (B_full) | TIMS Bench (B_full) | knockoff q95 / pass | stage-0 go before Holm |
|---|---|---|---|---|---|---|---|---|---|
| A | −0.0000 [−0.0029, +0.0026] | −0.0020 [−0.0130, +0.0081] | +0.0166 [−0.0048, +0.0380] | +0.0009 [−0.0042, +0.0054] | −0.0010 [−0.0042, +0.0019] | −0.0002 [−0.0017, +0.0015] | +0.0031 [−0.0115, +0.0233] | 0.0005 / no | no |
| B | +0.0129 [+0.0005, +0.0275] | +0.0212 [+0.0015, +0.0438] | +0.0630 [+0.0304, +0.0961] | +0.0160 [−0.0024, +0.0394] | +0.0099 [−0.0039, +0.0228] | +0.0024 [−0.0047, +0.0096] | −0.0049 [−0.0447, +0.0323] | 0.0015 / yes | yes |
| C | +0.0051 [−0.0093, +0.0205] | +0.0040 [−0.0050, +0.0123] | +0.0526 [+0.0171, +0.0850] | −0.0030 [−0.0259, +0.0221] | +0.0131 [−0.0052, +0.0312] | +0.0143 [+0.0045, +0.0235] | −0.0534 [−0.1170, +0.0051] | 0.0012 / yes | no |
| ABC | +0.0125 [−0.0025, +0.0289] | +0.0108 [+0.0015, +0.0200] | +0.0703 [+0.0318, +0.1053] | +0.0098 [−0.0147, +0.0379] | +0.0153 [−0.0016, +0.0329] | +0.0115 [+0.0025, +0.0203] | −0.0206 [−0.0802, +0.0275] | 0.0013 / yes | no |
| ABC_hgb | +0.0092 [−0.0011, +0.0194] | +0.0179 [+0.0030, +0.0333] | +0.0500 [+0.0200, +0.0784] | +0.0137 [−0.0025, +0.0322] | +0.0046 [−0.0052, +0.0143] | +0.0030 [−0.0016, +0.0084] | +0.0102 [−0.0220, +0.0493] | 0.0003 / yes | no |
| B_xset (control) | +0.0119 [−0.0012, +0.0262] | +0.0280 [+0.0072, +0.0510] | +0.0478 [+0.0192, +0.0760] | +0.0178 [+0.0010, +0.0395] | +0.0060 [−0.0103, +0.0210] | +0.0010 [−0.0058, +0.0071] | +0.0215 [−0.0416, +0.1180] | 0.0015 / yes | no |
| C_xset (control) | +0.0058 [−0.0093, +0.0217] | +0.0061 [−0.0053, +0.0168] | +0.0263 [−0.0047, +0.0564] | −0.0028 [−0.0276, +0.0234] | +0.0145 [−0.0033, +0.0318] | +0.0119 [+0.0011, +0.0209] | −0.0430 [−0.1159, +0.0329] | 0.0015 / yes | no |
| ABC_xset (control) | +0.0127 [−0.0025, +0.0302] | +0.0139 [+0.0028, +0.0245] | +0.0435 [+0.0114, +0.0745] | +0.0103 [−0.0142, +0.0381] | +0.0152 [−0.0022, +0.0320] | +0.0086 [−0.0005, +0.0167] | −0.0055 [−0.0891, +0.0935] | 0.0007 / yes | no |

| Arm | standalone % of log K (Enveda / Public NP / GNPS / TIMS) | 1 − R²_nl vs B_full / B_neural | P1: S* over B_full, NP_eq | P2: twin swap, Public NP (77 supported pairs) | P3 blind AUC / stereo max | Holm p (5 arms) |
|---|---|---|---|---|---|---|
| A | 38.8 / 28.0 / 40.8 / 50.5 | 0.586 / 0.757 | +0.0004 [−0.0007, +0.0016] **FAIL** | +3.41 [+2.23, +4.57] PASS | 0.5000 / 0.0 | 0.533 |
| B | 50.1 / 38.2 / 48.5 / 49.8 | 0.616 / 0.762 | +0.0054 [+0.0011, +0.0099] PASS | +5.26 [+4.15, +6.74] PASS | 0.5000 / 0.0 | **0.105** |
| C | 55.7 / 41.2 / 54.2 / 52.7 | 0.139 / 0.630 | +0.0011 [+0.0004, +0.0020] PASS | +6.19 [+4.98, +7.85] PASS | 0.5000 / 0.0 | 0.533 |
| ABC | 58.0 / 43.4 / 56.3 / 55.5 | 0.188 / 0.618 | +0.0035 [+0.0013, +0.0061] PASS | +6.77 [+5.69, +8.28] PASS | 0.5000 / 0.0 | 0.154 |
| ABC_hgb | 44.3 / 33.2 / 47.8 / 42.4 | 0.374 / 0.688 | +0.0025 [+0.0004, +0.0045] PASS | +2.80 [+2.29, +3.45] PASS | 0.5000 / 0.0 | 0.136 |
| B_xset | 50.5 / 36.8 / 47.6 / 45.8 | 0.628 / 0.768 | +0.0044 [+0.0004, +0.0086] PASS | +5.24 [+4.13, +6.43] PASS | 0.5000 / 0.0 | control |

For reference, S0-0 measured `raw_ana` at +0.112 [+0.069, +0.156] over the rest of B_full on NP_eq, and
`glacier_v2_bf` at +0.134.

**How to read these numbers.**

- **Arm A is a clean null.** The decomposition into direct, shifted, query-only and reference-only peaks reproduces the
  shipped modified cosine exactly (unit test). Alignment of shifted peaks with edit-bearing fragments then ranks the
  answer on its own (38.8% of log K on Enveda). It adds no evidence beyond B_full, and its spectrum-centred part is 0
  (P1 FAIL). The localisation signal is the analogue similarity `raw_ana` already holds.
- **Arm B is the only arm near the gate, and it does not hold up.** Before Holm, its fail-closed Stage-0 checks all pass:
  B_full ≥ 0.003 with the lower bound above 0 in both forms, B_spec ≥ 0.008, knockoffs, GNPS no-harm, the TIMS Bench
  drop check and P1/P2/P3. Three facts stop it:
  - Holm over the five arms gives p = 0.105.
  - The spectrum-centred gain S* is +0.0054 [+0.0011, +0.0099]. That is 42% of the native gain. On Enveda over B_spec,
    S* is −0.014 [−0.035, +0.011]. So most of the gain comes from which candidates have well-measured relatives, not
    from what the query spectrum shows.
  - Under the cross-set control, the B_full lower bound crosses zero (+0.0119 [−0.0012, +0.0262]). Over B_spec the gain
    falls from +0.063 to +0.048, so about a quarter of it came from rivals drawing on their own spectra.
- **Why the rank-normal form gives B_xset about twice the native gain.** This is +0.0280 [+0.0072, +0.0510] against
  +0.0119 [−0.0012, +0.0262] native. The cause is a weaker reference, not new evidence. Converting B_full's channels to
  within-set ranks removes their magnitudes. The rank-normal B_full reference has a mean out-of-fold same-formula NLL of
  0.636 on NP_eq, against 0.598 native. That is 0.038 nats worse: +0.019 on Enveda, +0.056 on Public NP, +0.073 on GNPS
  and +0.163 on TIMS Bench (`rank_normal_check.py` → `rank_normal_check.json`). Rank-normal B_full plus B_xset reaches
  about 0.608, which is still worse than native B_full alone. So most of the rank-normal gain gives back magnitude
  information that the transform removed from B_full.

  The B_xset features are mildly heavy-tailed but not extreme. 22% of rows are zero (no visible relative). The ratio of
  the 99th to the 50th percentile of the set-centred absolute values is 6 to 8, and 14 for `b_dcm_wmean`. The fitted
  weights fall on `b_top3` (about 4.3), `b_pos_max` (about 1.5), `b_loc_wmean` (0.7) and `b_dcm_wmean` (0.9). `b_cos_max`,
  `b_cov_norm` and `b_missed_max` get 0. The native form is the decision reading. It is also the form a pipeline would
  use: raw_ana and the other channels enter with their magnitudes.
- **Arm C is mostly B_full again** (1 − R²_nl = 0.14). Its GNPS gain (+0.014 [+0.005, +0.024]) does not reach the
  natural-product sets, and TIMS Bench leans negative.
- **Combining does not help.** ABC and ABC_hgb fall below Arm B alone over B_full, because B_full already explains most
  of A and C.
- **Reproducibility:** the second run reproduced B, C and ABC exactly (difference 0.0).

**Struct-to-spectrum coverage.** For each row, this is the share with at least one relative whose visible spectrum
matched, and the share of those matched relatives that are not in `raw_ana`'s top-100 analogues:

| Dataset | Rows with a matched relative | Answer rows with a matched relative | Matched relatives missed by `raw_ana` |
|---|---|---|---|
| Enveda | 85.0% | 99.0% | 79.5% |
| TIMS Bench | 84.1% | 90.0% | 83.4% |
| Public NP | 80.7% | 94.4% | 78.0% |
| GNPS | 76.1% | 91.2% | 85.9% |

The retrieval does reach new evidence: most matched relatives are new. But that evidence moves the same-formula
likelihood by about 0.005 nats per molecule once the spectrum-independent part is removed.

**Runtime and memory for a batch of 400 molecules and 1,500 spectra.** These are projected from measured per-unit times
on the shared box, using the S_sel mean of 76 candidates per molecule:

- 1,922 s on one thread, or about 491 s on 4 threads, in the main run. The control run, on a less loaded machine,
  measured 631 s and 163 s. The real cost lies between these: the per-unit times change by 3 to 4 times with the load
  from other swarm work.
- The largest cost is the structural-neighbour search, at 0.045 s per candidate on one thread.
- Feature building takes 0.58 s per molecule, and search 0.17 s per spectrum.
- Fixed costs: 10 s for the index build, plus loading the 40.9 MB stripped reference-structure table, which is built
  offline once.

Peak memory for the full S_sel run was 6.4 GiB in the parent process and 4.2 GiB in the largest worker. Wall time was
44 min for the main run (stripping and neighbour search of 121,870 candidates took 12 min) and 30 min for the control
run.

**Audit of measured analogue pairs in the W13 pack.** The criteria were Tanimoto ≥ 0.45, |ΔM| ≤ 200 Da, and a different
key and ik14, on a 3,000-molecule sample with seed 0:

- 255,256 pack molecules have measured spectra; 77,822 of them have spectra that are not e180.
- 97.8% have at least one analogue, with a mean of 23.9 (counted up to 64 per molecule).
- That gives at least 3.05M unordered pairs, of which at least 0.84M are pairs not involving e180 spectra.
- The pack ban holds: 15,330 keys and 0 overlaps.

A neural pair model would have enough pairs to train on. But the analytical upper bound measured here (about 0.005 nats
per molecule of spectrum-dependent gain) gives little reason to spend GPU compute on one.

## Unit tests (task 4)

`pipeline/tests/test_orth_anadiff.py` has 24 tests, all passing. They cover:

- non-self exclusion by ik14 and by key, both ways, including an ik14 alias key;
- P3 blind: every K feature is exactly 0, every weighted mean is NaN, and the centred value is 0;
- P3 stereo: identical features with and without stereo;
- P2: a twin swap cancels candidate-only scores;
- the decomposition reproduces the shipped modified cosine;
- localisation of a direct versus a shifted edit;
- Struct-to-spectrum features;
- the cross-set control;
- the manifest refuses locked paths and paths outside the allowlist.

## Deviations and limitations

- **TIMS Bench query file:** see the caveat in the parity section.
- **Charged candidates:** the formula-delta feature `c_fd` uses RDKit's exact mass as drawn. A net-charged candidate is
  not neutralised (compare #89 in the swarm board). This affects few rows and only Arm C.
- **P2 support:** twins are counted only when the partner key is present in the partner's set. Public NP has 77
  supported pairs out of 124. Enveda and TIMS Bench have too little support, as in S0-0.
- **Runtime:** measured under the shared-box load of a busy swarm, so the projection is conservative.

## Proposed for the integrator (files I may not edit)

- A graveyard line for `pipeline/docs/graveyard.jsonl`:
  `{"id": "s1b-f7-analoguediff-07dec", "date": "2026-12-07", "track": "orthogonal_signals_stage1b", "idea": "F7-AnalogueDiff: measured-analogue differential alignment beyond raw_ana: peak-shift x structural-edit alignment (A), candidate-indexed strictly non-self Struct->Spec relatives (B), multi-granularity analogue aggregation (C), nested non-negative linear and monotone HGB combiners", "verdict": "DROP", "evidence": "0 CU, S_sel 2,052 mols, 0 locked paths, exact raw_ana parity. dNLL_perp over B_full NP_eq: A -0.0000 [-0.0029,+0.0026] (P1 FAIL); B +0.0129 [+0.0005,+0.0275], Holm p 0.105, S* +0.0054, cross-set control +0.0119 [-0.0012,+0.0262]; C +0.0051; ABC +0.0125; ABC_hgb +0.0092. No arm passes after Holm.", "lesson": "Retrieval from candidate-indexed relatives reaches new measured spectra (78-86% missed by raw_ana top-100), but after spectrum centring only ~0.005 nats/mol depends on the query; the peak-shift x edit localisation adds nothing beyond raw_ana. Use the cross-set control on any analogue feature: hide_noref leaves rivals' own spectra visible.", "record": "pipeline/results/orth_s1b_anadiff/README.md"}`
- No change to `CURRENT.md`, `HISTORY.md` or the roadmap beyond marking F7 dropped.

## Files

- Code: `pipeline/orth_anadiff/`: `retrieval.py` (manifest, query loading, stripped reference structures, numba
  neighbour search, Struct-to-spectrum scoring), `diff_align.py` (peak-pair decomposition, fragments, edit mask,
  alignment), `features.py` (the three arms and the cross-set control), `eval_s_sel.py` (driver).
- Record: `s0_anadiff_report.json`. It holds the full scorecard for every arm, the Holm results, parity, P3 checks,
  coverage, runtime, the audit, the opened-path manifests and `cross_set_control`. That last key is the control run
  (`build/orth_anadiff/report_xset.json`) merged in; B, C and ABC reproduced exactly. `make_tables.py` prints the tables
  above from it. `rank_normal_check.py` and `rank_normal_check.json` hold the reference reading for each scale.
- Query cleaning calls the spectra stage's own `clean_spectrum`, so only the spectra stage calls `clean_peaks` (guard
  in `test_isomer_rank.py`). The cleaned queries are identical to the earlier direct `clean_peaks` call on all 25,219
  query rows, so no number changed.
- Commands:
  - main run: `nice -n 10 .venv/bin/python -I pipeline/orth_anadiff/eval_s_sel.py --processes 8 --out pipeline/results/orth_s1b_anadiff/s0_anadiff_report.json`
  - control run: `... --processes 7 --skip-audit --arms B,B_xset,C,C_xset,ABC,ABC_xset --out build/orth_anadiff/report_xset.json`
  - both with `OMP/MKL/OPENBLAS_NUM_THREADS=1`, `NUMBA_NUM_THREADS<=8` and `NUMBA_THREADING_LAYER=workqueue`.
  - The control run was merged into the main report under `cross_set_control`.
