# F7-AnaCross: neural cross-spectrum comparison against measured structural relatives

Branch `rex-swarm/2-544246/s2-anacross-oof`. Verdict in `summary.json`: **INCONCLUSIVE**. The code merges
default-OFF. The production profiles (`w15_0492_anacross`, `w15_ma1a_cv2_anacross_0492`, and
`w15_0492_cv2_oof_anacross`) are experimental.

## Summary

F7-AnaCross gives each shortlisted candidate a new, mostly non-redundant spectral score. That score passed the
pre-registered stage-0 gate on S_sel (2 seeds). It failed that gate on the frozen confirmation population S_conf,
although its linear and nonlinear B_full gains stayed positive there with confidence intervals above 0. In a partial
answer-formula-only offline replay at w = 0.25 (replaying saved S_sel + S_conf `noref` potentials on answer-formula
groups only, not full-shortlist production scoring), coupled `boardsim_ac dev_2_3` gains `+0.0038` (on 0.492),
`+0.0071` (stacked on `w15_ma1a_cv2_0492` `w30`), and `+0.0087` (stacked on `cv2_oof_h0`), all with 95% intervals
above 0. On the two board-forecast sets in that offline replay, standalone `0492 + AnaCross` shows negative point
estimates on Enveda natural products (`-0.0003` in `noref` and `twins`) and TIMS Bench plant standards (`-0.0294`
in `noref`, one molecule; `+0.0000` in `twins`), while `w30 + AnaCross` is `+0.0003` (`noref`) / `+0.0022` (`twins`)
on Enveda and `-0.0294` (`noref`, 1 molecule) / `+0.0000` (`twins`) on TIMS Bench. Production skips AnaCross in
`nolib` (`mode_reference is None`), so no `nolib` AnaCross gain occurs in production.

## What it is

For each candidate in a same-formula group, the model takes the 8 closest measured relatives in the reference library.
A relative must be strictly non-self, with stereo-free Morgan r2 Tanimoto >= 0.35 and |dM| <= 200 Da. The model
compares the query spectrum with each relative's measured spectrum. It uses physics-guided peak-to-peak cross
attention (direct and dM-shifted fragment kernels) and an analytical physics vector. A slate transformer then compares
the candidates of a slate.

The score is the blind twin difference z = real - blind. "Blind" is the same network run with every query peak
removed. The score is zero-meaned per slate, and it is exactly 0 when the query has no peaks.

Production (`pipeline/orth_anacross/prod_scorer.py`, called from `fusion.finalize_and_write_mode`) works as follows:
- **Exclusion:** no shortlisted candidate of a molecule is ever a relative of another candidate of that molecule.
- **Abstention:** singleton formula groups, unreadable SMILES and molecules without spectra abstain, and their rows
  stay exact.
- **Ensemble:** the 2 checkpoints are averaged with the AGENTS.md 1.25x spread-ratio calibration.
- **Potential:** each context gets an exact least-squares potential.
- **Blend:** the potential is blended into `score - prior` of the covered rows. An exact per-molecule variance lock
  applies: 0% prior shrinkage, stdR = 1, and the prior is untouched.

Model: d = 256, 4 encoder layers, 2 cross layers, 2 slate layers, 6,694,358 parameters. It was trained on the
`pack_anacross` train split; the records say `trained_on`.

## Artifacts (installed at merge under `$INPUTS/orth_anacross/`)

| File | Source | SHA-256 |
|---|---|---|
| `anacross_seed1.pt` | s1b-anacross `pilot_run2/final/last.pt` (step 8,000) | `22a796a87f8c23cf5f2247cf5b1822d821f6c9b99525d9aba67dadf42642a628` |
| `anacross_seed2.pt` | s1b-anacross `pilot_seed2/final/last.pt` (step 10,000) | `950ea2682be12c7590a5bed797c6645591a36e50df45a309b08fca5ca145cd49` |
| `ref_structs_v1.parquet` | `pack_builder.py --ref-structs` | `8bf7be6ea20b4f2c5546a5a4ab52625f4ecf733e6dfcb94f47e5bbb243ea2cad` |
| `ref_meta.npz` | `build_ref_meta.py` (`ref_meta.json`) | `28b0618b5b17b4cb4fd033301231675046ef92faab1499f81a35d17b1bd0eb62` |

Each checkpoint file is 80,490,531 bytes. The SHA-256s were computed again on 2026-12-07 from the files above.
`model_health.py` returns **PASS** for both seed records (`seed1_last.record.json`, `seed2_last.record.json`).
`ref_meta.npz` covers 2,235,970 reference spectra (1,137,312 enveda-180, 1,992,612 with a known collision energy).
At run time it is aligned onto the 846 extra MetaSci spectra by observation key and checked by SHA-256.

## Signal scorecards (zero-MRR, folds 0 to 4; `orth_scorecard/v1`)

Spread ratio between the two seeds: `1.006x` on S_sel and `1.002x` on S_conf. Both are below 1.25, so no
recalibration was needed.

### S_sel, 2 seeds (`s_sel_2seed_scorecard.json`)

- **Size:** 2,052 molecules, 155,856 same-formula rows.
- **Gate:** `gate_stage0.go = true`, with all 11 checks PASS (7 axis-C checks and 4 purity checks).
- **B_full, native, np_eq:**
  - union `+0.01819 [+0.00087, +0.03674]`, one-sided p = 0.019;
  - linear `+0.02930 [+0.00009, +0.05939]`;
  - nonlinear `+0.03239 [+0.00842, +0.05880]`.
- **Knockoffs:** the signal's dNLL is 0.02301 against a knockoff q95 of 0.00067, about 34.3x.
- **Non-redundancy:** 1 - R2_nl (B_full) = 0.655.
- **Purity controls:**
  - P1 spectrum-centred: `+0.01984 [+0.00334, +0.03782]`.
  - P2 twin swap: PASS. Public NP 87.1% of 124 pairs and GNPS 91.2% of 491 pairs have T > 0.
  - P3 spectrum-blind: AUC exactly 0.5, with stereo max |diff| = 0.
- **TIMS Bench plant standards (10 molecules):** B_full native linear `-0.0536 [-0.2504, +0.1268]`; union
  `+0.0133 [-0.0782, +0.1140]`.

### S_conf, 2 seeds, frozen confirmation population (`s_conf_2seed_scorecard.json`)

- **Size:** 881 molecules and 67,730 rows, read once. Locked paths opened: 0. CASMI paths opened: 0. GPU scoring ran
  on a Tesla T4 (Colab) and took 1,736 s for 288,272 jobs.
- **Gate:** **`gate_stage0.go = false`.** 8 of 11 checks pass. The three failures:
  - B_full native np_eq union CI lower bound > 0: **FAIL**. Union `+0.00727 [-0.00986, +0.02463]`, one-sided
    p = 0.189.
  - B_full rank_normal np_eq union CI lower bound > 0: **FAIL**. Union `+0.01158 [-0.01159, +0.03583]`.
  - Purity P1 spectrum-centred: **FAIL**. `+0.00667 [-0.01007, +0.02437]`.
- **Other B_full readings (np_eq):**
  - native linear `+0.02341 [+0.00006, +0.04729]`;
  - native nonlinear `+0.03263 [+0.00454, +0.06338]`;
  - rank_normal linear `+0.04605 [+0.00400, +0.08867]`.
- **Per dataset, union (native):**
  - Enveda natural products `-0.00796 [-0.02340, +0.00568]`;
  - Public NP `+0.02251 [-0.00616, +0.05253]`;
  - GNPS `+0.00926 [-0.00460, +0.02470]`;
  - TIMS Bench `-0.00709 [-0.01975, +0.00438]` (7 molecules).
- **Purity P2 twin swap:** PASS. Public NP 100% of 36 pairs, GNPS 93.8% of 81 pairs.
- **Purity P3:** spectrum-blind AUC 0.5, stereo max |diff| = 0.0.
- **Knockoffs:** 0.01158 against q95 0.00242, about 4.8x; PASS.
- **Non-redundancy:** 1 - R2_nl (B_full) = 0.662.
- **Training exposure (`exposure_did_vs_flare_v2`), strict gate FAIL.** Rivals whose structure was a training positive
  of the AnaCross pack (800 rivals) score `+0.166 z [+0.041, +0.295]` higher than unseen rivals. This is a
  difference-in-differences against the FLARE v2 control, and the strict rule needs the upper bound to be at most
  +0.1 z. So the model favours structures it saw as positives, and a hidden-test rival of that kind gets the same
  bonus. Training-negative-only rivals: `+0.119 z [-0.026, +0.260]`.

## Partial answer-formula offline replays at w = 0.25 (`dev04_cube_eval.json`, `boardsim_dev23_eval.json`)

**Important scope caveat:** These numbers come from `eval_dev04_and_boardsim.py` (0 CU, 0 CASMI reads, `boardsim_ac`
split `dev_2_3`), which replays saved `S_sel + S_conf` **answer-formula-only** (`K_sameF >= 2`) `noref` scorecard
potentials onto the `dev04` base cube (`wave_d_s4_t1a` + `t1a_v2_t1c` + uniform `W13-C1 v2`). They do **not** replay
full-shortlist production scoring across non-answer formula groups or the complete Reach/#59/#22 live stage, so they
are partial offline diagnostics rather than full-shortlist production profile readings. Production explicitly disables
AnaCross when `mode_reference is None` (`nolib`), so only the reachable reference-enabled modes (`noref` and `twins`)
are reported below (strictly incremental vs the clean non-T08 0.492 base):

- **`dev04_cube` partial replay, `0492 + AnaCross (w=0.25)`, `noref` / `twins` (`dev04_cube_eval.json`):**
  - Enveda natural products `-0.0003 / -0.0003`;
  - TIMS Bench plant standards `-0.0294 / +0.0000` (one molecule, `ev-054ce0e8ddfa13d8`);
  - Public NP `-0.0000 / +0.0009`; `np_0_4` `-0.0006 / +0.0007`;
  - GNPS `+0.0062 / +0.0052`; `dev_0_4` `+0.0041 / +0.0038`; `dev_pubchem_only` `+0.0062 / +0.0048`.
- **`boardsim_ac dev_2_3` partial replay, `0492 + AnaCross (w=0.25)` (`boardsim_dev23_eval.json`):**
  `m6_sub1 +0.0038 [+0.0015, +0.0067]`; overall `+0.0046`; C1 `+0.0038`; C2A `+0.0022`; C2B `+0.0169`.
- **Stacked `cv2_w30_h0` (`w15_ma1a_cv2_0492`, profile `w15_ma1a_cv2_anacross_0492`) + AnaCross (`w=0.25`), `noref` / `twins`:**
  - `boardsim_ac`: `m6_sub1 +0.0071 [+0.0028, +0.0117]`; overall `+0.0082`; C1 `+0.0080`; C2A `+0.0026`; C2B `+0.0303`.
  - `dev04_cube`: Enveda `+0.0003 / +0.0022`; TIMS Bench `-0.0294 / +0.0000` (1 mol); Public NP `+0.0022 / +0.0033`;
    `np_0_4` `+0.0013 / +0.0031`; GNPS `+0.0124 / +0.0096`; `dev_0_4` `+0.0090 / +0.0076`.
- **Stacked `cv2_oof_h0` (4-ch OOF `MA-1A` in `combiner_v2_ma1a_oof_h0.json`, profile `w15_0492_cv2_oof_anacross`) + AnaCross (`w=0.25`), `noref` / `twins`:**
  - `boardsim_ac`: `m6_sub1 +0.0087 [+0.0034, +0.0148]`; overall `+0.0098`; C1 `+0.0108`; C2A `+0.0073`; C2B `+0.0315`.
  - `dev04_cube`: Enveda `+0.0033 / +0.0022`; TIMS Bench `-0.0294 / +0.0000` (1 mol); Public NP `+0.0018 / +0.0026`;
    `np_0_4` `+0.0015 / +0.0025`; GNPS `+0.0122 / +0.0094`; `dev_0_4` `+0.0090 / +0.0073`.

## Live 5-molecule Kaggle-parity smoke (unmocked, CPU)

The profile `w15_0492_anacross` ran on local `smoke_5mol.parquet`. Results:
- 5 of 5 molecules ranked, with 0 fallbacks. `submission.check(parse=True)` passed, with 0 warnings.
- AnaCross covered 493 of 500 shortlisted rows. 22 contexts produced 1,097 jobs.
- stdR = 1.000000 (max |std ratio - 1| = 2.2e-16, max mean shift = 5.3e-15).
- `ref_meta.npz` aligned 2,235,970 + 846 spectra in 1.33 s. Peak RSS was 13.37 GB.

**Live Kaggle `2× Tesla T4` commit smokes & authorized submissions (2026-12-07):**
- **Submission #1/2 (`59504538`, `w15_0492_anacross`, `mass-spec-pipeline-submit-reach-v4-full` v4):** `546 s` total /
  `350.7 s` pipeline on 10 molecules (`10/10` ranked, `0` fallbacks). AnaCross ran on CUDA `bfloat16` in `38.75 s` total
  (`10.94 s` scoring `1,880` slate jobs across 2 seeds; `ref_meta.npz` aligned `2,236,816` spectra in `2.57 s`; `976/1,000`
  rows covered; `stdR = 1.000000`, `max error 3.33e-16`). Receipt: `sub1_w15_0492_anacross_submission.json`.
- **Submission #2/2 (`59504794`, `w15_0492_cv2_oof_anacross`, `mass-spec-pipeline-submit-reach-v4-tier-cal` v2):** `547 s`
  total / `353.9 s` pipeline on 10 molecules (`10/10` ranked, `0` fallbacks; `flare_v1` dropped, `MA-1A` pure `h2` routed
  inside `combiner_v2_ma1a_oof_h0.json` SHA `35634021...`). AnaCross ran on CUDA `bfloat16` in `40.14 s` total (`11.94 s`
  scoring `1,880` jobs; `976/1,000` covered; `stdR = 1.000000`, `max error 2.22e-16`). Local 5-mol unmocked smoke in
  `smoke_5mol_cv2_oof_anacross.json`. Receipt: `sub2_w15_0492_cv2_oof_anacross_submission.json`.

## Files

- `s_sel_2seed_scorecard.json`, `s_conf_2seed_scorecard.json`: the full scorecards, including the opened-path
  manifests.
- `seed1_last.record.json`, `seed2_last.record.json`: the checkpoint records read by `model_health.py`.
- `ref_meta.json`: the build record of `ref_meta.npz`.
- `eval_dev04_and_boardsim.py`: reproducible 0-CU evaluation script (dev04 folds 0-4 and `boardsim_ac dev_2_3`, 0 CASMI).
- `dev04_cube_eval.json`, `boardsim_dev23_eval.json`: paired incremental partial-replay evaluation records vs clean 0.492.
- `combiner_v2_ma1a_oof_h0.json`: nested-OOF 4-channel `combiner_v2` config (`MA-1A` `w=0.3767`, `flare_v1` dropped).
- `smoke_5mol_record.json`, `smoke_5mol_cv2_oof_anacross.json`: telemetry from the live unmocked 5-molecule smokes.
- `sub1_w15_0492_anacross_submission.json`, `sub2_w15_0492_cv2_oof_anacross_submission.json`: Kaggle submission receipts.
- `summary.json`: the structured summary (`experiment_summary/v1`).
