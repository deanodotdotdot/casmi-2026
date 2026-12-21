# LCHO-07 — 3D Intramolecular H-Bond (Ortho-Effect) & MMFF94s Bond-Stretch / Strain Specialist

- **Branch:** `exp-lcho-07-3d-ortho-strain` · **Track:** `track3` · **Compute:** `0 CU` (100% local CPU, `114.8 s` 3D conformer extraction on 4 cores + `58.0 s` cached strict non-negative OOF/eval)
- **Verdict:** **`INCONCLUSIVE` (Not Kept / Do Not Bundle)** — Enforcing strict `AGENTS.md` Gate 5 (`coef >= 0` on all physically aligned positive-evidence interaction features, `0.0%` prior shrinkage) across all 8 model families on Top-25 shortlisted light-CHO (`<= 350.0 Da`, `9,287` unique stereo-stripped SMILES, `99.96%` `MMFF94s` convergence), **zero** families achieved positive lift on `np_cho_light_le348 noref` (ranging from exact `+0.000000` on `bond_only` / `strain_only` to `-0.002233` on `cll_direct`).
- **Critical Forensic Audit (Sign-Flip & Static-Prior Trap Caught):** An earlier unconstrained Ridge fit on `bond_only` (`weak_bond_x_frag_depth`, `min_kb_x_sy_mean`) fitted **negative** coefficients `[-0.005614, -0.003793]`, producing an apparent `+0.002391 [+0.000149, +0.006106]` (`+6/-1`) lift. Auditing `bond_ridge.json` exposed that `-0.0056 * (5.5 - min_kb_all) * (1 - sy_mean)` flipped sign to `+0.0056 * min_kb_all`, acting as a **spectrum-blind static structural prior** (penalizing low-`kb` peroxides/epoxides/flavanones regardless of the query spectrum). A **5-seed query-spectrum permutation test** (shuffling `(sy_mean, frag_depth)` across queries while keeping candidate `min_kb_all` intact) confirmed the trap: the unconstrained model STILL retained **`+0.000741` mean lift** (`+0.000492, +0.000498, +0.002454, +0.000518, -0.000254` — 4/5 seeds positive, max `+0.002454 > +0.002391`). Once strict `coef >= 0` is enforced (`Ridge(positive=True)` and non-negative CLL), `bond_only` collapses to **`w_lcho = 0.000000` on 5/5 folds** (`+0.000000`).
- **Pre-run prediction:** `np_cho_light_le348 noref +0.003` to `+0.008` (board forecast `+0.001` to `+0.002`).

## 1. Physical-Organic Mechanics & Method

Strictly on **Top-25 shortlisted `nolib` light-CHO candidates** (`in_shortlist == True`, pure `{C, H, O}` with `C >= 1`, `neutral_mass <= 350.0 Da`, formula-group size `>= 2`; `11,654` rows, `9,287` unique stereo-stripped canonical SMILES; candidates outside Top-25 and outside light-CHO stay exact `0.0`):

1. **Stereo-Stripped 3D Conformer Mechanics:** Canonicalize with `Chem.RemoveStereochemistry` before `Chem.AddHs` + 2-seed deterministic `AllChem.ETKDGv3` (`seeds = (11, 29)`, `useSmallRingTorsions = True`) + 100-step `MMFF94s` minimization (`99.96%` convergence, `0` NaNs).
2. **Three Physically Aligned Feature Groups (mean-centered within each active `(dataset, molecule_id, formula_key)` Top-25 group):**
   - **Group 1 — 3D Intramolecular H-Bond (Ortho-Effect) × Query Spectrum:** 5- and 6-membered `O-H···O=C`, `O-H···OCH3`, and `O-H···O-H` chelates (`d_top(O_d, O_a) in {3, 4}`, `d_3d(H, O_a) <= 2.2 Å`) and `chelate_strength` interacted with low-CE precursor survival yield (`sy_low_ce`, `±0.05 Da`) and `-H2O` (`18.0106 Da`), `-CH4` (`16.0313 Da`), `-CO` (`27.9949 Da`) normalized intensities.
   - **Group 2 — Weakest `MMFF94s` Bond-Stretch Force Constant × Fragmentation Depth:** `weak_bond_x_frag_depth = max(0, 5.5 - min_kb_all) * (1 - sy_mean)` and `min_kb_x_sy_mean = min_kb_all * sy_mean`.
   - **Group 3 — Within-Formula Negative `MMFF94s` Angle-Bend + Torsion Strain Excess:** `neg_strain_excess = -max(0, strain_per_heavy - q25)` (`0.0` for low-strain isomers `<= q25`).

## 2. Strict `coef >= 0` (`AGENTS.md` Gate 5) 5-Fold Nested OOF Comparison (`np_0_4`, `0.0%` Shrinkage)

All primary models enforce `coef >= 0` (`Ridge(positive=True)`, `L-BFGS-B` with `bounds=[(0, None)] * p`, or `HistGradientBoostingRegressor(monotonic_cst=+1)`) and `w_lcho >= 0` strictly via inner 4-fold OOF CLL on `np_0_4`:

| Strictly Non-Negative Family (`coef >= 0`) | Mean `w_lcho` | Mean Inner-OOF CLL Gain | `np_cho_light_le348 noref` | 95% CI | +/- | `np_cho noref` | `enveda_0_4` |
|---|---:|---:|---:|---|---:|---:|---:|
| **`cll_direct` (Primary, 12-feat `w>=0`)** | `0.04179` | `+0.001755` | **`-0.002233`** | `[-0.006468, +0.000012]` | `+1/-2` | `-0.001043` | `+0.000000` |
| `ortho_only` (9-feat `pos=True`) | `0.03800` | `+0.001177` | `-0.001741` | `[-0.004991, +0.000006]` | `+1/-3` | `-0.000813` | `-0.000011` |
| `ridge_a50` (12-feat `pos=True`) | `0.02577` | `+0.000572` | `-0.001949` | `[-0.005445, +0.000035]` | `+3/-3` | `-0.000911` | `+0.000000` |
| `ridge_a10` (12-feat `pos=True`) | `0.02574` | `+0.000571` | `-0.001949` | `[-0.005445, +0.000035]` | `+3/-3` | `-0.000911` | `+0.000000` |
| `blend50` (HGBR + Ridge `pos=True`) | `0.01789` | `+0.000311` | `-0.000672` | `[-0.001546, -0.000022]` | `+1/-6` | `-0.000314` | `+0.000000` |
| `monotone_hgbr` (11-feat `cst=+1`) | `0.01019` | `+0.000142` | `-0.000307` | `[-0.000906, +0.000043]` | `+1/-4` | `-0.000143` | `-0.000011` |
| `bond_only` (2-feat `pos=True`) | `0.00000` | `+0.000000` | **`+0.000000`** | `[+0.000000, +0.000000]` | `+0/-0` | `+0.000000` | `+0.000000` |
| `strain_only` (1-feat `w>=0`) | `0.00000` | `+0.000000` | **`+0.000000`** | `[+0.000000, +0.000000]` | `+0/-0` | `+0.000000` | `+0.000000` |

## 3. Primary (`cll_direct`, Strict `coef >= 0`) Incremental Paired Bootstrap vs `wave_d_s4_t1a_v2_t1c` (`10,000` reps)

| Slice | N | `noref` Base | `noref` Cand | `noref` Diff | `noref` 95% CI | +/- | `twins` Diff | `nolib` Diff |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`np_cho_light_le348`** | `335` | `0.6227` | `0.6204` | **`-0.002233`** | `[-0.006468, +0.000012]` | `+1/-2` | `-0.002239` | `-0.002233` |
| **`np_cho`** | `717` | `0.6496` | `0.6486` | **`-0.001043`** | `[-0.003135, +0.000006]` | `+1/-2` | `-0.001046` | `-0.001043` |
| `np_cho_heavy_gt348` | `382` | `0.6732` | `0.6732` | `+0.000000` | `[+0.000000, +0.000000]` | `+0/-0` | `+0.000000` | `+0.000000` |
| `np_0_4` | `1029` | `0.7181` | `0.7174` | `-0.000727` | `[-0.002181, +0.000004]` | `+1/-2` | `-0.000729` | `-0.000727` |
| `enveda_0_4` | `168` | `0.8590` | `0.8590` | `+0.000000` | `[+0.000000, +0.000000]` | `+0/-0` | `+0.000000` | `+0.000000` |
| `timsbench` | `17` | `0.9118` | `0.9118` | `+0.000000` | `[+0.000000, +0.000000]` | `+0/-0` | `+0.000000` | `+0.000000` |
| `np_chno` | `277` | `0.8824` | `0.8824` | `+0.000000` | `[+0.000000, +0.000000]` | `+0/-0` | `+0.000000` | `+0.000000` |
| `dev_pubchem_only` | `501` | `0.7029` | `0.7029` | `+0.000000` | `[+0.000000, +0.000000]` | `+0/-0` | `+0.000000` | `+0.000000` |
| `gnps_0_4` | `2341` | `0.6236` | `0.6236` | `+0.000001` | `[+0.000000, +0.000003]` | `+1/-0` | `+0.000001` | `+0.000001` |

- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`:** [`judge_cube_dev04.json`](judge_cube_dev04.json) (`np_0_4 noref +0.0149 [+0.0096, +0.0209]`, i.e., `-0.000727` below `wave_d_s4_t1a_v2_t1c` `+0.0157`).
- **5-seed within-formula shuffled null control:** `np_cho_light_le348 noref` mean **`-0.002475 <= +0.0002` (PASS)**.
- **Direct strict non-negative CLL (`L-BFGS-B`, `bounds=[(0, None)]`) ablations:** `bond_only_nn` read `+0.000000` (`fold_ws` zero on 4/5 folds); `ortho_only_nn` & `all_12_nn` read `-0.002417 [-0.008931, +0.003304]` (`+5/-6`, `enveda_0_4 -0.001003`).

## 4. Proposed Graveyard Entry (For Integrator Only)

```json
{"id":"lcho-07-3d-ortho-strain-04dec","date":"2026-12-04","track":"track3","idea":"LCHO-07 Top-25 stereo-stripped ETKDGv3 + MMFF94s 3D intramolecular O-H...O ortho-chelation x loss/SY, weakest non-aromatic bond-stretch force constant x fragmentation depth, and angle+torsion strain excess on light CHO <=350 Da","verdict":"INCONCLUSIVE","evidence":"Strict coef>=0 (AGENTS.md Gate 5) 5-fold nested OOF on dev04 vs wave_d_s4_t1a_v2_t1c yielded 0/8 positive families on np_cho_light_le348 noref: cll_direct -0.002233 [-0.006468,+0.000012] (+1/-2), ridge_a50 -0.001949, ortho_only -0.001741, monotone_hgbr -0.000307, bond_only +0.000000 (w=0 on 5/5 folds), strain_only +0.000000 (w=0 on 5/5 folds). An unconstrained bond_only Ridge flipped both signs to [-0.005614,-0.003793] (+0.002391), which survived 5-seed query-spectrum permutation at +0.000741 mean (+0.002454 max), exposing a spectrum-blind static min_kb_all structural prior.","why_failed":"Top-25 light-CHO near-misses under wave_d_s4_t1a_v2_t1c do not separate via monotonic 3D O-H...O chelation x SY/loss, weakest MMFF94s bond x frag_depth, or MMFF94s angle+torsion strain; allowing unconstrained signs on (const - struct)*frag_depth terms leaks a static structural prior (penalizing low-kb peroxides/epoxides/flavanones).","rule":"Enforce strict coef>=0 (positive=True / non-negative bounds) on every physically aligned Spectrum x Structure interaction term, and always run a query-spectrum permutation control on any positive interaction model to rule out static structural priors.","ref":"pipeline/results/lcho_3d_ortho/README.md"}
```

## 5. Invariants & Artifacts

- **Invariants verified:** `max_non_active_delta = 0.0`, `max_non_lcho_delta = 0.0`, `max_outside_top25_delta = 0.0`, `max_group_mean_abs = 7.22e-18`, `ridge_max_abs_diff = 0.0`, `hgbr_max_abs_diff = 0.0`, `bond_ridge_max_abs_diff = 0.0`, all exported linear `coef >= 0.0`, `0` `.joblib` files, `0` CASMI reads.
- [`oof_scores.parquet`](oof_scores.parquet): 396,292-row zstd table (`SHA-256: 8427ecf318afafa35ed2b9909e2d044f39ca71f5c1e74a566c4abf96846507fa`).
- [`production_model/bond_ridge.json`](production_model/bond_ridge.json) (`SHA-256: 7d031597bdde1966b1ecde0262695050d1fc3c226bc85e2449d3ce6bd6c5d571`).
- [`production_model/interaction_ridge.json`](production_model/interaction_ridge.json) (`SHA-256: 2944e4ea78b5270e2a3c0534c29ebac2c2ce880bd54d9e43cf6d3ec550ebd3ee`).
- [`production_model/monotone_hgbr.json`](production_model/monotone_hgbr.json) (`SHA-256: 11274253018528a297bf248ea3b45d6a01d43c27b23c4d244d7516f23497fcbe`).
- [`experiment_report.json`](experiment_report.json), [`judge_cube_dev04.json`](judge_cube_dev04.json), [`summary.json`](summary.json).
