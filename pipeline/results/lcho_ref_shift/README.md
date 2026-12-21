# LCHO-02: Reference-Anchored Double-Differential Spectral Shift Specialist (`exp-lcho-02-ref-double-diff`)

**Verdict:** `INCONCLUSIVE` (not kept / do not bundle).  
**Compute:** `0 CU` (100% local CPU, 4 processes under `nice -n 10`, `OMP_NUM_THREADS=1`, zero Colab GPUs, zero CASMI reads).  
**Branch:** `exp-lcho-02-ref-double-diff` (Track 3).

## Hypothesis & Pre-Run Prediction

Wave 12's `KEEP` module (`pipeline/isomer_rank/parent_shift.py`, `#36`) showed that double-differential comparison of `Query_real - Parent_real` against `GLACIER_v2(Candidate) - GLACIER_v2(Parent)` cancels `GLACIER v2` sim-to-real bias for Track 2 novel generated structures. `LCHO-02` tested whether adapting the same 5 double-differential features (`dd_conserved_cos`, `dd_gain_overlap`, `dd_loss_overlap`, `dd_rxn_shift_cos`, `dd_simile_shift_cos`) to **known Top-25 shortlisted light-CHO (`<= 350.0 Da`, elements `<= {C, H, O}`, group size `>= 2`) isomers** using the top-5 non-hidden, non-`e180` `AnalogueIndex` library relatives (`modcos >= 0.50`, `|Δm| <= 180 Da`, weighted by `s(q, P_k)^3`) adds incremental lift on top of `wave_d_s4_t1a_v2_t1c` at `0.0%` prior shrinkage with strictly non-negative monotone weights (`50/50 MonotoneLogistic + MonotoneHGBR`, `monotonic_cst = +1`).

- **Pre-run prediction:** `np_cho_light_le348 noref +0.005` to `+0.012` (`enveda` light CHO `+0.005` to `+0.015`, board forecast `+0.001` to `+0.003`).

## Setup & Invariants Verified

1. **Exact light-CHO formula-group gate + within-formula centering:** Activated strictly on `46,323` shortlisted pure-CHO `<= 350.0 Da` rows (`485` molecules, `487` `(dataset, molecule_id, formula_key)` groups with size `>= 2`), scoring the Top-25 candidates per group (`11,944` rows) ranked by frozen `wave_d_s4_t1a_v2_t1c` `nolib` score. Every `CHNO`, heteroatom, `> 350 Da`, singleton, and non-shortlisted row received exact `0.0` (`np_chno` and `np_cho_heavy_gt348` paired diff `== +0.0000`).
2. **Strict leakage guard:** `AnalogueIndex` masked `hide_noref.parquet` (verified superset of `hide_twins.parquet` with `0` extra twin rows across all 4 dev datasets), all `180,650` `e180_only_keys.npy` keys, and belt-and-suspenders answer keys per molecule; self-relatives (`P_k.key == cand.key`) were also skipped. Coverage: `36/36` Enveda (`100%`), `10/10` TIMS Bench (`100%`), `286/298` Public NP (`96.0%`), `115/141` GNPS (`81.6%`), giving `11,002 / 11,944` Top-25 rows with `>= 1` valid relative pair.
3. **GLACIER v2 simulations:** Reused `5,547 / 13,626` unique `(key, polarity)` e35 spectra from read-only `build/glacier_v2/` + `build/w12_coconut_glacier_parents/coconut_glacier_parents.parquet` and simulated the remaining `8,079` once on CPU (`s3_arm3_v2.pt` / `s3_neg_v2.pt`, cached in worktree `build/lcho_ref_shift/glacier_v2_cache.parquet`).
4. **Pure-NumPy JSON export (`0` `.joblib`):** `lcho_ref_shift_model.json` (SHA-256 `14aec3656d46...`) verified at `max_abs_diff = 8.882e-16 < 1e-12` vs scikit-learn; all logistic weights `>= 0.0` (`dd_gain_overlap = 0.47964`, `dd_simile_shift_cos = 0.080597`, others `0.0`) and `HGBR monotonic_cst = [1, 1, 1, 1, 1]`.

## Results

### 1. Standalone Feature Diagnostics (`np_0_4` Active Top-25 with `>= 1` Relative)

| Feature | Answer Mean | Decoy Mean | Within-Group Centered Answer | Spearman `r` vs `glacier_v2` | Spearman `r` vs `tot_nolib` |
|---|---:|---:|---:|---:|---:|
| `dd_conserved_cos` | `+0.30250` | `+0.24344` | `+0.05440` | `+0.4080` | `+0.4370` |
| `dd_gain_overlap` | `+0.34081` | `+0.23845` | `+0.09839` | `+0.6391` | `+0.6317` |
| `dd_loss_overlap` | `+0.39262` | `+0.38933` | `-0.00133` | `+0.3155` | `+0.3425` |
| `dd_rxn_shift_cos` | `+0.33064` | `+0.27412` | `+0.05313` | `+0.5312` | `+0.5549` |
| `dd_simile_shift_cos` | `+0.48618` | `+0.40665` | `+0.07989` | `+0.7197` | `+0.7013` |

### 2. Incremental 5-Fold Nested OOF Evaluation vs `wave_d_s4_t1a_v2_t1c` (10,000-Rep Paired Bootstrap)

All three OOF model variants read negative on `np_cho_light_le348`, `np_cho`, `np_0_4`, and `enveda_0_4`:

| Variant (`0%` shrinkage, `w >= 0`) | `np_cho_light_le348` `noref` | `np_cho` `noref` | `np_0_4` `noref` | `enveda_0_4` `noref` | `enveda_light_le348` `noref` | `np_chno` `noref` | `np_0_4` `twins` |
|---|---|---|---|---|---|---|---|
| **`blend50_raw_dd` (primary, `oof_scores.parquet`)** | **`-0.0025 [-0.0081, +0.0026]` (`+5/-6`)** | `-0.0012 [-0.0038, +0.0012]` | `-0.0008 [-0.0026, +0.0008]` | `-0.0010 [-0.0030, +0.0000]` | `-0.0021 [-0.0063, +0.0000]` | `+0.0000` | `-0.0000 [-0.0015, +0.0014]` |
| `blend50_centered_dd` | `-0.0034 [-0.0105, +0.0030]` (`+14/-13`) | `-0.0016 [-0.0050, +0.0014]` | `-0.0011` | `-0.0011` | `-0.0024` | `+0.0000` | `-0.0008` |
| `linear_cll_dd` (`L-BFGS-B`) | `-0.0009 [-0.0034, +0.0014]` (`+9/-7`) | `-0.0004 [-0.0015, +0.0006]` | `-0.0003` | `-0.0010` | `-0.0021` | `+0.0000` | `-0.0002` |

Full primary (`blend50_raw_dd`) incremental readings vs `wave_d_s4_t1a_v2_t1c`:
- **`noref`:** `np_cho_light_le348 -0.0025 [-0.0081, +0.0026]` (`+5/-6`, T1 `160->159`), `np_cho -0.0012 [-0.0038, +0.0012]`, `np_cho_heavy_gt348 +0.0000`, `np_0_4 -0.0008 [-0.0026, +0.0008]`, `enveda_0_4 -0.0010 [-0.0030, +0.0000]` (`+0/-1`), `enveda_light_le348 -0.0021`, `enveda_cho -0.0019`, `timsbench +0.0000`, `np_chno +0.0000`, `dev_pubchem_only +0.0003 [+0.0000, +0.0008]`, `gnps_0_4 +0.0003 [-0.0001, +0.0009]`.
- **`twins`:** `np_cho_light_le348 -0.0000 [-0.0044, +0.0044]`, `np_0_4 -0.0000 [-0.0015, +0.0014]`, `enveda_0_4 +0.0000`, `timsbench +0.0000`, `np_chno +0.0000`, `dev_pubchem_only +0.0003`, `gnps_0_4 +0.0002`.
- **`nolib`:** `np_cho_light_le348 -0.0045 [-0.0117, +0.0017]` (`+5/-6`, T1 `181->178`), `np_cho -0.0021 [-0.0055, +0.0008]`, `np_0_4 -0.0015 [-0.0038, +0.0005]`, `enveda_0_4 -0.0030 [-0.0089, +0.0000]`, `enveda_light_le348 -0.0063`, `timsbench +0.0000`, `np_chno +0.0000`.
- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` (`judge_cube_dev04.json`):** `np_0_4 noref +0.0149 [+0.0095, +0.0207]` (down `-0.0008` from `+0.0157` for `wave_d_s4_t1a_v2_t1c` alone).
- **Fixed-weight sensitivity ablation (`blend50_raw_dd`):** `w=0.10: +0.0006 [-0.0011, +0.0025]` (`enveda -0.0010`); `w=0.25: -0.0035`; `w=0.50: -0.0048`; `w=1.00: -0.0050`; `w=2.00: -0.0042`.
- **5-seed within-formula shuffled null control:** `np_0_4` mean `+0.00018 <= +0.0002` (`np_cho_light_le348` mean `+0.00054`, confirming the negative `-0.0025` OOF reading is below random permutation noise).

## Why It Failed & Proposed Graveyard Entry

Although `dd_gain_overlap` (`+0.098` centered answer margin) and `dd_simile_shift_cos` (`+0.080`) strongly separate light-CHO isomers standalone, they remain heavily collinear with the existing `GLACIER v2` channel (`r = 0.639` and `0.720`) and the full `wave_d_s4_t1a_v2_t1c` score (`r = 0.632` and `0.701`). Unlike Track 2 novel candidates—where `parent_shift.py` anchors each generated candidate to its own exact 1-step biosynthetic parent (`modcos >= 0.65`)—subtracting arbitrary `AnalogueIndex` library relatives (`modcos >= 0.50`, `|Δm| <= 180 Da`) across all 25 known isomers adds reference-subtraction variance without adding orthogonal isomer signal beyond `GLACIER v2 + FLARE v1/v2 + ens4`.

Proposed `pipeline/docs/graveyard.jsonl` line (for integrator):
```json
{"id":"lcho-02-ref-double-diff-04dec","date":"2026-12-04","track":"track3","idea":"Reference-anchored GLACIER v2 double-differential spectral shift (parent_shift.py #36) adapted to known Top-25 light-CHO <=350 Da isomers via top-5 non-hidden non-e180 AnalogueIndex relatives","verdict":"INCONCLUSIVE","evidence":"5-fold nested OOF vs wave_d_s4_t1a_v2_t1c (0 CU, 11,002/11,944 Top-25 rows covered, 0% shrinkage, w>=0): blend50_raw_dd noref np_cho_light_le348 -0.0025 [-0.0081,+0.0026] (+5/-6), np_cho -0.0012, np_0_4 -0.0008, enveda_0_4 -0.0010, nolib np_cho_light_le348 -0.0045; blend50_centered_dd -0.0034; linear_cll_dd -0.0009; fixed w=0.25..2.00 monotonically hurt (-0.0035 to -0.0050)","why_failed":"dd_gain_overlap (r_g2=0.639) and dd_simile_shift_cos (r_g2=0.720) are strongly collinear with existing GLACIER v2 on known Top-25 isomers, and subtracting generic AnalogueIndex relatives (modcos>=0.50) adds reference-subtraction noise rather than cancelling sim-to-real bias","rule":"Keep parent_shift.py (#36) for Track 2 1-step parent-grounded novel candidates; do not add AnalogueIndex-anchored GLACIER v2 double-differential shifts as a reranker on known Top-25 light-CHO isomers","ref":"pipeline/results/lcho_ref_shift/README.md"}
```
