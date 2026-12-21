# LCHO-06: Spectrum-to-Motif Calibrated Classifier Bank (24 CHO Regioisomer Motifs)

*Branch:* `exp-lcho-06-spec2fg` · *Track:* Track 3 (`0 CU` local CPU, zero CASMI reads) · *Verdict:* **`INCONCLUSIVE` (not kept / do not bundle)**

## 1. Hypothesis & Pre-Run Prediction

- **Hypothesis:** In `dev04` light CHO (`<= 348 Da`), `69.2%` of beaten Winner-vs-Answer pairs differ in functional group or scaffold class. Training a leak-free bank of 24 Platt-calibrated binary classifiers (50/50 logit blend of `L2-LogisticRegression` on frozen `ranker_v2_v2_B_best_ema` bfloat16 CPU spectrum embeddings + shallow `HistGradientBoostingClassifier` on 75 explicit MS2 neutral-loss / low-`m/z` diagnostic peak / precursor survival yield / adduct / CE features) and scoring shortlisted light-CHO (`<= 350.0 Da`, pure `{C, H, O}`) candidates by reliability-weighted Bernoulli log-likelihood centered within `(molecule_id, formula_key)` should break functional-group isomer ties on top of `wave_d_s4_t1a_v2_t1c` with `0.0%` prior shrinkage and `w >= 0`.
- **Pre-run prediction:** `np_cho_light_le348 noref +0.005` to `+0.013` (board forecast `+0.001` to `+0.003`).

## 2. Leak-Free Corpus & 24-Motif `IK14`-Disjoint CV Performance

- **Corpus (`combined.parquet` + `metasci_clean.parquet`, CHO `<= 400 Da`):** `11,431` balanced spectra (`<= 3` diverse spectra per `IK14`, `7,402` positive, `4,029` negative, `162` MetaSci) across **`4,839` unique `IK14`s**.
- **Anti-leakage & hygiene:** Excluded all `15,330` keys from `collect_banned_keys()` (`final_slice_t1.txt`, `exclude_keys.txt`, `exclude_alias_keys.txt`, `dev04` answers) with RDKit `IK14` double-check (`leaks_table_ik14 = 0`, `leaks_rdkit_ik14 = 0`, `casmi_files_read = 0`). `enveda-180` share is `19 / 11,431 = 0.17%` (`<= 25%` cap). All 24 motif labels strip stereochemistry (`Chem.RemoveStereochemistry`), while shipped `B_ema` stays bit-exact untouched.
- **5-fold `IK14`-disjoint CV & pooling selection:** `mean_logit` molecule-level pooling beat `mean_prob` on both mean AUROC (`0.9207` vs `0.9197`) and summed log-loss (`4.964` vs `5.034`), so `mean_logit` was selected before touching `dev04`.
- **Pure-NumPy JSON export:** `spec2fg_bank.json` (`3,243,457` B, `0` `.joblib` files) matched sklearn (`StandardScaler` + `LogisticRegression` + `HistGradientBoostingClassifier` + Platt) with `max_abs_diff = 1.243e-14 < 1e-12`.

| Motif (`Chem.RemoveStereochemistry`) | Pos Mols | Prev | Spec LR AUROC | Spec HGBC AUROC | Spec Blend AUROC | Mol `mean_logit` AUROC | `alpha_k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lactone` | 851 | 0.176 | 0.8312 | 0.7662 | 0.8409 | 0.8717 | 0.5526 |
| `coumarin` | 210 | 0.043 | 0.9214 | 0.8494 | 0.9241 | 0.9468 | 0.7985 |
| `chromone_flavone` | 472 | 0.098 | 0.9661 | 0.9447 | 0.9684 | 0.9790 | 0.9178 |
| `flavanone` | 67 | 0.014 | 0.9516 | 0.8978 | 0.9552 | 0.9742 | 0.8995 |
| `chalcone` | 86 | 0.018 | 0.9609 | 0.9105 | 0.9638 | 0.9753 | 0.9036 |
| `cooh` | 1,442 | 0.298 | 0.8782 | 0.8523 | 0.8938 | 0.9272 | 0.7300 |
| `acyclic_ester` | 999 | 0.206 | 0.8434 | 0.8147 | 0.8694 | 0.9052 | 0.6567 |
| `ketone` | 1,887 | 0.390 | 0.8038 | 0.7774 | 0.8175 | 0.8410 | 0.4651 |
| `aldehyde` | 186 | 0.038 | 0.7517 | 0.7551 | 0.7765 | 0.8058 | 0.3741 |
| `ar_oh` | 1,661 | 0.343 | 0.9056 | 0.8637 | 0.9111 | 0.9329 | 0.7496 |
| `catechol_ortho_oh` | 230 | 0.048 | 0.8757 | 0.8612 | 0.8902 | 0.8979 | 0.6333 |
| `ar_ome` | 1,043 | 0.216 | 0.9106 | 0.8731 | 0.9194 | 0.9374 | 0.7653 |
| `ortho_oh_ome` | 282 | 0.058 | 0.8894 | 0.8562 | 0.9039 | 0.9251 | 0.7228 |
| `al_oh_primary` | 648 | 0.134 | 0.7814 | 0.7788 | 0.8085 | 0.8404 | 0.4635 |
| `al_oh_sec_tert` | 1,490 | 0.308 | 0.8326 | 0.8225 | 0.8553 | 0.8787 | 0.5737 |
| `epoxide` | 124 | 0.026 | 0.7754 | 0.7715 | 0.7918 | 0.8194 | 0.4081 |
| `prenyl` | 188 | 0.039 | 0.9171 | 0.8484 | 0.9240 | 0.9429 | 0.7846 |
| `methylenedioxy` | 64 | 0.013 | 0.8960 | 0.8836 | 0.9091 | 0.9179 | 0.6986 |
| `has_arom_ring` | 2,812 | 0.581 | 0.9650 | 0.9248 | 0.9667 | 0.9744 | 0.9002 |
| `multi_arom_ring` | 1,697 | 0.351 | 0.9663 | 0.9341 | 0.9681 | 0.9758 | 0.9055 |
| `rings_ge_2` | 3,060 | 0.632 | 0.9496 | 0.9198 | 0.9528 | 0.9597 | 0.8453 |
| `rings_ge_3` | 1,941 | 0.401 | 0.9197 | 0.8903 | 0.9255 | 0.9371 | 0.7642 |
| `fsp3_gt_04` | 2,548 | 0.527 | 0.9692 | 0.9435 | 0.9718 | 0.9779 | 0.9136 |
| `fsp3_gt_07` | 1,275 | 0.264 | 0.9413 | 0.8996 | 0.9443 | 0.9539 | 0.8241 |

## 3. Strict 5-Fold Nested OOF Evaluation on `dev04` (`<= 350.0 Da`)

- **Standalone within-formula signal on `np_0_4` light CHO (`46,323` active rows):** `within_formula_auc = 0.6489`, `corr(s_centered, tot_base) = 0.2132`.
- **5-fold nested OOF CLL weight (`l2 = 1.0`, `w >= 0`, `0%` prior shrinkage):** Clamped to **`w_lcho = 0.0` on `5/5` folds** (both `mean_logit` and `mean_prob` pooling).
- **Incremental 10,000-rep paired bootstrap vs `wave_d_s4_t1a_v2_t1c` (`noref`, `twins`, `nolib`):** Exact `+0.00000 [+0.00000, +0.00000]` (`+0/-0`) on all 11 slices (`np_cho_light_le348`, `np_cho`, `np_cho_heavy_gt348`, `np_0_4`, `enveda_0_4`, `enveda_light_le348`, `enveda_cho`, `timsbench`, `np_chno`, `dev_pubchem_only`, `gnps_0_4`).
- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` (`judge_cube_dev04.json`):** Matches `wave_d_s4_t1a_v2_t1c` bit-for-bit (`np_0_4 noref +0.0157 [+0.0104, +0.0215]`, `enveda_0_4 +0.0237`, `np_cho_light_le348 +0.0221`).
- **Mandatory 5-seed within-formula null control:** `np_cho_light_le348 noref` mean `+0.000000 <= +0.0002` (**PASS**).
- **Secondary diagnostic (heavy CHO `> 350 Da`, `94,948` active rows):** `within_formula_auc = 0.5747`; OOF CLL selects `w = 0.0` on 4/5 folds (`mean_w_std = 0.0135`), yielding `np_cho_heavy_gt348 noref -0.00042 [-0.00131, +0.00004]` (`+1/-1`).

## 4. Fixed-Weight Sensitivity Ablation & Root Cause

| Fixed `w_std` | `np_cho_light_le348` `noref` (95% CI) | `+/-` | `enveda_0_4` `noref` | `timsbench` `noref` |
|---:|---|---:|---:|---:|
| `0.05` | `+0.00126 [-0.00086, +0.00499]` | `+7/-3` | `-0.00001 (+0/-1)` | `+0.00000` |
| `0.10` | `+0.00101 [-0.00161, +0.00512]` | `+12/-9` | `-0.00002 (+0/-1)` | `+0.00000` |
| `0.20` | `-0.00118 [-0.00818, +0.00542]` | `+18/-17` | `-0.00016 (+0/-2)` | `+0.00000` |
| `0.35` | `-0.00473 [-0.01365, +0.00372]` | `+24/-23` | `-0.00348 (+0/-3)` | `+0.00000` |
| `0.50` | `-0.00538 [-0.01451, +0.00356]` | `+24/-25` | `-0.00348 (+0/-3)` | `+0.00000` |

- **Root cause:** Although the 24-motif classifier bank achieves `0.9207` mean `AUROC` on held-out `IK14`-disjoint CHO molecules and `0.6489` within-formula `AUC` standalone, its functional-group signal is largely redundant with the frozen `B_ema` embeddings already inside `ens4_AB_ema` plus `GLACIER v2` and `FLARE v1+v2` (`r = 0.2132` with `tot_base`). At small fixed weights (`w_std = 0.05`), the lift (`+0.00126`) crosses `0` and loses `0/+1` on `enveda_0_4`; larger weights (`>= 0.20`) hurt both `np_cho_light_le348` and `enveda_0_4`.
- **Outcome & proposed graveyard entry:** Verdict is **`INCONCLUSIVE` (not kept / do not bundle)**. Aligned 396,292-row `oof_scores.parquet` (carrying non-zero `s_centered` and zero `oof_delta`) is archived here. Proposed graveyard id: `lcho-06-spec2fg-bank-04dec` (24-motif Platt-calibrated CHO bank on `B_ema` + MS2 features achieves `0.9207` held-out AUROC and `0.6489` within-formula AUC, but adds zero OOF CLL lift on top of `wave_d_s4_t1a_v2_t1c` because functional-group signal is already subsumed by `ens4_AB_ema` + `GLACIER v2` + `FLARE v1+v2`).
