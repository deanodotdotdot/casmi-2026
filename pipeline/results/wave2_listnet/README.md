# Wave 2 Clean Two-Stage Zero-Identity ListNet Ranking Stage

## Executive Summary

We built, ablated, locked, externally verified, and production-wired a **73-parameter Two-Stage Zero-Identity Linear ListNet (`L = 0`)** ranking stage ([`wave2_listnet_v2clean.json`](../../isomer_rank/weight_sets/wave2_listnet_v2clean.json)) using **0 Colab/Modal GPU compute units**.

- **Strict two-phase external-check lock:** All architecture choices, feature gates, mixing hyperparameters, Stage B prior cap (`delta_max = 8.0`), and library promotion rules (`hybrid_exact >= 0.85, tie_band = 0.05`) were ablated and locked strictly on unseen molecules of development folds `0–4` (`3,370` molecules; `0` `external_check` rows, `0` CASMI rows, `0` `final_slice_t1` rows). The locked artifact was then evaluated **once** on `casmi2022_transfer` and `casmi2017` with zero refitting or post-hoc tuning.
- **Exact Zero-Identity & Null-Query Collapse:** Every input feature passes `setrank.validate_feature_columns()` (zero SMILES, keys, InChIKeys, counts, or prior columns inside Stage A). When all Stage A inputs are zeroed, logit spread is identically **`0.0e+00`** across every fold (`zeroed_random_tie_mrr25 = 0.03424` vs analytic random chance `0.03410`).
- **3-ranker efficiency win:** Replacing `sim67_timstof` with leak-free `[M]-.`-scrubbed `v2_A_clean` (`v2_a_clean + sim67 + final30b`) outperformed the 4-ranker ensemble on unseen dev folds while saving one 425 MB checkpoint (~25% ranker runtime).
- **Development folds `0–4` (5-fold OOF paired vs Wave 1 Champion `W1_t2_ae_ts`, public board `0.461`):**
  - `nolib`: Dev `3,402` **`0.6772`** (`+0.0170` `[+0.0102, +0.0238]`), NP `1,055` **`0.7358`** (`+0.0115`), Enveda `171` **`0.8741`** (`+0.0021`), PubChem-only `501` **`0.6975`** (`+0.0101`).
  - `S5 twins` (`e180`-clean, `hybrid_exact@0.85`): Dev `3,402` **`0.6928`** (`+0.0129` `[+0.0066, +0.0191]`), NP `1,055` **`0.7833`** (`+0.0123` `[+0.0007, +0.0241]`).
  - `S5 noref` (`e180`-clean, `hybrid_exact@0.85`): Dev `3,402` **`0.6388`** (`+0.0289` `[+0.0225, +0.0355]`), NP `1,055` **`0.6738`** (`+0.0353` `[+0.0232, +0.0476]`), Enveda `171` **`0.8063`** (`+0.0513`).
- **Single locked external check (`casmi2022_transfer` & `casmi2017`, production `v2_own_shortlist`):**
  - **CASMI 2022 `key172` (headline board-transfer row: unseen, reachable, no reference left, annotated):**
    - `nolib`: **`0.5374`** (`+0.0756` `[+0.0292, +0.1238]` vs `0.425`; `+0.0115` `[-0.0240, +0.0469]` vs `W1 0.461`; `+0.0044` vs `Mega_v2A_clean`).
    - `S5 twins` / `S5 noref` (`e180`-clean): **`0.5305`** (`+0.0791` `[+0.0326, +0.1256]` vs `0.425`; **`+0.0221`** `[-0.0143, +0.0577]` vs `W1 0.461`; **`+0.0136`** vs `Mega_v2A_clean`).
    - `key172_neg_only` (`n = 81`): **`0.5738`** (`+0.1141` vs `0.425`; **`+0.0519`** `[+0.0036, +0.1010]` vs `W1 0.461`).
  - **CASMI 2017 `unseen_all` (`n = 49`):** `nolib` **`0.6416`** (`+0.0330` vs `W1`, `+0.0474` vs `Mega`), `S5 twins` **`0.7016`** (`+0.0209` vs `W1`), `S5 noref` **`0.6191`** (`+0.0350` vs `W1`, `+0.0494` vs `Mega`).
  - **Unspun caveats:** On CASMI 2022 `pubchem_201` (`n = 201`), Wave 2 scored `0.3327` (`S5 noref`) vs `W1 = 0.3506` (`-0.0179` `[-0.0484, +0.0120]`, still `+0.0095` over `0.425`), while CASMI 2022 `all 468` remained positive (`+0.0053` `S5 noref`, `+0.0017` `S5 twins`). On CASMI 2017 `all 164` (115 of which were `trained_on == True` for `sim67`/`final30B`), Wave 2 scored `0.6289` (`S5 noref`) vs `W1 = 0.6540` (`-0.0250`), because `W1` places fixed weight `b = 18.2` on memorized rankers whereas Wave 2 learned weights strictly on unseen molecules (gaining `+0.0350` on the 49 unseen molecules).
- **Production verification:** Wired opt-in into `stage.py`, `run.py`, `submission.py`, `notebook.py`, and `kaggle_upload.py` (with Track 1 `simulate_missing_multi` multi-energy speedup). Verified **100.00% (`171/171`) exact top-25 rank parity** (`max_abs_score_diff = 0.00e+00`) on `enveda_natural_products` (`S5 twins` and `S5 noref`), full end-to-end `submission.check(..., parse=True)` smoke on `test.parquet` (`12` stratified molecules, live CPU simulation, `0` fallbacks), `1.42 GiB` Kaggle ranker dataset size (`< 20 GB`), and `~20–30 min` projected Kaggle `2× Tesla T4` runtime for 400 molecules.

---

## 1. Phase 1: Development Ablation Ladder (Unseen Folds `0–4`, ZERO CASMI)

### 1.1 Inputs & CPU Parity
- `v2_A_clean` checkpoint: `/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/rankers/ranker_v2_mp50_35_15_clean/last.pt` (SHA-256 `bf35a8ae9f2caee0b73c760e3510f15387375d248817537fd21e12a5ae6865ff`). Shortlisted unseen cosines computed on CPU (`prepare_wave2_dev.py`) and verified against the existing `enveda_natural_products` cosine cache (`19,501` rows): `max_abs_diff = 4.77e-07 < 1e-6`, identical NaN mask.
- `enveda-180`-only synthetic key list: `build/wave2_listnet/e180_only_keys.npy` (`180,650` keys present in `ingest_lib == 'enveda-180'` and `0` other libraries in `build/clean/combined.parquet`).
- **Isolated zero-parameter `e180` filter on `B0` (`W1_t2_ae_ts`, `0.461`):**
  - `S5 twins`: Dev `+0.0003` (`[+0.0000, +0.0007]`), NP `+0.0005`, Enveda **`+0.0029`** (`0.9241 → 0.9270`).
  - `S5 noref`: Dev `+0.0006` (`[+0.0000, +0.0013]`), NP `+0.0008`, Enveda **`+0.0049`** (`0.7550 → 0.7599`).
- **Top-100 shortlist check (`v2_A_clean` own shortlist vs Wave 1 shortlist):** Identical recall@100 on `enveda_natural_products` (`169/171 = 0.9883`) and `timsbench_plant_standards` (`17/17 = 1.0000`), with `90.2%` shortlist overlap (`90.5%` `s3_arm3 e35` store coverage on Enveda, `96.2%` on TIMS Bench).

### 1.2 Additive Ablation Results (Nested 5-Fold OOF `d = 8`, Paired vs `B0 = W1_t2_ae_ts`)

Full machine-readable record: [`wave2_listnet_dev.json`](wave2_listnet_dev.json).

| Rung | `D` | `nolib` Dev `3,402` (ΔB0, 95% CI) | `nolib` NP `1,055` (ΔB0) | `nolib` Env `171` | `PubOnly` `501` | `S5_tw` Dev / NP / Env | `S5_nr` Dev / NP / Env | `LODO-1` (`Env+TB`) `nl` / `nr` | `LODO-2` (`NP`) `nl` / `nr` | `LODO-3` (`GNPS`) `nl` | Null Spread |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| `B0` (`W1_0461`) | — | `0.6603` | `0.7243` | `0.8720` | `0.6874` | `0.6799 / 0.7710 / 0.9241` | `0.6099 / 0.6385 / 0.7550` | `0.8757 / 0.7599` | `0.7243 / 0.6385` | `0.6315` | — |
| `M1_base3_noana` | 60 | `0.6474` (`-0.0129`) | `0.7322` (`+0.0079`) | `0.8721` | `0.6662` | `0.6675 / 0.7720 / 0.9213` | `0.5973 / 0.6405 / 0.7462` | `0.8712 / 0.7504` | `0.7270 / 0.6391` | `0.6105` | `0.0e+00` |
| `M1_base3` (`+ana`) | 63 | `0.6734` (`+0.0131` `[.0063, .0199]`) | `0.7286` (`+0.0043`) | `0.8723` | `0.6936` | `0.6935 / 0.7782 / 0.9271` | `0.6269 / 0.6508 / 0.7747` | `0.8658 / 0.7694` | `0.7179 / 0.6443` | `0.6476` | `0.0e+00` |
| `M2a_4ranker_v2` | 65 | `0.6745` (`+0.0142` `[.0072, .0211]`) | `0.7313` (`+0.0070`) | `0.8625` | `0.6880` | `0.6948 / 0.7794 / 0.9205` | `0.6281 / 0.6522 / 0.7677` | `0.8609 / 0.7681` | `0.7220 / 0.6476` | `0.6461` | `0.0e+00` |
| `M2b_3ranker_v2` | 63 | `0.6753` (`+0.0151` `[.0081, .0219]`) | `0.7328` (`+0.0085`) | `0.8691` | `0.6882` | `0.6957 / 0.7800 / 0.9237` | `0.6287 / 0.6535 / 0.7714` | `0.8621 / 0.7692` | `0.7212 / 0.6473` | `0.6469` | `0.0e+00` |
| `M3_plus_duel` (dropped) | 67 | `0.6754` (`+0.0151`) | `0.7306` (`+0.0063`) | `0.8726` | `0.6887` | `0.6956 / 0.7803 / 0.9226` | `0.6275 / 0.6512 / 0.7715` | `0.8684 / 0.7698` | `0.7261 / 0.6500` | `0.6484` | `0.0e+00` |
| `M4_plus_ppm` | 68 | `0.6782` (`+0.0179` `[.0108, .0249]`) | `0.7325` (`+0.0082`) | `0.8688` | `0.6986` | `0.6981 / 0.7821 / 0.9242` | `0.6320 / 0.6546 / 0.7711` | `0.8618 / 0.7690` | `0.7234 / 0.6496` | `0.6511` | `0.0e+00` |
| `M5_prelib_e180` | 63 | `0.6753` (`+0.0151`) | `0.7328` (`+0.0085`) | `0.8691` | `0.6882` | `0.6960 / 0.7805 / 0.9267` | `0.6293 / 0.6542 / 0.7763` | `0.8621 / 0.7737` | `0.7212 / 0.6481` | `0.6469` | `0.0e+00` |
| `M5_e180_lib_bestM2` (`mix50, drop20`, `hyb85`) | 68 | `0.6746` (`+0.0144`) | `0.7337` (`+0.0094`) | `0.8696` | `0.6875` | `0.6908 / 0.7728 / 0.9060` | `0.6442 / 0.6812 / 0.8125` | `0.8691 / 0.8261` | `0.7228 / 0.6872` | `0.6423` | `0.0e+00` |
| **`M5_locked_ppm_mix35` (`hyb85`, LOCKED)** | **73** | **`0.6772` (`+0.0170` `[.0102, .0238]`)** | **`0.7358` (`+0.0115`)** | **`0.8741`** | **`0.6975`** | **`0.6928 / 0.7833 / 0.9113`** | **`0.6388 / 0.6738 / 0.8063`** | **`0.8690 / 0.8055`** | **`0.7240 / 0.6846`** | **`0.6461`** | **`0.0e+00`** |

### 1.3 Key Design Decisions Locked on Dev Folds `0–4`
1. **3-Ranker `M2b` (`v2_a_clean + sim67 + final30b`) over 4-Ranker `M2a`:** Beat `M2a` on Dev, NP, and Enveda while cutting one 425 MB checkpoint.
2. **Dropped `M3` (Peak Duel):** Degraded NP (`-0.0022`) and `S5 noref` (`-0.0012`) vs `M2b`.
3. **Kept `M4` (Calibrated MS1 `ppm` physics):** On top of `M5_mix35`, adding `ppm` gained `+0.0036` Dev, `+0.0014` NP, `+0.0100` PubChem-only, `+0.0027` `S5_tw` Dev, `+0.0048` `S5_nr` Dev, `+0.0012` LODO-2, and `+0.0038` LODO-3.
4. **35% `noref` mixing (`alt_mix_prob = 0.35`, `lib_dropout = 0.0`, `alt_val_blend = True`) + `hybrid_exact >= 0.85, tie_band = 0.05`:** At 50% `noref` mixing + 20% dropout, decoy library hits (`1,130`) outnumbered true-answer hits (`0.4 × 1,555 = 622`), cancelling the linear library weight to negative (`-0.025`). Using `35%` `noref` mixing with `0%` extra dropout produced clean positive library weights (`has_lib_hit: +0.072`, `lib_excess_above_floor: +0.056`, `lib_any_sim: +0.036`) while maintaining massive `S5 noref` gains (`+0.0289` Dev, `+0.0353` NP, `+0.0513` Enveda) AND winning `S5 twins` (`+0.0129` Dev, `+0.0123` NP).
5. **Stage B soft-capped prior `delta_max = 8.0`:** Preserved `PubChem-only = 0.6975` (`+0.0101` vs B0; `delta_max = inf` dropped PubChem-only by `-0.0097` to `0.6878`) while beating `delta_max = 5.0` across NP, Enveda, LODO-1, and LODO-2.

### 1.4 Library Promotion Mode Comparison on Locked Model (`M5_locked_ppm_mix35`, `d = 8`)

| Mode | `S5 twins` Dev (ΔB0, 95% CI) | `S5 twins` NP (ΔB0) | `S5 noref` Dev (ΔB0, 95% CI) | `S5 noref` NP (ΔB0) | `S5 noref` Env |
|---|---|---|---|---|---|
| `cont` (no hard cutoff) | `0.6870` (`+0.0071` `[.0001, .0143]`) | `0.7715` (`+0.0005`) | `0.6456` (`+0.0357` `[.0286, .0426]`) | `0.6884` (`+0.0499`) | `0.8180` |
| **`hyb85` (`ex>=0.85, tb=0.05`, LOCKED)** | **`0.6928` (`+0.0129` `[.0066, .0191]`)** | **`0.7833` (`+0.0123`)** | **`0.6388` (`+0.0289` `[.0225, .0355]`)** | **`0.6738` (`+0.0353`)** | **`0.8063`** |
| `hyb90` (`ex>=0.90, tb=0.05`) | `0.6884` (`+0.0086` `[.0019, .0152]`) | `0.7750` (`+0.0040`) | `0.6419` (`+0.0320` `[.0252, .0388]`) | `0.6784` (`+0.0399`) | `0.8150` |
| `cut70` (`any>=0.70`) | `0.6946` (`+0.0148` `[.0097, .0198]`) | `0.7874` (`+0.0164`) | `0.6245` (`+0.0147` `[.0085, .0208]`) | `0.6494` (`+0.0109`) | `0.7691` |

---

## 2. Full Audit of All 73 Learned Weights (`wave2_listnet_v2clean.json`)

Fitted strictly on the `3,358` in-pack unseen dev folds `0–4` molecules (`2,952` with answer in shortlist; `0` `external_check`, `0` CASMI, `0` `final_slice_t1`; 5 inner-val folds × 3 seeds collapsed mathematically into one exact standardized linear vector; `null_query_max_spread = 0.0`).

| Rank | Feature | Weight | Rank | Feature | Weight | Rank | Feature | Weight |
|---:|---|---:|---:|---|---:|---:|---|---:|
| 1 | `glacier_pos_ent` | `+0.7377` | 26 | `glacier_neg_cos` | `+0.1078` | 51 | `frag_water_gap_to_max` | `-0.0387` |
| 2 | `ppm_dual_min_ll_gap` | `+0.5230` | 27 | `formula_llr_delta` | `-0.1059` | 52 | `frag_water` | `-0.0386` |
| 3 | `analogue_sim_gap_to_max` | `+0.4953` | 28 | `glacier_neg_hyb_z` | `+0.1016` | 53 | `lib_gap_to_max` | `+0.0366` |
| 4 | `analogue_sim` | `+0.4953` | 29 | `cos_mean_z` | `+0.0876` | 54 | `lib_any_sim` | `+0.0365` |
| 5 | `analogue_sim_z` | `+0.3451` | 30 | `glacier_neg_present` | `-0.0861` | 55 | `formula_llr_z` | `+0.0279` |
| 6 | `glacier_pos_hyb_gap_to_max` | `+0.3196` | 31 | `has_neg_query` | `-0.0861` | 56 | `log1p_n_neg_spectra` | `+0.0275` |
| 7 | `glacier_hybrid` | `+0.2750` | 32 | `cos_std` | `+0.0829` | 57 | `cos_final30b` | `+0.0265` |
| 8 | `glacier_hybrid_gap_to_max` | `+0.2749` | 33 | `is_top_formula` | `+0.0800` | 58 | `cos_final30b_gap_to_max` | `+0.0265` |
| 9 | `glacier_neg_ent` | `+0.2710` | 34 | `glacier_neg_rev_miss_z` | `+0.0743` | 59 | `log1p_mean_neg_peaks` | `-0.0246` |
| 10 | `ppm_ll_gap_to_max` | `+0.2235` | 35 | `has_lib_hit` | `+0.0719` | 60 | `glacier_hybrid_rank_pct` | `+0.0192` |
| 11 | `ppm_ll_mean` | `+0.2233` | 36 | `loss_z` | `+0.0682` | 61 | `glacier_pos_hyb_z` | `+0.0158` |
| 12 | `ppm_ll_z` | `+0.2158` | 37 | `glacier_rev_miss_gap_to_max` | `-0.0675` | 62 | `glacier_neg_fwd_cov_gap_to_max` | `-0.0157` |
| 13 | `cos_v2_a_clean` | `+0.2089` | 38 | `glacier_rev_miss` | `-0.0675` | 63 | `glacier_neg_fwd_cov` | `-0.0157` |
| 14 | `cos_v2_a_clean_gap_to_max` | `+0.2088` | 39 | `log1p_n_pos_spectra` | `+0.0661` | 64 | `glacier_fwd_cov_gap_to_max` | `+0.0134` |
| 15 | `glacier_fwd_cov_z` | `+0.1790` | 40 | `ppm_dual_ll_diff` | `-0.0654` | 65 | `glacier_fwd_cov` | `+0.0134` |
| 16 | `glacier_neg_hyb_gap_to_max` | `+0.1786` | 41 | `glacier_hybrid_z` | `+0.0648` | 66 | `lib_exact_sim` | `-0.0079` |
| 17 | `glacier_pos_rev_miss_gap_to_max` | `-0.1725` | 42 | `glacier_neg_rev_miss` | `-0.0591` | 67 | `glacier_neg_fwd_cov_z` | `+0.0069` |
| 18 | `glacier_pos_rev_miss` | `-0.1724` | 43 | `glacier_neg_rev_miss_gap_to_max` | `-0.0590` | 68 | `glacier_pos_rev_miss_z` | `-0.0053` |
| 19 | `cos_mean_rank_pct` | `-0.1440` | 44 | `lib_excess_above_floor` | `+0.0561` | 69 | `glacier_pos_fwd_cov_z` | `+0.0051` |
| 20 | `log1p_n_unique_formulas_in_shortlist` | `-0.1403` | 45 | `log1p_mean_pos_peaks` | `+0.0534` | 70 | `loss` | `-0.0027` |
| 21 | `frag_water_z` | `+0.1257` | 46 | `glacier_pos_present` | `+0.0480` | 71 | `glacier_pos_fwd_cov` | `+0.0022` |
| 22 | `cos_mean_gap_to_max` | `+0.1200` | 47 | `has_pos_query` | `+0.0480` | 72 | `glacier_pos_fwd_cov_gap_to_max` | `+0.0022` |
| 23 | `cos_mean` | `+0.1200` | 48 | `glacier_pos_cos` | `-0.0462` | 73 | `mean_query_entropy` | `-0.0013` |
| 24 | `cos_sim67_gap_to_max` | `+0.1142` | 49 | `log1p_n_candidates_in_shortlist` | `+0.0427` | | | |
| 25 | `cos_sim67` | `+0.1142` | 50 | `glacier_rev_miss_z` | `+0.0425` | | | |

---

## 3. Phase 2: Single Locked External Check (`casmi2022_transfer` & `casmi2017`)

Evaluated **once** with the frozen artifact above (`eval_wave2_external.py`; exact `W1_t2_ae_ts` parity verified at `max_abs_rr_diff = 0.00e+00` on both datasets). Full JSON: [`wave2_listnet_external.json`](wave2_listnet_external.json).

### 3.1 Production `v2_own_shortlist` (3-ranker `v2_a_clean + sim67 + final30b` shortlist)

Note: Offline `s3_arm3`/`s2_neg` store coverage on newly shortlisted SMILES was `94.6%`/`93.3%` on CASMI 2022 and `94.8%`/`94.5%` on CASMI 2017 (misses fell back to release GLACIER, identical to `Mega_ens3_v2A_clean_w1`; live Kaggle simulates 100% natively).

| Dataset & Slice | `n` | Regime | Wave 2 | vs `S0` (`0.425`) (95% CI) | vs `W1` (`0.461`) (95% CI) | vs `Mega_v2A_clean` (95% CI) |
|---|---:|---|---:|---|---|---|
| **CASMI 2022 `key172`** | 172 | `nolib` | **0.5374** | `+0.0756` `[+0.0292, +0.1238]` | `+0.0115` `[-0.0240, +0.0469]` | `+0.0044` `[-0.0294, +0.0397]` |
| **CASMI 2022 `key172`** | 172 | **`S5 twins (e180)`** | **0.5305** | **`+0.0791` `[+0.0315, +0.1271]`** | **`+0.0221` `[-0.0143, +0.0576]`** | **`+0.0136` `[-0.0209, +0.0505]`** |
| **CASMI 2022 `key172`** | 172 | **`S5 noref (e180)`** | **0.5305** | **`+0.0791` `[+0.0326, +0.1256]`** | **`+0.0221` `[-0.0143, +0.0577]`** | **`+0.0136` `[-0.0216, +0.0489]`** |
| CASMI 2022 `key172_pos_only` | 70 | `S5 noref (e180)` | 0.5427 | `+0.0677` `[+0.0031, +0.1350]` | `+0.0044` `[-0.0470, +0.0554]` | `-0.0010` `[-0.0540, +0.0514]` |
| CASMI 2022 `key172_neg_only` | 81 | `S5 noref (e180)` | **0.5738** | **`+0.1141` `[+0.0407, +0.1893]`** | **`+0.0519` `[+0.0036, +0.1010]`** | `+0.0407` `[-0.0052, +0.0886]` |
| CASMI 2022 `pubchem_201` | 201 | `S5 noref (e180)` | 0.3327 | `+0.0095` `[-0.0244, +0.0441]` | `-0.0179` `[-0.0484, +0.0120]` | `-0.0194` `[-0.0471, +0.0085]` |
| CASMI 2022 `all` | 468 | `S5 twins (e180)` | 0.5023 | `+0.0370` `[+0.0126, +0.0617]` | `+0.0017` `[-0.0182, +0.0220]` | `-0.0014` `[-0.0214, +0.0175]` |
| CASMI 2022 `all` | 468 | `S5 noref (e180)` | 0.4878 | `+0.0409` `[+0.0171, +0.0657]` | `+0.0053` `[-0.0152, +0.0258]` | `+0.0027` `[-0.0170, +0.0229]` |
| **CASMI 2017 `unseen_all`** | 49 | `nolib` | **0.6416** | `+0.1515` `[+0.0840, +0.2234]` | `+0.0330` `[-0.0197, +0.0893]` | `+0.0474` `[-0.0161, +0.1140]` |
| **CASMI 2017 `unseen_all`** | 49 | `S5 twins (e180)` | **0.7016** | `+0.1094` `[+0.0384, +0.1870]` | `+0.0209` `[-0.0399, +0.0818]` | `+0.0293` `[-0.0319, +0.0933]` |
| **CASMI 2017 `unseen_all`** | 49 | **`S5 noref (e180)`** | **0.6191** | **`+0.1824` `[+0.1119, +0.2562]`** | **`+0.0350` `[-0.0192, +0.0931]`** | **`+0.0494` `[-0.0174, +0.1165]`** |
| CASMI 2017 `all` (115 seen) | 164 | `S5 twins (e180)` | 0.7367 | `+0.0124` `[-0.0309, +0.0559]` | `-0.0335` `[-0.0723, +0.0040]` | `-0.0294` `[-0.0684, +0.0083]` |
| CASMI 2017 `all` (115 seen) | 164 | `S5 noref (e180)` | 0.6289 | `+0.1381` `[+0.0878, +0.1885]` | `-0.0250` `[-0.0661, +0.0156]` | `-0.0124` `[-0.0536, +0.0271]` |

On the fixed Wave 1 (`t2_cross`) shortlist (`100%` offline store coverage), results are nearly identical: CASMI 2022 `key172` `S5 noref = 0.5287` (`+0.0203` vs `W1`), CASMI 2017 `unseen_all` `S5 noref = 0.6252` (`+0.0411` vs `W1`).

---

## 4. Phase 3: Production Wiring, 100% Stage Parity & Kaggle Deployment Readiness

Full verification record: [`wave2_listnet_verification.json`](wave2_listnet_verification.json).

### 4.1 100% Exact Top-25 Stage Parity (`enveda_natural_products`, 171 molecules)
Running actual production `pipeline/isomer_rank/stage.py` (`weights="wave2_listnet_v2clean"`, `--listnet-model`, `--e180-exclude-keys`, routed `s3_arm3` + `s2_neg` GLACIER) vs independent offline scoring:
- **`S5 twins`:** `171 / 171` (**`100.00%`** exact top-25 rank parity), `max_abs_score_diff = 0.00e+00` (`111.6 s`).
- **`S5 noref`:** `171 / 171` (**`100.00%`** exact top-25 rank parity), `max_abs_score_diff = 0.00e+00` (`43.1 s`).

### 4.2 End-to-End Wired Smoke on Competition `test.parquet` & Kaggle `2× Tesla T4` Budget
- **Stratified 12-molecule smoke** (`53` spectra across `[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `131,760` candidates, real `ranker_v2_clean.pt + sim67.pt + final30B.pt`, zero-store live CPU `s3_arm3.pt + s2_neg.pt` with Track 1 `simulate_missing_multi` `2.73×–2.92×` `features_of()` reuse, real `e180_only_keys.npy` filtering `1,830` synthetic candidate matches):
  - `submission.check(..., parse=True)`: **PASSED (`12/12` molecules, `0` fallbacks)** in `151.9 s` CPU (`ListNet` scoring took `0.03 s` for `1,200` shortlisted rows).
- **Kaggle `mass-spec-ranker` dataset size (`--omit-legacy-glacier`):** **`1.42 GiB`** total (`ranker_v2_clean.pt` + `sim67.pt` + `final30B.pt` + `s3_arm3.pt` + `s2_neg.pt` + `e180_only_keys.npy` + 3× RDKit wheels) — comfortably under the 20 GB limit.
- **Projected Kaggle `2× Tesla T4` 400-molecule runtime:** **`~20–30 minutes`** (vs 9–12 h GPU limit; `>18×` safety margin).

### 4.3 Ready-to-Run Kaggle Deployment Commands (Requires User Authorization — NOT Executed)
```bash
# 1. Stage code & ranker datasets locally (dry-run check)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py prepare \
  --variant wave2-listnet \
  --weights wave2_listnet_v2clean \
  --extra-ranker-file /home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/rankers/ranker_v2_mp50_35_15_clean/last.pt:ranker_v2_clean.pt \
  --glacier-pos-file /home/dean/mass-spec/build/glacier/s3_arm3.pt:s3_arm3.pt \
  --glacier-neg-file /home/dean/mass-spec/build/glacier/s2_neg.pt:s2_neg.pt \
  --omit-legacy-glacier \
  --e180-exclude-keys-file build/wave2_listnet/e180_only_keys.npy

# 2. Upload code & ranker datasets, then push & run private Kaggle T4x2 notebook (when authorized)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant wave2-listnet
.venv/bin/python -I pipeline/deploy/kaggle_upload.py ranker --variant wave2-listnet \
  --weights wave2_listnet_v2clean \
  --extra-ranker-file /home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/rankers/ranker_v2_mp50_35_15_clean/last.pt:ranker_v2_clean.pt \
  --glacier-pos-file /home/dean/mass-spec/build/glacier/s3_arm3.pt:s3_arm3.pt \
  --glacier-neg-file /home/dean/mass-spec/build/glacier/s2_neg.pt:s2_neg.pt \
  --omit-legacy-glacier \
  --e180-exclude-keys-file build/wave2_listnet/e180_only_keys.npy
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --variant wave2-listnet --gpu \
  --weights wave2_listnet_v2clean \
  --glacier-pos s3_arm3.pt --glacier-neg s2_neg.pt \
  --glacier-neg-mode adduct_energy --glacier-energy-match \
  --glacier-null-energy merge204060 --glacier-metric hybrid \
  --listnet-model wave2_listnet_v2clean --e180-exclude-keys e180_only_keys.npy
```
