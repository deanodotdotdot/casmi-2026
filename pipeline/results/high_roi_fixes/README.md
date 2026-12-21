# High-ROI `0 CU` Pipeline Fixes (Branch `exp-high-roi-fixes`)

This report documents the implementation, dev-fold (`0–4`) ablation, ONE locked external check (`CASMI 2022 transfer` and `CASMI 2017`), and end-to-end live verification of three CPU-only (`0 CU`) pipeline fixes layered on top of the `0.473` public-board champion (`W1_t2 + FLARE`: `s3_arm3.pt` + `s2_neg.pt` + `flare_v1_last.pt` + `W1_t2` 3-checkpoint ranker).

All new behaviors are strictly opt-in behind CLI flags and notebook constants. Bare defaults remain bit-for-bit identical to `main` (`bb48c0e9`), and runtime modules carry zero `pipeline.results` imports.

## Executive Summary & Ship / Drop Verdict

| Fix | Locked Setting (Chosen Strictly on Dev Folds `0–4`) | Dev Folds `0–4` Key Gain (vs `B0`) | Locked `CASMI 2022` `key172 noref` (vs prev / vs `B0`) | Locked `CASMI 2022` `all_468 noref / twins` (vs prev) | Locked `CASMI 2017` `unseen_49 noref / twins` (vs prev) | Recommendation |
|---|---|---|---:|---:|---:|---|
| **Fix 1: Continuous library fusion + `K=3` + `e180` excl** | `--library-mode continuous --library-metric entropy --library-min-matched 3 --lib-weight 15.0 --lib-floor 0.75 --multi-adduct-bonus 0.0 --e180-exclude-keys e180_only_keys.npy` | `NP04 noref +0.0655`, `Env04 noref +0.0784`, `Flavonoids +0.1192`, `NP04 C1/C2 +0.0442`, `NP04 twins -0.0055` | **`+0.0167`** `[+0.0057, +0.0306]` (`12/0`) | **`+0.0151`** (`26/0`) / **`+0.0041`** (`21/7`) | `+0.0126` (`3/0`) / **`-0.0556`** (`3/6`, QTOF twins caveat) | **STRONG SHIP** |
| **Fix 2: Pre-shortlist `npflag` (`0.5×`) + `K=200` shortlist** | `--shortlist-size 200 --npflag-before-shortlist --npflag-shortlist-scale 0.5` | `PubNP04 +0.00234` `[+0.00047, +0.00525]`, `Dev04 +0.00193`, `PubOnly04 +0.00106` `[+0.00006, +0.00230]`, `+77/-0` Gate-4 | `+0.0002` `[-0.0002, +0.0007]` (`1/1`) | `+0.0007` (`5/5`) / `+0.0007` (`5/5`) (`pubchem_201 +0.0016`) | `+0.0005` (`1/2`) / `+0.0005` (`1/2`) | **MODEST SHIP (budget-permitting)** (`~93m / 540m` on `2× T4`; `--shortlist-size 150` is `~76m`) |
| **Fix 3: Formula stage (`ppm=15`, `timsTOF +1.45`, `window5_prior_ppm`, `top_high_mw=250`)** | `--ppm 15.0 --timstof-ppm-offset 1.45 --formula-rank-mode window5_prior_ppm --top-high-mw 250 --high-mw-threshold 500.0` | `NP Gate-3 98.54%→99.71%` (`Env 100.0%`), `GNPS Gate-3 96.85%→99.13%` (`+57/119` G2 misses), `S Top-1 12.5→27.0%`, `P Top-10 23.8→52.4%`, `Hal Top-10 65.1→81.7%` | **`+0.0045`** `[0.0000, +0.0116]` (`4/1`; `pos +0.0086`) | **`+0.0088`** `[+0.0022, +0.0174]` / **`+0.0091`** `[+0.0025, +0.0174]` (`F Top-1 +15.17%`, `G3 98.29→99.57%`) | `0.0000` (`0/0`; `F Top-1 +6.10%`, `0` QTOF shift) | **STRONG SHIP** |
| **Combined `+Fix 1 + Fix 2 + Fix 3` vs `B0`** | All three enabled | Live `Enveda 171`: `Gate-2/3/4 = 171/171 (100%)`, `nolib 0.8984`, `noref 0.8653` (`+0.0893` vs `B0`), `twins 0.9231` | **`+0.0214`** `[+0.0091, +0.0357]` (`17/2`; `pos +0.0291`, `neg +0.0133`) | **`+0.0246`** `[+0.0149, +0.0352]` / **`+0.0140`** `[+0.0026, +0.0257]` | `+0.0131` `[+0.0005, +0.0301]` / `-0.0551` | **SHIP Fix 1 + Fix 3 (+ Fix 2 if 93 min GPU time acceptable)** |

Honest caveats:
- **Fix 1 on QTOF library twins (`CASMI 2017`):** Continuous fusion with `w=15, floor=0.75, K=3, ma=0` trades `-0.0556` on `CASMI 2017` `unseen_49 twins` (an old, heavily library-duplicated QTOF dataset where hard cutoff promotion wins exact twins) in exchange for `+0.0126` on `CASMI 2017 unseen_49 noref`, `+0.0340` on `CASMI 2017 all_164 noref`, `+0.0167` on `CASMI 2022 key172`, `+0.0041` on `CASMI 2022 all_468 twins`, and `+0.0655` on Dev `NP04 noref`. On the competition's novel natural-product timsTOF test set (`noref`-dominated), `w=15, fl=0.75, K=3, ma=0` dominates the Pareto-strict setting (`w=20, fl=0.70, K=3, ma=0`) for every twin share from `0%` to `74%`. Both settings are wired via CLI flags.
- **Fix 2 external magnitude vs runtime:** On `CASMI 2022`, incremental Fix 2 gain is small (`+0.0002` `key172`, `+0.0016` `pubchem_201`, `+0.0009` `unseen_all`), because CASMI 2022 already has high baseline Gate-4 recall. On Dev folds `0–4`, `K200_npflagHALF` yields statistically significant gains on every slice (`+0.00193` `Dev04`, `+0.00234` `PubNP04`, `+0.00106` `PubOnly04`, `+77/-0` Gate-4 rescues) with zero PubChem-only harm, at `~93.4 min / 540 min` projected on Kaggle `2× T4` (vs `58.0 min` for `K=100`).

---

## 1. Fix 1: Continuous Library Fusion + `min_matched` + `e180`-Only Exclusion

### Root Cause & Implementation
Shipped `S5` hard library promotion (`--library-mode fragment_max --library-metric entropy --library-min-matched 2`, `cutoff=0.70`) promotes any candidate matching a reference spectrum above `0.70` ahead of all unpromoted candidates regardless of the `W1_t2 + FLARE` spectral ranker score. On Dev `NP04 noref`, regioisomer false positives lose `-0.0865` MRR relative to `nolib` (`-0.1102` on `Enveda noref`, `-0.1697` on flavonoids).

Runtime implementation (100% opt-in):
- Hardened `--library-mode continuous` (`score += lib_weight * max(0.0, lib_sim - lib_floor) + multi_adduct_bonus * max(0, n_adducts - 1)`) in `pipeline/isomer_rank/stage.py` and `pipeline/isomer_rank/score.py`, with strict CLI/API validation (`lib_weight >= 0`, `0 <= lib_floor <= 1`, `multi_adduct_bonus >= 0`, `library_min_matched >= 0`).
- Moved `load_excluded_keys` / `mask_excluded_keys` into torch-free pure-NumPy helpers in `pipeline/isomer_rank/score.py` (with `setrank.py` delegating to them) so `--e180-exclude-keys` works cleanly in `legacy`, `fragment_max`, `continuous`, and `listnet` modes.
- Wired `--library-mode`, `--library-metric`, `--no-library-cross-adduct`, `--library-min-matched`, `--lib-weight`, `--lib-floor`, `--multi-adduct-bonus`, and `--e180-exclude-keys` end-to-end through `pipeline/run.py`, `pipeline/submission.py`, `pipeline/deploy/kaggle_upload.py`, and `pipeline/deploy/notebook.py`.

### Dev Folds `0–4` Ablation (`N=3,370` Unseen, `W1_t2 + FLARE`, `0.00e+00` Cache Parity)
Full 118-config sweep saved in [`fix1_dev_ablation.json`](file:///home/dean/mass-spec-exp-high-roi-fixes/pipeline/results/high_roi_fixes/fix1_dev_ablation.json) and consolidated in [`high_roi_dev.json`](file:///home/dean/mass-spec-exp-high-roi-fixes/pipeline/results/high_roi_fixes/high_roi_dev.json).

| Config | `NP04 noref` | `NP04 twins` | `NP04 C1/C2` (`0.30T+0.70N`) | `Env04 noref` | `PubNP04 noref` | `Flavonoids noref` | `Dual-mode noref` | `Dev04 noref` | `Dev04 twins` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nolib` (reference ceiling on noref) | 0.74418 | 0.74418 | 0.74418 | 0.88412 | 0.71235 | 0.71942 | 0.75495 | 0.67525 | 0.67525 |
| **`B0`: `S5` hard `0.70, K=2`** | 0.65712 | 0.77892 | 0.69366 | 0.77199 | 0.63061 | 0.54973 | 0.63619 | 0.62594 | 0.68894 |
| **Pareto-strict:** `cont w=20, fl=0.70, K=3, e180, ma=0` | **0.70141** (`+0.04429`) | **0.78101** (`+0.00209`) | 0.72529 (`+0.03163`) | 0.83720 | 0.67014 | 0.61745 | 0.69281 | **0.65020** (`+0.02426`) | **0.68923** (`+0.00029`) |
| **Locked C1/C2 winner:** `cont w=15, fl=0.75, K=3, e180, ma=0` | **0.72259** (`+0.06547`) | 0.77345 (`-0.00547`) | **0.73785** (`+0.04419`) | **0.85039** (`+0.07840`) | **0.69275** (`+0.06214`) | **0.66896** (`+0.11923`) | **0.72209** (`+0.08590`) | **0.65964** (`+0.03370`) | 0.68475 (`-0.00419`) |
| Multi-adduct ablation: `cont w=15, fl=0.75, K=3, e180, ma=2` | 0.71749 (`-0.00510` vs `ma=0`) | 0.77417 | 0.73449 | 0.84345 | 0.68791 | 0.65833 | 0.71182 | 0.65808 | 0.68502 |

Key dev findings:
- **`multi_adduct_bonus=2.0` hurts `noref` (`-0.0051` on `NP04`, `-0.0106` on flavonoids)** because regioisomers match in multiple adducts too; locking `--multi-adduct-bonus 0.0` (while keeping the bare default at `2.0` for backward invariance) removes this regression.
- **`min_matched=3`** consistently beats `K=2` on both `twins` and `noref`.
- **`e180_only_keys.npy` (`180,650` synthetic keys, 100% present in `reference`)** removes `+0.00081` NP `noref` false promotions under hard `S5` and provides zero-downside library hygiene under continuous fusion.

---

## 2. Fix 2: `npflag_before_shortlist` + Shortlist Depth Expansion

### Root Cause & Implementation
Under `B0` (`K=100`, `npflag` applied after shortlist selection), 33 Public NP annotated molecules fall just outside the top-100 shortlist and never receive GLACIER, FLARE, fragment, loss, or analogue scoring. However, naively turning on full pre-shortlist `npflag` at `K=100` hurts `PubChem-only` molecules (`+0/-5` Gate-4 losses, `-0.00020` MRR on `PubOnly04`).

Runtime implementation (100% opt-in):
- Added `npflag_shortlist_scale` (float in `(0, 1]`, scaling `flag ** scale` strictly for pre-shortlist ordering while keeping full `flag` in final `prior`), `shortlist_size` (`>= 25`), and adaptive shortlist expansion (`shortlist_adaptive_threshold`, `shortlist_large_size`) across `pipeline/isomer_rank/{shortlist,combiner,stage}.py`, `pipeline/run.py`, `pipeline/submission.py`, `pipeline/deploy/kaggle_upload.py`, and `pipeline/deploy/notebook.py`.
- Confirmed GLACIER, FLARE, frag, loss, and ana all score the expanded shortlist cleanly while preserving `keep=100` and `ranked/v4` output contracts.

### Dev Folds `0–4` Gate-4 & Live Downstream `W1_t2 + FLARE` Ablation (`N=3,370`)
Saved in [`fix2_gate4_ablation.json`](file:///home/dean/mass-spec-exp-high-roi-fixes/pipeline/results/high_roi_fixes/fix2_gate4_ablation.json) and [`fix2_downstream_dev.json`](file:///home/dean/mass-spec-exp-high-roi-fixes/pipeline/results/high_roi_fixes/fix2_downstream_dev.json) (live CPU `s3_arm3.pt`, `s2_neg.pt`, `flare_v1_last.pt`, `frag_water`, `loss`, `ana` on all 86 Gate-4 transition molecules + 60 non-transition stability molecules; `B0` parity `143/146`).

| Variant | `PubNP04` Gate-4 | `Dev04` Gate-4 (`Ann / Pub` gain/loss) | `PubNP04` ΔMRR `[95% CI]` | `Dev04` ΔMRR `[95% CI]` | `Ann04` ΔMRR | `PubOnly04` ΔMRR `[95% CI]` | Shortlist Mult | Projected Kaggle `2× T4` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `B0` (`K=100`, `npflag=OFF`) | 94.43% | 87.57% (`0/0` / `0/0`) | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 1.00× | 58.0 min |
| `K100_npflagON` | 95.74% | 88.04% (`+21/-0` / `+0/-5`) | +0.00190 `[+0.00024, +0.00471]` | +0.00093 `[+0.00018, +0.00194]` | +0.00113 | **-0.00020** `[-0.00051, 0.00000]` | 1.00× | 58.0 min |
| `K150_npflagOFF` | 95.85% | 89.05% (`+46/-0` / `+4/-0`) | +0.00053 `[+0.00007, +0.00112]` | +0.00144 `[+0.00050, +0.00266]` | +0.00144 | +0.00149 `[-0.00008, +0.00406]` | 1.49× | 75.8 min |
| `K150_npflagHALF` | 96.21% | 89.17% (`+51/-0` / `+3/-0`) | +0.00195 `[+0.00029, +0.00483]` | +0.00167 `[+0.00061, +0.00299]` | +0.00187 | +0.00050 `[-0.00017, +0.00148]` | 1.49× | 75.8 min |
| `K200_npflagOFF` | 96.33% | 89.70% (`+64/-0` / `+8/-0`) | +0.00195 `[+0.00028, +0.00478]` | +0.00198 `[+0.00088, +0.00335]` | +0.00196 | +0.00208 `[+0.00025, +0.00466]` | 1.98× | 93.4 min |
| **`K200_npflagHALF` (locked)** | **96.68%** | **89.85% (`+70/-0` / `+7/-0`)** | **+0.00234** `[+0.00047, +0.00525]` | **+0.00193** `[+0.00085, +0.00326]` | **+0.00208** | **+0.00106** `[+0.00006, +0.00230]` | 1.98× | **93.4 min** |
| `Adapt_100_200_gt500_npflagHALF` | 96.68% | 89.61% (`+62/-0` / `+7/-0`) | +0.00234 `[+0.00044, +0.00532]` | +0.00163 `[+0.00069, +0.00283]` | +0.00173 | +0.00106 `[+0.00009, +0.00230]` | 1.90× | 90.3 min |

`K200_npflagHALF` (`--shortlist-size 200 --npflag-before-shortlist --npflag-shortlist-scale 0.5`) was locked on dev folds `0–4` as the only setting combining peak `PubNP04` gain (`+0.00234`), zero Gate-4 losses (`+77/-0`), and strictly positive 95% CIs across every slice including `PubChem-only` (`+0.00106`).

---

## 3. Fix 3: Formula Stage Fixes (High-MW Cap, timsTOF Calibration, `P/S/Hal` `formula_rank` Fix)

### Root Cause of `P/S/Hal` Collapse in `pipeline/formula_rank/stage.py`
Inspection of `pipeline/formula_rank/stage.py` (`score_molecule`) identified the exact mathematical cause of the `0.0% P / 12.5% S / 21.8% Hal` Top-1 collapse:
1. **Dalton-bin chance-rate bug (`chance`):** The legacy null hit probability counts all valid subformulas in the *entire* nominal 1-Da bin (`len(valid_at_nominal_mass) * 2 * tol / 1.0`). Heteroatom formulas (`P`, `S`, `Cl`, `Br`, `F`, `I`) have huge negative mass defects compared to `CHNO` hydrocarbons of the same nominal mass, yet their valid subformulas occupy a **higher** number of discrete elemental combinations per nominal Da while sitting far from the `CHNO` mass-defect cluster. Using a 1-Da global bin inflates `p_chance` for `P/S/Hal` formulas by `2–10×` relative to the actual local subformula density near each peak `m/z`, systematically subtracting `~0.5–2.0` log-likelihood units per peak from true `P/S/Hal` formulas.
2. **Missing MS1 precursor ppm evidence:** Legacy `formula_rank` ignores MS1 precursor mass error completely inside `llr`, so widening enumeration from `±10 ppm` to `±15 ppm` drops Enveda Top-1 from `131/168` to `118/168` under legacy Dalton scoring.

### Principled Opt-In Fixes Implemented
1. **Fix 3a — High-MW formula cap (`pipeline/formula_to_isomer/stage.py`):** Added `--top-high-mw 250 --high-mw-threshold 500.0` (raising the `cut="share"` formula ceiling from `100` to `250` only for molecules with neutral mass `>= 500 Da`). On Dev folds `0–4`, this rescues `100%` of `>= 500 Da` NP Gate-3 misses (`96.62% → 100.00%`, `+7` NP / `+10` Dev rescues) at only `+0.95%` candidates (`0%` overhead below `500 Da`).
2. **Fix 3b — Instrument-gated timsTOF precursor calibration (`pipeline/formula/stage.py`):** Added `--ppm 15.0 --timstof-ppm-offset 1.45`. Applies `corrected_mz = measured_mz / (1.0 + offset_ppm * 1e-6)` **strictly** when `"timstof" in str(instrument_type).lower()`, computing decimal precision strictly on raw unshifted `precursor_mz` and leaving Orbitrap/QTOF spectra bit-for-bit untouched.
   - Sign check on Dev folds `0–4` (`offset = 0.0 → +1.45 ppm`): `Enveda` median signed ppm `+1.565 → +0.106` (`|ppm| 1.714 → 0.951`), `TIMS Bench` `+1.385 → -0.070`, `GNPS` `+1.473 → -0.007`, `Public NP` (non-timsTOF) `-0.011 → -0.011` (exact `0.000` change).
3. **Fix 3c — Local mass-defect null window + mild density prior + flat-top MS1 ppm penalty (`pipeline/formula_rank/stage.py`):** Added `--formula-rank-mode window5_prior_ppm`:
   - Replaces the 1-Da nominal bin with a local `±5 × tol` mass-defect window (`chance_window=5.0`) around each observed fragment peak `m/z`,
   - Adds a mild log-subformula-count density prior (`-0.12 * log(n_ions)`),
   - Adds a capped flat-top MS1 precursor penalty (`-min(0.50, 0.03 * max(0, |ppm| - 3.0))`), preserving zero penalty within `±3 ppm` while suppressing distant `10–15 ppm` false formulas.

### Dev Folds `0–4` Results (`fix3_dev_ablation.json`, `fix3c_full_dev_ablation.json`, `fix3_combined_dev.json`)

| Config | `Env Top-1 / G3` | `PNP Top-1 / G3` | `GNPS Top-1 / G3` | `CHO / CHNO Top-1` | `P Top-1 / Top-10` | `S Top-1 / Top-10` | `Hal Top-1 / Top-10` | `>=500 Da Top-1` | `GNPS G2-miss Rescued (of 119)` | Candidate Mult (`NP04`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` (`ppm=10, off=0, legacy, top=100`) | 78.0% / 98.81% | 62.9% / 99.29% | 42.1% / 96.85% | 56.4% / 54.9% | 0.0% / 23.8% | 12.5% / 50.0% | 21.8% / 65.1% | 31.7% | 0 / 119 | 1.00× |
| `ppm=15, off=1.45, legacy` (Dalton) | 70.2% / 98.81% | — | — | — | — | — | — | — | 60 / 119 | 1.10× |
| **`Locked Fix 3` (`ppm=15, off=1.45, window5_prior_ppm, hmw=250`)** | **84.5% / 100.00%** | **73.7% / 99.64%** | **50.0% / 99.13%** | **65.3% / 63.8%** | **4.8% / 52.4%** | **27.0% / 80.5%** | **23.4% / 81.7%** | **42.8%** | **57 / 119** | **0.99×** (`1.03×` on Enveda) |

Crucially, pairing `ppm=15` + `timstof_ppm_offset=1.45` with `window5_prior_ppm` produces **zero** Top-1 regression on `Enveda` (`142/168 → 142/168`) and `TIMS Bench` (`16/17 → 16/17`), rescues both Enveda `Cl`/`Cl2` Gate-3 misses (`168/168 = 100.0%`), lifts `CHO`/`CHNO` Top-1 by `+8.9%`, cuts NP Gate-3 misses by 80% and GNPS Gate-3 misses by 72%, and keeps candidate counts at `0.99×` baseline.

---

## 4. ONE Locked External Check (`CASMI 2022 transfer` & `CASMI 2017`)

Run ONCE via [`eval_high_roi_external.py`](file:///home/dean/mass-spec-exp-high-roi-fixes/pipeline/results/high_roi_fixes/scripts/eval_high_roi_external.py) using 100% real production stages (`formula`, `formula_rank`, `formula_to_isomer`, `isomer_rank` with `W1_t2 + s3_arm3.pt + s2_neg.pt + flare_v1_last.pt`) and ONLY parameters locked strictly on dev folds `0–4`. Full results in [`high_roi_external.json`](file:///home/dean/mass-spec-exp-high-roi-fixes/pipeline/results/high_roi_fixes/high_roi_external.json).

### Orbitrap / QTOF Calibration Safety & Formula Diagnostics
- **`CASMI 2022 transfer` (468 Orbitrap, 1,384 spectra):** `spectra_timstof_calibrated = 0` (100% Orbitrap-safe).
  - Formula Gate-2: `467/468 (99.79%) → 467/468 (99.79%)`
  - Formula Gate-3: **`460/468 (98.29%) → 466/468 (99.57%)`** (6 of 7 reachable misses rescued!)
  - Formula Top-1: **`284/468 (60.68%) → 355/468 (75.85%)`** (**`+15.17%`**, `+71` molecules!)
  - Formula Top-10: **`438/468 (93.59%) → 449/468 (95.94%)`**
- **`CASMI 2017` (164 QTOF, 236 spectra):** `spectra_timstof_calibrated = 0` (100% QTOF-safe).
  - Formula Gate-3: `163/164 (99.39%) → 163/164 (99.39%)`
  - Formula Top-1: **`112/164 (68.29%) → 122/164 (74.39%)`** (**`+6.10%`**, `+10` molecules!)

### `CASMI 2022 transfer` (468 Molecules) — Step-by-Step Paired MRR@25 (`10,000` Bootstrap 95% CIs)

| Comparison | `key172 noref` (`N=172`) | `key172 pos` (`N=90`) | `key172 neg` (`N=80`) | `pubchem_201 noref` (`N=201`) | `unseen_all noref` (`N=396`) | `all_468 noref` (`N=468`) | `all_468 twins` (`N=468`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`B0` (`0.473` Champion, hard `S5 0.70 K=2`)** | 0.5500 | 0.5329 | 0.5704 | 0.3481 | 0.4585 | 0.4979 | 0.5169 |
| **Incremental `+Fix 1` vs `B0`** | **+0.0167** `[+0.0057, +0.0306]` (`12/0`) | +0.0205 (`9/0`) | +0.0129 (`3/0`) | +0.0075 (`5/0`) | **+0.0136** `[+0.0066, +0.0219]` (`19/0`) | **+0.0151** `[+0.0084, +0.0227]` (`26/0`) | +0.0041 `[-0.0047, +0.0130]` (`21/7`) |
| **Incremental `+Fix 1+2` vs `+Fix 1`** | +0.0002 `[-0.0002, +0.0007]` (`1/1`) | 0.0000 (`0/0`) | +0.0004 (`1/1`) | +0.0016 `[-0.0007, +0.0049]` (`4/4`) | +0.0009 `[-0.0003, +0.0025]` (`5/5`) | +0.0007 `[-0.0003, +0.0021]` (`5/5`) | +0.0007 `[-0.0003, +0.0021]` (`5/5`) |
| **Incremental `+Fix 1+2+3` vs `+Fix 1+2`** | **+0.0045** `[0.0000, +0.0116]` (`4/1`) | +0.0086 (`3/0`) | 0.0000 (`1/1`) | +0.0058 `[-0.0026, +0.0164]` (`5/11`) | **+0.0050** `[+0.0001, +0.0112]` (`10/12`) | **+0.0088** `[+0.0022, +0.0174]` (`14/13`) | **+0.0091** `[+0.0025, +0.0174]` (`14/13`) |
| **Cumulative `+Fix 1+2+3` vs `B0`** | **0.5714 (+0.0214)** `[+0.0091, +0.0357]` (`17/2`) | **0.5620 (+0.0291)** `[+0.0110, +0.0514]` | **0.5837 (+0.0133)** `[+0.0002, +0.0340]` | **0.3630 (+0.0149)** `[+0.0028, +0.0296]` | **0.4780 (+0.0195)** `[+0.0105, +0.0295]` | **0.5226 (+0.0246)** `[+0.0149, +0.0352]` | **0.5308 (+0.0140)** `[+0.0026, +0.0257]` |

Under `nolib`, cumulative `+Fix 1+2+3` vs `B0` gains **`+0.0047`** `[+0.0002, +0.0119]` on `key172` (`0.5709 → 0.5756`), **`+0.0059`** `[+0.0006, +0.0124]` on `unseen_all`, and **`+0.0095`** `[+0.0028, +0.0182]` on `all_468`.

### `CASMI 2017` (164 QTOF Molecules) — Step-by-Step Paired MRR@25

| Comparison | `unseen_49 nolib` | `unseen_49 noref` | `unseen_49 twins` | `all_164 noref` | `all_164 twins` |
|---|---:|---:|---:|---:|---:|
| **`B0`** | 0.6368 | 0.6089 | 0.6885 | 0.6532 | 0.7696 |
| **Incremental `+Fix 1` vs `B0`** | 0.0000 | **+0.0126** `[0.0000, +0.0282]` (`3/0`) | **-0.0556** `[-0.1157, -0.0034]` (`3/6`) | **+0.0340** `[+0.0167, +0.0548]` (`17/0`) | **-0.0561** `[-0.0947, -0.0200]` (`11/19`) |
| **Incremental `+Fix 1+2` vs `+Fix 1`** | +0.0005 (`1/2`) | +0.0005 (`1/2`) | +0.0005 (`1/2`) | -0.0002 (`1/4`) | -0.0005 (`1/5`) |
| **Incremental `+Fix 1+2+3` vs `+Fix 1+2`** | 0.0000 (`0/0`) | 0.0000 (`0/0`) | 0.0000 (`0/0`) | 0.0000 (`0/0`) | 0.0000 (`0/0`) |
| **Cumulative `+Fix 1+2+3` vs `B0`** | 0.6373 (+0.0005) | **0.6220 (+0.0131)** `[+0.0005, +0.0301]` | 0.6334 (-0.0551) | **0.6869 (+0.0338)** `[+0.0164, +0.0539]` | 0.7130 (-0.0565) |

---

## 5. End-to-End Live Verification & Hygiene (`high_roi_verification.json`)

Executed via [`verify_high_roi_stage.py`](file:///home/dean/mass-spec-exp-high-roi-fixes/pipeline/results/high_roi_fixes/scripts/verify_high_roi_stage.py) -> [`high_roi_verification.json`](file:///home/dean/mass-spec-exp-high-roi-fixes/pipeline/results/high_roi_fixes/high_roi_verification.json):

1. **Live `pipeline/run.py` on `Enveda 171` (all 171 active/unseen timsTOF molecules, 432 spectra):**
   - `432 / 432` spectra timsTOF-calibrated (`+1.45 ppm` removed), `0` fallbacks, `0` NaN scores, `np_source = candidates_column` (`from_precomputed = 850,949`, `computed_rdkit = 0`), `1,691` `e180`-only synthetic library candidates excluded.
   - **Gate-2:** `171 / 171 (100.0%)` | **Gate-3 (formula & key):** **`171 / 171 (100.0%)`** (both Cl/Cl2 misses rescued) | **Gate-4 shortlist:** **`171 / 171 (100.0%)`** | **Formula Top-1:** **`145 / 171 (84.80%)`**.
   - **Leak-free (`analogue_hide` active) MRR@25:** `nolib = 0.89838` (`144/171` Top-1, `+0.01222` over `B0` `0.88616`), **`noref = 0.86525`** (`134/171` Top-1, **`+0.08926`** over `B0` hard `S5` `0.77599`), `twins = 0.92313` (`152/171` Top-1 vs `B0` `0.92569`).
2. **Live Fast Kaggle `12/400` `test.parquet` Commit-Smoke Dry Run (`notebook.py` + `submission.py` + `submission.check(parse=True)`):**
   - `12 / 400` stratified molecules (`43` spectra) -> `400`-row padded `submission.csv`: `submission.check(parse=True)` **PASSED** on both 12-row and 400-row CSVs.
   - `0` fallbacks, `0` NaNs (`score` and `spectral`), `43 / 43` timsTOF spectra calibrated, `np_source = candidates_column` (`129,968` precomputed, `0` RDKit calls), `1,232` `e180` candidates excluded, `2,400 / 2,400` shortlisted rows scored by `FLARE` (`0` unsimulable) and routed `GLACIER` (`s3_arm3.pt` + `s2_neg.pt`). End-to-end CPU time: `167.05 s`.
3. **Isolated `code.zip` Import Check:**
   - Built via `kaggle_upload.code_dir()`: `150` files, `0` files under `pipeline/results/`, clean isolated import of all runtime stage modules (`pipeline.run`, `pipeline.submission`, `pipeline.formula.stage`, `pipeline.formula_rank.stage`, `pipeline.formula_to_isomer.stage`, `pipeline.isomer_rank.stage`, `pipeline.flare.scorer`).

---

## 6. Exact CLI Invocations (Not Executed on Kaggle — Ready for Integrator)

### `pipeline/deploy/kaggle_upload.py` (Winning `W1_t2 + FLARE + Fix 1 + Fix 2 + Fix 3` Stack)

```bash
# 1. Stage / upload ranker dataset (bundles e180_only_keys.npy + s3_arm3 + s2_neg + flare + index_np_score.npy)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py prepare \
  --variant high-roi-fixes \
  --weights ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable \
  --index-np-score-file /home/dean/mass-spec/build/formula_to_isomer/index/index_np_score.npy \
  --glacier-pos-file /home/dean/mass-spec/build/glacier/s3_arm3.pt:s3_arm3.pt \
  --glacier-neg-file /home/dean/mass-spec/build/glacier/s2_neg.pt:s2_neg.pt \
  --omit-legacy-glacier \
  --flare-file /home/dean/mass-spec/build/flare/flare_v1_last.pt:flare.pt \
  --e180-exclude-keys-file /home/dean/mass-spec-exp-wave2-listnet/build/wave2_listnet/e180_only_keys.npy:e180_only_keys.npy

# 2. Notebook invocation (omit Fix 2 flags to stay at 58 min on 2x T4, or pass --shortlist-size 150 for 76 min)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook \
  --variant high-roi-fixes --gpu --commit-smoke-n 12 \
  --weights ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable \
  --glacier-pos s3_arm3.pt --glacier-pos-instrument timsTOF \
  --glacier-neg s2_neg.pt --glacier-neg-instrument timsTOF --glacier-neg-mode adduct_energy \
  --glacier-energy-match --glacier-null-energy merge204060 --glacier-merge-mode bpi \
  --glacier-metric hybrid --glacier-entropy-weight 0.5 \
  --flare flare.pt --flare-weight 0.50 --flare-scale 1.7380 --flare-renorm 1.1110 --flare-mode combined \
  --library-mode continuous --library-metric entropy --library-min-matched 3 \
  --lib-weight 15.0 --lib-floor 0.75 --multi-adduct-bonus 0.0 \
  --e180-exclude-keys e180_only_keys.npy \
  --shortlist-size 200 --npflag-before-shortlist --npflag-shortlist-scale 0.5 \
  --ppm 15.0 --timstof-ppm-offset 1.45 --formula-rank-mode window5_prior_ppm \
  --top-high-mw 250 --high-mw-threshold 500.0
```

(For the Pareto-strict Fix 1 alternative on twin-heavy libraries, replace `--lib-weight 15.0 --lib-floor 0.75` with `--lib-weight 20.0 --lib-floor 0.70`.)
