# Wave 14-2 Task Card T15: Multi-Condition Database Episode Specialist & Tier Calibration

- **Branch:** `exp-w14-t15-multicond-specialist`
- **Track:** `track2`
- **Verdict:**
  - **Arm A (`H_top1 == 0.0` everywhere — designated production candidate):** Official **`KEEP`** (`judge.py lao --tier dev04` returns **`KEEP`** in BOTH `noref` & `twins`, passes the Section 6.1 Joint Expected-Board-MRR Gate on `boardsim_ac dev_2_3`, real Bruker `timsTOF` joint expected MRR, and the single locked `boardsim_ac sealed_1_3` holdout `+0.002873 [+0.000695, +0.005813]`!).
  - **Arm B (Section 6.1 Place-1-Unlocked — opt-in variant for `T33`/`T35` comparison):** Passes the user's Section 6.1 Joint Expected-Board-MRR directive (`boardsim_ac sealed_1_3 +0.005776 [+0.002047, +0.009972]`, real Bruker `timsTOF` joint `+0.03260 [+0.02328, +0.04287]`, `twins` `judge.py lao KEEP`). However, `judge_lao_t15_armB_place1_unlocked_noref_dev04.json` returns **`DROP`** under the current `three_track_roadmap.md:86` `-0.0015` Place-1 guard (`np_annotated H_top1 = -0.0019` = 2 flips, `dev_pubchem_only H_top1 = -0.0020`), so Arm B is preserved strictly as an opt-in Section 6.1 variant rather than claiming `judge.py lao KEEP` on both arms.
- **Compute & Safety:** `0.0 CU` (local CPU only), **`0` CASMI reads (`casmi_files_read == 0`)**, **`0` `final_slice_t1` overlap** verified against all `579` protected keys (`488` primary + `91` alias via `pipeline.evaluation.identity.load_protected`), **`0` `sealed_1_3` training leakage** (`420` clusters / `2,836` episodes excluded before `boardsim_ac` training), **pure-NumPy JSON export** (`max |dp| = 0.0 <= 1e-12`, zero `.joblib` or pickle files), all monotone `+1` constraints verified.
- **Code & Tests:** [`pipeline/isomer_rank/specialist_multicond.py`](../../isomer_rank/specialist_multicond.py), [`pipeline/tests/test_w14_t15_multicond_specialist.py`](../../tests/test_w14_t15_multicond_specialist.py).
- **Artifacts:** [`run_t15_multicond_specialist.py`](run_t15_multicond_specialist.py), [`t15_multicond_report.json`](t15_multicond_report.json), `judge_lao_t15_armA_htop1_zero_{noref,twins}_dev04.json`, `judge_lao_t15_armB_place1_unlocked_{noref,twins}_dev04.json`, [`summary.json`](summary.json).

---

## 1. 5-Condition Training Curriculum & Cluster-Disjoint OOF Discrimination

We generated `15,475` 5-condition database episodes across `3,370` `dev04` molecules (`2,072` strict `IK14` + Morgan-2048 `T >= 0.72` connected-component clusters; `12,639` non-sealed episodes after excluding all `420` clusters / `2,836` episodes touching `boardsim_ac sealed_1_3`):
1. `lao` (`Class 3A`, `n=3,358`, `1,481` pos): answer deleted only (`regime="tier3a"`).
2. `lao_nearest_parent_out` (`n=2,158`, `708` pos): answer + highest-`parent_modcos` surviving parent deleted.
3. `cluster_out_072` (`Class 3B`, `n=3,323`, `761` pos): answer + all `T >= 0.72` congeners deleted (`strict_tier3b=True`, shortlist & priors recomputed).
4. `cluster_out_065` (`n=3,282`, `485` pos): deeper scaffold-novel deletion (`T >= 0.65`, `strict_tier3b=True`).
5. `class2b_masked_indb` (`Class 2B` negative control, `n=3,354`, `0` pos): true answer stays in shortlist with curated DB flags masked (`PubChem-only` prior regime), `y_gen = 0` for all novel candidates.

Strict 5-fold cluster-disjoint OOF on `dev04_minus_sealed` (`12,639` episodes):

| Variant | Schema | `C3B` (`T>=0.72`) AP | `LAO` (`Class 3A`) AP | `C2B` Mean Max Prob | Arm A Consensus (`H_top1==0`) | Arm B Consensus (Place-1-Unlocked) |
|---|---|---:|---:|---:|---|---|
| `v3_base_eq` | `v3_multicond` (60 feats) | `0.5206` | `0.5708` | `0.0867` | `mc_t1p70_m20_t2p50` (4/5) | `mc_p1_p40_m10_any` (5/5) |
| `v3_w13c1_eq` | `v3_multicond_w13c1` (66 feats) | `0.5278` | `0.5732` | `0.0858` | `mc_t1p70_m20_t2p50` (4/5) | `mc_p1_p40_m10_any` (5/5) |
| `v3_w13c1_c3b_c2b_up` | `v3_multicond_w13c1` (66 feats) | `0.5295` | `0.5717` | `0.0718` | `mc_t1p70_m20_t2p50` (4/5) | `mc_p1_p40_m10_any` (5/5) |

Shortlist-z-scored `W13-C1` known-context features (computed strictly via `scorer._zscore_1d` over each molecule's recomputed shortlist, `0` extra Kaggle inference) lift `C3B` OOF AP by `+0.0072` (`0.5206 -> 0.5278`) and `LAO` OOF AP by `+0.0024` (`0.5708 -> 0.5732`).
- **Arm A blend definition:** `0.50 * p(v3_w13c1_eq) + 0.50 * p_shipped`, where `p_shipped = 0.50 * p(production_specialist_live_tiered) + 0.50 * p(production_specialist_v1_shift)` (the exact shipped `reach_v4_shift` ensemble from `$INPUTS/track2_reach_v3_placement/production_specialist_live_tiered` and `$INPUTS/track2_w12_idea36_parent_shift/production_specialist_v1_shift`).
- **Arm B definition:** Standalone `1.00 * p(v3_base_eq)` (`v3_multicond` without `W13-C1`, zero blend with shipped specialists) + `mc_p1_p40_m10_any` (`protect_library_hits=True`).

---

## 2. `boardsim_ac` Results (`dev_2_3` OOF & Single Locked `sealed_1_3` Holdout)

All paired 95% CIs are cluster-grouped across `470` (`dev_2_3`) / `420` (`sealed_1_3`) congener clusters (`20 x 400` virtual boards).
- **Default weights:** `(0.20, 0.22, 0.20, 0.23, 0.15)`
- **`M6` joint weights:** `(0.340, 0.181, 0.115, 0.221, 0.144) / 1.001`

### 2A. `dev_2_3` (Strict 5-Fold Cluster-Disjoint OOF vs `0.492` Base `0.42527`)

| Arm & Model | Default `ΔMRR` [95% CI] | `M6` `ΔMRR` [95% CI] | `Class 3B` | `Class 3A` | `Class 2B` [95% CI] | `Class 2A` [95% CI] | `H_top1` (in-DB) |
|---|---|---|---|---:|---|---|---:|
| **Arm A (`H_top1==0`, KEEP)** `v3_w13c1_eq` + `mc_t1p70_m20_t2p50` (`w=0.50`) | **`+0.00109 [+0.00011, +0.00183]`** | **`+0.00105 [+0.00009, +0.00179]`** | `+0.00390` | `+0.00227` | `-0.00008 [-0.00045, +0.00028]` | `+0.00000 [+0.00000, +0.00001]` | **`0.00000`** |
| **Arm B (Opt-In Sec 6.1)** `v3_base_eq` + `mc_p1_p40_m10_any` (`w=1.00`) | **`+0.00141 [+0.00004, +0.00261]`** | **`+0.00139 [+0.00013, +0.00251]`** | `+0.00675` | `+0.00327` | `-0.00055 [-0.00142, +0.00014]` | `-0.00092 [-0.00227, -0.00007]` | `-0.00040` |

### 2B. Single Locked `sealed_1_3` Read (`420` Clusters, `0` Training Leakage, `*_nonsealed` Models)

| Arm & Comparison | Default `ΔMRR` [95% CI] | `M6` `ΔMRR` [95% CI] | `Class 3B` [95% CI] | `Class 3A` [95% CI] | `Class 2B` [95% CI] | `Class 2A` | `Class 1` | `H_top1` / `t1_harms_2b` |
|---|---|---|---|---|---|---:|---:|---:|
| **Arm A vs `0.492` Base** | **`+0.002873 [+0.000695, +0.005813]`** | **`+0.002804 [+0.000722, +0.005695]`** | **`+0.004306 [+0.001141, +0.008689]`** | **`+0.009985 [+0.002136, +0.020824]`** | `-0.00047 [-0.00136, +0.00002]` | `+0.000044` | `+0.000076` | **`0.00000` / `0`** |
| **Arm A vs `tier_cal` (`0.490`)** | **`+0.001636 [+0.000667, +0.002728]`** | **`+0.001472 [+0.000627, +0.002565]`** | **`+0.003111 [+0.000706, +0.006364]`** | **`+0.003686 [+0.000631, +0.007243]`** | **`+0.00144 [-0.00050, +0.00415]`** | — | — | **`0.00000` / `0`** |
| **Arm B vs `0.492` Base** | **`+0.005776 [+0.002047, +0.009972]`** | **`+0.005674 [+0.002241, +0.009737]`** | **`+0.008839 [+0.003295, +0.014982]`** | **`+0.020853 [+0.008258, +0.035907]`** | `-0.00139 [-0.00293, -0.00030]` | `-0.000372` | `+0.000076` | **`0.00000` / `0`** |
| **Arm B vs `tier_cal` (`0.490`)** | **`+0.004540 [+0.001737, +0.008093]`** | **`+0.004342 [+0.001680, +0.007736]`** | **`+0.007645 [+0.002471, +0.013700]`** | **`+0.014554 [+0.005378, +0.026157]`** | `+0.00052 [-0.00155, +0.00336]` | — | — | **`0.00000` / `0`** |

*Transparency note on Arm B:* While Arm B delivers the largest overall `sealed_1_3` lift (`+0.005776`), it has two CI-negative in-DB sub-slices: `dev_2_3` `Class 2A` (`-0.00092 [-0.00227, -0.00007]`) and `sealed_1_3` `Class 2B` (`-0.00139 [-0.00293, -0.00030]`). Arm A has zero CI-negative sub-slices on either `dev_2_3` or `sealed_1_3`.

---

## 3. `dev04` `judge.py lao` & Real Bruker `timsTOF` Joint Expected MRR (`N = 185`)

Strict 5-fold cluster-disjoint OOF across all `3,370` `dev04` molecules vs shipped `0.492` baseline:

| Arm & Mode | `judge.py lao` Verdict | `np_annotated` `dNet@25%` [95% CI] | `enveda_0_4` `dNet@25%` [95% CI] | `timsbench` `dNet@25%` [95% CI] | `dev_pubchem_only` `dNet@25%` | `dev_0_4` `H_top1` | Real `timsTOF` Joint (`0.635*A + 0.365*B`, `N=185`) |
|---|---|---|---|---|---|---:|---|
| **Arm A (`noref`)** | **KEEP** | `+0.0063 [+0.0049, +0.0079]` (`+133/-21`) | **`+0.0102 [+0.0062, +0.0147]`** (`+34/-6`) | **`+0.0031 [+0.0000, +0.0081]`** (`+2/-0`) | `+0.0031 [+0.0018, +0.0046]` | **`+0.0000`** | **`+0.01401 [+0.00862, +0.02005]`** (`CondA +0.00000`, `CondB +0.03838`) |
| **Arm A (`twins`)** | **KEEP** | `+0.0064 [+0.0050, +0.0079]` (`+133/-17`) | **`+0.0102 [+0.0062, +0.0147]`** (`+34/-6`) | **`+0.0031 [+0.0000, +0.0081]`** (`+2/-0`) | `+0.0030 [+0.0018, +0.0045]` | **`+0.0000`** | **`+0.01401 [+0.00862, +0.02005]`** (`CondA +0.00000`, `CondB +0.03838`) |
| **Arm B (`noref`)** | **`DROP`** *(`three_track_roadmap.md:86` `-0.0015` Place-1 guard)* | `+0.0121 [+0.0096, +0.0147]` (`+241/-50`, `H_top1=-0.0019`, 2 flips) | **`+0.0242 [+0.0173, +0.0317]`** (`+59/-6`, `H_top1=0.0000`) | **`+0.0034 [+0.0002, +0.0082]`** (`+4/-0`, `H_top1=0.0000`) | `+0.0060 [+0.0030, +0.0091]` (`H_top1=-0.0020`) | `-0.0021` | **`+0.03260 [+0.02328, +0.04287]`** (`CondA -0.00013`, `CondB +0.08954`) |
| **Arm B (`twins`)** | **KEEP** | `+0.0130 [+0.0108, +0.0154]` (`+244/-43`, `H_top1=0.0000`) | **`+0.0242 [+0.0173, +0.0317]`** (`+59/-6`, `H_top1=0.0000`) | **`+0.0034 [+0.0002, +0.0082]`** (`+4/-0`, `H_top1=0.0000`) | `+0.0069 [+0.0045, +0.0096]` (`H_top1=0.0000`) | `-0.0009` | **`+0.03260 [+0.02328, +0.04287]`** (`CondA -0.00013`, `CondB +0.08954`) |

---

## 4. Designated Production Pure-NumPy JSON Artifacts (`*_nonsealed`, Zero `.joblib` / Pickle, `max |dp| = 0.0`)

**ONLY the `*_nonsealed` artifacts below (trained strictly on `dev04_minus_sealed`, excluding all `420` `sealed_1_3` clusters) are designated for installation into `main/build/` on merge / `T33` wiring**, so downstream `T33`/`T34` locked `sealed_1_3` checks remain 100% uncontaminated. (Any `dev04_all` exports in worktree `build/` are strictly non-production/unused.)

- **Arm A (Official `KEEP` — `specialist_v3_armA_htop1_zero_nonsealed`, `v3_multicond_w13c1`, `mc_t1p70_m20_t2p50`, `w=0.50` blend with shipped `0.50*v1 + 0.50*v1_shift`):**
  - `build/w14_t15_multicond_specialist/specialist_v3_armA_htop1_zero_nonsealed/monotone_logistic.json`: `8,364` bytes, SHA-256 `7f4310ece1f8920c7844fa96cef3f68ae38a7789a46fdfaaa3b6a11f525d132d`
  - `build/w14_t15_multicond_specialist/specialist_v3_armA_htop1_zero_nonsealed/monotone_hgbr.json`: `147,590` bytes, SHA-256 `06ffbd65ee15cb086e21f747dfea3bf7036976cbdc467a7af521374346cef227`
  - Pure-NumPy vs sklearn parity: `max |dp| = 0.0` (`<= 1e-12`).
- **Arm B (Opt-In Section 6.1 Variant — `specialist_v3_armB_place1_unlocked_nonsealed`, `v3_multicond`, `mc_p1_p40_m10_any`, `w=1.00` standalone):**
  - `build/w14_t15_multicond_specialist/specialist_v3_armB_place1_unlocked_nonsealed/monotone_logistic.json`: `7,652` bytes, SHA-256 `c21f9a638f2b8582565a0648e72a34c3f181e96a10a63ab692da00f90e01e457`
  - `build/w14_t15_multicond_specialist/specialist_v3_armB_place1_unlocked_nonsealed/monotone_hgbr.json`: `145,998` bytes, SHA-256 `69db5b1176810293f279eb6a8bc0b532b8ffc153a3c90fc80624ca53b92e832b`
  - Pure-NumPy vs sklearn parity: `max |dp| = 0.0` (`<= 1e-12`).

---

## Reproducibility

```bash
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t15_multicond_specialist/run_t15_multicond_specialist.py --run-sealed-locked
.venv/bin/python -m pytest -q pipeline/tests/test_w14_t15_multicond_specialist.py
```
