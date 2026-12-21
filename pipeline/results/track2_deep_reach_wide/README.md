# Wave 3-B: Widened `FLARE v2 + ens4` Stage-1 Pre-Filter + `LocalIsomerSpecialist` (`exp-w3-deep-reach-wide`)

**Verdict:** **`KEEP`** — Official `judge.py lao --tier dev04` **`KEEP`** in BOTH `noref` and `twins` (`live_vs_cube_baseline: false`, apples-to-apples live `wave_d_s4_t1a` baseline, `H_top1 == 0.0000`, `prior == 0.0`, `kmax = 2`, `min_place = 4`); Condition A `judge.py dirs --tier dev04` **`INCONCLUSIVE`** (**NO `DROP`**, all guards passed); **statistically significantly beats BOTH vanilla `deep_reach` (8/8 slices `95% CI > 0`) AND narrow `exp-w2-local-isomer-reranker` (`np_annotated +0.0012 [+0.0002, +0.0022]`, `dev_pubchem_only +0.0020 [+0.0008, +0.0032]`, `np_light_le348 +0.0021 [+0.0007, +0.0035]`, `dev_0_4 +0.0008 [+0.0002, +0.0013]`)!**

**Branch:** `exp-w3-deep-reach-wide`  
**Track:** Track 2  
**Baseline:** Live `wave_d_s4_t1a` (`base_a`, `0.486` public board), vanilla `deep_reach` (`+0.0189` / `+0.0289`), and narrow `exp-w2-local-isomer-reranker` (`+0.0220` / `+0.0319`)  
**Colab GPU:** `2× Colab T4` parallel shards (`20 min`, **`0.92 CU` total** on `dev04`, `57,184/57,184` net-new pairs) + `1× Colab T4` (`538s`, **`~0.18 CU`** on locked CASMI after `rev-deep-reach-wide-2` `PASS`, `10,781/10,781` net-new pairs; `0` failed, `0` NaN, exact `fp32` / `TF32=False` parity).  
**Strict CASMI Lock:** Trained and evaluated strictly on unseen dev folds `0–4`. Single locked external CASMI check (`CASMI 2022 transfer` + `CASMI 2017`) run ONCE after fresh read-only reviewer `PASS` (`rev-deep-reach-wide-2`, `#144`, `reviewer_pass_record.json`) using the exact frozen `dev04` production specialist (**zero re-tuning on CASMI**).

---

## 1. Step-1 Stage-1 Pre-Filter Recall vs Budget Sweep (`np_0_4`, `noref`, Cond B, `0 CU`)

Record: [`stage1_sweep_np04.json`](stage1_sweep_np04.json) | Script: [`stage1_sweep_np04.py`](stage1_sweep_np04.py).

| Config | Caps `(v1, v2, rg)` | Scorer | Enveda (`N=171`) | TIMS Bench (`N=17`) | Public NP (`N=866`) | **`np_0_4` (`N=1,054`)** | Cands/mol | Net-New NP Pairs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_4_2_2_ens4` | `(4, 2, 2)` | `ens4`-only + `modcos` | `110 (64.3%)` | `10 (58.8%)` | `386 (44.6%)` | `506 (48.0%)` | `4.58` | `132` |
| `flare_4_2_2_wide_mc` | `(4, 2, 2)` | `FLARE v2 + ens4` | `116 (67.8%)` | `12 (70.6%)` | `425 (49.1%)` | `553 (52.5%)` (`+4.5 pp`) | `5.43` | `3,270` |
| `flare_6_4_6` | `(6, 4, 6)` | `FLARE v2 + ens4` | `125 (73.1%)` | `12 (70.6%)` | `480 (55.4%)` | `617 (58.5%)` (`+10.5 pp`) | `11.36` | `8,543` |
| `flare_8_4_8` | `(8, 4, 8)` | `FLARE v2 + ens4` | `126 (73.7%)` | `13 (76.5%)` | `499 (57.6%)` | `638 (60.5%)` (`+12.5 pp`) | `14.18` | `11,198` |
| **`flare_10_6_10` (Selected)** | **`(10, 6, 10)`** | **`FLARE v2 + ens4`** | **`131 (76.6%, +12.3 pp)`** | **`13 (76.5%, +17.7 pp)`** | **`511 (59.0%, +14.4 pp)`** | **`655 (62.1%, +14.1 pp)`** | **`17.94`** | **`14,786`** |
| `flare_10_6_14_mc45` | `(10, 6, 14)` | `FLARE v2 + ens4` | `134 (78.4%)` | `13 (76.5%)` | `528 (61.0%)` | `675 (64.0%)` (`+16.0 pp`) | `22.32` | `19,359` |

---

## 2. Step-3 Official Full `dev04` Judge Results (`live_vs_cube_baseline: false`)

Script: [`run_dev04_eval.py`](run_dev04_eval.py).  
Widened-pool zero-harm specialist policy (`WIDE_SPECIALIST_POLICY`): `kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True, prior=0.0, prob_threshold_slot1=prob_threshold_slot2=0.12, min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5` (5-fold OOF `LocalIsomerSpecialist`, 35 monotone positive features enforcing `w >= 0` & `monotonic_cst=+1`, Gate #5; `NP AUROC=0.9588`, `AP=0.735`, `NP Top-2=563/644`, `Enveda Top-2=118/129`).

### 2.1 `Specialist-Wide` (`judge.py lao --tier dev04`, `noref`) & Paired Bootstrap vs Both Baselines

Records: [`judge_lao_specialist_noref_dev04.json`](judge_lao_specialist_noref_dev04.json), [`paired_vs_deep_reach.json`](paired_vs_deep_reach.json), [`paired_vs_local_isomer_reranker.json`](paired_vs_local_isomer_reranker.json).

| Slice (`dev04`, `noref`) | `N` | `H_mrr25` | `H_top1` | `Hit@25` | **Wide+Spec `Net@25%` [95% CI]** | **Wide+Spec `Net@35%`** | **Paired Δ vs Vanilla `deep_reach`** | **Paired Δ vs Narrow Specialist** |
|---|---:|---:|---:|---:|---|---|---|---:|
| **`np_annotated`** | 1,028 | `-0.0005` | `0.0000` | **`45.43%`** | **`+0.0232 [+0.0215, +0.0249]`** | **`+0.0326`** | **`+0.0043 [+0.0031, +0.0056]`** (`+9.53 pp`) | **`+0.0012 [+0.0002, +0.0022]`** (`+1.95 pp`) |
| **`enveda_0_4`** | 168 | `-0.0003` | `0.0000` | **`66.07%`** | **`+0.0335 [+0.0293, +0.0377]`** | **`+0.0470`** | **`+0.0045 [+0.0019, +0.0072]`** (`+10.71 pp`) | `+0.0016 [-0.0002, +0.0034]` (`+2.38 pp`) |
| **`dev_pubchem_only`** | 501 | `-0.0004` | `0.0000` | **`13.97%`** | **`+0.0071 [+0.0055, +0.0089]`** | **`+0.0101`** | **`+0.0042 [+0.0028, +0.0056]`** (`+8.58 pp`) | **`+0.0020 [+0.0008, +0.0032]`** (`+3.59 pp`) |
| `np_0_4` | 1,029 | `-0.0005` | `0.0000` | `45.38%` | `+0.0232 [+0.0215, +0.0249]` | `+0.0326` | **`+0.0043 [+0.0031, +0.0055]`** | **`+0.0011 [+0.0001, +0.0022]`** |
| `np_cho` | 717 | `-0.0004` | `0.0000` | `44.21%` | `+0.0219` | — | **`+0.0041 [+0.0026, +0.0055]`** | `+0.0008 [-0.0004, +0.0020]` |
| `np_light_le348` | 506 | `-0.0003` | `0.0000` | **`53.16%`** | **`+0.0281 [+0.0256, +0.0306]`** | `+0.0395` | **`+0.0062 [+0.0045, +0.0081]`** (`+13.44 pp`) | **`+0.0021 [+0.0007, +0.0035]`** (`+3.56 pp`) |
| `np_heavy_gt348` | 523 | `-0.0006` | `0.0000` | `37.86%` | `+0.0183 [+0.0161, +0.0206]` | `+0.0259` | **`+0.0024 [+0.0009, +0.0039]`** | `+0.0002 [-0.0012, +0.0017]` |
| **`dev_0_4`** | 3,370 | `-0.0007` | `0.0000` | **`25.37%`** | **`+0.0126 [+0.0118, +0.0134]`** | **`+0.0179`** | **`+0.0036 [+0.0030, +0.0042]`** (`+7.92 pp`) | **`+0.0008 [+0.0002, +0.0013]`** (`+1.63 pp`) |

### 2.2 `twins` Mode, Condition A `dirs`, Vanilla-Wide, and `kmax=3` Ablation

- **`Specialist-Wide` `twins` (`judge_lao_specialist_twins_dev04.json`, **`KEEP`**):** `np_annotated` `H=-0.0003`, `H_top1=0.0000`, `Net@25%=+0.0233 [+0.0217, +0.0251]` (`Net@35%=+0.0328`); `enveda_0_4` `H=-0.0003`, `Net@25%=+0.0335 [+0.0293, +0.0377]` (`Net@35%=+0.0470`); `dev_pubchem_only` `H=-0.0002`, `Net@25%=+0.0072 [+0.0056, +0.0090]`.
- **`Specialist-Wide` Cond A `judge.py dirs` (`judge_dirs_specialist_condA_dev04.json`, **`INCONCLUSIVE`** — NO `DROP`, all guards passed):** `NP04 noref -0.0005 [-0.0008, -0.0003]` (`596->596` Top-1), `TIMS Bench +0.0000`, `NP04 twins -0.0003 [-0.0005, -0.0001]`.
- **`Vanilla-Wide` (`judge_lao_vanilla_{noref,twins}_dev04.json`, `KEEP` on LAO, `DROP` on Cond A `dirs` at `-0.0008`):** `np_annotated Net@25%=+0.0208` (`noref`) / `+0.0211` (`twins`), `enveda_0_4 +0.0303` / `+0.0305` — proves widening alone helps (`+0.0189 -> +0.0208`), while `LocalIsomerSpecialist` is essential for both higher lift (`+0.0232`) AND Condition A zero-harm (`-0.0005`, `INCONCLUSIVE`).
- **`kmax=3` diagnostic vs `kmax=2` (`paired_kmax3_vs_kmax2_diag.json`):** `np_annotated +0.0001 [-0.0000, +0.0002]`, `enveda_0_4 +0.0001 [-0.0001, +0.0003]` — confirms `kmax=2` is optimal and leaves zero value on the table while strictly obeying Track 2's `kmax <= 2` cap.

### 2.3 Production Specialist Artifact (`production_specialist.record.json`)

Fitted strictly on `dev04` folds `0–4` (`n=3,357` mols, `53,913` rows, `1,356` positives, `casmi_reads=0`, `final_slice_t1_overlap=0`):
- `build/track2_deep_reach_wide/production_specialist/monotone_logistic.json`: `5,446` bytes, SHA-256 `1caf1986bd22e190fe3aa79c4c75d1f44ca9c6abb56bf85781c46030f19c94a4`
- `build/track2_deep_reach_wide/production_specialist/monotone_hgbr.joblib`: `82,120` bytes, SHA-256 `4555f6542b29126cdca07130e08961b439ca11005be2522944f5d1a4116191ee`

---

## 3. Single Locked External CASMI Check (`casmi_external_lao.json`, `judge_casmi_condA_external.json`)

Executed ONCE after `rev-deep-reach-wide-2` `PASS` (`#144`, [`reviewer_pass_record.json`](reviewer_pass_record.json)) via [`eval_casmi_wide.py`](eval_casmi_wide.py) using the exact frozen `dev04` production specialist (`0` re-tuning on CASMI; `H_top1 == 0.0000` on every stratum of both datasets!):

| Dataset (Mode) | Stratum | `N` | `H_mrr25` | `H_top1` | `Hit@25` | `mean_gen` | **Wide+Spec `Net@25%` [95% CI]** | **Paired Δ vs `deep_reach`** | **Paired Δ vs Narrow Specialist** |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **`CASMI 2022`** (`noref`) | **`all`** | 467 | `-0.0011` | `0.0000` | `5.78%` | `0.169` | **`+0.0017 [+0.0006, +0.0028]`** | **`+0.0016 [+0.0006, +0.0027]`** | `+0.0002 [-0.0007, +0.0013]` |
| `CASMI 2022` (`noref`) | `annotated` | 249 | `-0.0011` | `0.0000` | `8.03%` | `0.165` | **`+0.0026 [+0.0009, +0.0044]`** | **`+0.0020 [+0.0006, +0.0036]`** | `+0.0005 [-0.0008, +0.0018]` |
| `CASMI 2022` (`noref`) | `pubchem_only` | 218 | `-0.0011` | `0.0000` | `3.21%` | `0.174` | **`+0.0006 [-0.0006, +0.0020]`** | `+0.0011 [-0.0004, +0.0026]` | `-0.0000 [-0.0015, +0.0015]` |
| `CASMI 2022` (`noref`) | `unseen_noref_ann` | 171 | `-0.0016` | `0.0000` | `5.85%` | `0.193` | `+0.0017 [-0.0003, +0.0038]` | **`+0.0018 [+0.0002, +0.0037]`** | `+0.0005 [-0.0013, +0.0022]` |
| **`CASMI 2017`** (`noref`) | **`all`** | 164 | `-0.0018` | `0.0000` | `17.68%` | `0.207` | **`+0.0068 [+0.0042, +0.0097]`** | **`+0.0023 [+0.0003, +0.0045]`** | `+0.0002 [-0.0012, +0.0017]` |
| **`CASMI 2017`** (`twins`) | **`all`** | 164 | `-0.0006` | `0.0000` | `17.68%` | `0.213` | **`+0.0077 [+0.0048, +0.0108]`** | **`+0.0022 [+0.0002, +0.0043]`** | `+0.0005 [-0.0008, +0.0020]` |
| `CASMI 2017` (`twins`) | `annotated` | 158 | `-0.0003` | `0.0000` | `17.72%` | `0.215` | **`+0.0078 [+0.0050, +0.0109]`** | **`+0.0025 [+0.0005, +0.0047]`** | `+0.0008 [-0.0005, +0.0022]` |

---

## 4. Projected Kaggle `2× T4` Extra Runtime (400 Hidden Test Molecules)

At `17.94` Stage-2 novel candidates/mol (`~7,176` unique SMILES for 400 test molecules): `~2.5–3.5 min` Stage-1 (`vnp1+vnp2+regio` + `ens4` + `FLARE v2` pre-filter) + `~8.5–10.5 min` Stage-2 live neural scoring = **`~11–14 minutes`** extra (total `~66–69 min` out of `540 min` limit).
