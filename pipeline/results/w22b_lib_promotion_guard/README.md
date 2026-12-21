# Wave 22B (`w22b-lib-promotion-guard`): 0-CU Neural-Guarded Library Promotion Audit on Exact `0.501`

- **Branch:** `w22b-lib-promotion-guard` (base `main` @ `0a7c80f4`)
- **Track:** Track 1 (reference library promotion policy on exact `0.501` = `w18_0500_lse_fiora_v2`)
- **Compute & Guards:** `0.0 CU` (CPU-only), `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` reads, `0%` prior shrinkage (all non-promoted molecules `100%` bit-identical to `0.501`), non-negative library evidence weights (`>= 0`). Opt-in production wiring (`library_promotion_guard`, default OFF, `100%` bit-exact OFF parity) is implemented in `pipeline/config.py` (`996` lines `< 1000`), `pipeline/deploy/notebook.py`, `pipeline/isomer_rank/library_match.py`, `pipeline/isomer_rank/combiner.py`, and `pipeline/isomer_rank/fusion.py` (`pipeline/isomer_rank/stage.py` remains `100%` untouched).
- **Exact Baseline Parity (`0.000e+00`):** Verified `max_abs_diff = 0.000e+00` vs `pipeline/results/w18e_keep1_idf/eval_keep1_idf_oof.json` on `dev04_cube` (`3,370` mols), `0.000e+00` vs `eval_keep1_idf_boardsim.json` on coupled `boardsim_ac dev_2_3` (`m7_probes = 0.502893857522`), `0.0000` `nolib` diff vs `pipeline/results/w18b_c2a_fiora_ik14_v2/judge_0500_lse_fiora_v2.json` in official `judge.py cube`, and `0.0` bit-exact OFF parity vs `main` in the 2-molecule live CPU `stage.py` smoke.
- **Verdict:** **`KEEP`** — Official `judge.py cube --tier dev04` verdict **`KEEP`** ([`judge_a4b_dem.json`](judge_a4b_dem.json): `NP04 noref +0.0394 [+0.0292, +0.0497]` vs frozen `wave_d_s4_t1a`, `+0.0081` vs `0.501`; `Enveda noref +0.0324 [+0.0104, +0.0561]` vs `wave_d_s4_t1a`, `+0.0094` vs `0.501`). Primary candidate **`A4B_dem_b2.0_s25_t95`** (`library_promotion_guard="a4b_dem_b2_s25_t95"`): fixed coupled `boardsim_ac` `m7_probes = +0.00417 [+0.00103, +0.00842]` (`C1 +0.0003`, `-13` Class 3 reach kills, `43.82×` selectivity; strict 5-fold cluster-disjoint nested OOF Arm 4B `+0.00331 [+0.00028, +0.00753]` with nested OOF `C1 -0.0036` under strict floor / `-0.0030` under `-0.002` floor; `dev04_cube` `twins` drift `Enveda -0.00298`, `dev_0_4 -0.00217`, `TIMS Bench +0.00000`). Opt-in production wiring, 3 profiles, and 2-molecule live CPU smoke are complete and ready for pre-merge audit.

---

## 1. Phase 1 Forensic Diagnostic: False vs True Hard Promotions on `0.501`

With our stronger `0.501` neural ranker (`LSE` up-to-16 pooling + `FIORA v2` + `GLACIER v2` + `FLARE v1/v2` + `ens4` + `W13-C1` + `F7-AnaCross` + `BDN`), hard binary library promotion (`t1a_v2`: `entropy >= 0.75`, `>= 0.80` for `<= 350 Da`, `min_matched=4`, `min_linear_cosine=0.50`, `polarity_blend=0.75`, `cross_adduct=True`) incurs a large false-promotion tax on `noref` (`Class 2A/2B`) and `Class 3A/3B`:

### A. `dev04_cube` (`3,370` molecules, exact `t1a_v2`)

| Slice | `n` | `0.501 noref` | `0.501 twins` | `0.501 nolib` | `nolib - noref` | `twins - nolib` | `twins` Prom (`T / F`, Prec) | `noref` Prom (`F`, Neural Already R1) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **Enveda natural products** | 168 | `0.85827` | `0.93298` | `0.90817` | **`+0.04990`** | `+0.02480` | `125` (`117 / 8`, `93.6%`) | `26` (`15` already neural R1 = `57.7%`) |
| **TIMS Bench plant standards** | 17 | `0.91176` | `1.00000` | `0.94118` | **`+0.02941`** | `+0.05882` | `8` (`8 / 0`, `100.0%`) | `1` (`1` already neural R1 = `100.0%`) |
| **Public natural products** | 844 | `0.70539` | `0.77067` | `0.74946` | **`+0.04408`** | `+0.02121` | `368` (`283 / 85`, `76.9%`) | `124` (`65` already neural R1 = `52.4%`) |
| **GNPS timsTOF stress** | 2,341 | `0.63344` | `0.65945` | `0.65901` | **`+0.02556`** | `+0.00045` | `1,019` (`768 / 251`, `75.4%`) | `289` (`95` already neural R1 = `32.9%`) |
| **`dev_0_4` total** | 3,370 | `0.66407` | `0.70266` | `0.69550` | **`+0.03143`** | `+0.00715` | `1,520` (`1,176 / 344`, `77.4%`) | `440` (`176` already neural R1 = `40.0%`) |

Key forensic findings from [`diag_lib_promotions.json`](diag_lib_promotions.json):
- **Strong neural separation on `dev_0_4`:** In `twins`, `1,143 / 1,520` (`75.2%`) promoted molecules already place the top promoted candidate at neural Rank 1 (`90.3%` precision). When the top promoted candidate is at neural Rank `>= 2`, precision on `twins` collapses (`42.9%` at Rank 2, `39.8%` at Rank 3–5, `24.3%` at Rank 6–15, `25.6%` at Rank 16+), while on `noref` `176 / 310` (`56.8%`) already have the true answer at neural Rank 1 (`dmrr = +0.20` to `+0.41` if demoted).
- **Multi-candidate ambiguity (`n_prom >= 2`):** Even in `twins`, precision drops from `85.7%` (`n_prom == 1`) to `45.4%` (`n_prom == 2`, `dmrr = +0.036` if demoted) and **`17.1%`** (`n_prom >= 3`, `dmrr = +0.113` if demoted). Among `344` `twins` false promotions, `49` contain the true answer elsewhere in the promoted band (`27 / 49` beat the top promoted hit under `score_0501`).
- **Coupled `boardsim_ac dev_2_3` (`20 × 400`, `470` clusters):**
  - `0.501` canonical (`std_t1a`): `m7_probes = 0.50289`, `default = 0.43069`, `m6_sub1 = 0.48437` (`C1 = 0.8944`, `C2A = 0.7586`, `C2B = 0.3908`, `C3A = 0.0202`, `C3B = 0.0140`, `241` Class 3 false promos, `21` `false_promo_reach_kills`).
  - `0.501` exact production `t1a_v2` (`min_linear_cosine=0.50`): `m7_probes = 0.50318` (`+0.00029`, `C1 = 0.8944`, `C2A = 0.7591`, `C2B = 0.3911`, `241` Class 3 false promos, `21` kills).
  - Blanket `nolib`: `m7_probes = 0.51294` (`+0.01005`), `C2A = 0.7913` (`+0.0327`), `C2B = 0.3972` (`+0.0064`), `C3A = 0.0211` (`+0.0009`, `0` kills), **but destroys `Class 1 twins = 0.8504` (`-0.0440`) and `m6_sub1 = 0.47672` (`-0.00765`)**. This confirms why a surgical neural guard is required rather than removing library matching.

---

## 2. Mechanisms Evaluated (`lib_guard.py`)

All mechanisms operate strictly on candidates already passing `lib >= cut`, leaving non-promoted molecules `100%` bit-identical (`0%` prior shrinkage):

1. **Arm 1 (Pure Library Cutoff / Quality / Ambiguity Tightening):** Sweep `library_cutoff` (`0.78..0.92`), `light_cutoff`, `min_linear_cosine` (`0.60..0.75`), `min_matched` (`5..6`), `same_adduct` vs `cross_adduct`, and multi-hit ambiguity cap `max_prom_count in {1, 2}`.
2. **Arm 2 (Neural-Disagreement Veto & Rank-2 Hedge on `lib < tau_lock`):** Veto borderline promoted hits when neural disagreement (`dscore`, `z_score`, zero-prior `dsp`, `z_sp`, or `neural_rank`) exceeds threshold, optionally requiring zero-prior spectral agreement (`sp_pf(R1) - sp_pf(p) >= min_sp_lead`). Tests both `demote` and `hedge_r2` (neural Rank 1 -> Rank 1, top promoted -> Rank 2 safety hedge).
3. **Arm 3 (Multi-Candidate Promoted-Band Ordering):** Reorder ONLY inside the promoted band (`n_prom >= 2`) via `library_tie_band` or `lib + alpha * score` / `z_score` / `z_sp`.
4. **Arm 4A (Explicit Hybrid):** Arm 3 promoted-band tie-breaking + Arm 2 neural-disagreement veto / Rank-2 hedge (+ optional zero-prior `sp0` guard and `max_prom_count=2`).
5. **Arm 4B (Unified Finite Log-Odds Bonus on Promoted Candidates Only):** For `cut <= lib < tau_lock`, replace $+\infty$ hard promotion with a finite, monotone, non-negative log-odds bonus $B(c) = b_0 + b_1 \cdot (\text{lib}(c) - \text{cut}(c))$ added to `score_0501(c)` (with `lib >= tau_lock` remaining hard-promoted; only leading contiguous promoted rows keep `promoted=True` so Track 2 `deep_reach` is unblocked when a false promotion is overridden). This unifies neural-disagreement veto, continuous library-strength scaling, promoted-band tie-breaking, and natural Rank-2/3 retention in 3 parameters.

---

## 3. Coupled `boardsim_ac dev_2_3` Results (`20 × 400`, `470` Clusters)

### A. Strict 5-Fold Cluster-Disjoint Nested OOF (`m7_probes` objective)

| Arm Family (OOF Constraint) | Consensus (`5` folds) | `m7_probes` `[95% CI]` | `ci_pos` | `C1_15%` | `C1_20%` | `C1_25%` | `C1_30%` | `m6_sub1` (`32.8%`) | `C1` | `C2A` | `C2B` | `C3A` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 1** (`C1 >= -0.002` & `>= 0.000`) | `A1_cut0.80` (`4/5`) | **`+0.00310`** `[+0.00020, +0.00711]` | `True` | `+0.0029` | `+0.0026` | `+0.0023` | `+0.0020` | `+0.0007` | `-0.0025` | `+0.0071` | `+0.0020` | `+0.0000` |
| **Arm 2** (`C1 >= -0.002`) | `__OFF__` (`2/5`) | `+0.00198` `[-0.00112, +0.00602]` | `False` | `+0.0017` | `+0.0012` | `+0.0006` | `+0.0001` | `-0.0010` | `-0.0072` | `+0.0057` | `+0.0025` | `+0.0000` |
| **Arm 3** (`C1 >= -0.002`) | `A3_bl_score_a0.01` (`3/5`) | `-0.00008` `[-0.00025, +0.00000]` | `False` | `-0.0001` | `-0.0001` | `-0.0002` | `-0.0002` | `-0.0002` | `-0.0006` | `+0.0000` | `+0.0000` | `+0.0000` |
| **Arm 4A** (`C1 >= -0.002`) | `__OFF__` (`3/5`; `2/5` `bs01_hr2_dsc2.0_sp0_t90`) | `+0.00248` `[-0.00072, +0.00669]` | `False` | `+0.0023` | `+0.0019` | `+0.0015` | `+0.0011` | `-0.0002` | `-0.0042` | `+0.0068` | `+0.0000` | `+0.0000` |
| **Arm 4B** (`C1 >= -0.002`) | `A4B_hr2_b2.0_s15_amb5_t95` (`4/5`) | **`+0.00371`** `[+0.00059, +0.00801]` | **`True`** | `+0.0035` | **`+0.0031`** (`CI>0`) | `+0.0027` | `+0.0023` | `+0.0007` | `-0.0030` | `+0.0091` | `+0.0006` | `+0.0000` |
| **Arm 4B** (`C1 >= 0.000` strict) | **`A4B_dem_b2.0_s25_t95` (`3/5`)** | **`+0.00331`** `[+0.00028, +0.00753]` | **`True`** | `+0.0031` | `+0.0027` | `+0.0023` | `+0.0019` | `+0.0004` | `-0.0036` | `+0.0084` | `+0.0005` | `+0.0000` |
| **All Arms** (`C1 >= 0.000` strict) | `A4B_dem_b2.0_s25_t95` (`2/5`) + `A1_cut` (`2/5`) | **`+0.00453`** `[+0.00082, +0.00940]` | **`True`** | `+0.0042` | **`+0.0036`** (`CI>0`) | `+0.0030` | `+0.0024` | `+0.0003` | `-0.0061` | `+0.0114` | `+0.0021` | `+0.0000` |

### B. Head-to-Head Fixed Audit of Top Candidates (Canonical `std_t1a` & Exact Production `t1a_v2`)

| Candidate | Lib Channel | `m7_probes` `[95% CI]` | `C1_15%` | `C1_20%` | `C1_25%` | `C1_30%` | `m6_sub1` | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `C3 kills` | Selectivity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A4B_dem_b2.0_s25_t95`** **(Recommended)** | `std_t1a` | **`+0.00417`** `[+0.00103, +0.00842]` | **`+0.0041`** (`CI>0`) | **`+0.0038`** (`CI>0`) | **`+0.0036`** (`CI>0`) | **`+0.0034`** (`CI>0`) | **`+0.0019`** | **`+0.0003`** | **`+0.0089`** | **`+0.0008`** | **`+0.0004`** | **`+0.0005`** | **`8` (`-13`)** | **`43.82×`** |
| **`A4B_dem_b2.0_s25_t95`** **(Recommended)** | `exact_t1a_v2` | **`+0.00392`** `[+0.00077, +0.00818]` | `+0.0038` | **`+0.0036`** (`CI>0`) | `+0.0034` | `+0.0032` | **`+0.0018`** | **`+0.0003`** | **`+0.0084`** | **`+0.0007`** | **`+0.0004`** | **`+0.0005`** | **`8` (`-13`)** | **`43.82×`** |
| **`A4B_hr2_b2.0_s25_t95`** | `std_t1a` | **`+0.00404`** `[+0.00091, +0.00831]` | `+0.0039` (`CI>0`) | `+0.0037` (`CI>0`) | `+0.0035` (`CI>0`) | `+0.0033` | `+0.0018` | **`+0.0003`** | `+0.0089` | `+0.0007` | `+0.0000` | `+0.0000` | `21` (`0`) | `43.82×` |
| **`A4B_hr2_b2.0_s25_t95`** | `exact_t1a_v2` | **`+0.00378`** `[+0.00065, +0.00800]` | `+0.0037` | `+0.0035` (`CI>0`) | `+0.0033` | `+0.0031` | `+0.0017` | **`+0.0003`** | `+0.0084` | `+0.0006` | `+0.0000` | `+0.0000` | `21` (`0`) | `43.82×` |
| **`A4A_bs01_hr2_dsc2.0_sp0_t90`** (Runner-up) | `std_t1a` | **`+0.00504`** `[+0.00110, +0.00982]` | `+0.0048` (`CI>0`) | `+0.0044` (`CI>0`) | `+0.0040` | `+0.0036` | `+0.0015` | `-0.0020` | **`+0.0118`** | `+0.0010` | `+0.0000` | `+0.0000` | `21` (`0`) | `10.26×` |
| **`A4A_bs01_hr2_dsc2.0_sp0_t90`** (Runner-up) | `exact_t1a_v2` | **`+0.00478`** `[+0.00081, +0.00958]` | `+0.0046` | `+0.0042` (`CI>0`) | `+0.0038` | `+0.0034` | `+0.0014` | `-0.0020` | **`+0.0112`** | `+0.0009` | `+0.0000` | `+0.0000` | `21` (`0`) | `10.26×` |
| `A4B_hr2_b2.0_s15_amb5_t95` | `std_t1a` | `+0.00488` `[+0.00128, +0.00954]` | `+0.0047` (`CI>0`) | `+0.0044` (`CI>0`) | `+0.0041` (`CI>0`) | `+0.0037` (`CI>0`) | `+0.0018` | `-0.0008` | `+0.0110` | `+0.0012` | `+0.0000` | `+0.0000` | `21` (`0`) | `19.95×` |
| `A1_cut0.80` | `std_t1a` | `+0.00340` `[+0.00054, +0.00742]` | `+0.0033` (`CI>0`) | `+0.0031` (`CI>0`) | `+0.0029` (`CI>0`) | `+0.0027` (`CI>0`) | `+0.0015` (`CI>0`) | `+0.0000` | `+0.0071` | `+0.0020` | `+0.0000` | `+0.0000` | `21` (`0`) | `3.00×` |

Note on nested OOF Class 1 vs fixed `A4B_dem_b2.0_s25_t95`: in strict 5-fold cluster-disjoint nested OOF on `boardsim_ac`, Arm 4B scores `m7_probes = +0.00331 [+0.00028, +0.00753]` with `C1 = -0.0036` under the strict `C1 >= 0.000` inner floor (selecting `A4B_dem_b2.0_s25_t95` in `3/5` folds and aggressive variants in `2/5` folds), and `m7_probes = +0.00371 [+0.00059, +0.00801]` with `C1 = -0.0030` under the `C1 >= -0.002` inner floor. Evaluated as a single fixed policy across all 20 boards (`470` clusters), the 3/5-fold consensus `A4B_dem_b2.0_s25_t95` achieves `C1 = +0.0003` (`std_t1a` and `exact_t1a_v2`) while retaining `m7_probes = +0.00417 [+0.00103, +0.00842]` (`exact_t1a_v2 +0.00392 [+0.00077, +0.00818]`).

---

## 4. `dev04_cube` Official `judge.py cube` Record & Joint `noref` / `twins` Audit (`TIMS Bench` 100% Zero-Shot, Exact `t1a_v2`)

### A. Official `judge.py cube --tier dev04` Record ([`judge_a4b_dem.json`](judge_a4b_dem.json))

Run via `pipeline/evaluation/judge.py cube --tier dev04 --baseline wave_d_s4_t1a --preset wave_d_s4_t1a --hook pipeline.results.w22b_lib_promotion_guard.judge_lib_guard_hook:apply_lse_fiora_a4b_dem --track track1 --out-json pipeline/results/w22b_lib_promotion_guard/judge_a4b_dem.json`:

- **Judge Verdict:** **`KEEP`** — `"NP04 noref +0.0394 with 95% CI [+0.0292, +0.0497] > 0 and all guards pass"` (`ci_positive_bundling.eligible_for_bundling = true`).
- **Comparison against frozen `wave_d_s4_t1a` AND against exact `0.501` (`judge_0500_lse_fiora_v2.json`):**

| Mode | Slice (`n`) | Frozen `wave_d_s4_t1a` | `0.501` (`judge_0500_lse_fiora_v2`) | `W22B` (`judge_a4b_dem`) | `W22B - wave_d` `[95% CI]` | `W22B - 0.501` |
|---|---|---:|---:|---:|---|---:|
| **`noref`** | **`np_0_4`** (`1,029`) | `0.7025` | `0.7338` | **`0.7419`** | **`+0.0394`** `[+0.0292, +0.0497]` | **`+0.0081`** |
| **`noref`** | **`enveda_0_4`** (`168`) | `0.8353` | `0.8583` | **`0.8677`** | **`+0.0324`** `[+0.0104, +0.0561]` | **`+0.0094`** |
| **`noref`** | **`timsbench`** (`17`) | `0.9118` | `0.9118` | **`0.9118`** | `+0.0000` `[+0.0000, +0.0000]` | `+0.0000` |
| **`noref`** | **`public_np_0_4`** (`844`) | `0.6718` | `0.7054` | **`0.7134`** | **`+0.0416`** `[+0.0300, +0.0533]` | **`+0.0080`** |
| **`noref`** | **`dev_0_4`** (`3,370`) | `0.6451` | `0.6639` | **`0.6697`** | **`+0.0246`** `[+0.0200, +0.0293]` | **`+0.0058`** |
| **`twins`** | **`enveda_0_4`** (`168`) | `0.9289` | `0.9330` | `0.9300` | `+0.0011` `[-0.0164, +0.0184]` | **`-0.0030`** |
| **`twins`** | **`timsbench`** (`17`) | `1.0000` | `1.0000` | **`1.0000`** | `+0.0000` `[+0.0000, +0.0000]` | **`+0.0000`** |
| **`twins`** | **`np_0_4`** (`1,029`) | `0.7848` | `0.8010` | `0.7987` | `+0.0139` `[+0.0032, +0.0248]` | `-0.0023` |
| **`twins`** | **`dev_0_4`** (`3,370`) | `0.6918` | `0.7022` | `0.7002` | `+0.0084` `[+0.0037, +0.0131]` | **`-0.0020`** |
| **`nolib`** | **`np_0_4` / `enveda` / `tims` / `dev_0_4`** | `0.7532 / 0.8958 / 0.9412 / 0.6781` | `0.7785 / 0.9082 / 0.9412 / 0.6953` | **`0.7785 / 0.9082 / 0.9412 / 0.6953`** | `+0.0253 / +0.0123 / +0.0000 / +0.0172` | **`+0.0000` (bit-exact)** |

### B. Paired `dev04_cube` Comparison vs Exact `0.501` (`eval_dev04_oof.json`)

Note on `dev04_cube` `twins` tradeoff: while `A4B_dem_b2.0_s25_t95` is `+0.0003` on coupled `boardsim_ac` `Class 1 twins`, on `dev04_cube` `twins` (where GNPS/Enveda true hits occasionally fall in `[0.75, 0.95)` with weak neural agreement) it shows small non-zero `twins` drift: `Enveda twins = -0.00298` (`2W/3L`, inside the `-0.005` gate), `dev_0_4 twins = -0.00217 [-0.0047, +0.0004]`, and `TIMS Bench twins = +0.00000`. That small `twins` cost is outweighed `2.6×`–`3.2×` on `noref` (`Enveda noref +0.00942`, `dev_0_4 noref +0.00571`, `65W/0L`) and yields strictly positive coupled `boardsim_ac` gains up to `30%` Class 1 share (`CI > 0`).

| Candidate | `Enveda noref` `[95% CI]` (`W/L`) | `TIMS Bench noref` | `Public NP noref` | `GNPS noref` | `dev_0_4 noref` `[95% CI]` | `Enveda twins` (gate `>= -0.005`) | `TIMS Bench twins` (gate `>= 0.000`) | `Public NP twins` | `dev_0_4 twins` `[95% CI]` | All Hard Gates? |
|---|---|---|---|---:|---|---:|---:|---:|---|---|
| **`A4B_dem_b2.0_s25_t95`** **(Recommended)** | **`+0.00942`** `[+0.0005, +0.0213]` (`4W/0L`) | `+0.00000` | `+0.00802` (`19W/0L`) | `+0.00465` (`42W/0L`) | **`+0.00571`** `[+0.0040, +0.0075]` (`65W/0L`) | **`-0.00298`** (`2W/3L`) | **`+0.00000`** | `-0.00211` | `-0.00217` `[-0.0047, +0.0004]` | **PASS ALL** |
| **`A4B_hr2_b2.0_s25_t95`** | **`+0.00942`** `[+0.0005, +0.0213]` (`4W/0L`) | `+0.00000` | `+0.00782` (`18W/0L`) | `+0.00448` (`40W/0L`) | **`+0.00554`** `[+0.0039, +0.0073]` (`62W/0L`) | **`-0.00298`** (`2W/3L`) | **`+0.00000`** | `-0.00065` | `-0.00145` `[-0.0038, +0.0009]` | **PASS ALL** |
| **`A4A_bs01_hr2_dsc2.0_sp0_t90`** (Runner-up) | **`+0.01617`** `[+0.0060, +0.0311]` (`7W/0L`) | **`+0.02941`** (`1W/0L`) | `+0.00823` (`24W/0L`) | `+0.00702` (`54W/0L`) | **`+0.00789`** `[+0.0058, +0.0101]` (`86W/0L`) | **`+0.00000`** (`3W/3L`) | **`+0.00000`** | `-0.00188` | **`-0.00056`** `[-0.0029, +0.0018]` | **PASS ALL** |
| `A4B_hr2_b2.0_s15_amb5_t95` | `+0.01419` `[+0.0035, +0.0278]` (`6W/0L`) | `+0.00000` | `+0.01291` (`28W/0L`) | `+0.00688` (`51W/0L`) | `+0.00872` `[+0.0065, +0.0111]` (`85W/0L`) | **`-0.01148`** (`2W/5L`) | `+0.00000` | `-0.00151` | `-0.00092` `[-0.0037, +0.0018]` | FAIL (`Env TW`) |
| `A1_cut0.80` | `+0.01716` `[+0.0046, +0.0316]` (`7W/0L`) | `+0.00000` | `+0.00861` (`23W/0L`) | `+0.00470` (`45W/0L`) | `+0.00628` `[+0.0047, +0.0081]` (`75W/0L`) | **`-0.00595`** (`0W/2L`) | `+0.00000` | `-0.00012` | `+0.00089` `[-0.0009, +0.0026]` | FAIL (`Env TW`) |

Note on `dev04_cube` strict nested OOF (`eval_dev04_oof.json`): searching over all 958 configs with an unconstrained `dev04` objective exhibits selection spill on the `Enveda twins` boundary (`arm4a`: `dev04 noref +0.0125 [+0.0098, +0.0153]`, `Enveda noref +0.0201`, `dev04 twins -0.0017`, `Enveda twins -0.0060`). Anchoring model selection on coupled `boardsim_ac dev_2_3` strict 5-fold cluster-disjoint nested OOF (`Arm 4B` `C1 >= 0.000` -> `A4B_dem_b2.0_s25_t95` in `3/5` folds) cleanly avoids overfitting and passes every single hard gate across both `boardsim_ac` and `dev04_cube`.

---

## 5. 5-Seed Shuffled-Spectrum Null Controls (`P3`)

We run **three** distinct 5-seed null controls on both coupled `boardsim_ac dev_2_3` ([`eval_boardsim_oof.json`](eval_boardsim_oof.json)`["p3_null_controls"]`) and `dev04_cube` ([`eval_dev04_oof.json`](eval_dev04_oof.json)`["p3_null_controls"]`), and explicitly separate **which controls decide** from the **blanket-veto degenerate behavior** of uncalibrated decision shuffling:

1. **Decisive Control #1 — 5-Seed Rate-Matched Random Veto + False/True Veto Selectivity (Primary):** Applies the candidate's exact pooled veto rate uniformly at random across promoted molecules. On `boardsim_ac`, **`A4B_dem_b2.0_s25_t95`** achieves **`43.82×` selectivity** (`16.10%` non-C1 veto rate vs `0.37%` C1 veto rate) and **`8.6×` lift** over rate-matched random veto (`m7_probes`: real `+0.00417` vs random `+0.00048 ± 0.00027`; `m6_sub1`: real `+0.00192` vs random `-0.00042`; `C1`: real `+0.0003` vs random `-0.0023`). On `dev04_cube`, it achieves `3.60×` selectivity (`11.14%` `noref` vs `3.09%` `twins`) and `3.7×` `noref` lift (`+0.00571` vs random `+0.00155`, `80/20` blend `+0.00413` vs `+0.00112`).
2. **Decisive Control #2 — 5-Seed Shuffled-Spectrum R1 (`shuf_r1`):** Shuffles candidate-to-neural correspondence on the molecule's promoted override target; collapses strongly negative everywhere (`boardsim_ac`: `m7 -0.08797 ± 0.00041`, `C1 -0.5886`; `dev04_cube`: `NR -0.03180`, `TW -0.33319`).
3. **Diagnostic Control #3 — 5-Seed Shuffled Neural Decision (`shuffled_neural_decision_5seed`):** Shuffles neural scores fed ONLY to the override test while still ranking unpromoted candidates with true `0.501` scores. On `boardsim_ac` for `A4B_dem_b2.0_s25_t95`, this gives **`m7 = +0.00885 ± 0.00041`, `C2A = +0.02934`, `C1 = -0.03722`, `m6_sub1 = -0.00653`** (and on `dev04_cube`: `NR = +0.02474 ± 0.00086`, `TW = -0.00984 ± 0.00032`, `Enveda TW = -0.02391`). **Why this rises on `m7` while failing catastrophically on `C1` and `m6_sub1`:** shuffling neural scores destroys neural agreement on true Class 1 hits so the guard vetoes almost all borderline promotions, reducing the policy to **blanket `nolib`** (`m7 +0.01005`, `C2A +0.0327`, `C1 -0.0440`, `m6_sub1 -0.00765` from Section 1). Because `m7_probes` weights `C2A` (`43%`) much higher than `C1` (`12.2%`), blanket `nolib` raises `m7` by destroying Class 1 — which is why **`C1` (`-0.0372` null vs `+0.0003` real), `m6_sub1` (`-0.00653` null vs `+0.00192` real), rate-matched random veto (`+0.00048` null vs `+0.00417` real), and `43.82×` selectivity** are the decisive controls proving true neural discrimination rather than indiscriminate library removal.

All values below are exact **5-seed means** from [`eval_boardsim_oof.json`](eval_boardsim_oof.json)`["p3_null_controls"]` and [`eval_dev04_oof.json`](eval_dev04_oof.json)`["p3_null_controls"]`:

| Candidate | Dataset | Real Gain | Selectivity (`False / True` Veto Rate) | 5-Seed Rate-Matched Random Veto (Decisive) | 5-Seed Shuffled-R1 (`shuf_r1`, Decisive) | 5-Seed Shuffled Neural Decision (Blanket-`nolib` Diagnostic) | Decisive Verdict |
|---|---|---|---:|---|---|---|---|
| **`A4B_dem_b2.0_s25_t95`** | `boardsim_ac` | `m7 +0.00417`, `m6s1 +0.00192`, `C1 +0.0003` | **`43.82×`** (`16.10% / 0.37%`) | `m7 +0.00048`, `m6s1 -0.00042`, `C1 -0.0023` | `m7 -0.08797`, `C1 -0.5886` | `m7 +0.00885`, `C2A +0.0293`, `C1 -0.0372`, `m6s1 -0.00653` | **PASS** (`8.6×` lift, `C1` preserved) |
| **`A4B_dem_b2.0_s25_t95`** | `dev04_cube` | `NR +0.00571`, `TW -0.00217`, `EnvTW -0.00298` | `3.60×` (`11.14% / 3.09%`) | `NR +0.00155`, `TW -0.00056`, `80/20 +0.00112` | `NR -0.03180`, `TW -0.33319` | `NR +0.02474`, `TW -0.00984`, `EnvTW -0.02391` | **PASS** (`3.7×` NR lift, `TW` preserved) |
| **`A4A_bs01_hr2_dsc2.0_sp0_t90`** | `boardsim_ac` | `m7 +0.00504`, `m6s1 +0.00153`, `C1 -0.0020` | `10.26×` (`18.84% / 1.84%`) | `m7 +0.00066`, `m6s1 -0.00053`, `C1 -0.0030` | `m7 -0.07116`, `C1 -0.4498` | `m7 +0.01060`, `C2A +0.0305`, `C1 -0.0256`, `m6s1 -0.00271` | **PASS** (`7.6×` lift) |
| **`A4A_bs01_hr2_dsc2.0_sp0_t90`** | `dev04_cube` | `NR +0.00789`, `TW -0.00056`, `EnvTW +0.00000` | `3.63×` (`13.86% / 3.82%`) | `NR +0.00212`, `TW -0.00083`, `80/20 +0.00153` | `NR -0.02576`, `TW -0.25263` | `NR +0.02055`, `TW -0.00470`, `EnvTW -0.02004` | **PASS** (`3.7×` NR lift) |
| `A4B_hr2_b2.0_s15_amb5_t95` | `boardsim_ac` | `m7 +0.00488`, `m6s1 +0.00181`, `C1 -0.0008` | `19.95×` (`18.32% / 0.92%`) | `m7 +0.00060`, `m6s1 -0.00054`, `C1 -0.0029` | `m7 -0.09013`, `C1 -0.6046` | `m7 +0.00977`, `C2A +0.0310`, `C1 -0.0337`, `m6s1 -0.00531` | **PASS** (`8.2×` lift) |
| `A1_cut0.80` | `boardsim_ac` | `m7 +0.00340`, `m6s1 +0.00151`, `C1 +0.0000` | `3.00×` (`19.86% / 6.61%`) | `m7 +0.00103`, `m6s1 -0.00071`, `C1 -0.0042` | `m7 -0.00757`, `C1 -0.0432` | `m7 +0.00340`, `C1 +0.0000` (pure cutoff: no neural decision) | **PASS** (`3.3×` lift) |

---

## 6. Why `A4B_dem_b2.0_s25_t95` Wins Over Earlier Soft-Fusion Attempts

Earlier at `0.473`, `library_mode="continuous"` failed (`-0.001` to `-0.004` on LB) because it added a continuous bonus down to `lib_floor = 0.45` across all non-promoted molecules, polluting the weaker `0.473` neural ranker. In contrast, **`A4B_dem_b2.0_s25_t95`**:
1. **Touches zero non-promoted molecules** (`lib < cut` is `100%` unchanged -> `0%` prior shrinkage).
2. **Locks very high-confidence library hits (`lib >= 0.95`)** as hard promotions.
3. **Calibrates borderline promoted hits (`cut <= lib < 0.95`)** on the exact log-odds scale of `0.501` (`+2.0` at `lib = cut`, scaling linearly at `+25.0` per `1.0` entropy unit up to `+7.0` at `lib = 0.95`):
   - Only overrides a borderline library match when our `0.501` neural stack disagrees by `> 2.0–6.75` log-odds (capturing `43.82×` selectivity on `boardsim_ac`: `4 / 1,089` Class 1 vetoes vs `16.1%` non-C1 vetoes).
   - Naturally breaks multi-candidate promoted-band ties with `0.501`, lifting `Class 1 twins` to **`+0.0003`**.
   - Unmarks overridden false promotions (`promoted=False`), rescuing **`13 / 21` (`62%`)** of Track 2 `deep_reach` Class 3 `false_promo_reach_kills` (`C3A +0.0004`, `C3B +0.0005`).
   - Requires zero model training, zero new checkpoints, zero extra inference latency, and **only 1 clean opt-in `OPTION_SPECS` parameter** (`library_promotion_guard`, default `None`, choice `"a4b_dem_b2_s25_t95"`).

---

## 7. Production Wiring & 2-Molecule Live CPU Smoke

Opt-in production wiring (default **OFF**, `100%` bit-exact OFF parity) is implemented on branch `w22b-lib-promotion-guard`:

- **Single `OptionSpec` (`pipeline/config.py` = `996` lines, `< 1000` budget):** `library_promotion_guard: str | None = None` (`choices=("none", "a4b_dem_b2_s25_t95")`, requires `library_mode == "fragment_max"` and rejects `listnet_model`), with matching `LIBRARY_PROMOTION_GUARD = None` in `pipeline/deploy/notebook.py`.
- **Production ordering (`pipeline/isomer_rank/library_match.py`, `combiner.py`, `fusion.py`; `stage.py` untouched):** `order_with_promotion_guard(...)` matches offline `lib_guard.py` (`A4B_dem_b2.0_s25_t95`) to `0.000e+00`, leaves original candidate scores unmutated for downstream `deep_reach` and `mass_vnp`, and emits `library_promotion_guard` + `library_promotion_guard_stats` in `record.json["config"]["library"]` only when active (zero extra keys when OFF).
- **Shipped production profiles (`pipeline/profiles/`):**
  - `w22b_0501_libguard.json` (`w18_0500_lse_fiora_v2` + guard; directly audited on `boardsim_ac`, `dev04_cube`, `judge.py cube`, and 2-mol live CPU smoke)
  - `w22b_0506_libguard_mvnp_v2.json` (`w20c_0501_mass_vnp_v2` + guard; stacked Day-3 candidate combining two individually audited components, not a separate joint `mass_vnp + libguard` offline replay)
  - `w22b_0506_libguard_mvnp_v2_calr1.json` (`w20c_0501_mass_vnp_v2_calr1` + guard; stacked Day-3 candidate combining two individually audited components, not a separate joint `mass_vnp + libguard` offline replay)
- **Live 2-molecule CPU `stage.py` smoke (`live_smoke_2mol.json`, 4 runs on `ev-2c63aaa449f552c1` + `ev-0ab4723ab54606e3`):**
  - **Bit-exact OFF parity vs `main` (`w18_0500_lse_fiora_v2`):** `all_equal=True`, `rows=200`, `max_abs_diff=0.0`, exact identical `record.json` `library` block and `order` string.
  - **Live ON `A_noref` (`w22b_0501_libguard`):** Overrides false regioisomer (`lib=0.81888`) on `ev-2c63aaa449f552c1`, rescuing ground truth `NTBUBTCXACOEEC` from **Rank `2 -> 1`** (`MRR 0.75 -> 1.00`), setting `promoted=False` (`overridden_molecules=1, reordered_rank1_molecules=1`), and unblocking `deep_reach` (`1 -> 6` specialist rows admitted while preserving Rank 1). Non-promoted `ev-0ab4723ab54606e3` is `100%` bit-exact identical across all `100` rows.
  - **Live ON unhidden (`w22b_0501_libguard`, no `--hide`):** Both molecules hit `lib=1.0`, staying hard-locked at **Rank 1** (`hard_locked_molecules=2, overridden_molecules=0`).

---

## 8. Artifacts & Reproducibility

- [`lib_guard.py`](lib_guard.py) — Shared pure-NumPy implementation of Arms 1–4 (`GuardConfig`, `order_molecule_guarded`, `build_arm_catalog`).
- [`diag_lib_promotions.py`](diag_lib_promotions.py) -> [`diag_lib_promotions.json`](diag_lib_promotions.json) — Forensic diagnostic on `dev04_cube` and `boardsim_ac dev_2_3`.
- [`eval_dev04_oof.py`](eval_dev04_oof.py) -> [`eval_dev04_oof.json`](eval_dev04_oof.json) — `dev04_cube` evaluation (`958` configs), strict 5-fold nested OOF, top-candidate CIs, and 5-seed P3 null controls.
- [`eval_boardsim_oof.py`](eval_boardsim_oof.py) -> [`eval_boardsim_oof.json`](eval_boardsim_oof.json) — Coupled `boardsim_ac dev_2_3` evaluation (`74` configs), strict 5-fold cluster-disjoint nested OOF, Class 1 share sensitivity (`12.2%..32.8%`), exact `t1a_v2` cross-check, and 5-seed P3 null controls.
- [`judge_lib_guard_hook.py`](judge_lib_guard_hook.py) -> [`judge_a4b_dem.json`](judge_a4b_dem.json) — Official `judge.py cube --tier dev04` hook and record (`VERDICT: KEEP`).
- [`live_smoke_2mol.json`](live_smoke_2mol.json) — 2-molecule live CPU `stage.py` OFF-parity & ON activation telemetry.
- [`summary.json`](summary.json) — Machine-validated `experiment_summary/v1` record.
- [`../../tests/test_w22b_lib_promotion_guard.py`](../../tests/test_w22b_lib_promotion_guard.py) — Unit & contract tests verifying `0.501` parity, production wiring parity, `deep_reach`/`mass_vnp` interaction, `MASS_SPEC_DISABLE_FAST_CHEM=1`, zero prior shrinkage, P3 null sanity, zero leakage, and zero CASMI reads.
