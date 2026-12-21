# Wave 14 Task Card T10: `W13-C1 H2` Disagreement Reach Unlock & Dual-Family / Matsuda `#76` Marginal Promotion Veto

- **Branch:** `exp-w14-t10-false-promo-guard` *(record-only archive under `pipeline/results/w14_t10_false_promo_guard/`; zero changes to production code or `pipeline/isomer_rank/fusion.py`)*
- **Track:** `track1`
- **Compute:** `0 CU` (local CPU only), **`0` CASMI reads (`casmi_files_read == 0`)**, exact `0%` prior shrinkage, zero candidate-prior features.
- **Verdict:**
  - **Overall:** **`INCONCLUSIVE`** (record-only archive; do not merge production code).
  - **Part A (`W13-C1 H2` Disagreement Reach Unlock at Places `>= 2`, Rank 1 locked):** **`INCONCLUSIVE`**. Strict 5-fold nested OOF on `boardsim_ac dev_2_3` reads `-0.000035 [-0.000106, +0.000000]` (`0/21` kills), pre-registered `Probe 2B` `tau = 0.05` on `dev_2_3` crosses zero (`+0.000181 [-0.000009, +0.000368]`, `C2A -0.000009`, `C2B -0.000002`), and direct `judge.py lao --tier dev04` returns **`INCONCLUSIVE`** on both `noref` and `twins` (`+0.0000 [+0.0000, +0.0000]` on `enveda_0_4`, `timsbench`, `np_annotated`).
  - **Part B (`#76` Matsuda 2nd-Rank Decoy FDR + `E06` Dual-Family Marginal `[eff_cut, 0.85)` Veto):** **`DROP`**.
- **Artifacts:** [`false_promo_guard.py`](false_promo_guard.py), [`matsuda_fdr_killtest.json`](matsuda_fdr_killtest.json), [`part_b_e06_oof.json`](part_b_e06_oof.json), [`boardsim_dev23_eval.json`](boardsim_dev23_eval.json), [`boardsim_sealed13_locked.json`](boardsim_sealed13_locked.json), [`judge_lao_dev04_noref.json`](judge_lao_dev04_noref.json), [`judge_lao_dev04_twins.json`](judge_lao_dev04_twins.json), [`dev04_lao_summary.json`](dev04_lao_summary.json), [`judge_dev04_part_b_dual.json`](judge_dev04_part_b_dual.json), [`summary.json`](summary.json).

---

## 1. Part A — Track 2 Reach Unlock at Places `>= 2` (`INCONCLUSIVE`)

`compute_reach_promo_unlock_mask(..., in_shortlist=..., tau_gap=0.05, gap_mode="raw")` flags a promoted molecule when `max_shortlist_h2 - max_promoted_h2 > tau_gap` strictly over `in_shortlist == True` candidates (`pipeline/subformula_ranker/scorer.py:97-108,587` parity). `admit_with_rank1_lock(...)` locks the promoted Rank-1 known candidate (`tier1_prob=None`, `protect_top_m >= 1`, safe fallback if Rank 1 ever changed, `H_top1 == 0.0000`) while unlocking Track 2 admission at Places `>= 2`.

### 1A. `boardsim_ac` v2 (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, `20 x 400`, Cluster-Bootstrapped 95% CIs)

All `dev_2_3` rows below use strict `in_shortlist` masking for both Part A and Part B (`boardsim_dev23_eval.json`).

| Split & Arm | Overall `ΔMRR` [95% CI] | `Class 1` | `Class 2A` | `Class 2B` | `Class 3A` | `Class 3B` | `kills` Rescued (`C3A` / `C3B`) | `H_top1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`dev_2_3` — Strict 5-Fold Nested OOF (`raw gap_h2`)** | **`-0.000035 [-0.000106, +0.000000]`** | **`+0.000000`** | `-0.000063` | `-0.000108` | `+0.000000` | `+0.000000` | **`0/21` (`0/16` / `0/5`)** | **`0`** |
| `dev_2_3` — Strict 5-Fold Nested OOF (`zscore gap_h2`) | `-0.000035 [-0.000106, +0.000000]` | `+0.000000` | `-0.000063` | `-0.000108` | `+0.000000` | `+0.000000` | `0/21` (`0/16` / `0/5`) | `0` |
| **`dev_2_3` — Pre-registered Probe 2B (`gap_h2 > 0.05`, shortlist-only)** | **`+0.000181 [-0.000009, +0.000368]`** | **`+0.000000`** | `-0.000009` | `-0.000002` | `+0.000494` | `+0.000463` | `15/21` (`10/16` / `5/5`) | `0` |
| `dev_2_3` — Part A (`z_gap_h2 > 0.05`, shortlist-only) | `+0.000167 [-0.000040, +0.000357]` | `+0.000000` | `-0.000009` | `-0.000070` | `+0.000494` | `+0.000463` | `15/21` (`10/16` / `5/5`) | `0` |
| `dev_2_3` — Part A (`gap_h2 > 0.0`, too loose) | `+0.000233 [-0.000104, +0.000529]` | `+0.000000` | `-0.000063` | `-0.000152` | `+0.000902` | `+0.000463` | `21/21` (`16/16` / `5/5`) | `0` |
| `dev_2_3` — Part B alone (`unpromote` / `soft_rank2`, `w13=0, g2=0`) | `+0.000125 [+0.000000, +0.000490]` | `+0.000000` | `+0.000284` | `+0.000313` | `+0.000000` | `+0.000000` | `0/21` (`0/16` / `0/5`) | `0` |
| `dev_2_3` — Part A+B (`unpromote` / `soft_rank2`) | `+0.000306 [-0.000006, +0.000604]` | `+0.000000` | `+0.000275` | `+0.000310` | `+0.000494` | `+0.000463` | `15/21` (`10/16` / `5/5`) | `0` |
| `sealed_1_3` *(archived single prior read, pre-shortlist-mask fix)* | `+0.000125 [+0.000000, +0.000378]` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000543` | `+0.000000` | `8/8` (`8/8` / `0/0`) | `0` |

- **Why Part A is `INCONCLUSIVE`:** On `dev_2_3`, all `21` baseline `false_promo_reach_kills` come from just `2` GNPS molecules (`ev-165ce849e88bb17a`: `10` C3A + `5` C3B, `gap_h2_raw = 0.0714`; `ev-6e34b02bbeb2de99`: `6` C3A, `gap_h2_raw = 0.0005`), both in the same cluster fold, so strict 5-fold nested OOF reads `-0.000035 [-0.000106, +0.000000]` (`0/21` kills). Even at the pre-registered `Probe 2B` threshold (`tau = 0.05`), the `dev_2_3` 95% CI crosses zero (`[-0.000009, +0.000368]`) with minor `C2A` (`-0.000009`) and `C2B` (`-0.000002`) drag.
- **Sealed 1/3 archive note:** The single prior locked read on `boardsim_ac --split sealed_1_3 --sealed-confirm-locked` (`boardsim_sealed13_locked.json`) ran prior to adding the explicit `in_shortlist` mask in `step3_boardsim_dev23_eval.py`. Per the single-read seal rule, `sealed_1_3` was **NOT** re-read and is archived as-is.

### 1B. Direct Non-Tautological `dev04` LAO Evaluation (`judge.py lao --tier dev04`)

`dev04_cube` does not execute Track 2 novel admission and therefore cannot evaluate Part A. Instead, `step5_dev04_lao_eval.py` evaluates Part A (`gap_h2 > 0.05`, shortlist-only, Rank-1 locked) directly on the Track 2 `live` Stage-2 pools via official `judge.py lao --tier dev04 --verdict-mode incremental` (`judge_lao_dev04_noref.json`, `judge_lao_dev04_twins.json`):

| Mode | Judge Verdict | `enveda_0_4` `ΔNet@25%` [95% CI] | `timsbench` `ΔNet@25%` [95% CI] | `np_annotated` `ΔNet@25%` [95% CI] | `dev_0_4` `ΔNet@25%` (`+/-`) | `H_top1` |
|---|---|---|---|---|---|---:|
| **`noref`** | **`INCONCLUSIVE`** | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` (`+2/-2`) | `0.0` |
| **`twins`** | **`INCONCLUSIVE`** | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` (`+2/-1`) | `0.0` |

Part A unlocked `67` Condition-A / `67` Condition-B `noref` molecules with `H_top1 = 0.0` everywhere, but yielded zero net gain on `enveda_0_4`, `timsbench`, and `np_annotated` (`+0.0000`), confirming `INCONCLUSIVE`.

---

## 2. Part B — `#76` Matsuda 2nd-Rank Decoy FDR Kill-Test & `E06` Dual-Family Marginal Veto (`DROP`)

### 2A. `#76` Matsuda (2024) 2nd-Rank Decoy FDR Kill-Test (`DROP`)

Gate: **DROP if `|FDR_hat(0.75) - FDR_true(0.75)| > 0.05`** (`matsuda_fdr_killtest.json`). Note: `boardsim_ac` partitions light/heavy using `is_light_le348` (`<= 348 Da` vs `> 348 Da`), while `dev04_cube` uses `neutral_mass <= 350.0 | is_light_le348`.

| Dataset / Split & Mass Class | `N_rank1(0.75)` | `N_rank2(0.75)` | `FDR_hat(0.75)` | `FDR_true(0.75)` | `|Error|` | Gate (`<= 0.05`) |
|---|---:|---:|---:|---:|---:|---|
| `boardsim_ac dev_2_3` (`all`) | `1,902` | `478` | `0.25131` | `0.40747` | **`0.15615`** | **FAIL (DROP)** |
| `boardsim_ac dev_2_3` (`<= 348 Da`) | `1,093` | `234` | `0.21409` | `0.29186` | **`0.07777`** | **FAIL (DROP)** |
| `boardsim_ac dev_2_3` (`> 348 Da`) | `809` | `244` | `0.30161` | `0.56366` | **`0.26205`** | **FAIL (DROP)** |
| `dev04_cube` 20% twins / 80% noref (`all`) | `780` | `250` | `0.32051` | `0.67564` | **`0.35513`** | **FAIL (DROP)** |
| `dev04_cube` `noref` (`all`) | `554` | `220` | `0.39711` | `1.00000` | `0.60289` | FAIL |
| `dev04_cube` `twins` (`all`) | `1,734` | `364` | `0.20992` | `0.23645` | `0.02653` | (twins-only) |

### 2B. `E06` Dual-Family Marginal `[eff_cut, 0.85)` Veto (`DROP`)

Strictly on marginal promotions `[eff_cut, 0.85)` (never touching `lib_sim >= 0.85`), strict 5-fold nested OOF across `126` cells (`unpromote` vs `soft_rank2`, shortlist-only `z_h2` and `z_g2`, `part_b_e06_oof.json`):
- **Strict 5-fold nested OOF (`unpromote_dual`, `soft_rank2_dual`, `either_dual`):** **`+0.00000`** across `enveda_0_4`, `timsbench`, `public_np`, `gnps_0_4`, and `all_dev04` (`noref` and `twins`).
- **Best fixed dual-family cell (`unpromote`, `tau_w13=0.0, tau_g2=0.0`):** `enveda_0_4 noref +0.00000`, `timsbench noref +0.00000`, `public_np noref +0.00059` (1 molecule in Fold 2 only), `gnps_0_4 noref +0.00043`, `twins +0.00000` everywhere (`judge_dev04_part_b_dual.json`).

---

## 3. Proposed `pipeline/docs/graveyard.jsonl` Additions (for Integrator)

```json
{"id":"w14-t10-matsuda-fdr-76-05dec","date":"2026-12-05","track":"track1","idea":"#76 Matsuda (2024) 2nd-rank decoy library FDR estimator FDR_hat(c)=N_rank2(c)/N_rank1(c) for per-batch library promotion cutoff calibration","verdict":"DROP","evidence":"0-CU kill-test on boardsim_ac dev_2_3 (20x400) and dev04_cube: FDR_hat(0.75) underestimates FDR_true(0.75) by 0.15615 on dev_2_3 all (0.25131 vs 0.40747), 0.07777 on <=348 Da (0.21409 vs 0.29186), 0.26205 on >348 Da (0.30161 vs 0.56366), and 0.35513 on dev04 20/80 mix (0.32051 vs 0.67564), failing the <=0.05 calibration gate on every realistic mixture","why_failed":"In natural-product isomer candidate sets, one structural isomer or congener often dominates Rank 1 above 0.75 while Rank 2 falls below 0.75, breaking Matsuda's equal-tail decoy assumption","rule":"Do not use 2nd-rank decoy ratio N_rank2(c)/N_rank1(c) to calibrate batch library promotion cutoffs on natural-product isomer sets","ref":"pipeline/results/w14_t10_false_promo_guard/README.md"}
{"id":"w14-t10-e06-dualfam-marginal-veto-05dec","date":"2026-12-05","track":"track1","idea":"E06 zero-prior dual-family marginal [eff_cut, 0.85) promotion veto (shortlist z(w13c1_h2) < -tau_w13 AND shortlist z(glacier_v2) < -tau_g2) via unpromote or soft Rank-2 demotion on top of wave_d_s4_t1a_v2_t1c + W13-C1","verdict":"DROP","evidence":"0-CU strict 5-fold nested OOF over 126 cells on dev04_cube (noref + twins): exact +0.00000 across enveda_0_4, timsbench, public_np, gnps_0_4, and all_dev04 for unpromote_dual, soft_rank2_dual, and either_dual; best fixed dual-family cell (0.0, 0.0) gains +0.00000 on enveda_0_4/timsbench and only +0.00059 (1 molecule in Fold 2) on public_np noref","why_failed":"Post-t1a_v2 marginal [eff_cut, 0.85) false promotions are too few and too rarely simultaneously below-mean in both W13-C1 H2 and GLACIER v2 to produce out-of-fold gain","rule":"Do not add dual-family marginal [eff_cut, 0.85) library vetoes or Rank-2 demotions on top of wave_d_s4_t1a_v2_t1c + W13-C1; extends w13a1-pure-neural-lib-veto-04dec","ref":"pipeline/results/w14_t10_false_promo_guard/README.md"}
```
