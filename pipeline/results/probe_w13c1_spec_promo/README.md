# W13-C1 Probe 2: Local-Isomer Specialist Precision (Part 2A) and False-Promotion Disagreement Guard (Part 2B)

**Verdict:**
- **Part 2A (`W13-C1` in `LocalIsomerSpecialist`): NO-GO for standalone shipping.** Adding 12 strictly monotone `+1` `W13-C1` v2 features lifts strict 5-fold OOF pool AP by `+0.0221` on `np_annotated` (`0.7312 -> 0.7533`) and `+0.0257` on `enveda_0_4` (`0.8375 -> 0.8632`) and pushes `reach_v4_tier_cal` Place-1 precision to `1.000` (`34/34` and `35/35`). However, end-to-end `dev04` LAO `Net@25%` and coupled `boardsim_ac` (`20 x 400`) are flat (`+0.00004` to `+0.00012` under `reach_v4_shift`, `-0.00003` to `-0.00020` under `reach_v4_tier_cal`), and every variant loses `-0.00139` to `-0.00147` on `timsbench`. Scoring Stage-2 generated SMILES on Kaggle is not repaid by `+0.0001` virtual-board MRR.
- **Part 2B (`W13-C1` on `false_promo_reach_kills`): CONDITIONAL GO (zero-cost stacking guard).** `W13-C1` Head-2 (`w13c1_gap_h2`, `w13c1_rank_h2`, `h2_maxsim`) cleanly separates the `16` `false_promo_reach_kills` from true `Class 1` library hits (**`0.9048` / `0.9014` / `0.8982` AUROC**, vs `0.3973` for library similarity). A conservative **`unlock_track2_only`** guard (`w13c1_gap_h2 > 0.05`, keeping Rank-1 library promotion intact while unlocking Track 2 admission) rescues **all `16 / 16` kills** with **exact `0.0000` harm** across `Class1_twins`, `Class2A_coconut`, `Class2B_unannot`, and `dev04_cube` `twins` (`boardsim_ac +0.00023 [-0.00000, +0.00056]`, `0` extra Kaggle inference since `W13-C1` already scores the in-DB shortlist). Combining it with `veto_promo` (`w13c1_z_h2 < 0`) achieves a **strictly CI-positive `+0.00049 [+0.00006, +0.00104]`** on `boardsim_ac` (`Class1_twins +0.00000`, `enveda_0_4 twins +0.0000`, `timsbench twins +0.0000`, though `public_np` twins dips `-0.0019`).

All evaluations ran at `0` GPU CU on local CPU (`nice -n 10`, `OMP_NUM_THREADS=1`), with **`casmi_files_read = 0`** and **`final_slice_t1_overlap = 0`**. Raw numbers live in [probe2_results.json](probe2_results.json).

---

## Part 2A: `W13-C1` (`H1` + `H2`) in `LocalIsomerSpecialist`

We scored all `89,795` `(molecule_id, smiles)` pairs (`81,091` unique SMILES) across all `3,390` `dev04` molecules in the Track 2 `live` Stage-2 pools with `W13-C1` v2 (`part2a_score_stage2_w13c1.py`, `237s` on 7 CPU cores) and attached 12 strictly monotone `+1` features (`w13c1_h2`, `w13c1_h1_bce`, `w13c1_h1_binT35`, `w13c1_h75_25_knownz`, Condition-isolated margins vs best known in-DB `h2`/`h1`/`h75_25`, and within-pool margins/rank). Strict 5-fold OOF (`part2a_specialist_eval.py`, `all_monotone_logit_weights_ge_0 = True` on every fold) compared the shipped `0.50*p_v1 + 0.50*p_v1_shift` (`base_ens50`) baseline against `+ W13-C1` specialists and ensembles.

### 1. OOF Pool Discrimination & Tier-1/2/3 Placement Precision (`noref`, `np_annotated`)

| Specialist (Strict 5-Fold OOF) | `np_0_4` AP | `np_0_4` AUROC | `enveda_0_4` AP | `reach_v4_shift` P1–3 Prec (Rec) | `reach_v4_tier_cal` P1 Prec | `reach_v4_tier_cal` P1–3 Prec (Rec) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_ens50` (shipped) | `0.7312` | `0.9639` | `0.8375` | `0.951` (`175/184`, `0.258`) | `0.946` (`35/37`) | `0.943` (`213/226`, `0.314`) |
| `v1_w13c1` | `0.7453` | `0.9656` | `0.8576` | — | — | — |
| `v1_shift_w13c1` | **`0.7533`** | **`0.9674`** | **`0.8632`** | **`0.958`** (`182/190`, `0.268`) | **`1.000`** (`34/34`) | **`0.956`** (`216/226`, `0.318`) |
| `ens50_v1w13_shw13` | `0.7507` | `0.9668` | `0.8618` | `0.952` (`180/189`, `0.265`) | **`1.000`** (`35/35`) | `0.948` (`217/229`, `0.320`) |
| `ens3way_v1_sh_shw13` | `0.7423` | `0.9660` | `0.8500` | `0.957` (`177/185`, `0.261`) | `0.972` (`35/36`) | `0.946` (`211/223`, `0.311`) |

### 2. Paired `dev04` LAO `Net@25%` (`noref` vs `base_ens50`, 95% Bootstrap CIs)

| Policy | Model | `np_annotated` `dNet@25%` [95% CI] | `enveda_0_4` `dNet@25%` [95% CI] | `timsbench` | `H_top1` (`dev_0_4`) | `CondA` `np` |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `reach_v4_shift` | `v1_shift_w13c1` | `+0.00026 [-0.00057, +0.00108]` | `+0.00146 [-0.00118, +0.00374]` | `-0.00139` | `0.00000` | `+0.00008` |
| `reach_v4_shift` | `ens50_v1w13_shw13` | `+0.00010 [-0.00072, +0.00090]` | `+0.00073 [-0.00175, +0.00283]` | `-0.00139` | `0.00000` | `+0.00004` |
| `reach_v4_shift` | `ens3way_v1_sh_shw13` | `-0.00017 [-0.00067, +0.00028]` | **`+0.00141 [+0.00036, +0.00270]`** | `-0.00147` | `0.00000` | `+0.00010` |
| `reach_v4_tier_cal` | `v1_shift_w13c1` | `+0.00021 [-0.00073, +0.00114]` | `+0.00126 [-0.00206, +0.00479]` | `-0.00139` | `-0.00030` | `-0.00008` |
| `reach_v4_tier_cal` | `ens50_v1w13_shw13` | `+0.00041 [-0.00052, +0.00138]` | `+0.00227 [-0.00139, +0.00628]` | `-0.00139` | `-0.00030` | `+0.00004` |

### 3. Coupled `boardsim_ac` (`20 x 400`, Strict OOF Specialist Probabilities)

| Policy | Model vs `base_ens50` | Overall `dMRR` [95% CI] | `Class2B` | `Class3A` | `Class3B` | `t1_harms_2b` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `reach_v4_shift` | `v1_shift_w13c1` | `+0.00004 [-0.00078, +0.00091]` | `-0.00013` | `+0.00075` | `-0.00113` | `0` (base `0`) |
| `reach_v4_shift` | `ens50_v1w13_shw13` | `+0.00012 [-0.00071, +0.00098]` | `-0.00016` | `+0.00110` | `-0.00120` | `0` (base `0`) |
| `reach_v4_tier_cal` | `v1_shift_w13c1` | `-0.00020 [-0.00106, +0.00071]` | `+0.00000` | `-0.00002` | `-0.00176` | `0` (base `0`) |
| `reach_v4_tier_cal` | `ens50_v1w13_shw13` | `-0.00003 [-0.00085, +0.00081]` | `-0.00002` | `+0.00065` | `-0.00169` | `0` (base `0`) |

**Takeaway (Part 2A):** `W13-C1` genuinely improves local-isomer discrimination (`+0.022` to `+0.026` OOF AP) and Tier-1 precision (`0.946 -> 1.000`), but placement slot insertion is already gated by `sp_plus_f` (which is already near-saturated at `0.95` P1–3 precision), `Class3B_cluster` slightly regresses (`-0.0011` to `-0.0018`), and `timsbench` drops `-0.00139`. **Do not ship standalone.**

---

## Part 2B: `W13-C1` on `false_promo_reach_kills`

`part2b_false_promo.py` reproduced the exact `boardsim_ac` baseline for `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` (`mean_mrr = 0.43129`, `223` Class 3 false library promotions: `153` Class 3A + `70` Class 3B, and `16` `false_promo_reach_kills` arising from 3 unique molecules across 16 board occurrences: `ev-6e34b02bbeb2de99`, `ev-165ce849e88bb17a`, `ev-be0efb02d3eab9fc`, all with `w13c1_rank_h2` in `20..31` and `w13c1_gap_h2` in `0.056..0.108`).

### 1. Feature Separation: False Class 3 Promotions vs True `Class 1` Library Hits

| Feature (higher = more likely false promo) | All 223 Class 3 vs Class 1 True: AUROC | AP | `rec@5%FP` | 16 `false_promo_reach_kills` vs Class 1 True: AUROC | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`w13c1_gap_h2`** (`max_shortlist_h2 - prom_h2`) | **`0.7619`** | **`0.4638`** | `0.184` | **`0.9048`** | **`0.1031`** |
| **`w13c1_rank_h2`** (1-based H2 rank in shortlist) | `0.7107` | `0.4323` | `0.193` | **`0.9014`** | `0.0980` |
| **`-h2_maxsim`** (raw Head-2 score) | `0.7373` | `0.3649` | `0.175` | **`0.8982`** | `0.0954` |
| **`-w13c1_z_h2`** (Head-2 z-score in shortlist) | `0.5983` | `0.3941` | `0.224` | `0.8771` | `0.0883` |
| `w13c1_rank` (`h75_25` blend rank) | `0.6884` | `0.4103` | `0.193` | `0.8533` | `0.0673` |
| `-h1_bce` (Head-1 FP dot-logit) | `0.6268` | `0.4407` | **`0.372`** | `0.2361` | `0.0139` |
| `-lib_sim` (Track 1A library similarity baseline) | `0.4459` | `0.2189` | `0.099` | `0.3973` | `0.0239` |

### 2. Disagreement Guards on `boardsim_ac` (`20 x 400`) & `dev04_cube`

| Guard Mode & Rule | `boardsim_ac` `dMRR` [95% CI] | `Class1` | `Class2A` | `Class2B` | `Class3A` | `Class3B` | `kills` | `dev04_cube` `twins` (`env` / `tims` / `np04`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`unlock_track2_only`: `gap_h2 > 0.05`** | `+0.00023 [-0.00000, +0.00056]` | **`+0.00000`** | **`-0.00000`** | **`-0.00000`** | **`+0.00074`** | **`+0.00037`** | **`0`** (`-16`) | **`+0.0000 / +0.0000 / +0.0000`** |
| `unlock_track2_only`: `gap_h2 > 0.10` | `+0.00011 [+0.00000, +0.00034]` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00048` | `+0.00000` | `9` (`-7`) | `+0.0000 / +0.0000 / +0.0000` |
| `veto_promo`: `z_h2 < 0.0` | `+0.00026 [+0.00000, +0.00073]` | `+0.00000` | `+0.00114` | `+0.00006` | `+0.00000` | `+0.00000` | `16` (`0`) | `+0.0000 / +0.0000 / -0.0019` |
| `veto_promo`: `rank_h2 > 10` (too aggressive) | `-0.00271 [-0.00641, +0.00036]` | `-0.02404` | `+0.00690` | `+0.00177` | `+0.00076` | `+0.00037` | `0` | `-0.0146 / -0.0588 / -0.0130` |
| **`combined`: `veto(z_h2<0)` + `unlock(gap_h2>0.05)`** | **`+0.00049 [+0.00006, +0.00104]`** | **`+0.00000`** | **`+0.00113`** | **`+0.00006`** | **`+0.00074`** | **`+0.00037`** | **`0`** (`-16`) | `+0.0000 / +0.0000 / -0.0019` |

**Takeaway (Part 2B):** Hard promotion vetoing (`rank_h2 > 10`) is **NO-GO** (destroys `Class1_twins`). By contrast, **`unlock_track2_only` (`w13c1_gap_h2 > 0.05`)** is a **zero-cost, zero-harm stacking guard** (`0` extra Kaggle inference when `W13-C1` is already active on the shortlist): it rescues all `16/16` `false_promo_reach_kills` with exact `0.0000` harm on `Class 1`, `Class 2A`, `Class 2B`, and `dev04_cube` `twins`. Its absolute magnitude (`+0.00023`, or `+0.00049` combined with `veto(z_h2 < 0)`) is modest on its own, so bundle it only when `W13-C1` is already deployed.
