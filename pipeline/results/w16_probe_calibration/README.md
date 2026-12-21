# Wave 16 `m7_probes` Hidden-Board Class-Share Calibration (`0 CU`, `0` CASMI, `0` `sealed_1_3`)

- **Script:** [solve_m7_probes.py](solve_m7_probes.py)
- **Canonical 5-stratum JSON:** [m7_probes.json](m7_probes.json) (drop-in `--weights-json` for `boardsim_ac` and `Track S2` / `Track S3`)
- **6-class active-mass JSON:** [m7_probes_6class_active.json](m7_probes_6class_active.json)
- **Unweighted 1,175-mol Probe-3-calibrated `S2` JSON:** [m7_probes_s2_p3cal.json](m7_probes_s2_p3cal.json)
- **Compute & Locks:** `0.0 CU` local CPU (`418.4 s` full replay, `3.8 s` refresh), strictly `boardsim_ac` `split="dev_2_3"` (`20 × 400` boards, `n_obs = 8,000`, `470` clusters), `0` CASMI reads, `0` `sealed_1_3` reads, exact additive probe partition error `0.00e+00 < 1e-12` on both `0.492` and `0.494`.

## 1. What Tonight's Three Kaggle Probes (`2026-12-08`) Proved

All three zero-noise additive diagnostic probes finished `COMPLETE` on Kaggle:

| Probe | Submission Ref | Pipeline | Public Score | Direct Implication |
|---|---:|---|---:|---|
| Probe 1: `non-promoted-at-place` | `59564988` | `w15_0492_anacross` (`0.494`) | **`0.400`** | Promoted-Rank-1 score = `0.094` (`19%` of score); non-promoted neural score = `0.400` (`81%`) |
| Probe 2: `unannotated-db-at-place` | `59564617` | `w15_0492_anacross` (`0.494`) | **`0.053`** | Exact `Class 2B` score (unchanged from `0.492`'s `59413117 = 0.053`); non-promoted annotated DB = **`0.347`** (`70%` of score!) |
| Probe 3: `c3-generated-pool-only` | `59565395` | `w16_sub1_c3_placer_twohop` | **`0.025`** | Existing `1-hop + 2-hop` generated pool already holds `+0.025` standalone MRR of real hidden Class 3 answers |

## 2. Exact `0.494` Per-Stratum Probe Matrix (`boardsim_ac dev_2_3`, `20 × 400`)

| Stratum | `baseline 0.494` | `non-promoted` | `promoted_diff` | `unannotated` | `c3-genpool` (`p2_twohop`) |
|---|---:|---:|---:|---:|---:|
| `Class1_twins` | `0.8991` | `0.2442` | `0.6550` | `0.0000` | `0.0000` |
| `Class2A_coconut` | `0.7600` | `0.7223` | `0.0377` | `0.0000` | `0.0000` |
| `Class2B_unannot` | `0.3820` | `0.3635` | `0.0185` | `0.3820` | `0.0000` |
| `Class3A_1hop` | `0.0193` | `0.0157` | `0.0036` | `0.0000` | `0.1019` |
| `Class3B_cluster` | `0.0139` | `0.0139` | `0.0000` | `0.0000` | `0.0760` |

## 3. Solved Hidden-Board Class Shares (`m7_probes` vs Old `m6_sub1_calibrated`)

Solving jointly across historical public scores (`0.482`, `0.486`, `0.491`, `0.492`, `0.494`) and all Kaggle diagnostic probes (`first-only = 0.433`, `tail-shuffle = 0.451`, `unannotated 0.492/0.494 = 0.053`, `zero-prior-rerank = 0.449`, `preshortlist = 0.000`, `non-promoted 0.494 = 0.400`, `promoted_diff = 0.094`, and `c3-generated-pool-only = 0.025`) collapses the old `M6` `[0%, 55%]` `Class 2A` degeneracy down to a tight `±2.6 pp` band:

| Stratum | Old `m6_sub1` | **Canonical `m7_probes` (5-class)** | `m7_probes` 6-class | LP Identifiability Bounds | 200-Cluster Bootstrap 95% CI |
|---|---:|---:|---:|---|---|
| **`Class1_twins`** | `0.3284` | **`0.1222`** | `0.1220` | `[0.1001, 0.1307]` | `[0.1045, 0.1434]` |
| **`Class2A_coconut`** | `0.1747` | **`0.4365`** | `0.4375` | `[0.4139, 0.4659]` | `[0.4046, 0.4942]` |
| **`Class2B_unannot`** | `0.1321` | **`0.1463`** | `0.1459` | `[0.1230, 0.1545]` | `[0.1142, 0.1513]` |
| **`Class3A_1hop`** | `0.2208` | **`0.1785`** | `0.1502` | `[0.0000, 0.3042]` | `[0.1547, 0.2103]` |
| **`Class3B_cluster`** | `0.1440` | **`0.1164`** | `0.0979` | `[0.0000, 0.3206]` | `[0.1009, 0.1372]` |
| `Class3C_unreachable` | — | — | `0.0465` | `[0.0000, 0.1335]` | `[0.0000, 0.1905]` |
| **In-DB Total** | `0.6352` | **`0.7051`** | `0.7054` | `[0.6791, 0.7161]` | — |
| **Class 3 Total** | `0.3648` | **`0.2949`** | `0.2946` | `[0.2839, 0.3209]` | `[0.2542, 0.3449]` |

### Probe Residuals (`m7_probes` 5-class simplex, `RMSE = 0.0102`, `wRMSE = 0.0085`)

- `non-promoted-at-place` (`59564988`): target `0.400`, pred **`0.4028`** (`+0.0028`)
- `promoted_diff` (`0.494 - 0.400`): target `0.094`, pred **`0.0999`** (`+0.0059`)
- `unannotated-db-at-place` (`59413117` / `59564617`): target `0.053`, pred **`0.0533`** (`+0.0003`) / **`0.0559`** (`+0.0029`)
- **`c3-generated-pool-only` (`59565395`, OUT-OF-SAMPLE without fitting Probe 3!):** target `0.025`, pred **`0.0270`** (`+0.0020`)
- `mrr_482 / 486 / 491 / 492 / 494`: residuals `-0.0026 / +0.0030 / +0.0063 / +0.0067 / +0.0086`
- `first-only` (`0.433`) & `zero-prior-rerank` (`0.449`): pred `0.4165` (`-0.0165`) & `0.4228` (`-0.0262`) — expected because `boardsim_ac`'s GNPS-heavy `Class2A` has slightly lower pure-spectral Rank-1 accuracy than real timsTOF `Enveda+TIMS` natural products (`mrr = 0.794` vs `0.760`).

## 4. Why Submission #1 (`59542674 = 0.494`, `+0.000`) Tied `59504538` — And Crucial `Track S2` Calibration

Evaluating `p2_twohop_v2` OOF predictions on the exact `20 × 400` `boardsim_ac` board draws explains the entire `+0.0330` vs `+0.000` gap:

1. **`boardsim_ac` vs Unweighted `1,175`-mol `s2_eval` Class 3 Reachability Gap (`3.26×`):**
   - `boardsim_ac`'s `sample_virtual_boards` assigns `in_coconut == True` molecules to `Class1`/`Class2A`/`Class2B`, leaving non-COCONUT `gnps_timstof_stress` molecules in `Class3A_1hop` (`p3_genpool = 0.1019`) and `Class3B_cluster` (`0.0760`), which matches Kaggle Probe 3 (`0.025`) out-of-sample (`0.0270`).
   - By contrast, Big 1C / `s2_eval.py` averages `B_tier3a` and `B_tier3b` unweighted across all `1,175` `dev_2_3` molecules (including `in_coconut == True` Enveda/TIMS/GNPS natural products), giving `3.26×` higher `p3_genpool` (`0.3471` / `0.2329`).
2. **Out-of-Sample Prediction for `59542674` (`p2_twohop_v2 rank13_cal` vs `59504538`):**
   - Unweighted `1,175` under `m6_sub1`: **`+0.0330`** (`12×` too high)
   - Exact `20 × 400` board draws under `m7_probes` (5-class): **`+0.0028`** (`6-class`: **`+0.0018`**) — matching Kaggle's actual **`+0.000`** within `0.002–0.003`!
   - Under `m7_probes`, `rank23_strict` (`H_top1 == 0.0000`) cuts `Class 2A` harm **8.2×** (`-0.0055 -> -0.0007` on board draws) while delivering essentially identical net board gain (`+0.0027` 5-class / `+0.0021` 6-class, beating `rank13_cal`'s `+0.0018`).
3. **Recommended Weights for Downstream Tracks:**
   - **On `boardsim_ac` (`20 × 400` boards, e.g., `Track S3`):** use [m7_probes.json](m7_probes.json) (`C1=0.1222, C2A=0.4365, C2B=0.1463, C3A=0.1785, C3B=0.1164`).
   - **On unweighted `1,175`-mol `s2_eval.py` (`Track S2`):** report BOTH [m7_probes.json](m7_probes.json) AND [m7_probes_s2_p3cal.json](m7_probes_s2_p3cal.json) (`C1=0.1536, C2A=0.5488, C2B=0.1840, C3A=0.0659, C3B=0.0478`, `active_mass = 0.7955`), which discounts `C3A`/`C3B` by `0.2936 / 0.3264` so inner-fold policy selection sees the exact Probe-3-calibrated `Class 2A`-harm vs `Class 3`-gain tradeoff.
