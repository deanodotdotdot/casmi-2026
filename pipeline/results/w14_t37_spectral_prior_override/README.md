# Wave 14-3 Task Card T37: Unanimous Multi-Family Spectral Outlier Override of `npflag` Priors (+ Section 6.2.1 `T07 × T08` Bugfixed Synergy Sweep)

- **Branch:** `exp-w14-t37-spectral-prior-override`
- **Track:** `track3`
- **Verdict:** **`DROP`** (`0.0 CU`, local CPU only, `0` CASMI reads, `0` `sealed_1_3` reads, `0` `external_check` rows)
- **Code & Tests:**
  - `pipeline/isomer_rank/unanimous_prior_override.py` (opt-in, default-OFF `0.0` diff, pure NumPy, zero `pipeline.results` imports)
  - `pipeline/tests/test_w14_t37_spectral_prior_override.py` (`7/7` passing)
- **Scripts & Records:**
  - `pipeline/results/w14_t37_spectral_prior_override/run_step0_t07_t08_synergy.py` -> `t07_t08_synergy_dev.json`
  - `pipeline/results/w14_t37_spectral_prior_override/run_step1_t37_eval.py` -> `t37_dev_eval.json`

## Executive Summary

1. **Step 0 (Section 6.2.1 `T07 × T08` Bugfixed Synergy Sweep — Actionable `T33` Input):**
   Stacking bugfixed `T07` (`build/w14_t07_w13c1_bugfixes/w13c1_v2_dev04_scores_t07.parquet`, `392,505` rows, `0` `external_check`, SHA-256 `7acc6051d11ce583ec6cf731badcf84272a8463b7be792c533594ad6384fa235`) with `T08` (`mol_top1_pubchem`, exact `stdR == 1.0`, `max_abs_std_ratio_err <= 6.7e-16`, `h1_frac = 0.25`, shortlist-only `argmax` and shortlist-recomputed z-scores) achieves a clean Pareto optimum at **`w_base = 0.02`** with **`w_pub in {0.25, 0.35}`**:
   - `wb020_wpub250`: `dev04_cube noref` vs shipped old `w=0.015`: `enveda_0_4 +0.0030`, `timsbench +0.0000`, `np_0_4 +0.0006`, `dev_pubchem_only +0.0160`, `dev_0_4 +0.0020`; `boardsim_ac dev_2_3` default **`+0.001557 [+0.000398, +0.003370]`**, M6 **`+0.001107 [+0.000261, +0.002470]`** (`C2A +0.002735`, `C2B +0.003935`).
   - `wb020_wpub350`: `dev04_cube noref` vs shipped old `w=0.015`: `enveda_0_4 +0.0030`, `timsbench +0.0000`, `np_0_4 +0.0009`, `dev_pubchem_only +0.0147`, `dev_0_4 +0.0020`; `boardsim_ac dev_2_3` default **`+0.002073 [+0.000503, +0.004566]`**, M6 **`+0.001892 [+0.000417, +0.004454]`** (`C1 +0.00191`, `C2A +0.003474`, `C2B +0.003569`).
   - All `w_base >= 0.05` degrade `enveda_0_4` (`-0.0030` to `-0.0060`), `timsbench` (`-0.0392` at `>= 0.08`), and `Class 2A` (`-0.00023` to `-0.00642`).

2. **Step 1 (`T37` Unanimous Multi-Family Spectral Outlier Override — `DROP`):**
   - Stacked on `T07+T08` (`w_base=0.02, w_pub=0.25`), **0 of 12** override configurations (`k_fam in {3, 4}`, `tau_gap in {0.75, 1.00, 1.50, 2.00}`, attenuated `alpha=2.0` and `waive_full_gap=True`) achieve CI > 0 on `boardsim_ac dev_2_3` under either default or `M6` joint weights.
   - Strict 5-fold cluster-disjoint nested OOF on `boardsim_ac dev_2_3` **fails the Section 6.1 gate**:
     - Under `M6` or `default` selection (`C2A >= -0.0010`): consensus `k3_tau150_a20` (`4/5` folds, fold 3 selects `t37_off`), OOF default **`-0.000137 [-0.001246, +0.000852]`**, M6 **`-0.000095 [-0.000722, +0.000470]`** (`C1 +0.000000`, `C2A -0.000306`, `C2B -0.000348`).
     - Under strict `C2A >= 0.0`: **`t37_off` wins 5/5 folds** (`+0.000000`).
   - Mandatory 5-seed shuffled-spectrum null control (`k3_tau150_a20`, seeds `101..105`) **passes** (`mean_default = -0.000077`, `mean_m6 = -0.000044`, `mean_c2b = -0.000380`, all `<= +0.0002`), proving the override is not a prior-shrinkage artifact.
   - Because `dev_2_3` nested OOF failed, **`sealed_1_3` was NOT read (`0` reads)** and T37 is declared an honest **`DROP`**.

---

## Step 0: Section 6.2.1 `T07 × T08` Bugfixed Synergy Pareto Table

All rows use bugfixed `w13c1_v2_dev04_scores_t07.parquet` (`h1_frac = 0.25`, exact `stdR == 1.0`, `max_abs_std_ratio_err <= 6.7e-16`), compared against shipped old `W13-C1` (`w = 0.015`, uniform). `w_pub = 0.00` denotes T08 OFF (`mode = "uniform"`, `w_eff = w_base`).

| Config | `dev04` `enveda` | `dev04` `tims` | `dev04` `np_0_4` | `dev04` `pubchem` | `dev04` `all` | `dev_2_3` Default [95% CI] | `dev_2_3` M6 [95% CI] | `C2A` | `C2B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wb015_wpub000` | +0.0000 | +0.0000 | +0.0000 | +0.0003 | +0.0001 | +0.00003 [-0.00006, +0.00016] | +0.00003 [-0.00003, +0.00013] | +0.00021 | -0.00009 |
| `wb015_wpub250` | +0.0030 | +0.0000 | +0.0005 | +0.0158 | +0.0020 | +0.00150 [+0.00035, +0.00328] | +0.00107 [+0.00023, +0.00241] | +0.00274 | +0.00364 |
| `wb015_wpub350` | +0.0030 | +0.0000 | +0.0009 | +0.0145 | +0.0019 | +0.00201 [+0.00043, +0.00448] | +0.00186 [+0.00037, +0.00443] | +0.00347 | +0.00328 |
| `wb020_wpub000` | +0.0000 | +0.0000 | +0.0001 | +0.0006 | +0.0001 | +0.00010 [-0.00003, +0.00029] | +0.00007 [-0.00001, +0.00020] | +0.00021 | +0.00019 |
| **`wb020_wpub250`** | **+0.0030** | **+0.0000** | **+0.0006** | **+0.0160** | **+0.0020** | **+0.00156 [+0.00040, +0.00337]** | **+0.00111 [+0.00026, +0.00247]** | **+0.00274** | **+0.00394** |
| **`wb020_wpub350`** | **+0.0030** | **+0.0000** | **+0.0009** | **+0.0147** | **+0.0020** | **+0.00207 [+0.00050, +0.00457]** | **+0.00189 [+0.00042, +0.00445]** | **+0.00347** | **+0.00357** |
| `wb030_wpub000` | +0.0000 | +0.0000 | +0.0000 | +0.0024 | +0.0005 | +0.00011 [-0.00011, +0.00042] | +0.00005 [-0.00010, +0.00026] | +0.00022 | +0.00054 |
| `wb030_wpub250` | +0.0030 | +0.0000 | +0.0006 | +0.0163 | +0.0021 | +0.00151 [+0.00033, +0.00331] | +0.00108 [+0.00023, +0.00240] | +0.00265 | +0.00378 |
| `wb030_wpub350` | +0.0030 | +0.0000 | +0.0009 | +0.0150 | +0.0021 | +0.00203 [+0.00042, +0.00454] | +0.00186 [+0.00037, +0.00444] | +0.00339 | +0.00342 |
| `wb050_wpub000` | -0.0060 | +0.0000 | -0.0007 | +0.0072 | +0.0012 | -0.00053 [-0.00198, +0.00026] | -0.00045 [-0.00161, +0.00016] | -0.00264 | +0.00032 |
| `wb050_wpub250` | -0.0030 | +0.0000 | -0.0005 | +0.0170 | +0.0021 | +0.00090 [-0.00097, +0.00287] | +0.00057 [-0.00088, +0.00200] | -0.00023 | +0.00391 |
| `wb050_wpub350` | -0.0030 | +0.0000 | -0.0001 | +0.0158 | +0.0020 | +0.00143 [-0.00072, +0.00403] | +0.00136 [-0.00056, +0.00403] | +0.00051 | +0.00357 |
| `wb080_wpub000` | -0.0059 | -0.0392 | -0.0020 | +0.0106 | +0.0010 | -0.00085 [-0.00279, +0.00032] | -0.00074 [-0.00218, +0.00018] | -0.00505 | +0.00114 |
| `wb080_wpub250` | -0.0030 | -0.0392 | -0.0018 | +0.0172 | +0.0015 | +0.00043 [-0.00190, +0.00243] | +0.00018 [-0.00161, +0.00169] | -0.00268 | +0.00417 |
| `wb080_wpub350` | -0.0030 | -0.0392 | -0.0014 | +0.0160 | +0.0015 | +0.00090 [-0.00162, +0.00355] | +0.00093 [-0.00123, +0.00351] | -0.00218 | +0.00382 |
| `wb120_wpub000` | -0.0059 | -0.0392 | -0.0018 | +0.0155 | +0.0026 | -0.00022 [-0.00333, +0.00308] | +0.00023 [-0.00269, +0.00428] | -0.00642 | +0.00284 |
| `wb120_wpub250` | -0.0030 | -0.0392 | -0.0019 | +0.0194 | +0.0022 | +0.00100 [-0.00229, +0.00472] | +0.00114 [-0.00192, +0.00529] | -0.00401 | +0.00521 |
| `wb120_wpub350` | -0.0030 | -0.0392 | -0.0016 | +0.0182 | +0.0021 | +0.00154 [-0.00198, +0.00573] | +0.00194 [-0.00143, +0.00672] | -0.00329 | +0.00500 |

---

## Step 1: T37 Unanimous Multi-Family Spectral Outlier Override Results (`t37_dev_eval.json`)

Base stack: `T07+T08` (`w_base=0.02, w_pub=0.25, h1_frac=0.25`). All 12 configs skip `promoted == True` molecules directly (`promoted_direct_modified == 0`).

### 1. `boardsim_ac dev_2_3` Grid (Incremental vs `T07+T08`)

| Config | Trig (`2A`/`2B`) | Default [95% CI] | M6 Joint [95% CI] | `C1` | `C2A` | `C2B` |
|---|---:|---:|---:|---:|---:|---:|
| `k3_tau075_a20` | 580 (18/254) | +0.00005 [-0.00242, +0.00162] | -0.00014 [-0.00171, +0.00089] | -0.00035 | -0.00154 | +0.00226 |
| `k3_tau100_a20` | 532 (15/232) | +0.00014 [-0.00194, +0.00151] | -0.00008 [-0.00145, +0.00083] | -0.00035 | -0.00154 | +0.00275 |
| `k3_tau100_waive` | 532 (15/232) | -0.00117 [-0.00455, +0.00093] | -0.00125 [-0.00381, +0.00033] | -0.00139 | -0.00496 | +0.00100 |
| `k3_tau150_a20` | 420 (10/183) | +0.00074 [-0.00065, +0.00187] | +0.00041 [-0.00038, +0.00105] | +0.00000 | -0.00031 | +0.00402 |
| `k3_tau150_waive` | 420 (10/183) | -0.00030 [-0.00261, +0.00119] | -0.00034 [-0.00180, +0.00065] | -0.00035 | -0.00154 | +0.00052 |
| `k3_tau200_a20` | 299 (9/128) | +0.00014 [-0.00105, +0.00101] | +0.00006 [-0.00061, +0.00057] | +0.00000 | -0.00031 | +0.00102 |
| `k4_tau075_a20` | 348 (8/178) | -0.00024 [-0.00253, +0.00125] | -0.00029 [-0.00175, +0.00072] | -0.00031 | -0.00144 | +0.00070 |
| `k4_tau100_a20` | 327 (7/169) | +0.00007 [-0.00202, +0.00143] | -0.00011 [-0.00146, +0.00080] | -0.00031 | -0.00144 | +0.00223 |
| `k4_tau100_waive` | 327 (7/169) | -0.00102 [-0.00401, +0.00090] | -0.00087 [-0.00301, +0.00049] | -0.00031 | -0.00400 | -0.00039 |
| `k4_tau150_a20` | 269 (5/136) | +0.00055 [-0.00083, +0.00160] | +0.00030 [-0.00048, +0.00091] | +0.00000 | -0.00031 | +0.00308 |
| `k4_tau150_waive` | 269 (5/136) | -0.00044 [-0.00277, +0.00102] | -0.00040 [-0.00186, +0.00055] | -0.00031 | -0.00144 | -0.00031 |
| `k4_tau200_a20` | 202 (5/101) | +0.00014 [-0.00105, +0.00101] | +0.00006 [-0.00061, +0.00057] | +0.00000 | -0.00031 | +0.00102 |

### 2. Strict 5-Fold Cluster-Disjoint Nested OOF (`boardsim_ac dev_2_3`)

- `m6_obj_c2a_ge_m001` (`C2A >= -0.0010`): consensus `k3_tau150_a20` (`4/5` folds: `0,1,2,4` chose `k3_tau150_a20`, fold `3` chose `t37_off`), OOF default **`-0.000137 [-0.001246, +0.000852]`**, M6 **`-0.000095 [-0.000722, +0.000470]`**, `C1 +0.000000`, `C2A -0.000306`, `C2B -0.000348`.
- `default_obj_c2a_ge_m001`: identical selection and OOF (`-0.000137` default / `-0.000095` M6).
- `m6_obj_c2a_ge_0` (`C2A >= 0.0`): consensus **`t37_off` (`5/5` folds)**, OOF `+0.000000`.

### 3. Mandatory 5-Seed Shuffled-Spectrum Null Control (`k3_tau150_a20`)

Permuting the shortlisted spectral vector across candidates within each `!promoted` molecule while keeping `(tot_base, prior, is_annotated)` fixed (`seeds = 101..105`):
- `s=101`: `def +0.000000, M6 +0.000000, C2B +0.000000` (`trig=233`)
- `s=102`: `def +0.000000, M6 +0.000000, C2B +0.000000` (`trig=251`)
- `s=103`: `def +0.000063, M6 +0.000036, C2B +0.000313` (`trig=232`)
- `s=104`: `def +0.000000, M6 +0.000000, C2B +0.000000` (`trig=223`)
- `s=105`: `def -0.000447, M6 -0.000258, C2B -0.002214` (`trig=234`)
- **Mean:** `default = -0.000077`, `M6 = -0.000044`, `C2B = -0.000380` (**PASS `<= +0.0002`**).

### 4. `dev04_cube` Incremental vs `T07+T08` (`noref`)

- `k3_tau150_a20`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, `np_0_4 +0.0000`, `dev_pubchem_only +0.0000`, `dev_0_4 +0.0003`, `enveda+timsbench (n=185) +0.0000 [0.0, 0.0]`.
- `k4_tau150_a20`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, `np_0_4 +0.0000`, `dev_pubchem_only +0.0020`, `dev_0_4 +0.0003`.

## Why It Failed

Even when a `PubChem-only` shortlisted candidate leads the best annotated rival in `3/4` or `4/4` independent neural families (`ens4`, `GLACIER v2`/`ICEBERG`, `FLARE v2`, bugfixed `W13-C1 H1+H2`) by `>= 1.50` shortlist sigma, the rule still fires on `5–10` `Class 2A` curated natural products (hurting `Class 2A` by `-0.00031` to `-0.00496`) while capturing at most `+0.00402` of `M9`'s `+0.1064` `Class 2B` headroom. In strict 5-fold cluster-disjoint nested OOF, the small fixed-grid point lift (`+0.00074` default / `+0.00041` M6) reverses to negative (`-0.000137` default / `-0.000095` M6), and `5/5` folds choose `t37_off` under `C2A >= 0.0`. Full-gap waivers (`waive_full_gap=True`) perform even worse because unannotated decoys with large neural gaps can outscore true curated answers, and aggressive overrides before `Stage 4 batch_delta_net` also induce minor indirect rank shifts (`1–5` obs) on promoted molecules.

## Proposed 9-Key `graveyard.jsonl` Line (for Integrator)

```json
{"id": "w14-t37-spectral-prior-override-05dec", "date": "2026-12-05", "track": "track3", "idea": "T37: Unanimous 3-of-4 or 4-of-4 neural-family (ens4, GLACIER v2/ICEBERG, FLARE v2, bugfixed W13-C1 H1+H2) shortlist spectral-outlier override waiving or attenuating the frozen log(30) npflag prior gap on !promoted molecules", "verdict": "DROP", "evidence": "0-CU eval stacked on bugfixed T07+T08 (w_base=0.02, w_pub=0.25, 0 CASMI / 0 sealed_1_3 reads, 7/7 unit tests): on boardsim_ac dev_2_3 (20x400), 0/12 grid configs (k_fam in {3,4}, tau_gap in {0.75,1.0,1.5,2.0}, alpha=2.0 or full waiver) had CI>0 under default or M6 weights (best single cell k3_tau150_a20: default +0.00074 [-0.00065,+0.00187], M6 +0.00041 [-0.00038,+0.00105], C2A -0.00031, C2B +0.00402; full waivers negative -0.00117..-0.00030). Strict 5-fold cluster-disjoint nested OOF failed: default -0.000137 [-0.001246,+0.000852], M6 -0.000095 [-0.000722,+0.000470], C2A -0.000306, C2B -0.000348 (and 5/5 folds chose t37_off under C2A>=0). 5-seed shuffled-spectrum null control passed (mean default -0.000077, M6 -0.000044 <= +0.0002). dev04_cube incremental noref: enveda_0_4 +0.0000, timsbench +0.0000, dev_0_4 +0.0003. Step 0 T07xT08 synergy sweep confirmed wb020_wpub250/350 as the Pareto optimum (dev04 enveda +0.0030, np_0_4 +0.0006/+0.0009, dev_pubchem_only +0.0160/+0.0147; dev_2_3 default +0.00156/+0.00207, M6 +0.00111/+0.00189, all CIs > 0).", "why_failed": "Even at >=1.50 shortlist sigma with 3/4 or 4/4 neural-family agreement, overriding npflag priors on unannotated shortlist leaders still triggers false overrides on 5-10 Class 2A curated natural products while recovering <=+0.0040 on Class 2B, reversing to negative (-0.000137 default / -0.000095 M6) in strict 5-fold cluster-disjoint nested OOF.", "rule": "Do not apply threshold-based or attenuated shortlist spectral-outlier overrides to waive npflag prior gaps on top of T07+T08; keep frozen priors intact and use T07+T08 (w_base=0.02, w_pub=0.25-0.35, stdR==1.0) for Class 2B gains.", "ref": "pipeline/results/w14_t37_spectral_prior_override/README.md"}
```
