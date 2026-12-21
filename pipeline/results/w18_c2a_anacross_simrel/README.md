# Wave 18 Class 2A Experiment 3 (`w18-c2a-anacross-simrel`): Expanded Relative Pools for `F7-AnaCross` and `GLACIER`-Residual Peak Transfer (`G2-ResTransfer`)

- **Branch:** `w18-c2a-anacross-simrel`
- **Verdict:** **`DROP`** (no production code changed; shipped `w15_0492_anacross` `0.494` remains the Class 2A baseline)
- **GPU Compute:** `3.90 CU` actual VM wall-clock spend (`<= 6.00 CU` cap; Colab session `-s w18-c2a-anacross-simrel` verified stopped)
- **Data Locks:** `0` CASMI files read, `0` `sealed_1_3` board episodes evaluated, `0` `external_check` rows scored, `0` `final_slice_t1.txt` reads (full read-provenance disclosed below)

## Executive Summary

This experiment tested two orthogonal Class 2A upgrades on top of our proven `0.494` pipeline (`w15_0492_anacross`, 2-seed `F7-AnaCross` at `w = 0.25` over clean `0.492`):

1. **Arm A — Expanded Relative Pool for Shipped 2-Seed `F7-AnaCross` (`anacross_seed1.pt` + `anacross_seed2.pt`):**
   - **Arm A1 (Real-Only External Augmentation):** Added permitted CC0 real spectra from `metasci_clean.parquet` (`846` timsTOF spectra) and `extlib_gapfill_0iso.parquet` (`41,798` spectra) to `combined.parquet`, adding `+3,832` unique structures (`271,096 -> 274,928`) and augmenting `1,870` existing structures (`+42,644` usable spectra, zero hide-key leaks).
   - **Arm A2 (COCONUT-839k `GLACIER v2` Predicted-Relative Backfill):** Augmented Arm A1 with `419,206` disjoint COCONUT 2.0 natural products (`839,012` predicted pos/neg timsTOF spectra) under three policies: `backfill_only_missing` (`n_real == 0`), `backfill_below_t060` (`max_T_real < 0.60` or `n_real < 8`), and `union_top8`.
2. **Arm B — `GLACIER`-Residual Unexplained-Peak Transfer (`G2-ResTransfer`) and Over-Predicted False-Peak Discounting:**
   - **Mechanism B1 (`G2-ResTransfer`):** Simulated `GLACIER v2` (`merge204060`, `allow_tf32=False`) on all `77,703` unique `T >= 0.45` measured structural relatives (`74,411` pos + `13,937` neg), extracted unexplained real peaks `R_unexp(r) = max(0, S_real(r) - alpha * S_G2(r))`, and scored candidate-vs-query matches (direct, `dM`-shifted, and neutral-loss) minus a null shift baseline (`P3 blind == 0.0`, `P3 stereo == 0.0`).
   - **Mechanism B2 & B3 (Over-Predicted False-Peak Discounting & Peak Injection):** Simulated `GLACIER v2` on all `18,292` unique Enveda + TIMS Bench shortlisted candidates (`[M+H]+`), discounted peaks that `GLACIER v2` over-predicts on measured relatives (`S_G2(r) \ S_real(r)`), and tested both standalone and stacked replay against exact `0.494`.

### Why the Overall Verdict Is `DROP`

- **Arm A1 (`arm_a1_extlib`, real external spectra only) is cleanly directionally positive but far below the production KEEP bar (`INCONCLUSIVE / sub-threshold`):** At exact `w = 0.25` (1-variable swap vs `0.494`), it improves `S_sel` `np_eq` (`+0.01852 -> +0.01947`), keeps `enveda_0_4` (`+0.000000`, `0/0/168`) and `timsbench` (`+0.000000`, `0/0/17`) non-negative, wins `3/0` on `public_np_0_4` (`+0.000653`), and achieves a CI-positive overall `boardsim_ac dev_2_3` `m7_probes` delta of **`+0.000242 [+0.000010, +0.000438]`**. However, **`Class2A_coconut` is literally `+0.000000`** (all lift comes from `Class2B_unannot` `+0.001685` driven by 3 Public NP molecules), nested 5-fold OOF slips to `-0.000113` (`enveda = -0.002976`), and `+0.00024` does not clear the C2A KEEP gate or justify shipping extra reference assets.
- **Arm A2 (`COCONUT-839k GLACIER v2` predicted relatives) is a decisive `DROP`:** Although COCONUT-839k cuts zero-relative rates in half (`13.90% -> 6.89%` Enveda; `11.29% -> 3.59%` TIMS Bench), lifts `T >= 0.60` coverage from `34.82% -> 53.96%` (Enveda) and `26.18% -> 49.59%` (TIMS Bench), and rescues the TIMS Bench slip `ev-054ce0e8ddfa13d8` (`0.5 -> 1.0`, `timsbench = +0.019608`), feeding `GLACIER v2`-predicted spectra into real-trained `F7-AnaCross` **monotonically degrades** both orthogonal residual signal and paired replay across all three backfill policies (`S_sel np_eq`: `+0.01852 -> +0.00834 -> +0.00365 -> -0.00309`; `dev_0_4`: `-0.001306 -> -0.001823 -> -0.003021`; `boardsim_ac m7_probes`: `-0.000102 -> -0.001022 -> -0.004964`). Two causes explain this cleanly: `B_full` already contains `GLACIER v2` directly on the candidate (so synthetic neighbor spectra carry little orthogonal residual), and dense 100-peak synthetic spectra create a train-test distribution shift inside real-trained `F7-AnaCross` slates even when restricted to `n_real == 0`.
- **Arm B (`G2-ResTransfer` + Mechanism B2/B3) is a decisive `DROP`:**
  - Mechanism B1 confirms the physics intuition on `S_sel` — subtracting `GLACIER v2` more than doubles Enveda orthogonal residual over the raw-real control (`+0.03957` / `+0.03792` vs `+0.01581`) and boosts `gnps_0_4` (`+0.006890`), `dev_0_4` (`+0.003665`), `timsbench` (`+0.029412`), and `Class2B_unannot` (`+0.009047`). However, it **fails `P1_compat_null` and `exposure_did` (`+0.3976` half-integer null)**, drops `enveda_0_4` monotonically (`-0.005952` at `w = 0.03` to `-0.021269` at `w = 0.12`), and loses on `boardsim_ac m7_probes` (`-0.001186 [-0.007873, +0.004589]`, `Class2A_coconut = -0.004417`). A follow-up 0-CU diagnostic (`diag_arm_b_intnull.py`) switching to 16 integer organic-lattice null shifts (`k * 1.0005` Da, `lambda = 0`) cut `exp_DiD` in half (`+0.3976 -> +0.2021`) and reduced the `w = 0.03` Enveda drop to `+0.000000`, but still failed `P1` (`ans_z = +0.4691`), failed `exp_DiD` (`+0.2021`), and dropped `enveda_0_4` at `w >= 0.05` (`-0.000992` to `-0.009127`) because shared organic neutral losses (`H2O`, `CO`, `CO2`, `CH2`) create an irreducible positive match rate on candidates that have measured relatives even against foreign donor spectra.
  - Mechanism B2 (over-predicted false-peak discounting) raised standalone `GLACIER v2` MRR@25 on Enveda (`+0.018652`, `0.392295 -> 0.410948`, `40/40` W/L) while lowering TIMS Bench (`-0.020475`, `4/5` W/L), and lowered `enveda_0_4` at every weight (`-0.004673` to `-0.018601`) when stacked on top of `0.494`. Mechanism B3 (unnormalized peak injection) collapsed standalone MRR@25 (`-0.2327` Enveda, `-0.1038` TIMS Bench).

---

## 1. Zero-CU Coverage Audit (`coverage_audit.json`)

Pools (strictly stereo-free `ik14` / `strip_smiles`, zero self-matches, full shortlisted candidate set + `hide_noref` excluded; `0` hide-key leaks into new `extlib` or `coconut`):
- Shipped `combined.parquet`: `271,096` allowed reference structures.
- Arm A1 (`combined ∪ metasci_clean ∪ extlib_gapfill_0iso`): `274,928` allowed structures (`+3,832` new unique structures, `1,870` existing structures augmented, `+42,644` usable real spectra).
- Arm A2 COCONUT-839k `GLACIER v2` store (`coconut_glacier_parents.parquet`): `419,206` allowed disjoint structures (`839,012` pos+neg predicted spectra).

| Dataset (`n_rows`) | Pool Mode | Zero-Rel Rate | `max_T >= 0.50` | `max_T >= 0.60` | `max_T >= 0.70` | Median `max_T` | Top-8 New ExtLib Slots | Top-8 COCONUT-G2 Slots |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Enveda (`16,747`)** | `base_combined` | 13.90% | 55.46% | 34.82% | 19.34% | 0.5200 | 0.00% | 0.00% |
| | `arm_a1_extlib` | 13.84% | 55.59% | 35.00% | 19.44% | 0.5208 | 1.78% | 0.00% |
| | `arm_a2_bf_missing` | 6.89% | 58.37% | 37.03% | 20.89% | 0.5333 | 1.69% | 5.57% |
| | `arm_a2_bf_t060` | 6.89% | 71.93% | 53.96% | 30.53% | 0.6129 | 0.94% | 43.51% |
| | `arm_a2_union_top8` | 6.89% | 71.93% | 53.96% | 36.56% | 0.6200 | 0.67% | 67.29% |
| **TIMS Bench (`1,700`)** | `base_combined` | 11.29% | 50.77% | 26.18% | 11.24% | 0.5000 | 0.00% | 0.00% |
| | `arm_a1_extlib` | 11.18% | 50.94% | 26.24% | 11.35% | 0.5000 | 2.30% | 0.00% |
| | `arm_a2_bf_missing` | 3.59% | 53.65% | 27.41% | 11.71% | 0.5086 | 2.17% | 5.49% |
| | `arm_a2_bf_t060` | 3.59% | 71.23% | 49.59% | 22.77% | 0.5955 | 0.95% | 53.59% |
| | `arm_a2_union_top8` | 3.59% | 71.23% | 49.59% | 29.06% | 0.5955 | 0.65% | 72.37% |
| **Public NP (`83,985`)** | `base_combined` | 13.93% | 58.34% | 39.21% | 22.57% | 0.5397 | 0.00% | 0.00% |
| | `arm_a1_extlib` | 13.85% | 58.46% | 39.34% | 22.64% | 0.5402 | 1.61% | 0.00% |
| | `arm_a2_bf_missing` | 6.56% | 61.80% | 41.61% | 24.03% | 0.5541 | 1.51% | 6.21% |
| | `arm_a2_bf_t060` | 6.56% | 77.05% | 61.68% | 35.62% | 0.6415 | 0.77% | 45.87% |
| | `arm_a2_union_top8` | 6.56% | 77.05% | 61.68% | 43.95% | 0.6667 | 0.49% | 74.26% |
| **GNPS (`231,776`)** | `base_combined` | 19.96% | 44.21% | 25.50% | 13.17% | 0.4697 | 0.00% | 0.00% |
| | `arm_a1_extlib` | 19.80% | 44.50% | 25.81% | 13.46% | 0.4706 | 4.25% | 0.00% |
| | `arm_a2_bf_missing` | 11.51% | 47.91% | 28.37% | 15.37% | 0.4865 | 3.93% | 7.50% |
| | `arm_a2_bf_t060` | 11.51% | 59.38% | 41.15% | 22.87% | 0.5454 | 2.41% | 44.59% |
| | `arm_a2_union_top8` | 11.51% | 59.38% | 41.15% | 26.35% | 0.5454 | 1.85% | 58.80% |

Note on `coco_is_e180` metadata flag: An 8-molecule pre-packing local CPU test verified `coco_is_e180 = False` outperforms `True` on TIMS Bench slip `ev-054ce0e8ddfa13d8` (lifting answer `SKOLRLSBMUGVOY` from rank `14`, `z = +1.309` to rank `5`, `z = +2.097` vs rank `6`, `z = +1.940`).

---

## 2. Pre-GPU Parity & Purity Verification (`parity_check.json`)

- **Context-level delta packing parity:** `max_abs_diff_delta_vs_full == 0.0` exact across all 5 Arm A bundles (`299` rows, 7/5/4/6/4 contexts).
- **Tamper rejection:** `tamper_rejected == True` (corrupted digest cleanly rejected).
- **Spectrum-blind (`P3 blind`) & stereo-invariance (`P3 stereo`):** `blind_max_abs == 0.0` exact on all 5 GPU-scored Arm A bundles (`spread_ratio` `1.0101`–`1.0252 <= 1.25`), on all 12 Arm B1 variants, and on Arm B2; `s_sel_stereo_changed_nodes == 0` exact across all pools.

---

## 3. `S_sel` Orthogonal Scorecard, Purity & Exposure DiD

### Arm A (`ssel_arm_a_scorecard.json`)

| Arm | `B_full` `np_eq` union [95% CI] | `enveda_0_4` | `timsbench` | `P3 blind` | `P3 stereo` | `exposure_did` vs `flare_v2` [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `base_full_all` (shipped `0.494`) | `+0.018520` `[+0.000154, +0.036850]` | `+0.021336` | `+0.005622` | `0.0` | `0.0` | `+0.1621` `[+0.0987, +0.2287]` (`FAIL`) |
| **`arm_a1_extlib`** (real extlib) | **`+0.019466`** `[+0.000983, +0.038062]` | `+0.020480` | `+0.006451` | `0.0` | `0.0` | `+0.1605` `[+0.0956, +0.2284]` (`FAIL`) |
| `arm_a2_bf_missing` (`n_real == 0`) | `+0.008345` `[-0.006119, +0.022413]` | `+0.006946` | `+0.003984` | `0.0` | `0.0` | `+0.0848` `[+0.0166, +0.1481]` (`FAIL`) |
| `arm_a2_bf_t060` (`max_T < 0.60`) | `+0.003647` `[-0.004041, +0.011143]` | `+0.000990` | `-0.011725` | `0.0` | `0.0` | `-0.0881` `[-0.1671, -0.0203]` (`PASS`) |
| `arm_a2_union_top8` (full union) | `-0.003088` `[-0.009358, +0.002566]` | `-0.009274` | `-0.016868` | `0.0` | `0.0` | `-0.1757` `[-0.2473, -0.1043]` (`PASS`) |

### Arm B1 (`arm_b_res_transfer.json` & `arm_b_intnull_diag.json`)

| Arm B1 Variant | `B_full` `np_eq` union [95% CI] | `enveda_0_4` | `timsbench` | `P1` / `P2` / `P3` | `exposure_did` vs `flare_v2` |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `b1_unexp_selfnorm_mod_t45` | `+0.02658` `[-0.00178, +0.05820]` | `+0.03792` | `-0.09353` | `P1 FAIL`, `P2 PASS`, `P3 0.0` | `+0.3976` (`FAIL`) |
| `b1_unexp_a10_mod_t45` | `+0.02167` `[-0.00746, +0.05381]` | `+0.03957` | `-0.10337` | `P1 FAIL`, `P2 PASS`, `P3 0.0` | `+0.4008` (`FAIL`) |
| `b1_unexp_a10_noe180_t45` | `+0.02099` `[-0.00923, +0.05383]` | `+0.04046` | `-0.11196` | `P3 0.0` | `+0.3909` (`FAIL`) |
| `b1_unexp_a10_shf_t45` (`dM`-shifted) | `+0.02020` `[-0.00215, +0.04724]` | `+0.03214` | `-0.04285` | `P3 0.0` | `+0.3927` (`FAIL`) |
| `b1_unexp_hard005_mod_t45` | `+0.01989` `[-0.00932, +0.05459]` | `+0.03941` | `-0.19420` | `P1 FAIL`, `P2 PASS`, `P3 0.0` | `+0.4510` (`FAIL`) |
| `b1_raw_real_ctrl_mod_t45` (no G2 sub) | `+0.01503` `[+0.00162, +0.02952]` | `+0.01581` | `-0.08075` | `P1 FAIL`, `P2 PASS`, `P3 0.0` | `+0.3729` (`FAIL`) |
| `intnull_sn_l0` (16 int-lattice shifts, `λ=0`) | *(diagnostic)* | *(see §4)* | *(see §4)* | `P1_ans_z = +0.4691` (`FAIL`) | `+0.2021` `[+0.1250, +0.2734]` (`FAIL`) |

### Arm B2 & B3 Standalone `GLACIER v2` MRR@25 on Enveda + TIMS Bench (`arm_b_res_transfer.json`)

| Dataset (`n`) | `g2_raw` MRR@25 | `g2_disc` (B2 false-peak discount) | `Δ(B2 - raw)` (W/L) | `g2_full` (B3 + unexp injection) | `Δ(B3 - raw)` (W/L) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `enveda_natural_products` (`166`) | `0.392295` | `0.410948` | `+0.018652` (`40/40`) | `0.159561` | `-0.232734` (`14/109`) |
| `timsbench_plant_standards` (`17`) | `0.306448` | `0.285973` | `-0.020475` (`4/5`) | `0.202638` | `-0.103810` (`4/9`) |

---

## 4. Exact Paired Full-Shortlist `dev04_cube` Replay (`dev04_full_shortlist_replay.json`)

All runs enforce `stdR == 1.0`, `0%` prior shrinkage, `flare_v1` intact, `w >= 0`, `CH.shortlist_mask`, and `nolib` skipped (`nolib` delta `= +0.000000` exact across every arm and slice).

Baseline `noref` MRR@25:
- Clean `0.492`: `enveda = 0.859039`, `tims = 0.911765`, `public_np = 0.686445`, `gnps = 0.623549`, `dev_0_4 = 0.652495`, `dev_pubchem_only = 0.706223`.
- Exact `0.494` (`base_full_all w = 0.25`): `enveda = 0.855166`, `tims = 0.882353`, `public_np = 0.686431`, `gnps = 0.630929`, `dev_0_4 = 0.657276`, `dev_pubchem_only = 0.709827`.

### `noref` Paired Deltas vs Exact `0.494` (Unrounded Point, 95% CI, W/L/T)

| Arm (vs `0.494`) | `enveda_0_4` (`168`) | `timsbench` (`17`) | `public_np_0_4` (`844`) | `gnps_0_4` (`2,341`) | `dev_0_4` (`3,370`) | `dev_pubchem_only` (`501`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`arm_a1_extlib_w0.25`** | `+0.000000` `[0,0]` (`0/0/168`) | `+0.000000` `[0,0]` (`0/0/17`) | `+0.000653` `[+0.000000,+0.001919]` (`3/0/841`) | `+0.000065` `[-0.000406,+0.000652]` (`14/14/2313`) | `+0.000208` `[-0.000201,+0.000723]` (`17/14/3339`) | `+0.001124` `[-0.000373,+0.003551]` (`3/2/496`) |
| `arm_a2_bf_missing_w0.25` | `+0.000000` `[0,0]` (`0/0/168`) | `+0.000000` `[0,0]` (`0/0/17`) | `-0.000860` `[-0.004694,+0.002985]` (`9/16/819`) | `-0.001571` `[-0.002807,-0.000464]` (`13/48/2280`) | `-0.001306` `[-0.002579,-0.000071]` (`22/64/3284`) | `-0.002194` `[-0.006316,+0.001637]` (`2/8/491`) |
| `arm_a2_bf_t060_w0.25` | `+0.000271` `[-0.008658,+0.008929]` (`2/1/165`) | `+0.019608` `[-0.029412,+0.088235]` (`1/1/15`) | `-0.001028` `[-0.004980,+0.002867]` (`20/30/794`) | `-0.002415` `[-0.003985,-0.000960]` (`25/80/2236`) | `-0.001823` `[-0.003362,-0.000312]` (`48/112/3210`) | `-0.004222` `[-0.009821,+0.001079]` (`10/20/471`) |
| `arm_a2_union_top8_w0.25` | `+0.000382` `[-0.008566,+0.009098]` (`3/3/162`) | `+0.019608` `[-0.029412,+0.088235]` (`1/1/15`) | `-0.002153` `[-0.006015,+0.001688]` (`30/46/768`) | `-0.003743` `[-0.005796,-0.001837]` (`34/91/2216`) | `-0.003021` `[-0.004833,-0.001305]` (`68/141/3161`) | `-0.008136` `[-0.014483,-0.002475]` (`9/24/468`) |
| `0494 + b1_selfnorm_w0.08` | `-0.014218` `[-0.029762,-0.001984]` (`2/6/160`) | `+0.029412` `[+0.000000,+0.088235]` (`1/0/16`) | `-0.000029` `[-0.006498,+0.006451]` (`56/51/737`) | `+0.004940` `[+0.001987,+0.008013]` (`137/75/2129`) | `+0.002864` `[+0.000151,+0.005563]` (`196/132/3042`) | `+0.004264` `[-0.002311,+0.011251]` (`28/14/459`) |
| `0494 + b1_selfnorm_w0.12` | `-0.021269` `[-0.039672,-0.006399]` (`3/9/156`) | `+0.029412` `[+0.000000,+0.088235]` (`1/0/16`) | `-0.000836` `[-0.008645,+0.007058]` (`69/72/703`) | `+0.006890` `[+0.003067,+0.010727]` (`178/96/2067`) | `+0.003665` `[+0.000256,+0.007064]` (`251/177/2942`) | `+0.001523` `[-0.006827,+0.010087]` (`31/25/445`) |
| `0494 + b1_a10_mod_w0.08` | `-0.011100` `[-0.025783,-0.000177]` (`2/5/161`) | `+0.029412` `[+0.000000,+0.088235]` (`1/0/16`) | `-0.000049` `[-0.006258,+0.006235]` (`55/52/737`) | `+0.005442` `[+0.002377,+0.008610]` (`148/72/2121`) | `+0.003363` `[+0.000643,+0.006068]` (`206/129/3035`) | `+0.005073` `[-0.001730,+0.012323]` (`31/15/455`) |
| `0494 + b1_intnull_sn_w0.03` | `+0.000000` | `+0.000000` | `-0.000615` | `+0.002114` | `+0.001314` | `+0.003227` |
| `0494 + b1_intnull_sn_w0.05` | `-0.000992` | `+0.000000` | `+0.003019` | `+0.002342` | `+0.002334` | `+0.002144` |
| `0494 + b2_disc_delta_w0.05` | `-0.004673` `[-0.015585,+0.005546]` (`2/5/161`) | `+0.019608` `[-0.029412,+0.088235]` (`1/1/15`) | `+0.000000` *(ET only)* | `+0.000000` *(ET only)* | `-0.000134` `[-0.000742,+0.000460]` (`3/6/3361`) | `+0.000998` `[0,+0.002994]` (`1/0/500`) |
| `arm_a1 + b1_selfnorm_w0.12` | `-0.021269` `[-0.039672,-0.006399]` (`3/9/156`) | `+0.029412` `[+0.000000,+0.088235]` (`1/0/16`) | `-0.001365` `[-0.009317,+0.006641]` (`70/73/701`) | `+0.006620` `[+0.002901,+0.010476]` (`178/104/2059`) | `+0.003345` `[-0.000119,+0.006766]` (`252/186/2932`) | `+0.000466` `[-0.008261,+0.009273]` (`31/27/443`) |

### `twins` Mode Summary & Nested 5-Fold OOF (`timsbench` 100% Zero-Shot)

- **`twins` mode vs `0.494`:** `arm_a1_extlib_w0.25`: `enveda = +0.000000`, `tims = +0.000000`, `public_np = +0.000640` (`2/0`), `dev_0_4 = +0.000205`, `dev_pubchem_only = +0.001124`. `arm_a2_bf_missing_w0.25`: `dev_0_4 = -0.001016`. `arm_a2_bf_t060_w0.25`: `dev_0_4 = -0.001181`. `arm_a2_union_top8_w0.25`: `dev_0_4 = -0.002204`. `0494 + b1_selfnorm_w0.12`: `enveda = -0.007380`, `dev_0_4 = +0.005110`.
- **Nested 5-fold OOF (`noref` vs `0.494`, `timsbench` 100% zero-shot):**
  - `oof_arm_a1_extlib` (`w = {0.25, 0.25, 0.30, 0.25, 0.25}`, `tims_w = 0.25`): `enveda = -0.002976 [-0.008929, +0.000000]`, `tims = +0.000000`, `dev_0_4 = -0.000113 [-0.000573, +0.000351]`.
  - `oof_arm_a2_bf_missing` (`w = 0.30` all folds): `enveda = -0.002976`, `tims = +0.000000`, `dev_0_4 = -0.000800 [-0.002015, +0.000392]`.
  - `oof_arm_a2_bf_t060` (`w = {0.25, 0.25, 0.25, 0.30, 0.25}`): `enveda = +0.000271`, `tims = +0.019608`, `dev_0_4 = -0.002513 [-0.004155, -0.000918]`.
  - `oof_arm_a2_union_top8` (`w = 0.30` all folds): `enveda = -0.002844`, `tims = +0.019608`, `dev_0_4 = -0.002622 [-0.004483, -0.000872]`.
- **TIMS Bench slip `ev-054ce0e8ddfa13d8` (`noref`):** `0.492` = `1.0`, `0.494` = `0.5`, `arm_a1_extlib_w0.25` = `0.5`, `arm_a2_bf_t060_w0.25` = `1.0` (`+0.5`), `arm_a2_union_top8_w0.25` = `1.0` (`+0.5`), `0494 + b1_selfnorm_w0.08` = `1.0` (`+0.5`).

---

## 5. Coupled `boardsim_ac dev_2_3` Replay (`m7_probes.json`, `boardsim_m7_replay.json`)

20 virtual boards × 400 molecules on `split = dev_2_3` (`sealed_confirm_locked = False`). Baseline verification: `exact_0494 vs 0492` matches `m7_probes.json` to 4–5 decimals (`m7_probes = +0.003898 [+0.000896, +0.007097]`, `C1 = +0.003720`, `C2A = +0.002072`, `C2B = +0.017706`).

| Arm (vs Exact `0.494`) | `m7_probes` 5-Class [95% CI] | `m7_6class_active` | `Class1_twins` | `Class2A_coconut` | `Class2B_unannot` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`arm_a1_extlib_w0.25`** | **`+0.000242` `[+0.000010, +0.000438]`** | `+0.000254` | `+0.000000` | **`+0.000000`** | **`+0.001685`** |
| `arm_a2_bf_missing_w0.25` | `-0.000102` `[-0.000667, +0.000354]` | `-0.000107` | `+0.000010` | `+0.000270` | `-0.001551` |
| `arm_a2_bf_t060_w0.25` | `-0.001022` `[-0.002494, +0.000385]` | `-0.001068` | `-0.000241` | `-0.000019` | `-0.006687` |
| `arm_a2_bf_t060_w0.15` | `-0.001115` `[-0.002725, +0.000528]` | `-0.001171` | `-0.000177` | `+0.000042` | `-0.007844` |
| `arm_a2_union_top8_w0.25` | `-0.004964` `[-0.009573, -0.001563]` | `-0.005211` | `-0.003134` | `-0.007581` | `-0.008735` |
| `arm_a2_union_top8_w0.15` | `-0.004004` `[-0.007859, -0.000993]` | `-0.004204` | `-0.002138` | `-0.005874` | `-0.008200` |
| `0494 + b1_selfnorm_w0.12` | `-0.001186` `[-0.007873, +0.004589]` | `-0.001246` | `-0.004489` | `-0.004417` | `+0.009047` |
| `0492 + b1_selfnorm_w0.12` | `-0.002542` `[-0.007841, +0.001757]` | `-0.002657` | `-0.005924` | `-0.005460` | `+0.004501` |
| `arm_a1 + b1_selfnorm_w0.12` | `-0.001144` `[-0.007828, +0.004594]` | `-0.001202` | `-0.004489` | `-0.004409` | `+0.009311` |

---

## 6. Compute Accounting, Read Provenance & Reproducibility

- **Colab GPU Accounting (`-s w18-c2a-anacross-simrel`, budget `<= 6.00 CU`):**
  - Session 1 (T4, OOM at `batch_units=2048`, fixed by VRAM clamping): `1,011.2 s` (`0.34 CU` at `1.20 CU/hr`).
  - Session 2 (L4, 4 Arm A bundles `base_full_all`, `arm_a1_extlib`, `arm_a2_bf_t060`, `arm_a2_union_top8`): `2,923.6 s` (`2.22 CU` at `2.73 CU/hr`).
  - Session 3 (T4, `arm_a2_bf_missing` + `106,640` `GLACIER v2` spectra `rel_pos`/`rel_neg`/`cand_et_pos`): `4,019.9 s` (`1.34 CU` at `1.20 CU/hr`).
  - Two L4 HTTP-503 attempts allocated no runtime (`0.00 CU`).
  - **Total actual VM GPU spend:** **`3.90 CU`** (`<= 6.00 CU`). Raw shared-account balance fell by `13.50 CU` over the same windows because 2–3 sibling wave-18 sessions ran concurrent L4/T4 VMs on the shared account. Session stopped cleanly and verified via `colab usage && colab sessions`.
- **Read-Provenance Disclosure:** Zero CASMI files (`casmi2022`/`casmi2017`), zero `final_slice_t1.txt` reads, zero `sealed_1_3` board episodes, and zero `external_check` rows were scored or inspected. `pack_w18_bundles.py` and `audit_coverage.py` filtered `dev04_cube` strictly to `is_dev04 == True` (`DEV_DATASETS`, folds `0–4`), while `evaluate_w18.py` and `diag_arm_b_intnull.py` load `dev04_cube` via `DC.load_cube` / `BoardSimContext` before filtering to `is_dev04 == True` / `dev_2_3` (`sealed_confirm_locked = False`).
- **Scripts & Records in `pipeline/results/w18_c2a_anacross_simrel/`:**
  - `common_w18.py`, `audit_coverage.py` -> `coverage_audit.json`
  - `pack_w18_bundles.py`, `verify_parity.py` -> `parity_check.json`
  - `colab_run_w18.py`, `launch_colab_w18.sh`
  - `run_arm_b_res_transfer.py` -> `arm_b_res_transfer.json`
  - `diag_arm_b_intnull.py` -> `arm_b_intnull_diag.json`
  - `evaluate_w18.py` -> `ssel_arm_a_scorecard.json`, `dev04_full_shortlist_replay.json`, `boardsim_m7_replay.json`
  - `summary.json` (validated via `pipeline/results/summary_registry.py validate`)
- **Proposed updates to integrator-owned files (`CURRENT.md` / `HISTORY.md`):** Keep `w15_0492_anacross` (`0.494`) unchanged in `CURRENT.md`; add `w18_c2a_anacross_simrel` (`DROP`) to `HISTORY.md` via `summary_registry.py render-history`.
