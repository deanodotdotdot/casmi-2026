# Wave 35A (`w35a-subdag-fwd-v5`) — `SubDAG-512` Hierarchical 3-Cut Fragmentation-DAG Forward Physics Simulator

## Overview
`SubDAG-512` (`24,901,373` params) is our 5th orthogonal, analytically exact `0.0001 Da` quantitative forward physics simulator (`P(X|Y)`), specifically targeting the **`26.6%` missing `>500 Da` natural-product cleavage gap** of flat 1-cut/2-cut forward simulators (`FIORA-G3`, `RingExo-416`).

- **Zero production files modified** (strictly isolated under `pipeline/results/w35a_subdag_fwd_v5/` and `pipeline/tests/test_w35a_subdag_fwd_v5.py`).
- **Zero leakage:** Reuses the verified `1.40M`-spectrum `w28a` Stage-1 pack (`260,388` molecules, `1,401,088` real spectra, `104` MetaSci zero-shot molecules), independently verified with **`0` overlap on BOTH stored `ik14` AND recomputed RDKit `smiles_ik14`** across `dev04` (`answers.parquet` `plain_ik14` + `metric_key`), `MetaSci ZS`, `final_slice_t1.txt`, `exclude_keys`, `exclude_alias`, and `train/val`. Zero CASMI or `sealed_1_3` reads (`casmi_files_read = 0`).
- **Colab A100 Run Complete & VM Stopped:** `Active assignments: 0`, `Usage rate: 0.00/hr`, balance `291.20 CU` (own spend `~31 CU` across Run 1 smoke fix `~2.1 CU` + Phase-0 Ep 1..5 `~6.4 CU` + Ep 6..16 warm-start & full `dev04_cube` + `mass_vnp` + `S_sel P1` scoring `~22.7 CU`).
- **Ep-16 Best Checkpoint (gitignored in `build/w35a_subdag_fwd_v5/colab_out/full/subdag_best.pt`):** `199,493,979` bytes, SHA-256 `8449129ab1e3c659dfa0b3b6e398a87f0e085b002baa7c383b6e4a14bb5a0ac1` (`weights_only=True`).

---

## Ep-16 Validation, Safety, & Orthogonality Gates (ALL PASS)

| Check | Result | Notes |
|---|---|---|
| `val_non_hyb` (Ep 16) | **`0.65517`** (`cos 0.66821`, `ent 0.64214`) | **#1 highest `val_non` of any open-weight forward model** (beats `FG3 S1.5 0.65092`, `FG3 Ep16 0.64702`, `RingExo Ep16 0.6542`) |
| `val_e180_hyb` / `MetaSci 104 ZS` | **`0.80834`** / **`0.65931`** | `+0.0103` over `RingExo Ep 16` (`0.64898`) on zero-shot MetaSci |
| Official `pipeline/model_health.py` CLI | **`PASS` (`rc=0`)** | `17/17` modules adapted (`min_rel_l2 = 0.020086`, `dag_layer_0..2 = 0.345..0.374`, `nl_gate = 0.87564 in [0.05, 2.0]`) |
| `P3` Blind / Stereo (`200` mols, CPU FP32) | **`0.0` / `0.0`** | `p3_stereo_tensor_bit_exact = True` (`40.05s`) |
| GPU-vs-CPU Parity (`200` rows) | **FP32 `r=0.9999999`**, BF16 `r=0.9999939` | FP32 `mean_diff = 3.7e-5`, `max_diff = 6.0e-4`; BF16 `mean_diff = 4.6e-4` |
| `S0-2` Exposure DiD (`train_all` / `non_e180`) | **`PASS`** (`overlap = 0`) | `train_all`: `mean_dz = +0.0120 z`, 95% CI `[-0.0303, +0.0505]` (`<= +0.10 z`); `non_e180`: `+0.0226 z [-0.0161, +0.0599]` |
| `S_sel P1` Foreign-Donor Null (`497,693` rows) | `mean = 0.06091` | `median = 0.0232`, `p95 = 0.2468`, `p99 = 0.4057`, `frac_gt_05 = 0.42%` |
| Orthogonality (median Spearman `Enveda` / `All`) | vs `G2` `0.8675 / 0.7789`, vs `FI2` `0.8906 / 0.8239`, vs `RX S1.5` `0.8824 / 0.8197`, vs `FG3 S1.5` `0.9140 / 0.8774` | Genuine architectural diversity across all 4 forward peers (`ent` vs `G2`: `0.8600 / 0.7741`) |

---

## Standalone `dev04_cube` & 5-Way Pure-Forward Ensembles (`eval_w35a_indb_and_5way_report.json`)

### Standalone MRR@25 (All Molecules)
| Model | Enveda 168 | TIMS Bench 17 | PubNP 844 | GNPS 2,341 | PubChem-Only 501 | `dev04_all` 3,370 |
|---|---:|---:|---:|---:|---:|---:|
| `GLACIER v2` | `0.57116` | `0.29636` | `0.51677` | `0.48286` | `0.56227` | `0.49481` |
| `FIORA-G3 S1.5` (`ent`) | `0.51148` | `0.34821` | `0.47345` | `0.49293` | `0.55817` | `0.48825` |
| **`SubDAG-512` Ep 16 (`ent`)** | **`0.48529`** | **`0.32919`** | `0.45063` | **`0.47829`** | **`0.56160`** | **`0.47096`** |
| **`SubDAG-512` Ep 16 (`hyb`)** | `0.48003` | `0.29889` | `0.45436` | `0.47358` | `0.55020` | `0.46821` |
| `RingExo-416 S1.5` (`ent` / `nl_hyb`) | `0.46709` / `0.45484` | `0.37395` / `0.41289` | `0.46432` / `0.46117` | `0.46360` / `0.45827` | `0.53952` / `0.53451` | `0.46350` / `0.45860` |
| `FIORA v2` | `0.45572` | `0.50211` | `0.45691` | `0.44648` | `0.50633` | `0.44983` |

### Enveda 168 Adduct & Mass Breakdown
- **`[M+Na]+ (n=34)`:** `SubDAG ent = 0.50873` (**`+0.0712` over `FG3 S1.5 0.43753`**, **`+0.0451` over `RingExo S1.5 0.46367`**).
- **`has_na_k (n=37)`:** `SubDAG ent = 0.47739` (**`+0.0618` over `FG3 S1.5`**, **`+0.0369` over `RingExo S1.5`**).
- **`>500 Da (n=33)`:** `SubDAG ent = 0.31943` (`+0.0253` over `RingExo S1.5 0.29417`, vs `FG3 S1.5 0.34976`).
- **`[M+FA-H]- (n=27)`:** `SubDAG hyb = 0.36307` (`+0.0462` over `RingExo S1.5 0.31686`, still `-0.1354` behind Stage-1.5-polished `FG3 S1.5 0.49850` — primary target if Stage-1.5 polish is run).
- **`[M+Cl]- (n=4)` / `[M+K]+ (n=8)`:** `SubDAG hyb = 0.27083` / `0.25565`.

### Pure-Forward Ensembles (`n_boot = 10,000`)
- `FG3 S1.5 + SubDAG ent (60/40)`: `Env = 0.52384 (+0.01449)`, `PubNP +0.02393`, `All = 0.49639 (+0.01356 [+0.00763, +0.01953], CI > 0)`.
- `RingExo S1.5 + SubDAG hyb (50/50)`: `Env = 0.49594 (+0.04110)`, `TIMS = 0.43357 (+0.02068)`, `PubNP +0.02453`, `All = 0.48630 (+0.02770 [+0.02046, +0.03491], CI > 0)`.
- **`4-Way (G2 + FI2 + FG3 S1.5 + SubDAG hyb)` vs `3-Way`:** **`Enveda 168 = 0.62126 (+0.01567)`** (highest pure-forward Enveda ever).
- **`5-Way (38/16/18/14/14 ent)` vs `4-Way`:** `Env 0.60450 -> 0.61173 (+0.00723)`, `TIMS 0.34314 -> 0.36193 (+0.01878)`, `All 0.52487 -> 0.52705 (+0.00218)`.
- **`5-Way (35/15/18/14/18 ent)` vs `4-Way`:** `Env 0.60934 (+0.00485)`, `TIMS 0.39522 (+0.05208)`, **`All = 0.52773 (+0.00286)`** (highest pure-forward `dev04_all` ever).

---

## Full In-DB Stack (`combiner_v2` & `boardsim_ac dev_2_3`, `eval_w35a_fwd_slot_report.json` + `eval_w35a_indb_and_5way_report.json`)
- **Single Pooled Post-`cv2` Multi-Forward (`post_fg3_rx_sd_ent_45_25_30_non_nak`, OOF `w=0.20`, `stdR==1.0`):**
  - `dev04_cube`: **`Enveda 168 = 0.85933 (+0.00105 over base_0501, +0.00030 over FG3-only, +0.00179 over pooled 4-way non_nak, +0.00655 over 4-way all)`**, `PubNP +0.00234`, `GNPS +0.00586 (CI > 0)`, `PubChem +0.00441`, **`dev04_all = 0.66874 (+0.00466 [+0.00205, +0.00733], CI > 0)`**, `TIMS Bench = 0.90196 (-0.00980, 1-mol flip rank 2->3)`.
  - `boardsim_ac dev_2_3` In-DB (`m7_probes`): `pooled_5way_non_nak = 0.50336 (+0.00054 vs base_0501 0.50281, 2B +0.01056)`, trailing `base_0501_plus_fg3_rx_4way = 0.50561 (+0.00280, 2B +0.01866)` and `pooled_4way_non_nak = 0.50516 (+0.00235)` due to Stage-1 `Class 1/2A` dip (`2A -0.00246` vs `+0.00084`).
- **`glacier`-slot 5-Way (`slot_5way_ent_54_10_14_10_12`):** `dev04_all = 0.66704 (+0.00296 [+0.00045, +0.00549], +0.00066 over slot_4way)`, `Env = 0.85536 (0.00000 vs slot_4way)`.
- **Sequential 3rd Post-`cv2` on top of `4-way`:** Saturated (`OOF w = 0.0` on `non_nak`/`all`).

---

## `mass_vnp U3_B2_bio` Class-3 Evaluation (`eval_w35a_mass_vnp_report.json`)
- **8/8 exact `0.00000` `w30a U3_B2_bio` baseline parity** verified across `base_0501` and `base_0501_w22b`.
- **Standalone `C1` `3B` (ONLY new forward model that lifts standalone `U3_B2_bio 3B C1`!):**
  - `w30a_b2`: `ALL 0.26512 | NP-637 0.42595`
  - `ref_fg3_3way`: `0.26470 (-0.00042) | 0.42503 (-0.00092)`
  - `ref_4way_fg3_rx`: `0.26491 (-0.00021) | 0.42554 (-0.00041)`
  - **`c1_4way_fg3_subdag`:** **`0.26651 (+0.00138) | 0.42763 (+0.00168)`** (`+0.00209` over 4-way!)
  - **`c1_5way_fg3_rx_subdag`:** **`0.26586 (+0.00073) | 0.42719 (+0.00124)`** (learned `c_sd_ent + c_sd_hyb = 0.1295` weight > `RingExo 0.0767` and `FIORA v2 0.1170`).
- **Coupled `boardsim_ac dev_2_3` (`5-way` beats `4-way` in ALL 6/6 modes with `H1 = 0`!):**
  - **`v2_u2_c1_sufmax2_k1` (`KEEP1`, `H1 = 0`):**
    - `c1_only_subdag_ent_hyb`: `m7 = +0.00027 [+0.00008, +0.00067]` (**`CI > 0`**), `honest = +0.00034`.
    - **`t0_5way_fg3_rx_subdag_ent`:** **`m7 = 0.51137 (+0.00051 [-0.00005, +0.00101])`** (`base_0501_w22b: 0.51554, +0.00051`), **`honest = 0.50985 (+0.00058)`** (`0.51402, +0.00057`), **`+0.00017` over 4-way**, `Env +0.00018`, `TB 0.0`, `H1 = 0`.
  - **`v2_u2_c1_sufmax2_t275`:** **`t0_5way_fg3_rx_subdag_ent`** reaches `m7 = 0.52040 (+0.00061 vs w30a_b2, +0.00076 vs 4-way!)`, `honest = +0.00082`, and removes all 3 top-1 harms of 4-way (`H1: 3 -> 0`).
  - **`v2_u3b2_c1_r2r3_t30_raw` (`KEEP1`, `H1 = 0`):** `5-way` beats `4-way` (`+0.00010`), while all `3/4/5-way` C1 refits remain `-0.00021..-0.00032` below `w30a_b2` (`0.50962`).

---

## Step-0 Physics Proof (`step0_dag_oracle.json`, Pure RDKit `MASS_SPEC_DISABLE_FAST_CHEM=1`)
Tested on `2,391` held-out validation molecules (`2,469` real `val_non_e180` spectra + `411` constitutional-isomer specificity spectra):
- Pure-RDKit speed **`3.164 ms/mol`** (`1.48x` faster than `FIORA-G3 4.674 ms/mol`), `474.25` DAG nodes / `685.2` directed edges, `stereo_bit_exact = True`, `dag_strictly_acyclic = True`.
- `15 mDa` coverage: `all = 0.88977 (+1.05%)`, `>300 Da = 0.88773 (+1.28%)`, **`>500 Da = 0.75980 (+2.55% vs 0.73431)`**, `[M+Cl]- = 0.8506 (+16.97%)`, `[M+Na]+ = 0.6279 (+1.94%)`.

---

## Phase-2 Stage-2 Real-timsTOF-NP `50/50` Pre-GPU Package (`0.0 CU` Local Prep — Pending Opus Pre-GPU Audit)
Directly targets Stage-1's two real-timsTOF gaps (`[M+FA-H]-` `0.36307` and `TIMS Bench 17` `0.32919`) using the proven Wave 33A / Wave 31A Phase-3 recipe (`train_stage2.py`, `eval_stage2.py`, `colab_run_w35a_s2.py`, `run_cpu_smoke_s2.py`):
- **Single-hop warm-starts from pinned Ep-16 `subdag_best.pt` (`8449129ab1e3...`):** Step A (`s2a_leakfree` on Opus-audited `w25a/pack`, 0 overlap with `dev04`/`MetaSci`/`final_slice_t1`/`CASMI`) -> fail-closed `check_step_a_to_step_b_gate` -> Step B (`s2b_fulldata` on Opus-audited `w25a/pack_stage2`, keeping `TIMS Bench 17` 100% zero-shot and `final_slice_t1.txt` 100% excluded) -> lossless `weights_only=True` `subdag_v5_ensemble_v1` `50/50` bundle (`subdag_v5_s1_s2_ens50.pt`, `raw_mean`, `default_metric="entropy"`, strictly `1x` shared stereo-free CPU featurization).
- **Exact Wave 25A `timsTOF` hygiene:** Remaps 100% of GNPS `is_timstof_np` + stray non-`e180` missing-CE `timsTOF` -> `QTOF (id=3)` (`14,258` in `s2a`, `14,357` in `s2b`), preserves native Enveda (`813`) + MetaSci (`627`) `timsTOF` in `s2b` (never re-remapped during collation), hard-asserts `remaining_non_e180_stray_timstof == 0`.
- **Stage-1-calibrated 5-tier differential LR across all `17/17` `TRACKED_MODULES` (`40x/20x/10x/5x/2x/1x`, `lr = 1.2e-4 -> 1.5e-5`, `ema = 0.995`):** Projected `min_rel_l2 >= 0.0184` even at Ep 1 and `>= 0.0353` at Ep 3 (`all_17_projected_ge_0_01_ep1 = True`).
- **Full-Size `24.90M` Local CPU Smoke (`cpu_smoke_s2_summary.json`, `0.0 CU`):**
  - `s2a`: official `pipeline/model_health.py` CLI **`PASS (rc=0)`** (`17/17` modules, `min_rel_l2 = 0.025624`), `step1_zero_grad_modules = []`.
  - `s2b`: official `pipeline/model_health.py` CLI **`PASS (rc=0)`** (`17/17` modules, `min_rel_l2 = 0.027810`), `step1_zero_grad_modules = []`.
  - Real `24.90M` `subdag_v5_ensemble_v1` `50/50` bundle (`199.51 MB`): `weights_only_roundtrip_exact = True`, `featurize_smiles_map_calls = 1`, exact `0.0` diff vs `0.5*s1 + 0.5*s2b` across `hybrid`/`entropy`/`cosine`, `P3 blind = 0.0`, `P3 stereo = 0.0` (bit-exact tensors).
- **Hardware-checked BF16 guard:** `sm_80+` Ampere/Ada ONLY (`is_bf16_amp_supported`, native FP32 on Tesla T4 & CPU).
- **Fail-closed Colab driver (`colab_launch_plan_s2.json`, `-s w35a-subdag-s2`, `--gpus A100,L4`):** All 20 immutable inputs SHA-256 pinned (`casmi_files_read = 0`), live `ColabSession` signatures verified via `SignatureCheckedSession`, isolated `/tmp` `w35a_s2_code.tar.gz` imports `train_stage2.py` & `eval_stage2.py` cleanly, honest worst-case CU caps: **`A100 = 32.40 <= 33.0 CU`** (`30.62` at `11.34/hr`, `25.89` at `9.59/hr`, expected `10–14.5 CU` / `60–80 min`), **`L4 = 11.92 <= 12.5 CU`**. Unit tests: **`8/8` Wave 35A + `7/7` repo invariants (`15/15`) PASS**.

### Phase-2 Stage-2 Real-timsTOF-NP `50/50` Results (`A100`, `31.25 CU` Phase-2 total: `13.78 CU` Run 1 `s2a_train` + `17.47 CU` Resumed `s2a_eval` + `s2b_train` + `s2b_eval` + bundle; VM Stopped Cleanly, `Active assignments: 0`, `balance = 259.43 CU`)

All Phase-2 Stage-2 artifacts, health records, local `n_boot = 10,000` paired bootstrap verifications (`eval_stage2_local_boot10k.json`), and the opt-in production inference library (`pipeline/subdag_fwd/`, `0` edits to existing production files) are complete and verified:

#### 1. Step A — 100% Leak-Free Proof (`subdag_v5_s2a_leakfree_best.pt`, `0` overlap with `dev04` & `MetaSci 45/47`, `n_boot = 10,000`)
- **Checkpoint:** `build/w35a_subdag_fwd_v5/stage2/colab_out/s2a/subdag_v5_s2a_leakfree_best.pt` (`199,508,699` B, SHA-256 `172e594bb99c79b317a467bb155151cfdd78bb1a1aa8f6797be13793d4abab9a`).
- **Scores Parquet:** `build/w35a_subdag_fwd_v5/stage2/colab_out/s2a/s2a_dev04_scores.parquet` (`29,724,567` B, `334,208` rows, `3,370` mols, SHA-256 `345e7b58267e8371d12ceef45f4c06e995127a90fe27180aa26c46fabc8ab8a0`; contains `s1_*`, `s2a_*`, and `ens50_*`).
- **All Step-A Gates PASSED:** `pipeline/model_health.py` CLI **`PASS` (`rc = 0`, `min_rel_l2 = 0.0387`, `17/17` modules)**, `P3 = 0.0 / 0.0` (bit-exact stereo tensors, `200` distinct mols), `200`-row GPU-vs-CPU parity **FP32 exact `r = 1.0000000`, `mean_abs_diff = 0.0`, `max_abs_diff = 0.0`** & **BF16 `r_entropy = 0.9999937`, `r_hybrid = 0.9999944`**, `S0-2` DiD vs S1 `train_all = -0.0026 z` (`<= +0.10 z`), spread ratios `1.005x..1.015x` (`<= 1.25x`), Step-A -> Step-B Gate **`PASS`** via BOTH `s2a_solo` and `ens50_s1_s2a`.
- **`dev04_all` (`3,370` mols, `100%` ZS):** `s2a_solo` `entropy = 0.49532 (+0.02267 [+0.01552, +0.03001], 695W/501L, CI > 0)` — beats `GLACIER v2` (`0.49481`) standalone; `ens50_s1_s2a` `entropy = 0.48945 (+0.01681 [+0.01203, +0.02156], 565W/314L, CI > 0)`.
- **`Enveda 168` (`100%` ZS):** `ens50_s1_s2a` `entropy = 0.50653 (+0.02124, 38W/23L)`; `s2a_solo` `entropy = 0.50593 (+0.02063, 45W/41L)`, `[M+Na]+ = 0.54987 (+0.04114)`, `[M+FA-H]- = 0.41883 (+0.06553, 9W/3L)`, `>500 Da = 0.36014 (+0.04070)`.
- **`TIMS Bench 17` (`100%` ZS):** `s2a_solo` `entropy = 0.43111 (+0.10192, 7W/4L)`, `hybrid = 0.39542 (+0.09653)`; `ens50_s1_s2a` `entropy = 0.40055 (+0.07136 [+0.01003, +0.14668], 7W/1L, CI > 0)`.
- **`Public NP 844` (`100%` ZS):** `s2a_solo` `hybrid = 0.50875 (+0.05385)`, `entropy = 0.50446 (+0.05329 CI > 0)`; `ens50_s1_s2a` `entropy = 0.49329 (+0.04212 CI > 0)`.
- **`GNPS 2,341` (`100%` ZS):** `s2a_solo` `entropy = 0.49171 (+0.01116 CI > 0)`; `ens50_s1_s2a` `entropy = 0.48748 (+0.00693 CI > 0)`.

#### 2. Step B — Full-Data Stage-2 Solo & `50/50` Bundle (`TIMS Bench 17` 100% Zero-Shot, `final_slice_t1.txt` 0 Overlap, `n_boot = 10,000`)
- **Solo Checkpoint:** `build/w35a_subdag_fwd_v5/stage2/colab_out/s2b/subdag_v5_s2b_fulldata_best.pt` (`199,508,699` B, SHA-256 `46d8ce85c4227d2f5bcf18be6ae44d01ce6a042bb21555dec30498131d0b06b0`).
- **`50/50` Bundle (`subdag_v5_ensemble_v1`, `default_metric = "entropy"`):** `build/w35a_subdag_fwd_v5/stage2/colab_out/s2b/subdag_v5_s1_s2_ens50.pt` (`199,504,507` B, SHA-256 `5873fb69faf6a665e7c628cebb1f3eb77ff9d8ef2c165068422545fa0dfa66b4`).
- **Unseen Scores Parquet:** `build/w35a_subdag_fwd_v5/stage2/colab_out/s2b/s2b_unseen_dev04_scores.parquet` (`27,099,801` B, `3,038` unseen mols, SHA-256 `2b4b2ce345b5723c9107d92a0da1da58a51adc76d2ba216a9735a85a6eb15197`; contains `s1_*`, `s2b_*`, `ens50_*`, and `ens50_bundle_*`).
- **All Step-B Integrity Gates PASSED:**
  - `pipeline/model_health.py` CLI: **`PASS` (`rc = 0`, `min_rel_l2 = 0.040414`, `17/17` modules, `0` clamped scalars)**.
  - `P3` (`200` rows, `200` distinct mols, 2-member `ens50` bundle): **`p3_blind_max_abs = 0.0`**, **`p3_stereo_max_abs_diff = 0.0`**, bit-exact stereo tensors (`PASS`).
  - `200`-row GPU-vs-CPU Parity (`ens50` bundle): **FP32 exact `r = 1.0000000`, `mean_abs_diff = 0.0`, `max_abs_diff = 0.0`**; **BF16 `r_entropy = 0.9999969`, `r_hybrid = 0.9999968`, `mean_abs_diff = 0.000236`** (`PASS`).
  - Rival `S0-2` Exposure DiD (`vs S1`, all `<= +0.10 z`): `ens50` `pack_stage2_all = +0.00097 z`, `unlocked_new = +0.01719 z`, `native_enveda_metasci = +0.03751 z`; `s2b_solo` `pack_stage2_all = -0.00032 z`, `unlocked_new = +0.03128 z`, `native_enveda_metasci = +0.05132 z` (ALL `PASS`).
  - Spread ratios: `unseen_dev04_all = 1.0184x / 1.0187x`, `timsbench_17 = 1.0299x / 1.0348x` (ALL `<= 1.25x`).
  - Bundle FP32 parity diagnostic: remote `eval_s2b_report.json` flagged `ensemble_bundle_timsbench_max_abs_diff_vs_avg = 0.007676` against a strict FP32 `1e-4` check strictly because `s1` came from a full `334k`-row BF16 batch while `ens50_bundle` scored `17` TIMS Bench mols in BF16 (`pearson_r = 0.9999987` entropy, `mean_abs_diff = 0.000158`). Independent local CPU FP32 verification via `pipeline.subdag_fwd` on the real `24.90M` checkpoints proved **`max_abs_diff = 0.000e+00`** (bit-exact zero!).
- **Unseen `dev04_all` (`3,038` mols, `100%` ZS):** `s2b_solo` `entropy = 0.49531 (+0.02483 [+0.01716, +0.03254], 624W/438L, CI > 0)`, `hybrid = 0.49317 (+0.02467)`, `cosine = 0.48457 (+0.02801)`; `ens50_s1_s2b` `entropy = 0.49040 (+0.01993 [+0.01476, +0.02512], 508W/278L, CI > 0)`.
- **`TIMS Bench 17` (`100%` Zero-Shot, `0` overlap):** `s2b_solo` `cosine = 0.42783 (+0.13703 CI > 0, 8W/3L)`, `hybrid = 0.39361 (+0.09472, 8W/5L; non_nak +0.14089)`, `entropy = 0.36460 (+0.03541, 7W/3L)`; `ens50_s1_s2b` `entropy = 0.38166 (+0.05247, 6W/2L; non_nak +0.11751, has_na_k 2W/0L)`, `hybrid = 0.35225 (+0.05336, 6W/3L)`, `cosine = 0.31031 (+0.01951 CI > 0, 5W/1L)`.
- **`Public NP 744` (`100%` ZS):** `s2b_solo` `hybrid = 0.50414 (+0.05699 CI > 0)`, `entropy = 0.50232 (+0.06224 [+0.04199, +0.08260], 249W/136L, CI > 0)`; `ens50_s1_s2b` `entropy = 0.48794 (+0.04785 CI > 0, 226W/82L)`.
- **`GNPS 2,277` (`100%` ZS):** `s2b_solo` `entropy = 0.49399 (+0.01253 CI > 0)`; `ens50_s1_s2b` `entropy = 0.49202 (+0.01056 CI > 0)`.

#### 3. Opt-In Production Inference Library (`pipeline/subdag_fwd/`, `0` edits to existing production files)
- Added `pipeline/subdag_fwd/{__init__,featurizer,model,infer,prod_scorer}.py` and `pipeline/tests/test_subdag_fwd.py` (commit `b3edc08f`): `weights_only=True`, `allow_pickle=False`, zero forbidden imports, hardware-checked BF16 guard (`sm_80+` BF16, native FP32 on Tesla T4 `sm_75` & CPU), `/kaggle/input/casmi-.../` safe paths, supports BOTH single `subdag_v5` checkpoints (`subdag_v5_s2b_fulldata_best.pt`) and `subdag_v5_ensemble_v1` `50/50` bundles (`subdag_v5_s1_s2_ens50.pt`) with `1x` shared stereo-free CPU featurization across ensemble members and multi-GPU shards. Verified `13` new SubDAG tests (`5` `test_subdag_fwd.py` + `8` `test_w35a_subdag_fwd_v5.py`) plus `25` core repo/agent/docs guard tests (`38/38` targeted tests PASS under `MASS_SPEC_DISABLE_FAST_CHEM=1`) and exact `0.0` FP32 parity on the real `24.90M` checkpoints (reproduced by `eval_stage2_local_boot10k.py`).

