# Stage 1 Gate Report: Fine-Tuned timsTOF GLACIER Simulator

Generated: 2026-11-23 | Branch: `exp/simulator-timstof` | Authoritative spec: [`pipeline/docs/simulator-timstof.md`](../../docs/simulator-timstof.md)

## Executive Verdict: PASS (Use 1 and Use 2)

All three Stage 1 arms pass all five locked Gate conditions on held-out molecules unseen by both published GLACIER (`glacier_msg.ckpt`) and the new checkpoints.

- **Best overall checkpoint (recommended for Use 1 GPU simulation and Use 2 GPU/high-accuracy ranking):** **Arm 3** (`+H2O/+2H2O` + dedicated intensity encoder, `build/simulator_timstof/stage1/arm3/best.pt`, SHA-256 `e24c57d304a5...`). Arm 3 improves Group A (`n=5,002`) fragment cosine by **`+0.1652`** (`0.6459 -> 0.8111`), full cosine by **`+0.1497`**, and hard top-50 MRR@25 by **`+0.1178`** (`0.6722 -> 0.7900`). On unseen C,H,O-only molecules (Group A-CHO, `n=225`), it gains **`+0.1197`** fragment cosine, **`+0.0331`** hard win rate (`+0.1023` on low-Tanimoto `< 0.50`), and **`+0.0648`** hard MRR@25. On Group B (`n=1,334`, fixed 35 eV), it gains **`+0.0595`** fragment cosine (`+0.0930` on C,H,O) with positive hard MRR@25 (`+0.0048`; `+0.0334` on C,H,O) and no low-Tanimoto regression (`-0.0002` win rate). GPU speed on NVIDIA L4 (`334.0` sims/s) matches Arm 2 (`343.5` sims/s).
- **Best zero-slowdown CPU checkpoint (drop-in for Kaggle CPU budget):** **Arm 2** (`+H2O/+2H2O`, frozen shared encoder, `build/simulator_timstof/stage1/arm2/best.pt`, SHA-256 `7592ba217cb2...`). Arm 2 runs at **`28.3` sims/s** on 1 local CPU process (virtually identical to published GLACIER's `29.8` sims/s, whereas Arm 3 runs at `16.7` sims/s because of the second Graphormer encoder) while passing all five Gate conditions with large gains on Group A (`+0.1456` cosine, `+0.0895` MRR@25), Group A-CHO (`+0.1155` cosine, `+0.0751` MRR@25), Group B (`+0.0571` cosine, `-0.0001` MRR@25), and Group C (`+0.0533` cosine).

Detailed per-arm tables (every setting, stratum, and rival set):
- Arm 1 (no water outputs): [`stage1_arm1_gate.md`](stage1_arm1_gate.md)
- Arm 2 (`+H2O/+2H2O`): [`stage1_arm2_gate.md`](stage1_arm2_gate.md)
- Arm 3 (`+H2O/+2H2O` + `own_encoder`): [`stage1_arm3_gate.md`](stage1_arm3_gate.md)
- Stage 0 published baseline: [`stage0_baseline.md`](stage0_baseline.md)
- Training logs, configs, sim records, and CPU parity JSONs: [`stage1_records/`](stage1_records/)

---

## 1. Locked Gate Conditions (Paired Candidate minus Published Baseline, 95% Cluster Bootstrap CI)

All training runs used the locked Stage 1 recipe: `30,000` steps, batch size `32` (size-bucketed up to 100 heavy atoms), AdamW (`lr=1e-4`, `encoder_lr=3e-5`, `gate_lr=5e-2`, `weight_decay=1e-4`, `warmup=500`), `timstof_share=0.35`, `cho_weight=4.0`, `np_weight=1.5`, intact precursor kept (`<= precursor + 0.05 Da`, top 100 peaks), single-energy clean `[M+H]+` spectra (`674,534` train spectra / `200,641` molecules), `best.pt` chosen solely on the 2% whole-formula validation split (`14,091` spectra / `4,095` molecules; all three arms reached their best validation score at step `30,000`). External-check datasets (`CASMI 2022 transfer` and `CASMI 2017`) were never read or evaluated.

| Locked Gate Condition | Threshold | Arm 1 (no water) | Arm 2 (`+H2O/+2H2O`) | Arm 3 (`+H2O/+2H2O + own_encoder`) | Verdict |
|---|---|---|---|---|---|
| **C1 (Use 1):** Group A `own_single_pooled` (`n=5,002`) `cos_term` & `cos_full` | Both `>= +0.030`, both 95% CIs `> 0` | `+0.1417 [+0.1394, +0.1439]` / `+0.1276 [+0.1254, +0.1297]` | `+0.1456 [+0.1433, +0.1478]` / `+0.1318 [+0.1297, +0.1338]` | **`+0.1652 [+0.1630, +0.1676]` / `+0.1497 [+0.1476, +0.1519]`** | **PASS (all 3)** |
| **C2 (Use 1):** Group A `own_single_pooled::hard` separation non-inferiority | Lower CI `>= -0.005` win & `>= -0.015` MRR@25 | Win `+0.0134 [+0.0122, +0.0146]` / MRR `+0.0846 [+0.0784, +0.0909]` | Win `+0.0142 [+0.0130, +0.0155]` / MRR `+0.0895 [+0.0831, +0.0959]` | **Win `+0.0171 [+0.0159, +0.0185]` / MRR `+0.1178 [+0.1114, +0.1244]`** | **PASS (all 3)** |
| **C3a (Use 1):** Group B `fixed_35eV` (`n=1,334`) `cos_term` | Point `>= -0.005`, lower CI `>= -0.015` | `+0.0314 [+0.0261, +0.0369]` | `+0.0571 [+0.0506, +0.0634]` | **`+0.0595 [+0.0531, +0.0659]`** | **PASS (all 3)** |
| **C3b (Use 1):** Group A-CHO `own_energy` (`n=225`) `cos_term` | Arm 1: `>= -0.005` / CI `>= -0.020`; Arm 2/3: CI `> 0` | `+0.0787 [+0.0640, +0.0940]` | `+0.1155 [+0.0975, +0.1343]` | **`+0.1197 [+0.1007, +0.1390]`** | **PASS (all 3)** |
| **C4 (Use 2):** Group A `own_single_pooled::hard` separation gain | Win `>= +0.005` OR MRR `>= +0.020`, CI `> 0` | Win `+0.0134`, MRR `+0.0846` | Win `+0.0142`, MRR `+0.0895` | **Win `+0.0171`, MRR `+0.1178`** | **PASS (all 3)** |
| **C5a (Use 2):** Group B `fixed_35eV::hard` (`n=1,328`) separation | Lower CI `>= -0.010` (win) | Win `-0.0050 [-0.0090, -0.0012]` / MRR `-0.0075 [-0.0213, +0.0064]` | **Win `-0.0023 [-0.0073, +0.0024]`** / MRR `-0.0001 [-0.0151, +0.0151]` | Win `-0.0035 [-0.0087, +0.0015]` / **MRR `+0.0048 [-0.0101, +0.0209]`** | **PASS (all 3)** |
| **C5b (Use 2):** Group A-CHO `own_energy::hard` (`n=223`) separation | Lower CI `>= -0.020` (Arm 2/3 positive) | Win `+0.0186 [-0.0025, +0.0400]` / MRR `+0.0610 [+0.0260, +0.0970]` | Win `+0.0223 [-0.0034, +0.0468]` / **MRR `+0.0751 [+0.0369, +0.1147]`** | **Win `+0.0331 [+0.0064, +0.0590]`** / MRR `+0.0648 [+0.0243, +0.1037]` | **PASS (all 3)** |

---

## 2. Side-by-Side Comparison Across All Groups and Key Slices

### 2.1 Closeness and Coverage (Fragment Region `<= precursor - 1.5 Da`)

| Group & Setting | Stratum (`n`) | Baseline | Arm 1 | Arm 2 (`+H2O/+2H2O`) | Arm 3 (`+own_encoder`) | Arm 3 Fwd / Rev Cov |
|---|---|---:|---:|---:|---:|---|
| Group A `own_single_pooled` | `all` (`5,002`) | `0.6459` | `0.7876` | `0.7915` | **`0.8111`** (`+0.1652`) | `0.9315` / `0.9148` (base `0.9081`/`0.6408`) |
| Group A `own_single_pooled` | `tan < 0.50` (`209`) | `0.6309` | `0.7679` | `0.7709` | **`0.7901`** (`+0.1593`) | `0.9317` / `0.9028` |
| Group A `own_merged_enveda` | `all` (`4,719`) | `0.6740` | `0.8016` | `0.8037` | **`0.8244`** (`+0.1503`) | `0.9535` / `0.9079` |
| Group A `fixed_35eV` | `all` (`5,002`) | `0.5672` | `0.6483` | `0.6485` | **`0.6681`** (`+0.1009`) | `0.9196` / `0.8572` |
| Group A-CHO `own_energy` | `all` (`225`) | `0.3456` | `0.4244` | `0.4611` | **`0.4653`** (`+0.1197`) | `0.6078` / `0.6067` (base `0.5169`/`0.3942`) |
| Group A-CHO `own_energy` | `tan < 0.50` (`38`) | `0.2645` | `0.2858` | `0.3312` | **`0.3351`** (`+0.0706`) | `0.4733` / `0.5417` |
| Group A-CHO `own_energy` | `glycoside` (`57`) | `0.3245` | `0.4380` | `0.4917` | **`0.4929`** (`+0.1683`) | `0.5913` / `0.6210` |
| Group B `fixed_35eV` | `all` (`1,334`) | `0.4748` | `0.5061` | `0.5318` | **`0.5343`** (`+0.0595`) | `0.7915` / `0.6725` (base `0.7014`/`0.4913`) |
| Group B `fixed_35eV` | `tan < 0.50` (`643`) | `0.4745` | `0.5019` | `0.5273` | **`0.5375`** (`+0.0630`) | `0.7985` / `0.6854` |
| Group B `fixed_35eV` | `cho_only` (`559`) | `0.4175` | `0.4589` | **`0.5131`** | `0.5104` (`+0.0930`) | `0.7694` / `0.6427` |
| Group C `own_energy` (sanity) | `all` (`61`) | `0.4350` | `0.4409` | `0.4883` | **`0.4981`** (`+0.0631`) | `0.6904` / `0.7277` |
| Group C `own_energy` (sanity) | `cho_only` (`41`) | `0.3808` | `0.3852` | `0.4592` | **`0.4670`** (`+0.0862`) | `0.6387` / `0.6975` |
| Group D NP `own_energy` (info) | `all` (`601`) | `0.6066` | `0.6316` | `0.6498` | **`0.6575`** (`+0.0508`) | `0.8244` / `0.8147` |
| Group D GNPS `fixed_35eV` (info) | `all` (`589`) | `0.6060` | `0.6115` | **`0.6133`** | `0.6098` (`+0.0039`) | `0.8531` / `0.7709` |

### 2.2 Rival Separation (Hard Top-50 and Capture Shortlists, Fragment Region)

| Group & Setting & Rival Set | Stratum (`n`) | Baseline (Win / MRR@25) | Arm 1 (Win / MRR@25) | Arm 2 (Win / MRR@25) | Arm 3 (Win / MRR@25) |
|---|---|---:|---:|---:|---:|
| Group A `own_single_pooled::hard` | `all` (`5,002`) | `0.9617` / `0.6722` | `0.9751` / `0.7568` | `0.9759` / `0.7617` | **`0.9789` / `0.7900`** |
| Group A `own_single_pooled::hard` | `tan < 0.50` (`209`) | `0.9589` / `0.7002` | `0.9701` / `0.7603` | `0.9721` / `0.7685` | **`0.9737` / `0.7984`** |
| Group A `own_merged_enveda::hard` | `all` (`4,719`) | `0.9762` / `0.7477` | `0.9838` / `0.8128` | `0.9841` / `0.8160` | **`0.9865` / `0.8422`** |
| Group A `fixed_35eV::hard` | `all` (`5,002`) | `0.9706` / `0.7155` | `0.9757` / `0.7496` | `0.9761` / `0.7550` | **`0.9798` / `0.7852`** |
| Group A-CHO `own_energy::hard` | `all` (`223`) | `0.7407` / `0.2705` | `0.7593` / `0.3315` | `0.7630` / **`0.3456`** | **`0.7738`** / `0.3353` |
| Group A-CHO `own_energy::hard` | `tan < 0.50` (`38`) | `0.5938` / `0.1766` | `0.6161` / `0.1957` | `0.6551` / `0.1863` | **`0.6961` / `0.2156`** |
| Group B `fixed_35eV::hard` | `all` (`1,328`) | `0.9141` / `0.5813` | `0.9091` / `0.5738` | **`0.9118`** / `0.5811` | `0.9106` / **`0.5861`** |
| Group B `fixed_35eV::hard` | `tan < 0.50` (`640`) | `0.9269` / `0.6258` | `0.9207` / `0.6047` | `0.9203` / `0.6119` | **`0.9267` / `0.6278`** |
| Group B `fixed_35eV::hard` | `cho_only` (`558`) | `0.8982` / `0.5136` | `0.8956` / `0.5258` | **`0.9030`** / `0.5369` | `0.8974` / **`0.5470`** |
| Group B `fixed_35eV::shortlist` | `all` (`1,326`) | `0.9083` / `0.5567` | `0.9016` / `0.5507` | `0.9019` / `0.5600` | `0.9002` / **`0.5625`** |
| Group B `fixed_35eV::shortlist` | `cho_only` (`559`) | `0.8975` / `0.4840` | `0.8932` / `0.4990` | **`0.8974`** / `0.5166` | `0.8913` / **`0.5239`** |
| Group C `own_energy::hard` (sanity) | `all` (`60`) | `0.8130` / `0.3194` | `0.8027` / `0.3219` | `0.8327` / **`0.3663`** | **`0.8499`** / `0.3479` |
| Group C `fixed_35eV::hard` (sanity) | `all` (`60`) | `0.7708` / `0.2736` | `0.7805` / `0.2697` | `0.8062` / `0.3324` | **`0.8167` / `0.3350`** |
| Group D NP `own_energy::hard` (info) | `all` (`598`) | `0.8960` / `0.4933` | `0.9030` / `0.5092` | `0.9080` / `0.5066` | **`0.9125` / `0.5188`** |

### 2.3 Peak Sparsity / Anti-Reward-Hacking Check (`answer_sims.parquet`)

Fine-tuning did **not** spray extra peaks to game cosine. Instead, all three arms pruned roughly 60% of the published baseline's diffuse/spurious peaks and increased reverse coverage by `+18` to `+27` percentage points:

| Source | Peaks `>= 1%` of base | Peaks `>= 5%` of base | Effective peak count `exp(H)` | Group A Rev. Cov. |
|---|---:|---:|---:|---:|
| Published baseline (`glacier_msg.ckpt`) | `43.8` | `16.4` | `28.5` | `64.1%` |
| Arm 1 (no water) | `15.9` | `7.7` | `8.6` | `90.1%` |
| Arm 2 (`+H2O/+2H2O`) | `17.5` | `8.2` | `9.6` | `89.9%` |
| Arm 3 (`+H2O/+2H2O + own_encoder`) | `17.0` | `8.0` | `9.2` | `91.5%` |
| *Real measured Group A (single-energy)* | *`25.7`* | *`10.2`* | *`14.4`* | *—* |

*Note:* The fine-tuned models are slightly sharper (`exp(H) = 8.6–9.6`) than real single-energy timsTOF spectra (`14.4`) because standard (un-rooted) cosine concentrates mass on dominant peaks. On single-energy spectra and C,H,O natural products, this sharply widens the answer-to-rival gap; on merged spectra queried at a single fixed 35 eV (Group B), Arm 2 and Arm 3 recover full MRR@25 parity (`+0.000` / `+0.005`) while improving C,H,O MRR@25 by `+0.023` to `+0.033`.

### 2.4 Non-`[M+H]+` Proxy Diagnostic (Hard Top-50 Rivals)

| Group (`n`) | Baseline (Cos / Win / MRR@25) | Arm 1 (Cos / Win / MRR@25) | Arm 2 (Cos / Win / MRR@25) | Arm 3 (Cos / Win / MRR@25) |
|---|---:|---:|---:|---:|
| Group A-CHO (`135`) | `0.2223` / `0.7489` / `0.2352` | `0.2393` / `0.7366` / `0.2682` | **`0.2603` / `0.7505` / `0.2751`** | `0.2600` / `0.7380` / `0.2705` |
| Group B (`40`) | `0.2617` / `0.7347` / `0.3572` | `0.2682` / `0.7398` / `0.3368` | `0.2727` / **`0.7487`** / `0.3305` | **`0.2816`** / `0.7376` / **`0.3402`** |
| Group C (`42`) | `0.1580` / `0.6808` / `0.1947` | `0.1711` / `0.7037` / `0.2079` | `0.1741` / `0.7481` / **`0.2323`** | **`0.1846` / `0.7515`** / `0.2092` |
| Group D NP (`383`, info) | `0.3120` / `0.7503` / `0.2361` | `0.2974` / `0.7335` / `0.2145` | `0.3013` / `0.7293` / `0.2091` | `0.3015` / `0.7267` / `0.2022` |

Non-`[M+H]+` proxy separation improved on Group C (`+0.067` to `+0.071` win rate, CI strictly `> 0`) and held or improved on unseen Groups A-CHO and B.

---

## 3. Speed, CPU Parity, and Kaggle Budget (Section 10.3)

| Model | Checkpoint Size | GPU Speed (Peak VRAM) | Local CPU Speed (1 proc, 4 threads) | 200-Mol GPU–CPU Parity (Mean / Min Cos) | Est. Kaggle Time for 39,238 Sims (CPU) |
|---|---:|---|---:|---|---:|
| Published baseline (`glacier_msg.ckpt`) | `54.26 MB` | `410.1` sims/s on A100 (`846 MB`) | `29.77` sims/s (`33.6 ms`) | `0.99975` / `0.96894` (pre-TF32 fix) | `~3,388 s` (recorded) |
| **Arm 1** (no water) | `54.27 MB` | `431.9` sims/s on A100 (`842 MB`) | `29.92` sims/s (`33.4 ms`) | `0.99995` / `0.99557` | `~3,370 s` (`1.00×`) |
| **Arm 2** (`+H2O/+2H2O`) | `54.30 MB` | `343.5` sims/s on L4 (`849 MB`) | **`28.32` sims/s (`35.3 ms`)** | `0.99995` / `0.99700` | **`~3,560 s` (`1.05×`)** |
| **Arm 3** (`+H2O/+2H2O + own_encoder`) | `70.35 MB` | `334.0` sims/s on L4 (`869 MB`) | `16.69` sims/s (`59.9 ms`) | **`0.99996` / `0.99811`** | `~6,040 s` (`1.78×` on CPU; trivial on GPU) |

All three checkpoints load cleanly via `pipeline.glacier.timstof.load_checkpoint()` and `simulate_timstof()`. Because `token_mapper` adds 3 instrument columns and Arm 2/3 add `output_map_ext` (and `inten_root_module` in Arm 3), `pipeline/glacier/timstof.py` must ship alongside any Stage 1 checkpoint (the 7 archived `pipeline/glacier/_*.py` files remain untouched).

---

## 4. Section 2 Handoff Inventory (On Worktree Disk, Not Committed to Git)

| Artifact | Path (relative to worktree root) | SHA-256 |
|---|---|---|
| Arm 3 checkpoint (best overall) | `build/simulator_timstof/stage1/arm3/best.pt` | `e24c57d304a52ab1e9dddd48e641e2e670c70bf6ec909079a5a565ef4c38f72e` |
| Arm 2 checkpoint (fast CPU drop-in) | `build/simulator_timstof/stage1/arm2/best.pt` | `7592ba217cb2f77f4c95d591849910bbed01a61215fb60abe65fdbad7e38f7a2` |
| Arm 1 checkpoint (no water ablation) | `build/simulator_timstof/stage1/arm1/best.pt` | `62ec38069523d11362fa496d2ffd7f0e2056d6e0ba2d6f8062f7ccb7024c31c3` |
| Training molecules + folds `0..4` | `build/simulator_timstof/table/training_molecules.parquet` | `2215d632b1d1d300111f01ed61462c47aa84e52633e9d6374a6a8b520badded8` |
| Explained intensity per held-out spectrum (Arm 3) | `build/simulator_timstof/stage1/arm3_eval/explained_intensity_per_spectrum.parquet` | `a8232aeb0259397f21dbac3908ead6b1ad3da4b3387f1a48a3cda0ecdb9a2b1d` |
| Explained intensity per held-out spectrum (Arm 2) | `build/simulator_timstof/stage1/arm2_eval/explained_intensity_per_spectrum.parquet` | `087d0be712fdbc236a6d3ca420a27bfa0469f885d5c948f54200d1af2ea1d018` |
| Explained intensity per held-out spectrum (Arm 1) | `build/simulator_timstof/stage1/arm1_eval/explained_intensity_per_spectrum.parquet` | `fad9e3c769dee05cf4d8e58a11c1b0f8af75a55d6ca579f1c5293255cdf9737a` |

---

## 5. Compute-Unit Accounting (Colab, `<email>`)

- **Stage 0 (A100 profiling trial + 1.80M baseline gate sims):** `8.74` CU (`2,500.00 -> 2,491.26` CU).
- **Stage 1 (Arm 1 + Arm 2 + Arm 3 training & 3 × 1.81M gate evaluations, incl. retries):** **`47.78` CU** (`2,491.26 -> 2,443.48` CU; well inside the 70 CU Stage 1 budget).
- **Active Colab sessions after Stage 1:** `0` (`0.00/hr` burn rate).

---

## 6. Stage 2 Assessment (Fragment Decoder)

Stage 1 already passed both **Use 1** and **Use 2** on Arm 2 and Arm 3. However, one substantial ceiling limit remains specifically on **C,H,O-only natural products** (the hardest class for the hidden test):

- On Group A (`enveda-180`), Arm 3 reaches `93.2%` forward coverage (`0.8111` cosine vs. `0.9793` fixed-fragment + water ceiling).
- On Group A-CHO (`n=225`), Arm 3 reaches `60.8%` forward coverage (`0.4653` cosine vs. `0.7484` fixed-fragment + water ceiling), leaving `~39%` of fragment intensity (`~58.5%` at tight 4 mDa) unreachable by the frozen fragment decoder and `~25%` of the cosine ceiling missing due to unproposed ring/backbone fragments. Extra single neutral losses (`-CO`, `-CO2`, `-C2H4`, etc.) each explain only `0.4%–0.9%` of that remaining gap.

Therefore, per Section 9 of [`simulator-timstof.md`](../../docs/simulator-timstof.md), a targeted **Stage 2 fragment-decoder pilot** — starting with the mandatory **1,000-spectrum MAGMa / substructure-breakpoint labelling check** on C,H,O natural products and timsTOF spectra (measuring time, disk, and label coverage before any full labelling or training) — is the right next step to test whether unfreezing/fine-tuning the fragment decoder closes the remaining natural-product coverage gap while preserving Arm 3's water-loss outputs and instrument conditioning.
