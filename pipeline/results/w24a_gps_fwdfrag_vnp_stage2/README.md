# Wave 24A (`w24a-gps-fwdfrag-vnp-stage2`) — Full Evaluation & Archival Record

**Overall Verdict: `INCONCLUSIVE` (Both Arm A and Arm B — Do NOT Merge into `main`; archive results only).**
- **Arm A (`0.0 CU`, `0.0 s` extra runtime — `R1a_zg2_zfi` + `AnaCross`-aware Stage-2 placement): `INCONCLUSIVE`.** Fixed-parameter settings achieved modest lifts (`+0.00106` to `+0.00158`), and the Phase-3 branch implementation passed `0.000e+00` production-vs-offline parity and pure-RDKit live smoke. However, selection-honest strict nested 5-fold OOF gains were only `+0.00043 [-0.00029, +0.00181]` (`A8 KEEP1`) and `+0.00013 [-0.00041, +0.00181]` (`B9 cal_r1`), Enveda moved `-0.00014..-0.00015` vs shipped `w22b + w20c` (`-0.00015..-0.00017` vs `w22b`) across every setting, `A6` significantly hurt Class 2B (`-0.00160 [-0.00288, -0.00040]`, and `-0.00103 [-0.00218, -0.00018]` on `A8`/`B9`), and `B9` had `H_top1 = 0.00075` (`6` Class-3A cases) relative to shipped `w22b + w20c` (`0` vs `w22b`). That does not meet our `KEEP` bar; code stays parked unmerged on branch `w24a-gps-fwdfrag-vnp-stage2` for reference.
- **Arm B (`GPS-FwdFrag` Stage-2 verification, Colab Tesla T4): `INCONCLUSIVE` / NOT WIRED** (unused `pipeline/gps_fwdfrag/` removed from branch; full Phase-2 T4 evaluation archived below).

**Baseline (Shipped Day-3 Flagship on `main`):** `w22b + w20c` (`w22b_0506_libguard_mvnp_v2` = **`0.51194`** `KEEP1`, `w22b_0506_libguard_mvnp_v2_calr1` = **`0.51350`** `cal_r1`, `Enveda -0.00002`, `TIMS +0.00000`, `C1 -0.00008` incremental vs `w22b`, `+0.0002` vs `0.501`).

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` overlap, zero `pickle`, zero new external files under `build/`. Arm A spent `0.0 CU`; Arm B ran one audited Colab Tesla T4 scoring pass (`644.6 s` compute, `~0.40–0.65 CU` attributable T4; VM stopped & verified released).

---

## 1. Arm A (`0.0 CU`, `0.0 s` Extra Runtime): `AnaCross`-Aware & Multi-Verifier Agreement Stage-2 (`INCONCLUSIVE`)

Evaluated in [`eval_arm_a_anacross_stage2.py`](eval_arm_a_anacross_stage2.py) -> [`arm_a_anacross_stage2_report.json`](arm_a_anacross_stage2_report.json) (`boardsim_ac dev_2_3`, `20×400`, `n_boot = 2,000`, strict 5-fold regime-blind OOF + strict nested 5-fold OOF placement, all Stage-2 weights strictly `>= 0`, `0%` prior shrinkage).

### A. Standalone Stage-2 Reranking (`n = 1,175`, Strict 5-Fold Regime-Blind OOF, All Weights `>= 0`)

Adding two already-computed within-molecule z-scores (`z_g2` for `GLACIER v2` and `z_fiora` for `FIORA-timsTOF v2`, previously diluted to `5.2%` inside DB-derived `combiner_v2`) yields tight, positive 5-fold OOF weights (`z_cv2 = 1.08855 ± 0.0982`, `z_g2 = 0.63395 ± 0.0679`, `z_fiora = 0.45102 ± 0.0705`, `z_ana = 0.53017 ± 0.0316`, `z_w13_h2 = 0.39236 ± 0.0951`, `z_w13_h1 = 0.29708 ± 0.0731`):

| Reranker (`0.0 CU`) | 3A ALL MRR@25 (R@1) | 3A `NP-637` | 3A `Enveda` (105) | 3A `TIMS` (13) | 3B ALL MRR@25 (R@1) | 3B `NP-637` | 3B `Enveda` (105) | 3B `TIMS` (13) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_w20c_5b` (ref, 15 feats) | `0.34031` (`30.89%`) | `0.52701` | `0.8498` | `0.8231` | `0.23399` (`20.94%`) | `0.38352` | `0.6410` | `0.7932` |
| `R1a_zg2_zfi` (+`z_g2, z_fiora`, 17 feats) | `0.34270` (`31.32%`) | `0.52854` | `0.8519` | `0.8269` | `0.23384` (`20.94%`) | `0.38564` | `0.6337` | `0.7954` |
| `R1c_zg2_zfi_ana` (+`ana_clip, ana_pos`, 19 feats) | `0.34301` (`31.32%`) | `0.52764` | `0.8519` | `0.8269` | `0.23400` (`21.02%`) | `0.38513` | `0.6364` | `0.7954` |

### B. Coupled `boardsim_ac dev_2_3` (`20×400`, `n_boot = 2,000`) & Real `637-NP` Class 3A/3B vs `w22b + w20c`

Effective `AnaCross`-aware margin (strictly monotone, `alpha_ana >= 0`):
`m_eff(vc, slot) = (s_neural_virt - db_n[slot]) + alpha_ana * clip(ana_cond, -2.0, 3.0)`, gated by `ana_cond >= 0.0` when finite (`NaN` abstains neutrally with `+0.0` bonus and no veto).

**Both fixed-parameter arms AND strict nested 5-fold OOF placement arms are reported side by side below (`H_top1` shown as `vs w22b / vs w22b+w20c`):**

| Arm (`0.0 CU`) | Eval Type | `m7_probes` | `Δ vs w22b+w20c` `[95% CI]` | `m6_sub1 Δ` | `C1 Δ` | `C2A Δ` | `C2B Δ` `[95% CI]` | `C3A Δ` | `C3B Δ` | `Ev Δ` (`vs w22b` / `vs ship`) | `TB Δ` (vs `w22b`) | `NP-637 3A Δ` (`Ev`/`TB`/`COCO`) | `NP-637 3B Δ` (`Ev`/`TB`/`COCO`) | `H_top1` (`vs w22b` / `vs ship`) |
|---|---|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|---|---|
| `REF_w22b_w20c_k1` (`KEEP1`) | ref | `0.51194` | ref | ref | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `-0.00002` / ref | `+0.0000` | ref | ref | `0` / ref |
| `A4_R1a_k1_anaVeto0` (`ana>=0` only) | fixed | `0.51245` | `+0.00051 [+0.00001, +0.00076]` | `+0.00060` | `+0.0000` | `+0.0000` | `+0.0007` | `+0.0021` | `+0.0003` | `-0.0000` / `+0.0000` | `+0.0000` | `-0.0012` (`+0.0000`/`+0.0000`/`-0.0014`) | `-0.0009` (`+0.0008`/`+0.0000`/`-0.0013`) | `0` / `0` |
| `A6_R1a_k1_a1.5_t4.0_v0` (`v2_k1_ana_r2r3_t40_k25`) | fixed | `0.51300` | `+0.00106 [+0.00005, +0.00317]` | `+0.00140` | `-0.0000` | `-0.0000` | **`-0.00160 [-0.00288, -0.00040]`** | `+0.0055` | `+0.0027` | `-0.00015` / `-0.00014` | `+0.0000` | `+0.0138` (`+0.0121`/`+0.0110`/`+0.0143`) | `+0.0234` (`+0.0405`/`+0.0128`/`+0.0202`) | `0` / `0` |
| `A8_R1a_k1_nested_oof` (`KEEP1`) | **nested OOF** | `0.51236` | `+0.00043 [-0.00029, +0.00181]` | `+0.00058` | `-0.0000` | `-0.0000` | **`-0.00103 [-0.00218, -0.00018]`** | `+0.0024` | `+0.0013` | `-0.00017` / `-0.00015` | `+0.0000` | `+0.0094` (`+0.0121`/`+0.0110`/`+0.0088`) | `+0.0160` (`+0.0341`/`+0.0128`/`+0.0125`) | `0` / `0` |
| `REF_w22b_w20c_calr1_fixed` (`tau1=9,lg=0.6`) | ref | `0.51350` | ref | ref | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `-0.00002` / ref | `+0.0000` | ref | ref | `0` / ref |
| `B4_R1a_calr1_anaVeto0` (`ana>=0` only) | fixed | `0.51401` | `+0.00051 [+0.00001, +0.00076]` | `+0.00060` | `+0.0000` | `+0.0000` | `+0.0007` | `+0.0021` | `+0.0003` | `-0.0000` / `+0.0000` | `+0.0000` | `-0.0012` (`+0.0000`/`+0.0000`/`-0.0014`) | `-0.0009` (`+0.0008`/`+0.0000`/`-0.0013`) | `0` / `0` |
| `B7_R1a_calr1_a1.25_t9_t4_v0` (`v2_cal_r1_ana_r2r3_t40_k25`) | fixed | `0.51485` | `+0.00135 [+0.00003, +0.00310]` | `+0.00166` | `-0.0000` | `-0.0000` | `+0.00030 [-0.00194, +0.00178]` | `+0.0058` | `+0.0024` | `-0.00015` / `-0.00014` | `+0.0000` | `+0.0125` (`+0.0073`/`+0.0128`/`+0.0135`) | `+0.0203` (`+0.0310`/`+0.0128`/`+0.0183`) | `0` / `0` |
| `B6_R1a_calr1_a1.5_t9_t4_v0` (`v2_cal_r1_ana15_r2r3_t40_k25`) | fixed | `0.51508` | `+0.00158 [+0.00005, +0.00318]` | `+0.00199` | `-0.0000` | `-0.0000` | `-0.00070 [-0.00273, +0.00049]` | `+0.0077` | `+0.0027` | `-0.00015` / `-0.00014` | `+0.0000` | `+0.0186` (`+0.0169`/`+0.0110`/`+0.0191`) | `+0.0281` (`+0.0405`/`+0.0128`/`+0.0260`) | `0` / `0` |
| `B8_R1a_calr1_a1.5_t9_t4.5_v0` | fixed | `0.51482` | `+0.00132 [+0.00002, +0.00309]` | `+0.00163` | `-0.0000` | `-0.0000` | `+0.0001` | `+0.0058` | `+0.0024` | `-0.00015` / `-0.00014` | `+0.0000` | `+0.0143` (`+0.0137`/`+0.0128`/`+0.0145`) | `+0.0210` (`+0.0310`/`+0.0128`/`+0.0192`) | `0` / `0` |
| `B9_R1a_calr1_nested_oof` (`cal_r1`) | **nested OOF** | `0.51363` | `+0.00013 [-0.00041, +0.00181]` | `+0.00022` | `-0.0000` | `-0.0000` | **`-0.00103 [-0.00218, -0.00018]`** | `+0.0008` | `+0.0013` | `-0.00017` / `-0.00015` | `+0.0000` | `+0.0109` (`+0.0121`/`+0.0110`/`+0.0107`) | `+0.0184` (`+0.0341`/`+0.0128`/`+0.0153`) | **`0` / `0.00075` (6 C3A)** |

- **Why Arm A Is Archived `INCONCLUSIVE` (Not Merged):**
  1. **Selection-honest strict nested 5-fold OOF does not clear the `KEEP` bar:** `A8 KEEP1` yields `+0.00043 [-0.00029, +0.00181]` and `B9 cal_r1` yields `+0.00013 [-0.00041, +0.00181]` (95% CIs span zero). In raw `picked_by_fold`, folds `0–2` sat right at the `-0.00020` training-fold Enveda guardrail (`train_ev_d = -0.000200, -0.000185, -0.000191` with `alpha_ana = 1.5`), fold `3` picked `alpha_ana = 1.5` (`train_ev_d = 0.0`), and fold `4` selected `alpha_ana = 0.0, ana_veto = -1e9` with `train_ev_d = 0.0`.
  2. **Consistent Enveda drag & Class 2B harm:** Enveda moves `-0.00014..-0.00015` vs shipped `w22b + w20c` (`-0.00015..-0.00017` vs `w22b`) across all active `alpha_ana > 0` settings (`A6`, `A8`, `B6`, `B7`, `B9`). `A6` significantly harms Class 2B (`-0.00160 [-0.00288, -0.00040]`), and both nested-OOF arms (`A8`, `B9`) harm Class 2B (`-0.00103 [-0.00218, -0.00018]`).
  3. **`B9` Rank-1 regression vs shipped `w22b + w20c`:** While `B9` has `H_top1 = 0` (`0 / 8,000`) relative to `w22b` alone, relative to shipped `w22b + w20c` (`cal_r1`) it has `H_top1 = 0.00075` (`6` Class-3A cases, `0.003261` within Class 3A) because inner-fold selection chose `alpha_ana_r1 = 0.0` (with `ana_veto_r1 = 0.0`) and `tau1 = 10.0` on fold 2.

---

## 2. Arm B (`GPS-FwdFrag` Stage-2 Verification) — Phase-2 Real Colab T4 Results (`INCONCLUSIVE`)

**Arm B Verdict (`GPS-FwdFrag` in `Mass-VNP v2` Stage-2): `INCONCLUSIVE` / NOT WIRED (unused `pipeline/gps_fwdfrag/` removed from this branch).**
While `GPS-FwdFrag` is a genuinely strong standalone forward-physics verifier (beating `FIORA-timsTOF v2` standalone on zero-prior Class 3A/3B), once added to the full 6-channel `Mass-VNP v2` stack its incremental coupled gain over `0-CU Arm A` (`R1a_zg2_zfi` + `AnaCross`-aware placement) is `+0.00003` on `KEEP1` (`0.51303` vs `0.51300`) and `-0.00047` on `cal_r1` (`0.51461` vs `0.51508`), while symmetric DB-vs-virtual and DB-anchored glacier-slot `GPS-FwdFrag` placement both regress `Enveda` / `m7_probes`.

### A. Colab Tesla T4 Run, Hardware Throughput & 16-Mol Parity (`gps_gpu_parity_report.json`)

- **Checkpoint Verified:** `/home/dean/mass-spec-w20a-gps-fwdfrag/build/w20a_gps_fwdfrag/colab_out/full/gps_fwdfrag_best.pt` (`204,372,099` bytes, `sha256 = 9fe27dc5ac8bca41f669109d611c2bbcb6ec62163cbb0fb09cbf3a20ca47155c`, `epoch = 30`, `weights_only=True`, `use_ema=True`, `pipeline/model_health.py PASS`).
- **Colab T4 Run (`-s w24a-gps-fwdfrag-vnp`, `batch_size=256`, `mol_chunk_size=128`, `merge204060`):**
  - Scored **all `31,047 / 31,047`** unique `(dataset, molecule_id, smiles)` Stage-2 pairs (`29,510` unique SMILES, `1,171` active queries, `119,411` unique `merge204060` sims) in **`644.62 s` (`10.74 min`)** on 1× Tesla T4 (`48.2 pairs/s` overall, `~50.5 pairs/s` steady-state -> **`~63 s`** for `6,250` test cands on Kaggle `2× T4`).
  - **Peak RAM:** **`1.78 GB`** (`< 4.0 GB` budget; constant `1.73–1.77 GB` across all 10 chunks).
  - **Output Parquet:** `build/w24a_gps_fwdfrag_vnp_stage2/w20c_5b_gps_fwdfrag_m204060.parquet` (`sha256 = b433fd2eae777f04e96586d5cd08d34f105d2c766dcb6ad15e4d39f3a6dc3a13`, `0` NaNs, `0` rows with `gps_n_spec == 0`).
  - **Colab VM Released & Verified:** stopped in `finally`; verified `No active sessions found` on isolated session config and `Active assignments: 1` (concurrent `w18d` L4 only; account balance `459.52 -> 458.20 CU`, attributable T4 cost `~0.40–0.65 CU`).
- **16-Mol T4-vs-CPU Parity & P3 Purity (`gps_gpu_parity_report.json`):**
  - `80` stratified virtual parity pairs (`4` Enveda, `4` TIMS Bench, `4` GNPS-COCO, `4` GNPS-Analog): **`gps_n_spec_max_diff = 0`**, **`r = 0.999999..1.000000`** across all 8 signals (`gps_joint` `max_abs = 0.000792`, `mean_abs = 1.7e-5`, `r = 1.000000`; `gps_rearr_ent` `max_abs = 0.0`, `r = 1.000000`).
  - In-run GPU `P3 blind max abs = 0.0` across all 8 signals; local `P3 stereo max abs diff = 0.0` (`16` chiral flip pairs).

### B. Standalone Zero-Prior Stage-2 Results (`w24a_coupled_boardsim_report.json`, `n = 1,175`)

- **Single-channel standalone MRR@25 on `w20c_5b` Top-25:**
  - `GLACIER v2 (g2_hybrid)`: `3A = 0.26245` (`Ev 0.6043`, `TB 0.4448`), `3B = 0.20190` (`Ev 0.5715`, `TB 0.4443`)
  - **`GPS-FwdFrag (gps_exact_hyb / gps_joint_ent)`:** `3A = 0.25127 / 0.25064` (`Ev 0.5570 / 0.5596`, `TB 0.3907 / 0.4213`), `3B = 0.18606 / 0.18412` (`Ev 0.5249 / 0.5278`, `TB 0.3779 / 0.4142`) — beats `FIORA v2` overall and by `+0.032` Enveda 3A / `+0.028` Enveda 3B.
  - `FIORA-timsTOF v2 (fiora_hybrid)`: `3A = 0.24265` (`Ev 0.5277`, `TB 0.5604`), `3B = 0.18589` (`Ev 0.5031`, `TB 0.5604`)
- **Multi-channel 5-fold regime-blind OOF Stage-2 reranking (`w >= 0`):**

| Reranker | 3A MRR@25 (`Δ vs w20c` `[95% CI]`) | 3A R@1 | 3A `NP-637` (`Ev`/`TB`) | 3B MRR@25 (`Δ vs w20c` `[95% CI]`) | 3B R@1 | 3B `NP-637` (`Ev`/`TB`) |
|---|---|---:|---|---|---:|---|
| `R0_w20c_5b` (ref) | `0.34031` (ref) | `30.89%` | `0.5270` (`0.8498`/`0.8231`) | `0.23399` (ref) | `20.94%` | `0.3835` (`0.6410`/`0.7932`) |
| `R1a_armA` (`0-CU`, `+z_g2, z_fiora`) | `0.34270` (`+0.00239 [-0.00265,+0.00634]`) | `31.32%` | `0.5285` (`0.8519`/`0.8269`) | `0.23384` (`-0.00015 [-0.00358,+0.00333]`) | `20.94%` | `0.3856` (`0.6337`/`0.7954`) |
| `G1_w20c_gps_joint` (`+z_gps_joint`) | `0.34228` (`+0.00197 [-0.00179,+0.00514]`) | `31.23%` | `0.5282` (`0.8475`/`0.8231`) | `0.23439` (`+0.00041 [-0.00241,+0.00320]`) | `21.02%` | `0.3842` (`0.6424`/`0.7916`) |
| `G2_w20c_gps_dual` (`+z_gps_{ex,re,jnt}`) | `0.34298` (`+0.00267 [-0.00258,+0.00686]`) | `31.40%` | `0.5275` (`0.8429`/`0.8231`) | `0.23291` (`-0.00107 [-0.00549,+0.00280]`) | `20.85%` | `0.3819` (`0.6383`/`0.7916`) |
| `G3_armA_gps_dual` (`Arm A + GPS`) | `0.34350` (`+0.00319 [-0.00216,+0.00757]`) | `31.40%` | `0.5285` (`0.8463`/`0.8231`) | `0.23180` (`-0.00219 [-0.00621,+0.00131]`) | `20.60%` | `0.3822` (`0.6283`/`0.7916`) |
| `G4_armA_gps_dual_raw` | `0.34400` (`+0.00369 [-0.00176,+0.00824]`) | `31.49%` | `0.5293` (`0.8463`/`0.8231`) | `0.23236` (`-0.00163 [-0.00584,+0.00195]`) | `20.68%` | `0.3832` (`0.6280`/`0.7923`) |

### C. Coupled `boardsim_ac dev_2_3` (`20×400`, `n_boot = 2,000`) Real GPU Results vs `w22b + w20c`

| Arm (`Real T4 GPS-FwdFrag` vs `0-CU Arm A`) | `m7_probes` | `Δ vs w22b+w20c` `[95% CI]` | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `Ev Δ` | `TB Δ` | `NP3A Δ` | `NP3B Δ` | `H1` (`vs w22b`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF_armA_k1_a1.5_t4_v0` (`0-CU` ref) | `0.51300` | `+0.00106 [+0.00005,+0.00317]` | `-0.0000` | `-0.0000` | `-0.0016` | `+0.0055` | `+0.0027` | `-0.00015` | `+0.0000` | `+0.0138` | `+0.0234` | `0` |
| `K1_G1_gps_joint_std` (GPS rerank only) | `0.51217` | `+0.00023 [-0.00001,+0.00060]` | `+0.0000` | `+0.0000` | `+0.0002` | `+0.0010` | `+0.0001` | `-0.0000` | `+0.0000` | `+0.0000` | `-0.0002` | `0` |
| `K3_G3_armA_gps_std` (ArmA+GPS rerank) | `0.51250` | `+0.00056 [-0.00001,+0.00120]` | `+0.0000` | `+0.0000` | `+0.0005` | `+0.0018` | `+0.0015` | `-0.0000` | `+0.0000` | `-0.0002` | `-0.0001` | `0` |
| `K4_G3_armA_gps_aAna1.5_t4_v0` (`+0.00003` vs ArmA) | `0.51303` | `+0.00109 [+0.00008,+0.00322]` | `-0.0000` | `-0.0000` | `-0.0014` | `+0.0055` | `+0.0027` | `-0.0001` | `+0.0000` | `+0.0137` | `+0.0232` | `0` |
| `K5..K8` (symmetric `alpha_gps in {5,10}`) | `0.51192..0.51276` | `-0.00002..+0.00082` | `-0.0002..-0.0003` | `-0.0009..-0.0017` | — | — | — | `-0.0025..-0.0037` | `-0.0009..-0.0013` | — | — | `0` |
| `K9_G3_k1_nested_oof` (strict nested OOF) | `0.51239` | `+0.00045 [-0.00023,+0.00185]` | `-0.0000` | `-0.0000` | `-0.0008` | `+0.0024` | `+0.0013` | `-0.0002` | `+0.0000` | `+0.0092` | `+0.0158` | `0` |
| `K10_G2_k1_nested_oof` (5/5 folds `aAna=1.5`) | `0.51257` | `+0.00064 [-0.00017,+0.00329]` | `+0.0000` | `+0.0000` | `-0.0014` | `+0.0029` | `+0.0027` | `-0.0001` | `+0.0000` | `+0.0130` | `+0.0224` | `0` |
| `REF_armA_calr1_a1.5_t9_t4_v0` (`0-CU` ref) | `0.51508` | `+0.00158 [+0.00005,+0.00318]` | `-0.0000` | `-0.0000` | `-0.0007` | `+0.0077` | `+0.0027` | `-0.00015` | `+0.0000` | `+0.0186` | `+0.0281` | `0` |
| `R3_G3_armA_gps_aAna1.5_t9_t4_v0` (`-0.00047` vs ArmA) | `0.51461` | `+0.00112 [-0.00055,+0.00302]` | `-0.0000` | `-0.0011` | `-0.0005` | `+0.0077` | `+0.0027` | `-0.0001` | `+0.0000` | `+0.0184` | `+0.0279` | `4` |
| `R4..R7` (symmetric `alpha_gps in {5,10}`) | `0.51395..0.51435` | `+0.00045..+0.00085` | `-0.0002..-0.0009` | `-0.0013..-0.0033` | — | — | — | `-0.0025..-0.0037` | `-0.0009..-0.0013` | — | — | `0..9` |
| `R8_G3_calr1_nested_oof` (strict nested OOF) | `0.51395` | `+0.00045 [-0.00023,+0.00185]` | `-0.0000` | `-0.0000` | `-0.0008` | `+0.0024` | `+0.0013` | `-0.0002` | `+0.0000` | `+0.0108` | `+0.0182` | `0` |
| `R10_G2_calr1_nested_oof` (5/5 folds `aAna=1.5`) | `0.51413` | `+0.00064 [-0.00017,+0.00329]` | `+0.0000` | `+0.0000` | `-0.0014` | `+0.0029` | `+0.0027` | `-0.0001` | `+0.0000` | `+0.0162` | `+0.0263` | `0` |

- **DB-anchored `glacier`-slot `GPS-FwdFrag` ablation (`0.0 CU`):** Blending `z_gps_ex_ent` into `combiner_v2`'s DB-anchored forward slot (`w_gps in {0.15, 0.25, 0.35}` alongside `0.14 FIORA`) strictly degraded `m7_probes` vs `w_gps = 0.00` across all 3 policies (`0.51250 -> 0.51202..0.51211` KEEP1 std; `0.51296 -> 0.51264..0.51270` KEEP1 a1.5; `0.51455 -> 0.51370..0.51376` cal_r1; `w_gps=0.35` regressed Enveda `-0.0034`).

---

## 3. Parked Branch Reference Implementation, Parity & Live Smoke (Not Merged to `main`)

Before the Opus Pre-Merge audit established that selection-honest nested OOF did not clear our `KEEP` bar, Arm A's production wiring was implemented and fully verified on branch `w24a-gps-fwdfrag-vnp-stage2` (left parked unmerged for reference; unused `pipeline/gps_fwdfrag/` removed):
- **Production-vs-Offline `0.000e+00` Parity Audit (`check_arm_a_prod_parity.py` -> `arm_a_prod_parity_report.json`):**
  - `MV.V2_R1A_STAGE2_WEIGHTS` vs `R1a_zg2_zfi.mean_weights`: `17/17` weights `>= 0.0`, **`max_abs_diff = 0.000e+00`**.
  - `MV.score_v2_r1a_stage2` vs offline `X @ w`: **`max_abs_diff = 0.000e+00`** on `24` stratified molecules (`600` rows each across `base`/`3a`/`3b`) and all `1,171` active molecules (`86,889` rows).
  - `MV.place_mass_vnp_keep1` / `MV.place_mass_vnp_cal_r1` vs `ARM_A.place_anacross_aware`: **`0 / 242`** stratified and **`0 / 8,000`** full `boardsim_ac dev_2_3` placement mismatches across all 3 Arm A and 2 shipped v2 modes.
  - Frozen-mean production replay vs 5-fold OOF (`8,000` obs): `A6 = 0.51295` vs `0.51300` (`-0.00005`), `B7 = 0.51485` vs `0.51485` (`-0.00000`), `B6 = 0.51503` vs `0.51508` (`-0.00005`).
- **Live 2-Mol Pure-RDKit Smoke (`run_live_smoke_pure_rdkit.py` -> `live_smoke_pure_rdkit_summary.json`, `MASS_SPEC_DISABLE_FAST_CHEM=1`):**
  - `OFF` parity (`w18_0500_lse_fiora_v2`, branch vs `main`, `200` rows): `max_abs_diff = 0.0`.
  - Live `A_noref` KEEP1 (`ev-9e90a5499f0f0c88` rescued to Rank 2, `rank1_locked_verified = True`, `n_mol_errors = 0`), live `B_tier3a` cal_r1 (rescued to Rank 1, `8/8` cached models reused, `n_mol_errors = 0`), live Kaggle `Batch` `commit_selftest` PASS (`output_discarded_unchanged = True`, `20.33 s`).
