# Wave 20A — Dual-Head GPS Forward Physics Simulator (`w20a-gps-fwdfrag`)

**Verdict for `isomer_rank` (`0.501 + w22b_libguard`):** **`INCONCLUSIVE` (HOLD — DO NOT wire into prior-dominated `isomer_rank` for Day 3).**
**Preserved Asset for Day 4 (`Mass-VNP` Zero-Prior Class 3 Stage-2 Verification):** `build/w20a_gps_fwdfrag/colab_out/full/gps_fwdfrag_best.pt` (`204,372,099` bytes, `sha256 = 9fe27dc5ac8bca41f669109d611c2bbcb6ec62163cbb0fb09cbf3a20ca47155c`, `epoch = 30`, `step = 82,962`, `model_health PASS`).

Zero CASMI, `sealed_1_3`, `S_conf`, or `final_slice_t1.txt` reads across the entire study. Zero production edits to `pipeline/fiora_timstof/`, `pipeline/config.py`, or `pipeline/isomer_rank/stage.py`.

## 1. Architecture & Pre-GPU Verification (`pipeline/gps_fwdfrag/`)

1. **8-Layer GPS Graph Transformer Backbone** (`6` structural + `2` condition-FiLM layers; `d_model = 384`, `8` heads, `25,514,885` params, BF16 fused SDPA):
   - Parallel Local Edge-GINE message passing + Global Multi-Head Self-Attention biased by Pairwise Shortest-Path Distance (`SPD`, clipped `0..12`, 13 buckets) and Same-Ring Pair Bias (`0..4`).
   - 16-dim Random-Walk Structural Encoding (`RWSE`, `(P^k)_{ii}` for `k = 2..17`) via Numba sparse CSR kernel.
   - SwiGLU FFN and explicit conditioning embeddings for `adduct` (11 tokens), `instrument` (5), `ce_kind` (3), `polarity` (3), plus continuous stepped CE `(min, mean, max, span, known, is_stepped)` and molecular mass.
   - Strictly stereo-free (`strip_stereo`), guaranteeing exact `P3 stereo == 0.0` fp32.
2. **Head 1 (`exact` — 256 Bond Cuts + 48 NP Neutral Losses & 2-Step Cascades, `MAX_FRAGS = 304`):**
   - Lifted real non-e180 `>300 Da` validation oracle intensity coverage (`n = 198`) from `FIORA v2 = 0.7952` -> **`0.8107 (+0.0155)`** (`All >300 Da`, `n = 200`: `0.8476 -> 0.8580`).
3. **Head 2 (`rearr` — Atom-Gated Dense Rearrangement `0.1 Da` Bin Head):**
   - Condition-modulated per-atom GPS embeddings -> gated low-rank (`r = 224`) projection summed over heavy atoms + global-pool residual -> `10,000` bins (`0.0..1000.0 Da`, `0.1 Da` spacing), non-negative via `softplus(raw - 2.5)^2`, strictly masked to `0.0` below `40.0 Da` and above `precursor_mz + 2.0 Da` (`oracle coverage = 1.0000`).

## 2. 30-Epoch Training, Model Health & Zero-Leakage Purity

Trained end-to-end (`1.0 * loss_exact + 0.5 * loss_rearr`, `e180 <= 22%`) on all `1,401,275` clean real spectra in `/home/dean/mass-spec/build/w18b_c2a_fiora_ik14_v2/pack/` (`0` `IK14` overlap with all `15,953` banned keys) on Colab A100 (`6` Phase-0 epochs + `24` continuation epochs = `30` epochs, `step = 82,962`, `best == last`).

- **Held-out IK14-disjoint validation (`68,538` real spectra, Ep 30, [`ep30_best.record.json`](ep30_best.record.json)):**
  - Head 1 (`exact`): `val_cos_sqrt_frag = 0.6513`, `val_ent_frag = 0.6278` — beating shipped 30-epoch `FIORA-timsTOF v2` (`0.6467 / 0.6229`) by **`+0.0046 / +0.0049`**.
  - Head 2 (`rearr`, 10k-bin `0.1 Da`): `val_rearr_cos_frag = 0.5240`, `val_rearr_ent_frag = 0.4900`.
- **`pipeline/model_health.py`:** **PASS** on `ep30_best.record.json` (`min_rel_l2 = 0.1376`, all 19 modules and 22 conditioning tokens healthy).
- **Exact P3 purity (`merge204060` and `native`):** `P3 blind max abs = 0.0`, `P3 stereo max abs diff = 0.0` (`n = 2,000` stereoisomers) across all 5 signals.
- **`S_sel` `exposure_did` vs `FLARE v2` (`1,362` strata, `489` clusters, [`ep30_m204060_exposure_did.json`](ep30_m204060_exposure_did.json)):** ALL 6 signals **strict PASS**:
  - `u16_s_joint`: `-0.0551 z [-0.1081, -0.0054]` PASS (`native`: `-0.0742 z`)
  - `u16_s_exact_hyb`: `-0.0518 z [-0.1052, +0.0012]` PASS
  - `u16_s_exact_ent`: `-0.0441 z [-0.0965, +0.0069]` PASS
  - `u16_s_joint_ent`: `-0.0310 z [-0.0832, +0.0171]` PASS
  - `u16_s_rearr_hyb`: `-0.0242 z [-0.0898, +0.0306]` PASS
  - `u16_s_rearr_ent`: `+0.0240 z [-0.0375, +0.0776]` PASS

## 3. Standalone 4-Way Forward-Physics Synergy (`merge204060`, Zero-Prior)

From [`ep30_m204060_pairwise_and_4way.json`](ep30_m204060_pairwise_and_4way.json) (`u16` scoring, `null_ce_policy = merge204060` matching `FIORA v2`):

- Head 2 (`s_rearr_hyb`) is genuinely orthogonal (`median Spearman r = 0.42..0.62` vs `FIORA v2`, `0.44..0.64` vs `GLACIER v2`, `0.45..0.63` vs Head 1).
- Switching `native -> merge204060` lifted zero-shot **TIMS Bench plant standards (`n = 17`, 100% missing CE)** standalone `u16 s_joint` `0.2829 -> 0.3364 (+0.0535)` (`u3 s_joint`: `0.2858 -> 0.3560 (+0.0702)`, Top-1 `23.5%`, exceeding `GLACIER v2` `0.2967` standalone).
- **4-Way Forward-Physics Blend (`0.60 GLACIER v2 + 0.15 FIORA v2 + 0.15 z(GPS_ex_ent) + 0.10 z(GPS_re_ent)`) vs `0.75 GLACIER v2 + 0.25 FIORA v2`:**
  - **Enveda natural products (168):** `0.57796 -> 0.61107` (**`+0.03311`**, Top-1 `41.1% -> 44.6%`)
  - **TIMS Bench plant standards (17):** `0.34011 -> 0.39443` (**`+0.05432`**, Top-1 `17.6% -> 23.5%`)
  - **Public natural products (843):** `0.51433 -> 0.52625` (**`+0.01192`**; 3-way `60G/20F/20Jnt`: **`0.52902, +0.01469`**)
  - **GNPS timsTOF stress (2,330):** `0.49713 -> 0.50292` (**`+0.00579`**; 3-way `60G/20F/20Jnt`: **`0.50346, +0.00633`**)

## 4. Strict `isomer_rank` Integration Gate (`0.501` and `0.501 + w22b_libguard`)

Evaluated across `dev04_cube` (strict nested 5-fold OOF with `timsbench` zero-shot) and coupled `boardsim_ac dev_2_3 m7_probes` in [`eval_ep30_4way_fusion_m204060.json`](eval_ep30_4way_fusion_m204060.json), [`eval_ep30_m204060_stacking.json`](eval_ep30_m204060_stacking.json), and [`eval_ep30_w22b_hybrid_gate.json`](eval_ep30_w22b_hybrid_gate.json) (50 arms covering pure `merge204060` and Hybrid CE `Head 1 merge204060 + Head 2 native`):

- **On `0.501` alone (pre-`w22b`):**
  - Pre-BDN `bal4_50_30_20_a0.18` (`merge204060`): `m7_probes = +0.00071 [-0.00066, +0.00226]` (`C1 +0.00033, C2A +0.00033, C2B +0.00358, C3B +0.00008`), stacking on `w18e` to `+0.00086` (`+0.00671` vs `0.500`, all 5 strata positive).
  - Pre-BDN Hybrid CE `h_bal4_50_30_20_a0.18`: `m7_probes = +0.00114 [-0.00068, +0.00361]`.
  - Stacked Hybrid CE `h_bal4_50_30_20_a0.18 + keep1_z6040_ent_w0.20` (`H_top1 == 0.0000`): `m7_probes = +0.00310 [+0.00052, +0.00625]` (`C2B = +0.02026`), but `Enveda noref = -0.00208`, `TIMS Bench = -0.00980`.
- **On `0.501 + w22b_libguard` (`a4b_dem_b2_s25_t95`, verified parity `m7 = +0.00412 [+0.00097,+0.00840]`, `Enveda noref = +0.00942`) — GATE FAILED:**
  - **`0 / 50` arms** satisfied the `AGENTS.md` non-regression rule (`enveda_0_4 >= 0.0000 AND timsbench >= 0.0000`).
  - Strict `enveda_nonharm` nested 5-fold OOF selected `__base__` (`0.00000`) on 6 of 8 families (`m/h_gslot`, `m/h_keep1`, `m/h_stack`) and `env = -0.00298, DEV = +0.00001 / -0.00036` on `m_bal4 / h_bal4`.
  - Pre-BDN `bal4` collapsed to noise on `boardsim_ac m7_probes`: `h_bal4_50_30_20_a0.18 = +0.00039 [-0.00256, +0.00343]`, `m_bal4_50_30_20_a0.18 = -0.00003 [-0.00281, +0.00208]`, `m_bal4_60_25_15_a0.18 = +0.00025 [-0.00253, +0.00230]`.
  - Post-BDN `KEEP1` conflicted with `w22b_libguard` on `Class1_twins` (`-0.00430` to `-0.00486`), leaving all CIs crossing zero (`h_bal4_a0.18_k1w0.20 = +0.00195 [-0.00173, +0.00556]`, `m_keep1_z6040_ent_w0.20 = +0.00100 [-0.00117, +0.00320]`).

## 5. Conclusion & Preserved Day-4 Use Case

Because `isomer_rank` (`0.501 + w22b`) is heavily dominated by database priors, `w22b_libguard`, `ens4`, `FLARE`, `F7-AnaCross`, and `BDN`, blending a 4th forward-physics model into `glacier_slot` does not clear the strict `Enveda >= 0 & TIMS >= 0` + `boardsim_ac` gate. **Do not wire into `isomer_rank`.**

Conversely, on **zero-prior / unannotated regimes** (`Class2B_unannot`: `+0.0208` MRR; standalone 4-way: `+0.033` Enveda / `+0.054` TIMS Bench / `+0.015` Public NP / `+0.006` GNPS over `GLACIER v2 + FIORA v2`), `GPS-FwdFrag` delivers strong, clean, exposure-free orthogonal lift and runs in **`~35–60 seconds` on Kaggle `2× T4`** for `400 mols × 20–50` generated candidates (`4.6 GB` VRAM, `< 2 GB` RAM; EMA-only export `102 MB` fp32). The trained checkpoint `build/w20a_gps_fwdfrag/colab_out/full/gps_fwdfrag_best.pt` is preserved intact on disk for Day-4 **zero-prior `Mass-VNP` Class 3 Stage-2 verification**.
