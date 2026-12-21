# Wave 18 Class 2A Experiment 5: `MSAlign`-Style Pretrained `DreaMS` + Hard Same-Formula PubChem Cross-Modal Ranker (`MSAlign-timsTOF`) — **DROP**

**Verdict:** `DROP` at the Phase 0 kill-gate (`~5.2 CU` total on Colab `L4`, saving `~15–18 CU` by stopping before full training). No production code (`pipeline/config.py`, `pipeline/isomer_rank/stage.py`) was modified. Zero CASMI files, zero `sealed_1_3` rows, and zero `final_slice_t1.txt` structures were read or trained on (`locked_paths_opened = 0`).

## Summary of findings

This experiment tested two stages of the `MSAlign` same-formula PubChem contrastive retrieval idea on `dev04_cube` (`is_dev04 == True`, folds `0–4`, `3,370` molecules, `334,208` shortlist rows) and `boardsim_ac dev_2_3` (`m7_probes.json`):

1. **Stage A (Zero-shot audit of public MIT/CC-BY `MSAlign` non-MolDeBERTa checkpoints on Zenodo `23372807`):**
   - Inspecting `msalign_star_massspecgym_formula_seed0.zip` confirmed two standalone MIT/CC-BY checkpoints that do **not** require the gated CC-BY-NC-ND `MolDeBERTa` model: `dreams_fingerprint.ckpt` (SHA-256 `2ff71428…`, `DreaMS_embedding` × `Morgan r=2 4096`) and `bins_fingerprint.ckpt` (SHA-256 `7313db62…`, `0.1 Da` binned spectrum × `Morgan r=2 4096`). Both were extracted by byte range without downloading `MolDeBERTa` and loaded safely with `weights_only=True`.
   - Raw `dreams_fingerprint` looked strong on unadjusted offline metrics (`B_full` native `NP_eq` union `+0.10795 [+0.08064, +0.13850]`, `dev04_cube` OOF Enveda `+0.10508`, TIMS Bench `+0.19562`), but **failed purity catastrophically**: `P3` spectrum-blind close-isomer AUC was `0.7248` (`0.8077` pair-weighted, `raw blind max = 17.16`), `S_null` alone added `+0.03479 [+0.02195, +0.04797]` over `B_full`, and `train_pos` `exposure_did` vs `flare_v2` reached **`+1.2340 z [+1.1298, +1.3320]`** (`FAIL`).
   - Subtracting the empty-peak blind score post-hoc (`real - blind`) fixed `exposure_did` (`-0.1491 z` for `dreams_fingerprint`, `-0.4011 z` for `bins_fingerprint`) but collapsed `B_full` native `NP_eq` gain to **`+0.000001`** (`dev04_cube` OOF weight `0.0` on all 5 folds) because the public checkpoints were never trained on empty spectra. Donor-centered `P1 S*` retained a small residual (`+0.00389 [+0.00076, +0.00766]`, `P2 Twin-Swap Public NP = +4.073`, `77.4%` positive), though MassSpecGym overlaps public evaluation molecules.

2. **Stage B (`MSAlign-timsTOF`, 4,000-step Phase 0 kill-gate on Colab `L4`):**
   - Built `pipeline/msalign_timstof/` (`110.62M` total / `40.25M` trainable params): pretrained `DreaMS` `ssl_model.ckpt` (SHA-256 `4b73da58…`, lower 5 layers frozen, top 2 unfrozen), dual-polarity adduct/polarity/multi-hot-CE/stepped conditioning (`use_instrument_token = False`), 8 condition-modulated Perceiver spectrum slots, stereo-free 8-group multi-scale molecular tower (`9,470` features: count-Morgan `r=1/2/3`, feature-Morgan `r=2`, RDKit path `1..7`, AtomPair count, TopologicalTorsion count, MACCS `166`, and `64` functional-group/ring SMARTS counts; candidate dropout `0.35`, feature dropout `0.15`), and exact in-forward null-spectrum subtraction `S(s, c, m) = (raw(s, c, m) - raw(null_s, c, m)) / tau`.
   - Trained strictly on real spectra (`e180 <= 25%`, `0` simulated rows, `796,887` active molecules filtered by both `w15_ma0b_hygiene/sampler_allowlist.parquet` and independent `final_slice_t1` + `dev04_cube` answer ban verification with `0` overlap) using hard same-formula PubChem negatives (`K = 48`, prioritizing `T >= 0.50`), cyclic-donor-centered InfoNCE (`w = 0.50`), cyclic-donor anti-exposure penalty (`w = 0.50`), measured same-formula Twin-Swap loss (`w = 0.60`), and in-batch InfoNCE (`w = 0.15`).
   - **Health & structural purity passed cleanly:** `pipeline/model_health.py PASS` across all 13 trainable module groups (`rel_l2` from `2.05%` to `41.5%` at step 500 and `11.1%`–`152%` at step 4,000; `tau = 0.1108` in `[0.03, 2.0]`; all conditioning embeddings non-zero norm), exact `P3 blind = 0.0` (`AUC = 0.5000`), exact `P3 stereo = 0.0` across `106,958` stereo SMILES, `P2 Twin-Swap Public NP = +1.2151 [+0.8054, +1.6836]` (`71.8%` positive, `PASS`), and high orthogonality (`Spearman r vs B_full = 0.3684`, `r vs ranker_ens4 = 0.3432`, `1 - R^2_nl(B_full) = 0.7823`, `d_eff: 2.83 -> 3.35`).
   - **Kill-gate decisively failed (`DROP`):**
     - `train_pos` `exposure_did` vs `flare_v2` reached **`+0.7678 z [+0.6651, +0.8546]`** (failing the `+0.15 z` kill limit by `5.1×` and the `+0.10 z` strict gate by `7.7×`; `train_neg_only` DiD was `+0.0054 z [-0.0462, +0.0503]`).
     - Spectrum-centered `P1` (`B_full|native|S_star` union `NP_eq`) collapsed to **`+0.000001 [-0.000001, +0.000003]`** (`p = 0.17`, `FAIL`), with `p1_paired_dnll(S - S_null) = +0.000906 [-0.003056, +0.004937]` (`p = 0.32`), `B_full|native|S` linear `= -0.000047`, `B_full|native|S` union `NP_eq = +0.002069 [-0.000013, +0.004283]`, and `gnps_0_4 = -0.00335` (`< -0.002` no-harm guard).
     - Standalone `S*` tautomer-clean close-isomer AUC collapsed to `0.5219` on Enveda natural products, `0.5000` on TIMS Bench, `0.5591` on Public NP, and `0.5962` on GNPS.
     - Realistic hidden-board evaluation on **`boardsim_ac dev_2_3` (`m7_probes.json`, vs `0.492`)** confirmed real-world harm: **`5-class expected board MRR = -0.005569 [-0.014825, +0.003490]`** (`0.498726 -> 0.493157`), driven by **`Class2A_coconut = -0.013694 [-0.031183, +0.004590]`** and **`Class1_twins = -0.004289 [-0.012650, +0.004846]`** (`Class2B_unannot = +0.006599`), while `dev04_cube` OOF lowered TIMS Bench `noref` (`-0.002789`) and Enveda `twins` (`-0.006190`).

## Root-cause diagnosis

Exact algebraic null-spectrum subtraction (`S(empty_spec, m) == 0.0`) guarantees `P3 blind == 0.0` but does **not** eliminate candidate-exposure bias on real spectra. Real spectra share a large common non-null direction `delta_bar = E_{s real}[q(s) - q(null)] != 0`. Any contrastive objective pitting real spectral-library positives (`train_pos`) against obscure same-formula PubChem hard negatives (`is_hard_neg_only`) rewards the 9,470-feature molecule tower for aligning "library-like / natural-product-like" molecules along `+delta_bar` and obscure PubChem decoys along `-delta_bar`. Even a small `+0.10` residual donor logit gap translates into `+0.768 z` within same-formula evaluation sets (`MA-1A`'s exact failure mode at `+0.647 z`), creating an apparent offline MRR gain on `public_np_0_4` (`+0.048`) and `gnps_0_4` (`+0.045`) that turns into **`-0.0137` Class 2A harm (`-0.0056` board)** on unseen COCONUT molecules in `boardsim_ac dev_2_3`. Once exposure is removed via `S*`, the remaining spectral evidence adds zero (`+0.000001`) beyond `B_full`'s six existing de novo neural models.

## Detailed metrics

### 1. Zero-MRR `S_sel` scorecard (`2,052` molecules, `155,856` rows, `0` locked paths)

| Signal | `B_full` native `NP_eq` union | `B_full` native `S*` (`P1`) | `P2` Twin-Swap PubNP | `P3` blind AUC | `P3` stereo | `r` vs `B_full` | `exp_DiD` (`train_pos`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage A `dreams_fingerprint` raw | `+0.107951 [+0.08064, +0.13850]` | `+0.003890 [+0.00076, +0.00766]` | `+4.073` (`77.4%`) | `0.7248` (`FAIL`) | `0.0` | `0.3177` | `+1.2340 z` (`FAIL`) |
| Stage A `dreams_fingerprint` nullsub | `+0.000001 [-0.000001, +0.000003]` | `+0.002647 [+0.00067, +0.00537]` | `+4.184` (`75.8%`) | `0.5000` | `0.0` | `0.2326` | `-0.1491 z` (`PASS`) |
| Stage A `bins_fingerprint` nullsub | `-0.000000 [-0.000001, +0.000001]` | `+0.002789 [-0.00170, +0.00690]` | `PASS` | `0.5000` | `0.0` | `0.1056` | `-0.4011 z` (`PASS`) |
| **Stage B Phase 0 `MSAlign-timsTOF` (4k)** | **`+0.002069 [-0.000013, +0.004283]`** | **`+0.000001 [-0.000001, +0.000003]`** | **`+1.215` (`71.8%`)** | **`0.5000` (`0.0` exact)** | **`0.0` exact** | **`0.3684`** | **`+0.7678 z` (`FAIL`)** |

### 2. Stage B Phase 0 `dev04_cube` strictly nested 5-fold OOF vs `0.492` (`stdR == 1.0`, `0%` prior shrinkage, `w = 0.35` selected on all 5 folds)

| Mode | Enveda NP (`168`) | TIMS Bench (`17`, 0-shot) | Public NP (`844`) | GNPS timsTOF (`2,341`) | `dev_pubchem_only` (`501`) |
|---|---:|---:|---:|---:|---:|
| `noref` | `+0.010421 [-0.025763, +0.045407]` (`51/24/93`) | `-0.002789 [-0.040193, +0.031381]` (`6/3/8`) | `+0.048074 [+0.036422, +0.060153]` (`354/90/400`) | `+0.044860 [+0.038680, +0.051189]` (`853/252/1236`) | `+0.037786 [+0.025977, +0.050578]` (`180/48/273`) |
| `twins` | `-0.006190 [-0.023622, +0.009830]` (`13/8/147`) | `+0.005524 [-0.021927, +0.030392]` (`4/1/12`) | `+0.027109 [+0.017789, +0.036929]` (`207/60/577`) | `+0.025616 [+0.020701, +0.030704]` (`465/172/1704`) | `+0.019815 [+0.010657, +0.029578]` (`81/23/397`) |
| `nolib` | `+0.004503 [-0.032580, +0.041087]` (`51/25/92`) | `-0.002789 [-0.040193, +0.031381]` (`6/3/8`) | `+0.050816 [+0.038604, +0.063673]` (`355/92/397`) | `+0.047722 [+0.041160, +0.054367]` (`854/254/1233`) | `+0.039837 [+0.027506, +0.053214]` (`180/48/273`) |

*(Note: the apparent `public_np_0_4` and `gnps_0_4` lifts are exposure-driven; see `boardsim_ac dev_2_3` below.)*

### 3. Stage B Phase 0 `boardsim_ac dev_2_3` (`m7_probes.json`, vs `0.492`, `20 × 400` boards, `470` clusters)

| Stratum / Metric | Base `0.492` | `+ MSAlign-timsTOF` (Phase 0) | Delta (95% cluster CI) |
|---|---:|---:|---:|
| **`m7_probes` 5-class expected board MRR** | `0.498726` | `0.493157` | **`-0.005569 [-0.014825, +0.003490]`** |
| `m7_probes` 6-class expected board delta | — | — | `-0.005579` |
| `Class1_twins` (`12.2%`) | `0.895422` | `0.891133` | `-0.004289 [-0.012650, +0.004846]` |
| **`Class2A_coconut` (`43.7%`)** | `0.757950` | `0.744256` | **`-0.013694 [-0.031183, +0.004590]`** |
| `Class2B_unannot` (`14.6%`) | `0.364236` | `0.370835` | `+0.006599 [-0.011678, +0.021414]` |
| `Class3A_1hop` (`17.8%`) | `0.019577` | `0.019346` | `-0.000232 [-0.001295, +0.000274]` |
| `Class3B_cluster` (`11.6%`) | `0.013926` | `0.014004` | `+0.000079 [-0.000599, +0.001233]` |
| Unweighted 5-stratum overall (`8,000` obs) | `0.425272` | `0.422680` | `-0.002592 [-0.011401, +0.003614]` |

## Compute & artifact provenance

- **Colab GPU spend (`~5.2 CU` total, well below the `24 CU` cap; `~15+ CU` saved by Phase 0 kill-gate):**
  - Run 0 (aborted on Zenodo `2 MB/s` throttle before switching to 0-CU local range downloads): `L4`, `~21.5 min` (`~0.98 CU`).
  - Run 1 (Stage A zero-shot scoring of `dreams_fingerprint` + `bins_fingerprint` across all `3,370` `dev04_cube` molecules + 500-step warmup before fixing the 1-line `ema_model` `requires_grad=False` health bug): `L4`, `34m47s` (`~1.58 CU`).
  - Run 2 (clean 4,000-step Phase 0 `MSAlign-timsTOF` + full `334,208`-row GPU evaluation + `P1`/`P2`/`P3` controls): `L4`, `58m25s` (`~2.64 CU`).
  - Session `-s w18-c2a-msalign-hardneg` verified stopped via `colab usage` and `colab sessions`.
- **Phase 0 checkpoint (kept in worktree `build/` only, not installed to `main`):**
  - `build/w18_c2a_msalign_hardneg/colab_phase0_run2/final/best_ema.pt` (`442,596,619` bytes, SHA-256 `f281a0b7cbafa372b405e0caaf1049df24f906d6ee9193523985cdbe0d91cb94`).
- **Committed scripts & JSON records in this directory:**
  - `eval_offline.py`
  - `stage_a_dreams_fp_raw_sel.json`, `stage_a_dreams_fp_nullsub_sel.json`, `stage_a_bins_fp_nullsub_sel.json`
  - `phase0_killgate_sel.json`, `phase0_boardsim_dev23.json`, `phase0_best_ema.record.json`, `phase0_gpu_eval_meta.json`
  - `train_pack_manifest.json`, `dev04_eval_pack_manifest.json`, `summary.json`
- **Code & tests:** `pipeline/msalign_timstof/` and `pipeline/tests/test_msalign_timstof.py` (`7/7` passing).
