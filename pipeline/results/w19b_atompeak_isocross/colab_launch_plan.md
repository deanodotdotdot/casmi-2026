# Wave 19B (`w19b-atompeak-isocross`) — Pre-GPU Implementation & Colab Launch Plan

**Status:** Pre-GPU implementation, local balanced slate build (`0 CU`), Round-2 Opus blocker fixes (true fork multiprocessing `DataLoader` + mass-sharded 250k worker caches; strict `0.501` `w18_0500_lse_fiora_v2` evaluation baseline; matched train/infer `max_peaks`; same-slate decoy exclusion + `<= 3 mDa` wrong-spectrum AUC monitor), 20-step CPU smoke (`model_health.py PASS`), and all 21 unit/rule tests complete. **STOPPED FOR READ-ONLY CLAUDE OPUS 5.5 HIGH ROUND-2 PRE-GPU REVIEW** (`0` GPU allocated, `0 CU` spent, `0` CASMI / `sealed_1_3` reads).

---

## 1. Architecture Summary (`AtomPeak-IsoCross v1`, 5th Orthogonal Neural Paradigm)

Pure 2D-Graph Atom <-> MS2-Peak Bidirectional Cross-Attention + K-Candidate Isomer Set-Attention (`pipeline/atompeak_isocross/`):

- **Total parameters:** **`13,562,204` (`13.56M`)** — ZERO molecular fingerprints (`AST`-audited), ZERO stereochemistry (`strip_stereo`), NO `instrument_token`.
  - `spec_enc` (`4.19M`): 4-layer SwiGLU Transformer (`d=256, heads=8, d_ff=768`, up to 64 peaks; auto-matched to `train_max_peaks=48` on `w18b` pack so train & infer peak caps match 100% identically), fp32 multi-scale sinusoidal encoding (`0.01–2000 Da`) of `mz` and neutral loss `prec - mz`, `[sqrt(it), log1p(100*it), mz/prec, is_above_prec]`, pairwise `|mz_i - mz_j|` delta-m/z attention bias, and learned conditioning embeddings for `adduct` (10 competition + `unknown`), `polarity` (`-1/+1`), continuous sinusoidal `(ce_min, ce_ev, ce_max)`, and `ce_known` flag.
  - `mol_enc` (`3.57M`): 4-layer pure 2D SwiGLU Graphormer (`<= 96` heavy atoms; element 11 types, degree, formal charge, total H, hybridization, is_aromatic, in_ring, ring_size, exact atom+H mass sinusoidal embedding; per-layer SPD `0..10` + direct bond type `SINGLE/DOUBLE/TRIPLE/AROMATIC/CONJUGATED` pairwise biases).
  - `bridge` (`4.05M`): 2-layer Bidirectional `Peak -> Atom` + `Atom -> Peak` Cross-Attention with masked attention pooling, gated interaction readout `[h, c, h*c, |h-c|]` -> `u_cand (256)` + `s_ind`.
  - `set_head` (`1.75M`): 2-layer permutation-equivariant Set-Transformer over unique 2D `K` same-formula candidates -> `s_set`, combined as `s_final = 0.5 * s_ind + 0.5 * s_set` (`s_ind` and zero-mean same-formula `s_final_sf` also exported for multi-formula shortlists).
- **Checkpoint footprint (`fp32`, `weights_only=True`):** **`51.83 MiB` (`54,351,854` bytes < `65 MB`)**.
- **Exact P3 & Anti-Shortcut Guarantees:**
  - Empty spectrum (`n_peaks == 0`) zeros `u_cand`, `s_ind`, `s_set`, and `s_final` identically (`empty_max_abs == 0.0`, `empty_spread == 0.0`).
  - Stereochemistry stripped idempotently on every molecule and unique 2D structures deduplicated before `set_head` (`stereo_max_abs_diff == 0.0`).
  - Multi-spectrum `lse_v1` (`tau=1.0`) and `mean` pooling with `formate_equal` adduct weights.
  - Training loss combines listwise CE (`s_ind`, `s_set`, `s_final`) + Soft-Tanimoto KL (`softmax(Tanimoto^2 / 0.15)`) + **Mass-Matched Wrong-Spectrum Neutralization Loss** (strictly excluding BOTH self AND all same-slate decoys; `KL(unif || p_wrong)` + variance penalty + `s_real - s_wrong` margin on truth) with BOTH global `wrong_spec_auc` AND exact-mass `<= 3 mDa` `wrong_spec_auc_3mda` monitors!

---

## 2. Verified Zero-Leakage Balanced Isomer Slates (`slates_manifest.json`)

Built locally in `273.2s` (`0 CU`, `nice -n 10`) from the verified `w18b` `IK14`-disjoint pack + `$INPUTS/formula_to_isomer/index`:

- **Artifact:** `build/w19b_atompeak_isocross/isomer_slates.npz` (`39.86 MiB`, `41,792,794` bytes, `allow_pickle=False`, SHA-256 `fa83656126fcb2cefd75368347b888eaff68d9db33e3f29a4d4c7ef1bfe957e1`).
- **Coverage:** `246,921 / 247,583` (`99.73%`) train slates with `K >= 2` (`242,589` full `K = 16`), `12,826 / 12,857` (`99.76%`) val slates with `K >= 2` (`12,610` full `K = 16`), mean `K = 15.857`, `1,940,491` unique stereo-free SMILES across `46,058` formulas.
- **Anti-Exposure-Bias Balance:** **`46.66%` Annotated/COCONUT** (`1,800,757` decoy slots) vs **`53.34%` PubChem-only** (`2,058,318` decoy slots), mixing top-Tanimoto hard close isomers with diverse same-formula isomers (`Tanimoto p25=0.151, p50=0.211, p75=0.306, p90=0.438, p95=0.582`).
- **Zero-Leakage Audit:** `casmi_files_read = 0`, `decoy_overlap_full_ban_comp_key = 0`, `decoy_overlap_full_ban_rdkit_ik14 = 0`, `decoy_overlap_val_comp_key = 0`, `decoy_overlap_val_rdkit_ik14 = 0`, `decoy_self_hits = 0`, `stereo_marker_smiles = 0`.

---

## 3. Measured GIL-Free Fork Multiprocessing Throughput & Local CPU Smoke (`0 CU`)

Replaced threaded batch building (`~0.124–0.145 s/batch` GIL-serialized) with persistent `torch.utils.data.DataLoader(..., num_workers=N, prefetch_factor=4, persistent_workers=True, multiprocessing_context="fork")` + mass-sharded worker affinity + `250k` per-worker `GraphCache` (`OMP_NUM_THREADS=1` per worker):

| Loader Config (`B=32`, 100 real batches, `nice -n 10`) | `s/batch` | Speedup vs GIL | Projected `3,750`-batch epoch CPU time |
|---|---:|---:|---:|
| `num_workers = 0` (GIL baseline) | `0.1239 s` | `1.0×` | `7.74 min/ep` |
| `num_workers = 6`, Cold Ep 1 | `0.0316 s` | `3.9×` | `1.98 min/ep` |
| `num_workers = 6`, Warm Mass-Sharded (Ep 3+) | **`0.0115 s`** | **`10.8×`** | **`0.72 min/ep` (`43s`)** |
| `num_workers = 8`, Cold Ep 1 / Fresh Ep 2 | `0.0287 s / 0.0250 s` | `4.3–5.0×` | `1.56–1.79 min/ep` |
| `num_workers = 8`, Warm Mass-Sharded (Ep 3+) | **`0.0118 s`** | **`10.5×`** | **`0.74 min/ep` (`44s`)** |

- **20-step full-model (`13.56M`) CPU smoke on real pack + slates (`num_workers=4`, `16.8s`):**
  - `e180 = 40.0%`, `neg = 35.0%`, `eff_max_peaks = 48` (matched to pack), `tr_wAUC = 0.497`, `val_mrr_final = 0.20581`, `val_wAUC3mDa = 0.533 (n=2)`.
  - `pipeline/model_health.py`: **`PASS`** (`min_rel_l2 = 0.0702 >= 0.01`, all 15 tracked modules adapted, 0 clamped scalars, all conditioning norms `> 0`).
  - Checkpoint size: **`51.83 MiB` (`54,351,854` bytes)**, verified `weights_only=True` reload.
- **10-molecule real `dev04_bundle` CPU inference smoke (`160` rows, `max_spectra=4`, auto-matched `max_peaks=48`):**
  - `1.08s` scoring (`0.05s` featurization), `0` NaNs, **`p3_empty_max_abs = 0.0`**, **`p3_empty_spread = 0.0`**, **`p3_stereo_max_abs_diff = 0.0`**, `casmi_files_read = 0`.
- **Startup 50-step throughput probe:** `train.py` automatically logs exact `s/batch`, `slates/s`, and projected `min/epoch` at step 50 on Colab.

---

## 4. Colab GPU Launch Plan (Execute ONLY After Opus Round-2 `PASS` & Coordinator Approval)

- **Upload payload (~295 MiB total, ~20–30s chunked upload):**
  - `spectra.npz` (`175.5 MiB`), `isomer_slates.npz` (`39.9 MiB`), `dev04_bundle.tar` (`~68 MiB`), `atompeak_code.tar.gz` (`< 0.1 MiB`).
- **Training schedule (`bf16` + fused SDPA + EMA `0.999`, `num_workers=-1` auto fork MP, `60% non_e180 / 40% e180`, `35% neg / 65% pos`):**
  - **Phase 0 Kill-Gate (`4` epochs + `model_health.py` + `phase0` `dev04` eval):**
    - A100 (`B=32`, `120k slates/ep`, `8` fork workers): `~10–14 min` (`~2.0–2.8 CU`; timeout `3600s`).
    - L4 (`B=24`, `96k slates/ep`, `6–8` fork workers): `~20–26 min` (`~1.0–1.6 CU`; timeout `5400s`).
    - Gate: exact `P3 empty == 0.0` & `P3 stereo == 0.0`, `val_wrong_spec_auc in [0.44, 0.56]`, Enveda standalone MRR@25 `>= 0.35` (or same-formula MRR `>= 0.45`) and 75/25 blend gain over GLACIER v2 `>= +0.005` (or Enveda MRR `>= 0.42`).
  - **Full training (`18` total epochs) + full `dev04_bundle` + `S_sel` P1 foreign-donor scoring:**
    - **A100 (`40/80 GB`):** `~40–55 min` total (`~10–15 CU`; full stage timeout `7200s`).
    - **L4 (`24 GB`):** `~1.5–2.0 hours` total (`~7–10 CU`; split into 2 × 7-epoch stages, `10800s` timeout each).
  - **Expected `dev04_bundle` Top-25 (`3,370` mols, `max_spectra=8`, `max_peaks=48`) inference:** `~10–14 seconds` on L4 (`< 20 seconds` target).

### Exact Launch Command (after approval)

```bash
.venv/bin/python -u pipeline/atompeak_isocross/colab_run.py \
  --session w19b-atompeak-isocross \
  --phase0-epochs 4 \
  --total-epochs 18 \
  --epoch-slates 120000 \
  --batch-size 32 \
  --lr 5e-4 \
  --e180-frac 0.40 \
  --neg-frac 0.35 \
  --max-cu-budget 25.0 \
  --gpus A100,L4
```

### Post-GPU 0-CU Evaluation Command (Strictly vs `0.501` `w18_0500_lse_fiora_v2`)

```bash
nice -n 10 .venv/bin/python -u pipeline/results/w19b_atompeak_isocross/eval_w19b_dev04_boardsim.py \
  --scores build/w19b_atompeak_isocross/colab_out/full/dev04_scores_full_best.parquet \
  --out pipeline/results/w19b_atompeak_isocross/eval_dev04_boardsim.json \
  --signal-col ap_final_sf_lse
```
