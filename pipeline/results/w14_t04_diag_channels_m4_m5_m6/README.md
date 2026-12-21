# Wave 14 Task T04: Read-Only Channel Diagnostics (`M4`, `M5`, `M7`)

- **Branch:** `exp-w14-t04-diag-m4-m5-m6`
- **Compute spent:** `0` Colab CU (`0` CASMI reads, `0` `fold == "external_check"` reads)
- **Gate verdicts:**
  - **`T11` (`#73` W13-C1 alkali backfill):** **`GO`** (`W13-C1` beats `ICEBERG` `0.10519` on every head; shipped `75/25` `H1+H2 = 0.17673`, `+0.07153`; `50/50` `h12_blend = 0.18087`, `+0.07568`).
  - **`T30` (`#77` Na/K measured relative-spectrum branch):** **`DROP`** (`12.92%` non-self candidate coverage at `Tanimoto >= 0.60`, well below the `50%` kill gate; `dev04` `np_cho` = `35.32%`).
  - **`T23` (`#72` permuted-spectrum bias subtraction):** **`DROP`** (on `enveda_0_4`, 8-seed within-fold shuffled `W13-C1` `H1+H2 (75/25)` = `0.02475 ± 0.00688`, `-0.01311` below exact random `E[MRR@25] = 0.03786`; `H2 = 0.01997`, `-0.01789`; `H1-BCE = 0.04303`, `+0.00517 < +0.02`; all 5 shipped neural channels are `< +0.02` above exact random under mass-matched null spectra).

---

## 1. M4 — 38 No-GLACIER Alkali Check (`#73`/`T11`) & `#77`/`T30` Coverage Kill-Test

Script: `run_m4_alkali_and_coverage.py` · Record: `m4_alkali_and_coverage.json`

### 1A. Standalone `MRR@25` on the exact `38` no-GLACIER `dev04` molecules (`#73`/`T11` Gate)
Dataset composition (`folds 0..4` only): `22` `gnps_timstof_stress`, `16` `public_natural_products` (`35 [M+Na]+`, `2 [M+K]+`, `1 [M+Na]+,[M-H]-`; `3,800` shortlisted rows). Scores were read from `build/w13c1_subformula_v2/w13c1_v2_dev04_scores.parquet` and verified bit-exact against `pipeline/results/track3_w13c_subformula_ranker/cube_hook.py:_load_z_scores` (`max_abs_diff = 0.0`).

| Channel / Head | All 38 `MRR@25` | All 38 `Top-1` | `public_np` (`n=16`) | `gnps` (`n=22`) | Paired `Δ` vs `ICEBERG` (`95% CI`, `W/L/T`) |
|---|---:|---:|---:|---:|---|
| `ICEBERG` backfill (baseline) | `0.10519` | `0.07895` | `0.14164` | `0.07869` | reference (`0.10519` exact match) |
| **`W13-C1 H1+H2` (shipped `75/25` `z_h2`/`z_h1_bce`)** | **`0.17673`** | `0.07895` | `0.15777` | `0.19051` | `+0.07153 [-0.04111, +0.18878]` (`16/7/15`) |
| `W13-C1 H1+H2` (parquet `50/50` `h12_blend`) | `0.18087` | `0.07895` | `0.16201` | `0.19458` | `+0.07568 [-0.04576, +0.19781]` (`18/7/13`) |
| `W13-C1 H2` (`MaxSim+Global`) | `0.16813` | `0.07895` | `0.16674` | `0.16914` | `+0.06294 [-0.03282, +0.16340]` (`16/5/17`) |
| `W13-C1 H1` (`BCE`) | `0.13542` | `0.05263` | `0.11408` | `0.15094` | `+0.03023 [-0.08548, +0.14523]` (`14/8/16`) |
| `W13-C1 H1` (`Tani`) | `0.12594` | `0.07895` | `0.14752` | `0.11025` | `+0.02075 [-0.10610, +0.14590]` (`8/12/18`) |
| `FLARE v2` (context) | `0.16531` | `0.13158` | `0.17863` | `0.15563` | `+0.06012 [-0.05264, +0.18021]` (`10/8/20`) |
| `ranker_ens4` (context) | `0.15955` | `0.07895` | `0.14010` | `0.17370` | `+0.05436 [-0.04864, +0.15353]` (`17/3/18`) |
| `lib_noref_t1a` (context) | `0.03555` | `0.00000` | `0.03388` | `0.03677` | `-0.06964 [-0.16193, +0.00549]` (`10/11/17`) |

- **Verdict (`#73`/`T11`):** **`GO`**. Every `W13-C1` head beats `ICEBERG` (`0.10519`), and both `H1+H2` blends (`0.17673` shipped `75/25`, `0.18087` `50/50`) also beat standalone `FLARE v2` (`0.16531`) and `ranker_ens4` (`0.15955`).

### 1B. `#77`/`T30` 0-CU Measured Same-Adduct Structural-Relative Coverage Kill-Test
Reference pool: `build/clean/combined.parquet` (`2,235,970` spectra), strictly excluding all `15,330` banned keys from `collect_banned_keys()` (`final_slice_t1.txt` `579` + `exclude_keys.txt` `5,806` + `exclude_alias_keys.txt` `683` + `dev04` truth keys `12,007`; `0` CASMI reads). Unbanned unique reference IK14s per adduct: `[M+H]+` `230,890`, `[M-H]-` `94,016`, `[M+Na]+` `19,313`, `[M+CH2O2-H]-` `19,094`, `[M+Cl]-` `6,270`, `[M+NH4]+` `6,214`, `[M+K]+` `1,518`. Fingerprint: RDKit Morgan `radius=2`, `2048`-bit (`GetMorganGenerator`).

| Target Shortlist | Mols | Candidates | Cand `T>=0.60` (non-self) | Cand `T>=0.60` (all unbanned) | Cand `T>=0.50` (non-self) | Cand `T>=0.70` (non-self) | Median Max `T` | Answer `T>=0.60` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`38` no-GLACIER Na/K (alkali adducts only)** | `38` | `3,800` | **`12.92%`** | `13.18%` | `27.95%` | `5.47%` | `0.3939` | `58.62%` (`n=29`) |
| `38` no-GLACIER (incl. 1 dual-adduct `[M-H]-`) | `38` | `3,800` | `13.21%` | `13.47%` | `28.66%` | `5.61%` | `0.4000` | `58.62%` (`n=29`) |
| `38` no-GLACIER `gnps_timstof_stress` (alkali) | `22` | `2,200` | `12.45%` | `12.77%` | `27.27%` | `5.05%` | `0.3881` | `47.06%` (`n=17`) |
| `38` no-GLACIER `public_natural_products` (alkali) | `16` | `1,600` | `13.56%` | `13.75%` | `28.88%` | `6.06%` | `0.4068` | `75.00%` (`n=12`) |
| **`dev04` `np_cho` shortlists (all query adducts)** | `717` | `71,491` | **`35.32%`** | `35.86%` | `54.83%` | `18.70%` | `0.5192` | `73.97%` (`n=680`) |

- **Verdict (`#77`/`T30` Na/K branch):** **`DROP`**. Candidate coverage on the `38` Na/K shortlists is **`12.92%`** (`<< 50%` gate); ~87% of Na/K candidates (and ~65% of `np_cho` candidates) have no unbanned same-adduct relative at `Tanimoto >= 0.60`.

---

## 2. M5 — Within-Fold Permuted-Spectrum Control (`#72`/`T23`) & 5-Channel Correlation / Null Audit

Script: `run_m5_permuted_control.py` · Record: `m5_permuted_control.json`

### 2A. `W13-C1` Within-Fold Shuffled-Query Control (`8` seeds) + Mass-Matched Null
All `129,827` unique candidate SMILES across `enveda_0_4 ∪ timsbench ∪ np_0_4 ∪ dev_pubchem_only` (`1,529` molecules, `folds 0..4`) were encoded once in `fp16` + packed `fp5286` using `w13c1_subformula_v2_last.pt`, then scored under true spectra, `8` within-`(dataset, fold)` derangements (`seeds 101..108`), and closest-neutral-mass within-fold null spectra. Exact analytical uniform-random `E[MRR@25] = mean((1/K_m) * H_{min(25, K_m)})` (for `K=100`, `0.03816`) is reported alongside naive `1/K` (which is random `Top-1`, `~0.0100`).

| Slice (`n`) | Exact Rand `E[MRR@25]` (`1/K`) | Head | True `MRR@25` | 8-Seed Perm `MRR@25` (`mean ± std`) | Excess vs Exact Rand | Excess vs `1/K` | Mass-Matched Null `MRR@25` (Excess vs Rand) |
|---|---:|---|---:|---:|---:|---:|---:|
| **`enveda_0_4` (`168`)** | **`0.03786`** (`0.00992`) | **`H1+H2 (75/25)`** | `0.44744` | **`0.02475 ± 0.00688`** | **`-0.01311`** | `+0.01483` | `0.05271` (`+0.01485`) |
| `enveda_0_4` (`168`) | `0.03786` (`0.00992`) | `H2` | `0.32778` | `0.01997 ± 0.00593` | `-0.01789` | `+0.01005` | `0.03793` (`+0.00007`) |
| `enveda_0_4` (`168`) | `0.03786` (`0.00992`) | `H1 (BCE)` | `0.24140` | `0.04303 ± 0.00883` | `+0.00517` | `+0.03311` | `0.05980` (`+0.02194`) |
| `timsbench` (`17`) | `0.03816` (`0.01000`) | `H1+H2 (75/25)` | `0.06369` | `0.01451 ± 0.00447` | `-0.02365` | `+0.00451` | `0.01969` (`-0.01847`) |
| `np_0_4` (`1,029`) | `0.03697` (`0.00980`) | `H1+H2 (75/25)` | `0.34462` | `0.03036 ± 0.00284` | `-0.00661` | `+0.02056` | `0.05523` (`+0.01826`) |
| `dev_pubchem_only` (`501`) | `0.03410` (`0.00894`) | `H1+H2 (75/25)` | `0.31867` | `0.03600 ± 0.00501` | `+0.00190` | `+0.02706` | `0.05865` (`+0.02455`) |

- **Design caveat:** Because each permuted spectrum retains its source molecule's neutral formula during subformula tokenization, this control tests spectrum-independent candidate bias and cannot detect a formula-dependent candidate prior.
- **Verdict (`#72`/`T23`):** **`DROP`**. On `enveda_0_4`, 8-seed within-fold permuted `W13-C1` `H1+H2 (75/25)` is `-0.01311` **below** exact random `0.03786` (`H2`: `-0.01789`; `H1-BCE`: `+0.00517 < +0.02`). There is no meaningful spectrum-independent candidate bias to subtract.

### 2B. Mass-Matched Null Spectra Across All 5 Neural Channels (`enveda_0_4`, `n=168`, Exact Rand = `0.03786`)

*(Context only: FLARE and `ranker_ens4` true `MRR@25` values are read from `dev04_cube` rather than recomputed; `GLACIER v2` was recomputed across all 5 shared simulation stores with `14,029/16,747` (`83.8%`) finite rows and `store_recomputed_true_mrr25 = 0.48949`.)*

| Neural Channel | True `MRR@25` | Mass-Matched Null `MRR@25` | Null `Top-1` | Excess vs Exact Rand (`0.03786`) |
|---|---:|---:|---:|---:|
| `FLARE v1` | `0.32085` | `0.01960` | `0.00000` | `-0.01826` |
| `FLARE v2` | `0.34626` | `0.02186` | `0.00000` | `-0.01600` |
| `ranker_ens4` | `0.45930` | `0.03487` | `0.00595` | `-0.00299` |
| `W13-C1 H2` | `0.32327` | `0.03793` | `0.00595` | `+0.00007` |
| `GLACIER v2` (all 5 stores, `83.8%` finite) | `0.53885` (`0.48949` 5-store) | `0.05028` | `0.01190` | `+0.01242` |
| `W13-C1 H1+H2 (75/25)` | `0.44712` (`0.44744` live) | `0.05271` | `0.01190` | `+0.01485` |
| `W13-C1 H1 (BCE)` | `0.23997` | `0.05980` | `0.02976` | `+0.02194` |

### 2C. 5-Channel Within-Shortlist Spearman Correlations (Mean `r`: `dev_0_4` / `enveda_0_4`)

| Channel | `ranker_ens4` | `glacier_v2` | `flare_v1` | `flare_v2` | `w13c1_h2` | `w13c1_h1_bce` | `w13c1_h12` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ranker_ens4` | `1.000` | `0.357 / 0.501` | `0.596 / 0.673` | `0.590 / 0.680` | `0.284 / 0.423` | `0.248 / 0.366` | `0.316 / 0.462` |
| `glacier_v2` | `0.357 / 0.501` | `1.000` | `0.411 / 0.555` | `0.405 / 0.560` | `0.278 / 0.434` | `0.171 / 0.281` | `0.261 / 0.411` |
| `flare_v1` | `0.596 / 0.673` | `0.411 / 0.555` | `1.000` | **`0.905 / 0.936`** | `0.453 / 0.598` | `0.186 / 0.302` | `0.382 / 0.527` |
| `flare_v2` | `0.590 / 0.680` | `0.405 / 0.560` | **`0.905 / 0.936`** | `1.000` | `0.456 / 0.602` | `0.181 / 0.287` | `0.380 / 0.519` |
| `w13c1_h12` | `0.316 / 0.462` | `0.261 / 0.411` | `0.382 / 0.527` | `0.380 / 0.519` | `0.783 / 0.790` | `0.789 / 0.792` | `1.000` |

`W13-C1` (`H1+H2` and especially `H1-BCE`) is the most orthogonal neural channel to all 4 existing channels (and drops further on `dev_pubchem_only`: `0.226` vs `GLACIER v2`, `0.253` vs `ranker_ens4`, `0.323` vs `FLARE v2`), whereas `FLARE v1` and `FLARE v2` are `r = 0.905–0.936` correlated.

---

## 3. M7 — `W13-C1` Per-Seed Compute Cost Audit (`T28` & `T32` Pricing)

Script: `run_m7_cu_audit.py` · Record: `m7_w13c1_cu_audit.json`

Segment-cap cost estimates audited from `build/w13c1_subformula_v2/last.record.json`, `INSTALLED.json` (`6` Colab `L4` segments, `7,234` steps, `epoch 26`), `pipeline/results/track3_w13c_subformula_ranker/colab_train_w13c1.py`, and `pipeline/colab_client.py` (`APPROX_CU_PER_HR["L4"] = 2.73`, `"A100"] = 12.0` CU/hr).
- **Audited `W13-C1` v2 run:** `6` Colab `L4` segments (`B=64 × grad_accum=8 = 512`, `grad_checkpointing=True`, `epoch_size=131,072`, `256` steps/epoch), reaching `7,234` steps / `epoch 26` (`stopped_early = true`, `1,205.7` steps/segment, `1.94 s/step`).
- **Estimated per-seed `L4` cost (`26` epochs / `7,234` steps):**
  - Train-only wall time (`6 × 2,340 s` cap): **`3.90 L4 hr` = `10.65 CU`**
  - **Nominal billed VM time** (`6 × 2,700 s`, incl. `6 min/seg` VM setup/upload/download): **`4.50 L4 hr` = `12.29 CU`** (`1.70 CU / 1k steps`, `0.473 CU / epoch`)
  - Conservative budget (`+15%` margin): **`5.17 L4 hr` = `14.13 CU`**
  - Reference `A100` estimate (`2.5×–3.5×` faster, `12.0 CU/hr`): `1.26–1.76 A100 hr` = `15.17–21.12 CU` (`L4` is `~1.1×–1.6×` cheaper in CU per seed).
- **Pricing for Wave 14 GPU tasks (on `L4`):**
  - **`T28` (`#75` multi-seed ensemble):** `2` new seeds (`3`-seed total) = **`24.57 CU` nominal (`28.26 CU` conservative)**; `3` new seeds (`4`-seed total) = **`36.86 CU` nominal (`42.38 CU` conservative)**.
  - **`T32` (`E12` v3 retrain):** `1` standard `28`-epoch seed = **`12.29 CU` (`14.13 CU` conservative)**; `1` extended `40`-epoch (`10,240`-step) seed = **`17.39 CU` nominal (`20.00 CU` conservative)**.

---

## 4. Proposed `pipeline/docs/graveyard.jsonl` Entries (for Integrator)

```json
{"id": "w14-t23-permuted-spectrum-bias-05dec", "date": "2026-12-05", "track": "track3", "idea": "#72 / T23: Subtract within-fold permuted-spectrum / null-spectrum candidate bias from W13-C1 and shipped neural channels", "verdict": "DROP", "evidence": "0-CU M5 diagnostic (m5_permuted_control.json, 0 CASMI reads): on enveda_0_4 (n=168, exact random E[MRR@25]=0.03786, 1/K=0.00992), 8-seed within-fold shuffled W13-C1 H1+H2 (75/25) = 0.02475+-0.00688 (-0.01311 vs exact random), H2 = 0.01997 (-0.01789), H1_bce = 0.04303 (+0.00517 < +0.02 gate). Under mass-matched within-fold null spectra on enveda_0_4, all 5 shipped channels are < +0.02 above exact random (FLARE v1 -0.01826, FLARE v2 -0.01600, ranker_ens4 -0.00299, W13-C1 H2 +0.00007, GLACIER v2 +0.01242, W13-C1 H1+H2 +0.01485).", "why_failed": "Shipped neural channels exhibit no material spectrum-independent candidate-prior bias toward true answers on enveda_0_4; subtracting a null score would only add noise.", "rule": "Do not implement permuted-spectrum or null-spectrum bias subtraction (#72/T23) on W13-C1 or the shipped 5-channel neural stack.", "ref": "pipeline/results/w14_t04_diag_channels_m4_m5_m6/README.md"}
{"id": "w14-t30-relative-spectrum-nak-05dec", "date": "2026-12-05", "track": "track3", "idea": "#77 / T30 Na/K branch: Score no-GLACIER alkali candidates via measured same-adduct structural-relative spectra (Tanimoto >= 0.60)", "verdict": "DROP", "evidence": "0-CU M4 coverage kill-test (m4_alkali_and_coverage.json, 0 CASMI reads, Morgan r=2 2048-bit vs combined.parquet strictly excluding 15,330 banned keys): only 12.92% of the 3,800 shortlisted candidates across the 38 no-GLACIER Na/K molecules have >= 1 unbanned non-self same-adduct relative at Tanimoto >= 0.60 (13.18% all-unbanned, median max T = 0.3939), far below the 50% kill gate (dev04 np_cho shortlists = 35.32%, median max T = 0.5192).", "why_failed": "Measured [M+Na]+ (19,313 unbanned IK14s) and [M+K]+ (1,518 IK14s) reference libraries are too sparse to cover PubChem alkali isomer shortlists (~87% of candidates remain unscored).", "rule": "Drop the #77/T30 Na/K measured-relative branch; route no-GLACIER alkali molecules to W13-C1 (#73/T11, GO at 0.17673 vs ICEBERG 0.10519).", "ref": "pipeline/results/w14_t04_diag_channels_m4_m5_m6/README.md"}
```
