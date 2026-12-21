# Wave 14-3 T25: Synthetic `240k` `ICEBERG 2.1 timsTOF` Alkali & Dehydration Pack (`VERDICT: KEEP`)

- **Branch:** `exp-w14-t25-iceberg-alkali-pack`
- **Track:** `track3`
- **Verdict:** **`KEEP`** — Phase 1 `0-CU` kill-gate **PASSED** and Phase 2 Colab `1× L4` generation completed **all `40 / 40` shards (`240,000` spectra across `80,000` leak-free COCONUT 2.0 molecules)** with `0` empty spectra, `0` NaN/non-finite values, `0` dual-key (`IK14` + `competition_key`) leaks, exact `SPECTRA_SCHEMA` parity (`already_styled=true`), and clean VM release.
- **Compute:** **`~4.13 CU`** own `1× L4` spend (`55.7 s` aborted setup + `2,652.4 s` Segment 1 + `2,791.1 s` Segment 2 = `5,499.2 s` at `2.73 CU/hr` = `4.17 CU`; `cumulative_cu_ledger = 4.58 CU` with `1.10×` billing margin, strictly `<= 5.5 CU` hard cap; note shared-account balance deltas `9.04 CU` / `10.05 CU` included concurrent swarm `A100` + `L4` VMs on the same Colab account). Final `colab usage` verified `1,207.75 CU`, `Active assignments: 2` (our L4 released).
- **Privacy & Anti-Leakage:** `0` CASMI files read, `0` `external_check` rows, `0` `sealed_1_3` reads, **`0` dual-key (`IK14` + RDKit `IK14` + `competition_key`) overlaps** against all `15,330` `collect_banned_keys()` (`579` `final_slice_t1.txt`, `5,806` `exclude_keys.txt`, `683` `exclude_alias_keys.txt`, `12,007` `dev04_truth_keys`).

---

## 1. Phase 2 Production Artifacts (Ready for Read-Only `main/build/w14_t25_iceberg_alkali_pack/` Install on Merge)

Verified locally via [`phase2_verify_report.json`](phase2_verify_report.json) and [`preselect_manifest.json`](preselect_manifest.json):

| Artifact | Worktree Path | Rows / Items | Bytes | MiB | SHA-256 | Notes |
|---|---|---:|---:|---:|---|---|
| **Alkali & Dehydration Sim Spectra** | `build/w14_t25_iceberg_alkali_pack/alkali_dehyd_sim_spectra.parquet` | `240,000` (`80k` each `[M+Na]+`, `[M+K]+`, `[M-H2O+H]+`) | `116,517,164` | `111.12` | `c3504620253eb0896b2b88f17bb9f7ef73a7e66aa4a16bda3450108eb503af63` | Exact `SPECTRA_SCHEMA`; `already_styled="true"`, `styling_template_bank="legacy_pg01_real_mix"`, `source_kind="iceberg21_timstof_alkali_pg01"`, `pg02_adduct_dropout_json` in Arrow metadata; `0` empty, `0` NaN, `0` leaks; median `34.0` peaks (mean `43.75`) |
| **Sidecar Molecules Table** | `build/w14_t25_iceberg_alkali_pack/alkali_dehyd_sim_molecules.parquet` | `80,000` unique `IK14`s | `4,542,489` | `4.33` | `9232e06aba59e0eeb68810e104c60d1aef5f301ab0ce3812d435279b5f9cc1b3` | Columns: `mol_idx, ik14, smiles, formula_key, formula_str, exact_mass, competition_key, has_stereo_tokens`; `strip_stereo=False`; `0` `ik14` / `0` `competition_key` overlaps |
| **PG-01 Template Bank (optional)** | `build/w14_t25_iceberg_alkali_pack/pg01_real_mix_templates.npz` | `8,000` real templates | `1,198,896` | `1.14` | `74916b72c7c608057ba1d515b02b03b0b1973840d12040834ca34a8850e62fab` | Pickle-free `.npz` from `w13_unified_timstof_pack/real_spectra.parquet` (`54.35%` `e180` timsTOF, SHA-256 `f05252b30aad29351754763f387856101d139c1402e4e8d72c6861b804117fd3`) |

### `T32` (`W13-C1 v3`) Downstream Integration Contract
- Load `alkali_dehyd_sim_spectra.parquet` via `--extra-sim-parquet` (verified against sibling `alkali_dehyd_sim_molecules.parquet`).
- Pass **`--extra-sim-already-styled`** (confirmed by Arrow metadata `already_styled="true"`) so `T32` never double-styles these rows.
- Pass **`--extra-sim-adduct-dropout`** (`[M+Na]+: 0.46, [M+K]+: 0.54, [M-H2O+H]+: 0.20`), verified during generation (`phase2_generate_report.json`, `n=200` / adduct):
  - `[M+Na]+`: unassigned TIC `0.36% -> 45.22%` (Phase 1 pilot) / `0.29% -> 56.09%` (`[M+K]+`) / `5.00% -> 22.87%` (`[M-H2O+H]+`).

---

## 2. Phase 1 Kill-Gate: Real `dev04` Folds `0–4` Close-Isomer Picking Accuracy (`0 CU`)

Evaluated strictly on `dev04` folds `0–4` (`external_check` excluded, `0` CASMI reads, `0` `sealed_1_3` reads; [`dev04_killgate_global_real_mix_report.json`](dev04_killgate_global_real_mix_report.json)) across **`928` molecule–adduct pairs** (`1,776` unique `(smiles, adduct)` simulations, `0` empty, `0` NaN) using the exact **`global_real_mix`** template bank (`pg01_real_mix_templates.npz`) used to generate the `240,000`-row pack:

| Adduct | `n` Pairs | Median Rival Tanimoto | Raw `ICEBERG` Hybrid (95% CI) | Raw `ICEBERG` Entropy (95% CI) | Styled (`global_real_mix`) Hybrid (95% CI) | Close Isomers (`Tan >= 0.45`, Styled Hybrid) | Kill-Gate (`>= 55.0%`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`[M+Na]+`** | **667** | `0.7143` | **59.60%** `[55.8%, 63.3%]` (`346W/218L/103T`) | **61.54%** `[57.8%, 65.2%]` (`359W/205L/103T`) | **58.25%** `[54.5%, 61.9%]` (`296W/186L/185T`) | **57.73%** (`n=582`) | **PASS** |
| `[M+K]+` | 152 | `0.6743` | 54.93% `[47.0%, 62.6%]` (`65W/50L/37T`) | **57.57%** `[49.6%, 65.1%]` (`69W/46L/37T`) | 52.96% `[45.1%, 60.7%]` (`55W/46L/51T`) | 52.63% (`n=133`) | CI spans 50% |
| `[M-H2O+H]+` | 109 | `0.6883` | 54.13% `[44.8%, 63.2%]` (`48W/39L/22T`) | 54.13% (`55.96%` cosine) | 50.46% `[41.2%, 59.7%]` (`41W/40L/28T`) | 50.00% (`n=93`) | CI spans 50% |

### `[M+Na]+` Breakdown by `dev04` Dataset (`global_real_mix` aligned)

| Dataset (`dev04` Folds `0–4`) | `n` | Raw Hybrid Acc | Styled (`global_real_mix`) Hybrid Acc |
|---|---:|---:|---:|
| **Enveda natural products** | 31 | **64.52%** (`19W/10L/2T`) | **67.74%** (`18W/7L/6T`) |
| **TIMS Bench plant standards** | 9 | **61.11%** (`4W/2L/3T`) | 27.78% (`0W/4L/5T`) |
| **Public natural products** | 269 | **58.74%** (`146W/99L/24T`) | **54.28%** (`117W/94L/58T`) |
| **GNPS timsTOF stress** | 358 | **59.78%** (`177W/107L/74T`) | **61.17%** (`161W/81L/116T`) |

---

## 3. Phase 2 Execution Summary (`2` Bounded `1× L4` Segments)

- **Segment 1 (`w14-t25-alkali-pack-s1`):** Completed shards `0..19` (`40,000` molecules = `120,000` rows, `16.47 mol/s` = `49.41 spec/s`, `0` empty, `0` NaN, `2,652.4 s` = `2.01 CU` own L4 spend), paused cleanly on `--max-wall-seconds`, downloaded `shards_out_s1.tar.gz` (`54.8 MB`), stopped VM.
- **Segment 2 (`w14-t25-alkali-pack-r2-s1`):** Uploaded `20` completed shards (`54.8 MB`), resumed cleanly at shard `20/40`, completed shards `20..39` (`40,000` molecules = `120,000` rows, `2,791.1 s` = `2.12 CU` own L4 spend), assembled & downloaded `alkali_dehyd_sim_spectra.parquet` (`111.12 MiB`, SHA-256 `c3504620253eb0896b2b88f17bb9f7ef73a7e66aa4a16bda3450108eb503af63`), stopped VM cleanly.
- **Audit Records:** [`colab_launch_report.json`](colab_launch_report.json), [`phase2_generate_report.json`](phase2_generate_report.json), [`phase2_verify_report.json`](phase2_verify_report.json), [`cu_ledger.jsonl`](cu_ledger.jsonl), [`preselect_manifest.json`](preselect_manifest.json), [`coconut_pilot_1000_report.json`](coconut_pilot_1000_report.json), [`dryrun_50_report.json`](dryrun_50_report.json), [`dev04_killgate_global_real_mix_report.json`](dev04_killgate_global_real_mix_report.json).
