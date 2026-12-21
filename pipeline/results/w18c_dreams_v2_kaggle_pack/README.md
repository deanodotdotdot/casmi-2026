# Wave 18C Workstream B — DreaMS-Ana v2 Production 694k Kaggle Pack & Live 16-Molecule GPU Verification

- **Branch:** `w18c-dreams-v2-kaggle-pack` (anchored on `main` `49a8eb51`)
- **Status:** `READY_FOR_KAGGLE` (local build + verification complete; zero Kaggle uploads or submissions executed; zero CASMI / `sealed_1_3` / `final_slice_t1.txt` / NIST files read or bundled)
- **Records:**
  - `records/local_prep_record.json` — Pool A+B assembly, clean `weights_only=True` DreaMS checkpoint strip, `offline_scales` cross-check, 16-molecule smoke input prep
  - `records/pool_c_embed_record.json` — Colab NVIDIA L4 Pool C embedding (`419,221` pos DreaMS + `419,221` neg MS2DeepScore 2 v4), FP16/BF16/FP32 parity, single-file 694k `.npz` build & load benchmark
  - `records/kaggle_index_parity_20mol.json` — 20-molecule 100%-live A+B+C retrieval & end-to-end parity, purity (`P3 blind`, `P3 stereo`), batch-independence, and `kaggle_upload.py` bundle manifest audit
  - `records/gpu_stage_smoke_16mol.json` — Unmocked 16-molecule multi-scan (`135` scans) 4-arm live GPU `stage.py` smoke on Colab NVIDIA L4

## 1. Resolution of Claude Opus 5.5 High Round-2 Review Notes (`rev-exp6-r2b`)

1. **Opus Note #1 (`offline_scales` in `config.json` vs `.npz` `meta_json`):**
   - Embedded the exact measured `component_stds`, `pos_pair_std`, `neg_pair_std`, and `final_std` directly inside `dreams_ana_v2_index_694k.npz` (`meta_json`), verified against `v2_candidate_pots.npz` to `max_abs_diff = 4.70e-7`.
   - Updated `pipeline/dreams_ana/prod_scorer.py` (`validate_index_scales`, `score_molecules_with_index`, `apply_mode_dreams_ana`) so `index.meta` is authoritative, missing keys cleanly fall back to `config.json` `offline_scales`, corrupt values in `index.meta` still fail closed, and telemetry logs `scales_source` (`"index_meta"` vs `"config_fallback"`).
   - Hardened `ReferenceIndex.load` for `bytes` `meta_json[0]` and added query batching (`q_batch=1024` CUDA / `2048` CPU) inside `ReferenceIndex.topk_search` to bound peak VRAM to `<= 256 MB` on large test sets.
2. **Opus Note #2 (Single-file 694k production `.npz` with ZERO SVD loss):**
   - Built `dreams_ana_v2_index_694k.npz` combining full-dimension `int8` embeddings (zero SVD compression) for Pool A (`real_pos` `321,517 × 1024`, `real_neg` `75,657 × 500`), Pool B (`pool_b_pos` `8,652 × 1024`, `pool_b_neg` `173 × 500`), and Pool C (`coc_pos` `419,221 × 1024`, `coc_neg` `419,221 × 500`) — `749,390` positive + `495,051` negative spectra across `684,208` indexed keys (`694,185` full Pool A+B+C NIST-free structures).
   - Uses mixed ZIP storage (`ZIP_STORED` for `*__emb`, `ZIP_DEFLATED` for metadata, `allow_pickle=False`): **`1,013.53 MB`**, loads in **`1.68 s`** on Colab NVMe (`4.88–8.46 s` local).
3. **Kaggle Bundling & Staging (`pipeline/deploy/kaggle_upload.py` & `pipeline/deploy/notebook.py`):**
   - Added stdlib-only `dreams_ana_bundle_files(pcfg)` in `pipeline/deploy/kaggle_upload.py` (zero new CLI flags; preserves `<= 35` CLI flag cap, `DATASETS`, and stdlib-only import invariant). It automatically bundles `dreams_ana_v2_config.json`, `dreams_ana_v2_index_694k.npz`, `embedding_model.ckpt`, `ms2deepscore_v4.pt`, and `ms2ds_v4_settings.json` whenever `dreams_ana_config` is set in the active profile, refusing missing files, directories, and NIST/CASMI filenames.
   - Updated `stage_dreams_ana_assets` in `pipeline/deploy/notebook.py` to fail fast (`SystemExit`) if any referenced asset is missing or ambiguous under `/kaggle/input`.
4. **Opus Note #4 + Exp 4 Live GPU Smoke:**
   - Ran an unmocked 16-molecule multi-scan (`12` Enveda + `4` TIMS Bench, `135` `up_to_16` scans) 4-arm live GPU `stage.py` smoke on Colab NVIDIA L4 comparing `0.494`, `0.494 + Exp 4 LSE`, `+ Exp 6 DreaMS-Ana v2 (w=0.20)`, and `+ Exp 8 IDF-ModCos-Ana (w=0.40, armC_sqrt_mz)`.

## 2. Production Kaggle Pack Manifest (`build/w18c_dreams_v2_kaggle_pack/`)

All 5 files live in `build/w18c_dreams_v2_kaggle_pack/` (**`1,778.9 MB`** total; `0` NIST files; `0` CASMI files; all PyTorch checkpoints load natively with `torch.load(..., weights_only=True)` and zero `safe_globals`):

| File | Bytes | Size (MB) | SHA-256 | Notes |
|---|---:|---:|---|---|
| `dreams_ana_v2_index_694k.npz` | `1,062,767,205` | `1,013.534` | `75642ecbfb9ea23322dedafd17dabef759db0bbf7b7c364880599bb4c9e334a7` | Full-dim `int8` (zero SVD), `allow_pickle=False`, embedded `offline_scales`, loads in `1.68 s` (NVMe) |
| `dreams_ana_v2_config.json` | `775` | `0.001` | `33282375ae7866579ec279a4741a6dd6a393cb415e5330fc1812464ca09c827c` | Self-contained relative filenames + validated `offline_scales` |
| `embedding_model.ckpt` | `386,418,181` | `368.517` | `de8c1e2acca5482dd4aafc3bcb8d30a6e7470609d490ebedfb67741187ddf9db` | Stripped FP32 inference-only weights (`67` keys) from HF `embedding_model.ckpt` (`630ba2e5…`); `0.0` max abs diff vs raw 1.24 GB ckpt on 8 Enveda spectra; `weights_only=True` native |
| `ms2deepscore_v4.pt` | `416,126,840` | `396.849` | `d62426d95a0d167f638643a90ea09ccb6d7f4340be7588bc8e65a052f46cd6f0` | MS2DeepScore 2 v4 (`weights_only=True` native) |
| `ms2ds_v4_settings.json` | `2,836` | `0.003` | `f760fad9f72dcb75ae35fad2797ab2a4b3c556cbcb0dcfc1d157799b13082d65` | MS2DeepScore 2 v4 feature settings |

**Precision & quantization checks on NVIDIA L4 (`records/pool_c_embed_record.json`):**
- DreaMS FP32 vs **FP16 (Kaggle T4 target)**: `all_finite = True`, `mean_cos = 0.9999996`, `min_cos = 0.9999994`
- DreaMS FP32 vs BF16: `all_finite = True`, `mean_cos = 0.9999763`, `min_cos = 0.9999566`
- DreaMS vs Exp 1 reference embedding space: `mean_cos = 1.0000012`, `min_cos = 0.9999740`
- Pool C `int8` cosine RMSE: pos `0.000345`, neg `0.000220`

## 3. 20-Molecule 100%-Live A+B+C Parity & Purity Audit (`records/kaggle_index_parity_20mol.json`)

Verified single-file `dreams_ana_v2_index_694k.npz` with `precomputed_topk=None` across ALL 6 pools (A+B+C) against Exp 6 `v2_candidate_pots.npz` on 20 `dev04` molecules (14 Enveda + 6 TIMS Bench, spanning pos-only, neg-only, and dual-polarity; `1,929` covered / `1,987` shortlist rows):

| Check | Result | Gate | Status |
|---|---:|---:|---|
| 100%-live A+B+C retrieval (`precomputed_topk=None`) Pearson `r` | **`0.9999940`** | `>= 0.9995` | **PASS** |
| 100%-live A+B+C retrieval Spearman `rho` / MAE | `0.9999920` / `0.0015852` | — | **PASS** |
| 100%-live A+B+C coverage exact match | **`True` (`1,929 / 1,929`)** | `True` | **PASS** |
| 100%-live end-to-end (raw `up_to_16` -> models -> 694k index) Pearson `r` | **`0.9999849`** | `>= 0.9995` | **PASS** |
| 100%-live end-to-end Spearman `rho` / MAE / coverage | `0.9999708` / `0.0028174` / `True` | — | **PASS** |
| `P3 blind` (zeroed peaks) max abs score | **`0.0`** | `== 0.0` | **PASS** |
| `P3 stereo` (stereo-flipped SMILES) max abs diff | **`0.0`** | `== 0.0` | **PASS** |
| Batch independence (`1-mol` vs `20-mol` post-retrieval) | **`0.0` (`3.81e-7` live SGEMM)** | `== 0.0` | **PASS** |
| Embedded `meta_json` scales validated without config fallback | **`True`** | `True` | **PASS** |
| `kaggle_upload.dreams_ana_bundle_files` audit | **`5` files (`1,778.9 MB`), `0` NIST/CASMI** | exact | **PASS** |

## 4. Unmocked 16-Molecule Live GPU `stage.py` Smoke on Colab NVIDIA L4 (`records/gpu_stage_smoke_16mol.json`)

Cohort: 16 `dev04` multi-scan molecules (`12` Enveda + `4` TIMS Bench, `135` `up_to_16` scans = `8.44` scans/mol, `1,845` candidates; `0` CASMI / `0` `sealed_1_3`; `_fast_chem_native.so` inactive on Colab glibc).

| Arm | Profile + Overrides | Wall (s) | s/mol (16-mol incl. startup) | Peak RSS (GB) | Peak VRAM (GB) | Fallbacks | `dreams_ana` Covered / `stdR` / Time | MRR@25 (16 / Env 12 / TIMS 4) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Arm 1 (`0.494`) | `w15_0492_anacross` | `338.71` | `21.17` | `9.11` | `7.03` | `0` | — | `0.8021 / 0.7361 / 1.0000` |
| Arm 2 (`+LSE`) | `w18_c2a_full16_lse` | `291.69` | `18.23` | `9.08` | `7.03` | `0` | — | `0.8021 / 0.7361 / 1.0000` |
| **Arm 3 (`+LSE+DreaMSv2`)** | `w18_c2a_full16_lse` + `dreams_ana_weight=0.20` | **`305.28`** | **`19.08`** | **`10.02`** | **`7.03`** | **`0`** | **`16/16 (1,553 rows), index_meta, stdR=1.0 (err 4.44e-16), 0 rev, 21.64 s`** | **`0.8021 / 0.7361 / 1.0000`** |
| Arm 4 (`+LSE+DreaMSv2+IDF`) | Arm 3 + `idf_modcos_weight=0.40, armC_sqrt_mz` | `346.47` | `21.65` | `11.95` | `7.03` | `0` | `16/16 (1,553 rows), index_meta, stdR=1.0 (err 2.22e-16), 0 rev, 21.22 s` (`idf`: `38.13 s`, `stdR=1.0`) | `0.8021 / 0.7361 / 1.0000` |

### 400-Molecule Kaggle `2× T4` Runtime & Memory Projection
- Naive `16-mol -> 400-mol` scaling (`19.08 s/mol * 400 * 1.5 = 3.18 hr`) double-counts one-time `stage.py` startup/index loading (`~50–65 s` per run) and omits Kaggle's dual-T4 parallel execution and `_fast_chem_native.so`.
- Anchored directly to the real measured Kaggle `2× T4` 400-molecule runtime of `0.494` / `w18_c2a_full16_lse` (`~1.75–1.90 hr`, see `pipeline/deploy/SUBMISSIONS.md`):
  - **`DreaMS-Ana v2` measured cost on L4:** `21.64 s` total for 16 multi-scan molecules (`~4.4 s` one-time index+checkpoint load + `17.25 s` scoring = `1.08 s/mol` marginal; net wall delta `arm3 - arm2 = +13.59 s` = `+0.85 s/mol`).
  - **400-mol Kaggle `2× T4` `DreaMS-Ana v2` increment:** `+7.2 min` (`1×`) to **`+10.9 min`** (conservative `1.5×` L4->T4) -> **projected full Arm 3 Kaggle `2× T4` runtime `~1.9–2.1 hr` (`<= 2.5 hr` target, `<< 12 hr` cap)**.
  - **400-mol Kaggle `2× T4` Arm 4 (`+ IDF-ModCos-Ana`) increment:** `idf_modcos_ana` `38.13 s` (`~18.3 s` load + `1.24 s/mol` marginal -> `+8.6 min` at `1×` / `+12.7 min` at `1.5×`) -> **projected full Arm 4 runtime `~2.1–2.3 hr` (`<= 2.5 hr` target)**.
  - **Memory headroom:** Peak RSS `10.02 GB` (Arm 3) / `11.95 GB` (Arm 4) — well below Kaggle's `30 GB` host RAM; peak VRAM `7.03 GB` (`+0.00 GB` over baseline) — well below Kaggle T4's `15 GB` VRAM.

## 5. Colab L4 Compute Accounting (`build/w18c_dreams_v2_kaggle_pack/colab_cu_ledger.jsonl`)

A peer agent held 1 active L4 session (`2.73 CU/hr`) concurrently throughout these runs, so account-balance deltas include the peer session. Own L4 compute (`elapsed_s / 3600 * 2.73`):
1. Attempt 1 (`allocated_gpu=null`, transient L4 503): `0.00 CU` own (`0.23 CU` peer delta).
2. Attempt 2 (`L4`, `1843.2 s`, Zenodo throttle + sort bug fixed): `1.40 CU` own (`2.59 CU` account delta).
3. Attempt 3 (`L4`, `1439.1 s`, Phase 1 694k index built & downloaded; stopped on `deep_reach` mini-index gap): `1.09 CU` own (`1.70 CU` account delta).
4. Attempt 4 (`L4`, `2122.3 s`, Phase 2 4-arm 16-mol smoke completed & downloaded): `1.61 CU` own (`3.11 CU` account delta).
- **Totals:** Successful Phase 1 + Phase 2 own compute = **`2.70 CU`**; cumulative across all attempts including retries & optional Arm 4 = **`4.10 CU`** (Arms 1–3 finished at `3.84 CU <= 4.00 CU`; optional Arm 4 added `0.26 CU`). Session `w18c-dreams-v2-pack` verified stopped via `colab sessions` and `colab usage`.

## 6. Proposed Integrator Notes (for Merge to `main`)

Before removing this worktree, install the 5 verified production files read-only into main's `build/dreams_ana_v2/` (or `build/w18c_dreams_v2_kaggle_pack/`) matching the exact SHA-256 hashes in Section 2, then run `kaggle_upload.py` with a profile setting `dreams_ana_config` to `$INPUTS/dreams_ana_v2/dreams_ana_v2_config.json` (and `dreams_ana_weight=0.20`). No edits were made to `pipeline/isomer_rank/stage.py` (`pipeline/config.py` remains `991 < 1000` lines).

- **Integrator merge note (Opus 5.5 high pre-merge audit `PASS`):** All 5 production files were installed read-only (`-r--r--r--`) in `main/build/w18c_dreams_v2_kaggle_pack/` with exact SHA-256 parity. Note that `records/pool_c_embed_record.json` records the Colab-stripped copy of `embedding_model.ckpt` (`2689587d…`, `386,417,757 B`), whereas the shipped locally stripped file is `de8c1e2a…` (`386,418,181 B`); both come from identical raw checkpoint `630ba2e5…` through the same stripping routine (424-byte archive-save difference) and achieved `r = 0.9999849` end-to-end 20-molecule parity with the shipped file.
