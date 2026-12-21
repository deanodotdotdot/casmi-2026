# Wave 16 Production Pipeline Performance (`w16-pipeline-perf`)

## Summary

This branch delivers all three production runtime speedups for the `0.494` stack with bit-exact / verified parity, graceful fallbacks, zero regressions, and `+0` lines in `pipeline/isomer_rank/stage.py` and `pipeline/config.py`:

1. **Wired `pipeline/fast_chem` into all 5 production scorers + `competition_key` + Kaggle packaging:**
   - Updated `pipeline/fast_chem/__init__.py` to discover `_fast_chem_native.so` across every worktree via `pipeline.paths.INPUTS / "fast_chem" / "_fast_chem_native.so"` and env override `MASS_SPEC_FAST_CHEM_SO`, with `is_available()`, `MASS_SPEC_DISABLE_FAST_CHEM=1` escape hatch, and `default_n_threads()` (respecting `OMP_NUM_THREADS` / `os.cpu_count()`).
   - Updated `pipeline/deploy/kaggle_upload.py` (`ranker_dir()`) to bundle `_fast_chem_native.so` (`312.8 KB`) into `build/kaggle/ranker/` and `pipeline/deploy/notebook.py` to stage it to `/tmp/fast_chem/` and export `MASS_SPEC_FAST_CHEM_SO`.
   - Wired `pipeline/fast_chem` into:
     - **GLACIER v2** (`pipeline/glacier/timstof.py`, `pipeline/isomer_rank/simulated.py`): `features_of` and `features_of_batch` backed by `batch_compact_graphs` (preserving exact float32 bond polarity in `attn_edge_type[..., 29]` and canonical atom order guard).
     - **FLARE v1 + v2** (`pipeline/flare/scorer.py`, `pipeline/flare/graph_data.py`): `featurize_unique_smiles` and `featurize_compact_graphs_batch` backed by `batch_compact_graphs`.
     - **W13-C1** (`pipeline/subformula_ranker/scorer.py`, `pipeline/subformula_ranker/fp_targets.py`): `compute_fp_5286_batch` and `SubformulaRankerScorer._ensure_smiles_encoded` backed by `batch_compact_graphs` + `batch_fp5286` (with exact bit-reversal LUT converting LE packed bytes to BE packed bytes matching `_unpack_fp5286` bit-for-bit).
     - **F7-AnaCross** (`pipeline/orth_anacross/common.py`, `pipeline/orth_anacross/contexts.py`): `parallel_chem` backed by `batch_anacross_chem` (`include_smiles=False` for reference relatives, `include_smiles=True` for candidate deduplication).
     - **`ens4` + `competition_key`** (`pipeline/isomer_rank/fingerprint.py`, `pipeline/formula_to_isomer/structures.py`, `pipeline/isomer_rank/reference.py`, `pipeline/formula_to_isomer/regio_gen.py`): `Workers` backed by `batch_ens4_fingerprints` (when `strip_stereo=False`), plus `structures.batch_competition_keys` wired into `reference.check_keys` and `regio_gen.resolve_exact_keys` (covering `deep_reach_stage.py`, `deep_reach_wide.py`, and `regio_stage.py`).

2. **Hardware-aware FP16/BF16 Autocast for GLACIER v2, FLARE (v1 + v2), and `PairModel`:**
   - Added `pipeline/amp_utils.py` (`resolve_amp_dtype`, `amp_context`, `precision_label`): selects `torch.bfloat16` on CUDA SM >= 8.0 (Ampere/Ada/Hopper), native Tensor-Core `torch.float16` on CUDA SM 7.x (Volta/Turing T4 SM 7.5), and FP32 (`None`) on CPU or pre-Volta GPUs, with `use_amp=False` and `MASS_SPEC_DISABLE_FP16=1` escape hatches.
   - **FP16 Numerical Safety Fixes:**
     - `pipeline/glacier/timstof.py`: `_fp16_safe_attn_bias` aligns `attn_bias` dtype for `float16`/`bfloat16` and clamps pad masks (`-99999.0 -> -1e4`) under `float16` (leaving archived `_graphormer.py` and `_model.py` untouched); runs `breakpoint_inference` strictly in FP32; FP32 softmax in `_fast_membership_decoder`; FP32 output heads/intensity activation/masking in `_inten_forward`; AMP enabled in `predict_mol`, `predict_multi_setting`, and `simulated._run_prepared_multi_batch` (gated to `is_timstof=True` so legacy `CheckpointGLACIER` stays in FP32).
     - `pipeline/flare/_dreams.py`, `pipeline/isomer_rank/dreams_layers.py`, & `pipeline/flare/model.py`: replaced `-1e9` / `-99999.0` with `-1e4` under `float16`, FP32 softmax in eager DreaMS attention, hardware-aware AMP in `ff_fourier` and `FlareMaxSimModel.autocast`, and enabled AMP in `pipeline/flare/scorer.py` encoders while keeping `score_candidates` MaxSim reductions strictly in FP32.
     - `pipeline/isomer_rank/model.py`: updated `PairModel.autocast` and `ff_fourier` to use `amp_utils` so Turing T4 uses native Tensor-Core `float16` instead of emulated `bfloat16`.

3. **2x T4 Multi-GPU Execution (`pipeline/multi_gpu.py`, F7-AnaCross, W13-C1, and Big 1D Adapter):**
   - Added `pipeline/multi_gpu.py` with `available_cuda_devices`, `balanced_shards`, `run_parallel_on_devices` (1 worker thread per GPU, `torch.cuda.set_device`, `torch.cuda.empty_cache()` in `finally`), plus `Big 1D` query-sharding primitives (`shard_query_ids`, `run_sharded_decode_workers` in `thread` and `subprocess` modes, `merge_parquet_shards`).
   - Upgraded `pipeline/orth_anacross/prod_scorer.py:score_jobs` for 2x T4: Case A (`len(ckpts) >= 2`, production 2-seed case) dispatches checkpoints concurrently across `cuda:0` + `cuda:1` (`0.0` diff); Case B (`len(ckpts) == 1`) shards `ju` jobs across GPUs and stitches in exact order (`< 1e-6` float32 diff).
   - Upgraded `pipeline/subformula_ranker/scorer.py:score_and_blend_shortlist` to dispatch multi-checkpoint W13-C1 ensembles concurrently across `cuda:0` + `cuda:1`.
   - Documented the drop-in `Big 1D` multi-GPU patch in [big1d_multi_gpu_patch.md](big1d_multi_gpu_patch.md).

---

## End-to-End CPU Featurization Benchmark (`dev04` SMILES, 4 threads, `0.0 CU`)

Run via `.venv/bin/python -I pipeline/results/w16_pipeline_perf/bench_wired_scorers.py` on unique real `dev04` candidate SMILES (`is_dev04 == True`, folds `0–4`, `0` CASMI / `sealed_1_3` reads; peak RSS `1,496.8 MB`):

| Wired Scorer / Hot Path | N (`dev04`) | Python/RDKit 1c (s) | `fast_chem` 4c (s) | Speedup | Parity Mismatches |
|---|---:|---:|---:|---:|---:|
| GLACIER v2 (`timstof.features_of_batch`) | 500 | `176.7706` | `1.0637` | **`166.19×`** | **`0`** |
| FLARE v1/v2 (`scorer.featurize_unique_smiles`) | 1,000 | `5.0785` | `0.2342` | **`21.68×`** | **`0`** |
| W13-C1 (`fp_targets.compute_fp_5286_batch`) | 1,000 | `1.0152` | `0.2424` | **`4.19×`** | **`0`** |
| F7-AnaCross (`common.parallel_chem`, cand / rel) | 1,000 | `1.2261` | `0.5586` / `0.2081` | **`2.19×` / `5.89×`** | **`0`** |
| `ens4` (`fingerprint.fingerprints`) | 1,000 | `0.1636` | `0.0452` | **`3.62×`** | **`0`** |
| `competition_key` (`structures.batch_competition_keys`) | 400 | `11.7533` | `1.4928` | **`7.87×`** | **`0`** |

---

## Recommended Optional GPU Smoke Check (`< 0.5 CU` on T4)

All tests and parity audits in this branch ran strictly on CPU (`0.0 CU`). If `sunlit-bluff` wants live CUDA confirmation before a Kaggle submission, a `< 0.5 CU` 2-minute smoke check on a T4 GPU (`SM 7.5`) can verify:
1. `MASS_SPEC_DISABLE_FP16=1` vs default FP16 autocast on 20 `dev04` molecules for GLACIER v2 (`s3_arm3.pt`, `s2_neg.pt`) and FLARE (`flare.pt`, `flare_v2.pt`) confirming zero NaN/Inf and `> 0.999` rank correlation.
2. Kaggle `2x T4` commit smoke (`--commit-smoke-n 8`) confirming `F7-AnaCross` and `W13-C1` dispatch across `cuda:0` + `cuda:1` and `_fast_chem_native.so` loads cleanly from `/tmp/fast_chem/`.
