# W16: Fast Tier-1 Scoring (`ens4` + `W13-C1 h1_bce`) + C++20/OpenMP Exact-Formula Graph Mutator (`w16-perf-tier1-cpp`)

## Summary

This branch adds a dedicated C++20/OpenMP exact-formula molecular graph mutator (`pipeline/fast_chem/fast_mutator.hpp`), a fused single-parse Tier-1 featurizer and hardware `tzcnt` bit-scan H1 scorer (`pipeline/fast_chem/fast_tier1.hpp`, exported through `fast_chem_native.cpp` and `pipeline/fast_chem/__init__.py`), and a dual-mode CPU/CUDA Tier-1 scoring engine (`pipeline/tier1_fast/scorer.py`, `pipeline/tier1_fast/mutator.py`).

Two explicit scoring modes are provided:
- **Fast default mode (`bit_exact=False`)** — verified `max_abs_diff <= 1e-3` against FP32/FP64 CPU reference on all `5,000` real `dev04` molecules (`ens4 <= 2.66e-05`, `h1_bce <= 4.85e-06` on L4 FP16 with `199/200` Top-200 overlap; `h1_bce = 4.26e-14` on CPU `tzcnt`), reaching **111,757.9 mols/s** (`fast_fp16`) and **116,572.3 mols/s** (`fast_bf16`, `200/200` Top-200 overlap) combined on NVIDIA L4 (`10.37x`–`10.82x` vs eager CUDA) and **16,015,046.5 mols/s** C++ `tzcnt` H1 on 8 CPU cores.
- **Strict bit-exact mode (`bit_exact=True`)** — enforces `0.0` exact bit diff (`np.array_equal = True`) against production `contrastive.Ranker` (`ens4`) and production NumPy FP64 BLAS `SubformulaRankerScorer` (`h1_bce`) on both CPU and CUDA (unchunked FP64 BLAS H1, `struct_batch_size == 4096`, `allow_tf32=False`, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`).

All fingerprint and mutation outputs remain **100% bit-exact (`0` mismatches)** across `5,000` real `dev04` molecules and `5,886` mutated exact-formula products, with zero CASMI or `sealed_1_3` reads and zero edits outside owned paths.

## Native Library Receipt (Worktree-Local Build)

- Path: `build/fast_chem/_fast_chem_native.so` (to be installed read-only into main `build/fast_chem/` by the integrator on merge)
- Size: `428,896` bytes (`418.8 KB`)
- SHA-256: `e9555ff60d01e33bbfe9dc0486553b5aa8445038bcde483a7e8b791ffd6535ab`

## Parity Audit (5,000 Real `dev04` + 5,886 Mutated Structures)

| Check | Mode | Sample | Result |
| --- | --- | --- | --- |
| C++ mutator (all 9 unary moves) vs Python RDKit | Exact | 30 `dev04` seeds -> 5,886 products | `0` invalid SMILES, `0` formula mismatches, `0` set diff vs Python |
| Mixed ester/amide cap=1 (`CCNC(=O)CCOC(=O)CC`) | Exact | Native vs disabled-native vs failed-`dlopen` | `100%` identical (`CCNC(=O)CCC(=O)OCC`, `flip_ester` before `flip_amide`) |
| Thread-count determinism (`n_threads=1` vs `4` vs `8`) | Exact | 5,886 mutated + 5,000 `dev04` | `100%` identical SMILES, `ens4` CSR, `fp5286` packed, `competition_key` |
| Fused `batch_tier1_featurize` `ens4` & `fp5286` | Exact | 5,000 real `dev04` SMILES | `0 / 5,000` mismatches (`ens4`), `0 / 5,000` mismatches (`fp5286`) |
| CPU `Tier1FastScorer` `ens4` & `h1_bce` vs reference | `bit_exact=True` | 5,000 real `dev04` (+ 8,193 boundary test) | `ens4 max_abs_diff = 0.0`, `h1_bce max_abs_diff = 0.0` (`array_equal = True`) |
| CPU `Tier1FastScorer` `h1_bce` (`tzcnt`) vs FP64 BLAS | `bit_exact=False` (default) | 5,000 real `dev04` SMILES | `max_abs_diff = 4.26e-14` |
| L4 CUDA `Tier1FastScorer` vs eager CUDA `ens4` & prod FP64 BLAS `h1` | `bit_exact=True` (`fp32`, deterministic) | 5,000 real `dev04` SMILES | `ens4 = 0.0` (`array_equal = True`), `h1_bce = 0.0` (`array_equal = True`, `0.0` vs CPU), Top-200 `200/200` |
| L4 CUDA `Tier1FastScorer` vs CPU FP32/FP64 reference | `bit_exact=False, cuda_precision="fp16"` (default) | 5,000 real `dev04` SMILES | `ens4 = 2.66e-05`, `h1_bce = 4.85e-06` (`<= 1e-3` PASS, Top-200 overlap `199/200`) |
| L4 CUDA `Tier1FastScorer` vs CPU FP32/FP64 reference | `bit_exact=False, cuda_precision="tf32"` | 5,000 real `dev04` SMILES | `ens4 = 2.32e-05`, `h1_bce = 4.85e-06` (`<= 1e-3` PASS, Top-200 overlap `199/200`) |
| L4 CUDA `Tier1FastScorer` vs CPU FP32/FP64 reference | `bit_exact=False, cuda_precision="bf16"` | 5,000 real `dev04` SMILES | `ens4 = 1.80e-04`, `h1_bce = 4.85e-06` (`<= 1e-3` PASS, Top-200 overlap `200/200`) |
| L4 CUDA `Tier1FastScorer` vs CPU FP32/FP64 reference | `bit_exact=False, cuda_precision="fp32"` | 5,000 real `dev04` SMILES | `ens4 = 1.82e-06`, `h1_bce = 4.85e-06` (`<= 1e-3` PASS, Top-200 overlap `200/200`) |

## Throughput & Speedup Benchmarks

### Local CPU (`benchmark_tier1_cpp.json`)

Every row matches `benchmark_tier1_cpp.json` verbatim and notes its scoring mode and measured `max_abs_diff`.

| Workload | Mode & Max Diff | Baseline (Python / Eager) | 4 threads | 8 threads | Speedup (8t) |
| --- | --- | --- | --- | --- | --- |
| Exact-formula mutation (30 seeds -> 5,886 products) | Exact (`0` diff) | 3,645.7 mols/s | 18,761.8 mols/s | **37,809.7 mols/s** | **10.37x** |
| Fused mutate + featurize (5,886 products) | Exact (`0` diff) | 759.5 mols/s | 3,903.2 mols/s | **7,063.9 mols/s** | **9.30x** |
| Fused Tier-1 featurize (`ens4` + `fp5286`, 5,000 `dev04`) | Exact (`0` diff) | 1,131.2 mols/s | 6,086.3 mols/s | **11,784.4 mols/s** | **10.42x** |
| `W13-C1 h1_bce` C++ `tzcnt` bit-scan (100k cands) | `bit_exact=False` (`4.26e-14`) | 7,316.4 mols/s (unchunked FP64 BLAS) | 8,206,083.6 mols/s | **16,015,046.5 mols/s** | **2,188.9x vs BLAS** |
| Combined CPU `ens4 + h1_bce + union_75_25` (10k cands) | `bit_exact=False` (`tzcnt`, `4.26e-14`) | — | 3,359.9 mols/s | **7,385.1 mols/s** | — |
| Combined CPU `ens4 + h1_bce + union_75_25` (10k cands) | `bit_exact=True` (`0.0` diff) | — | 3,026.9 mols/s | **6,896.2 mols/s** | — |
| Combined CPU `ens4 + h1_bce + union_75_25` (100k cands) | `bit_exact=False` (`tzcnt`, `4.26e-14`) | — | 3,602.5 mols/s | **7,389.1 mols/s** | — |
| Combined CPU `ens4 + h1_bce + union_75_25` (100k cands) | `bit_exact=True` (`0.0` diff) | — | 2,570.0 mols/s | **3,677.1 mols/s** | — |

### Reserved Colab NVIDIA L4 GPU (`benchmark_tier1_gpu_l4.json`)

Generated directly by `pipeline/results/w16_perf_tier1_cpp/bench_tier1_gpu.py` (with `--prepare-inputs` SHA-256 provenance of `dev04_cube/base_candidates.parquet`, exact `5,000` SMILES, and all 4 production `ens4` checkpoints) on user-authorized session `w16-perf-gpu-dev` (`NVIDIA L4`, `torch 2.14.1+cu130`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`):

| Batch Size | Mode & Max Diff vs CPU | `ens4` (4 rankers) | `h1_bce` (GPU bit-unpack) | Combined (`ens4 + h1 + union_75_25`) | Speedup vs Eager CUDA FP32 |
| --- | --- | --- | --- | --- | --- |
| 10,000 | Eager CUDA FP32 + prod BLAS H1 (`0.0` vs strict) | — | — | 10,509.6 mols/s | 1.00x |
| 10,000 | **`fast_fp16` default** (`ens4 2.66e-5`, `h1 4.85e-6`) | 101,049.1 mols/s | 1,446,474.7 mols/s | **92,360.7 mols/s** | **8.79x** |
| 10,000 | `fast_bf16` (`ens4 1.80e-4`, `h1 4.85e-6`) | **124,136.0 mols/s** | **1,811,358.6 mols/s** | **113,711.3 mols/s** | **10.82x** |
| 10,000 | `fast_tf32` (`ens4 2.32e-5`, `h1 4.85e-6`) | 114,516.1 mols/s | 1,806,973.0 mols/s | 105,595.0 mols/s | 10.05x |
| 10,000 | `fast_fp32` (`ens4 1.82e-6`, `h1 4.85e-6`) | 78,822.0 mols/s | 1,588,646.9 mols/s | 74,070.7 mols/s | 7.05x |
| 100,000 | Eager CUDA FP32 + prod BLAS H1 (`0.0` vs strict) | — | — | 10,772.0 mols/s | 1.00x |
| 100,000 | **`fast_fp16` default** (`ens4 2.66e-5`, `h1 4.85e-6`) | **121,162.6 mols/s** | **1,988,145.2 mols/s** | **111,757.9 mols/s** | **10.37x** |
| 100,000 | `fast_bf16` (`ens4 1.80e-4`, `h1 4.85e-6`) | **126,780.7 mols/s** | **2,007,931.0 mols/s** | **116,572.3 mols/s** | **10.82x** |
| 100,000 | `fast_tf32` (`ens4 2.32e-5`, `h1 4.85e-6`) | 118,289.0 mols/s | 2,020,375.2 mols/s | 109,440.7 mols/s | 10.16x |
| 100,000 | `fast_fp32` (`ens4 1.82e-6`, `h1 4.85e-6`) | 80,518.2 mols/s | 2,006,632.3 mols/s | 76,294.5 mols/s | 7.08x |

## Receipts & Scripts

- `pipeline/results/w16_perf_tier1_cpp/bench_tier1_cpp.py` -> `benchmark_tier1_cpp.json`
- `pipeline/results/w16_perf_tier1_cpp/bench_tier1_gpu.py` (`--prepare-inputs`, `--dry-run`, and live L4 modes) -> `benchmark_tier1_gpu_l4.json`
- `pipeline/tests/test_w16_perf_tier1_cpp.py` (all 9 unary moves, mixed ester/amide cap=1 across native/disabled/failed-dlopen, nonpositive & `int32`-overflow limits, live `RLIMIT_AS` OOM `MemoryError` test, 8,193 chunk-boundary exact equality, strict `bit_exact=True` guards, read-only external header test, and dry-run check)
