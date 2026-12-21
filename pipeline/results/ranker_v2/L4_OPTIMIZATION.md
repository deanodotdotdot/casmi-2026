# Ranker-v2 Fast L4 Trainer: Architecture, Parity, and Live `L4` Benchmark

This document records the design, numerical parity verification, and live Google Colab `NVIDIA L4` benchmark results for the optimized `Ranker-v2` trainer in [`pipeline/results/ranker_v2/ranker/`](ranker/).

## Executive Summary

- **Goal:** Accelerate `Ranker-v2` training on Google Colab `L4` (`22.03 GB` usable VRAM, PyTorch `2.14.1+cu130`) with **numerically verified parity** (`0.999977` mean cosine vs strict FP32 on `ssl_model.ckpt`; strict FP32 Fourier phases + optional BF16 `ff_fourier` linear layers + TF32), **100% checkpoint compatibility** with [`pipeline/isomer_rank/model.py`](../../isomer_rank/model.py), and native **multi-polarity `Exp 2a` loading** (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-` with configurable adduct/source sampling weights).
- **Speedup on live `L4` (`B = 256`, median `35` peaks, full `regime = "all"`):**
  - **Normal steps (in-batch negatives):** `0.6574 s/step` (`389.4 samp/s`) $\rightarrow$ **`0.4372 s/step` (`585.6 samp/s`)** — **`1.50×` faster** (`-33.5%` wall-clock time), peak VRAM reduced **`12.05 GB` $\rightarrow$ `8.85 GB`**.
  - **Curriculum `K = 16` steps (`~3,000` unique variable-$M$ hard negatives/step):** `0.7124 s/step` (`359.3 samp/s`) $\rightarrow$ **`0.4477 s/step` (`571.8 samp/s`)** — **`1.59×` faster** (`-37.2%` wall-clock time), peak VRAM reduced **`12.12 GB` $\rightarrow$ `8.91 GB`**. Curriculum overhead drops from `+55.0 ms/step` (`+8.4%`) to `+10.5 ms/step` (`+2.4%`).
  - **Projected 30-epoch `Ranker-v2` train-loop time on `1× L4` (`simulated_cap = 0.667`, `43,920` steps, `25%` curriculum):** **`8.19 h` $\rightarrow$ `5.38 h`** (**`1.52×` faster**, saving **`2.81 hours`** and **`~6.5 CU`** per run).
- **Numerical parity against strict FP32 eager on pretrained `ssl_model.ckpt` (`256` spectra, `m/z` up to `999 Da`):**
  - Recommended default (`fast_path=True`, i.e., `E2`: sparse non-pad `front_end` with strict FP32 elementwise `2π·m/z * b` + `cos/sin` and BF16 `ff_fourier` linear layers, fused `mem_efficient` `SDPA`, `AdamW(fused=True)`, `torch.compile`, pre-indexed + vectorized + prefetched data, deferred `.item()`): **`0.999977` mean cosine (`0.999931` min, `0` NaNs)** vs strict FP32 — strictly tighter than the eager `Exp 2b` baseline (`0.999969` mean, `0.999924` min).
- **TorchDynamo stability:** **`0` graph breaks** and **`0` recompilations** across 50 timed steps with dynamically varying negative counts $M \in [2600, 3400]$ and across `frozen` $\rightarrow$ `all` $\rightarrow$ `eval` + partial-batch transitions.
- **Benchmark Colab spend:** Strictly `1× L4` (`--fallback-gpu ""`), `0` active `e2fast-*` sessions remaining. Total `L4` VM compute spent across benchmark development and final run: `~1.06 CU` (`~0.832 CU` for the final `1,285.7 s` benchmark session `e2fast-46559` + `~0.23 CU` for an initial `~350 s` aborted run that caught and fixed an `OptimizedModule.__len__` bug), well within the `2.0 CU` budget.

---

## Key Mathematical Invariants Preserved

1. **Exact `(B, 1, N, 1)` query-mask orientation in `dreams_layers.py` (`N = 101` unchanged):**
   - Vendored DreaMS (`MultiheadAttention.forward`) applies `att_weights.masked_fill_(mask.unsqueeze(1).unsqueeze(-1), -1e9)` across the **query** dimension (`N` stays `101` so real queries attend to the exact same padded key tokens as pretrained `DreaMS` and inference).
   - For fused `F.scaled_dot_product_attention`, naive additive `attn_bias.masked_fill(mask_q, -1e9)` leaks non-zero gradients through `q · k^T` into padded queries and all keys during backward!
   - Instead, zeroing **both** `q = q.masked_fill(mask_q, 0.0)` and `attn_bias = attn_bias.masked_fill(mask_q, 0.0)` makes every padded query row have exact zero logits (`softmax([0, …, 0]) = 1/N`) **and** zeroes backward gradients into padded queries, keys (from padded queries), and masked bias rows — matching eager `MultiheadAttention` to `< 1e-5` in **both forward and backward** in FP32 (`test_sdpa_exact_query_mask_semantics_and_gradients`).
   - PyTorch `2.14.1+cu130` on `L4` dispatches the fused CUTLASS `mem_efficient` SDPA kernel for all four combinations (`bias.requires_grad` False/True × unaligned `N=101` / aligned `104`). Because unaligned `N=101` runs directly in `mem_efficient` and avoids an extra copy buffer (`0.5542` vs `0.5588 s/step`), `sdpa_align_bias` defaults to `False`.
2. **Strict FP32 Fourier phase computation in sparse non-pad `front_end`:**
   - `2π·m/z * b` (elementwise FP32, unaffected by TF32) and `cos`/`sin` (`fourier_enc` and `fourier_ext`) **always** run in strict FP32 inside `torch.autocast(..., enabled=False)` on active non-pad tokens (`m/z != 0`) plus one single zero token (`K + 1` rows instead of `B × 101`, cutting the `1.24 GB` Fourier activation tensor by `~3×`).
   - Once `cos`/`sin` features are in `[-1, 1]`, running `ff_fourier` linear layers in BF16 (`ff_fourier_bf16=True` on CUDA) passes the `>= 0.9999` cosine parity gate on `ssl_model.ckpt` (`0.999977` mean / `0.999931` min vs strict FP32) and saves `14–18 ms/step` and `0.4 GB` VRAM.
   - `ff_fourier.ff[1:]` runs on the full `(B, N, 512)` tensor by default (`sparse_ff_tail=False`) to preserve 100% exact per-token dropout during training (`sparse_ff_tail=True` saves only `5–8 ms/step` and remains an opt-in flag).
3. **100% `state_dict` and inference compatibility:**
   - All optimization toggles are plain Python attributes (no added parameters or buffers). Compiled submodules (`transformer_encoder`, `structure_encoder`, both compiled with `dynamic=True`) are held in plain Python dicts `_compiled` outside `_modules`, so `model.state_dict()` contains zero `_orig_mod.` prefixes and checkpoints load via `pipeline.isomer_rank.model.PairModel.load(..., strict=True)`.
   - `MultiheadAttention.proj_qkv` checks `q is k and k is v` before `.data_ptr()`, eliminating 7 TorchDynamo graph breaks per forward pass.

---

## Live `L4` Cosine Parity on Pretrained `ssl_model.ckpt`

Measured on `256` realistic spectra (`median = 35` peaks, `128` spectra in `m/z = 500–999 Da`, `intensity_transform = "sqrt"`) on `NVIDIA L4`:

| Variant | `vs_strict_fp32` cos mean (min) | `vs_strict_fp32` max diff | `vs_baseline_bf16` cos mean (min) | NaNs |
|---|---:|---:|---:|---:|
| `baseline_bf16_eager` (`Exp 2b` exact) | `0.999969` (`0.999924`) | `0.002305` | `1.000000` (`1.000000`) | `0` |
| `sparse_tf32_eager` | `0.999969` (`0.999918`) | `0.002290` | `0.999977` (`0.999945`) | `0` |
| `sparse_tf32_sdpa` | `0.999971` (`0.999911`) | `0.002428` | `0.999976` (`0.999951`) | `0` |
| `sparse_tail_tf32_sdpa` | `0.999971` (`0.999911`) | `0.002428` | `0.999976` (`0.999951`) | `0` |
| `sparse_bf16ff_sdpa` | `0.999969` (`0.999921`) | `0.002291` | `0.999973` (`0.999947`) | `0` |
| `sparse_tf32_sdpa_compile` | `0.999978` (`0.999931`) | `0.001703` | `0.999978` (`0.999953`) | `0` |
| **`sparse_bf16ff_sdpa_compile` (default)** | **`0.999977` (`0.999931`)** | **`0.001794`** | **`0.999976` (`0.999938`)** | **`0`** |

---

## Live `L4` Wall-Clock Ablation (`B = 256`, 50 Timed Steps After 10 Warmup)

### Normal Steps (`B = 256`, In-Batch Negatives)

| Arm | Optimizations Enabled | `s/step` | `samples/s` | Speedup | Peak VRAM | Warmup / Compile | Timed Recompiles |
|---|---|---:|---:|---:|---:|---:|---:|
| **A** | Baseline (`Exp 2b` exact eager) | `0.6574` | `389.4` | `1.00×` | `12.05 GB` | `6.7 s` | — |
| **B1** | + TF32 + sparse `front_end` (`FP32 ff_fourier`) | `0.6022` | `425.1` | `1.09×` | `11.28 GB` | `6.0 s` | — |
| **B2** | + TF32 + sparse `front_end` (`sparse_ff_tail=True`) | `0.5987` | `427.6` | `1.10×` | `11.06 GB` | `6.0 s` | — |
| **B3** | + sparse `front_end` (`BF16 ff_fourier` after FP32 cos/sin) | `0.6023` | `425.0` | `1.09×` | `10.88 GB` | `6.0 s` | — |
| **C1** | + Fused `SDPA` (`mem_efficient`, unaligned `N=101`) | `0.5542` | `461.9` | `1.19×` | `10.63 GB` | `5.5 s` | — |
| **C2** | + Fused `SDPA` (`mem_efficient`, aligned `104`) | `0.5588` | `458.1` | `1.18×` | `10.60 GB` | `5.5 s` | — |
| **D** | + `AdamW(fused=True)` + vectorized/pre-indexed + `Prefetcher` + deferred `.item()` | `0.5464` | `468.5` | `1.20×` | `10.60 GB` | `5.4 s` | — |
| **E1** | + `torch.compile` (`TF32 ff_fourier`) | `0.4514` | `567.1` | `1.46×` | `9.24 GB` | `48.1 s` | `0` (`0` breaks) |
| **E2** | **+ `torch.compile` (`BF16 ff_fourier`, default)** | **`0.4372`** | **`585.6`** | **`1.50×`** | **`8.85 GB`** | **`16.6 s`** | **`0` (`0` breaks)** |
| **E3** | + `torch.compile` (`BF16 ff_fourier` + `sparse_ff_tail=True`) | `0.4318` | `592.8` | `1.52×` | `8.58 GB` | `16.4 s` | `0` (`0` breaks) |

*(Note: `E1`'s `48.1 s` warmup includes first-time TorchInductor cold cache initialization on the VM; subsequent compiled configurations compiled in `16.4–16.8 s`.)*

### Curriculum `K = 16` Steps (`B = 256`, `~3,000` Unique Variable-$M$ Hard Negatives/Step)

| Arm | Optimizations Enabled | `s/step` | `samples/s` | Speedup | Peak VRAM | Timed Recompiles |
|---|---|---:|---:|---:|---:|---:|
| **A** | Baseline (`Exp 2b` exact eager) | `0.7124` | `359.3` | `1.00×` | `12.12 GB` | — |
| **D** | + TF32 + sparse FE + SDPA + fused AdamW + prefetch/defer | `0.5519` | `463.8` | `1.29×` | `10.67 GB` | — |
| **E1** | + `torch.compile` (`TF32 ff_fourier`) | `0.4654` | `550.1` | `1.53×` | `9.31 GB` | `0` (`0` breaks) |
| **E2** | **+ `torch.compile` (`BF16 ff_fourier`, default)** | **`0.4477`** | **`571.8`** | **`1.59×`** | **`8.91 GB`** | **`0` (`0` breaks)** |
| **E3** | + `torch.compile` (`BF16 ff_fourier` + `sparse_ff_tail=True`) | `0.4397` | `582.3` | `1.62×` | `8.70 GB` | `0` (`0` breaks) |

### CUDA Event Stage Breakdown (`ms/step`, `B = 256`)

| Stage | Normal **A** | Normal **E2** | Curriculum **A** | Curriculum **E2** |
|---|---:|---:|---:|---:|
| CPU data prep / wait | `6.17` | `~0.0` (prefetched) | `21.70` | `~0.0` (prefetched) |
| H2D transfer | `1.28` | `0.73` (`1.8×`) | `11.89` | `4.82` (`2.5×`) |
| `front_end` | `60.69` | `22.96` (`2.6×`) | `61.73` | `22.43` (`2.8×`) |
| `transformer` (fwd) | `197.75` | `135.79` (`1.5×`) | `206.83` | `135.64` (`1.5×`) |
| `struct_enc` + `neg_enc` (fwd) | `0.47` | `0.49` | `2.03` | `2.65` |
| `backward` | `367.45` | `263.74` (`1.4×`) | `384.32` | `268.52` (`1.4×`) |
| `opt_step` (`AdamW`) | `23.21` | `12.83` (`1.8×`) | `23.27` | `12.84` (`1.8×`) |

### Bonus: `batch_size = 512` on `L4` (`22.03 GB` VRAM)

- **Normal (`B = 512`):** `0.8620 s/step` (`594.0 samp/s`, only `+1.4%` vs `B = 256`), `15.61 GB` peak allocated (`18.9 GB` reserved).
- **Curriculum `K = 16` (`B = 512`, `~6,000` negatives):** `0.8838 s/step` (`579.3 samp/s`, only `+1.3%` vs `B = 256`), `15.83 GB` peak allocated — **and triggered a transient `CUDACachingAllocator` OOM retry at `20.06 GB / 22.03 GB`**.
- **Recommendation:** Keep **`batch_size = 256`** for `Ranker-v2`. `L4` compute is already saturated at `B = 256` (`585.6` vs `594.0 samp/s`), `B = 256` leaves `> 13 GB` VRAM headroom, and it preserves exact `Exp 2b` / `final30B` InfoNCE negative-batch and learning-rate dynamics.

---

## Projected 30-Epoch `Ranker-v2` Wall-Clock Time on `1× L4`

Using the library epoch size (`124,760` molecules = `488` batches/epoch at `B = 256`, `synthetic_cap = 0.30`):

| Regime (`30` epochs, `B = 256`) | Total Steps (Normal / Curr) | Baseline **A** (`L4`) | Fast **E2** (`L4`) | Saved Time |
|---|---:|---:|---:|---:|
| **`Exp 2` target (`simulated_cap = 0.667`, `25%` curr)** | `43,920` (`32,940` / `10,980`) | **`8.19 h`** | **`5.38 h`** (`1.52×`) | **`-2.81 h` (`~6.5 CU`)** |
| `simulated_cap = 0.50`, `25%` curr | `29,280` (`21,960` / `7,320`) | `5.46 h` | `3.59 h` (`1.52×`) | `-1.87 h` (`~4.4 CU`) |
| Library-only (`final30B` size, `10%` curr) | `14,640` (`13,176` / `1,464`) | `2.70 h` | `1.79 h` (`1.51×`) | `-0.91 h` (`~2.1 CU`) |

*(Add ~15–25 min total for data loading and 30 per-epoch validations.)*

---

## Multi-Polarity `Exp 2a` Dataset Loader (Ready for `Ranker-v2`)

`ranker/train.py` and `ranker/data.py` natively support `Exp 2a`'s `9.77M`-spectrum factory output:

- `simulated=/path/to/factory_manifest.json` (or comma-separated `pos.parquet,neg_mh.parquet,neg_formate.parquet`, or a single `.parquet` for backwards compatibility with `Exp 2b`).
- `simulated_molecules=/path/to/simulated_molecules.parquet` (resolved automatically from `factory_manifest.json` or sibling files when omitted).
- `simulated_adduct_weights="50:35:15"` (or `"pos_mh:50,neg_mh:35,neg_formate:15"` or `"[M+H]+:0.5,[M-H]-:0.35,[M+CH2O2-H]-:0.15"`): builds vectorized per-molecule sampling CDFs in `O(N_rows)` so every annotated molecule trains across both polarities at exact target proportions (`50%` positive / `50%` negative), while zero-H molecules that only have `[M+H]+` sample `[M+H]+` cleanly without error.
- `SpectrumStore.from_arrow` caches `energy_multihot` by unique collision-energy tuple and uses dict lookups for adducts/instruments, cutting load time on `9.77M` rows by `~10×`.
