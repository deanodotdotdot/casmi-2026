# Serving speed of P (`merge_rerank_combined3_regroup_top300_poolstruct`), 4 November 2026

Branch `perf-serving` (from main `9715271`). Goal: the same lists, much less time. First the kernel; then, on the user's
change of aim (4 November: no Kaggle experiments, the kernel's time accepted as it is), the laptop's jobs: the dry run,
the skew check, the table builds and the CASMI served reads (section 6). No Kaggle was run from this branch; every
Kaggle number below is from `results/kaggle/v16/`. Laptop runs use `rankers/perf/serve.py` (the kernel's
arguments, the kernel's data files hard-linked from `build/kaggle/dataset`, an empty GLACIER cache, `PYTHON_CPU_COUNT=4`)
in `build/rankers/perf/venv`, a Python 3.13 venv with the dry run's exact package versions (torch 2.11.0, numpy 2.5.4,
RDKit 2026.03.3).

## 1. Where the time goes

| stage | Kaggle v16 (s) | laptop, main, 4 CPUs (s) | ratio | what it is |
|---|---|---|---|---|
| GLACIER (37,565 simulations) | 4,062 (107.5 ms each) | 813 (21.5 ms each) | 5.0 | batch-1 forward passes, 4 torch threads |
| tier-B fingerprints (2.79 M rows) | 487 | 64 | 7.7 | RDKit parse + Morgan counts, 4 spawn workers |
| tier-B embedding | 449 | 25 | 17.7 | dense 4096->2048->1024 MLP (GEMM) |
| query embedding (1,213 spectra) | 200 | 10 | 20.6 | DreaMS transformer (GEMM) |
| analogue | 136 | 29 | 4.8 | index 25 s on Kaggle, numba search, candidate fingerprints |
| frag2 | 123 | 20 | 6.2 | |
| fragments | 99 | 14 | 7.1 | |
| trees + metric keys (`model_s`) | 92 | 15 | 6.1 | mostly the metric keys' tautomer canonicalisation (1.25 ms each on the laptop) |
| poolstruct | 64 | 22 | 3.0 | |
| everything else | ~80 | ~15 | | copy 51 s on Kaggle, library index, reads |
| **predict.run total** | **5,790** | **1,027** | 5.6 | |

Sources: `results/kaggle/v16/timing.json`; `full/timing_base.json`, `full/log_base.txt` (main, laptop; peak 21.9 GB,
`full/memory_base.log`).

**Inside a GLACIER simulation** (laptop, 300 sampled simulations, batch 1, 4 threads; `glacier_split_before_dag.json`):
23.3 ms = fragment DAG (dense boolean transitive closure + `torch.unique(dim=0)`, which compares rows one pair at a time)
**7.4 ms**, intensity decoder 7.5, breakpoint decoder 4.4, graph encoder 1.5, featurisation (RDKit, Python) 1.8,
SMILES normalisation 0.2, post-processing 0.4. Nothing is recomputed across spectra: the scorer already runs one
simulation per distinct (SMILES, adduct, energy) (4,159 for the 40-molecule subset against 11,195 spectrum pairs), and
every simulation is read (all 92 features, `glacier_na_cos` included, are used by P's trees).

**Why Kaggle is 5-20x slower.** The laptop's torch uses Apple Accelerate (AMX) for BLAS; Kaggle's x86 torch uses
MKL/oneDNN on 4 vCPUs, almost certainly 2 physical cores with hyperthreading (the kernel never logged its CPU; commit
`2f7f725` adds that log line). GEMM-bound stages (embeddings) show 18-21x; stages bound by single-thread Python/RDKit
show 3-8x (per-core speed 2.5-3x, plus 4 workers sharing 2 cores). GLACIER sits at 5x because at batch 1 it is mostly
dispatch and single-thread work: on the laptop 4 threads are only 1.4x faster than 1 (21.3 vs 29.6 ms,
`glacier_variants.json`).

**Why the laptop dry run takes 17 minutes**: 13.5 of them are GLACIER's 37,565 uncached simulations. A faster
still-exact check is the list comparison on the 40-molecule subset (`serve.py subset/run/compare`, about 100 s), plus
`glacier_profile.py recheck` (395 saved simulations recomputed, bit-compared, 10 s); the full run remains the final proof.

## 2. The output-equality bar

Exact equality of every list with the current code on the same machine. The bar matters because the platform alone
already moves lists: Kaggle v16 against the laptop baseline of the same code, 145 of 400 lists differ below rank 1 (115
only in order, 30 in members), first guesses 400 of 400 identical, placeholder MRR 1.0 on both
(`full/v16_kernel_vs_laptop_base.json`; v15 recorded 158 of 400).

## 3. Implemented speedups (each exact by construction, each its own commit)

| commit | change | proof | laptop | expected Kaggle saving |
|---|---|---|---|---|
| `fe3661c` | GLACIER's fragment DAG by union-find connected components, sorted as `torch.unique(dim=0)` sorts (`_dag.py`) | same integers, same order: 52 randomised cases against the original; 395/395 real simulations bit-identical (`glacier_recheck_dag.json`); subset lists 40/40 identical | 23.3 -> 14.1 ms per simulation (sample); subset 125.4 -> 100.3 s, GLACIER 21.8 -> 15.3 ms | 25-39 % of 4,062 s: **~1,000-1,600 s** |
| `9365dc1` | TreeModel.raw as a compiled (numba) walk, same float32 compares and sums in tree order | bit-identical on every shipped model with threshold-edge rows; subset 40/40 | 3.56 -> 1.92 s per 120,000 rows (`trees_bench.json`); subset 100.3 -> 97.3 s | ~10 s |
| `9858acf` | tier-B fingerprint and mass from one SMILES parse (was two) | 200,000 pool rows, 0 differing (`fingerprints_check.json`) | 74.1 -> 46.5 us per row | ~37 % of 487 s: **~150-180 s** |
| `527e4cc` | metric keys for the cut computed first on the 4 workers (memo only) | unit tests; deterministic per SMILES | not timed yet | ~40-50 s of the 92 s stage |

**The proof, full placeholder** (`full/compare_base_after.json`): the dry run of this branch at `1404897` (all four
changes) against the baseline run of main `9715271`, same venv, same data files, 4 CPUs, empty GLACIER caches:
**400 of 400 lists identical; the two submission files are byte-identical; placeholder MRR 1.0 on both.** Laptop time
1,027.0 s -> 738.9 s (`full/timing_base.json`, `full/timing_after.json`): GLACIER 812.8 -> 561.8 s (21.5 -> 14.8 ms per
simulation), tier-B fingerprints 63.6 -> 41.9 s, trees and keys 15.0 -> 5.7 s (the keys 4.6 s of it); the other stages
unchanged within noise. Peak memory 21.9 GB -> 17.1 GB (`full/memory_*.log`).

**The proof, tables against the new code.** (a) The tables' GLACIER values: 1,566 simulations sampled from the cache the
score tables and P's end-to-end run read (`build/rankers/poolprior/sim_cache`), recomputed with the new fragment step and
with the original: 1,566 of 1,566 bit-identical to the cache with both (`glacier_cache_check.json`; 14.6 against 25.8 ms
each). (b) **The tier-1 skew check of P on this branch** (`rankers/perf/e2e_skew.sh @poolAB_perf`: `benchmark/baselines.py`
on the five table conditions, 8 processes, private copies of the shared caches, then `rankers/skew.py`):
**0 molecules differing on all five conditions** (class1 0.7128, class1_k1 0.6956, class1_k3 0.6973, class1_k10 0.7051,
class2 0.6960, end to end equal to the tables; `e2e/skew_t1_after.json`, the same readings as the committed skew record
of main). The run read every simulation from the cache (527,039), so it exercises the trees, the metric-key prefetch and
the rest of the path; the GLACIER code is covered by (a). It ran on `1404897` plus the uncommitted local-layout code of
the next commit, inactive (no `GLACIER_WORKERS`, nothing to simulate). End to end 808 s, skew 43 s, peak 22.8 GB
(`e2e/log_after.txt`, `e2e/memory_after.log`).

**Projected kernel time of P** (information only; the kernel's time is accepted as it is): 5,870 s minus ~1,200-1,850 s =
about 4,000-4,700 s.

## 4. Float-level options (measured, not adopted)

| option | laptop speed | difference measured | Kaggle potential |
|---|---|---|---|
| GLACIER on 4 processes x 1 thread (on Kaggle) | 1 thread 29.6 ms vs 4 threads 21.3 ms | **bit-identical on the laptop at 1, 2, 4 and 8 threads (395/395)**; 3 threads 83/395 (`glacier_variants.json`); adopted for local runs only (section 6) | unverified on Kaggle's MKL; not pursued |
| GLACIER batches (8, 32 per adduct) | 15.5 / 13.9 ms vs 21.3 | 0/395 bit-identical, about half the kept peak lists differ, max relative intensity change 0.105 | ~30-35 % of GLACIER; list effect not measured |
| sparse first layer of the tier-B embedding (`embedding_bag`) | dense is already cheap on AMX | after the float16 rounding 15.8 % of rows bit-identical, 99.8 % of elements, max diff 6.1e-5, score diff <= 5.8e-6 (`sparse_embed_check.json`) | most of the 449 s; list effect not measured |
| GLACIER on a Kaggle GPU | n/a | not measurable here | many times faster; floats differ from CPU |

## 5. Kaggle experiments (not pursued: the user decided on 4 November that the kernel's time is acceptable and that no Kaggle experiment runs; kept for the record)

1. **Exactness of this branch on Kaggle's CPU** (cheapest and first): one kernel run of P at this branch's code, no
   submission, its `submission.csv` compared list for list with `results/kaggle/v16/submission.csv` (same code but the
   four changes). Caveat: two kernels may land on different CPU types; if lists differ, rerun main's code in the same
   session to separate machine drift from code.
2. **Thread count**: in one kernel, 1,000 placeholder simulations at 1 process x 4 threads and at 4 processes x 1
   thread, bit-compared and timed (`glacier_profile.py variants` does this on the laptop). If bit-identical, adopt 4x1.
3. **GPU**: a copy of P's variant with `"gpu": true` in its `kaggle` block (`deploy/kaggle.py` writes `enable_gpu`);
   GLACIER's `prepare` already selects CUDA when present, the ranker stays on CPU (`predict/run.py`). Run it without
   submitting and compare with experiment 1's CPU lists; expect drift of the platform kind (first guesses, a share of
   lists below rank 1). Adopting it is the user's decision.

## 6. The laptop's jobs (the user's aim since 4 November)

Each job run the same way on main (`9715271`, a detached worktree) and on this branch, one at a time on the otherwise
idle laptop; the outputs compared exactly.

| job | main | this branch | proof of identical output |
|---|---|---|---|
| dry run of P, full placeholder, the kernel's settings (4 CPUs, GLACIER in-process) | 1,027.0 s | 738.9 s | 400/400 lists, files byte-identical (`full/`) |
| dry run, the local settings (`GLACIER_WORKERS=12x1`, `--processes 12`) | | **192.1 s** | 400/400, byte-identical to main's (`layout/compare_main_local_full.json`) |
| skew check of P (tier 1, five conditions, 8 processes, simulations cached): end to end + `rankers/skew.py` | 927 + 169 = 1,096 s | **713 + 43 = 756 s** | 0 molecules differing on all five conditions, both sides (`e2e/skew_t1_main.json`, `e2e/skew_t1_after_memo.json`) |
| skew check with every simulation made (empty cache; 251,612 simulations), under 12x1 | not run (serially about 90 min of GLACIER at 21.5 ms) | 1,215 + 43 s | 0 differing (`e2e/skew_t1_layout_fresh.json`); the 251,612 simulations bit-identical to the score tables' cache (`layout/sim_cache_layout_vs_tables.json`) |
| tier-1 table build at scope 300 (`rerank_t1_top300`, five conditions, 12 processes) | 179 s | 180 s | the two tables equal, and equal to the shared `build/merge/rerank_t1_top300.parquet` (`table/compare.json`) |
| CASMI 2022 served read of P (496 molecules, empty GLACIER cache: 26,013 simulations, 12 processes), under 12x1 | 978 s (GLACIER 751 s) | **181 s** (GLACIER 55 s) | 496/496 lists, files byte-identical, and main's equal to the recorded served read (`casmi/compare.json`) |
| the fast exact check: the 40-molecule subset | 125.4 s | **35.9 s** (local settings) | 40/40 (`subset40/compare_base_local.json`) |

Commands: `rankers/perf/serve.py`, `rankers/perf/e2e_skew.sh`, `rankers/perf/local_jobs.sh` (all documented in
`rankers/README.md`, with the rule that the full dry run and the skew check still run once before any push).

**What each change gave the local jobs.**
- The GLACIER local layout (`f99a487`): `GLACIER_WORKERS=<N>x<T>`, N worker processes of T threads, T in {1, 2, 4, 8}.
  Proof: 800 simulations each under 8x2, 16x1, 12x1 and 4x4 bit-identical to the serial layout (`layout/`), the full
  dry run byte-identical with its 37,565 cached simulations equal part for part to the serial run's, and the
  fresh-simulation skew check above. 12x1: 1.9-2.1 ms a simulation against 14.8 serial (and 21.5 on main).
- The fragment-feature memo across conditions (`f462bdb`): the skew check's fragment stage 115.5 s on main -> 26.3 s.
- The trees and the metric-key prefetch (`9365dc1`, `527e4cc`): the skew check's model stage 164.0 s on main (`e2e/runs_main.json`) ->
  47.7 s; `rankers/skew.py` itself 169 s -> 43 s (it walks the trees over 3.86 million table rows); the CASMI read's
  model stage 113 s -> 18 s.
- `--processes 12` for the dry run's worker pools (harness option; torch threads stay 4): 253.8 s -> 192.1 s.
- The table build is unchanged (its time is the windows' 88 s, of which the tier-B embedding's dense product 58 s, the
  library hits 8 s a condition and the fragment check 23 s, none of which these changes touch). The tier-B
  embedding is the one large piece left in every job; only the float-level sparse first layer (section 4) would cut it.
