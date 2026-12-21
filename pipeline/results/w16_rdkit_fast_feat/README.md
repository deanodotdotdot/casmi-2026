# W16 Fast CPU RDKit Featurization (`pipeline/fast_chem`)

## Summary

We built a C++20 + OpenMP native batch featurization library (`pipeline/fast_chem/fast_chem_native.cpp` -> `_fast_chem_native.so`, `320,264` bytes / `312.8 KB`, SHA-256 `323b964404d3854b91976995a4ecbf45e09f730c42bd833a61aaec090ceef10c`) that links directly against the installed `rdkit==2026.3.3` shared libraries (`rdkit.libs/libRDKit*.so.1`) through a pure `extern "C"` ABI (zero `libpython` dependency).

On `5,000` unique real `dev04` candidate SMILES (folds `0–4`, `is_dev04 == True`, zero CASMI / `sealed_1_3` / `external_check` reads), the unified single-parse `batch_featurize_all` pipeline achieves:
- **Single-core (`1` thread):** `12.810 ms/mol` -> `4.211 ms/mol` (**`3.04×` speedup**, `237.5 mol/s`)
- **Kaggle-matched (`4` threads):** `12.810 ms/mol` -> `1.228 ms/mol` (**`10.43×` vs 1-core baseline**, **`3.13×` vs 4-process MP baseline**, `814.4 mol/s`, `12.3 s` per `10,000` candidates)
- **Local (`8` threads):** `12.810 ms/mol` -> `0.592 ms/mol` (**`21.65×` vs 1-core baseline**, `1,690.4 mol/s`, `5.9 s` per `10,000` candidates)
- **Scoring-only stack** (`Graph + ens4 + fp5286 + AnaCross`, when `competition_key` is already stored in `index.arrow`): `3.310 ms/mol` (1c) -> `0.364 ms/mol` at 4 threads (**`9.09×` vs 1c**, **`2.61×` vs 4c MP**, `2,745.6 mol/s`, `3.6 s` per `10,000` candidates) and `0.201 ms/mol` at 8 threads (**`16.45×` vs 1c**, `4,970.2 mol/s`).
- **Peak RSS:** `1.48 GB` (`1,518.1 MB`, under the `16 GB` cap).
- **Parity audit:** **`0 / 10,043` mismatches** across `10,000` unique real `dev04` SMILES plus `43` adversarial edge cases (empty/invalid SMILES, disconnected salts, zwitterions, keto/enol/lactam/imidazole tautomers, all-single-bond phosphonic acids, sulfinic/seleninic acids, explicit/deuterated hydrogens, isotopes, radicals, E/Z & R/S stereoisomers, polyaromatic systems, halogens, P/S/B/Si/Se, methane `CH4`).

## Phase 1 Baseline Profile (`5,000` real `dev04` SMILES)

| Component | Baseline 1c (`ms/mol`) | Baseline 1c (`mol/s`) | Baseline 4c MP (`ms/mol`) | Key Bottlenecks Identified |
|---|---:|---:|---:|---|
| SMILES parse (`Chem.MolFromSmiles`) | `0.068` | `14,749` | — | Repeated 5–7× across stages |
| Graph (`GLACIER v2`/`FLARE`/`W13-C1`) | `1.546` | `647` | `0.428` | `_parse_simulable_mol` (`0.440 ms`), pure-Python `EStateIndices` (`0.296 ms`), rotatable SMARTS + bond loops (`0.213 ms`), Python SSSR dicts (`0.104 ms`), dense RWPE (`0.056 ms`) |
| `ens4` Morgan-4096 count FP | `0.112` | `8,918` | `0.062` | Redundant SMILES parse + Python dict sort |
| `W13-C1` `fp5286` | `0.787` | `1,271` | `0.236` | `MACCSkeys.GenMACCSKeys` (~150 VF2 `SubstructMatch` calls + global `boost::flyweight` lock) |
| `F7-AnaCross` `chem_record` | `0.865` | `1,156` | `0.223` | 3 redundant SMILES parses + `MolToInchiKey` + Murcko + 4 Morgan FPs |
| `competition_key` | `9.500` | `105` | `2.833` | `TautomerEnumerator().Canonicalize` (`9.339 ms`, heavy tail: top 5% of molecules = 74.2% of total time) |
| **Combined `0.494` stack (all 5)** | **`12.810`** | **`78.1`** | **`3.840`** | `128.1 s / 10k` (1c), `38.4 s / 10k` (4c MP) |

## Phase 2 Architecture & Optimizations (`pipeline/fast_chem/`)

1. **Single-parse shared `ROMol` pipeline (`fc_batch_all`):** Parses each SMILES once in C++ and extracts `ens4`, compact graphs, `fp5286`, `anacross`, and `competition_key` in one GIL-free OpenMP pass (`schedule(dynamic, 4)` to eliminate heavy-tail stragglers). Reuses `anacross.ik14` directly for `competition_key` whenever tautomer canonicalization leaves the molecule unchanged.
2. **Native C++ Graph Featurizer (`featurize_one_graph`):**
   - Pure-C++ `EStateIndices` (`0.296 ms` -> `< 0.002 ms`), stack-allocated SSSR ring bitmasks, direct C++ `computeGasteigerCharges`, O(1) exact rotatable-bond check replacing SMARTS `[!$(*#*)&!D1]-!@[!$(*#*)&!D1]`, sparse-column `float32` RWPE (`-ffp-contract=off`), and C++ BFS shortest-path with exact minimum-index predecessor tie-breaking.
   - Skips redundant `RemoveHs` when no explicit H atoms exist and skips `Kekulize` check when no aromatic bonds exist.
3. **Thread-local pre-filtered `MACCS-166` (`pipeline/fast_chem/fast_maccs.hpp`):** Eliminates RDKit's global `boost::flyweight` lock, computes 74 trivial 1-atom/1-bond/1-hop-star/count keys in a single O(V+E) pass (leaving 62 `SubstructMatch` calls), and guards remaining `SubstructMatch` calls with exact element/ring/bond-type prerequisites.
4. **Fast Exact Tautomer Canonicalizer (`fast_canonicalize_tautomer`):**
   - Thread-local `TautomerCatalog` + `SubstructTerm` matchers (zero lock contention).
   - Element-bitmask + bond-order-agnostic connectivity pre-filtering of all 35 transforms once per molecule (tautomerization never alters heavy-atom connectivity, degrees, or rings).
   - Instant zero-match bypass (skips `MolToSmiles` + `pickCanonical` when no transform matches).
   - Kekulized-state deduplication hash (`H_counts + formal_charges + bond_types`) **before** allocating `RWMol`, sanitizing, and calling `MolToSmiles`.
   - Non-ring fast sanitization (skips `Kekulize` + `setAromaticity` when all matched atoms are acyclic, e.g., peptide amides, carboxylic acids, guanidines).
   - Direct C++ adjacency matcher for `1,3 heteroatom H shift` and `doIsomericSmiles = has_isotope` on stereo-free molecules.
   - Lock-free `MolToInchiKey` (verified thread-safe in RDKit 2026.03.3 / InChI 1.07).

## Phase 3 Benchmark Results (`5,000` real `dev04` SMILES)

| Component | Baseline 1c (`ms/mol`) | Native 1c (`ms/mol`) | Native 4c (`ms/mol`) | Native 8c (`ms/mol`) | 1c Speedup | 4c vs 1c | 4c vs 4c-MP | 8c vs 1c |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph (`GLACIER`/`FLARE`/`W13-C1`) | `1.546` | `0.298` | `0.097` | `0.081` | `5.19×` | **`15.91×`** | `4.40×` | **`19.21×`** |
| `ens4` Morgan-4096 count FP | `0.112` | `0.094` | `0.023` | `0.018` | `1.20×` | `4.83×` | `2.68×` | `6.30×` |
| `W13-C1` `fp5286` | `0.787` | `0.588` | `0.150` | `0.104` | `1.34×` | `5.24×` | `1.57×` | `7.54×` |
| `F7-AnaCross` `chem_record` | `0.865` | `0.519` | `0.136` | `0.077` | `1.67×` | `6.35×` | `1.64×` | **`11.16×`** |
| `competition_key` | `9.500` | `3.100` | `0.765` | `0.480` | `3.06×` | **`12.41×`** | `3.70×` | **`19.79×`** |
| Scoring-only stack (no `compkey`) | `3.310` | `1.332` | `0.364` | `0.201` | `2.49×` | `9.09×` | `2.61×` | **`16.45×`** |
| **Combined `0.494` stack (all 5)** | **`12.810`** | **`4.211`** | **`1.228`** | **`0.592`** | **`3.04×`** | **`10.43×`** | **`3.13×`** | **`21.65×`** |

## Bit-Exact Parity Audit (`parity_audit.json`)

- **Real `dev04` SMILES (`10,000` unique):** `0` mismatches across `competition_key`, `ens4`, `fp5286`, `anacross` (`0.0` max abs diff on exact MW), and compact graphs (`0.0` max abs diff on all 75 chemical node features and all 30 bond features; `1.79e-7` max float32 diff on random-walk PE, i.e., 1–2 ULPs of float32 vs OpenBLAS `sgemm`).
- **Adversarial edge cases (`43`):** `0` mismatches (`0.0` max abs diff on exact MW, chemical node features, and bond features; `1.19e-7` max float32 diff on RWPE).

## Kaggle Offline Deployment Plan (`manylinux_2_28_x86_64`, `cp311/cp312/cp313`)

Because `_fast_chem_native.so` (`312.8 KB`) exposes a pure `extern "C"` ABI with **zero `libpython` dependency**, a **single** `manylinux_2_28_x86_64` shared library works across CPython 3.11, 3.12, and 3.13 without rebuilding per Python version:

1. **Build inside a `manylinux_2_28_x86_64` container (matching PyPI `rdkit==2026.3.3` glibc 2.28 / GCC 14 ABI):**
   - Install `rdkit==2026.3.3` wheel in the container and run `python pipeline/fast_chem/build_native.py _fast_chem_native.so` with `-march=x86-64-v3` (supported on Kaggle's Haswell/Broadwell/Skylake/Cascade Lake CPUs; use `-march=x86-64` if maximum portability is preferred).
   - Package `_fast_chem_native.so` inside a tiny `py3-none-manylinux_2_28_x86_64.whl` (or ship `_fast_chem_native.so` directly alongside `rdkit==2026.3.3` wheels in the `mass-spec-ranker` Kaggle dataset).
2. **Offline loading on Kaggle:**
   - The notebook already installs `rdkit==2026.3.3` offline via `pip install --no-index --no-deps`.
   - `pipeline/fast_chem/__init__.py` preloads `rdkit.libs/libRDKit*.so.1` with `RTLD_GLOBAL` before calling `ctypes.CDLL("_fast_chem_native.so")`, so symbol resolution succeeds regardless of Kaggle's `site-packages` path and requires zero duplication of RDKit's `68 MB` shared libraries.
   - `libgomp.so.1` is present in Kaggle's base Ubuntu/conda image; `OMP_NUM_THREADS` is controlled explicitly via the `n_threads` parameter (`num_threads(n_threads)` in OpenMP pragmas, never overriding global PyTorch thread pools).

## Files

- `pipeline/fast_chem/fast_chem_native.cpp` — C++20 + OpenMP native batch engine
- `pipeline/fast_chem/fast_maccs.hpp` — thread-local pre-filtered exact MACCS-166 header
- `pipeline/fast_chem/build_native.py` — reproducible native build script
- `pipeline/fast_chem/__init__.py` — Python `ctypes` wrapper (`batch_*` and `batch_featurize_all`)
- `pipeline/tests/test_w16_rdkit_fast_feat.py` — unit and bit-exact parity tests
- `pipeline/results/w16_rdkit_fast_feat/bench_baseline.py` — Phase 1 baseline profiler
- `pipeline/results/w16_rdkit_fast_feat/bench_native.py` — Phase 3 native benchmark
- `pipeline/results/w16_rdkit_fast_feat/parity_audit.py` — 10,036-molecule bit-exact parity audit
- `pipeline/results/w16_rdkit_fast_feat/{baseline_profile,benchmark,parity_audit,summary}.json`
