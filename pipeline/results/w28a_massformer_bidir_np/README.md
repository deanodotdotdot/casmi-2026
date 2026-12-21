# Wave 28A (`w28a-massformer-bidir-np`) — Forward Physics Simulator #3 (`MassFormer-Bidir-NP`)

- **Verdict:** **`DROP` (Phase-0 Kill-Gate stop at Epoch 6 / 9,000 steps; saved ~5–7 CU).**
- **Branch:** `w28a-massformer-bidir-np`
- **Track:** Track 2 (Forward-physics `P(X|Y)` generative architectural diversity)
- **GPU Compute:** Colab `NVIDIA L4` (`-s w28a-specfwd-stage1`, `3,580s` = `~2.71 CU` own-VM at `2.73 CU/hr`; total account delta `7.41 CU` included concurrent A100 run; cleanly released & verified `Active assignments: 0`, `Usage rate: 0.00/hr`).
- **Production files untouched:** Zero edits to `pipeline/config.py`, `pipeline/isomer_rank/stage.py`, or any existing production module.

---

## 1. Executive Summary & Scientific Lesson

We built and trained **MassFormer-Bidir-NP** (`pipeline/specfwd_bidir/`, `21,441,164` parameters, pure PyTorch, `weights_only=True`): a 100% stereo-free 6-layer FiLM-conditioned Edge-GINE + Shortest-Path-Distance Graphormer Global Attention + 4,096-bit multi-radius 2D Morgan skip tower feeding a bidirectional `0.05 Da` high-resolution (`40.00..1239.95 Da`, `24,000` bins) forward product-ion + anti-aliased reverse neutral-loss (`15,000` bins) MS/MS decoder.

### What Passed 100% Cleanly
1. **Zero leakage across ALL 5 evaluation cohorts ([`pack_manifest.json`](pack_manifest.json)):** `260,388` unique stereo-free molecules (`247,532` train / `12,856` val) / `1,401,088` real spectra across all 10 pos/neg adducts (`0` CASMI reads, `0` NIST, `0` simulated, `0` `IK14` overlap with `Enveda`, `TIMS Bench`, `Public NP`, `GNPS`, `MetaSci zs 104`, `final_slice_t1.txt`, and `exclude_keys.txt`).
2. **All mechanical, health, invariance, and exposure gates PASSED:**
   - **`pipeline/model_health.py` (local CLI):** **`PASS` (`23/23` modules `>= 0.01`, `min_rel_l2 = 0.1703`, zero clamped scalars, all conditioning embedding rows healthy `2.75..9.07`).**
   - **`P3` invariance:** **`p3_blind_max_abs = 0.0`**, **`p3_stereo_max_abs_diff = 0.0`** (`2,000` stereo candidates checked).
   - **`S0-2` exposure check (`exposure_did_vs_flare_v2` on `102,432` leak-free Phase-0 rows, `0` answer overlap):** **`PASS`** (`train_all mean_dz = -0.0611 z [-0.1145, -0.0073]`, `train_non_e180 = -0.0602 z [-0.1121, -0.0048]` — confirming zero positive exposure bias in generative `P(X|Y)` forward physics simulators!).
   - **Genuine architectural orthogonality:** per-molecule same-formula Spearman correlation on `Enveda 168` is only **`0.6108`** vs `GLACIER v2` and **`0.6125`** vs `FIORA v2`, lifting standalone 75/25 `FIORA v2 + MassFormer` by `+0.01098` on Enveda (`0.45572 -> 0.46670`) and same-formula 3-way `G2+FI+MF(10%)` by `+0.00304` on Enveda and `+0.00283` on TIMS Bench.

### Why It Fired the Phase-0 Kill-Gate (`DROP`)
Despite clean training and zero exposure bias, standalone dense-binned `0.05 Da` isomer ranking trailed subgraph-exact forward simulators by **`0.21–0.34` MRR** at Epoch 6 (`Enveda u16_hybrid = 0.24245 < 0.28` Phase-0 gate vs `FIORA v2 0.45572` and `GLACIER v2 0.57116`; `TIMS Bench = 0.15742` vs `FIORA v2 0.50211`; `Public NP = 0.23944` vs `FIORA v2 0.45691` and `GLACIER v2 0.51677`). Blending it into `combiner_v2`'s forward slot (`stdR == 1.0`, `0%` prior shrinkage) **strictly hurt BOTH `0.501` AND `w22b`** at every weight `w_mf in {0.04, 0.08, 0.12, 0.16}` (`Enveda -0.00397` `0W/2L`, `TIMS Bench -0.00980` `0W/1L`, `Public NP -0.00041..-0.00450`).

**Mechanistic Root Cause:** Both `GLACIER v2` (MAGMA fragmentation DAG) and `FIORA v2` (multi-cut cleavage graph) compute candidate fragment `m/z` values **analytically from exact monoisotopic subgraph masses (`±0.0001 Da`)** and only learn intensities over physically valid fragments of that candidate. A dense `24,000`-bin (`0.05 Da`) MassFormer/NEIMS decoder must predict **exact `0.05 Da` mass-defect bin coordinates AND intensities** from an unconstrained latent bottleneck (`Linear(176 -> 24,000)`), smearing mass across neighboring `0.05 Da` bins and failing to separate same-formula isomers cleanly at high mass resolution (`±10 mDa` timsTOF).

**Bonus Instrumentation Finding:** On missing-CE `TIMS Bench (17)`, conditioning `MassFormer-Bidir-NP` with `[20, 40, 60]` eV energy merging (`mf_u3_hybrid_m204060`) nearly **doubled** MRR (`0.11821 -> 0.23398`, `+0.11577`), and `inst=unknown` beat `e180`-only `timsTOF` on both Enveda (`0.24951` vs `0.24074`) and TIMS Bench (`0.20882` vs `0.11821`).

---

## 2. L4 Phase-0 Training Trajectory ([`train_summary_phase0.json`](train_summary_phase0.json))

| Epoch | Step | `train` loss / cos / ent | `val_non_e180` loss / cos / ent / hyb | `metasci_zs` (`104` mols / `154` specs) cos / ent / hyb | `min_rel_l2` (`23/23`) |
|---:|---:|---|---|---|---:|
| 1 | 1,500 | `0.7722 / 0.2408 / 0.1928` | `0.6633 / 0.3402 / 0.2926 / 0.3164` | `0.4651 / 0.4143 / 0.4397` | `0.0384` (PASS) |
| 2 | 3,000 | `0.6146 / 0.3968 / 0.3477` | `0.5904 / 0.4156 / 0.3697 / 0.3927` | `0.5340 / 0.4854 / 0.5097` | `0.0870` (PASS) |
| 3 | 4,500 | `0.5541 / 0.4584 / 0.4114` | `0.5562 / 0.4508 / 0.4063 / 0.4285` | `0.5538 / 0.5057 / 0.5298` | `0.1201` (PASS) |
| 4 | 6,000 | `0.5167 / 0.4961 / 0.4508` | `0.5367 / 0.4706 / 0.4270 / 0.4488` | `0.5654 / 0.5180 / 0.5417` | `0.1442` (PASS) |
| 5 | 7,500 | `0.4893 / 0.5239 / 0.4799` | `0.5240 / 0.4835 / 0.4407 / 0.4621` | `0.5738 / 0.5271 / 0.5504` | `0.1604` (PASS) |
| **6** | **9,000** | **`0.4680 / 0.5453 / 0.5025`** | **`0.5142 / 0.4933 / 0.4512 / 0.4722`** | **`0.5761 / 0.5290 / 0.5525`** | **`0.1703` (PASS)** |

---

## 3. 100% Leak-Free Phase-0 Evaluation ([`eval_phase0_report.json`](eval_phase0_report.json), [`eval_phase0_full_audit.json`](eval_phase0_full_audit.json))

### A. Standalone MRR@25 (`ep06`) vs Existing Forward Simulators
| Signal | Enveda (`168`) | TIMS Bench (`17`) | Public NP (`843`) |
|---|---:|---:|---:|
| `GLACIER v2` (backfilled) | `0.57116` | `0.29636` | `0.51677` |
| `FIORA v2 (w18b)` `u16_hybrid` | `0.45572` | `0.50211` | `0.45691` |
| **`MassFormer-Bidir-NP` `u16_hybrid` (native)** | **`0.24245`** | **`0.15742`** | **`0.23944`** |
| `MassFormer-Bidir-NP` `u16_entropy` | `0.24093` | `0.15742` | `0.23977` |
| `MassFormer-Bidir-NP` `u16_cosine` | `0.24129` | `0.12743` | `0.23795` |
| `MassFormer-Bidir-NP` `u16_peak_hybrid` (centroid) | `0.23408` | `0.14370` | `0.23801` |
| `MassFormer-Bidir-NP` `u3_inst_unk` | `0.24951` | `0.20882` | `0.21709` |
| `MassFormer-Bidir-NP` `u3_m204060` | `0.24074` | `0.23398` | `0.21070` |

### B. Full-Stack 3-Way Forward-Slot Integration (`stdR == 1.0`, `0%` prior shrinkage)
| Stack | `w_mf` | Enveda (`168`) `noref` (`W/L`) | Enveda (`168`) `twins` (`W/L`) | TIMS Bench (`17`) `noref` (`W/L`) | Public NP (`843`) `noref` (`W/L`) |
|---|---:|---:|---:|---:|---:|
| `0.501` (`base_0501`) | `0.04` | `-0.00397` (`0W/2L`) | `-0.00099` (`0W/1L`) | `-0.00980` (`0W/1L`) | `-0.00041` (`17W/11L`) |
| `0.501` (`base_0501`) | `0.08` | `-0.00397` (`0W/2L`) | `-0.00099` (`0W/1L`) | `-0.00980` (`0W/1L`) | `-0.00163` (`28W/21L`) |
| `0.501` (`base_0501`) | `0.12` | `-0.00445` (`1W/2L`) | `-0.00148` (`1W/1L`) | `-0.00980` (`0W/1L`) | `-0.00336` (`35W/27L`) |
| `w22b` | `0.04` | `-0.00397` (`0W/2L`) | `-0.00694` (`0W/3L`) | `-0.00980` (`0W/1L`) | `-0.00041` (`17W/11L`) |
| `w22b` | `0.08` | `-0.00397` (`0W/2L`) | `-0.00694` (`0W/3L`) | `-0.00980` (`0W/1L`) | `-0.00163` (`28W/21L`) |

## 4. Rule for Future Forward Architectures
Do **not** build dense `m/z`-binned (`0.05 Da`) spectrum predictors (`MassFormer`/`NEIMS`-style) for high-resolution timsTOF isomer reranking; any new forward physics architecture #3 must compute candidate fragment `m/z` values **analytically from candidate subgraphs or subformulas** (e.g., subformula-tree / rearrangement-graph simulators like FraGNNet/SCARF-exact/ICEBERG-formula) so mass-defect fidelity matches `GLACIER v2` and `FIORA v2`.
