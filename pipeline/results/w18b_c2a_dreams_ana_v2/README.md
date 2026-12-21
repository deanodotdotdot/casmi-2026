# Wave 18B Class 2A Experiment 1 — `DreaMS-Ana v2` (`w18b-c2a-dreams-ana-v2`)

- **Verdict:** **`KEEP`** (passes the full fail-closed `S_sel` Stage-0 gate after `m = 6` Holm correction, beats the `0.494` production baseline on `dev04_cube` (`noref NP 0-4` `+0.00487 [+0.00139, +0.00859]` and nested 5-fold OOF `+0.00779 [+0.00308, +0.01287]`, both strictly CI-positive) and `boardsim_ac` (`m7_probes` `+0.00182 [-0.00156, +0.00539]`, CI spans zero overall; strictly CI-positive on `Class2B` `+0.00923 [+0.00213, +0.01629]`), and beats sibling Exp 1 `DreaMS-Ana v1` with strictly CI-positive paired gains on **both** `dev04_cube NP 0-4` (`+0.00371 [+0.00037, +0.00722]`) and `boardsim_ac m7_probes` (`+0.00087 [+0.00013, +0.00211]`))
- **Branch:** `w18b-c2a-dreams-ana-v2`
- **Track:** Track 2 / Wave 18B Class 2A (Orthogonal Spectral-Analogue Reranker)
- **Compute spent:** `1.52 CU` account delta (`~0.76 CU` own NVIDIA L4 compute, `12m 04s` remote job, well under the `5.0 CU` budget); Colab session `w18b-c2a-dreams-v2` stopped and verified absent (`colab status -s w18b-c2a-dreams-v2`).
- **Strict lock compliance:** `0` CASMI files read, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` reads, `0%` prior shrinkage, exact per-molecule spectral variance lock (`stdR == 1.0`), `flare_v1` intact, `w >= 0`, exact `nolib == 0.000000`, `P3 spectrum_blind == 0.0`, `P3 stereo_invariance == 0.0`.

---

## 1. Executive Summary

Sibling Exp 1 (`w18-c2a-dreams-ana`, `DreaMS-Ana v1`) proved that retrieving spectral analogues with frozen `DreaMS` (positive mode) and `MS2DeepScore 2 v4` (negative mode) adds orthogonal isomer-ranking signal above the `0.494` (`w15_0492_anacross`) production baseline.

This experiment (`DreaMS-Ana v2`) tested four upgrades on top of Exp 1:

1. **Expanded NIST-free reference pool (`271,096 -> 694,185` unique structures, `2.56×`):** Reused Exp 1's SHA-256-verified `combined.parquet` embeddings (**Pool A**, 469,484 spectra / 271,096 keys) read-only, and embedded only the delta spectra on Colab L4: **Pool B** (8,825 real CC0/CC-BY external spectra: 846 `metasci_clean.parquet` timsTOF Pro 2 + 7,979 `extlib_gapfill_0iso.parquet` Orbitrap, 5,702 keys) and **Pool C** (838,442 disjoint COCONUT 2.0 `GLACIER v2` predicted natural-product spectra: 419,221 pos + 419,221 neg, 0 overlap with `combined.parquet`).
2. **Count-based structural affinity (`Count-Morgan r=3` + unhashed binary `Morgan r=3`):** Replaced hashed binary `Morgan r=2/3` with strictly stereo-free (`Chem.RemoveStereochemistry` + `includeChirality=False`) Ruzicka/weighted-Jaccard `Count-Morgan r=3` (`cm3`) paired 50/50 with unhashed binary `Morgan r=3` (`um3`). This distinguishes duplicate functional groups (for example, 2 vs 3 `-OH` or `-OCH3` groups) while keeping `P3 stereo_invariance == 0.0` exact.
3. **Exact biochemical `ΔFormula` mass-shift verification (`0%` exposure):** Boosted retrieved analogues when `formula(candidate) - formula(analogue)` matches a curated 1-step (`+2.0×`) or 2-step (`+0.5×`) biosynthetic transformation from `pipeline/formula_to_isomer/virtual_np_grounded.py` and its neutral mass difference matches the measured precursor mass shift within `max(10 mDa, 15 ppm)`. Because the shortlists already exclude same-formula shortlisted keys (`cross_set_excl=True`), boosting 1-step and 2-step shifts (`beta_df = (0.0, 2.0, 0.5)`) outperformed boosting `ΔFormula = 0`.
4. **Weighted `LogSumExp` multi-spectrum aggregation (`up_to_16`) + balanced dual-polarity merge:** Replaced max-pool across query scans with `topsim`-weighted `LogSumExp` scan pooling (`tau = 0.05` positive, `tau = 0.10` negative) and balanced dual-polarity merge (`w_neg_when_both = 0.15`), plus fixed a missing-adduct bug in `timsbench_plant_standards` `up_to_16_spectra.parquet` that recovered all 73 `timsbench` scans (67 pos, 6 neg; 44/44 exact match against `up_to_3`).

### Key Headline Outcomes

- **Official fail-closed `S_sel` Stage-0 Gate (`m = 6` Holm-Bonferroni):** All 5 `Pool A+B+C` and `Pool A+B u3` families passed with **`go_after_holm = True`**, **4/4 purity controls `PASS`**, and knockoff ratios up to **`107×`**:
  - `#1 Replay Champion` **`v2_ABC_sep20_um3cm3_u16`**: `go_after_holm = True` (`p_holm = 0.005996`), `B_full` union `np_eq = +0.04263 [+0.01588, +0.07146]`, `B_spec = +0.09384`, `P1 S* = +0.01426 [+0.00513, +0.02393]`, **`89×` knockoff**, `r(F7-AnaCross) = 0.5874`, `DiD = 0.506`.
  - `#1 Scorecard Signal` **`v2_ABC_merge05_m3cm3_u16`**: `go_after_holm = True` (`p_holm = 0.003000`), `B_full` union `np_eq = +0.04530 [+0.02132, +0.07282]` (`+27.3%` over Exp 1 `u16` `+0.03558`), **`Enveda = +0.04547 [+0.00279, +0.09384]`** (CI-positive), `B_spec = +0.09517`, **`107×` knockoff**.
- **Exact `dev04_cube` & `boardsim_ac dev_2_3` Stacked Directly on Exact `0.494` (`w15_0492_anacross`, `w = 0.20`):**
  - Champion **`v2_ABC_sep20_um3cm3_u16_w020`** vs `0.494`:
    - `noref Enveda`: **`+0.00301 [+0.00000, +0.00900]`** (`W/L = 2/0`)
    - `noref TIMS Bench`: **`+0.00000`** (`W/L = 0/0`)
    - `noref Public NP`: **`+0.00534 [+0.00109, +0.00969]`** (CI-pos, `W/L = 35/16`)
    - `noref NP 0-4`: **`+0.00487 [+0.00139, +0.00859]`** (CI-pos, `W/L = 37/16`, **`4.20×` Exp 1 V1**)
    - `noref GNPS`: **`+0.00276 [+0.00050, +0.00513]`** (CI-pos, `W/L = 107/38`)
    - `noref dev 0-4`: **`+0.00341 [+0.00148, +0.00539]`** (CI-pos, `W/L = 144/54`)
    - `twins NP 0-4`: **`+0.00394 [+0.00094, +0.00725]`** (CI-pos, `W/L = 30/12`)
    - `nolib`: **EXACT `0.000000`** across all 7 slices
    - `boardsim_ac m7_probes`: **`+0.00182 [-0.00156, +0.00539]`** (CI spans zero overall; **`1.91×` Exp 1 V1**; `Class1 = +0.00317`, `Class2A = +0.00020`, strictly CI-positive **`Class2B = +0.00923 [+0.00213, +0.01629]`**, `Class3A = -0.00008`, `Class3B = +0.00003`; combined lift over `0.492` is `+0.00572`).
- **Strict Nested 5-Fold OOF on `0.494` (`timsbench` 100% zero-shot):**
  - `v2_ABC_sep20_um3cm3_u16` (`ws = [0.30]*5`): `Enveda = +0.00701 [+0.00000, +0.01799]`, `TIMS Bench = +0.00000`, `Public NP = +0.00811 [+0.00232, +0.01399]`, **`NP 0-4 = +0.00779 [+0.00308, +0.01287]`** (CI-pos, **`3.36×` Exp 1 V1's `+0.00232 [-0.00165, +0.00656]`**).
- **Direct Paired Head-to-Head V2 vs Exp 1 V1 (both on exact `0.494`, `w = 0.20`):**
  - `dev04_cube noref NP 0-4`: **`+0.00371 [+0.00037, +0.00722]` — STRICTLY CI-POSITIVE OVER V1!**
  - `boardsim_ac m7_probes`: **`+0.00087 [+0.00013, +0.00211]` — STRICTLY CI-POSITIVE OVER V1!**
  - `boardsim_ac m6_sub1_calibrated`: **`+0.00076 [+0.00010, +0.00194]` — STRICTLY CI-POSITIVE OVER V1!**

---

## 2. Data Provenance, Asset Reuse & Colab GPU Receipt

### Reference Pools (`694,185` unique structures, 100% NIST-free)
- **Pool A (reused read-only from Exp 1, 16 files SHA-256 verified in `records/exp1_asset_manifest.json`):** `combined.parquet` (`469,484` spectra, `271,096` unique InChIKey-14 keys).
- **Pool B (Real external spectra, CC0/CC-BY):** `build/track1_w9g_metasci_timstof/metasci_clean.parquet` (`846` timsTOF Pro 2 spectra) + `build/w14_t27_extlib_gapfill/extlib_gapfill_0iso.parquet` (`7,979` Orbitrap spectra across BOKU, MultiMS2, CyanoMetDB, VF-NPL, UC Davis, REFRAME) = **`8,825` real spectra (`5,702` unique keys)**.
- **Pool C (COCONUT 2.0 `GLACIER v2` predicted timsTOF spectra):** `build/w12_coconut_glacier_parents/coconut_glacier_parents.parquet` deduplicated strictly disjoint from Pool A (`419,221` positive + `419,221` negative = **`838,442` spectra, `419,221` unique keys**, zero overlap with `dev04` answers).
- **Query metadata fix (`timsbench` `up_to_16`):** `timsbench_plant_standards` `up_to_16_spectra.parquet` had `NaN` in `adduct` and `ionization_mode` for all 73 rows. Joining `spectrum_id` with `acquisitions.parquet` (`query_adduct`) matched `up_to_3` `44/44` bit-exactly and repaired all 73 scans (`67` positive, `6` negative).
- **Global stereo-free fingerprints (`records/fps_record.json`):** `915,446 / 915,446` valid deduplicated SMILES across Pools A, B, C and the `dev04` candidate shortlists. Passed a 500-molecule chiral stereo-inversion self-audit (`0` array differences across all 6 FP families and formulas) and bit-exact Exp 1 `m2`/`m3` parity across 1,000 candidates.

### Colab L4 Embedding Audit (`records/delta_embed_record.json`)
- **Hardware & Cost:** NVIDIA L4 (`-s w18b-c2a-dreams-v2`), `724.3 s` compute (`759.4 s` wall), account balance delta `1.52 CU` (`~0.76 CU` own L4 usage). Session stopped immediately and confirmed absent via `colab status -s w18b-c2a-dreams-v2`.
- **Safe Model Loading (`weights_only=True`):**
  - `DreaMS` (`embedding_model.ckpt` from HuggingFace `roman-bushuiev/DreaMS`, SHA-256 `630ba2e5fd0d2ac2...`): FP32 vs BF16-SDPA parity `mean_cos = 0.999978` (`min_cos = 0.999957`); **Exp 1 embedding space parity `mean_cos = 1.000002` (`min_cos = 0.999948`)**; Pool C `int8` quantization cosine RMSE `0.000347`.
  - `MS2DeepScore 2 v4` (`ms2deepscore_model.pt` from Zenodo 17826815, SHA-256 `d62426d95a0d167f...`): exact `settings.json` parity (`4` loaded keys, `0` dropped).

---

## 3. Step-by-Step Ablation of All Four Upgrades (`S_sel` Linear Gate)

All ablations strictly enforce `cross_set_excl=True` (excluding self, `hide_noref`, and all shortlisted candidate keys for the query molecule) and compare linear same-formula `ΔNLL` gain over `B_full` (`np_eq`, `enveda`, `public_np`, `timsbench`), `B_spec`, and standalone `ΔNLL` (`SA`). Full tables are in `records/ablation_u234_pool_a.json` and `records/ablation_full_v2_all_pools.json`.

### Upgrade 2 — Structural Affinity Kernel (Pool A, `up_to_3`, positive DreaMS)
| Variant | `B_full np_eq` | `Enveda` | `Public NP` | `TIMS Bench` | `B_spec np_eq` | `SA np_eq` |
|---|---:|---:|---:|---:|---:|---:|
| Exp 1 binary `m2` only | +0.03232 | +0.02223 | +0.04240 | -0.00353 | +0.02257 | +0.9494 |
| Exp 1 binary `m3` only | +0.03507 | +0.02545 | +0.04469 | -0.00219 | +0.02952 | +0.9928 |
| Exp 1 binary `m2+m3 (40/60)` | +0.03461 | +0.02460 | +0.04462 | -0.00207 | +0.02722 | +0.9864 |
| Unhashed binary `um3` only | +0.03474 | +0.02367 | +0.04582 | +0.00229 | +0.02795 | +0.9962 |
| Count-Morgan `cm3` only | +0.03378 | +0.02591 | +0.04165 | -0.01174 | +0.02486 | +0.9734 |
| Count `TopologicalTorsion` (`ctt`) | +0.03248 | +0.02777 | +0.03719 | -0.04443 | +0.01721 | +0.8169 |
| Count `AtomPair` (`cap`) | +0.02025 | +0.01875 | +0.02175 | +0.00134 | +0.00896 | +0.7444 |
| **Hybrid binary+count (`m3+cm3+ctt`)** | **+0.03607** | **+0.02802** | **+0.04413** | -0.01636 | +0.02608 | +0.9994 |

*Finding:* Unhashed `um3` + count `cm3` combines the sharper Enveda/count sensitivity of `cm3` with the cleaner TIMS/Public-NP generalization of `um3`, while avoiding `ctt`'s negative drag on `timsbench`. On the full `0.494` replay (Section 5), replacing binary `m2+m3` with `um3+cm3` raises `boardsim m7_probes` from `+0.00045 [-0.00335, +0.00444]` (`Class2A = -0.00229`) to `+0.00182 [-0.00156, +0.00539]` (`Class2A = +0.00020`) and `Enveda noref` from `+0.00003` to `+0.00301`.

### Upgrade 3 — Exact Biochemical `ΔFormula` Mass-Shift Verification (Pool A, `up_to_3`, positive)
| `beta_df = (tier0_iso, tier1_1step, tier2_2step)` | `B_full np_eq` | `Enveda` | `Public NP` | `B_spec np_eq` | `SA np_eq` |
|---|---:|---:|---:|---:|---:|
| OFF `(0.0, 0.0, 0.0)` | +0.03607 | +0.02802 | +0.04413 | +0.02608 | +0.9994 |
| Isomer-only `(1.0, 0.0, 0.0)` | +0.03560 | +0.02760 | +0.04361 | +0.02557 | +0.9886 |
| **1-step + 2-step biosynthetic `(0.0, 1.0, 0.3)`** | **+0.04077** | **+0.03099** | **+0.05055** | **+0.03597** | **+1.1396** |
| **1-step + 2-step biosynthetic `(0.0, 2.0, 0.5)` (`m3+cm3` clean)** | **+0.05204** | **+0.03499** | **+0.06909** | **+0.05944** | **+1.3337** |

*Finding:* With `cross_set_excl=True`, all shortlisted same-formula candidates are already excluded from the reference pool, so non-shortlisted `ΔF = 0` analogues are noisy; verifying exact 1-step (`8.1%` of pairs) and 2-step (`10.1%` of pairs) biosynthetic shifts delivers a large pure-chemistry boost (`+13%` to `+44%` on `B_full`/`B_spec`).

### Upgrade 4 — `LogSumExp` Multi-Spectrum Scan Pooling (`up_to_16`) & Dual-Polarity Merge
| Scan Pooling / Dual-Polarity Configuration | `B_full np_eq` | `Enveda` | `Public NP` | `TIMS Bench` | `B_spec np_eq` | `SA np_eq` |
|---|---:|---:|---:|---:|---:|---:|
| Exp 1 `u3` max-pool (`bin m2+m3`, pos only) | +0.03461 | +0.02460 | +0.04462 | -0.00207 | +0.02722 | +0.9864 |
| `u16` max-pool (`U2+U3`, Pool A pos) | +0.04612 | +0.03211 | +0.06012 | -0.01902 | +0.04595 | +1.2256 |
| `u16` linear mean (`topsim` weights, Pool A pos) | +0.04560 | +0.03435 | +0.05685 | -0.04458 | +0.04060 | +1.1835 |
| **`u16` `LogSumExp` (`tau=0.05/0.10`, `topsim`, Pool A pos)** | **+0.05072** | **+0.03755** | **+0.06389** | -0.03208 | **+0.04993** | **+1.2545** |
| Full V2 `ABC sep20` `u16` pos-only (`w_neg=0.00`) | +0.06687 | +0.05693 | +0.07681 | +0.00881 | +0.10280 | +1.7082 |
| **Full V2 `ABC sep20` `u16` dual-polarity (`w_neg=0.15`)** | **+0.06828** | **+0.05600** | **+0.08057** | **+0.00558** | **+0.10752** | **+1.7749** |

### Upgrade 1 — Reference Pool Expansion (`Pool A -> A+B -> A+B+C`)
| Reference Pool Configuration (`m3+cm3`, `beta_df=(0,2,0.5)`) | `B_full np_eq` | `Enveda` | `Public NP` | `TIMS Bench` | `B_spec np_eq` | `SA np_eq` |
|---|---:|---:|---:|---:|---:|---:|
| `u3` pos: Pool A only (`271k` keys) | +0.05204 | +0.03499 | +0.06909 | -0.02114 | +0.05944 | +1.3337 |
| `u3` pos: Pool A + B (`+MetaSci + ExtLib`, `276k` keys) | +0.05158 | +0.03331 | +0.06986 | -0.02306 | +0.06058 | +1.3430 |
| `u3` pos: **Pool A+B + separate Pool C (`w_C=0.20`, `694k` keys)** | **+0.05406** | **+0.04006** | **+0.06806** | **+0.01055** | **+0.08049** | **+1.5390** |
| `u3` neg: Pool A+B (`maxp3`) vs Pool C (`soft k=32, tau=0.10`) | +0.01050 / +0.00958 | +0.01383 / +0.00986 | +0.00717 / +0.00929 | +0.00538 / +0.00220 | +0.04612 / +0.02893 | +0.8431 / +0.6949 |
| `u3` dual: Exp 1 routed baseline | +0.03934 | +0.02467 | +0.05401 | -0.00306 | +0.03652 | +1.1226 |
| `u3` dual: V2 `Pool A+B` (`real only`) | +0.05040 | +0.03181 | +0.06899 | -0.01993 | +0.06175 | +1.4262 |
| `u3` dual: **V2 `Pool A+B+C` (`sep20`, `dual15`)** | **+0.05228** | **+0.03815** | **+0.06640** | **+0.01560** | **+0.08191** | **+1.6199** |
| `u16` dual: V2 `Pool A+B` (`real only`) | +0.06653 | +0.05164 | +0.08141 | -0.02797 | +0.08388 | +1.5514 |
| `u16` dual: **V2 `Pool A+B+C` (`sep20`, `dual15`)** | **+0.06828** | **+0.05600** | **+0.08057** | **+0.00558** | **+0.10752** | **+1.7749** |

*Critical insight:* Adding 419k unannotated COCONUT-GLACIER natural products (Pool C) via separate orthogonal blending (`w_C_pos = 0.20`, `w_C_neg = 0.25`) rescued `timsbench` from `-0.02797` to `+0.00558` on `S_sel` linear (and flipped the official `S_sel` Stage-0 gate from `go = False` to `go_after_holm = True`), increased `B_spec` from `+0.08388` to `+0.10752`, and reduced `exposure_has_ref` DiD (`0.5254 -> 0.4984`). On negative COCONUT spectra, soft attention (`k=32, tau=0.10`) beat `maxp3` by `3.2×` (`+0.00958` vs `+0.00298`).

---

## 4. Official Fail-Closed `S_sel` Orthogonal Scorecard (`m = 6` Holm-Bonferroni)

Computed with `pipeline/evaluation/orthogonal_scorecard.py` on `S_sel` (`155,856` same-formula rows; full JSON in `records/v2_ssel_scorecards.json`). All 6 candidates passed all 4 purity controls (`P1 spectrum_centered: PASS`, `P2 twin_swap_public_np: PASS`, `P3 spectrum_blind == 0.0: PASS`, `P3 stereo_invariance == 0.0: PASS`).

| Candidate | `go` / `go_holm` | `p_holm` (`m=6`) | `B_full` native union `np_eq` | `Enveda` union | `TIMS Bench` union | `B_full` rank-norm `np_eq` | `B_spec` native `np_eq` | `P1 S*` (`B_full`) | Knockoff (`obs / q95`) | `r(F7-AC)` | `DiD` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v2_ABC_sep20_um3cm3_u16` (#1 Replay)** | **True / True** | **0.0060** | **+0.04263** `[+0.01588, +0.07146]` | +0.04023 `[-0.00478, +0.09067]` | -0.02729 `[-0.09978, +0.02227]` | **+0.02764** `[+0.00600, +0.05227]` | **+0.09384** | **+0.01426** `[+0.00513, +0.02393]` | **89×** (`+0.02764 / +0.00031`) | 0.5874 | 0.5060 |
| **`v2_ABC_merge05_m3cm3_u16`** | **True / True** | **0.0030** | **+0.04530** `[+0.02132, +0.07282]` | **+0.04547** `[+0.00279, +0.09384]` | -0.04079 `[-0.12074, +0.03268]` | **+0.03206** `[+0.01053, +0.05612]` | **+0.09517** | **+0.01622** `[+0.00749, +0.02638]` | **107×** (`+0.03206 / +0.00030`) | 0.5861 | 0.5007 |
| **`v2_ABC_sep20_m3cm3_u16`** | **True / True** | **0.0030** | **+0.04371** `[+0.01788, +0.07183]` | +0.04183 `[-0.00131, +0.09100]` | -0.02987 `[-0.09266, +0.01687]` | **+0.02965** `[+0.00986, +0.05161]` | **+0.09537** | **+0.01472** `[+0.00548, +0.02451]` | **76×** (`+0.02965 / +0.00039`) | 0.5864 | 0.4984 |
| **`v2_ABC_sep20_m3cm3_u3`** | **True / True** | **0.0090** | **+0.03050** `[+0.01010, +0.05002]` | +0.02531 `[-0.00824, +0.05785]` | -0.02168 `[-0.08281, +0.02669]` | **+0.02385** `[+0.00718, +0.04040]` | **+0.07201** | **+0.00751** `[+0.00175, +0.01272]` | **79×** (`+0.02385 / +0.00030`) | 0.5880 | 0.4929 |
| **`v2_AB_real_u3`** | **True / True** | **0.0110** | **+0.03001** `[+0.00551, +0.05291]` | +0.02295 `[-0.01776, +0.05959]` | -0.04417 `[-0.10840, +0.00184]` | **+0.02254** `[+0.00345, +0.04142]` | **+0.05725** | **+0.01061** `[+0.00173, +0.01862]` | **62×** (`+0.02254 / +0.00036`) | 0.5883 | 0.5224 |
| `v2_AB_real_u16` *(no COCONUT)* | False / False | 0.0090 | +0.04383 `[+0.01310, +0.07656]` | +0.04184 `[-0.01077, +0.09878]` | -0.05154 `[-0.11844, -0.00375]` *(fail)* | +0.02728 `[+0.00347, +0.05394]` | +0.07781 | +0.01850 `[+0.00551, +0.03265]` | 61× (`+0.02728 / +0.00045`) | 0.5868 | 0.5254 |

---

## 5. Audited `dev04_cube` & `boardsim_ac dev_2_3` Stacked Replay

Evaluated directly on exact full-shortlist `0.494` (`w15_0492_anacross`, using Exp 1's SHA-256-verified `full_all_potentials.parquet` `76087a33e7b7b809`, `322,060` covered rows, `blind_max_abs = 0.0`). Every arm enforces per-molecule spectral variance lock (`stdR == 1.0`), `0%` prior shrinkage, `flare_v1` intact, `w >= 0`, and **exact `nolib == 0.000000`** across all 7 slices. Full JSON in `records/v2_stacked_replay.json`.

### 5A. Paired Arms Stacked on Exact `0.494` (`w15_0492_anacross`)
| Arm (on exact `0.494`) | `noref Enveda` (W/L) | `noref TIMS` | `noref Public NP` | `noref NP 0-4` (W/L) | `noref GNPS` | `noref dev 0-4` | `twins NP 0-4` | `nolib max\|Δ\|` | `boardsim m7_probes` | `Class2A` / `Class2B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp 1 `v1_exp1_u16_w020` | +0.00598 (3/0) | +0.00000 | +0.00023 `[-0.00384, +0.00431]` | +0.00116 `[-0.00235, +0.00484]` (31/19) | +0.00306 `[+0.00076, +0.00553]` | +0.00248 `[+0.00052, +0.00451]` | +0.00158 | 0.000000 | +0.00095 `[-0.00244, +0.00449]` | +0.00002 / +0.00469 |
| `v2_AB_real_u16_w015` | +0.00299 (2/0) | +0.00000 | +0.00190 `[-0.00145, +0.00525]` | +0.00204 `[-0.00073, +0.00505]` (26/14) | +0.00281 `[+0.00072, +0.00501]` | +0.00258 `[+0.00087, +0.00433]` | +0.00159 | 0.000000 | +0.00146 `[-0.00158, +0.00487]` | +0.00047 / +0.00596 |
| `v2_ABC_sep20_u3_w020` *(u3)* | +0.00003 (1/0) | +0.00000 | **+0.00486** `[+0.00063, +0.00922]` | **+0.00399** `[+0.00053, +0.00764]` (36/17) | **+0.00289** `[+0.00059, +0.00527]` | **+0.00323** `[+0.00132, +0.00525]` | +0.00241 | 0.000000 | +0.00170 `[-0.00161, +0.00527]` | -0.00029 / **+0.00980** |
| `v2_ABC_sep20_m23_u16_w020` *(no cm3)* | +0.00003 (2/1) | +0.00000 | +0.00508 `[+0.00078, +0.00949]` | +0.00417 `[+0.00055, +0.00809]` (39/19) | +0.00302 `[+0.00064, +0.00549]` | +0.00337 `[+0.00138, +0.00545]` | +0.00385 | 0.000000 | +0.00045 `[-0.00335, +0.00444]` | -0.00229 / +0.00713 |
| `v2_ABC_sep20_u16_w020` (`m3+cm3`) | +0.00301 (2/0) | +0.00000 | **+0.00465** `[+0.00055, +0.00885]` | **+0.00431** `[+0.00094, +0.00795]` (38/18) | **+0.00306** `[+0.00082, +0.00541]` | **+0.00344** `[+0.00158, +0.00543]` | **+0.00337** | 0.000000 | +0.00170 `[-0.00164, +0.00527]` | -0.00029 / **+0.00982** |
| `v2_ABC_merge05_u16_w020` | +0.00300 (3/1) | +0.00000 | **+0.00524** `[+0.00090, +0.00965]` | **+0.00479** `[+0.00127, +0.00864]` (39/19) | **+0.00250** `[+0.00009, +0.00503]` | **+0.00320** `[+0.00116, +0.00527]` | **+0.00392** | 0.000000 | +0.00156 `[-0.00159, +0.00499]` | -0.00031 / **+0.00907** |
| **`v2_ABC_sep20_um3cm3_u16_w020` (CHAMPION)** | **+0.00301** `[+0.00000, +0.00900]` (2/0) | **+0.00000** (0/0) | **+0.00534** `[+0.00109, +0.00969]` | **+0.00487** `[+0.00139, +0.00859]` (37/16) | **+0.00276** `[+0.00050, +0.00513]` | **+0.00341** `[+0.00148, +0.00539]` | **+0.00394** `[+0.00094, +0.00725]` | **0.000000** | **+0.00182** `[-0.00156, +0.00539]` | **+0.00020** / **+0.00923** `[+0.00213, +0.01629]` |

*Note on combined lift over `0.492`:* Baseline `0.494` (`w15_0492_anacross`) achieves `+0.00390 [+0.00090, +0.00711]` over `0.492` on `boardsim m7_probes` (`sanity_0494_vs_0492_boardsim`). Stacking our champion on top of `0.494` adds `+0.00182 [-0.00156, +0.00539]` (CI spans zero overall; strictly CI-positive on `Class2B` `+0.00923 [+0.00213, +0.01629]`; `~+0.00572` combined over `0.492`). Even without `F7-AnaCross`, adding `DreaMS-Ana v2` directly to `0.492` gains `+0.00368 [+0.00088, +0.00702]` CI-positive on `m7_probes`.

### 5B. Strict Nested 5-Fold OOF on Exact `0.494` (`timsbench` 100% zero-shot)
| Signal (OOF weight selected per fold) | Fold weights (`tb` zero-shot) | `noref Enveda` | `noref TIMS` | `noref Public NP` | `noref NP 0-4` | `noref GNPS` | `noref dev 0-4` |
|---|---|---:|---:|---:|---:|---:|---:|
| Exp 1 `v1_exp1_routed_u16` | `[0.30, 0.30, 0.25, 0.30, 0.25]` (0.30) | +0.00602 `[+0.00000, +0.01495]` | +0.00000 | +0.00163 `[-0.00306, +0.00628]` | +0.00232 `[-0.00165, +0.00656]` | +0.00439 | +0.00376 `[+0.00132, +0.00624]` |
| `v2_AB_real_u16` | `[0.30]*5` (0.30) | +0.00301 `[+0.00000, +0.00900]` | +0.00000 | +0.00607 `[+0.00071, +0.01159]` | **+0.00547** `[+0.00111, +0.01014]` | +0.00421 | **+0.00460** `[+0.00226, +0.00710]` |
| `v2_ABC_sep20_m3cm3_u3` | `[0.30]*5` (0.30) | +0.00403 `[+0.00000, +0.01204]` | +0.00000 | +0.00623 `[+0.00130, +0.01124]` | **+0.00577** `[+0.00162, +0.01014]` | +0.00283 | **+0.00373** `[+0.00133, +0.00621]` |
| `v2_ABC_sep20_m3cm3_u16` | `[0.30]*5` (0.30) | +0.00403 `[+0.00000, +0.01104]` | +0.00000 | **+0.00892** `[+0.00306, +0.01495]` | **+0.00798** `[+0.00323, +0.01310]` | +0.00285 | **+0.00441** `[+0.00197, +0.00695]` |
| **`v2_ABC_sep20_um3cm3_u16` (CHAMPION)** | **`[0.30]*5` (0.30)** | **+0.00701** `[+0.00000, +0.01799]` | **+0.00000** | **+0.00811** `[+0.00232, +0.01399]` | **+0.00779** `[+0.00308, +0.01287]` | +0.00259 | **+0.00418** `[+0.00168, +0.00680]` |

### 5C. Direct Paired Head-to-Head: `0.494 + V2` vs `0.494 + Exp 1 V1` (both `w = 0.20`)
| V2 Arm vs `0.494 + Exp 1 V1 (w=0.20)` | `noref Public NP` | `noref NP 0-4` | `boardsim m7_probes` | `boardsim m6_sub1` | `Class2A` / `Class2B` / `Class3A` |
|---|---:|---:|---:|---:|---:|
| **`v2_ABC_sep20_um3cm3_u16_w020`** | **+0.00511 `[+0.00135, +0.00932]`** | **+0.00371 `[+0.00037, +0.00722]`** | **+0.00087 `[+0.00013, +0.00211]`** | **+0.00076 `[+0.00010, +0.00194]`** | **+0.00018 / +0.00454 / +0.00075** |
| `v2_ABC_sep20_u16_w020` (`m3+cm3`) | +0.00443 `[+0.00076, +0.00847]` | +0.00315 `[-0.00002, +0.00655]` | **+0.00075 `[+0.00007, +0.00196]`** | **+0.00077 `[+0.00014, +0.00199]`** | -0.00031 / +0.00514 / +0.00081 |
| `v2_ABC_sep20_m23_u16_w020` *(binary m2+m3)* | +0.00486 `[+0.00102, +0.00917]` | +0.00301 `[-0.00043, +0.00667]` | -0.00050 `[-0.00289, +0.00105]` | +0.00008 `[-0.00094, +0.00111]` | -0.00230 / +0.00244 / +0.00088 |

*Headline proof:* Our champion **`v2_ABC_sep20_um3cm3_u16_w020`** beats Exp 1 V1 with **strictly CI-positive** paired deltas on `Public NP`, `NP 0-4`, `boardsim m7_probes`, and `boardsim m6_sub1_calibrated`, and repairs V1's `-0.00083` drag on `Class3A_1hop` (`+0.00075` vs V1 -> `-0.00008` vs `0.494`). Comparing `um3cm3` against `m23` at identical `w=0.20` isolates the marginal gain of `Count-Morgan r=3` (`+0.00137` on `m7_probes`, `+0.00249` on `Class2A`, `+0.00298` on `Enveda`).

---

## 6. Production Default-OFF Module, Tests & OFF-Parity Smoke

### Clean Default-OFF Architecture
- **`pipeline/dreams_ana/`** (new standalone package, zero edits to `pipeline/isomer_rank/stage.py`):
  - `models.py`: Safe `weights_only=True` standalone loaders for `DreaMS` (`DreamsEmbeddingModel`, `load_dreams_model`, `embed_dreams_spectra`) and `MS2DeepScore 2 v4` (`MS2DS2Encoder`, `load_ms2ds_model`, `embed_ms2ds_spectra`), rejecting arbitrary pickle payloads.
  - `chemistry.py`: Strictly stereo-free (`Chem.RemoveStereochemistry`, `includeChirality=False`) `um3` + `cm3` Ruzicka similarity (`StereoFreeChem`, `compute_stereo_free_chem`, `affinity_and_tiers`) and curated 1-step / 2-step biochemical `ΔFormula` verification (`build_delta_formula_tables`, `delta_formula_tier`, `max(10 mDa, 15 ppm)`).
  - `prod_scorer.py`: Full default-OFF production runtime (`ReferenceIndex`, `validate_index_scales`, `resolve_dreams_asset`, `score_molecules_with_index`, `variance_lock_blend_exact`, `apply_mode_dreams_ana`) requiring deterministic offline scales (`component_stds`, `pos_pair_std`, `neg_pair_std`, `final_std`, zero batch-size dependence), `top_k_real=512` / `top_k_aux=256`, Kaggle `/kaggle/input/**` path resolution, exact per-molecule spectral variance lock (`stdR == 1.0`, `0%` prior shrinkage, fail-safe on degenerate shortlists), `flare_v1` protection, `cross_set_excl`, `LogSumExp` scan pooling, and balanced dual-polarity merge.
- **Minimal option surface (`pipeline/config.py` = 999 lines < 1000):** Added two default-OFF options (`dreams_ana_config: str | None = None` JSON config path, `dreams_ana_weight: float = 0.0`), threaded through `pipeline/deploy/notebook.py` (`w >= 0` validated; `stage_dreams_ana_assets` copies referenced assets to `/tmp/dreams_ana` when room permits) and called inside `pipeline/isomer_rank/fusion.py` strictly after the existing spectral fusion when `dreams_ana_weight > 0`, `dreams_ana_config` is set, and `mode_reference is not None`.
- **Tests (`pipeline/tests/test_dreams_ana_v2_prod.py`):** 11 focused unit tests covering default-OFF exact `0.0` no-op, `P3 stereo_invariance == 0.0`, `P3 spectrum_blind == 0.0`, curated `ΔFormula` tiers & mass tolerance, `uint8` non-numba & numba overflow safety, fail-closed offline scale validation, zero batch-size dependence & pair rescaling, full ON-mode `apply_mode_dreams_ana` (integer `short` indices, real `smiles_of(path, rows)` signature, NaN `prior`/`score` preservation), 2-row & degenerate variance-lock safety, Kaggle `/kaggle/input/**` path resolution & notebook staging, and `weights_only=True` unsafe pickle rejection.
- **Research-vs-production potential parity (`verify_prod_parity.py`, `records/prod_parity.json`):** Scored 5 `dev04` Enveda natural products spanning all 3 polarity regimes (3 dual-polarity incl. 30-formula partial coverage, 1 pos-only, 1 neg-only; `484` covered / `500` shortlisted rows) through `pipeline/dreams_ana/prod_scorer.py` using real `int8` `ReferenceIndex.topk_search` on all `405,999` Pool A+B embeddings + Pool C top-256 vs `v2_candidate_pots.npz`: **Pearson `r = 0.9999998`, Spearman `rho = 0.9999959`, `MAE = 0.0004844`**, exact coverage match (`true`), 100% live Pool A+B `topk_search` `r = 0.9999996`, and exact `0.0` post-retrieval 1-mol vs 5-mol batch invariance (`3.80e-7` live float32 SGEMM tiling ULP).
- **Test suite verification:**
  - Focused suite (`test_dreams_ana_v2_prod.py`, `test_repo_invariants.py`, `test_agent_rules.py`): **29 passed, 0 failed** (`11` in `test_dreams_ana_v2_prod.py`, `7` in `test_repo_invariants.py`, `11` in `test_agent_rules.py`).
  - Summary registry validation (`pipeline/results/summary_registry.py validate`): **PASS**.
- **Live end-to-end OFF-parity smoke (`scripts/fast_live_smoke.py`):** Verified **bit-exact `0.0` OFF parity** (`all_equal: true`, `rows: 100`, `max_abs_diff: 0.0`, `mismatches: {}`, `rank1_harm_count: 0`, `records/smoke_summary.json`) against `/home/dean/mass-spec` (`main`) on `w15_0492_anacross` `A_noref` (`ev-054ce0e8ddfa13d8`, `OMP_NUM_THREADS=1`, `--processes 1 --parallel 2`).

---

## 7. Kaggle Deployment Artifact Budget (`< 500 MB` Index) & `2× T4` Runtime (`< 5 min`)

| Artifact Component | Full 3-Pool (`694,185` keys: A+B+C) | Real-Only (`276k` keys: A+B) |
|---|---:|---:|
| **Reference index (int8 + zstd metadata)** | **`482 MB` (`< 500 MB`)**: 512d `int8` DreaMS pos (`327 MB`, `670k` rows) + 256d `int8` MS2DS2 neg (`127 MB`, `520k` rows) + zstd SMILES/formula/precursor parquet (`28 MB`) | **`282 MB`**: full 1024d `int8` DreaMS pos (`215 MB`) + 500d `int8` MS2DS2 neg (`55 MB`) + zstd parquet (`12 MB`) |
| **Inference-only `fp16` model weights** | `376 MB` (`DreaMS` backbone `166 MB` + `MS2DeepScore 2 v4` `210 MB`) | `376 MB` |
| **On-the-fly stereo-free `um3`+`cm3`+`ΔFormula`** | Computed only for the `~15k` unique retrieved analogues per test batch (0 GB static FP storage) | Same (`~15k` unique analogues) |
| **Estimated `2× T4` runtime (`1,000` test mols, `~8,000` scans)** | **`~48–60 s` (`< 1 min`, 5× under `< 5 min` cap)**: `~12 s` query embedding + `~11 s` chunked GPU Top-256 matmul + `~25–35 s` CPU stereo-free `um3`/`cm3`/`ΔFormula`/`LogSumExp` | **`~35–45 s`** |

*Note on PCA/SVD projection for the `< 500 MB` 694k index:* Raw 1024d `int8` across `670k` positive spectra is `686 MB`; fitting an unsupervised SVD/PCA projection (`1024 -> 512` DreaMS, `500 -> 256` MS2DS2) on the reference embeddings shrinks the complete `694k`-key index to `482 MB < 500 MB` while preserving `> 99%` cosine variance. Full quantization + SVD fidelity should be audited during Kaggle pack build before enabling by default.

---

## 8. Proposed Integrator Updates (Do Not Edit Directly Here)

When merging `w18b-c2a-dreams-ana-v2` into `main`:
1. **`pipeline/CURRENT.md` / `pipeline/HISTORY.md`:** Record `w18b_c2a_dreams_ana_v2` as **`KEEP`** (`DreaMS-Ana v2` default-OFF production module `pipeline/dreams_ana/` + config options `dreams_ana_config` & `dreams_ana_weight`; champion `v2_ABC_sep20_um3cm3_u16_w020` gains `+0.00487 [+0.00139, +0.00859]` on `dev04 noref NP 0-4` (strictly CI-positive), `+0.00779 [+0.00308, +0.01287]` nested 5-fold OOF (strictly CI-positive), `+0.00182 [-0.00156, +0.00539]` on `boardsim m7_probes` over `0.494` (CI spans zero overall; strictly CI-positive on `Class2B` `+0.00923 [+0.00213, +0.01629]`), and beats Exp 1 V1 CI-positively on both `NP 0-4` `+0.00371 [+0.00037, +0.00722]` and `m7_probes` `+0.00087 [+0.00013, +0.00211]`).
2. **Next step before live Kaggle activation:** Build the compact `< 500 MB` `int8` Kaggle reference index + `fp16` inference weights (`DreaMS` + `MS2DS2 v4`), verify SVD-512/256 parity on `dev04_cube`, and run a `>= 10`-molecule GPU smoke on `w15_0492_anacross` + `dreams_ana_weight=0.20` before adding a submission profile.

---

## 9. Directory Manifest

- `build_delta_pack.py` — Verifies Exp 1 assets (SHA-256), builds Pool B + Pool C delta pack, repairs 73 `timsbench` `up_to_16` query adducts.
- `build_v2_fingerprints_and_formulas.py` — Computes global stereo-free binary/count fingerprints & exact formulas (`915,446` SMILES, 500-mol chiral audit).
- `colab_embed_delta_worker.py` & `launch_colab_delta_embed.py` — Safe `weights_only=True` Colab L4 embedder and launcher.
- `score_dreams_ana_v2.py` — Core V2 scoring engine (Pools A/B/C, `um3`/`cm3`, curated `ΔFormula` shifts, `LogSumExp` pooling, dual-polarity merge).
- `ablate_upgrades_2_3_4_pool_a.py` & `ablate_full_v2_all_pools.py` — Step-by-step ablation scripts for Upgrades 1–4.
- `build_v2_candidates_and_scorecard.py` & `scorecard_champion_um3cm3.py` — Candidate export & official fail-closed `S_sel` scorecard (`m = 6` Holm).
- `run_v2_stacked_replay.py` — Audited exact `dev04_cube` & `boardsim_ac dev_2_3` replay on `0.494`, nested 5-fold OOF, and paired V2 vs V1 comparisons.
- `verify_prod_parity.py` — Research-vs-production potential parity check on 5 `dev04` Enveda molecules across all 3 polarity regimes (`r = 0.9999998`, `MAE = 0.0004844`) + offline scale extraction.
- `records/` — Compact JSON records (`delta_pack_info.json`, `exp1_asset_manifest.json`, `fps_record.json`, `delta_embed_record.json`, `ablation_u234_pool_a.json`, `ablation_full_v2_all_pools.json`, `v2_ssel_scorecards.json`, `v2_stacked_replay.json`, `prod_parity.json`, `smoke_summary.json`).
