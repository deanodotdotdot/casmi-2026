# Wave 14 Task T06: Read-Only Diagnostics (`M3` Class 1 Loss Split & `#74`/`E07` Kill-Test, `M14` External Library Source Diff, & Host Rulings Table)

**Executive Summary (0 CU, 0 CASMI reads):**
- **M3 (`#74` & `E07` Kill-Test -> `DROP` `T17`):** On `boardsim_ac` (`20 × 400` unseen Bruker `timsTOF` molecules, `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb`, exact baseline parity `overall = 0.4313`, `Class 1 = 0.8984`), **`78.6%`** of Class 1's `0.1016` MRR loss comes from unpromoted molecules (`57.7%` with `lib < 0.60`, `20.9%` in `[0.60, eff_cut)`), **`9.7%`** from `wrongly_promoted`, and **`11.6%`** from `promoted_wrong_order`. Both the pure `#74` Place-2 floor (`[0.60, eff_cut)`) and the neural-corroborated `E07` Place-2 floor (`[0.58, eff_cut)` with zero-prior neural rank `<= 5` or `<= 10`) are **net-negative overall** and **fail the Round 6 `#74` kill gate (`gain >= 2 * cost`)**:
  - Pure `#74` (`[0.60, eff_cut)`): overall **`-0.000285`** (`95% CI [-0.001616, +0.001223]`), Class 1 gain **`+0.001246`** (`25` evals, `5` unique mols) vs Class 2+3 displacement cost **`-0.001405`** (`136` evals / `38` unique mols; `43` at Place 2 = `-0.000896`, `75` at Places 2–3 = `-0.001229`). Gain/cost ratio = **`0.89×`** vs Class 2+3 all-rank cost (**`1.39×`** vs Place-2-only cost, **`0.81×`** vs total cost including Class 1 self-cost) — fails `>= 2×` on every definition; Class 2A (`-0.002425`) and Class 2B (`-0.004069`) both drop CI-negatively.
  - Neural-corroborated `E07` (`[0.58, eff_cut)`): at zero-prior neural rank `<= 5` (`sp_plus_f` or `sp_all`), **`0` Class 1 gains** (`+0.000000`) vs `14` Class 2+3 displacements (`-0.000169`) -> overall **`-0.000294`** (`[-0.000732, -0.000028]`, CI-negative). At rank `<= 10`, only `4` Class 1 gains (`+0.000167`) vs `15` Class 2+3 displacements (`-0.000172`) -> overall **`-0.000130`** (`[-0.000668, +0.000394]`), ratio **`0.97×`** vs Class 2+3 (`0.56×` vs total).
  - **Verdict:** **`DROP` `T17`** (do not implement `#74` pure floor or `E07` neural-corroborated Place-2 floor).
- **M14 (Public External Library Source Diff -> `GO` `T27`):** `build/clean/combined.parquet` (`2,235,970` spectra, `275,892` unique `IK14`s) plus `build/track1_w9g_metasci_timstof/metasci_clean.parquet` (`846` spectra, `542` unique `IK14`s, `+47` new) cover **`275,939` unique `IK14`s**, including **`98.4%`** (`9,709 / 9,866`) of permitted MS2 `IK14`s in `MassBank 2026.03` (only `157` missing). However, the host-approved **GNPS Multiplex Synthesis Library** (`Topic 757307`, CC0, zero NIST, already downloaded on disk at `data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4.mgf`, `270,901` spectra, `83,941` unique `IK14`s) is **not** in `combined.parquet` and adds **`81,270` missing permitted `IK14`s** (`8,052` already present in `build/pool/pool.parquet`, `383` in `COCONUT`). Combined with the `157` missing MassBank 2026.03 MS2 `IK14`s, the exact union is **`81,427` missing permitted `IK14`s** (`8,166` in `pool.parquet`, `445` in `COCONUT`), exceeding the `>= 500` gate by `162.9×`.
  - **Verdict:** **`GO` `T27`** (evaluate GNPS Multiplex Synthesis Library as a separate gated/high-cutoff reference overlay, noting its isomer-ambiguous reverse-metabolomics conjugate labels per `other_data.md` §5.4 and `data/gnps_multiplex/SOURCE.md`).
- **Host Rulings Table:** Ready-to-append markdown table of the 8 post-21-Oct host rulings (`Topics 751373–761952`) formatted for `other_data.md` §3 (`Eligibility`) is provided in Section 3 below.

---

## 1. Measurement M3: Class 1 10% Loss Split & `#74` / `E07` Kill-Test

Reproducible script: [`run_m3_diag.py`](run_m3_diag.py) -> [`m3_class1_loss_and_74_e07.json`](m3_class1_loss_and_74_e07.json).
Profile evaluated: `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` on `boardsim_ac` (`20 × 400 = 8,000` board-molecule evaluations, `1,600` Class 1 evaluations, `0` CASMI reads).

Baseline verification (exact match to [`eval_boardsim_ac/historical_calibration.json`](../eval_boardsim_ac/historical_calibration.json)):
- Overall `0.431293` | Class 1 `0.898422` (`0.101578` total loss) | Class 2A `0.747243` | Class 2B `0.401175` | Class 3A `0.022578` | Class 3B `0.011914`.

### 1.1 Exact Decomposition of Class 1 Loss (`0.101578` MRR)

| Class 1 Bucket | Evals (`/ 1,600`) | Unique Mols | Loss (Class 1 MRR) | Loss (Overall MRR) | Share of C1 Loss |
|---|---:|---:|---:|---:|---:|
| `correct_place1__promoted` | 1,025 | 392 | 0.000000 | 0.000000 | 0.0% |
| `correct_place1__not_promoted` | 361 | 111 | 0.000000 | 0.000000 | 0.0% |
| **`not_promoted` -> `[0.60, eff_cut)` at Place 2** | 23 | 7 | 0.007188 | 0.001437 | 7.1% |
| **`not_promoted` -> `[0.60, eff_cut)` at Place `>= 3` (`#74` target)** | 25 | 5 | 0.014042 | 0.002808 | 13.8% |
| **`not_promoted` -> `< 0.60` (all `< 0.58`; `0` in `[0.58, 0.60)` at Place `>= 2`)** | 112 | 29 | 0.058623 | 0.011725 | 57.7% |
| **`wrongly_promoted`** | 19 | 4 | 0.009896 | 0.001979 | 9.7% |
| **`promoted_wrong_order`** | 35 | 9 | 0.011830 | 0.002366 | 11.6% |
| **Total Class 1 Loss (`1 - 0.898422`)** | **214** | **54** | **0.101578** | **0.020316** | **100.0%** |

Key observation: Of `297` unpromoted Class 1 evaluations whose answer matches in `[0.60, eff_cut)`, **`249` are already at Place 1** and **`23` are already at Place 2**, leaving only **`25` evaluations (`5` unique molecules)** at Place `>= 3` where a Place-2 floor can help. Widening the band to `[0.58, eff_cut)` adds `0` additional Place `>= 3` Class 1 answers (`303` total, still `25` at Place `>= 3`). Moreover, among those `25` Place `>= 3` answers, **`0`** have zero-prior neural rank `<= 5` (`sp_plus_f` or `sp_all`) and only **`4`** have zero-prior neural rank `<= 10`.

### 1.2 `#74` & `E07` Counterfactual Gain vs. Cost (Exact Overall MRR Units)

| Variant | Overall Delta `[95% CI]` | C1 Gain (Overall MRR / Evals) | C2+C3 Cost All Ranks (Overall MRR / Evals) | C2+C3 Place 2 Cost (MRR / Evals) | C2+C3 Places 2–3 Cost (MRR / Evals) | C1 Self-Cost (MRR / Evals) | Gain / C2+3 Cost | Gain / Total Cost | R6 Gate (`>= 2×`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`#74` pure `[0.60, cut)`** | **`-0.000285`** `[-0.001616, +0.001223]` | `+0.001246` (`25`) | `-0.001405` (`136`) | `-0.000896` (`43`) | `-0.001229` (`75`) | `-0.000125` (`6`) | **`0.89×`** | **`0.81×`** | **FAIL (`DROP`)** |
| **`E07` `[0.58, cut)` + `sp_plus_f <= 5`** | **`-0.000294`** `[-0.000732, -0.000028]` | `+0.000000` (`0`) | `-0.000169` (`14`) | `-0.000104` (`5`) | `-0.000146` (`9`) | `-0.000125` (`6`) | **`0.00×`** | **`0.00×`** | **FAIL (`DROP`)** |
| **`E07` `[0.58, cut)` + `sp_plus_f <= 10`** | **`-0.000130`** `[-0.000668, +0.000394]` | `+0.000167` (`4`) | `-0.000172` (`15`) | `-0.000104` (`5`) | `-0.000146` (`9`) | `-0.000125` (`6`) | **`0.97×`** | **`0.56×`** | **FAIL (`DROP`)** |
| **`E07` `[0.58, cut)` + `sp_all <= 5`** | **`-0.000294`** `[-0.000732, -0.000028]` | `+0.000000` (`0`) | `-0.000169` (`14`) | `-0.000104` (`5`) | `-0.000146` (`9`) | `-0.000125` (`6`) | **`0.00×`** | **`0.00×`** | **FAIL (`DROP`)** |
| **`E07` `[0.58, cut)` + `sp_all <= 10`** | **`-0.000130`** `[-0.000668, +0.000394]` | `+0.000167` (`4`) | `-0.000172` (`15`) | `-0.000104` (`5`) | `-0.000146` (`9`) | `-0.000125` (`6`) | **`0.97×`** | **`0.56×`** | **FAIL (`DROP`)** |

Per-stratum deltas for `#74` pure `[0.60, cut)`:
- `Class1_twins`: `+0.005604 [+0.000608, +0.012097]`
- `Class2A_coconut`: **`-0.002425 [-0.004886, -0.000475]`** (CI-negative)
- `Class2B_unannot`: **`-0.004069 [-0.006407, -0.002105]`** (CI-negative)
- `Class3A_1hop`: **`-0.000173 [-0.000390, -0.000027]`** (CI-negative)
- `Class3B_cluster`: `-0.000123 [-0.000365, +0.000000]`

Even restricting cost solely to Class 2+3 Place-2 displacements (`-0.000896`), `#74` achieves `1.39× < 2.0×`. **Decision: `DROP` `T17`.**

---

## 2. Measurement M14: Public External Library Source Diff

Reproducible script: [`run_m14_extlib_diff.py`](run_m14_extlib_diff.py) -> [`m14_extlib_source_diff.json`](m14_extlib_source_diff.json).

### 2.1 Current Local Inventory vs. Public External Libraries

| Source / Dataset | Total Spectra | Unique `IK14` | Missing `IK14` vs `combined+metasci` | Missing in `pool.parquet` (`93.0M`) | Missing in `COCONUT` | Licence / NIST Status |
|---|---:|---:|---:|---:|---:|---|
| `build/clean/combined.parquet` (39 `ingest_lib`s) | 2,235,970 | 275,892 | — | — | — | Competition + CC0/CC-BY/public, NIST-free |
| `+ build/track1_w9g_metasci_timstof/metasci_clean.parquet` | 846 | 542 | +47 (installed) | — | — | Public timsTOF ring-trial, NIST-free |
| **Current Union (`combined + metasci`)** | **2,236,816** | **275,939** | **0** | **—** | **—** | **Baseline reference coverage** |
| **Local `data/gnps_multiplex/` (`FILTERED-PARTITION-1..4.mgf`, NOT ingested)** | **270,901** | **83,941** | **`81,270`** | **`8,052`** | **`383`** | **CC0, Topic 757307 host-approved, zero NIST** |
| Local `data/massbank_2026.03/MassBank.json` (MS2 permitted, non-ND) | 116,978 | 9,866 | `157` | `114` | `62` | Per-record CC (non-ND), zero NIST |
| **Exact Union of Local Missing Permitted MS2 Sources** | **—** | **—** | **`81,427`** | **`8,166`** | **`445`** | **Clean, zero NIST** |
| Public ref: `taeyangg4/casmi26-extlib-gnps-full` (Kaggle metadata only) | 198,581 | 147,414 | — (unpacked ref) | — | — | `194,652` from `MULTIPLEX-SYNTHESIS-LIBRARY-ALL` (`492,331` raw spectra in `gnps2_libraries.json`) + `3,929` other public (`117` grandfathered `GNPS-NIST14-MATCHES`), zero NIST |
| Public ref: `samartalwar/casmi-2026-spectral-library-massbankharmonized` (Kaggle metadata only) | 139,744 | 20,204 (all MS1+MS2) | ~157 MS2 (covered by `massbank` + `massbank_2026.03`) | — | — | CC BY-NC-SA 4.0 (149 CC-*-ND excluded), zero NIST |

### 2.2 Key Findings & `T27` Gate Decision

1. **`combined.parquet` already covers `98.4%` (`9,709 / 9,866`) of MassBank 2026.03 MS2 `IK14`s.** The difference between `samartalwar`'s `20,204` unique InChIKeys and our `massbank` (`8,641`) + `massbank_2026.03` (`650`) is explained by MS1/EI-MS records (`18,025` total `IK14`s vs `9,866` MS2 `IK14`s in `MassBank.json`) plus deduplication against other libraries in `combined.parquet`. Re-ingesting MassBank adds only `157` MS2 `IK14`s (`114` in `pool.parquet`).
2. **The entire gap against `taeyangg4/casmi26-extlib-gnps-full` is the GNPS Multiplex Synthesis Library.** `194,652` of its `198,581` rows (`98.0%`) come from `MULTIPLEX-SYNTHESIS-LIBRARY-ALL`. Our local `data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4.mgf` (already downloaded on 2026-11-05, never ingested into `combined.parquet`) contains **`81,270` missing permitted `IK14`s** (`8,052` in `pool.parquet`, `383` in `COCONUT`), all `LC-ESI-Orbitrap` Positive, CC0, host-approved under **Topic 757307**. GNPS2 also publishes `MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-1..6` (`492,331` spectra total).
3. **`T27` Gate (`>= 500` permitted missing `IK14`s): `GO`** (`81,427` missing permitted `IK14`s on disk, `8,166` in `pool.parquet`). Caveat for `T27`: multiplex synthesis labels are isomer-ambiguous reverse-metabolomics conjugates (`other_data.md` §5.4), so `T27` should test them as a dedicated high-cutoff overlay (`>= 0.80–0.85` or gated) rather than mixing them unconditionally into standard reference matching.

---

## 3. Ready-to-Append Host Rulings Table for `other_data.md`

For the integrator to append to the host rulings table in `other_data.md` (§3 *Eligibility*, lines 152–168), covering the 8 new post-21-Oct rulings documented in Round 7 (`research/pipeline-improvements-2026-12-05:pipeline/results/deep_research_2026-12-05_b/README.md`, lines 103–115):

```markdown
| SIRIUS and CSI:FingerID | **No**; models trained only on public libraries are allowed (give a version number or download date for each source) | [751373](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/751373) |
| Automated, unsupervised processing across test spectra at inference time | Yes | [752297](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/752297) |
| Reproducibility of intermediates | Required; bit-identical results are not required | [753662](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753662), [753775](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753775), [756893](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756893) |
| GNPS multiplex synthesis library, and an index built from PubChem and COCONUT | Yes | [757307](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/757307), [757309](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/757309) |
| PubChem depositor flag, and historical CASMI records | Yes | [760328](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760328), [760376](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760376) |
| Class 3 molecules (definition) | Must be found by de novo generation (not database retrieval) | [761105](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761105) |
| Enumerated derivatives (offline or at inference time) | Yes; class labels do not affect scoring | [761952](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761952) |
| Open language models with undocumented training data | **No** (counts as not reproducible; non-reproducible submissions may be removed) | [760387](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760387), [752541](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/752541) |
```
