# Experiment 0 (`exp-pos-energy`): Polarity-Routed, Energy-Matched `s2_arm3`/`s2_arm2` GLACIER Scoring + Phase 0 `--library-mode` Validation

## Executive Summary & Verdicts

Both parts of Experiment 0 yield clear, statistically significant, zero-retraining improvements with zero weights refitted (shipped 21 November 2026 default weights held fixed, `c = 17.767`) and zero change to default pipeline output.

- **Part A (Polarity-routed + energy-matched `s2_arm3` GLACIER + weighted spectral entropy): STRONG GO.**
  - Fixes both failure modes proved in overnight Track 1 (`track1_glacier_term.md`):
    1. Routing negative-family spectra (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`) back to release `glacier_msg.ckpt` (`35 eV QTOF`) completely eliminates the `-0.1046` Enveda / `-0.0396` Public NP negative-only crash (`+0.0000` on all 213 dev negative-only and 183 CASMI 2022 negative-only molecules).
    2. Matching positive-family spectra (`[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`) to simulated collision energy (`{20, 35, 40, 60, 80}` eV + BPI-weighted stepped merges) reverses the Enveda `[M+H]+` solo GLACIER high-CE crash (`60 eV`: `-0.1949 -> +0.0441`; `80 eV`: `-0.1193 -> +0.1992`; all 218 `[M+H]+` spectra: `-0.0946 -> +0.0376`, or `+0.0410` with hybrid / `+0.0528` with `s2_arm2`).
    3. Scoring with Li et al. (2021) weighted spectral entropy (or `0.5 * sqrt_cosine + 0.5 * entropy`) cancels `s2_arm3`'s `+13.5%` within-molecule decoy-spread inflation under fixed `c = 17.767` (`c * decoy_std` moves from `2.108` back to `1.688` for entropy and `1.877` for hybrid vs baseline `1.857` on GNPS).
  - **Development folds 0–4 unseen pooled (`n = 3,402`, locked BEFORE reading CASMI):**
    - On the shipped `0.425` ranker (`V3_arm3_energy_entropy_pos`): **`+0.0095 [+0.0042, +0.0151]`** `nolib` (`0.6367 -> 0.6462`, `#1: 1,852 -> 1,895`), **`+0.0042 [+0.0007, +0.0078]`** `twins`, **`+0.0064 [+0.0020, +0.0108]`** `noref`.
    - Stacked on Track 2's `mean(sim67_timstof, sim67, final30B)` (`V4_t2_arm3_energy_entropy_all`, #1 overall dev unseen winner): **`+0.0145 [+0.0085, +0.0206]`** vs `baseline_0425` (`0.6367 -> 0.6512`, `#1: 1,852 -> 1,914`, `twins +0.0070 [+0.0029, +0.0112]`, `noref +0.0113 [+0.0063, +0.0164]`) and **`+0.0100 [+0.0048, +0.0153]` on top of Track 2 alone**; natural products unseen pooled (`n = 1,055`): **`+0.0163 [+0.0060, +0.0268]`** (`+0.0107 [+0.0023, +0.0195]` over Track 2).
    - Stacked with `20/40/60 eV` Enveda merge for missing CE + variance-matched `0.5/0.5` hybrid (`V4_t2_arm3_merge_hybrid_all`, #1 dev NP `noref` winner): **`+0.0111 [+0.0052, +0.0170]`** dev unseen pooled (`+0.0165 [+0.0066, +0.0263]` NP unseen pooled, `noref +0.0118 [+0.0037, +0.0202]`).
  - **External check (CASMI 2022 transfer & CASMI 2017 — read ONCE after locking):**
    - **`V4_t2_arm3_energy_entropy_all`**: CASMI 2022 key 172 row **`+0.0162`** `nolib` (`0.4618 -> 0.4780`, `#1: 55 -> 61`) / **`+0.0115`** `twins/noref` (`+0.0108` over Track 2; Track 1 had crashed `-0.0233`/`-0.0279`!); CASMI 2022 unseen 373 **`+0.0108`** (`#1: 99 -> 107`); CASMI 2017 all **`+0.0658 [+0.0365, +0.0981]`** (`#1: 76 -> 90`), unseen 49 **`+0.0900 [+0.0411, +0.1483]`** (`#1: 16 -> 21`).
    - **`V4_t2_arm3_merge_hybrid_all`**: CASMI 2022 key 172 row **`+0.0204 [-0.0092, +0.0505]`** `nolib` (`0.4618 -> 0.4822`, `#1: 55 -> 60`) / **`+0.0164`** `twins/noref` (`+0.0150` over Track 2); CASMI 2022 `[M+H]+`-only 162 **`+0.0190`**; CASMI 2017 all **`+0.0711 [+0.0392, +0.1059]`** (`#1: 76 -> 91`), unseen 49 **`+0.0927 [+0.0419, +0.1511]`**!
- **Part B (Phase 0 `--library-mode` no-reference-left validation): STRONG GO for `--library-mode fragment_max --library-metric entropy`; NO-GO for `continuous` and `fragment_max` + `cosine`.**
  - On folds 0–4 unseen (`n = 3,402`), `continuous` (`cosine` and `entropy`) inflates false promotions on `noref` (`740 -> 1,291` / `1,170` false boosts) and loses significantly (`-0.0147 [-0.0196, -0.0100]` and `-0.0086 [-0.0133, -0.0040]`; `-0.0353` / `-0.0254` on NP unseen `noref`). `fragment_max` + `cosine` also increases `noref` false promotions (`740 -> 807`, `-0.0125 [-0.0221, -0.0028]` NP unseen `noref`).
  - **`fragment_max` + `entropy` strictly Pareto-dominates `legacy` on ALL 6 datasets and BOTH `twins` (Class 1) and `noref` / `no_ref_left` (Class 2):**
    - Dev unseen pooled (`3,402`): `twins` **`+0.0144 [+0.0088, +0.0200]`** (`#1: 1,927 -> 2,006`), `noref` **`+0.0128 [+0.0087, +0.0168]`** (`#1: 1,550 -> 1,623`, false promotions cut **`740 -> 652`**, `-11.9%`), naturally `no_ref_left` (`1,195`): **`+0.0078 [+0.0036, +0.0122]`**.
    - External check (read ONCE): CASMI 2022 unseen (`396`) **`+0.0054 [+0.0007, +0.0116]`** `twins`, key 172 **`+0.0028`** (`false#1: 34 -> 30`), PubChem-only 201 **`+0.0021`** (`false#1: 30 -> 26`), unseen ref-left (`22`) **`+0.0568`**; CASMI 2017 all (`164`) `twins` **`+0.0174`**, `noref` **`+0.0626 [+0.0360, +0.0917]`** (`false#1` slashed **`60 -> 26`**), unseen 49 `twins` **`+0.0411`**, `noref` **`+0.0289 [+0.0056, +0.0608]`** (`false#1: 14 -> 4`).
- **Orthogonality:** Part A improves the `nolib` candidate ranking score, and Part B improves library matching on top of it; both stack cleanly with Track 2 (`mean(sim67_timstof, sim67, final30B)`).

---

## Compute Budget, Colab Hygiene & Exact Parity Verification

- **Colab execution (`colab_pos_energy.py`, session `e0-sim`, strictly 1 concurrent GPU VM):**
  - Hardware: 1× `NVIDIA L4` (`--gpu L4 --fallback-gpu A100,T4`, `--gpu-procs 2`, non-TF32 fp32), isolated `--config build/pos_energy/colab/sessions_e0_sim.json`.
  - Simulated both checkpoints sequentially on the same VM:
    - `s2_arm3`: `1,059,194` simulations (`308,933` unique pos shortlist SMILES × `{20, 40, 60}` + `106,821` core × `80` + `25,574` missing `35 eV`), `0` empty, `488.65 sims/s` (`2,167.6 s` GPU).
    - `s2_arm2`: `448,340` simulations (`106,821` core × `{20, 40, 60, 80}` + `21,056` missing `35 eV`), `0` empty, `486.82 sims/s` (`921.0 s` GPU).
  - Reused existing Track 1 `35 eV` stores and caches read-only from `/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream/track1/`.
  - **Compute units spent:** VM runtime `5,459 s` (`1.516 h`) on 1× `L4` (`1.94 CU/hr`) = **`2.94 CU`** (well under the `15 CU` cap; account balance moved `2353.76 -> 2345.17`, `8.59 CU` total across 3 concurrent L4 agents).
  - Teardown verified: `e0-sim` terminated cleanly inside `finally:`, zero `e0-*` sessions remain. Worktree `build/` size: **`2.2 GB`** (`< 4 GB` cap).
- **Exact end-to-end parity verified:**
  - `prepare_eval_packs.py` verified 100% exact top-25 key-order equality against existing full `stage.run()` outputs (`water_final30b_reading` and `t2_ens_cross_s67t_s67`) across all 6 datasets (`base` and `t2_cross`).
  - `eval_part_a.py --verify-stage` verified 100% exact top-25 rank parity against full `stage.run()` with `--glacier-pos ... --glacier-energy-match --glacier-metric hybrid` on all 171 `Enveda natural products` molecules.
  - `eval_part_b.py --verify-stage` verified 100% exact top-25 rank parity against full `stage.run()` for `legacy`, `fragment_max_entropy`, and `continuous_entropy` on `TIMS Bench plant standards`.

---

## Part A: Polarity-Routed + Energy-Matched `s2_arm3`/`s2_arm2` + Weighted Spectral Entropy

### 1. Enveda `[M+H]+` Solo GLACIER MRR@25 by Collision Energy (218 spectra)

Matching query collision energy onto `{20, 35, 40, 60, 80}` eV (with BPI-weighted stepped merges for `[20, 50]`, `[20, 40, 60]`, `[20, 40, 60, 80]`) completely eliminates Track 1's `60 eV` and `80 eV` crashes:

| Enveda `[M+H]+` CE bucket | n | Release QTOF `35 eV` | `s2_arm3` fixed `35 eV` | `s2_arm3` energy-matched | `s2_arm3` EM + entropy | `s2_arm3` EM + hybrid | `s2_arm2` fixed `35 eV` | `s2_arm2` energy-matched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ALL [M+H]+`** | **218** | **0.4697** | **`-0.0946`** | **`+0.0376`** | **`+0.0378`** | **`+0.0410`** | **`-0.0841`** | **`+0.0528`** |
| `20 eV` | 18 | 0.3407 | `-0.0742` | `+0.1114` | **`+0.1549`** | `+0.1121` | `-0.0187` | `+0.1393` |
| `35 eV` | 37 | 0.4096 | `+0.0162` | `+0.0162` | `+0.0396` | **`+0.0512`** | `-0.0121` | `-0.0121` |
| `40 eV` | 35 | 0.5470 | `-0.0816` | `+0.0281` | `+0.0020` | `+0.0428` | `-0.0534` | **`+0.0792`** |
| `60 eV` | 37 | 0.3933 | **`-0.1949`** | `+0.0441` | `+0.0532` | `+0.0536` | **`-0.1951`** | **`+0.0781`** |
| `80 eV` | 21 | 0.1986 | **`-0.1193`** | **`+0.1992`** | `+0.1752` | `+0.1669` | **`-0.1357`** | `+0.1766` |
| `merged 20/50` | 36 | 0.5256 | `-0.0696` | `+0.0232` | `+0.0121` | `+0.0085` | `-0.0641` | **`+0.0456`** |
| `merged 20/40/60/80` | 22 | 0.6422 | `-0.1494` | `-0.0194` | **`+0.0131`** | `-0.0232` | `-0.1051` | `-0.0042` |
| `merged 20/40/60` | 12 | 0.8499 | `-0.1276` | `-0.1346` | `-0.2051` | `-0.1462` | `-0.0832` | `-0.1227` |

### 2. Score-Spread Calibration Diagnosis (Why Entropy Unlocks `s2_arm3` Under Fixed `c = 17.767`)

| Dataset (unseen) | Variant | `mean_raw` | `c * true_minus_decoy` | `c * decoy_std` |
|---|---|---:|---:|---:|
| Enveda natural products | `baseline_0425` (release cosine) | 0.2549 | 4.731 | 2.363 |
| Enveda natural products | `V2_arm3_energy_null35` (cosine) | 0.2820 | 5.024 | 2.498 |
| Enveda natural products | `V3_arm3_energy_hybrid_all` (`0.5/0.5`) | 0.2710 | 4.803 | **2.333** (`-1.3%`) |
| Enveda natural products | `V3_arm3_energy_entropy_all` (entropy) | 0.2600 | 4.583 | 2.184 |
| Public NP unseen (867) | `baseline_0425` (release cosine) | 0.1662 | 3.438 | 1.650 |
| Public NP unseen (867) | `V2_arm3_energy_null35` (cosine) | 0.1751 | 3.993 | 1.836 (`+11.3%`) |
| Public NP unseen (867) | `V3_arm3_energy_hybrid_all` (`0.5/0.5`) | 0.1677 | 3.668 | **1.668** (`+1.1%`) |
| Public NP unseen (867) | `V3_arm3_energy_entropy_all` (entropy) | 0.1603 | 3.343 | 1.520 |
| GNPS unseen (2,347) | `baseline_0425` (release cosine) | 0.1720 | 5.821 | 1.857 |
| GNPS unseen (2,347) | `V1_arm3_pos35` (cosine) | 0.1591 | 6.754 | 2.108 (`+13.5%`) |
| GNPS unseen (2,347) | `V3_arm3_energy_hybrid_all` (`0.5/0.5`) | 0.1554 | 6.226 | **1.877** (`+1.1%`) |
| GNPS unseen (2,347) | `V3_arm3_energy_entropy_all` (entropy) | 0.1517 | 5.699 | 1.688 |

Under sqrt-cosine, `s2_arm3` inflates within-molecule decoy standard deviation by `+11%` to `+14%`, over-weighting GLACIER relative to the ranker under fixed `c = 17.767`. Switching to weighted spectral entropy or `0.5 * cosine + 0.5 * entropy` automatically restores scale calibration (`±1.3%` for hybrid) with zero refitting while preserving the stronger fragment signal.

### 3. Development Datasets (Folds 0–4 Unseen — Selection Basis, `part_a_dev.json`)

Paired MRR@25 vs `baseline_0425` (`nolib`, 95% bootstrap CIs with 10,000 resamples; `twins`/`noref` noted for pooled unseen):

| Variant | Enveda (171) | TIMS Bench (17) | Public NP unseen (867) | GNPS unseen (2,347) | NP unseen pooled (1,055) | **Dev unseen pooled (3,402)** | `vs Track 2` (3,402) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_0425` (MRR) | 0.8420 | 0.9020 | 0.6436 | 0.6173 | 0.6799 | **0.6367** (`#1: 1,852`) | — |
| `V1_arm3_pos35` | `-0.0153` | `-0.0294` | `-0.0015` | `-0.0001` | `-0.0042` | `-0.0014 [-0.0067, +0.0039]` | — |
| `V1_arm2_pos35` | `+0.0019` | `+0.0000` | `-0.0020` | `+0.0018` | `-0.0014` | `+0.0008 [-0.0044, +0.0063]` | — |
| `V2_arm3_energy_null35` | `-0.0054` | `-0.0294` | `+0.0049` | `-0.0001` | `+0.0027` | `+0.0008 [-0.0046, +0.0061]` | — |
| `V2_arm3_energy_nullmerge` | `-0.0054` | `+0.0098` | `+0.0072` | `+0.0007` | `+0.0052` | `+0.0021 [-0.0031, +0.0073]` | — |
| `V2_arm2_energy_null35` | **`+0.0155`** | `+0.0000` | `+0.0022` | `+0.0018` | `+0.0043` | `+0.0026 [-0.0026, +0.0078]` | — |
| `V3_release_entropy` (ablation) | `-0.0016` | `+0.0000` | `-0.0009` | `+0.0013` | `-0.0010` | `+0.0006 [-0.0020, +0.0032]` | — |
| `V3_release_hybrid` (ablation) | `+0.0018` | `+0.0000` | `-0.0017` | `+0.0005` | `-0.0011` | `+0.0000 [-0.0018, +0.0018]` | — |
| **`V3_arm3_energy_entropy_pos`** | `-0.0047` | `-0.0588` | `+0.0085` | **`+0.0114` `[+0.0045,+0.0182]`** | `+0.0053` | **`+0.0095 [+0.0042, +0.0151]`** (`#1: 1,895`) | — |
| `V3_arm3_energy_hybrid_pos` | `-0.0055` | `-0.0294` | `+0.0054` | `+0.0073 [+0.0007,+0.0138]` | `+0.0031` | `+0.0060 [+0.0007, +0.0113]` (`#1: 1,877`) | — |
| `V3_arm2_energy_entropy_pos` | `+0.0087` | `-0.0196` | `+0.0092` | `+0.0091 [+0.0025,+0.0158]` | `+0.0086` | `+0.0090 [+0.0036, +0.0144]` (`#1: 1,890`) | — |
| `V3_arm2_energy_hybrid_pos` | `+0.0094` | `+0.0000` | `+0.0095` | `+0.0070 [+0.0004,+0.0136]` | **`+0.0093` `[+0.0012,+0.0173]`** | `+0.0077 [+0.0025, +0.0130]` (`#1: 1,884`) | — |
| `V4_t2_baseline` (Track 2 alone) | `-0.0034` | `+0.0392` | `+0.0067` | `+0.0041` | `+0.0056` | `+0.0045 [+0.0004, +0.0085]` (`#1: 1,866`) | `+0.0000` |
| `V4_t2_arm3_energy_null35` | `+0.0047` | `+0.0098` | `+0.0178` | `+0.0069` | `+0.0155 [+0.0055,+0.0254]` | `+0.0095 [+0.0035, +0.0156]` (`#1: 1,897`) | `+0.0050 [-0.0001,+0.0102]` |
| **`V4_t2_arm3_energy_entropy_all`** | **`+0.0077`** | `-0.0196` | **`+0.0187` `[+0.0072,+0.0300]`** | **`+0.0137` `[+0.0066,+0.0209]`** | **`+0.0163` `[+0.0060,+0.0268]`** | **`+0.0145 [+0.0085, +0.0206]`** (`#1: 1,914`) | **`+0.0100 [+0.0048,+0.0153]`** |
| `V4_t2_arm3_energy_entropy_pos` | `+0.0042` | `-0.0196` | `+0.0168` | `+0.0137 [+0.0063,+0.0211]` | `+0.0142 [+0.0041,+0.0242]` | `+0.0139 [+0.0079, +0.0198]` (`#1: 1,910`) | `+0.0093 [+0.0043,+0.0146]` |
| `V4_t2_arm3_energy_hybrid_pos` | `+0.0076` | `+0.0098` | `+0.0178` | `+0.0120 [+0.0048,+0.0195]` | `+0.0161 [+0.0058,+0.0262]` | `+0.0133 [+0.0074, +0.0194]` (`#1: 1,910`) | `+0.0088 [+0.0036,+0.0138]` |
| **`V4_t2_arm3_merge_hybrid_all`** | `+0.0047` | `+0.0000` | **`+0.0192` `[+0.0079,+0.0305]`** | `+0.0086 [+0.0012,+0.0160]` | **`+0.0165` `[+0.0066,+0.0263]`** | **`+0.0111 [+0.0052, +0.0170]`** (`#1: 1,906`) | **`+0.0066 [+0.0015,+0.0117]`** |
| `V4_t2_arm2_energy_entropy_all` | `+0.0008` | `-0.0196` | `+0.0160` | `+0.0143 [+0.0071,+0.0217]` | `+0.0130 [+0.0020,+0.0238]` | `+0.0139 [+0.0077, +0.0202]` (`#1: 1,911`) | `+0.0094 [+0.0041,+0.0147]` |

Under `twins` and `noref` on `dev_unseen_pooled (3,402)`:
- `V4_t2_arm3_energy_entropy_all`: `twins` **`+0.0070 [+0.0029, +0.0112]`**, `noref` **`+0.0113 [+0.0063, +0.0164]`** (NP unseen `noref`: **`+0.0099 [+0.0013, +0.0182]`**).
- `V4_t2_arm3_merge_hybrid_all`: `twins` **`+0.0049 [+0.0007, +0.0091]`**, `noref` **`+0.0094 [+0.0041, +0.0143]`** (NP unseen `noref`: **`+0.0118 [+0.0037, +0.0202]`**).

**Polarity verification on folds 0–4 unseen (`dev_unseen_pooled`):**
- `neg_only` (`n = 213`: 18 Enveda + 195 Public NP): every `pos_only`-scoped variant gives **exact `+0.0000`** vs `baseline_0425` (completely eliminating Track 1's `-0.1046` / `-0.0396` negative-only crashes).
- `both` (`n = 527`): Track 1 dropped `-0.0373` (Enveda) / `-0.0043` (Public NP); `V4_t2_arm3_energy_entropy_all` gains **`+0.0200 [+0.0069, +0.0331]`** (`#1: 307 -> 321`) and `V4_t2_arm3_merge_hybrid_all` gains **`+0.0220 [+0.0090, +0.0356]`** (`#1: 307 -> 323`).
- `pos_only` (`n = 2,625`): `V4_t2_arm3_energy_entropy_all` gains **`+0.0156 [+0.0085, +0.0227]`** (`#1: 1,435 -> 1,488`).

### 4. External Check: CASMI 2022 Transfer and CASMI 2017 (Read ONCE, `part_a_external.json`)

Locked variants read once on `CASMI 2022 transfer` (468 Orbitrap, missing CE) and `CASMI 2017` (164 QTOF, stated CEs). Paired MRR@25 vs `baseline_0425` (`nolib`, plus `twins`/`noref` on key 172 and CASMI 2017):

| Locked Variant | CASMI 2022 Key 172 (`nolib`) | CASMI 2022 Key 172 (`twins`/`noref`) | CASMI 2022 Unseen 373 (`nolib`) | CASMI 2022 PubChem 201 (`nolib`) | CASMI 2022 `[M+H]+` 162 (`nolib`) | CASMI 2017 All 164 (`nolib`) | CASMI 2017 Unseen 49 (`nolib`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_0425` (MRR) | **0.4618** (`#1: 55`) | **0.4514** (`#1: 54`) | **0.3891** (`#1: 99`) | **0.3268** (`#1: 44`) | **0.5628** (`#1: 71`) | **0.5930** (`#1: 76`) | **0.4901** (`#1: 16`) |
| *(Track 1 unrouted `s2_arm3`)* | *`-0.0233`* | *`-0.0279`* | *`-0.0080`* | — | — | *`-0.0084`* | *`+0.0279`* |
| `V1_arm3_pos35` | `+0.0081` (`#1: 57`) | `+0.0032` | `+0.0069` | `+0.0058` | `-0.0143` | `+0.0099` | `+0.0279` |
| `V2_arm3_energy_nullmerge` | `+0.0176` (`#1: 59`) | `+0.0120` | `+0.0120` | `+0.0073` | `+0.0140` | `+0.0337 [+0.0076,+0.0625]` | `+0.0428 [+0.0030,+0.0943]` |
| **`V3_arm3_energy_entropy_pos`** | `+0.0112` (`#1: 58`) | `+0.0069` | `+0.0093` | `+0.0076` | `+0.0024` | `+0.0349 [+0.0076,+0.0634]` | `+0.0610 [+0.0146,+0.1157]` |
| `V3_arm2_energy_hybrid_pos` | `+0.0124` (`#1: 58`) | `+0.0076` | `+0.0118` | `+0.0113` | `+0.0060` | `+0.0199` | `+0.0322` |
| `V4_t2_baseline` (Track 2 alone) | `+0.0054` (`#1: 58`) | `+0.0055` | `+0.0053` | `+0.0052` | `+0.0201` | `+0.0276 [+0.0069,+0.0505]` | `+0.0543 [+0.0143,+0.1027]` |
| **`V4_t2_arm3_energy_entropy_all`** | **`+0.0162`** `[-0.0139,+0.0476]` (`#1: 61`) | **`+0.0115`** `[-0.0174,+0.0410]` | **`+0.0108`** (`#1: 107`) | `+0.0062` | `+0.0118` (`#1: 79`) | **`+0.0658 [+0.0365,+0.0981]`** (`#1: 90`) | **`+0.0900 [+0.0411,+0.1483]`** (`#1: 21`) |
| `V4_t2_arm3_energy_entropy_pos` | `+0.0104` (`#1: 60`) | `+0.0059` | `+0.0085` | `+0.0069` | `+0.0118` | `+0.0598 [+0.0292,+0.0920]` | `+0.0897 [+0.0393,+0.1471]` |
| `V4_t2_arm3_energy_hybrid_pos` | `+0.0055` (`#1: 58`) | `+0.0010` | `+0.0049` | `+0.0044` | `-0.0026` | `+0.0675 [+0.0365,+0.1022]` | `+0.0925 [+0.0422,+0.1488]` |
| **`V4_t2_arm3_merge_hybrid_all`** | **`+0.0204`** `[-0.0092,+0.0505]` (`#1: 60`) | **`+0.0164`** `[-0.0126,+0.0458]` | **`+0.0123`** (`#1: 105`) | `+0.0054` | **`+0.0190`** (`#1: 78`) | **`+0.0711 [+0.0392,+0.1059]`** (`#1: 91`) | **`+0.0927 [+0.0419,+0.1511]`** (`#1: 21`) |

- **Additional CASMI highlights:**
  - On CASMI 2017 `pos_only` (`n = 70`), `V4_t2_arm3_merge_hybrid_all` gains **`+0.1146 [+0.0567, +0.1793]`** (`#1: 26 -> 37`, **`+0.1025 [+0.0421, +0.1672]` on top of Track 2**), and `V4_t2_arm3_energy_entropy_all` gains **`+0.1038 [+0.0537, +0.1601]`** (`+0.0917` on top of Track 2).
  - On CASMI 2022 `pos_only` (`n = 226`, Orbitrap missing CE), `20/40/60 eV` merge (`V4_t2_arm3_merge_hybrid_all`) adds `+0.0279` (`twins +0.0236`, `noref +0.0204`), outperforming fixed `35 eV` (`V1_arm3_pos35` `+0.0040`, `V4_t2_arm3_energy_entropy_all` `+0.0177`) because merged multi-energy simulations match missing-CE Orbitrap spectra much better than single-energy timsTOF `35 eV`.
  - **Board-forecast caveat (`pipeline/results/evaluation/board_moves/forecast.md`):** Both `V4_t2_arm3_energy_entropy_all` (`+0.0162` `nolib` / `+0.0115` `twins`) and `V4_t2_arm3_merge_hybrid_all` (`+0.0204` `nolib` / `+0.0164` `twins`) gain on the key 172 row **without lowering spectral weights** (weights are 100% untouched), and both gain on PubChem-only (`+0.0054` to `+0.0062`) as well as annotated answers. Board differences under `0.03` are within public-board noise, though simulator-driven upgrades have historically moved the hidden timsTOF board more than Orbitrap CASMI 2022 forecasts.

---

## Part B: Zero-CU No-Reference-Left Validation of Phase 0 `--library-mode`

### 1. Development Datasets (Folds 0–4 Unseen — Selection Basis, `part_b_dev.json`)

Evaluated on top of `baseline_0425` across all 4 dev datasets under both `twins` (query twins hidden) and `noref` (all references of the true molecule hidden -> pure false-promotion Class 2 stress test):

| Dataset / Stratum | n | Cond. | `legacy` (MRR / false #1) | `fragment_max` + `cosine` | **`fragment_max` + `entropy`** | `continuous` + `cosine` | `continuous` + `entropy` |
|---|---:|---|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | `twins` | 0.8646 (`24`) | `+0.0699 [+0.0351,+0.1060]` (`13`) | **`+0.0659 [+0.0282,+0.1036]` (`11`)** | `+0.0699` (`14`) | `+0.0673` (`14`) |
| Enveda natural products | 171 | `noref` | 0.7181 (`54`) | **`-0.0319 [-0.0585,-0.0053]` (`62`)** | **`+0.0210 [-0.0033,+0.0466]` (`44`)** | **`-0.0390 [-0.0709,-0.0072]` (`70`)** | `-0.0281` (`68`) |
| TIMS Bench plant standards | 17 | `twins` | 0.9412 (`1`) | `+0.0588` (`0`, 17/17) | **`+0.0588` (`0`, 17/17)** | `+0.0588` (`0`) | `+0.0588` (`0`) |
| TIMS Bench plant standards | 17 | `noref` | 0.7917 (`5`) | `+0.0044` (`5`) | **`+0.0074` (`4`)** | `+0.0025` (`5`) | `+0.0025` (`5`) |
| Public NP unseen | 867 | `twins` | 0.6936 (`165`) | `+0.0294 [+0.0140,+0.0452]` (`174`) | **`+0.0232 [+0.0077,+0.0384]` (`160`)** | `+0.0462` (`197`) | `+0.0449` (`186`) |
| Public NP unseen | 867 | `noref` | 0.5646 (`253`) | `-0.0090 [-0.0191,+0.0009]` (`296`) | **`+0.0106 [+0.0008,+0.0204]` (`245`)** | **`-0.0353 [-0.0471,-0.0241]` (`359`)** | **`-0.0254 [-0.0366,-0.0144]` (`340`)** |
| GNPS unseen | 2,347 | `twins` | 0.6230 (`343`) | `+0.0083 [+0.0040,+0.0127]` (`338`) | **`+0.0070 [+0.0026,+0.0115]` (`301`)** | `-0.0025` (`410`) | `-0.0026` (`396`) |
| GNPS unseen | 2,347 | `noref` | 0.5720 (`428`) | `+0.0005 [-0.0026,+0.0038]` (`444`) | **`+0.0130 [+0.0091,+0.0171]` (`359`)** | **`-0.0054 [-0.0101,-0.0007]` (`499`)** | `-0.0010` (`471`) |
| **Dev unseen pooled** | **3,402** | **`twins`** | **0.6548 (`533`)** | `+0.0170 [+0.0118,+0.0225]` (`525`) | **`+0.0144 [+0.0088,+0.0200]` (`472`)** | `+0.0138` (`621`) | `+0.0133` (`596`) |
| **Dev unseen pooled** | **3,402** | **`noref`** | **0.5786 (`740`)** | `-0.0035 [-0.0073,+0.0003]` (`807`) | **`+0.0128 [+0.0087,+0.0168]` (`652`)** | **`-0.0147 [-0.0196,-0.0100]` (`933`)** | **`-0.0086 [-0.0133,-0.0040]` (`884`)** |
| Dev unseen `no_ref_left` | 1,195 | `twins` | 0.3756 (`297`) | `+0.0019 [-0.0020,+0.0058]` (`308`) | **`+0.0078 [+0.0036,+0.0122]` (`272`)** | **`-0.0170 [-0.0236,-0.0109]` (`373`)** | **`-0.0139 [-0.0201,-0.0078]` (`359`)** |
| Dev NP unseen pooled | 1,055 | `noref` | 0.5932 (`312`) | **`-0.0125 [-0.0221,-0.0028]` (`363`)** | **`+0.0123 [+0.0030,+0.0220]` (`293`)** | **`-0.0353 [-0.0464,-0.0241]` (`434`)** | **`-0.0254 [-0.0363,-0.0147]` (`413`)** |

**Diagnosis:** `continuous` mode (floor `0.45`, weight `25.0`) boosts wrong isomers whenever a query has no true reference left (`740 -> 1,291` / `1,170` false boosts on `noref`, costing `-0.0170` / `-0.0139` on naturally `no_ref_left` molecules). `fragment_max` + `cosine` also increases false promotions (`740 -> 807`). Only **`fragment_max` + `entropy`** simultaneously boosts true-reference recall (`1,383 -> 1,570` true promotions, `+13.5%`) **and** cuts `noref` false promotions (`740 -> 652`, `-11.9%`), winning on all 4 dev datasets under both `twins` and `noref`.

### 2. External Check: CASMI 2022 Transfer & CASMI 2017 (Read ONCE for Locked `fragment_max` + `entropy`, `part_b_external.json`)

| Dataset | Stratum | n | Cond. | `legacy` MRR (false #1) | `fragment_max` + `entropy` MRR (false #1) | Paired diff (`95% CI`) | `#1` move |
|---|---|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | All | 468 | `twins` | 0.4652 (`74`) | **0.4701 (`64`)** | `+0.0049 [-0.0015, +0.0117]` | `167 -> 170` |
| CASMI 2022 transfer | All | 468 | `noref` | 0.4469 (`79`) | **0.4504 (`72`)** | `+0.0034 [-0.0013, +0.0089]` | `154 -> 155` |
| CASMI 2022 transfer | Unseen | 396 | `twins` | 0.4049 (`66`) | **0.4104 (`56`)** | **`+0.0054 [+0.0007, +0.0116]`** | `114 -> 117` |
| CASMI 2022 transfer | Key 172 (`unseen, noref, annot`) | 172 | `twins`/`noref` | 0.4514 (`34`) | **0.4542 (`30`)** | `+0.0028 [-0.0010, +0.0079]` | `54 -> 54` |
| CASMI 2022 transfer | PubChem-only (`unseen, noref`) | 201 | `twins`/`noref` | 0.3232 (`30`) | **0.3253 (`26`)** | `+0.0021 [-0.0017, +0.0080]` | `43 -> 44` |
| CASMI 2022 transfer | Whole unseen no-ref stratum | 373 | `twins`/`noref` | 0.3823 (`64`) | **0.3847 (`56`)** | `+0.0024 [-0.0006, +0.0063]` | `97 -> 98` |
| CASMI 2022 transfer | Ref-left (`all` / `unseen`) | 94 / 22 | `twins` | 0.7991 / 0.8068 | **0.8140 / 0.8636** | `+0.0149` / `+0.0568` | `70->72` / `17->19` |
| CASMI 2017 | All | 164 | `twins` | 0.7242 (`28`) | **0.7416 (`17`)** | `+0.0174 [-0.0146, +0.0509]` | `102 -> 108` |
| CASMI 2017 | All | 164 | `noref` | 0.4908 (`60`) | **0.5534 (`26`)** | **`+0.0626 [+0.0360, +0.0917]`** | **`55 -> 67`** |
| CASMI 2017 | Unseen | 49 | `twins` | 0.5922 (`10`) | **0.6333 (`4`)** | `+0.0411 [-0.0062, +0.0985]` | `22 -> 26` |
| CASMI 2017 | Unseen | 49 | `noref` | 0.4367 (`14`) | **0.4656 (`4`)** | **`+0.0289 [+0.0056, +0.0608]`** | `13 -> 15` |
| CASMI 2017 | Ref-left / No-ref-left | 144 / 20 | `twins` | 0.7596 / 0.4699 | **0.7749 / 0.5019** | `+0.0154` / `+0.0320` | `96->101` / `6->7` |

Every single row on both external benchmarks improves, and `noref` false promotions drop by `-12.5%` on CASMI 2022 (`64 -> 56`) and `-56.7%` on CASMI 2017 (`60 -> 26`, `-71.4%` on unseen).

---

## Code Added & Opt-In Stage Interface

- **Opt-in ranking-stage support (default behavior 100% unchanged):**
  - [`pipeline/isomer_rank/simulated.py`](../../isomer_rank/simulated.py): `resolve_energy_plan`, `merge_energy_spectra`, numba-accelerated `entropy_similarity`, `spectrum_similarity`, `query_spectra_routed`, `candidate_routed_similarity`, and `routed_cosines`.
  - [`pipeline/isomer_rank/scorers.py`](../../isomer_rank/scorers.py): `glacier_routed` (routes positive-family spectra to `--glacier-pos` at matched grid energies and negative-family spectra to release `--glacier` at `35 eV QTOF`).
  - [`pipeline/isomer_rank/stage.py`](../../isomer_rank/stage.py): opt-in CLI & `run()` flags `--glacier-pos`, `--glacier-pos-simulations`, `--glacier-pos-instrument`, `--glacier-pos-cache`, `--glacier-energy-match`, `--glacier-null-energy {35ev,merge204060}`, `--glacier-merge-mode {bpi,equal}`, `--glacier-metric {cosine,entropy,hybrid}`, `--glacier-metric-scope {all,pos_only}`, `--glacier-entropy-weight`.
- **Experiment 0 scripts & records:**
  - `pipeline/results/pos_energy/scripts/{prepare_eval_packs,simulate_multi_energy,colab_pos_energy,eval_part_a,eval_part_b}.py`
  - `pipeline/results/pos_energy/{part_a_dev,part_a_external,part_b_dev,part_b_external}.json`
- **Unit tests:** `pipeline/tests/test_pos_energy.py` (energy-plan resolution, 0.01 Da spectral merge, exact Li et al. 2021 entropy parity, polarity isolation, and end-to-end `stage.run()` default-unchanged + routed verification).

## Recommended Next Action (for Integrator / User)

1. **Ready for immediate Kaggle evaluation (zero retraining, zero weight refit):** Combine Track 2's `mean(sim67_timstof, sim67, final30B)` + Part A (`--glacier-pos s2_arm3/best.pt --glacier-pos-instrument timsTOF --glacier-energy-match --glacier-null-energy 35ev --glacier-metric entropy`, or `--glacier-null-energy merge204060 --glacier-metric hybrid` if test spectra lack collision energies) + Part B (`--library-mode fragment_max --library-metric entropy`).
2. **Kaggle GPU runtime note:** On Kaggle's `2× T4` GPUs (Phase 0 GPU path), `s2_arm3` (`70.4 MB`) adds only positive-family shortlist simulations at each query's matched grid energies (mostly 1–3 energies per positive molecule, ~2–4 minutes total on 2× T4), while negative-family molecules continue using release `glacier_msg.ckpt` (and will drop right into a dedicated negative-ion GLACIER checkpoint once `exp-glacier-neg` completes).
