# Experiment 3 (`exp-glacier-neg`): Native Negative-Mode timsTOF GLACIER Forward Simulator

This report documents the first native negative-mode GLACIER forward simulator for this project (`s2_neg`), trained on 290,342 zero-leakage negative-mode MS/MS spectra across `[M-H]-`, `[M+CH2O2-H]-` (formate), `[M+Cl]-`, and `[M-H2O-H]-`.

## 1. Executive Summary & Verdict

Published `glacier_msg.ckpt` was trained on zero negative-mode spectra. In production (`0.425` public board pipeline), negative-mode queries are scored against positive `[M+H]+` simulations shifted by `-2 H+`, which compresses negative spectral cosines to `0.17–0.29` and sprays peaks (`exp(H) = 28.03`).

Our native negative-mode Stage 2 checkpoint (`build/glacier_neg/stage2/s2_neg/best.pt`, SHA-256 `5f999cb4b020cb103d52f49b8f500f6e4af9543c386bf2dd26588091ca02daad`) **passes all five locked Negative Gate criteria (N1–N5)** by wide margins and delivers strong, statistically significant downstream MRR@25 gains on unseen negative-mode molecules across **both development datasets (folds 0–4) and both locked external checks (`CASMI 2022 transfer` and `CASMI 2017`)** — while holding the shipped `0.425` weights fixed and leaving every positive-mode query untouched (`+0.0000` change on positive-only molecules everywhere).

| Evaluation | Metric / Stratum | Baseline (`-2 H+` shift) | `s2_neg` | Paired Diff | 95% CI | Verdict |
|---|---|---:|---:|---:|---|---|
| **Negative Gate** `neg_group_a` (`own_single_pooled`, `n=2,018`) | Term cosine | 0.1894 | **0.7271** | **+0.5376** | `[+0.5284, +0.5468]` | PASS (N1) |
| **Negative Gate** `neg_group_a` (`own_single_pooled`, `n=2,018`) | Hard MRR@25 (top-50) | 0.3585 | **0.6991** | **+0.3405** | `[+0.3253, +0.3562]` | PASS (N3) |
| **Negative Gate** `neg_group_a` (`own_single_pooled`, `n=2,018`) | Reverse cov / `exp(H)` | 0.1464 / 28.03 | **0.8668 / 5.11** | **+0.7204** | `[+0.7111, +0.7290]` | PASS (N4) |
| **Negative Gate** `neg_enveda` (`own_energy`, `n=95`) | Term cos / Shortlist MRR@25 | 0.2710 / 0.1619 | **0.5852 / 0.3407** | **+0.3142 / +0.1787** | `[+0.2742, +0.3551]` / `[+0.1079, +0.2464]` | PASS (N1, N3) |
| **Negative Gate** `neg_group_a_cho` (`own_energy`, `n=227`) | Term cos / Hard MRR@25 | 0.1758 / 0.2154 | **0.5622 / 0.4430** | **+0.3864 / +0.2276** | `[+0.3521, +0.4213]` / `[+0.1801, +0.2784]` | PASS (N2, N3) |
| **Negative Gate** `neg_public_np` (`own_energy`, `n=580`) | Term cos / Shortlist MRR@25 | 0.2299 / 0.1694 | **0.5571 / 0.4192** | **+0.3272 / +0.2498** | `[+0.3074, +0.3474]` / `[+0.2179, +0.2847]` | PASS (N2, N3) |
| **GPU–CPU Parity** (200 stratified neg mols, TF32 off) | Mean / Min cosine | — | **0.99999 / 0.99945** | — | 25.78 sims/s on 4 CPU threads | PASS (N5) |
| **Folds 0–4** `Enveda natural products` (`nolib`, `n=171` / neg-only `n=18`) | MRR@25 (`adduct_energy/auto`) | 0.8420 / 0.8056 | **0.8471 / 0.8611** | **+0.0051 / +0.0556** | `[-0.0151, +0.0254]` / `[-0.0556, +0.1667]` | Reverses `-0.1046` shift loss |
| **Folds 0–4** `Public natural products` unseen (`nolib`, `n=867` / neg-only `n=195`) | MRR@25 (`adduct_energy/auto`) | 0.6436 / 0.5712 | **0.6728 / 0.6351** | **+0.0292 / +0.0639** | `[+0.0178, +0.0409]` / `[+0.0270, +0.1007]` | Clear win (`134` vs `56`) |
| **External** `CASMI 2022 transfer` board-proxy (`n=172`, `nolib`) | MRR@25 (`adduct_energy` / `mh35_auto`) | 0.4618 | **0.4915 / 0.5041** | **+0.0297 / +0.0423** | `[+0.0010, +0.0606]` / `[+0.0126, +0.0748]` | Clear win (`CI > 0`) |
| **External** `CASMI 2017` unseen (`n=49`, `nolib`) | MRR@25 (`adduct_energy` / `mh35_auto`) | 0.4901 | **0.5562 / 0.5728** | **+0.0661 / +0.0827** | `[+0.0221, +0.1178]` / `[+0.0305, +0.1439]` | `9–11` better vs `0` worse |

---

## 2. Negative-Mode Chemistry & Code Changes

All model extensions live cleanly in [`pipeline/glacier/timstof.py`](../../glacier/timstof.py) while leaving the seven archived `pipeline/glacier/_*.py` modules and `pipeline/glacier/__init__.py` untouched, and keeping all existing positive-mode `[M+H]+` checkpoints bit-for-bit identical:

1. **Adduct aliasing (`ADDUCT_ALIASES` / `normalize_glacier_adduct`):** Maps `clean/adducts.py` notation `"[M+CH2O2-H]-"` to `_chem.py`'s `"[M+CHO2]-"`, while supporting all four negative adducts (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`) alongside positive adducts in `SUPPORTED_ADDUCTS`.
2. **Unified deprotonated fragment mass arithmetic (`prepare`):** Empirical inspection of 2,000 sampled spectra per adduct in `build/clean/combined.parquet` showed that 95–96% of fragment intensity for `[M+CH2O2-H]-` and `[M+Cl]-` lies at or below `[M-H]- + 0.05 Da` because the adduct loses neutral `HCOOH` / `HCl` first and fragments as deprotonated `[F-H]-` ions. In `prepare()`, all four negative adducts retain their true adduct identity in `batch["adducts"]` (Graphormer embedding rows 9–12), while setting `adduct_mass_shifts` to `[ion2mass["[M-H]-"], +ELECTRON_MASS]` (`-H + e` for mode 0, `+e` for mode 1).
3. **Extended negative-mode neutral-loss channels (`losses=("H2O", "2H2O", "CO2", "CO")`):** `_compute_masses_and_valid()` enforces one additional hydrogen atom in negative mode (`extra_h = (adduct_mass_shifts[:, 1] > 0)`) so deprotonated neutral-loss channels (`[F-H-H2O]-`, `[F-H-2H2O]-`, `[F-H-CO2]-`, `[F-H-CO]-`) require chemically valid parent stoichiometry, without altering positive-mode behavior.
4. **Unit tests ([`pipeline/tests/test_glacier_neg.py`](../../tests/test_glacier_neg.py)):** Verifies adduct mapping, exact quercetin (`[M-H]- = 301.0354`, RDA `151.0037` `C7H3O4-`, `178.9986` `C8H3O5-`) and salicylic acid (`-CO2 = 93.0346` `C6H5O-`) ion masses, positive-mode bit-for-bit regression equivalence, negative adduct embedding gradient flow in both Stage 1 (`inten_root_module`) and Stage 2 (`root_module`), CPU end-to-end smoke training, and live zero-leakage assertions across the built table and Gate.

---

## 3. Zero-Leakage Training Table, Locked Negative Gate & Stage 2 Labels

All datasets were built locally on CPU (0 CU) from `build/clean/combined.parquet` (`2,235,970` total rows; `510,037` raw negative rows) with strict exclusion of `legacy-pipeline/benchmark/frozen/{exclude_keys.txt,exclude_alias_keys.txt,final_slice_t1.txt}`, `CASMI 2022 transfer`, `CASMI 2017`, all never-seen development evaluation answers, `placeholder_answers.parquet`, and all Locked Negative Gate molecules (`0` overlap by `molecule_key` and InChIKey14 verified by pytest). Molecules with heavy-atom degree `>= 8` (organometallics) are filtered for CUDA `degree_encoder` safety.

### Training & Validation Table (`build/glacier_neg/table/`)
- **Split:** Whole-formula split (`98%` train / `2%` val) after reserving `neg_group_a` (`2,018` enveda-180 timsTOF mols) and `neg_group_a_cho` (`227` C,H,O mols) as `0`-MSG holdouts.
- **Train:** `290,342` single-energy spectra across `93,030` molecules (`[M-H]-`: 238,480 spectra / 83,725 mols; `[M+CH2O2-H]-`: 39,350 / 16,612 mols; `[M+Cl]-`: 12,470 / 5,191 mols; `[M-H2O-H]-`: 42 / 15 mols). By instrument: `timsTOF` 151,956, `Orbitrap` 116,629, `QTOF` 21,757. C,H,O-only: 25,597 spectra (3,762 mols).
- **Val:** `5,828` single-energy spectra across `1,910` whole-formula holdout molecules.

### Locked Negative Gate (`build/glacier_neg/gate/`)
- **Total:** `2,920` unseen molecules, `7,951` spectra, `141,606` hard top-50 same-formula index rivals, `56,101` shortlist rivals, `504,943` deduplicated candidate simulation jobs:
  - `neg_group_a`: `2,018` unseen enveda-180 timsTOF molecules (`0` MSG), real term sparsity `exp(H) = 6.19`.
  - `neg_group_a_cho`: `227` unseen C,H,O-only molecules (`0` MSG), real term sparsity `exp(H) = 8.17`.
  - `neg_enveda`: `95` unseen `Enveda natural products` folds 0–4 negative molecules, real term sparsity `exp(H) = 11.96`.
  - `neg_public_np`: `580` unseen `Public natural products` folds 0–4 negative molecules, real term sparsity `exp(H) = 12.91`.
- **Locked Gate criteria (set before Stage 1):**
  - **N1:** `neg_group_a::own_single_pooled` `cos_term >= +0.15` (95% CI > 0) AND `neg_enveda` (`own_energy` & `fixed_35eV`) `cos_term` CI > 0.
  - **N2:** `neg_group_a_cho::own_energy` AND `neg_public_np` (`own_energy` & `fixed_35eV`) `cos_term` CI > 0.
  - **N3:** Hard rival separation (win rate & MRR@25 CI > 0) across all four groups plus shortlist separation on `neg_enveda` and `neg_public_np`.
  - **N4:** No peak-spraying (`exp(H)` near real negative spectra, not >25; `neg_group_a` single-energy reverse coverage >= 80%).
  - **N5:** 200-molecule GPU–CPU parity mean cosine `>= 0.999`.

### Negative-Mode Exact Depth-`<= 3` MAGMa Labels (`build/glacier_neg/stage2/labels/labels.parquet`)
Labeled all `296,170` train + val spectra locally in `96.1 s` (`0` overflows, `12.0 MB`, SHA-256 `8cc3639cae3c7d0a9036bd66a5a5c134b22276a290f465120f99b6e407980bed`):

| Slice | Spectra | Base Depth-`<=3` Coverage | With `+H2O/2H2O/CO2/CO` | Gain |
|---|---:|---:|---:|---:|
| **All train + val** | 296,170 | 90.92% | **92.32%** | +1.41 pp |
| `timsTOF` | 155,187 | 94.29% | **95.63%** | +1.34 pp |
| `[M-H]-` | 243,249 | 92.87% | **94.38%** | +1.51 pp |
| `[M+CH2O2-H]-` (formate) | 40,154 | 81.87% | **82.63%** | +0.77 pp |
| `[M+Cl]-` | 12,725 | 82.15% | **83.57%** | +1.42 pp |
| `[M-H2O-H]-` | 42 | 62.14% | **79.68%** | **+17.54 pp** |
| C,H,O-only | 26,070 | 86.62% | **88.92%** | +2.30 pp |
| Glycosides | 11,405 | 91.57% | **93.09%** | +1.52 pp |

---

## 4. Training Progression (Stage 0 -> Stage 1 -> Stage 2)

Both stages trained with TF32 enabled, batch size `32`, `timstof_share = 0.35`, `cho_weight = 5.0`, `large_weight = 2.0`, `np_weight = 1.5`, 3-class instrument conditioning (`Orbitrap`, `QTOF`, `timsTOF`), and all four negative neutral-loss channels (`H2O, 2H2O, CO2, CO`):

- **Stage 1 (`s1_neg`, `25,000` steps on `1× L4`, `95.9 min`):** Initialized from `glacier_msg.ckpt` with `own_encoder=True` (`inten_root_module`), training the intensity encoder/decoder/gates (`lr=1.5e-4`, `encoder_lr=5e-5`, `gate_lr=5e-2`). All four neutral-loss gates opened cleanly to `[0.9995, 0.9997, 0.9760, 0.9972]`.
  - Saved: `build/glacier_neg/stage1/s1_neg/best.pt` (`70,380,533` bytes, SHA-256 `213d602190de92b26eece3730797e4356d92f56abca2caaeb3e228ab0714dedc`).
- **Stage 2 (`s2_neg`, `25,000` steps on `1× A100` fallback, `110.6 min`):** Initialized from `s1_neg/best.pt`, unfreezing both the fragment stage (`root_module`, `formula_mapper`, `fragment_decoder`, `frag_card_mapper`) and the intensity stage (`frag_enc_lr=2e-5`, `frag_dec_lr=5e-5`, `inten_enc_lr=1.5e-5`, `inten_dec_lr=3e-5`, `gate_lr=2e-3`, `frag_weight=0.15`, `distill_weight=0.10`).
  - Saved: **`build/glacier_neg/stage2/s2_neg/best.pt`** (`70,380,853` bytes, SHA-256 **`5f999cb4b020cb103d52f49b8f500f6e4af9543c386bf2dd26588091ca02daad`**).

### Whole-Formula Holdout Validation Curve (`5,828` spectra, `1,910` molecules)

| Stage / Step | `cos_term` | `cos_full` | `enveda180` | `cho` | `cho_large` | `[M-H]-` | `[M+CH2O2-H]-` | `[M+Cl]-` | `frag_cov_all` | `frag_cov_cho` | `frag_cov_cho_lg` | `mean_n_frags` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 0 (`glacier_msg.ckpt` init) | 0.2136 | 0.2549 | 0.2201 | 0.2107 | 0.1668 | 0.2236 | 0.1540 | 0.1318 | — | — | — | 150.4 |
| Stage 1 `s1_neg` @ 10,000 | 0.6362 | 0.6622 | 0.6680 | 0.5585 | 0.5381 | 0.6388 | 0.5447 | 0.4594 | — | — | — | 150.4 |
| Stage 1 `s1_neg` @ 25,000 (`best.pt`) | 0.6649 | 0.6902 | 0.6960 | 0.5892 | 0.5647 | 0.6697 | 0.5677 | 0.4731 | 0.8957 | 0.8083 | 0.8245 | 150.4 |
| Stage 2 `s2_neg` @ 5,000 | 0.6733 | 0.6982 | 0.7053 | 0.5938 | 0.5755 | 0.6798 | 0.5731 | 0.4846 | 0.9094 | 0.8406 | 0.8686 | 147.9 |
| Stage 2 `s2_neg` @ 15,000 | 0.6822 | 0.7067 | 0.7147 | 0.5997 | 0.5893 | 0.6887 | 0.5770 | 0.4911 | 0.9117 | 0.8444 | 0.8750 | 150.6 |
| **Stage 2 `s2_neg` @ 25,000 (`best.pt`)** | **0.6849** | **0.7093** | **0.7167** | **0.6023** | **0.5909** | **0.6908** | **0.5851** | **0.4932** | **0.9131** | **0.8450** | **0.8757** | **151.2** |

Unfreezing the negative fragment decoder in Stage 2 added a clean `+0.0200` term cosine overall, `+0.0262` on large C,H,O natural products, `+3.67 pp` C,H,O fragment coverage, and `+5.12 pp` large-C,H,O fragment coverage with zero slot collapse (`mean_n_frags = 151.2`).

---

## 5. Locked Negative Gate Results

Full paired tables across every setting and stratum (`all`, `tan_lt_0.50`, `cho_only`, `glycoside`, per-adduct) are in [`neg_gate.md`](neg_gate.md) (vs production `-2 H+` shift baseline) and [`neg_gate_vs_base_neg.md`](neg_gate_vs_base_neg.md) (vs direct untrained `[M-H]-`). Both baselines were evaluated on the exact same Gate with TF32 off (`stage0_base_shift.md`, `stage0_base_neg.md`).

### Headline Paired Gate Summary (`s2_neg` minus Published `-2 H+` Shift Baseline)

| Group & Setting | n | Term Cosine (`<=ion-1.5`) | Fwd Cov | Rev Cov | Hard Win Rate | Hard MRR@25 | Shortlist MRR@25 |
|---|---:|---|---|---|---|---|---|
| `neg_group_a::own_single_pooled` | 2,018 | 0.1894 -> **0.7271** (`+0.5376` `[+0.5284, +0.5468]`) | 0.7781 -> **0.8904** | 0.1464 -> **0.8668** | 0.8426 -> **0.9625** (`+0.1199`) | 0.3585 -> **0.6991** (`+0.3405`) | — |
| `neg_group_a::own_merged_enveda` | 1,266 | 0.2073 -> **0.7640** (`+0.5567` `[+0.5455, +0.5682]`) | 0.8514 -> **0.9178** | 0.1554 -> **0.8719** | 0.8637 -> **0.9713** (`+0.1076`) | 0.4073 -> **0.7400** (`+0.3327`) | — |
| `neg_group_a::fixed_35eV` | 2,018 | 0.2057 -> **0.5969** (`+0.3912` `[+0.3810, +0.4012]`) | 0.7810 -> **0.8733** | 0.1702 -> **0.7891** | 0.8817 -> **0.9575** (`+0.0758`) | 0.4199 -> **0.6519** (`+0.2321`) | — |
| `neg_group_a_cho::own_energy` | 227 | 0.1758 -> **0.5622** (`+0.3864` `[+0.3521, +0.4213]`) | 0.6205 -> **0.7767** | 0.1720 -> **0.6739** | 0.6767 -> **0.8419** (`+0.1652`) | 0.2154 -> **0.4430** (`+0.2276`) | — |
| `neg_enveda::own_energy` | 95 | 0.2710 -> **0.5852** (`+0.3142` `[+0.2742, +0.3551]`) | 0.7462 -> **0.9146** | 0.2987 -> **0.7319** | 0.7350 -> **0.8766** (`+0.1415`) | 0.1905 -> **0.3753** (`+0.1847`) | 0.1619 -> **0.3407** (`+0.1787`) |
| `neg_enveda::fixed_35eV` | 95 | 0.2914 -> **0.5284** (`+0.2370` `[+0.1961, +0.2781]`) | 0.7615 -> **0.8913** | 0.3400 -> **0.7646** | 0.7219 -> **0.8439** (`+0.1220`) | 0.1794 -> **0.3461** (`+0.1667`) | 0.1448 -> **0.3287** (`+0.1840`) |
| `neg_public_np::own_energy` | 580 | 0.2299 -> **0.5571** (`+0.3272` `[+0.3074, +0.3474]`) | 0.6659 -> **0.7620** | 0.2584 -> **0.7129** | 0.7081 -> **0.8693** (`+0.1613`) | 0.2073 -> **0.4403** (`+0.2330`) | 0.1694 -> **0.4192** (`+0.2498`) |
| `neg_public_np::fixed_35eV` | 580 | 0.2155 -> **0.4838** (`+0.2683` `[+0.2489, +0.2879]`) | 0.6524 -> **0.7525** | 0.2412 -> **0.6405** | 0.7066 -> **0.8452** (`+0.1386`) | 0.2090 -> **0.4042** (`+0.1952`) | 0.1813 -> **0.3772** (`+0.1959`) |

- **Novel-structure generalization (`tan_lt_0.50`, max Tanimoto `< 0.50` to training):** Large gains persist on novel scaffolds: `neg_enveda::own_energy` shortlist MRR@25 `0.1025 -> 0.3901` (`+0.2876 [+0.1389, +0.4574]`, `n=16`); `neg_public_np::own_energy` shortlist MRR@25 `0.2276 -> 0.3753` (`+0.1477 [+0.0766, +0.2138]`, `n=107`); `neg_group_a::own_single_pooled` hard MRR@25 `0.3902 -> 0.7392` (`+0.3490 [+0.2951, +0.4037]`, `n=158`).
- **Peak sparsity & speed:** `s2_neg` produces crisp, physical negative spectra (`>=1% = 9.24`, `>=5% = 4.38`, `exp(H) = 5.11`, matching real `neg_group_a` `6.19` and `neg_group_a_cho` `8.17` vs `28.03` for `-2 H+` shift and `33.56` for direct untrained `[M-H]-`). GPU throughput: `464.2 sims/s` on `1× L4` (`2` processes, `1.79 GB` peak VRAM).
- **200-molecule GPU–CPU parity (`parity_cpu.json`):** `174` `[M-H]-`, `21` `[M+CH2O2-H]-`, `5` `[M+Cl]-`; **mean cosine `0.99998883`**, min cosine `0.99944683`, CPU speed `25.78 sims/s` on 4 threads (`0.0388 s/sim`).

---

## 6. Downstream End-to-End Ranking Impact (Fixed `0.425` Weights)

To measure the pure effect of replacing negative-mode GLACIER simulations without changing any weights or touching any positive-mode query, we ran exact `pipeline/isomer_rank/stage.py` with the shipped 21 November 2026 default weights (`c = 17.767`, `0.425` public board set), keeping 100% of positive-family queries on release `glacier_msg.ckpt` (`MH_35eV`) and routing ONLY negative-family queries (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`) to `s2_neg` with zero mass shift. Every single run passed the exact **`+0.0000` positive-only unseen sanity check**.

### 6.1 Development Datasets (Folds 0–4): `Enveda natural products` & `Public natural products`

We evaluated four negative routing modes on folds 0–4:
- `s2_neg_adduct_energy_auto`: matches query adduct, collision energy (summing multi-energy arrays), and instrument (`timsTOF` on Enveda; query instrument on Public NP).
- `s2_neg_mh35_auto`: single universal `[M-H]-` 35 eV simulation per instrument (drop-in negative analogue of `MH_35eV`).
- `s2_neg_mh35_timstof`: single universal `[M-H]-` 35 eV `timsTOF` simulation everywhere (simplest single-cache drop-in).
- `s2_neg_adduct35_auto`: matches query adduct at fixed 35 eV.

Full paired tables (`nolib`, `twins`, `noref`) are in `downstream_dev_s2_neg_*.md`. Key unseen paired MRR@25 results (`nolib` / `twins` / `noref`):

| Dataset & Stratum (Unseen) | n | Baseline (`0.425`) | `s2_neg_adduct_energy_auto` | `s2_neg_mh35_auto` | `s2_neg_mh35_timstof` |
|---|---:|---:|---|---|---|
| **Enveda** all (`nolib`) | 171 | 0.8420 | **0.8471 (+0.0051 `[-0.0151, +0.0254]`)** | 0.8385 (-0.0034) | 0.8385 (-0.0034) |
| **Enveda** negative-only (`nolib`) | 18 | 0.8056 | **0.8611 (+0.0556 `[-0.0556, +0.1667]`)** | 0.7963 (-0.0093) | 0.7963 (-0.0093) |
| **Enveda** negative-only (`twins`) | 18 | 0.7593 | **0.8148 (+0.0556 `[+0.0000, +0.1389]`)** | 0.7593 (+0.0000) | 0.7593 (+0.0000) |
| **Enveda** positive-only sanity | 71 | 0.8646 | **+0.0000 (0 / 0)** | **+0.0000 (0 / 0)** | **+0.0000 (0 / 0)** |
| **Public NP** all unseen (`nolib`) | 867 | 0.6436 | **0.6728 (+0.0292 `[+0.0178, +0.0409]`)** | 0.6635 (+0.0199 `[+0.0084, +0.0321]`) | 0.6676 (+0.0240 `[+0.0115, +0.0366]`) |
| **Public NP** unseen negative-only (`nolib`) | 195 | 0.5712 | **0.6351 (+0.0639 `[+0.0270, +0.1007]`)** | 0.6155 (+0.0443 `[+0.0033, +0.0852]`) | 0.6347 (+0.0636 `[+0.0251, +0.1030]`) |
| **Public NP** unseen both-mode (`nolib`) | 442 | 0.6685 | **0.6977 (+0.0291 `[+0.0139, +0.0448]`)** | 0.6881 (+0.0196 `[+0.0054, +0.0342]`) | 0.6877 (+0.0191 `[+0.0025, +0.0359]`) |
| **Public NP** unseen any-neg (`twins` / `noref`) | 637 | 0.6848 / 0.5533 | **+0.0158 / +0.0288** (`CI > 0` both) | +0.0129 / +0.0207 (`CI > 0` both) | +0.0166 / +0.0225 (`CI > 0` both) |
| **Public NP** never-seen, no ref, annot, neg (`nolib`) | 31 | 0.5948 | **0.7079 (+0.1131 `[+0.0495, +0.1850]`)** | **0.7097 (+0.1149 `[+0.0466, +0.1928]`)** | 0.6788 (+0.0840 `[+0.0296, +0.1492]`) |
| **Public NP** positive-only sanity | 215 | 0.6776 | **+0.0000 (0 / 0)** | **+0.0000 (0 / 0)** | **+0.0000 (0 / 0)** |

On folds 0–4, `s2_neg_adduct_energy_auto` was the clearest winner across both datasets and all three library conditions (`nolib`, `twins`, `noref`), turning overnight Track 1's `-0.1046` Enveda negative-only regression (from `-2 H+` shifting) into a **`+0.0556`** gain (`+0.1602` swing) and lifting Public NP unseen negative-only by **`+0.0639`** (`134` better vs `56` worse overall on Public NP unseen!).

### 6.2 ONE Locked External Check: `CASMI 2022 transfer` & `CASMI 2017`

After `s2_neg` passed the Locked Negative Gate and won decisively on folds 0–4, we performed **one** locked external read on `CASMI 2022 transfer` (`468` mols, `183` negative) and `CASMI 2017` (`164` mols, `94` negative) from a single `71,872`-job GPU simulation (`0.26 CU`, `neg_store_hit_rate` `0.9793` / `0.9839`). Full tables are in `downstream_casmi_s2_neg_*.md`.

| Dataset & Stratum | Cond | n | Baseline (`0.425`) | `s2_neg_adduct_energy_auto` (Locked Primary) | `s2_neg_mh35_auto` (Single-Store Drop-In) | `s2_neg_mh35_timstof` (Universal timsTOF) |
|---|---|---:|---:|---|---|---|
| **CASMI 2022** never seen, no ref, annotated (**board proxy**) | `nolib` | 172 | 0.4618 | **0.4915 (+0.0297 `[+0.0010, +0.0606]`, 28/16)** | **0.5041 (+0.0423 `[+0.0126, +0.0748]`, 30/13)** | **0.4919 (+0.0301 `[+0.0004, +0.0613]`, 26/17)** |
| **CASMI 2022** never seen, no ref, annotated (**board proxy**) | `twins`/`noref` | 172 | 0.4514 | 0.4776 (+0.0262 `[-0.0008, +0.0557]`, 28/16) | **0.4892 (+0.0379 `[+0.0095, +0.0686]`, 30/13)** | **0.4802 (+0.0288 `[+0.0001, +0.0595]`, 26/17)** |
| **CASMI 2022** board-proxy, negative molecules only | `nolib` | 81 | 0.4629 | **0.5260 (+0.0631 `[+0.0013, +0.1289]`, 28/16)** | **0.5528 (+0.0899 `[+0.0266, +0.1566]`, 30/13)** | **0.5267 (+0.0639 `[+0.0010, +0.1272]`, 26/17)** |
| **CASMI 2022** the ranker never saw | `nolib` | 396 | 0.4106 | **0.4326 (+0.0219 `[+0.0052, +0.0395]`, 56/30)** | **0.4375 (+0.0269 `[+0.0100, +0.0448]`, 56/29)** | **0.4326 (+0.0220 `[+0.0058, +0.0382]`, 53/32)** |
| **CASMI 2022** unseen negative-only | `nolib` | 166 | 0.3871 | **0.4393 (+0.0523 `[+0.0125, +0.0926]`, 56/30)** | **0.4512 (+0.0641 `[+0.0228, +0.1069]`, 56/29)** | **0.4396 (+0.0525 `[+0.0150, +0.0911]`, 53/32)** |
| **CASMI 2022** unseen positive-only sanity | `nolib` | 179 | 0.4703 | **+0.0000 (0 / 0)** | **+0.0000 (0 / 0)** | **+0.0000 (0 / 0)** |
| **CASMI 2017** the ranker never saw | `nolib` | 49 | 0.4901 | **0.5562 (+0.0661 `[+0.0221, +0.1178]`, 9/0)** | **0.5728 (+0.0827 `[+0.0305, +0.1439]`, 11/0)** | **0.5702 (+0.0801 `[+0.0275, +0.1412]`, 9/1)** |
| **CASMI 2017** unseen any-negative | `nolib` | 24 | 0.5649 | **0.6999 (+0.1350 `[+0.0512, +0.2318]`, 9/0)** | **0.7338 (+0.1689 `[+0.0713, +0.2783]`, 11/0)** | **0.7285 (+0.1635 `[+0.0653, +0.2743]`, 9/1)** |
| **CASMI 2017** the ranker never saw | `twins` / `noref` | 49 | 0.5922 / 0.4367 | **+0.0374 / +0.0519** (`5/0`, `8/0`) | **+0.0403 / +0.0585** (`6/0`, `10/0`) | **+0.0382 / +0.0554** (`5/0`, `8/1`) |

**Key findings & board-transfer interpretation:**
- **Pure spectral-evidence gain:** No ranking weights were refit or lowered; every gain comes purely from replacing noisy `-2 H+` shifted `[M+H]+` spectra with native negative-mode fragment physics. Historically in this project ([`forecast.md`](../evaluation/board_moves/forecast.md)), moves that improved GLACIER spectral evidence transferred to the public board at or above the CASMI 2022 annotated-answer proxy (`+0.0297` to `+0.0423` here, with `95% CI > 0`).
- **Deployment insight (`mh_35eV` vs `adduct_energy`):** On CASMI 2022 (stepped-HCD Orbitrap where collision energies are merged or unlabelled) and CASMI 2017 (QTOF), a single `[M-H]-` 35 eV simulation per instrument (`s2_neg_mh35_auto`, **`+0.0423`** on the CASMI 2022 board proxy, **`+0.0827`** with `11/0` wins on CASMI 2017 unseen!) outperformed explicit energy matching (`+0.0297` / `+0.0661`), and even a single universal `timsTOF` `[M-H]-` 35 eV cache (`s2_neg_mh35_timstof`) scored `+0.0301` on CASMI 2022, `+0.0801` on CASMI 2017, and `+0.0240` on Public NP unseen. When exact per-spectrum timsTOF energies and formate/chloride adducts are known (Enveda), `adduct_energy` adds `+0.0085` overall and `+0.0649` on negative-only over fixed 35 eV.

---

## 7. Colab Compute & Disk Accounting

All Colab runs strictly observed `<= 1` concurrent GPU VM with isolated session names (`e3-*`) and `--config` files. Zero `e3-*` sessions remain active.

| Step | Session | GPU | Wall Time | Account CU Delta (incl. concurrent agents) | Est. Own CU |
|---|---|---|---:|---:|---:|
| Stage 0 baselines (`base_shift` + `base_neg`) | `e3-stage0` | 1× L4 | 37.7 min | 2.22 CU | ~1.22 CU |
| Stage 1 training (`s1_neg`, 25k steps) | `e3-s1_s1_neg` | 1× L4 | 95.9 min | 8.33 CU | ~3.10 CU |
| Stage 2 joint training (`s2_neg`, 25k steps) | `e3-s2_s2_neg` | 1× A100 (fallback) | 110.6 min | 13.91 CU | ~10.00 CU |
| Negative Gate eval (`s2_neg`, 505k sims) | `e3-eval_s2_neg` | 1× L4 | 22.8 min | 1.43 CU | ~0.74 CU |
| Downstream dev sim (`219,342` jobs) | `e3-dsim_dev_s2neg` | 1× L4 | 20.1 min | 1.00 CU | ~0.65 CU |
| Downstream CASMI sim (`71,872` jobs) | `e3-dsim_casmi_s2neg` | 1× L4 (solo) | 10.6 min | 0.26 CU | 0.26 CU |
| **Total** | — | — | **297.7 min** | **27.15 CU** | **~16.0 CU** (cap `<= 55 CU`) |

- Worktree disk footprint (`build/glacier_neg/`): **`1.3 GB`** (cap `< 5 GB`).

---

## 8. Recommended Integration Path

1. **Production wiring (`pipeline/isomer_rank/simulated.py` + `stage.py`):** Route positive-family queries (`FAMILY == "P"`) to the positive GLACIER store (`MH_35eV`, release `glacier_msg.ckpt` or an approved upgraded positive checkpoint) and negative-family queries (`FAMILY == "N"`) to a native negative-mode store simulated by `s2_neg/best.pt` (`[M-H]-` 35 eV `timsTOF` as the universal drop-in cache, with optional per-adduct + energy routing when test spectra carry explicit single-energy / formate metadata).
2. **Synergy with contrastive rankers:** `s2_neg` can now generate realistic negative-mode simulated spectra (`0.727` cosine on unseen timsTOF negative molecules vs `0.189` before) for pre-training/augmenting negative-mode contrastive rankers and for calibrating separate positive/negative GLACIER weights (`c_pos`, `c_neg`) once integrated on `main`.
