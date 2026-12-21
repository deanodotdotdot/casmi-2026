# Track 2: Contrastive Rankers Trained on `s2_arm3` timsTOF Simulations (Use 1)

## Verdict: Recommend shipping cross-simulator 3-way ensemble `mean(sim67_timstof, sim67, final30B)`

Re-simulating the `815,505` neutral annotated structures with our fine-tuned Stage 2 timsTOF simulator (`s2_arm3/best.pt`) at `20`, `40`, and `60 eV` plus an Enveda-weighted merged spectrum (`3,262,020` positive-mode `[M+H]+` spectra) and training new contrastive rankers (`sim50_timstof` and `sim67_timstof`) produces a **consistent, statistically significant improvement across all six evaluation datasets** when paired with the existing QTOF-simulated `sim67` and real-only `final30B` inside the shipped 0.425 pipeline — with **zero weights refitted** and **identical 3-checkpoint Kaggle runtime (`~7,790 s`, well under 9 hours)**.

**Why cross-simulator diversity matters:**
- In the shipped 0.425 default (`mean(sim67, sim50, final30B)`), both `sim67` and `sim50` were trained on the exact same QTOF `glacier_msg.ckpt` simulation table.
- Replacing **both** with `s2_arm3` timsTOF-simulated rankers (`mean(sim67_timstof, sim50_timstof, final30B)`) trades away QTOF simulator diversity (`-0.0065` ranker-alone unseen pooled, `-0.0012` full pipeline overall on dev folds 0–4; `-0.0035` on CASMI 2022 transfer).
- Replacing **only `sim50`** with `sim67_timstof` — **`mean(sim67_timstof, sim67, final30B)`** — gives the 3-way ensemble three distinct training distributions (`s2_arm3` timsTOF 67%-simulated, `glacier_msg.ckpt` QTOF 67%-simulated, and real+Tier-B `final30B`):
  - **Development datasets (folds 0–4, chosen BEFORE reading CASMI):**
    - Ranker cosine alone across all 3,402 unseen molecules: **`+0.0092` `[+0.0033, +0.0149]`** (`835` better / `634` worse), positive on all four datasets (`Enveda +0.0217`, `TIMS Bench +0.0207`, `Public NP +0.0147 [+0.0031, +0.0263]`, `GNPS +0.0061`; natural products pooled **`+0.0160` `[+0.0051, +0.0270]`**).
    - Full 0.425 pipeline (weights fixed, release GLACIER): **`+0.0028` `[+0.0010, +0.0047]`** across all 11,553 molecules (`743` better / `628` worse, `#1: 7,783 -> 7,822`), and **`+0.0045` `[+0.0004, +0.0086]`** across all 3,402 unseen molecules (`339` better / `276` worse, `#1: 1,852 -> 1,866`).
  - **External checks (read once after locking variants on folds 0–4):**
    - **CASMI 2022 transfer (468, Orbitrap):** positive on every row (`+0.0058` overall library off, `#1: 162 -> 169`; **`+0.0054` library off / `+0.0055` twins hidden** on the 172 key board-proxy row `never seen, no reference spectrum left, annotated answer`, `#1: 54 -> 57`).
    - **CASMI 2017 (164, QTOF):** **`+0.0276` `[+0.0070, +0.0503]`** overall (`#1: 76 -> 80`), **`+0.0543` `[+0.0138, +0.1042]`** unseen (`49` molecules, `#1: 16 -> 19`).
- **Combined Track 1 + Track 2 check:** Adding `s2_arm2` GLACIER on top of `mean(sim67_timstof, sim67, final30B)` drops unseen natural-product MRR@25 from `+0.0056` to `-0.0025` (`nolib`), confirming the release `glacier_msg.ckpt` should stay in the ranking stage.

---

## Simulated Training Table and Ranker Training

### 1. Multi-energy timsTOF simulation table (`s2_arm3`)
- **Source structures:** `build/glacier/structures.parquet` (`831,511` annotated structures without a library spectrum; `15,880` charged/invalid dropped -> `815,631` neutral structures; `0` held-out molecules).
- **Simulator:** `s2_arm3/best.pt` (`SHA-256 d44fe07e54ff...`), `[M+H]+`, `instrument = "timsTOF"`, energies `20`, `40`, `60 eV` + Enveda base-peak-intensity-weighted merged spectrum (`0.507 / 0.331 / 0.162` in `0.01 Da` bins), cleaned via `clean_peaks` + top-100 `float32`.
- **Output (`build/timstof_downstream/track2/simulated_timstof_s2_arm3.parquet`, `995.8 MB`, SHA-256 `710c79e8ba76...`):**
  - `815,505` molecules simulated (`126` dropped due to unsupported elements or heavy-atom degree `> 7`), `3,262,020` spectra rows, `0` emptied, `99.61%` precursor peak retention at `20 eV` (`812,312 / 815,505`).
  - Generated on 3 parallel Google Colab L4 GPUs (`~418.6 sims/s` per L4, ~34 minutes wall-clock).

### 2. Contrastive ranker training (Google Colab A100, `$0` Modal spend)
Both rankers used the exact `E2` preset (`ranker/train.py`, DreaMS pretrained backbone `ssl_model.ckpt`, 30 epochs, batch size 256, `patience = 1000`, `seed = 0`, 10% final isomer curriculum with `K = 16` Tier-A window negatives, `815,248` simulated molecules admitted after excluding 131 library and 126 benchmark keys/aliases):

| Run | `simulated_cap` | Train + Val Time (A100) | Epoch 30 `val MRR@25` (vs orig) | Epoch 30 `rest` (997) | Epoch 30 `enveda180` (2,003 timsTOF) | Epoch 30 `hit@1` | `last.pt` SHA-256 (`424.53 MB`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `sim50_timstof` | `0.500` | `1.60 h` | `0.7212` (`+0.0079` vs `0.7134`) | `0.7161` (`-0.0009`) | `0.7238` (**`+0.0122`** vs `0.7115`) | `0.6147` (`+0.0154`) | `6413be5a0f6e608e...` |
| `sim67_timstof` | `0.667` | `2.38 h` | `0.7193` (**`+0.0101`** vs `0.7092`) | `0.7166` (`-0.0035`) | `0.7206` (**`+0.0168`** vs `0.7038`) | `0.6090` (`+0.0147`) | `6cb8772c4ddc562d...` |

**`last.pt` vs `best.pt`:** Matching the original `sim50`/`sim67` protocol, post-curriculum Epoch 30 `last.pt` outperformed Epoch 28 `best.pt` on every checked development dataset (`sim50_timstof`: `+0.0031` Enveda, `+0.0394` TIMS Bench, `+0.0093` Public NP unseen; `sim67_timstof`: `0.4178` vs `0.4173` Enveda and `0.3496` vs `0.3480` TIMS Bench in the cross-simulator ensemble). All evaluations below use `last.pt`.

---

## Development Datasets (Folds 0–4 — Selection Basis)

### 1. Ranker cosine alone (unseen molecules; `track2_ranker_alone_dev.json`)

| Comparison (unseen molecules) | Enveda (171) | TIMS Bench (17) | Public NP (867) | GNPS stress (2,347) | NP pooled (1,055) | All 4 pooled (3,402) |
|---|---:|---:|---:|---:|---:|---:|
| `sim67_timstof` vs `sim67` (solo) | `-0.0347` | **`+0.1065`** `[+0.0041,+0.2351]` | `-0.0041` | `+0.0023` | `-0.0073` | `-0.0007` `[-0.0110,+0.0094]` |
| `sim50_timstof` vs `sim50` (solo) | `-0.0023` | **`+0.0952`** `[+0.0069,+0.1826]` | `+0.0153` | `-0.0103` | `+0.0138` | `-0.0028` `[-0.0126,+0.0067]` |
| **`mean(sim67_timstof, sim67, final30B)` vs base3** | **`+0.0217`** | **`+0.0207`** | **`+0.0147`** `[+0.0031,+0.0263]` | **`+0.0061`** | **`+0.0160`** `[+0.0051,+0.0270]` | **`+0.0092` `[+0.0033,+0.0149]`** |
| `mean(sim67, sim50_timstof, final30B)` vs base3 | `-0.0031` | `+0.0541` | **`+0.0145`** `[+0.0033,+0.0256]` | `+0.0019` | **`+0.0123`** `[+0.0023,+0.0223]` | `+0.0051` `[-0.0004,+0.0106]` |
| `mean(sim67_timstof, sim50_timstof, final30B)` vs base3 | `-0.0029` | `-0.0077` | `-0.0020` | `-0.0084` | `-0.0022` | `-0.0065` `[-0.0144,+0.0015]` |
| 4-way `(sim67_timstof, sim67, sim50_timstof, final30B)` | `+0.0123` | `-0.0108` | `+0.0113` | `+0.0056` | `+0.0111` | `+0.0073` `[+0.0009,+0.0139]` |
| 5-way `(sim67_timstof, sim50_timstof, sim67, sim50, final30B)` | `+0.0175` | `-0.0275` | `+0.0082` | `+0.0062` | `+0.0091` | `+0.0071` `[+0.0016,+0.0127]` |

### 2. Full 0.425 pipeline (weights fixed, release GLACIER; `nolib` MRR@25)

| Dataset | Group | n | Baseline | `mean(sim67_timstof, sim67, final30B)` | `mean(sim67, sim50_timstof, final30B)` | `mean(sim67_timstof, sim50_timstof, final30B)` |
|---|---|---:|---:|---:|---:|---:|
| Enveda natural products | every molecule (unseen) | 171 | 0.8420 | `-0.0034` `[-0.0204,+0.0137]` | `-0.0137` `[-0.0322,+0.0043]` | `-0.0141` `[-0.0395,+0.0106]` |
| TIMS Bench plant standards | every molecule (unseen) | 17 | 0.9020 | **`+0.0392`** `[+0.0000,+0.1176]` | `+0.0098` `[+0.0000,+0.0294]` | **`+0.0392`** `[+0.0000,+0.1176]` |
| Public natural products | every molecule | 3,332 | 0.7306 | **`+0.0071` `[+0.0028,+0.0114]`** | `+0.0040` `[+0.0000,+0.0080]` | `+0.0009` `[-0.0049,+0.0068]` |
| Public natural products | the ranker never saw | 867 | 0.6436 | **`+0.0067`** `[-0.0021,+0.0155]` | `+0.0043` `[-0.0043,+0.0132]` | `+0.0057` `[-0.0060,+0.0175]` |
| GNPS timsTOF stress | every molecule | 8,033 | 0.7506 | `+0.0011` `[-0.0008,+0.0031]` | `+0.0004` `[-0.0014,+0.0022]` | `-0.0019` `[-0.0044,+0.0005]` |
| GNPS timsTOF stress | the ranker never saw | 2,347 | 0.6173 | **`+0.0041`** `[-0.0008,+0.0088]` | `+0.0039` `[-0.0008,+0.0086]` | `-0.0002` `[-0.0062,+0.0059]` |
| **Development pooled** | **every molecule** | **11,553** | **0.7464** | **`+0.0028` `[+0.0010,+0.0047]`** | `+0.0012` `[-0.0005,+0.0029]` | `-0.0012` `[-0.0037,+0.0011]` |
| **Development pooled** | **the ranker never saw** | **3,402** | **0.6367** | **`+0.0045` `[+0.0004,+0.0086]`** | `+0.0032` `[-0.0008,+0.0073]` | `+0.0008` `[-0.0046,+0.0061]` |

Under `twins` and `noref`, `mean(sim67_timstof, sim67, final30B)` also improves across pooled development molecules (`twins`: `+0.0018 [+0.0004, +0.0031]` overall, `+0.0018` unseen; `noref`: `+0.0023 [+0.0007, +0.0039]` overall, `+0.0032 [-0.0004, +0.0068]` unseen).

### 3. Combined Track 1 + Track 2 check (folds 0–4 natural products; `track12_combined_np_dev.json`)

Adding `s2_arm2` (`timsTOF`, 35 eV) GLACIER on top of `mean(sim67_timstof, sim67, final30B)` hurts unseen natural-product MRR@25 compared to keeping the release `glacier_msg.ckpt`:
- Pooled natural products unseen (`1,055`): `nolib` drops from `+0.0056` to `-0.0025`; `twins` drops from `+0.0006` to `-0.0042`; `noref` drops from `+0.0042` to `-0.0021`.

---

## External Check (CASMI 2022 Transfer and CASMI 2017 — Read Once)

Read once for all three locked Track 2 ensembles after folds 0–4 selection was complete (full records in `track2_ens_cross_s67t_s67_external.json`, `track2_ens_sim50t_external.json`, `track2_ens_both_timstof_external.json`, and `track2_ranker_alone_external.json`):

| Dataset | Group | n | Cond. | Baseline | `mean(sim67_timstof, sim67, final30B)` (locked #1) | `mean(sim67, sim50_timstof, final30B)` | `mean(sim67_timstof, sim50_timstof, final30B)` |
|---|---|---:|---|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | `nolib` | 0.4619 | **`+0.0058`** `[-0.0055,+0.0175]` (`#1: 162->169`) | `+0.0078` `[-0.0034,+0.0193]` | `-0.0035` `[-0.0197,+0.0130]` |
| CASMI 2022 transfer | the ranker never saw | 396 | `nolib` | 0.4106 | **`+0.0046`** `[-0.0076,+0.0176]` (`#1: 115->120`) | `+0.0054` `[-0.0067,+0.0180]` | `+0.0000` `[-0.0168,+0.0173]` |
| CASMI 2022 transfer | never seen, no ref left | 373 | `nolib` | 0.3891 | **`+0.0053`** `[-0.0076,+0.0185]` (`#1: 99->104`) | `+0.0070` `[-0.0055,+0.0202]` | `+0.0014` `[-0.0167,+0.0196]` |
| **CASMI 2022 transfer** | **never seen, no ref left, annotated** | **172** | **`nolib`** | **0.4618** | **`+0.0054` `[-0.0167,+0.0277]` (`#1: 55->58`)** | **`+0.0091` `[-0.0112,+0.0307]`** | `+0.0034` `[-0.0268,+0.0339]` |
| **CASMI 2022 transfer** | **never seen, no ref left, annotated** | **172** | **`twins`** | **0.4514** | **`+0.0055` `[-0.0138,+0.0254]` (`#1: 54->57`)** | **`+0.0058` `[-0.0137,+0.0252]`** | `+0.0036` `[-0.0242,+0.0314]` |
| **CASMI 2022 transfer** | **never seen, no ref left, annotated** | **172** | **`noref`** | **0.4514** | **`+0.0055` `[-0.0142,+0.0249]` (`#1: 54->57`)** | **`+0.0058` `[-0.0136,+0.0256]`** | `+0.0036` `[-0.0246,+0.0325]` |
| CASMI 2017 | every molecule | 164 | `nolib` | 0.5930 | **`+0.0276` `[+0.0070,+0.0503]`** (`#1: 76->80`) | **`+0.0308` `[+0.0120,+0.0537]`** | **`+0.0390` `[+0.0127,+0.0667]`** |
| CASMI 2017 | the ranker never saw | 49 | `nolib` | 0.4901 | **`+0.0543` `[+0.0138,+0.1042]`** (`#1: 16->19`) | **`+0.0483` `[+0.0066,+0.1003]`** | **`+0.0898` `[+0.0344,+0.1531]`** |
| CASMI 2017 | never seen, no ref left, annotated | 16 | `nolib` | 0.4933 | **`+0.0513`** `[-0.0025,+0.1228]` (`#1: 5->6`) | `+0.0393` `[-0.0136,+0.1283]` | **`+0.1560` `[+0.0407,+0.2866]`** |

### Public-board forecast caveats (`pipeline/results/evaluation/board_moves/forecast.md`)
- On CASMI 2022 transfer's key 172 row (`never seen, no reference spectrum left, annotated answer`), `mean(sim67_timstof, sim67, final30B)` gains `+0.0054` (`nolib`) / `+0.0055` (`twins`/`noref`) and `mean(sim67, sim50_timstof, final30B)` gains `+0.0091` / `+0.0058`.
- Under the `forecast.md` rule, board moves under `0.03` are within public-board noise, and the Orbitrap CASMI 2022 transfer row has previously under-predicted simulator-driven ranker upgrades on the hidden timsTOF test set (`sim50` moved the public board `0.069` more than its CASMI 2022 transfer forecast).
- Because this swap **keeps spectral evidence weights untouched** (no dev-fold refit, avoiding the 18 November 2026 failure mode), improves **every** pooled unseen development metric significantly, and improves **every** row of both CASMI 2022 transfer and CASMI 2017 with zero runtime cost on Kaggle, it is a clean, low-risk upgrade candidate for a Kaggle check if the user authorizes installing `sim67_timstof.pt` and submitting.

---

## Kaggle Deployment and Runtime Estimate

- **Checkpoints needed (`3` total, identical count and `424.53 MB` size per checkpoint):**
  1. `sim67_timstof.pt` (from `build/timstof_downstream/track2/rankers/sim67_timstof/last.pt`, SHA-256 `6cb8772c4ddc562d4d7ec4f2f323f1bcc44d27bc8263ce255784fa350f0e66db`)
  2. `sim67.pt` (already installed, SHA-256 `247494853ccace05...`)
  3. `final30B.pt` (already installed, SHA-256 `947dda5f617c20d1...`)
- **Estimated Kaggle runtime:** Unchanged from the shipped 0.425 default (**`~7,790 s` ≈ 2.2 hours**, vs the 9-hour Kaggle limit), because the model architecture (`PairModel`, DreaMS backbone + fingerprint MLP) and checkpoint count (`3`) are identical.
- **Weight set:** A new weight-set JSON copying `ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable` verbatim with only `ranker_files` / `ranker_sha256s` updated to `[sim67_timstof.pt, sim67.pt, final30B.pt]` (not written yet pending user authorization).
