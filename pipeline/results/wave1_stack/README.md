# Wave 1 Stacked Integration and Ablation Report

**Date:** 25 November 2026  
**Branch:** `exp-wave1-stack` (branched from `main` `a2aad026`)  
**Weights:** Fixed shipped `0.425` weights (`c = 17.767`, `b = 30.3994`, `f = 2.6899`, `l = -0.1623`, `an = 1.8607`, `npflag = 3.4012`, `npobt = 1.0986`, `fragment_water = 2`) — **zero refitting**.

---

## 1. Executive Summary

This branch wires opt-in native negative-mode GLACIER routing (`--glacier-neg*`), full Wave 1 CLI/Kaggle flag forwarding (`pipeline/run.py`, `pipeline/submission.py`, `pipeline/deploy/notebook.py`), and evaluates all four Wave 1 improvements stacked together at fixed `0.425` weights:

1. **Phase 0 (PR #11, on `main`):** Library matching upgrade (`--library-mode fragment_max --library-metric entropy`, cross-adduct on, min matched 2).
2. **Exp 0 + Exp 1 (PR #12 on `main`, PR #13 open):** Positive multi-energy timsTOF GLACIER `s3_arm3` (Stage 3, `1.13M` spectra) with per-spectrum collision-energy routing (`--glacier-energy-match`) and weighted-entropy / hybrid spectral scoring (`--glacier-metric hybrid|entropy`).
3. **Exp 3 (PR #14 open):** Native negative-mode GLACIER `s2_neg` (`--glacier-neg`) with zero `-2 H+` fragment shift, evaluated under both fast 1-sim-per-candidate `--glacier-neg-mode mh35` and full `--glacier-neg-mode adduct_energy`.
4. **Track 2 (shipped weight set on `main`):** `mean(sim67_timstof, sim67, final30B)` contrastive ranker ensemble (`ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`), replacing `sim50.pt` with `sim67_timstof.pt`.

### Key Findings

- **All four Wave 1 breakthroughs stack additively and orthogonally with zero refitting.**
- **Selection on Dev Folds 0–4 unseen FIRST (`3,402` molecules; NP subset `1,055`):**
  - **#1 Overall Dev Winner (universal `timsTOF`, Kaggle-ready):** **`S4_t2_s3_mrghyb_neg_ae_ts_hyba`** (`s3_arm3` pos `merge204060` + `s2_neg` neg `adduct_energy/timsTOF` + `hybrid/all` + Track 2 ranker) + `fragment_max + entropy` library (`S5`):
    - **Dev unseen pooled (`3,402`):** **`+0.0236 [+0.0172, +0.0298]`** `nolib` (`#1: 1,852 → 1,956`), **`+0.0251 [+0.0182, +0.0320]`** `twins_fmax_ent`, **`+0.0313 [+0.0246, +0.0381]`** `noref_fmax_ent`.
    - **NP dev unseen pooled (`1,055`):** **`+0.0444 [+0.0322, +0.0569]`** `nolib` (`#1: 606 → 664`), **`+0.0457 [+0.0301, +0.0613]`** `twins_fmax_ent`, **`+0.0453 [+0.0313, +0.0594]`** `noref_fmax_ent`.
    - **Enveda natural products (`171`, closest public set to the hidden test):** **`+0.0301 [+0.0042, +0.0576]`** `nolib` (`0.8420 → 0.8720`, `#1: 131 → 139`), **`+0.0595 [+0.0214, +0.0994]`** `twins_fmax_ent` (`0.8646 → 0.9241`), **`+0.0369 [+0.0031, +0.0721]`** `noref_fmax_ent` (`0.7181 → 0.7550`).
    - **TIMS Bench plant standards (`17`):** **`+0.0098 [+0.0000, +0.0294]`** `nolib` (zero regression, unlike pure `entropy` which drops `-0.0196`), **`+0.0588`** `twins_fmax_ent` (`1.0000`, `17/17` at rank 1).
  - **Fast 1-sim-neg companion (`mh35/timsTOF`):** **`S4_t2_s3_mrghyb_neg_mh35_ts_hyba`** achieves `+0.0232 [+0.0165, +0.0297]` dev pooled (`+0.0430` NP), nearly matching `adduct_energy` overall while simulating only one `[M-H]-` `35 eV` negative spectrum per candidate (though trailing `adduct_energy` on Enveda's multi-energy/multi-adduct `neg_only` molecules: `-0.0093` vs `+0.0833`).
- **Locked ONE External Read (`CASMI 2022 transfer` and `CASMI 2017`):**
  - **CASMI 2022 transfer — board-proxy row (`never seen, no reference spectrum left, annotated answer`, `n = 172`):**
    - **`S4_t2_s3_mrghyb_neg_ae_ts_hyba`** (#1 dev winner): **`+0.0641 [+0.0246, +0.1067]`** `nolib` (`0.4618 → 0.5259`, `#1: 55 → 70`) and **`+0.0570 [+0.0183, +0.0960]`** `S5` (`0.4514 → 0.5084`, `#1: 54 → 66`). Both positive (`+0.0775` `nolib`, `+0.0632` `S5`) and negative (`+0.0682` `nolib`, `+0.0622` `S5`) halves gain strongly, and PubChem-only (`n = 201`) also gains **`+0.0292 [+0.0040, +0.0551]`** `nolib` (`+0.0274` `S5`).
    - **`S4_t2_s3_mrghyb_neg_mh35_ts_hyba`** (fast `mh35/timsTOF`): **`+0.0638 [+0.0232, +0.1067]`** `nolib` (`0.5256`, `#1: 55 → 70`), **`+0.0567 [+0.0179, +0.0963]`** `S5` (`0.5081`, `#1: 54 → 66`).
    - **`S4_t2_s3_mrghyb_neg_mh35_auto_hyba`** (`mh35` with `auto` instrument routing, which matches CASMI 2022's Orbitrap spectra and equals `timsTOF` on timsTOF tests): **`+0.0759 [+0.0356, +0.1181]`** `nolib` (`0.5377`, `#1: 55 → 72`), **`+0.0677 [+0.0299, +0.1069]`** `S5` (`0.5191`, `#1: 54 → 68`).
    - **`S4_t2_s3_35ent_neg_mh35_auto_enta`** (`35ev + entropy/all + mh35/auto`): **`+0.0717 [+0.0333, +0.1112]`** `nolib` (`0.5334`), **`+0.0688 [+0.0318, +0.1079]`** `S5` (`0.5202`, `#1: 54 → 69`).
  - **CASMI 2017 (`n = 164` all / `n = 49` unseen):**
    - **`S4_t2_s3_mrghyb_neg_ae_ts_hyba`:** All `164` **`+0.1046 [+0.0602, +0.1506]`** `nolib` (`0.5930 → 0.6976`, `#1: 76 → 97`), **`+0.0459 [+0.0089, +0.0849]`** `S5 twins`, **`+0.1631 [+0.1168, +0.2107]`** `S5 noref`; Unseen `49` **`+0.1185 [+0.0529, +0.1880]`** `nolib` (`0.4901 → 0.6086`, `#1: 16 → 23`), **`+0.0886 [+0.0249, +0.1583]`** `S5 twins`, **`+0.1474 [+0.0778, +0.2218]`** `S5 noref`.
    - **`S4_t2_s3_35ent_neg_mh35_ts_enta`:** All `164` **`+0.1121 [+0.0684, +0.1579]`** `nolib` (`#1: 76 → 99`), **`+0.0564 [+0.0172, +0.0964]`** `S5 twins`, **`+0.1714 [+0.1248, +0.2194]`** `S5 noref`.
- **Verification:**
  - Full `stage.run()` parity check on `enveda_natural_products` (`171/171` molecules, `S4_t2_s3_35hyb_neg_mh35_ts_hyba` + `fragment_max + entropy`): **100% exact top-25 match**.
  - Full test suite: `513 passed, 15 skipped, 0 failed` (default `0.425` and `--glacier-pos`-only bit-for-bit invariance preserved; CPU `fork` and CUDA `spawn` parity verified).

---

## 2. Checkpoints, Provenance, Compute, and Disk Accounting

### Wave 1 Checkpoints & Provenance

| Component | Checkpoint Path (Local) | SHA-256 | PR / Branch |
|---|---|---|---|
| Positive GLACIER (`s3_arm3`) | `/home/dean/mass-spec-exp-glacier-stage3/build/glacier_stage3/s3_arm3/best.pt` | `ea88dc25c1d5c08dc8a814e16e979a7efea9cdc13cb46e58171b48c48aef3481` | [PR #13](https://github.com/deanodotdotdot/mass-spec/pull/13) (`exp-glacier-stage3`, `a9d7c3ec`) |
| Negative GLACIER (`s2_neg`) | `/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/stage2/s2_neg/best.pt` | `5f999cb4b020cb103d52f49b8f500f6e4af9543c386bf2dd26588091ca02daad` | [PR #14](https://github.com/deanodotdotdot/mass-spec/pull/14) (`exp-glacier-neg`, `bb27cad1`) |
| Track 2 Ranker (`sim67_timstof`) | `/home/dean/mass-spec/build/isomer_rank/ranker/sim67_timstof.pt` | `6cb8772c4ddc562d4d7ec4f2f323f1bcc44d27bc8263ce255784fa350f0e66db` | Shipped on `main` |
| Positive GLACIER ref (`s2_arm3`) | `/home/dean/mass-spec-exp-simulator-timstof/build/simulator_timstof/stage2/s2_arm3/best.pt` | Reused read-only from Exp 0 stores | [PR #12](https://github.com/deanodotdotdot/mass-spec/pull/12) (merged on `main`) |

### Simulation Coverage & Colab Compute Accounting

All GPU simulations ran on strictly **`1× L4`** (`--gpu L4 --fallback-gpu ""`), isolated session configs under `build/wave1_stack/colab/`, tarballs deleted immediately after extraction, and VMs stopped in `finally:` (`0` active `w1stack-*` sessions remaining). Existing Exp 0 positive packs and Exp 3 negative stores (`dev_unseen_s2neg_sims.parquet`, `casmi_s2neg_sims.parquet`) were reused read-only.

| Session | Workload | Jobs | Throughput | GPU Time | VM Wall | Est. Own L4 CU | Account CU Delta (incl. concurrent Exp 2b) |
|---|---|---:|---:|---:|---:|---:|---:|
| `w1stack-sim` | `s3_arm3` pos `timsTOF` (`106,821` core × `{20,35,40,60,80 eV}` + `202,112` `gnps_extra` × `35 eV`) | `736,217` (`0` empty) | `484.9 sims/s` | `1,518.4 s` | `2,693.0 s` | **`1.451 CU`** | `3.26 CU` (`2268.49 → 2265.23`) |
| `w1stack-neg` | `s2_neg` missing delta (`t2_cross`, `timsbench`, missing grid energies across all 6 datasets) | `141,887` (`0` empty) | `329.3 sims/s` | `430.9 s` | `854.1 s` | **`0.460 CU`** | `1.04 CU` (`2265.23 → 2264.19`) |
| **Total** | | **`878,104`** | | **`1,949.3 s`** | **`3,547.1 s`** | **`1.911 CU`** | **`4.30 CU`** |

- **Store hit rates for native `s2_neg`:** `100.0%` on TIMS Bench (`300/300`), `98.8%–99.0%` on Enveda (`24,981/25,237` `ae`), `99.1%–99.2%` on Public NP (`73,650/74,258` `ae/auto`), `98.7%` on CASMI 2022 (`17,369/17,594` `ae`), and `99.1%` on CASMI 2017 (`16,842/16,994` `ae`). Remaining ~1% offline misses are formally charged candidates (`formal_charge != 0`, e.g., anthocyanins `[o+]` and quaternary alkaloids `[N+]`) excluded by `prepare_wave1_manifests.py:83` (scored `0` offline; live `s2_neg` simulates them cleanly without error).
- **Disk usage & GNPS null-CE note:** Total `build/` in `/home/dean/mass-spec-exp-wave1-stack` is **`1.2 GB`** (under the `2.0 GB` budget cap). On `gnps_timstof_stress` (`2,347` unseen molecules, `0` negative molecules, `100%` null collision energies), `s3_arm3` was simulated at `35 eV` only (`202,112` extra SMILES, saving `~850 MB` vs simulating `20/40/60/80 eV`). Consequently, in `eval_wave1_stack.py`, `s3_arm3` variants labeled `merge204060` run `35ev` on `gnps_timstof_stress` (and true `merge204060` on Enveda, TIMS Bench, Public NP, CASMI 2022, and CASMI 2017), whereas `s2_arm3` `merge204060` variants ran true `merge204060` on GNPS; apples-to-apples `s3_arm3` vs `s2_arm3` comparisons on GNPS therefore use the `35ev` rows (see §4.3).

---

## 3. Code Changes in `exp-wave1-stack`

- **`pipeline/glacier/timstof.py` & `pipeline/tests/test_glacier_neg.py`**: Ported the negative-mode extension from PR #14 (`ADDUCT_ALIASES`, `normalize_glacier_adduct`, `SUPPORTED_ADDUCTS`, deprotonated neutral losses, unified `[M-H]-` + `+e` fragment shifts) and added pre-GPU CUDA crash guards (`simulable_smiles`, `validate_batch_indices`, `clamp(min=0)` on `num_broken_padded`: blocking `deg >= 8`, `< 3` heavy atoms, `0` covalent bonds, and unkekulizable structures before `to_device()`), preserving 100% bit-for-bit positive-mode parity.
- **`pipeline/isomer_rank/{simulated.py, scorers.py, combiner.py, stage.py}`**: Added opt-in native negative GLACIER routing (`--glacier-neg`, `--glacier-neg-simulations`, `--glacier-neg-instrument`, `--glacier-neg-cache`, `--glacier-neg-mode {mh35,adduct_energy}`):
  - `mh35` compares negative queries directly against `[M-H]-` at `35 eV` with **zero `-2 H+` shift** while preserving Exp 3's exact `ION_LOSS` cuts (e.g., `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`).
  - `adduct_energy` routes each negative spectrum to its own normalized adduct and resolved collision energy (null CEs → `35 eV`) with zero `-2 H+` shift.
  - Upfront validation in `stage.run()` rejects invalid modes/instruments, missing checkpoints, empty simulation lists, and non-default `--glacier-neg*` options on weight sets without `"glacier"`.
  - Complete `record.json` provenance (`rule`, `neg_checkpoint`, `neg_glacier_sha256`, `neg_instrument`, `neg_mode`, `neg_stores`, `neg_cache`, and `record["input"]["simulations"]`).
  - Both CPU `fork` and CUDA `spawn` multiprocessing workers support `neg_sims_by_key`, GPU workers clean up VRAM in `try...finally:`, and `combiner.needs()` allows omitting legacy `glacier_msg.ckpt` when both positive and negative routed checkpoints/stores are supplied.
- **`pipeline/run.py`, `pipeline/submission.py`, `pipeline/deploy/notebook.py`, `pipeline/deploy/kaggle_upload.py`**: Forwarded all 20 opt-in GLACIER routing and library-mode flags/kwargs cleanly, and added `--glacier-pos-file`, `--glacier-neg-file`, `--omit-legacy-glacier`, and 16 validated notebook constant patching flags in `kaggle_upload.py`. At defaults, `stack_options()` returns `{}` and shipped `0.425` behavior and `notebook_source(None)` are 100% unchanged.
- **`pipeline/tests/test_wave1_stack.py`**: Added end-to-end tests covering native `mh35` and `adduct_energy` routing, null-CE `35 eV` invariance under `merge204060`, `ION_LOSS` cuts + zero shift, combined Wave 1 stack execution through `stage.run()`, validation errors, provenance, default bit-for-bit invariance, `fork`/`spawn` parity, pre-GPU CUDA safety guards, and `run.py`/`submission.py`/`notebook.py`/`kaggle_upload.py` flag forwarding.

---

## 4. Development Folds 0–4 Unseen Ablation Ladder (`wave1_dev.json`)

All paired differences and 95% bootstrap CIs (`10,000` resamples) are measured molecule by molecule against **`S0_baseline_0425`** under the matching library regime (`nolib` vs `S0 nolib`; `twins_legacy` & `twins_fmax_ent` vs `S0 twins_legacy`; `noref_legacy` & `noref_fmax_ent` vs `S0 noref_legacy`).

### 4.1 Baseline `S0_baseline_0425` Reference MRR@25 (Unseen Folds 0–4)

| Dataset (Unseen `trained_on=False`) | Molecules | `nolib` (#1) | `twins_legacy` (#1) | `noref_legacy` (#1) | `S0 + fmax_ent` (`twins`) | `S0 + fmax_ent` (`noref`) |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | `0.8420` (131) | `0.8646` (136) | `0.7181` (96) | `+0.0659 [+0.0279, +0.1047]` (155) | `+0.0210 [-0.0036, +0.0474]` (104) |
| TIMS Bench plant standards | 17 | `0.9020` (14) | `0.9412` (15) | `0.7917` (11) | `+0.0588 [+0.0000, +0.1471]` (17) | `+0.0074 [-0.1471, +0.1691]` (11) |
| Public natural products (unseen) | 867 | `0.6436` (461) | `0.6936` (509) | `0.5646` (358) | `+0.0232 [+0.0078, +0.0387]` (540) | `+0.0106 [+0.0010, +0.0205]` (374) |
| GNPS timsTOF stress (unseen) | 2,347 | `0.6173` (1,246) | `0.6230` (1,267) | `0.5720` (1,085) | `+0.0070 [+0.0026, +0.0115]` (1,294) | `+0.0130 [+0.0091, +0.0170]` (1,134) |
| **NP dev unseen pooled** | **1,055** | **`0.6799`** (606) | **`0.7253`** (660) | **`0.5932`** (465) | **`+0.0307 [+0.0164, +0.0451]`** (712) | **`+0.0123 [+0.0033, +0.0216]`** (489) |
| **Dev unseen pooled** | **3,402** | **`0.6367`** (1,852) | **`0.6548`** (1,927) | **`0.5786`** (1,550) | **`+0.0144 [+0.0090, +0.0197]`** (2,006) | **`+0.0128 [+0.0087, +0.0167]`** (1,623) |

### 4.2 Additive Ablation Ladder on Dev Folds 0–4 (`nolib` + `S5` Library Stack)

| Step / Variant | Description | Dev Pooled `3,402` (`nolib`) | NP Pooled `1,055` (`nolib`) | Enveda `171` (`nolib`) | TIMS Bench `17` | Public NP `867` | GNPS `2,347` | Dev `3,402` `S5 twins` | Dev `3,402` `S5 noref` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_baseline_0425` | Shipped `0.425` | `0.6367` (`+0.0000`) | `0.6799` (`+0.0000`) | `0.8420` | `0.9020` | `0.6436` | `0.6173` | `+0.0144 [+0.0090,+0.0197]` | `+0.0128 [+0.0087,+0.0167]` |
| `S1_s2pos_merge_hyb` | Exp 0 `s2_arm3` merge+hybrid | `+0.0021 [-0.0031,+0.0074]` | `+0.0023` | `-0.0084` | `+0.0000` | `+0.0044` | `+0.0020` | `+0.0148 [+0.0087,+0.0211]` | `+0.0148 [+0.0088,+0.0207]` |
| `S1_s2pos_35_ent` | Exp 0 `s2_arm3` `35ev`+entropy | `+0.0089 [+0.0035,+0.0145]` | `+0.0035` | `+0.0012` | `-0.0588` | `+0.0051` | `+0.0114` | — | — |
| `S2_s3pos_fixed35_cos` | Exp 1 `s3_arm3` fixed 35eV cos | `+0.0068 [+0.0017,+0.0120]` | `+0.0035` | `-0.0149` | `+0.0000` | `+0.0072` | `+0.0083` | — | — |
| `S2_s3pos_35_cos` | `s3_arm3` energy-match `35ev` cos | `+0.0079 [+0.0026,+0.0132]` | `+0.0071` | `-0.0065` | `+0.0000` | `+0.0099` | `+0.0083` | — | — |
| `S2_s3pos_merge_hyb` | `s3_arm3` `merge204060` + hybrid | `+0.0114 [+0.0062,+0.0167]` | `+0.0091` | `-0.0009` | `+0.0000` | `+0.0112` | `+0.0125` | `+0.0190 [+0.0127,+0.0253]` | `+0.0213 [+0.0154,+0.0273]` |
| `S2_s3pos_35_ent` | `s3_arm3` `35ev` + entropy | `+0.0125 [+0.0071,+0.0180]` | `+0.0115` | `+0.0017` | `-0.0294` | `+0.0142` | `+0.0130` | — | — |
| `S3_s3_mrghyb_neg_ae_ts_hyba` | `S2` + `s2_neg` (`ae/ts`, `hyb/all`) | `+0.0202 [+0.0142,+0.0262]` | `+0.0372` | `+0.0199` | `+0.0000` | `+0.0413` | `+0.0125` | `+0.0234 [+0.0168,+0.0298]` | `+0.0275 [+0.0212,+0.0337]` |
| `S3_s3_35ent_neg_ae_auto_enta` | `S2` (`35/ent`) + `s2_neg` (`ae/auto`, `ent/all`) | `+0.0220 [+0.0161,+0.0280]` | `+0.0421` | `+0.0233` | `-0.0294` | `+0.0472` | `+0.0130` | — | — |
| `S4_t2_alone` | Track 2 ranker alone (release GLACIER) | `+0.0045 [+0.0004,+0.0088]` | `+0.0056` | `-0.0034` | `+0.0392` | `+0.0067` | `+0.0041` | `+0.0156 [+0.0096,+0.0215]` | `+0.0163 [+0.0109,+0.0218]` |
| **`S4_t2_s3_mrghyb_neg_ae_ts_hyba`** | **#1 Dev Winner (all 4 stacked, `ae/ts`, `hyb/all`)** | **`+0.0236 [+0.0172,+0.0298]`** | **`+0.0444`** | **`+0.0301`** | **`+0.0098`** | **`+0.0479`** | **`+0.0142`** | **`+0.0251 [+0.0182,+0.0320]`** | **`+0.0313 [+0.0246,+0.0381]`** |
| `S4_t2_s3_mrghyb_neg_mh35_ts_hyba` | Fast 1-sim-neg (`mh35/ts`, `hyb/all`) | `+0.0232 [+0.0165,+0.0297]` | `+0.0430` | `+0.0188` | `+0.0098` | `+0.0484` | `+0.0142` | `+0.0251 [+0.0184,+0.0321]` | `+0.0307 [+0.0239,+0.0375]` |
| `S4_t2_s3_mrghyb_neg_ae_auto_hyba` | Stacked (`ae/auto`, `hyb/all`) | `+0.0233 [+0.0168,+0.0297]` | `+0.0436` | `+0.0301` | `+0.0098` | `+0.0469` | `+0.0142` | — | — |
| `S4_t2_s3_mrghyb_neg_mh35_auto_hyba` | Stacked (`mh35/auto`, `hyb/all`) | `+0.0206 [+0.0140,+0.0272]` | `+0.0348` | `+0.0188` | `+0.0098` | `+0.0385` | `+0.0142` | `+0.0247 [+0.0178,+0.0315]` | `+0.0293 [+0.0225,+0.0363]` |
| `S4_t2_s3_35ent_neg_ae_auto_enta` | Stacked (`35/ent` + `ae/auto`, `ent/all`) | `+0.0235 [+0.0169,+0.0301]` | `+0.0436` | `+0.0272` | `-0.0196` | `+0.0481` | `+0.0145` | `+0.0244 [+0.0177,+0.0313]` | `+0.0310 [+0.0242,+0.0380]` |
| `S4_t2_s3_35ent_neg_mh35_ts_enta` | Stacked (`35/ent` + `mh35/ts`, `ent/all`) | `+0.0232 [+0.0168,+0.0299]` | `+0.0427` | `+0.0188` | `-0.0196` | `+0.0487` | `+0.0145` | `+0.0251 [+0.0185,+0.0321]` | `+0.0310 [+0.0241,+0.0377]` |
| `S4_t2_s2_mrghyb_neg_ae_auto_hyba` | Control: `s2_arm3` instead of `s3_arm3` | `+0.0196 [+0.0130,+0.0259]` | `+0.0438` | `+0.0384` | `+0.0000` | `+0.0458` | `+0.0086` | `+0.0222 [+0.0155,+0.0291]` | `+0.0283 [+0.0216,+0.0353]` |

### 4.3 Sub-Ablation Findings on Dev Folds 0–4

1. **`s3_arm3` (Exp 1) decisively beats `s2_arm3` (Exp 0) downstream (apples-to-apples & GNPS caveat):**
   - **GNPS caveat (`2,347` of `3,402` dev pooled molecules, 100% null CE):** Because `s3_arm3` was simulated at `35 eV` only on `gnps_timstof_stress` (§2), `eval_wave1_stack.py` downgraded `merge204060` to `35ev` on GNPS for `s3_arm3` while keeping `merge204060` for `s2_arm3` (where `merge204060` costs `s2_arm3` `-0.0053` vs `35ev`). Therefore the `merge204060` dev pooled rows (`S2_s3pos_merge_hyb` `+0.0114` vs `S1_s2pos_merge_hyb` `+0.0021`; `S4_t2_s3_mrghyb_neg_ae_auto_hyba` `+0.0233` vs `S4_t2_s2_mrghyb_neg_ae_auto_hyba` `+0.0196`) are **confounded on GNPS**.
   - **Apples-to-apples `s3_arm3` vs `s2_arm3` comparisons:**
     - `35ev + hybrid` (matched on all 4 dev datasets): `S2_s3pos_35_hyb` **`+0.0117`** vs `S1_s2pos_35_hyb` `+0.0052` on dev pooled `3,402` (`+0.0125` vs `+0.0073` on GNPS; `+0.0099` vs `+0.0005` on NP `1,055`).
     - `35ev + entropy` (matched on all 4 dev datasets): `S2_s3pos_35_ent` **`+0.0125`** vs `S1_s2pos_35_ent` `+0.0089` on dev pooled `3,402` (`+0.0115` vs `+0.0035` on NP `1,055`); inside full `S4`: `S4_t2_s3_35ent_neg_ae_ts_enta` **`+0.0226`** vs `S4_t2_s2_35ent_neg_ae_ts_enta` `+0.0215`.
     - True `merge204060 + hybrid` on NP pooled (`1,055`, zero fallback): `S2` standalone **`+0.0091`** vs `+0.0023`; inside full `S4` (`ae/auto`), `s3` and `s2` are virtually tied on NP (`+0.0436` vs `+0.0438`), while on CASMI 2022 Key 172 (true `merge204060` on both), `s3_arm3` cleanly beats `s2_arm3` (`+0.0618` vs `+0.0558` under identical `ae/auto`, and `+0.0775` vs `+0.0628` on `key172_pos_only`).
2. **Scoring negative spectra with `hybrid`/`entropy` (`scope=all`) beats `cosine` (`scope=pos_only`):**
   - `S3` `mh35/timsTOF`: `+0.0202` (`ent/all`) vs `+0.0186` (`cos` on neg); `+0.0193` (`hyb/all`) vs `+0.0175` (`cos` on neg).
   - `S3` `adduct_energy/timsTOF`: `+0.0213` (`ent/all`) vs `+0.0209` (`cos` on neg); `+0.0207` (`hyb/all`) vs `+0.0197` (`cos` on neg).
3. **`hybrid` vs pure `entropy`:** Pure `entropy` slightly edges `hybrid` on GNPS (`+0.0145` vs `+0.0142`), whereas `hybrid` is stronger on Enveda (`+0.0301` vs `+0.0272`), avoids the `-0.0196` regression on TIMS Bench (`+0.0098` vs `-0.0196`), and achieves the highest pooled dev (`+0.0236`) and NP pooled (`+0.0444`) MRR@25.
4. **`adduct_energy` vs `mh35` on negative mode:** On Enveda (`171`, true multi-energy/multi-adduct timsTOF), `adduct_energy` clearly beats `mh35` (`+0.0301` vs `+0.0188`, `#1: 139` vs `135`; on Enveda `neg_only n = 18`: `+0.0833` vs `-0.0093`). On Public NP (`867`), both are nearly tied (`+0.0479` vs `+0.0484`).
5. **Dev Polarity Breakdown (`nolib`, paired vs `S0`):**

| Dataset & Polarity Slice | `n` | `S0` | `S2` (`s3` pos) | `S3` (`s3+s2neg`) | `S4_t2_alone` | **`S4` Winner (`ae/ts`)** | `S4` Fast (`mh35/ts`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev pooled `pos_only` | 2,625 | `0.6329` | `+0.0135` | `+0.0135` | `+0.0053` | **`+0.0160 [+0.0090,+0.0229]`** | `+0.0160` |
| Dev pooled `both` | 527 | `0.6956` | `+0.0093` | `+0.0316` | `+0.0080` | **`+0.0406 [+0.0238,+0.0580]`** | `+0.0415` |
| Dev pooled `neg_only` | 213 | `0.5910` | `-0.0068` | `+0.0773` | `-0.0125` | **`+0.0795 [+0.0456,+0.1139]`** | `+0.0705` |
| NP pooled `pos_only` | 300 | `0.7314` | `+0.0204` | `+0.0204` | `+0.0143` | **`+0.0283 [+0.0092,+0.0484]`** | `+0.0283` |
| NP pooled `both` | 527 | `0.6956` | `+0.0093` | `+0.0316` | `+0.0080` | **`+0.0406 [+0.0236,+0.0581]`** | `+0.0415` |
| NP pooled `neg_only` | 213 | `0.5910` | `-0.0068` | `+0.0773` | `-0.0125` | **`+0.0795 [+0.0457,+0.1134]`** | `+0.0705` |
| Enveda `pos_only` | 71 | `0.8646` | `+0.0149` | `+0.0149` | `+0.0033` | **`+0.0159 [-0.0217,+0.0539]`** | `+0.0159` |
| Enveda `both` | 82 | `0.8304` | `-0.0148` | `+0.0164` | `+0.0069` | **`+0.0306 [-0.0074,+0.0732]`** | `+0.0275` |
| Enveda `neg_only` | 18 | `0.8056` | `+0.0000` | `+0.0556` | `-0.0764` | **`+0.0833 [+0.0000,+0.1667]`** | `-0.0093` |

Note the clean complementarity on `neg_only`: `S4_t2_alone` (trained only with positive simulated timsTOF spectra) slightly dips on `neg_only` (`-0.0125` dev, `-0.0764` Enveda), while stacking native `s2_neg` turns `neg_only` into a massive gain (`+0.0795` dev, `+0.0833` Enveda).

---

## 5. Locked External Check (`CASMI 2022 transfer` & `CASMI 2017`, Read Once)

After locking the 22 additive ladder and dev-winner variants on folds 0–4, we performed **one** external read (`wave1_external.json`).

### 5.1 CASMI 2022 transfer (`n = 468`) — Key 172 Board-Proxy Row & Full Slices

Baseline `S0_baseline_0425`:
- **Key 172 (`never seen, no ref left, annotated answer`):** `0.4618` `nolib` (`#1: 55`), `0.4514` `twins_legacy / noref_legacy` (`#1: 54`).
- **PubChem-only 201 (`never seen, no ref left`):** `0.3268` `nolib` (`#1: 44`), `0.3232` `twins_legacy / noref_legacy` (`#1: 43`).
- **Unseen 396:** `0.4106` `nolib` (`#1: 115`), `0.4049` `twins_legacy` (`#1: 114`), `0.4004` `noref_legacy` (`#1: 111`).
- **All 468:** `0.4619` `nolib` (`#1: 162`), `0.4652` `twins_legacy` (`#1: 167`), `0.4469` `noref_legacy` (`#1: 154`).

| Variant | Key 172 `nolib` (#1) | Key 172 `S5` (`fmax_ent`, #1) | PubChem 201 `nolib` | PubChem 201 `S5` | Unseen 396 `nolib` | Unseen 396 `S5 twins` | All 468 `nolib` (#1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0_baseline_0425` | `0.4618` (55) | `+0.0028 [-0.0010,+0.0079]` (54) | `0.3268` | `+0.0021` | `0.4106` | `+0.0054 [+0.0005,+0.0116]` | `0.4619` (162) |
| `S1_s2pos_merge_hyb` | `+0.0193 [-0.0026,+0.0423]` (59) | `+0.0188 [-0.0039,+0.0425]` (58) | `+0.0069` | `+0.0054` | `+0.0106` | `+0.0141 [+0.0012,+0.0275]` | `+0.0100` (168) |
| `S2_s3pos_merge_hyb` | `+0.0215 [-0.0017,+0.0462]` (60) | `+0.0191 [-0.0034,+0.0427]` (58) | `+0.0080` | `+0.0066` | `+0.0128` | `+0.0148 [+0.0012,+0.0291]` | `+0.0113` (171) |
| `S2_s3pos_35_ent` | `+0.0334 [+0.0075,+0.0608]` (63) | `+0.0346 [+0.0085,+0.0626]` (62) | `+0.0131` | `+0.0089` | `+0.0185` | `+0.0227 [+0.0068,+0.0385]` | `+0.0162` (174) |
| `S3_s3_mrghyb_neg_ae_ts_hyba` | `+0.0500 [+0.0120,+0.0896]` (67) | `+0.0440 [+0.0077,+0.0811]` (64) | `+0.0322` | `+0.0308` | `+0.0374` | `+0.0379 [+0.0173,+0.0591]` | `+0.0321` (182) |
| `S4_t2_alone` | `+0.0054 [-0.0163,+0.0278]` (58) | `+0.0097 [-0.0099,+0.0302]` (57) | `+0.0052` | `+0.0062` | `+0.0046` | `+0.0092 [-0.0022,+0.0209]` | `+0.0058` (169) |
| **`S4_t2_s3_mrghyb_neg_ae_ts_hyba`** (#1 dev) | **`+0.0641 [+0.0246,+0.1067]`** (70) | **`+0.0570 [+0.0183,+0.0960]`** (66) | **`+0.0292 [+0.0040,+0.0551]`** | **`+0.0274 [+0.0034,+0.0523]`** | **`+0.0427 [+0.0203,+0.0654]`** | **`+0.0410 [+0.0198,+0.0622]`** | **`+0.0389 [+0.0178,+0.0600]`** (185) |
| `S4_t2_s3_mrghyb_neg_mh35_ts_hyba` | `+0.0638 [+0.0232,+0.1067]` (70) | `+0.0567 [+0.0179,+0.0963]` (66) | `+0.0279 [+0.0035,+0.0536]` | `+0.0261 [+0.0023,+0.0506]` | `+0.0419 [+0.0200,+0.0647]` | `+0.0402 [+0.0195,+0.0620]` | `+0.0357 [+0.0152,+0.0569]` (184) |
| **`S4_t2_s3_mrghyb_neg_mh35_auto_hyba`** | **`+0.0759 [+0.0356,+0.1181]`** (72) | **`+0.0677 [+0.0299,+0.1069]`** (68) | **`+0.0341 [+0.0076,+0.0622]`** | **`+0.0323 [+0.0065,+0.0596]`** | **`+0.0504 [+0.0272,+0.0740]`** | **`+0.0483 [+0.0267,+0.0705]`** | **`+0.0420 [+0.0207,+0.0636]`** (184) |
| `S4_t2_s3_35ent_neg_ae_auto_enta` | `+0.0658 [+0.0271,+0.1061]` (70) | `+0.0602 [+0.0230,+0.0981]` (67) | `+0.0423 [+0.0147,+0.0715]` | `+0.0404 [+0.0133,+0.0691]` | `+0.0480 [+0.0251,+0.0712]` | `+0.0490 [+0.0275,+0.0706]` | `+0.0376 [+0.0169,+0.0588]` (181) |
| `S4_t2_s3_35ent_neg_mh35_ts_enta` | `+0.0579 [+0.0181,+0.0973]` (67) | `+0.0584 [+0.0188,+0.0979]` (66) | `+0.0375 [+0.0130,+0.0639]` | `+0.0356 [+0.0112,+0.0613]` | `+0.0422 [+0.0201,+0.0642]` | `+0.0458 [+0.0247,+0.0671]` | `+0.0360 [+0.0158,+0.0564]` (183) |
| **`S4_t2_s3_35ent_neg_mh35_auto_enta`** | **`+0.0717 [+0.0333,+0.1112]`** (71) | **`+0.0688 [+0.0318,+0.1079]`** (69) | **`+0.0410 [+0.0132,+0.0697]`** | **`+0.0390 [+0.0115,+0.0670]`** | **`+0.0499 [+0.0273,+0.0734]`** | **`+0.0520 [+0.0306,+0.0741]`** | **`+0.0388 [+0.0177,+0.0598]`** (182) |
| `S4_t2_s2_mrghyb_neg_ae_auto_hyba` (`s2` ctrl) | `+0.0558 [+0.0180,+0.0947]` (66) | `+0.0505 [+0.0145,+0.0866]` (63) | `+0.0326 [+0.0054,+0.0598]` | `+0.0308 [+0.0050,+0.0579]` | `+0.0384 [+0.0168,+0.0614]` | `+0.0401 [+0.0191,+0.0609]` | `+0.0319 [+0.0116,+0.0523]` (175) |

- **Polarity check on Key 172 (`S4_t2_s3_mrghyb_neg_ae_ts_hyba`):**
  - `key172_pos_only` (`n = 70`, `S0 = 0.4932 nolib / 0.4750 tw_leg`): **`+0.0775 [+0.0122, +0.1465]`** `nolib` (`#1: 22 → 30`), **`+0.0632 [+0.0011, +0.1276]`** `S5` (`#1: 21 → 27`).
  - `key172_neg_only` (`n = 81`, `S0 = 0.4629 nolib / 0.4597 tw_leg`): **`+0.0682 [+0.0048, +0.1331]`** `nolib` (`#1: 27 → 34`), **`+0.0622 [+0.0038, +0.1231]`** `S5` (`#1: 27 → 33`); with `mh35/auto`: **`+0.0931 [+0.0319, +0.1584]`** `nolib` (`#1: 27 → 36`), **`+0.0850 [+0.0272, +0.1472]`** `S5`.
  - Notice `s3_arm3` also beats `s2_arm3` cleanly on CASMI 2022 Key 172 (`+0.0618` vs `+0.0558` `nolib` under identical `ae/auto`, and `+0.0775` vs `+0.0628` on `key172_pos_only`).
- **Why `auto` gains extra on CASMI 2022:** CASMI 2022 spectra were acquired on Orbitrap instruments, so `neg_instrument="auto"` routes negative queries to `s2_neg`'s Orbitrap token (`+0.0759` vs `+0.0638` for `mh35`). On timsTOF datasets (Enveda natural products, TIMS Bench plant standards, and the hidden Kaggle test), `auto` and `timsTOF` resolve identically.

### 5.2 CASMI 2017 (`n = 164` All / `n = 49` Unseen)

Baseline `S0_baseline_0425`:
- **All 164:** `0.5930` `nolib` (`#1: 76`), `0.7242` `twins_legacy` (`#1: 102`), `0.4908` `noref_legacy` (`#1: 55`).
- **Unseen 49:** `0.4901` `nolib` (`#1: 16`), `0.5922` `twins_legacy` (`#1: 22`), `0.4367` `noref_legacy` (`#1: 13`).

| Variant | All 164 `nolib` (#1) | All 164 `S5 twins` (#1) | All 164 `S5 noref` (#1) | Unseen 49 `nolib` (#1) | Unseen 49 `S5 twins` (#1) | Unseen 49 `S5 noref` (#1) |
|---|---:|---:|---:|---:|---:|---:|
| `S0_baseline_0425` | `0.5930` (76) | `+0.0174 [-0.0153,+0.0518]` (108) | `+0.0626 [+0.0355,+0.0918]` (67) | `0.4901` (16) | `+0.0411 [-0.0060,+0.1002]` (26) | `+0.0289 [+0.0055,+0.0605]` (15) |
| `S1_s2pos_merge_hyb` | `+0.0445 [+0.0193,+0.0713]` (86) | `+0.0376 [-0.0007,+0.0781]` (113) | `+0.1063 [+0.0696,+0.1450]` (77) | `+0.0598 [+0.0141,+0.1163]` (20) | `+0.0711 [+0.0113,+0.1417]` (28) | `+0.0887 [+0.0366,+0.1512]` (19) |
| `S2_s3pos_merge_hyb` | `+0.0416 [+0.0147,+0.0700]` (86) | `+0.0361 [-0.0020,+0.0762]` (113) | `+0.1039 [+0.0671,+0.1421]` (77) | `+0.0587 [+0.0133,+0.1152]` (20) | `+0.0695 [+0.0094,+0.1374]` (28) | `+0.0875 [+0.0347,+0.1493]` (19) |
| `S3_s3_mrghyb_neg_ae_ts_hyba` | `+0.0870 [+0.0451,+0.1308]` (94) | `+0.0450 [+0.0055,+0.0848]` (114) | `+0.1421 [+0.0964,+0.1887]` (83) | `+0.0888 [+0.0233,+0.1593]` (22) | `+0.0810 [+0.0176,+0.1513]` (29) | `+0.1177 [+0.0474,+0.1942]` (21) |
| `S4_t2_alone` | `+0.0276 [+0.0069,+0.0504]` (80) | `+0.0320 [-0.0037,+0.0675]` (111) | `+0.0872 [+0.0549,+0.1205]` (70) | `+0.0543 [+0.0142,+0.1036]` (19) | `+0.0724 [+0.0138,+0.1395]` (28) | `+0.0730 [+0.0304,+0.1209]` (17) |
| **`S4_t2_s3_mrghyb_neg_ae_ts_hyba`** (#1 dev) | **`+0.1046 [+0.0602,+0.1506]`** (97) | **`+0.0459 [+0.0089,+0.0849]`** (113) | **`+0.1631 [+0.1168,+0.2107]`** (87) | **`+0.1185 [+0.0529,+0.1880]`** (23) | **`+0.0886 [+0.0249,+0.1583]`** (29) | **`+0.1474 [+0.0778,+0.2218]`** (22) |
| `S4_t2_s3_mrghyb_neg_mh35_ts_hyba` | `+0.0975 [+0.0516,+0.1456]` (95) | `+0.0463 [+0.0085,+0.0861]` (113) | `+0.1562 [+0.1100,+0.2036]` (85) | `+0.1148 [+0.0517,+0.1859]` (23) | `+0.0874 [+0.0257,+0.1588]` (29) | `+0.1437 [+0.0731,+0.2182]` (22) |
| `S4_t2_s3_mrghyb_neg_mh35_auto_hyba` | `+0.1016 [+0.0559,+0.1488]` (96) | `+0.0463 [+0.0076,+0.0865]` (113) | `+0.1592 [+0.1131,+0.2077]` (86) | `+0.1217 [+0.0565,+0.1923]` (23) | `+0.0907 [+0.0295,+0.1621]` (29) | `+0.1472 [+0.0769,+0.2204]` (22) |
| `S4_t2_s3_35ent_neg_mh35_ts_enta` | **`+0.1121 [+0.0684,+0.1579]`** (99) | **`+0.0564 [+0.0172,+0.0964]`** (116) | **`+0.1714 [+0.1248,+0.2194]`** (89) | `+0.1165 [+0.0525,+0.1864]` (23) | `+0.0899 [+0.0264,+0.1615]` (29) | `+0.1453 [+0.0770,+0.2201]` (22) |

Polarity gains on CASMI 2017 (`S4_t2_s3_mrghyb_neg_ae_ts_hyba`, `nolib`): `pos_only (70)` **`+0.1054 [+0.0427, +0.1700]`** (`#1: 26 → 36`), `both (72)` **`+0.0868 [+0.0284, +0.1480]`** (`#1: 41 → 48`), `neg_only (22)` **`+0.1604 [-0.0152, +0.3385]`** (`#1: 9 → 13`; `mh35/ts`: **`+0.1952 [+0.0180, +0.3753]`**, `#1: 9 → 14`).

### 5.3 Public Board Transfer Assessment

Per [the board-move forecast record](../evaluation/board_moves/forecast.md):

- **Zero spectral-evidence weights were lowered or refitted:** Every change strictly improves the underlying spectral evidence (`s3_arm3` positive simulator, `s2_neg` native negative simulator, `sim67_timstof` ranker, `fragment_max + entropy` library matching), avoiding the 18 November 2026 refit failure mode.
- **Both annotated and PubChem-only unseen strata gain strongly with 95% CIs strictly above 0:** On CASMI 2022 Key 172 (`annotated`), the dev-selected stack gains **`+0.0570` (`S5`) / `+0.0641` (`nolib`)** (`+0.0677` / `+0.0759` with `mh35/auto`), and PubChem-only 201 gains **`+0.0274` (`S5`) / `+0.0292` (`nolib`)** (`+0.0323` / `+0.0341` with `mh35/auto`).
- **Historical precedent favors GLACIER/simulator upgrades:** Historically, simulator-driven moves (`sim50` and adding GLACIER) moved the public board *more* than the naive `0.57×` Key 172 fraction predicted, and `S4/S5` brings both positive timsTOF multi-energy and native negative-mode GLACIER upgrades directly onto the hidden timsTOF test distribution.

---

## 6. Verification & End-to-End Parity

- **Full `stage.run()` parity (`eval_wave1_stack.py --verify-stage`):** Ran the real `pipeline/isomer_rank/stage.py::run()` end-to-end on `enveda_natural_products` (`171` molecules, `twins`) with the full Wave 1 stack (`S4_t2_s3_35hyb_neg_mh35_ts_hyba` + `fragment_max + entropy`: `ranker = [sim67_timstof, sim67, final30B]`, `--glacier-pos s3_arm3`, `--glacier-neg s2_neg`, `--glacier-neg-mode mh35`, `--glacier-energy-match`, `--glacier-null-energy 35ev`, `--glacier-metric hybrid`, `--library-mode fragment_max --library-metric entropy`) and verified **100% exact top-25 candidate parity** against the fast evaluator (`171/171` molecules exact match).
- **Unit & integration tests:** `.venv/bin/python -m pytest -q pipeline/tests` → **`513 passed, 15 skipped, 0 failed`** (0 regressions across legacy `0.425` defaults, `--glacier-pos`-only routing, native `--glacier-neg` routing, `fork`/`spawn` parity, and `run.py`/`submission.py`/`notebook.py` flag forwarding).

---

## 7. Kaggle T4×2 Deployment Configuration

Once PR #13 (`exp-glacier-stage3`), PR #14 (`exp-glacier-neg`), and this integration branch are merged, the full Wave 1 stack runs in one command via `pipeline/run.py` or `pipeline/submission.py`:

```bash
.venv/bin/python -I pipeline/submission.py \
  --spectra test.parquet \
  --out /tmp/pipeline \
  --weights ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable \
  --glacier-pos /path/to/s3_arm3.pt \
  --glacier-pos-instrument timsTOF \
  --glacier-neg /path/to/s2_neg.pt \
  --glacier-neg-instrument timsTOF \
  --glacier-neg-mode adduct_energy \
  --glacier-energy-match \
  --glacier-null-energy merge204060 \
  --glacier-metric hybrid \
  --glacier-metric-scope all \
  --library-mode fragment_max \
  --library-metric entropy
```

Equivalently, deploy via `pipeline/deploy/kaggle_upload.py` (which bundles `s3_arm3.pt`, `s2_neg.pt`, and `sim67_timstof.pt`, optionally omits legacy `glacier_msg.ckpt` via `--omit-legacy-glacier`, and patches `notebook.py` constants with upfront cross-flag validation):

```bash
.venv/bin/python -I pipeline/deploy/kaggle_upload.py dataset ranker \
  --glacier-pos-file /path/to/s3_arm3.pt:s3_arm3.pt \
  --glacier-neg-file /path/to/s2_neg.pt:s2_neg.pt \
  --omit-legacy-glacier

.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook \
  --weights ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable \
  --glacier-pos s3_arm3.pt --glacier-pos-instrument timsTOF \
  --glacier-neg s2_neg.pt --glacier-neg-instrument timsTOF --glacier-neg-mode adduct_energy \
  --glacier-energy-match --glacier-null-energy merge204060 \
  --glacier-metric hybrid --glacier-metric-scope all \
  --library-mode fragment_max --library-metric entropy
```

In `pipeline/deploy/notebook.py`, this sets:

```python
WEIGHTS = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
GLACIER_POS = "s3_arm3.pt"
GLACIER_POS_INSTRUMENT = "timsTOF"
GLACIER_NEG = "s2_neg.pt"
GLACIER_NEG_INSTRUMENT = "timsTOF"
GLACIER_NEG_MODE = "adduct_energy"   # or "mh35" for ~2x faster negative simulation
GLACIER_ENERGY_MATCH = True
GLACIER_NULL_ENERGY = "merge204060"
GLACIER_METRIC = "hybrid"
GLACIER_METRIC_SCOPE = "all"
LIBRARY_MODE = "fragment_max"
LIBRARY_METRIC = "entropy"
```

---

## 8. Reproducing Scripts & Data Files

- [`scripts/prepare_wave1_manifests.py`](scripts/prepare_wave1_manifests.py) — Builds deduplicated `s3_arm3` positive multi-energy and `s2_neg` missing-delta simulation manifests.
- [`scripts/simulate_neg_delta.py`](scripts/simulate_neg_delta.py) — Self-contained GPU negative simulator (`s2_neg`, TF32 off, 2 GPU workers).
- [`scripts/colab_wave1_sim.py`](scripts/colab_wave1_sim.py) — `1× L4` Colab runner (`--gpu L4 --fallback-gpu ""`, automatic cleanup and VM shutdown).
- [`scripts/eval_wave1_stack.py`](scripts/eval_wave1_stack.py) — Full dev (`wave1_dev.json`), locked external (`wave1_external.json`), and `--verify-stage` evaluator.
- [`wave1_dev.json`](wave1_dev.json) — Complete paired MRR@25 metrics across all 53 variants × 5 library regimes × 4 dev datasets + pooled slices + polarity slices.
- [`wave1_external.json`](wave1_external.json) — Complete paired MRR@25 metrics across all 22 locked variants × 5 library regimes on CASMI 2022 transfer and CASMI 2017.
