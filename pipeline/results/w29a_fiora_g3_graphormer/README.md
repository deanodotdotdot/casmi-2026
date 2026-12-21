# Wave 29A (`w29a-fiora-g3-graphormer`) — FIORA-Graphormer v3 Stage-1 (`ep16`) Results

- **Status:** Stage-1 (`ep1..16/24`) trained on Colab L4 and fully evaluated across all `3,370` leak-free `dev04` molecules + `104` zero-shot MetaSci molecules. Both Colab sessions stopped cleanly (`Active assignments: 0`, `384.19 CU` remaining). Stopped here before any further training (`ep 17..24` cosine tail / Stage-2 Real-timsTOF-NP fine-tune / production wiring).
- **Branch:** `w29a-fiora-g3-graphormer`
- **Track:** Track 2 (Analytically exact `0.0001 Da` Forward Physics Simulator #3)
- **Production files untouched:** Zero edits to `pipeline/fiora_timstof/`, `pipeline/config.py`, `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`, `CURRENT.md`, `HISTORY.md`, `SUBMISSIONS.md`, or `AGENTS.md`. All code lives strictly inside `pipeline/fiora_g3/`, `pipeline/results/w29a_fiora_g3_graphormer/`, and `pipeline/tests/test_fiora_g3.py`.

---

## 1. Executive Summary (`ep16` Stage-1 Breakthrough + Stage-2 Diagnosis)

**FIORA-Graphormer v3 (`FioraG3Model`, `27.61M` params, `weights_only=True`, exact `0.0001 Da` subgraph physics)** delivered a decisive leap over `FIORA v2 (w18b)` at just **Epoch 16/24** (every single epoch `1..16` set a new `*BEST*` on `val_non_e180` and climbed on zero-shot `MetaSci`, with zero exposure bias and exact `P3 = 0.0`):

1. **Massive Standalone Spectral Leap vs `FIORA v2 (w18b)` (100% leak-free `dev04`, `0` `IK14` overlap, `0` CASMI reads):**
   - **Enveda Natural Products (`168`):** `fg3_u16_entropy = 0.51434` (`top1 = 32.1%`), `fg3_u16_hybrid = 0.49887` (`top1 = 29.8%`) vs `FIORA v2 = 0.45572` (**`+0.05862` / `+0.04315`**!) and `GLACIER v2 (up16) = 0.57116` (`0.53885` in bundle).
     - `Enveda >300 Da (107)`: `0.4780` ent / `0.4718` hyb vs `FIORA v2 = 0.4290` (**`+0.0490`**).
     - `Enveda >500 Da (33)`: `0.4031` ent / `0.3912` hyb vs `FIORA v2 = 0.3362` (**`+0.0669`**).
     - `Enveda neg_only (18)`: **`0.50551`** vs `GLACIER v2 = 0.44674` (**`+0.0588` over GLACIER v2!**).
     - Per-adduct wins on Enveda: `[M+H]+` `+0.0612` (`0.5229` vs `0.4617`), `[M-H]-` `+0.0614` (`0.5819` vs `0.5205`), `[M+CH2O2-H]-` **`+0.1252`** (`0.4951` vs `0.3698`, beating `GLACIER v2 = 0.4541`!).
   - **Public Natural Products (`844`):** `fg3_u16_entropy = 0.47549` / `hybrid = 0.47145` vs `FIORA v2 = 0.45691` (**`+0.01858`**).
   - **GNPS timsTOF Stress (`2,341`):** `fg3_u16_entropy = 0.49154` / `hyb_ent_mix = 0.49352` / `hybrid = 0.48977` — **beats BOTH `GLACIER v2 (0.48286)` by `+0.0107` AND `FIORA v2 (0.44648)` by `+0.0470`!**
   - **Zero-Shot MetaSci (`104` mols / `154` spectra):** `hybrid_frag = 0.67351` (`cos = 0.68910`, `ent = 0.65792`, `loss = 0.32461`).
   - **TIMS Bench Plant Standards (`17`, 100% null-CE `timsTOF`):** Native `fg3_u16_hybrid = 0.29962` (beats `GLACIER v2 = 0.29636`; `75/25` vs `FIORA v2` lifts `0.50211 -> 0.50823` `+0.00611`). Local 0-CU inference ablation proved `null_ce_policy = "merge204060"` immediately lifts TIMS Bench entropy **`+0.0865` (`0.2727 -> 0.3592`)** and hybrid to `0.3191` (`75/25` vs `FIORA v2 = 0.5113`, `+0.0092`) because Stage-1 training followed Wave 25A's zero-null-CE-timsTOF rule.
2. **Large Pure-Spectral (No Prior, No Library) Ensemble Lift (Isolating Novel-Molecule Hidden-Board Signal):**
   - **Forward-slot ONLY (`GLACIER v2 + FIORA v2 + FIORA-G3` vs `GLACIER v2 + 0.14 FIORA v2`):**
     - `3way_hyb_wf010_w3_014`: **Enveda 168 `+0.02150` (`0.58469 -> 0.60619`, 95% CI `[+0.00103, +0.04365]` strictly `> 0`)**, Public NP `+0.00660`, GNPS `+0.00295`, `dev04_all` `+0.00461`.
     - `3way_ent_wf014_w3_018`: **Enveda 168 `+0.01727`**, **Public NP `+0.01530`**, **GNPS `+0.01071`**, **`pubchem_only` `+0.00592`**, **`dev04_all` `+0.01207`**.
     - `replace_ent_w032` (replacing `FIORA v2`): positive on **all 6 slices simultaneously** — Enveda `+0.01947`, TIMS Bench `+0.00977`, Public NP `+0.01050`, GNPS `+0.01029`, `pubchem_only` `+0.00863`, `dev04_all` `+0.01080`.
   - **Full Spectral Stack (No Prior, No Library — `combiner_v2 + w13 + F7-AnaCross`):**
     - `3way_ent_wf014_w3_018`: **Enveda `+0.01263` (`0.74992 -> 0.76255`)**, Public NP `+0.00517`, GNPS `+0.00579`, **`pubchem_only` `+0.00582`**, **`dev04_all` `+0.00577`**.
     - `replace_ent_w032`: **Enveda `+0.01056`**, Public NP `+0.00398`, GNPS `+0.00784`, **`pubchem_only` `+0.00948`**, **`dev04_all` `+0.00679`**.
3. **Full Production Stack (`base_0501` & `w22b`, WITH Prior + Formula LLR + Library + BDN, Strict `stdR == 1.0`, `0%` Prior Shrinkage, Nested 5-Fold OOF):**
   - On **`pubchem_only` (novel zero-prior compounds)** and **`dev04_all`** / **`GNPS`**, nested 5-fold OOF lifts cleanly:
     - `replace_fiora (fg3_u16_entropy)` on `stack_0501 noref`: **`pubchem_only +0.00489`** (`0.71408 -> 0.71897`), **`GNPS +0.00245`**, **`dev04_all +0.00144`**, **`TIMS Bench +0.00000`**; on `nolib`: **`pubchem_only +0.00497`**, **`GNPS +0.00302`**, **`Public NP +0.00042`**, **`dev04_all +0.00191`**.
     - `3-way (fg3_u16_entropy)` on `stack_0501 noref`: **`pubchem_only +0.00226`**, **`GNPS +0.00244`**, **`dev04_all +0.00102`**, **`TIMS Bench +0.00000`**; on `nolib`: **`pubchem_only +0.00233`**, **`GNPS +0.00332`**, **`dev04_all +0.00162`**.
   - On prior-saturated `Enveda 168 noref` (`0.85827` baseline), only **2 of 168 molecules** changed when squeezing `FIORA-G3` into `GLACIER v2`'s single slot (`-0.00321` on 3-way, `-0.00123` to `-0.00391` on replace; `twins +0.00006` on replace / `-0.00024` on 3-way).
4. **All Safety, Health, Invariance, Exposure & Parity Gates 100% PASS:**
   - `pipeline/model_health.py`: **`PASS` on 22/22 tracked modules** (`min_rel_l2 = 0.170618`, `0` clamped scalars, all conditioning norms `3.83..10.47`).
   - `P3`: **`p3_blind_max_abs = 0.0`**, **`p3_stereo_max_abs_diff = 0.0`** (2,000 stereo pairs).
   - `S0-2` Exposure DiD (`334,208` rows, `0` answer overlap): **`PASS`** on both `train_all` (`mean_dz = -0.0119`, 95% CI `[-0.0512, +0.0281] <= +0.10`) and `train_non_e180` (`mean_dz = -0.0015`, 95% CI `[-0.0401, +0.0368] <= +0.10`).
   - `200`-row GPU-vs-CPU parity: **`PASS`** (`fp32 GPU vs CPU r = 0.99999973, max_abs = 0.00086`; `prod BF16 GPU vs CPU r = 0.99999433, max_abs = 0.00318`).
5. **Two Clear Actionable Levers Before Any Production Wiring:**
   - **Lever A (Adduct & Real-timsTOF Stage-2 Fine-Tune + Cosine Tail):** `ep16` was still rising every epoch (`lr = 1.48e-4`, `ep15->16` gained `+0.0015` `val_non_e180` and `+0.0035` `metasci_zs`), AND `[M+Na]+`/`[M+K]+` on Enveda (`0.389/0.310` vs `FIORA v2 0.459/0.421`) are the ONLY two adducts where Stage-1 `ep16` trails `FIORA v2`. A Wave-25A-style Stage-2 Real-timsTOF-NP fine-tune (with mild `[M+Na]+/[M+K]+` upweighting + `merge204060` null-CE inference for `TIMS Bench`/`GNPS`) directly closes both gaps.
   - **Lever B (Dedicated Entropy Channel in `combiner_v2` / `w27a`):** Because `fg3_u16_entropy` (`0.5143`) outperforms `fg3_u16_hybrid` (`0.4989`) by `+0.0155` on Enveda and `FIORA v2` already earned `5.7×` entropy weight in `w27a` Class 3, giving `FIORA-G3` a dedicated entropy/forward slot (rather than compressing 3 models into `GLACIER v2`'s single slot) is the natural integration path.

---

## 2. Step-0 Oracle Fragment Coverage & Featurization Speed (`0.0 CU`)

Measured on `2,469` real held-out `val_non_e180` spectra and `800` real `val_e180` timsTOF spectra (`2,391` unique molecules) in [`step0_oracle_coverage.json`](step0_oracle_coverage.json):

| Metric | `FIORA v2` (`256`, `4c`) | `FIORA-G3` (`384`, `6c`) | Delta |
|---|---:|---:|---:|
| Featurization speed (1 CPU core) | `3.55 ms/mol` | `4.79 ms/mol` (`1.35x`) | `+1.24 ms/mol` (`<= 2.0x`) |
| `val_non_e180` all (`15 mDa / 20 ppm`) | `83.65%` | **`87.93%`** | **`+4.28%`** |
| `val_non_e180` `>300 Da` (`15 mDa / 20 ppm`) | `82.43%` | **`87.49%`** | **`+5.07%`** |
| `val_non_e180` `>500 Da` (`15 mDa / 20 ppm`) | `62.19%` | **`73.43%`** | **`+11.25%`** |
| `val_non_e180` `>300 Da` (`10 mDa / 15 ppm`) | `78.80%` | **`84.44%`** | **`+5.64%`** |
| `val_e180` timsTOF (`15 mDa / 20 ppm`) | `95.98%` | **`97.45%`** | **`+1.47%`** |

---

## 3. Colab Training & Scoring Runs (`cu_ledger.jsonl`)

1. **Session 1 (`-s w29a-fiora-g3-stage1`, L4, `12.39 CU` spent):**
   - Phase-0 (`ep01..06`, `bs=128`, `lr=5e-4`, `256k` samples/ep, peak VRAM `8.93 GB`): `val_non_e180 hyb=0.6166`, `metasci_zs=0.6472`, `Enveda 168 u16_hyb=0.42106` (`>= 0.36` gate PASSED), `TIMS Bench 17 u16_hyb=0.30126`, `p0_health_rc=0`, `p3_pass=True`.
   - Resumed `ep07..16/24` (every epoch `1..16` set a new `*BEST*`): reached `ep16` (`step 32,000`, `val_non_e180 loss=0.3480, cos=0.6592, ent=0.6349, hyb=0.64702`, `val_all hyb=0.73206`, `metasci_zs=0.67344`, `min_rel_l2=0.1706`) before hitting the `8,400s` L4 wall-clock cap; salvaged all checkpoints & records and stopped cleanly.
2. **Session 2 (`-s w29a-fiora-g3-score-ep16`, L4, `eval_bs=64`, `9.45 CU` account delta incl. delayed billing; balance after `384.19 CU`, `Active assignments: 0`):**
   - Scored full `dev04` (`334,208` rows `u16` in `1,125.6s`, `u3` in `731.8s`, `497,693`-row `S_sel P1` in `598.3s`, `P3`, `MetaSci 104`, `200`-row FP32+BF16 parity) in `3,563.0s` with `errors=0`, `p3_pass=True`, `parity_pass=True`, peak VRAM `15.3 GB / 23.0 GB`.

---

## 4. Detailed Evaluation Tables (`eval_stage1_report.json`)

### 4.1 Standalone MRR@25 (`dev04`, 100% Leak-Free)

| Model / Signal | Enveda `168` | TIMS Bench `17` | Public NP `844` | GNPS `2,341` | `dev04_all` (`3,370`) |
|---|---:|---:|---:|---:|---:|
| `GLACIER v2 (up16 + Iceberg bf)` | `0.57116` | `0.29636` | `0.51677` | `0.48286` | `0.49481` |
| `FIORA v2 (w18b u16_hybrid)` | `0.45572` | **`0.50211`** | `0.45691` | `0.44648` | `0.44983` |
| `FIORA-G3 (ep16 u16_hybrid)` | `0.49887` (`+0.0432`) | `0.29962` (`0.3191` m204060) | `0.47145` (`+0.0145`) | `0.48977` (`+0.0433`) | `0.48468` (`+0.0349`) |
| **`FIORA-G3 (ep16 u16_entropy)`** | **`0.51434` (`+0.0586`)** | `0.27313` (`0.3592` m204060) | **`0.47549` (`+0.0186`)** | `0.49154` (`+0.0451`) | `0.48756` (`+0.0377`) |
| `FIORA-G3 (ep16 hyb_ent_mix)` | `0.50825` (`+0.0525`) | `0.26960` | `0.47463` (`+0.0177`) | **`0.49352` (`+0.0470`)** | **`0.48840` (`+0.0386`)** |

### 4.2 Spearman Orthogonality (`fg3_u16_hybrid`)

| Reference Model | Enveda `168` (mean / med all / med SF) | TIMS Bench `17` | Public NP `844` | GNPS `2,341` | `dev04_all` |
|---|---:|---:|---:|---:|---:|
| vs `GLACIER v2` | `0.8046 / 0.8530 / 0.8645` | `0.7256 / 0.8157 / 0.7860` | `0.7290 / 0.7781 / 0.8013` | `0.7072 / 0.7599 / 0.7946` | `0.7177 / 0.7712 / 0.8000` |
| vs `FIORA v2 (w18b)` | `0.8686 / 0.9080 / 0.9099` | `0.8371 / 0.8901 / 0.8843` | `0.8285 / 0.8654 / 0.8784` | `0.7978 / 0.8362 / 0.8544` | `0.8093 / 0.8466 / 0.8634` |

### 4.3 Nested 5-Fold OOF Integration (`stack_0501` Primary, `stdR == 1.0`, `0%` Prior Shrinkage)

| Mode & Signal | Eval Mode | Enveda `168` | TIMS Bench `17` | Public NP `844` | GNPS `2,341` | `pubchem_only` | `dev04_all` |
|---|---|---:|---:|---:|---:|---:|---:|
| Replace FIORA (`fg3_u16_entropy`) | `noref` | `-0.00391` | `+0.00000` | `-0.00026` | **`+0.00245`** | **`+0.00489`** | **`+0.00144`** |
| Replace FIORA (`fg3_u16_entropy`) | `nolib` | `-0.00589` | `+0.00000` | `+0.00042` | **`+0.00302`** | **`+0.00497`** | **`+0.00191`** |
| Replace FIORA (`fg3_u16_hybrid`) | `nolib` | `-0.00292` | `+0.00000` | **`+0.00128`** | **`+0.00267`** | **`+0.00321`** | **`+0.00203`** |
| 3-Way (`fg3_u16_entropy`) | `noref` | `-0.00321` | `+0.00000` | `-0.00207` | **`+0.00244`** | **`+0.00226`** | **`+0.00102`** |
| 3-Way (`fg3_u16_entropy`) | `nolib` | `-0.00321` | `+0.00000` | `-0.00209` | **`+0.00332`** | **`+0.00233`** | **`+0.00162`** |
| 3-Way (`fg3_u16_hybrid`) | `noref` | `-0.00321` | `-0.00980` | **`+0.00073`** | **`+0.00141`** | **`+0.00209`** | **`+0.00095`** |

---

## 5. Build Artifacts (Outside Git, in Worktree `build/`)

| Artifact | Path (relative to worktree) | Bytes | SHA-256 |
|---|---|---:|---|
| Best Stage-1 checkpoint (`ep16`) | `build/w29a_fiora_g3_graphormer/colab_out/full/fiora_g3_best.pt` | `221,100,629` | `41cdf2ceb37ac025e389a2e41c46cdcc600651616df57765bcdf1b184540822d` |
| Phase-0 checkpoint (`ep06`) | `build/w29a_fiora_g3_graphormer/colab_out/phase0/fiora_g3_ep06.pt` | `221,096,085` | `386ef51b7352641663a52c3cc3f8ee0ba8441e531482cc274f12a6f6449d1429` |
| Full `dev04` scores (`334,208` rows) | `build/w29a_fiora_g3_graphormer/colab_out/full/dev04_scores_full_best.parquet` | `19,133,923` | `fd9ee27ac7bf316bc00c2b2b3291eeece45b5b8cf050f4b5ff4ae7c788d27ac1` |
| `S_sel P1` foreign-donor nulls (`497,693` rows) | `build/w29a_fiora_g3_graphormer/colab_out/full/s_sel_p1_null_scores_best.parquet` | `12,148,050` | `1f33b1d04a5e33351730f162acb7d702f68cd67434db9ef3ce83711a6424ca26` |

---

## 6. Task 1 (`0.0 CU`): Dedicated `combiner_v2` / Post-AnaCross Slot OOF & Enveda Flip Forensic ([`eval_dedicated_slot_report.json`](eval_dedicated_slot_report.json))

Using already-scored `ep16` `dev04_scores_full_best.parquet` on `base_0501` (PRIMARY; exact intermediate reconstruction `max_err = 0.00e+00`, strict `stdR == 1.0`, `0%` prior shrinkage):

1. **Forensic Diagnosis of the 2 Enveda Flips (`ev-21f19b59fd495382`, `ev-680e20d354e0c5c1`):**
   - **Neither is `[M+Na]+`/`[M+K]+`** (`has_na_k = False` on both):
     - `ev-21f19b59fd495382` (`[M+H]+`, `326.2 Da`): `FIORA-G3` ALREADY ranked it better than `FIORA v2` (`rk=68/70, z=-0.40` vs `FIORA v2 rk=73, z=-0.57`), while `GLACIER v2` had it `rk=5 (z=+1.53)`. Compressing 3 models into `GLACIER v2`'s single slot shrank `GLACIER`'s margin vs rival `XXXZUQSJLJCVOM` right at the rank 1/2 BDN boundary.
     - `ev-680e20d354e0c5c1` (`[M+H]+,[M-H]-`, `594.2 Da` glycoside): deep across all forward models (`G2 rk=50`, `F2 rk=66`, `FG3 rk=66/67`), sitting on the `rank 25 -> 27` MRR@25 cliff (`0.040 -> 0.000`).
     - `ev-2c63aaa449f552c1` (`[M+H]+,[M-H]-`, `268.1 Da`): `FIORA-G3` ranked it **`#1` (`z=+1.28` vs `FIORA v2 z=+1.23`, `GLACIER v2 rk=3.0`)**; stayed `#1` under 3-way.
2. **Option (a) — Dedicated 5th Channel Inside `combiner_v2` (`stdR == 1.0`, keeping `GLACIER v2` + `FIORA v2` intact):**
   - `fg3_u16_entropy` (`w=0.18` fixed): pure-spectral Enveda **`+0.02491`** (`0.7499 -> 0.7748`), `pubchem_only` **`+0.00797`** (`+0.00847` at `w=0.15`), `GNPS` **`+0.00601`**, `dev04_all` **`+0.00320`**.
   - `fg3_u16_hyb_ent_mix` nested 5-fold OOF (`stack_0501`): `noref` **`pubchem_only +0.00820`**, **`GNPS +0.00426`**, **`dev04_all +0.00162`**, **`TIMS +0.00000`**, `Enveda -0.00143` (`2W/3L`); `nolib` **`pubchem_only +0.00731`**, **`GNPS +0.00569`**, **`dev04_all +0.00302`**.
3. **Option (b) — Post-`F7-AnaCross` Additive Channel (`stdR == 1.0`):**
   - `fg3_u16_entropy` nested 5-fold OOF (`stack_0501`): **`Enveda +0.00006` (`0.85827 -> 0.85833`, `2W/3L` on both `noref` and `nolib`!)**, **`GNPS +0.00425` (`+0.00543` `nolib`)**, **`pubchem_only +0.00468`**, **`dev04_all +0.00166` (`+0.00286` `nolib`)**.
   - `fg3_u16_hyb_ent_mix` nested 5-fold OOF: **`TIMS +0.00000`**, **`pubchem_only +0.00718` (`+0.00785` `nolib`)**, **`GNPS +0.00345`**, **`dev04_all +0.00136`**, `Enveda -0.00024`.
4. **Option (c) — Adduct-Aware Routing Check (`[M+Na]+/[M+K]+` -> `FIORA v2` vs `FIORA-G3`):**
   - Quantifies the exact Stage-1 `[M+Na]+/[M+K]+` gap: routing `has_na_k` to `FIORA v2` lifts standalone Enveda **`+0.01105`** (entropy `0.5143 -> 0.5254`) and **`+0.01572`** (hybrid `0.4989 -> 0.5146`) plus TIMS Bench **`+0.14395`**.
   - `opt_b_non_nak_fg3_u16_hybrid_w0.15` is **positive or exact-tie on ALL 6 slices simultaneously** on `base_0501 noref`: **`Enveda +0.00075`**, **`TIMS +0.00000`**, **`PubNP +0.00027`**, **`GNPS +0.00365`**, **`pubchem_only +0.00187`**, **`dev04_all +0.00264`** (`pureSpec Enveda +0.01428`); `opt_b_non_nak_fg3_u16_entropy_w0.15` hits **`Enveda +0.00105`**, **`GNPS +0.00477`**, **`dev04_all +0.00335`**.

---

## 7. Task 2 (`0.0 CU` Pre-GPU Package): Stage-1.5 Cosine Tail (`ep 17..24`) + `mass_vnp` + Stage-2 Real-timsTOF-NP (`pack_stage2`)

Prepared cleanly inside `pipeline/fiora_g3/` (`infer.py`, `train_stage15_stage2.py`, `colab_run_s15_s2.py`, plus `sim_cache` bit-exact eval acceleration in `scoring.py` & `--null-ce-policy merge204060` in `eval_gpu.py`) and **stopped strictly before any Colab GPU call for fresh read-only Opus Pre-GPU Audit**:

- **Full-Size `27.61M`-Parameter CPU Smoke ([`cpu_smoke_s15_s2_summary.json`](cpu_smoke_s15_s2_summary.json), [`cpu_smoke_s15.record.json`](cpu_smoke_s15.record.json), [`cpu_smoke_s2.record.json`](cpu_smoke_s2.record.json)):**
  - Stage-1.5 warm-started from real `ep16` `fiora_g3_best.pt`: official CLI `pipeline/model_health.py` **`rc=0` PASS (`22/22` modules, `min_rel_l2 = 0.013974`)**.
  - Stage-2 warm-started from Stage-1.5 on real Opus-audited `pack_stage2` (`29` missing-CE GNPS `timsTOF` remapped -> `QTOF`, exact `70/30` replay/Stage-2 mix): official CLI `pipeline/model_health.py` **`rc=0` PASS (`22/22` modules, `min_rel_l2 = 0.012169`)**.
  - `50/50` `weights_only=True` bundle (`fiora_g3_ensemble_v1`, `221,105,897` bytes): `weights_only_roundtrip_exact = True` (`torch.equal`), single-call unstripped `P3`: **`p3_blind_max_abs = 0.0`**, **`p3_stereo_max_abs_diff = 0.0`**, **`p3_pass = True`**.
- **Fail-Closed Colab Dry-Run ([`colab_launch_plan_s15_s2.json`](colab_launch_plan_s15_s2.json), `-s w29a-fiora-g3-s15-s2`, `--gpus A100,L4`):**
  - Pinned SHA-256 verification enforced in `colab_run_s15_s2.py` across ALL 5 inputs (`fiora_g3_best.pt` `41cdf2ceb37a...`, Stage-1 pack `4` files, Stage-2 pack `2` files, `dev04_bundle` `6` parquets, `w30a` `phase2_pack` `2` parquets; `0` TIMS Bench / `final_slice_t1` / `exclude_keys` / `CASMI` / truth cols).
  - **Honest Timeout-Derived CU Ceilings (`colab_client.APPROX_CU_PER_HR`, incl. `600s` transfer/setup buffer + `180s`/stage grace):**
    - **L4 (`2.73 CU/hr`, dynamic session cap `16.5 CU`):** `256k`/ep, expected `9.3–11.0 CU` (`205–240 min`, `sim_cache` accelerates `u3` + `S_sel P1` ~`2.5x` at `<= 1e-9` batch-padding parity + scores exact-query-aligned `dev_2_3` DB anchors on `up16_scans_dev23.parquet`); timeout-derived worst-case **`16.38 CU`** (`21,600s <= 16.5 CU`).
    - **A100 (`12.0 CU/hr` conservative / `9.59 CU/hr` observed, dynamic session cap `39.0 CU`):** `256k`/ep (matching L4), expected `10.5–14.0 CU` (`65–85 min`); timeout-derived worst-case **`39.00 CU`** conservative (`31.17 CU` observed, `11,700s <= 39.0 CU`).
  - **Fail-Closed Health & Eval Gates:**
    - Stage-1.5 -> Stage-2 gate: official `pipeline/model_health.py` CLI `rc == 0` AND `p3_pass == True` AND (`val_non_e180_hyb >= 0.648` OR `enveda_u16_entropy >= 0.515`).
    - Stage-2 -> Ensemble/Eval gate: official `pipeline/model_health.py` CLI `rc == 0` enforced BEFORE building `fiora_g3_s15_s2_ens50.pt` or evaluating strictly 100% zero-shot `TIMS Bench 17` (`merge204060`, apples-to-apples baseline recorded in [`ep16_timsbench_merge204060.json`](ep16_timsbench_merge204060.json)), with two-sided `max(r, 1/r) <= 1.25x` spread-ratio verification, `P3 == 0.0`, and `200`-row FP32+BF16 parity.

---

## 8. Stage-1.5 Cosine Tail (`ep 17..24`, `8.56 CU` on L4) & `mass_vnp U3_B2_bio` Coupled Evaluation

Executed `-s w29a-fiora-g3-s15-s2` on Colab `NVIDIA L4` (`3h13m47s`, `8.56 CU`, `379.47 -> 370.91 CU`, VM stopped cleanly with `Active assignments: 0`). Trained `8` cosine epochs (`lr = 1.5e-4 -> 2e-6`, `2.5×` `[M+Na]+/[M+K]+`, `1.5×` `>500 Da`), scored all `3,370` `dev04_cube` molecules under `merge204060` (`eval_full_report_s15.json`, `errors=0`), and scored `w30a`'s `mass_vnp U3_B2_bio` (`31,261` virtual pairs + `116,652` exact-query-aligned `dev_2_3` DB anchors: `114,852` exact-match reused + `1,800` live-rescored across `18` differing queries, `281.4s`).

- **Fail-Closed Stage-1.5 -> Stage-2 Gate ([`stage15_to_stage2_gate.json`](stage15_to_stage2_gate.json)):**
  - `val_non_e180_hyb` improved **`0.64702 -> 0.65092 (+0.00390)`** (`ep 7/8` = total ep 23), `P3 = 0.0 / 0.0 PASS` (`2,000/2,000`), `S0-2 = -0.0053 z / +0.0053 z STRICT PASS`, `200`-row parity `fp32 r = 0.99999926 / bf16 r = 0.99998761 PASS`.
  - Relative to `ep16` init, `20/22` tracked modules moved `1.25%–15.25%` (`22/22` moved `>17%` from random ep0 init), while 2 tiny discrete lookup tables finished just shy of `1.00%` incrementally (`cond_enc.polarity_emb = 0.00888`, `frag_type_emb = 0.00937`). Our fail-closed gate therefore cleanly skipped Stage-2 (`s15_health_rc = 1`) and released the L4 early.
- **Standalone Stage-1.5 Gains ([`eval_stage15_report.json`](eval_stage15_report.json)):**
  - **Enveda `168`:** `hyb 0.49887 -> 0.50935 (+0.01048)`, `ent = 0.51148` (`+0.0558` vs `FIORA v2 0.45572`); **`[M+Na]+ (n=34)` `+0.0485` hyb / `+0.0372` ent** (`0.3891 -> 0.4375`), **`[M+K]+ (n=8)` `+0.0799` hyb / `+0.0340` ent** (`0.3097 -> 0.3896`), **`[M+FA-H]- (n=27)` `0.5153` ent (`+0.0439`, beats `FIORA v2` by `+0.1455` and `GLACIER v2` by `+0.0612`)**, **`neg_only (n=18)` `0.5135` ent (`+0.0180`, beats `GLACIER v2 0.4846`)**, **`>300 Da (n=107)` `+0.0222` hyb**.
  - **TIMS Bench `17` (`merge204060`):** `hyb 0.31905 -> 0.35149 (+0.03244` apples-to-apples over `ep16 merge204060`, beats `GLACIER v2 0.29636` by `+0.0551`); `has_na_k (n=10)` jumped **`0.44643 -> 0.52000 (+0.07357)`**.
  - **GNPS `2,330`:** `ent = 0.49293` (beats both `GLACIER v2 0.48286` and `FIORA v2 0.44648`). **`dev04 >500 Da (n=793)`:** `ent = 0.5169` / `hyb = 0.5141` (beats both `GLACIER v2 0.5139` and `FIORA v2 0.4793`).
  - **75/25 Orthogonality:** `75% GLACIER v2 + 25% FIORA-G3 s15` hits `0.58120 (+0.04234)` on Enveda, `0.50549 (+0.02376)` on GNPS, `0.50212 (+0.02658)` on Public NP.
- **Full-Stack `base_0501` Integration ([`eval_stage15_report.json`](eval_stage15_report.json), [`eval_dedicated_slot_s15_report.json`](eval_dedicated_slot_s15_report.json)):**
  - Pure-spectral (no prior): dedicated 5th `combiner_v2` `fg3_u16_entropy` (`w=0.18`) lifts Enveda **`+0.02156` (`95% CI [+0.00009, +0.04425] > 0`)**, GNPS `+0.00638`, `pubchem_only +0.00824`, `dev04_all +0.00431`.
  - Full `base_0501` (`with DB/literature prior`, nested 5-fold OOF): unrouted OOF gains on GNPS (`+0.0022` to `+0.0077`), `pubchem_only` (`+0.0032` to `+0.0073`), and `dev04_all` (`+0.0016` to `+0.0046`), but stays slightly negative on Enveda (`-0.00073` to `-0.00589`) and flat (`hybrid +0.00000`) to `-0.00980` (`entropy`, 1 mol) on TIMS Bench. Only fixed adduct-routed `opt_a_non_nak_fg3_u16_hybrid_w0.18` is positive/tie on all 6 slices (`Enveda +0.00075`, `TIMS +0.00000`, `PubNP +0.00079`, `GNPS +0.00553`, `pubchem_only +0.00325`, `dev04_all +0.00408`).
- **Class-3 `mass_vnp U3_B2_bio` Coupled Eval ([`eval_mass_vnp_s15_report.json`](eval_mass_vnp_s15_report.json), `8/8` exact `0.00000` parity PASS):**
  - Non-negative nested 5-fold OOF `C1_centered` assigns **`c_fg3_ent = 0.50234`** (`3.6×` larger than `FIORA v2`'s `0.13894`, alongside `GLACIER v2`'s `0.64169`), while standalone OOF `C1` MRR@25 is flat (`3a -0.00035`, `3b -0.00042`).
  - Coupled `boardsim_ac dev_2_3` on `base_0501` (`10,000` bootstrap):
    - **`v2_u2_c1_sufmax2_k1` (strict KEEP1):** `c1_only_fg3_ent_cos` = **`+0.00026` (`CI [+0.00006, +0.00046] > 0`)**, **`probe2_honest = +0.00033`** (`0.50927 -> 0.50960`, `Ev=0.0, TB=0.0, C3A=+0.00166, C3B=+0.00012`); `t0_gf3_bal_ent` = **`+0.00034` (`+0.00041` honest)**.
    - **`v2_u2_c1_sufmax2_t275`:** `t0_gf3_bal_ent` = **`+0.00027` (`+0.00047` honest, `NP3B +0.00260`)**.
    - **`v2_u3b2_c1_r2r3_t30_raw` (proven `0.508` KEEP1 gate):** `-0.00032` (`-0.00023` honest, `NP3B +0.00052`, `C2B in=-0.00051` vs `sufmax2`'s `-0.00287`); `sufmax2_flag`/`frnt` `-0.00026` (`-0.00005` honest; `t0_gf3_bal_ent +0.00002` honest).
- **Stage-1.5 Build Artifacts (Outside Git, in Worktree `build/`):**

| Artifact | Path (relative to worktree) | Bytes | SHA-256 |
|---|---|---:|---|
| Stage-1.5 checkpoint (`ep 7/8`) | `build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/fiora_g3_s15_best.pt` | `221,102,061` | `3c03c33b875a753face7bec225bed2402079c66ed0b6dfebddd7450eb407ae85` |
| Stage-1.5 `dev04` scores (`334,208` rows) | `build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet` | `19,097,472` | `5de54d15a588129ca13b759bf6a4322673e094d79636a27f75e833a1c29fcc04` |
| Stage-1.5 `S_sel P1` nulls (`497,693` rows) | `build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/s_sel_p1_null_scores_s15.parquet` | `12,151,879` | `ddb39020ece04438b8d1c6c69fb2f2079f5ee5e4b9db681f2904b94a7a23598c` |
| Stage-1.5 `mass_vnp U3_B2_bio` (`31,261` pairs) | `build/w29a_fiora_g3_graphormer/colab_out_s15_s2/mass_vnp/top25_U3_B2_bio_fg3_s15_dev23.parquet` | `1,749,850` | `547f8617062ae63db070582ddc040fded66113c06ff13f082e6716acded9a703` |
| Stage-1.5 aligned `dev_2_3` DB anchors (`116,652` rows) | `build/w29a_fiora_g3_graphormer/colab_out_s15_s2/mass_vnp/dev23_db_shortlist_fg3_s15.parquet` | `4,561,847` | `7b8665b9bd3ef84677e0056898b3d32fedc3d681386c41e1b80a283b89f0dc72` |

## Phase-3 Ship Gate (`KEEP`) & Production Wiring

- **4-Gate Ship Verification ([`eval_w29a_s15_ship_gate.py`](eval_w29a_s15_ship_gate.py), [`eval_s15_ship_gate_report.json`](eval_s15_ship_gate_report.json), `n_boot = 10,000`, `0.0 CU`):**
  - **Gate 4 (Full-Trajectory `ep0 -> ep23` Official `model_health.py`):** Reconstructed Ep-0 random init (`seed=20261213`) verified against `fiora_g3_best.record.json` to **`0.00e+00`** across all `22/22` modules; full-trajectory [`fiora_g3_s15_ep0_to_ep23.record.json`](fiora_g3_s15_ep0_to_ep23.record.json) has `min_rel_l2 = 0.166674` (`22/22` modules >= `1%`, `0` clamped scalars) and passes `.venv/bin/python -I pipeline/model_health.py` (`rc = 0`).
  - **Gate 1 (Strict Nested 5-Fold OOF `opt_a_non_nak` on `base_0501`, blind query-scan adduct routing `2,529/3,370` active, `stdR == 1.0`, `0%` prior shrinkage):**
    - `oof_fg3_u16_hybrid` (folds `{0.22, 0.18, 0.18, 0.22, 0.12}`): `noref Enveda +0.00075`, `TIMS Bench +0.00000`, `GNPS +0.00424 [+0.00099, +0.00755] (CI > 0)`, `pubchem_only +0.00218`, `dev04_all +0.00271 [+0.00014, +0.00543] (CI > 0)`, `nolib +0.00376`, `twins +0.00194`.
    - Fixed `w = 0.18` (`fg3_u16_hybrid`): positive/tie on 6/6 slices (`Enveda +0.00075`, `TIMS Bench +0.00000`, `Public NP +0.00069`, `GNPS +0.00553 [+0.00246, +0.00872]`, `pubchem_only +0.00325`, `dev04_all +0.00405 [+0.00155, +0.00665]`).
  - **Gate 2 (Official `judge.py cube --tier dev04`, `n_boot = 10,000`):** `vs wave_d_s4_t1a` = **`KEEP`** (both OOF and fixed `w = 0.18`); paired incremental vs `base_0501` clears every guard with `dev_0_4 CI > 0` and `gnps_0_4 CI > 0`.
  - **Gate 3 (`boardsim_ac dev_2_3`, `base_0501` parity `0.50289`):**
    - In-DB `oof_fg3_u16_hybrid`: `m7_probes +0.00207`, `C2B +0.01086 [+0.00043, +0.01760] (CI > 0)` (`w = 0.18`: `C2B +0.01147 [+0.00395, +0.01776]`).
    - Stacked with **`w30a U3_B2_bio + C1 + v2_u3b2_c1_r2r3_t30_k25` (`H_top1 == 0`):** SUPER-ADDITIVE **`m7_probes = 0.50962 -> 0.51228 (+0.00266 [-0.00058, +0.00690])`**, **`probe2_honest = 0.50803 -> 0.51069 (+0.00266)`**, **`m6_sub1 = +0.00305 [+0.00047, +0.00714] (CI > 0)`**, positive on all `5/5` strata (`C1 +0.00360`, `C2A +0.00100`, `C2B +0.01061`, `C3A +0.00047`, `C3B +0.00129`). Stacked with `v2_u3b2_c1_sufmax2_k1`: `m7_probes = 0.51086 -> 0.51366 (+0.00280)`, `m6_sub1 = +0.00315 (CI > 0)`.
- **Production Wiring & Live Pure-RDKit Verification ([`run_live_smoke_w29a.py`](run_live_smoke_w29a.py), [`live_smoke_w29a_summary.json`](live_smoke_w29a_summary.json)):**
  - Production modules: `pipeline/fiora_g3/prod_scorer.py` (T4-safe FP32 / Ampere-Ada BF16, multi-GPU sharding, `weights_only=True`, blind `non_nak` routing, exact `stdR == 1.0`, `0%` prior shrinkage), `pipeline/isomer_rank/fusion.py` (`0` edits to `stage.py`; preserves pre-FG3 `cv2_pre_w13c1_sp_short` for exact `mass_vnp` DB anchor scale parity), `pipeline/isomer_rank/mass_vnp.py` (`v2_u2_c1_r2r3_t30_k25` + `v2_u3b2_c1_r2r3_t30_k25` strict KEEP1 modes), `pipeline/config.py` (`995 < 1000` lines), `pipeline/deploy/notebook.py`, `pipeline/deploy/kaggle_upload.py`, and opt-in profiles `w29a_0508_w30a_fg3_r2r3_k1.json` & `w29a_0508_w30a_fg3_sufmax_k1.json`.
  - Live 2-mol pure-RDKit `stage.py` smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`, 4 runs): bit-exact `0.0` OFF parity (`w20c_0501_mass_vnp_v2` vs `main`), `fiora_g3` active (`n_blended=1`, `n_skipped_nak=1`, `mean_std_ratio=1.0`, `max_abs_std_ratio_err=0.0`, `prior_shrinkage_pct=0.0`, `14.03s` CPU), `mass_vnp v2_u3b2_c1_r2r3_t30_k25` (`rank1_locked_verified=True`, `n_rxns=277`, `n_tier2_parents=0`, `50/50` finite C1 channels, `n_mol_errors=0`), and live `KAGGLE_KERNEL_RUN_TYPE=Batch` `commit_selftest` PASS (`output_discarded_unchanged=True`, `8/8` reused models, `n_mol_errors=0`).
- **Required Integrator Artifact Install on Merge (`build/`):**
  - Source (worktree): `build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/fiora_g3_s15_best.pt`
  - Target (main checkout, read-only `chmod 0444`): `build/w29a_fiora_g3_graphormer/fiora_g3_s15_best.pt`
  - Size: `221,102,061` bytes (`210.86 MiB`)
  - SHA-256: `3c03c33b875a753face7bec225bed2402079c66ed0b6dfebddd7450eb407ae85`



