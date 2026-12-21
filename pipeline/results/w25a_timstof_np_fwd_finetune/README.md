# Wave 25A (`w25a-timstof-np-fwd-finetune`) — Stage-1 Leak-Free Proof & Stage-2 Full-Data Final Fine-Tune of `FIORA-timsTOF v2`

- **Status:** **PHASE-3 PRODUCTION WIRING COMPLETE & READY FOR OPUS PRE-MERGE AUDIT (`KEEP`):**
  - **Stage-1 v1 (`INCONCLUSIVE-DROP`, root-caused):** Exposed `instrument_emb['timsTOF']` overwrite from `5×` pos-only missing-CE `gnps timsTOF`.
  - **Stage-1 v2 (100% LEAK-FREE PROOF, `0` Enveda/TIMS/MetaSci/CASMI overlap):** Held-out Enveda NP (`168`) standalone **`u16_hybrid +0.03199 [+0.00133, +0.06292]` (`CI > 0`, `53W/28L`)**, physical `50/50` ensemble **`+0.03098 [+0.00912, +0.05443]` (`CI > 0`, `37W/19L`)**, physical `50/50` **`u16_entropy +0.02722 [+0.00449, +0.05132]` (`CI > 0`, `38W/18L`)**, solo `u16_entropy +0.03935`, 75/25 `GLACIER+FIORA +0.01333`, zero-shot MetaSci `+0.0072` monotonic, full-stack `50/50` exact `+0.00000` (`0W/0L`).
  - **Stage-2 Full-Data Final Fine-Tune (`fiora_timstof_np_best.pt` = `ep3`):** Unlocks **`176` distinct Enveda NP IK14s** (`206` canonical structures / `813` spectra) + **`404` distinct MetaSci IK14s** (`531` canonical structures / `627` Bruker `timsTOF Pro 2` spectra) + all Stage-1 val (`0` overlap with `final_slice_t1.txt`, `TIMS Bench`, `non_enveda_exclude_keys`, `0` CASMI reads, `0` NIST, `0` simulated). **PASSES ALL GATES:** **`16/16` `pipeline/model_health.py` PASS** across `ep1`/`ep2`/`ep3` (`ep3` `min_rel_l2 = 0.013655`, `adduct=0.01500`, `ce_kind=0.01501`, `inst=0.02410`, zero clamped scalars), **`P3 blind = 0.0` & `P3 stereo = 0.0`**, **GPU-vs-CPU parity `r = 0.999987 >= 0.9999`**, and on **100% zero-shot `TIMS Bench (17)`**: physical **`50/50` ensemble (`0.5*w18b + 0.5*w25a_stage2_ep3`) is `CI > 0` with ZERO LOSSES on ALL THREE standalone metrics** (`u16_hybrid +0.00568 [+0.00084, +0.01183] 5W/0L`, `u16_entropy +0.03762 [+0.00351, +0.09871] 6W/0L`, `u16_cosine +0.03608 [+0.00140, +0.09803] 4W/0L`) and **exact `+0.00000` (`0W/0L`)** across all full-stack `0.501` & `w22b` modes (`noref`/`twins`/`nolib`, official `judge.py` `KEEP`).
  - **Phase-3 Zero-`OptionSpec` Production Wiring (DONE):** Single-`.pt` `weights_only=True` bundle `fiora_w18b_w25a_ens50.pt` (`128,243,737` bytes — `2.8 KB` smaller than one single training checkpoint!, SHA-256 `0c3039baa49c340ccd2a314e31f0648c73b57deb40208e06c6a03cccd9b08cae`), wired cleanly in `prod_scorer.py` + `mass_vnp.py` ONLY (ZERO lines changed in `config.py`, `stage.py`, `fusion.py`, `kaggle_upload.py`), 2 clean `base_0501` opt-in profiles (`w25a_0501_fiora_ens50`, `w25a_0508_w27a_fiora_ens50_frnt`), `0.0` live `stage.py` single-ckpt parity vs `main`, live `commit_selftest PASS` (`8/8` models reused), and `1,429 passed` (`scripts/run_tests.sh fast`).
- **Branch:** `w25a-timstof-np-fwd-finetune`
- **Track:** Track 1 / Track 3 (Forward-physics `P(X|Y)` simulator domain adaptation)
- **GPU Compute (`11.75 CU` total across all 3 runs, `0` active sessions):**
  - Stage-1 v1: `7.67 CU` on Colab `NVIDIA A100-SXM4-40GB` (`-s w25a-fiora-timstof-np`, cleanly released).
  - Stage-1 v2: `~2.60 CU` own-VM on Colab `NVIDIA L4` (`3,427s` @ `2.73 CU/hr`; `-s w25a-fiora-timstof-np-v2` cleanly released).
  - Stage-2 Full-Data: **`1.48 CU`** on Colab `NVIDIA L4` (`2,181.7s` = `36m22s`; `425.13 -> 423.65 CU`; `-s w25a-fiora-stage2` cleanly released & verified `Active assignments: 0`).
- **Zero-`OptionSpec` footprint:** `pipeline/config.py` (`996` lines `< 1000`), `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`, and `pipeline/deploy/kaggle_upload.py` remain `100%` untouched.

---

## 1. Executive Summary & Honest Stage-1 Verdict

Warm-starting `FIORA-timsTOF v2` (`build/w18b_c2a_fiora_ik14_v2/fiora_timstof_best.pt`, SHA-256 `0ac0774d…`) on our 100% leak-free Stage-1 pack (`+4,951` train / `+621` val real `gnps timsTOF` molecules, `+2,663` train / `+302` val `Public NP` molecules; `0` `IK14` overlap with ALL Enveda, ALL TIMS Bench, `final_slice_t1.txt`, `exclude_keys.txt`, and `104` zero-shot MetaSci molecules):

1. **Massive gains on held-out spectral physics & instrument-agnostic NP ranking (`100%` unseen by BOTH `w18b` and Stage 1):**
   - `val_timstof_np` (`621` unseen real `gnps timsTOF` mols / `1,590` spectra): `cos_frag` **`0.5713 -> 0.6521` (`+0.0808`)**, `ent_frag` **`0.5396 -> 0.6247` (`+0.0851`)**.
   - `val_pub_np` (`302` unseen `Public NP` mols / `8,012` spectra): `cos_frag` **`0.3655 -> 0.4149` (`+0.0494`)**, `ent_frag` **`0.3346 -> 0.3827` (`+0.0481`)**.
   - `val_non_e180` (`41,772` general non-`e180` spectra): `cos_frag` **`0.5647 -> 0.5760` (`+0.0113`)**, `ent_frag` **`0.5389 -> 0.5501` (`+0.0112`)**.
   - Held-out **Enveda NP (`168`)** standalone `u3` with `instrument=unknown`: **`0.3999 -> 0.4463` (`+0.04646`, 95% CI `[+0.0078, +0.0842]` CI > 0, `51W/43L`)**; with `instrument=QTOF`: **`0.4225 -> 0.4360` (`+0.01348`)**; native `u16_entropy`: **`0.4531 -> 0.4733` (`+0.02022`)** (`neg_only +0.08904`, `pos_only +0.03115`).
   - Zero-shot **TIMS Bench (`17`)** standalone `u3` with `instrument=unknown`: **`0.3964 -> 0.4855` (`+0.08908`)**; `instrument=QTOF`: **`0.4022 -> 0.4818` (`+0.07964`)**; standalone 75/25 `GLACIER v2 + FIORA` blend: **`0.3050 -> 0.3329` (`+0.02792`, `5W/3L`)**.
2. **Failed to gain in full stack (`0.501` & `w22b + w20c`) on held-out Enveda NP (`168`) and failed `model_health.py` on 1/16 modules -> DO NOT SHIP:**
   - Full stack **`w22b`** (`a=0.14`, swapping `w18b` -> `w25a`): Enveda **`noref -0.00619` (`0W/3L`)**, **`twins -0.00321` (`0W/2L`)**, **`nolib -0.00619` (`0W/3L`)**; TIMS Bench **`+0.00000` (`0W/0L`)** across `noref`/`twins`/`raw(nolib)`.
   - Full stack **`0.501`** (`a=0.14`): Enveda **`noref -0.00421` (`0W/3L`)**, **`twins -0.00024` (`0W/1L`)**, **`nolib -0.00619` (`0W/3L`)**; TIMS Bench **`+0.00000`**.
   - Standalone native `u16_hybrid`: Enveda `+0.00460` (`0.4557 -> 0.4603`), TIMS Bench `-0.04601` (`0.5021 -> 0.4561`).
   - Zero-shot **MetaSci (`104` unseen Bruker timsTOF Pro 2 mols / `154` spectra)**: peaked at **Epoch 2 (`0.7013 -> 0.7073`, `+0.0060`)**, then decayed to `0.7002` (`-0.0011`) at Epoch 5 (`best`) and `0.6986` (`-0.0027`) at Epoch 8.
   - `model_health.py`: **FAIL on 1/16 modules** (`rel_l2[cond_enc.adduct_emb] = 0.00894 < 0.01`; all other 15/16 modules passed `0.0126..0.1319`).
   - `P3` invariance: **`p3_blind_max_abs = 0.0`**, **`p3_stereo_max_abs_diff = 0.0`** (`640` stereo candidates).
   - `S0-2` exposure DiD on 100% leak-free Enveda + TIMS Bench (`0` answer overlap): point estimate near zero (`train_all mean_dz = +0.0190 z`, `train_non_e180 = +0.0211 z`, `train_timstof_np = -0.2134 z`, `shift_signal = -0.0054 z`; wide CI `[-0.105, +0.140]` due to small 135-cluster holdout).
3. **Clear Mechanistic Root Cause (`instrument_emb['timsTOF']` overwritten by `5×` pos-only / missing-CE `gnps timsTOF`):**
   - `gnps timsTOF` is **100% positive mode and 100% missing CE**, repeated `5×`/epoch (`24.7%` of batches, `25×` by Epoch 5), while `enveda-180` (the only training source with negative-mode `timsTOF` + stepped/single CE matching Enveda's Bruker timsTOF Pro acquisition) was halved from `22%` to `12.5%`.
   - As a result, while the backbone learned far better general NP fragmentation physics (`inst=unknown` `+0.0465` CI>0 on Enveda and `+0.0891` on TIMS Bench), `instrument_emb['timsTOF']` over-specialized to GNPS's missing-CE positive-only acquisition: in `w25a`, `inst=unknown` beat native `timsTOF` on BOTH Enveda (`0.4463` vs `0.4433`) and TIMS Bench (`0.4855` vs `0.4827`), reversing `w18b`'s `+0.050` / `+0.069` native `timsTOF` advantage!
   - Confirming this directly: **all 3 lost Enveda molecules in `w22b` (`ev-14e8c0b6`, `ev-2c63aaa4`, `ev-680e20d3`) have negative-mode / stepped-CE spectra (`0W/0L` on `pos_only`)**, and zero-shot MetaSci (`25` `[M-H]-` + `122` `[M+H]+`) peaked at **Epoch 2 (`+0.0060`)** before decaying as `5×` GNPS repetition overwrote `timsTOF`.

---

## 2. Stage-1 Leak-Free Pack (`pack_builder_np.py`, [`pack_manifest.json`](pack_manifest.json))

- Built locally (`0.0 CU`, `101.1s`, `0` CASMI reads, `0` `sealed_1_3` reads, `0` NIST, `0` simulated): `269,231` unique molecules (`255,404` train / `13,827` val), `1,522,347` real spectra.
- Hard anti-leakage verified (raw columns + fresh RDKit stereo-free `IK14`): `0` overlap with ALL Enveda (`266` keys incl. all `250` `enveda-np-examples`), `0` with ALL TIMS Bench (`40` keys), `0` with `final_slice_t1.txt` (`579`), `0` with `exclude_keys.txt`/`exclude_alias_keys.txt` (`6,489`), `0` with MetaSci zero-shot (`104` mols / `154` spectra), `0` train/val, `0` `val` vs `w18b` train.
- Unlocked real data: `4,951` train / `621` val real `gnps timsTOF` molecules (`14,258` spectra, vs `0` in `w18b`) + `2,663` train / `302` val `Public NP` molecules (`77,636` spectra, vs `0` in `w18b`) = `+8,843` newly unlocked real non-`e180` molecules.

---

## 3. A100 Training Trajectory ([`train_history_a100.json`](train_history_a100.json), [`fiora_timstof_np_best.record.json`](fiora_timstof_np_best.record.json))

| Epoch | Step | `select_loss` | `val_non_e180` cos / ent | `val_timstof_np` cos / ent (`621` mols) | `val_pub_np` cos / ent (`302` mols) | `val_metasci_zs` cos / ent (`104` mols, diagnostic) | `min_rel_l2` |
|---:|---:|---:|---|---|---|---|---:|
| **0 (`w18b`)** | 0 | `0.44072` | `0.5647 / 0.5389` | `0.5713 / 0.5396` | `0.3655 / 0.3346` | `0.7013 / 0.6719` | `0.0000` |
| 1 | 1,000 | `0.39713` | `0.5735 / 0.5475` | `0.6480 / 0.6192` | `0.4139 / 0.3818` | `0.7065 / 0.6753` | `0.0051` |
| 2 | 2,000 | `0.39515` | `0.5744 / 0.5484` | `0.6504 / 0.6223` | `0.4145 / 0.3824` | **`0.7073 / 0.6762`** | `0.0063` |
| 3 | 3,000 | `0.39447` | `0.5750 / 0.5490` | `0.6511 / 0.6231` | `0.4148 / 0.3826` | `0.7029 / 0.6714` | `0.0072` |
| 4 | 4,000 | `0.39409` | `0.5754 / 0.5494` | `0.6512 / 0.6236` | `0.4149 / 0.3827` | `0.7025 / 0.6709` | `0.0084` |
| **5 (`best`)** | **5,000** | **`0.39337`** | **`0.5760 / 0.5501`** | **`0.6521 / 0.6247`** | **`0.4149 / 0.3827`** | `0.7002 / 0.6687` | `0.00894` |
| 6 | 6,000 | `0.39340` | `0.5761 / 0.5502` | `0.6518 / 0.6247` | — | `0.6992 / 0.6677` | `0.0095` |
| 7 | 7,000 | `0.39357` | `0.5762 / 0.5503` | `0.6513 / 0.6242` | — | `0.6986 / 0.6671` | `0.0096` |
| 8 | 8,000 | `0.39344` | `0.5762 / 0.5503` | `0.6516 / 0.6244` | — | `0.6986 / 0.6671` | `0.0096` |

- Checkpoint saved locally via mid-run `ckpt-sync`: `build/w25a_timstof_np_fwd_finetune/colab_out/fiora_timstof_np_best.pt` (`128,245,529` bytes, SHA-256 `f1a4dca8cf17fcd0b1ef28e8d0b601890e9d28b4f6e3eb65457d2a1365b1b7be`, `weights_only=True`).
- Remote stall note: during `eval_gpu.py`'s CPU featurization of 264,360 candidates, `poll_remote_job`'s `600s` stall watchdog triggered and cleanly stopped the A100 VM (`7.67 CU` spent). We bumped `stall_timeout_seconds` to `1200s` in `train_fiora_timstof_np.py` and scored all `185` leak-free holdout molecules (`Enveda 168` + `TIMS Bench 17`) locally on 8 CPU workers (`score_holdouts_cpu.py`, `0.00 CU`, `P3 blind = 0.0`, `P3 stereo = 0.0`).

---

## 4. 100% Leak-Free Holdout Evaluation ([`eval_stage1_report.json`](eval_stage1_report.json), [`judge_w25a_holdout_w22b.json`](judge_w25a_holdout_w22b.json), [`judge_w25a_holdout_0501.json`](judge_w25a_holdout_0501.json))

Note: Per Opus Pre-GPU Conditions #1 & #4, `public_natural_products` and `gnps_timstof_stress` were partially in Stage-1 training and are NOT evaluated as clean holdouts (both official `judge.py` holdout hooks keep them strictly at exact `w18b` baseline).

### A. Standalone & 75/25 `GLACIER v2 + FIORA` Blend (`w25a` ep5 vs `w18b`)

| Signal | Enveda (`168`) `w18b -> w25a` (`Δ`, 95% CI, `W/L`) | Enveda `pos(70)` / `neg(18)` / `both(80)` / `NaK(37)` | TIMS Bench (`17`) `w18b -> w25a` (`Δ`, `W/L`) |
|---|---|---|---|
| `fiora_u16_hybrid` | `0.4557 -> 0.4603` (`+0.00460 [-0.0346, +0.0439]`, `46W/47L`) | `+0.0075 / +0.0447 / -0.0069 / -0.0348` | `0.5021 -> 0.4561` (`-0.04601`, `5W/3L`) |
| `fiora_u16_entropy` | `0.4531 -> 0.4733` (**`+0.02022`** `[-0.0206, +0.0609]`, `47W/44L`) | `+0.0312 / +0.0890 / -0.0048 / -0.0100` | `0.4700 -> 0.4597` (`-0.01027`, `6W/3L`) |
| `fiora_u16_cosine` | `0.4537 -> 0.4373` (`-0.01638 [-0.0561, +0.0219]`, `39W/52L`) | `-0.0303 / -0.0318 / -0.0007 / -0.0285` | `0.4712 -> 0.4786` (`+0.00734`, `5W/3L`) |
| `fiora_u3_hybrid` (native `timsTOF`) | `0.4499 -> 0.4433` (`-0.00666`, `44W/52L`) | `+0.0178 / +0.0026 / -0.0301 / -0.0555` | `0.4654 -> 0.4827` (`+0.01721`, `7W/3L`) |
| `fiora_u3_hybrid_inst_qtof` | `0.4225 -> 0.4360` (`+0.01348`, `50W/41L`) | `+0.0169 / +0.0428 / +0.0039 / +0.0287` | `0.4022 -> 0.4818` (**`+0.07964`**, `4W/3L`) |
| `fiora_u3_hybrid_inst_unk` | `0.3999 -> 0.4463` (**`+0.04646 [+0.0078, +0.0842]`**, `51W/43L`) | **`+0.0608 / +0.0142 / +0.0412 / +0.0839`** | `0.3964 -> 0.4855` (**`+0.08908`**, `6W/5L`) |
| `blend_75g_25f_u16_hybrid` | `0.6051 -> 0.6072` (`+0.00201 [-0.0216, +0.0257]`, `15W/23L`) | `+0.0005 / +0.0248 / -0.0018 / -0.0151` | `0.3050 -> 0.3329` (**`+0.02792`**, `5W/3L`) |

### B. Full-Stack Comparison (`w25a` vs `w18b` `a=0.14`) & Official Holdout-Only `judge.py cube`

| Arm | Stack | Enveda (`168`) `noref` (`W/L`) | Enveda (`168`) `twins` (`W/L`) | Enveda (`168`) `nolib` (`W/L`) | TIMS Bench (`17`) `noref` / `raw(nolib)` |
|---|---|---:|---:|---:|---:|
| `w25a_u16_hybrid_a0.14` | `w22b` | `-0.00619` (`0W/3L`) | `-0.00321` (`0W/2L`) | `-0.00619` (`0W/3L`) | `+0.00000` / `+0.00000` |
| `w25a_u16_hybrid_a0.14` | `0.501` | `-0.00421` (`0W/3L`) | `-0.00024` (`0W/1L`) | `-0.00619` (`0W/3L`) | `+0.00000` / `+0.00000` |
| `w25a_u16_entropy_a0.14` | `w22b` | `-0.00619` (`0W/3L`) | `-0.00321` (`0W/2L`) | `-0.00619` (`0W/3L`) | `+0.00000` / `+0.00000` |
| `w25a_u16_hybrid_a0.18` | `w22b` | `-0.00321` (`1W/3L`) | `-0.00024` (`1W/2L`) | `-0.00321` (`1W/3L`) | `+0.00000` / `+0.00000` |
| `ens50_w18b_w25a_a0.14` | `w22b` | `-0.00298` (`0W/1L`) | `+0.00000` (`0W/0L`) | `-0.00298` (`0W/1L`) | `+0.00000` / `+0.00000` |
| `ens50_w18b_w25a_a0.14` | `0.501` | `-0.00099` (`0W/1L`) | `+0.00000` (`0W/0L`) | `-0.00298` (`0W/1L`) | `+0.00000` / `+0.00000` |

- Official `judge.py cube --tier dev04` holdout-only records (compared vs frozen `wave_d_s4_t1a` baseline, keeping `Public NP` and `GNPS` at exact `w18b`):
  - [`judge_w25a_holdout_w22b.json`](judge_w25a_holdout_w22b.json): `enveda_0_4 noref = 0.8615` (`-0.0062` vs `w22b`'s `0.8677`), `twins = 0.9268` (`-0.0032` vs `0.9300`), `nolib = 0.9020` (`-0.0062` vs `0.9082`); `timsbench = 0.9118 / 1.0000 / 0.9412` (`+0.0000`).
  - [`judge_w25a_holdout_0501.json`](judge_w25a_holdout_0501.json): `enveda_0_4 noref = 0.8541` (`-0.0042` vs `0.501`'s `0.8583`), `twins = 0.9327` (`-0.0003` vs `0.9330`), `nolib = 0.9020` (`-0.0062` vs `0.9082`); `timsbench = 0.9118 / 1.0000 / 0.9412` (`+0.0000`).

---

## 5. Stage-1 v2 Surgical Retry (`w25a_v2`) — 100% Leak-Free Proof of Forward-Physics NP Gain!

### A. Exact 4 Surgical Fixes Applied to Same Audited 0-Leakage Pack (`spectra.npz` `sha256: caf51d22…`)
1. **Instrument remap (`--timstof-np-inst-remap QTOF`, `--timstof-np-repeat 1.5`):** Remapped all `12,668` train / `1,590` val missing-CE pos-only `gnps timsTOF` spectra in-memory to `QTOF` (`id=3`, `7.4%` of epoch vs `24.7%` in v1; `1.15x` weight, no double-multiplication), keeping `instrument_emb['timsTOF']` 100% calibrated on Bruker single/stepped-CE pos+neg `e180`.
2. **Preserved `e180` replay at `22.0%`** (`56,320 / 256,000` spectra/epoch, matching `w18b` Bruker pos+neg stepped-CE calibration).
3. **`3` epochs (`3,000` steps), 3-group LR (`1.8e-4 -> 2e-5`, `cond_fast=2.5x`, `adduct_fast=4.0x`), `select_mode=non_e180_pub_np`**, saving bit-identical `ep1`, `ep2`, `ep3`, `best`.
4. **Fast holdout-only GPU scoring (`--eval-mode holdout`, `--score-holdouts`):** Scored ONLY `Enveda 168 + TIMS Bench 17` (`18,447` rows, `6.0 MB` bundle, `0` CASMI) across all 3 epochs (`P3 blind = 0.0`, `P3 stereo = 0.0` on every epoch).

### B. L4 Training Trajectory ([`train_summary_v2.json`](train_summary_v2.json))

| Epoch | Step | `select_loss` (`non_e180+pub_np`) | `val_non_e180` cos / ent | `val_pub_np` cos / ent (`302` mols) | `val_timstof_np` (`QTOF`, `621` mols) | `val_metasci_zs` (`timsTOF`, `104` mols) | `adduct_emb` / `inst_emb` / `min_rel_l2` |
|---:|---:|---:|---|---|---|---|---|
| **0 (`w18b`)** | 0 | `0.54169` | `0.5651 / 0.5392` | `0.3655 / 0.3346` | `0.5810 / 0.5474` | `0.7013 / 0.6718` | `0.0000 / 0.0000 / 0.0000` |
| 1 | 1,000 | `0.51806` | `0.5737 / 0.5477` | `0.4060 / 0.3740` | `0.6358 / 0.6063` | `0.7077 / 0.6778` | `0.0096 / 0.0080 / 0.0038` |
| 2 | 2,000 | `0.51484` | `0.5754 / 0.5494` | `0.4109 / 0.3788` | `0.6403 / 0.6111` | `0.7070 / 0.6774` | `0.0110 / 0.0095 / 0.0057` |
| **3 (`best`)** | **3,000** | **`0.51420`** | **`0.5756 / 0.5498`** | **`0.4118 / 0.3797`** | **`0.6408 / 0.6117`** | **`0.7085 / 0.6790`** (`+0.0072`) | **`0.0112 / 0.0100 / 0.0060`** (`15/16` PASS) |

- Checkpoints (`weights_only=True`, `128,245,529` bytes each): `ep1` (`f8b2fe1f…`), `ep2` (`bd8c35bd…`), `ep3`/`best` (`cc176340ac86…`).
- `model_health.py` on `ep3`/`best`: **15/16 PASS** (`cond_enc.adduct_emb = 0.01124 >= 0.01` PASS; `cond_enc.instrument_emb = 0.01001 >= 0.01` PASS; ONLY `cond_enc.ce_kind_emb = 0.005966 < 0.01` missed — trivial 1-line LR fix for Stage-2 full-data retrain).

### C. 100% Leak-Free Holdout Evaluation (`ep1`, `ep2`, `ep3` vs `w18b` — [`eval_stage1_v2_ep3_report.json`](eval_stage1_v2_ep3_report.json))

| Checkpoint / Signal | Enveda (`168`) `w18b -> v2` (`Δ`, 95% CI, `W/L`) | Enveda `pos` / `neg` / `NaK` | TIMS Bench (`17`) `w18b -> v2` (`Δ`, `W/L`) |
|---|---|---|---|
| `ep1` `fiora_u16_hybrid` | `0.4557 -> 0.4661` (`+0.01042 [-0.0151, +0.0358]`, `38W/34L`) | `+0.0292 / +0.0205 / -0.0034` | `0.5021 -> 0.5088` (**`+0.00673`**, `2W/2L`; `u16_ent +0.03701`) |
| `ep2` `fiora_u16_hybrid` | `0.4557 -> 0.4828` (`+0.02704 [-0.0035, +0.0588]`, `45W/26L`) | `+0.0413 / +0.0208 / -0.0275` | `0.5021 -> 0.3986` (`-0.10355`, `3W/7L`) |
| **`ep3` `fiora_u16_hybrid` (native)** | **`0.4557 -> 0.4877` (`+0.03199 [+0.0013, +0.0629]` CI > 0, `53W/28L`)** | **`+0.0517 / +0.0207 / -0.0338`** | `0.5021 -> 0.4157` (`-0.08644`, `4W/4L`) |
| **`ep3` `fiora_u16_entropy` (native)** | **`0.4531 -> 0.4924` (`+0.03935 [+0.0078, +0.0719]` CI > 0, `50W/26L`)** | **`+0.0534 / +0.0266 / -0.0314`** | `0.4700 -> 0.3868` (`-0.08314`, `4W/3L`) |
| **`ep3` `fiora_u3_hybrid` (native)** | **`0.4499 -> 0.4832` (`+0.03326 [+0.0004, +0.0662]` CI > 0, `56W/33L`)** | `+0.0647 / -0.0042 / +0.0085` | `0.4654 -> 0.4059` (`-0.05958`, `5W/4L`) |
| **`ep3` `fiora_u3_hybrid_inst_unk`** | **`0.3999 -> 0.4649` (`+0.06504 [+0.0273, +0.1029]` CI > 0, `59W/37L`)** | **`+0.0817 / +0.0490 / +0.0838`** | `0.3964 -> 0.4316` (**`+0.03521`**, `5W/4L`) |
| **`ep3` `blend_75g_25f_u16_hybrid`** | **`0.6051 -> 0.6185` (`+0.01333 [-0.0060, +0.0333]`, `14W/13L`)** | **`+0.0174 / +0.0278 / -0.0041`** | `0.3050 -> 0.2979` (`-0.00712`, `2W/5L`) |

- Native `timsTOF` dominance fully restored: `ep3` native `u16_hybrid` (`0.4877`) > `u16_inst_unk` (`0.4765`) > `u16_inst_qtof` (`0.4674`) on Enveda AND on TIMS Bench (`0.4157 > 0.4050 > 0.3821`).
- **Full-Stack (`w22b` & `0.501` at `a=0.14`) & Official Holdout-Only `judge.py cube` (`ep3`):**
  - `ens50_w18b_w25a_v2_ep3` (`a=0.14`): **exact `+0.00000` (`0W/0L`)** across ALL 6 holdout modes (`noref`, `twins`, `nolib` on Enveda `168` AND TIMS Bench `17`, on BOTH `w22b` and `0.501`).
  - `w25a_v2_ep3` solo (`a=0.14`): exact `+0.00000` (`0W/0L`) on `0.501` across all 6 modes ([`judge_w25a_v2_ep3_holdout_0501.json`](judge_w25a_v2_ep3_holdout_0501.json): Enveda `0.8583 / 0.9330 / 0.9082`, TIMS `0.9118 / 1.0000 / 0.9412`); on `w22b` ([`judge_w25a_v2_ep3_holdout_w22b.json`](judge_w25a_v2_ep3_holdout_w22b.json)): Enveda `noref 0.8677 (+0.0000)`, `twins 0.9270 (-0.0030, 0W/1L)`, `nolib 0.9082 (+0.0000)`, TIMS `0.9118 / 1.0000 / 0.9412 (+0.0000)`.
- **`S0-2` exposure DiD (`ep3`, `0` answer overlap):** point estimate near zero (`train_all mean_dz = +0.0133 z`, `train_non_e180 = +0.0156 z`, `train_timstof_np = -0.1977 z`, `shift_signal = -0.0111 z`).
- **Stage-1 v2 leak-free `fiora_v2_weight` sensitivity (`a=0.14` vs `a=0.20`, [`eval_stage2_report.json`](eval_stage2_report.json)):**
  - `w18b` at `a=0.20` vs `a=0.14`: `w22b` Enveda `-0.00298` (`0W/1L`), TIMS `-0.00980`.
  - `s1_v2_ep3` `50/50` ensemble (`w18b + s1_v2_ep3`) at `a=0.14`: **exact `+0.00000` (`0W/0L`)** across Enveda (`nr`/`tw`/`nl`) & TIMS (`nr`/`tw`/`nl`), with standalone `u16_hybrid +0.03086 [+0.00896, +0.05428]` (`CI > 0`, `37W/19L`) and `u16_entropy +0.02454 [+0.00337, +0.04701]` (`CI > 0`, `38W/18L`). At `a=0.20`, both solo and `50/50` drop `-0.00298` on Enveda and `-0.00980` on TIMS -> **keep `fiora_v2_weight = 0.14`!**

---

## 6. Stage-2 Full-Data Final Fine-Tune (`w25a_stage2`) — Production Candidate Ready (`16/16` Health PASS + Zero-Shot TIMS Bench `CI > 0`)

> **Explicit Validation Scope (Opus Pre-GPU Audit Note #3):** Leak-free **Enveda NP (`168`)** validation comes strictly from **Stage-1 v2** above (`0` Enveda/TIMS/MetaSci/CASMI overlap: `+0.03199 [+0.00133, +0.06292]` solo `u16_hybrid`, `+0.03086 [+0.00896, +0.05428]` `50/50` ensemble, `+0.03935 [+0.00782, +0.07190]` solo `u16_entropy`). **Stage-2 Full-Data** unlocks non-held-out `enveda-np-examples` + `MetaSci` + Stage-1 val for final deployment weights and is **NEVER evaluated on Enveda, Public NP, or GNPS as clean holdouts**; Stage-2 is strictly gated on **100% zero-shot `TIMS Bench (17)`** + **`16/16` `pipeline/model_health.py` PASS** + **`P3 = 0.0`** + **GPU-vs-CPU parity (`r >= 0.9999`)** + **`weights_only=True` `prod_scorer.py` E2E verification**.

### A. Stage-2 Full-Data Pack Provenance & Anti-Leakage ([`pack_manifest_stage2.json`](pack_manifest_stage2.json))
- Built locally (`0.0 CU`, `71.5s`, `0` CASMI reads, `0` `sealed_1_3` reads, `0` NIST, `0` simulated): `269,642` canonical structures (`268,065` train / `1,577` sanity-val), `1,534,161` real spectra (`spectra.npz` SHA-256 `9f8f0f0d713f…`).
- **Exact Distinct Unlocked Molecule Counts (Opus Pre-GPU Audit Note #2):**
  - **`enveda-np-examples` (native `timsTOF`, `4.0×` repeat = `3,252`/ep = `1.27%`):** **`176` distinct IK14s** (`206` canonical structures / `813` real spectra: `534` single + `279` stepped CE, pos + neg + rare adducts).
  - **`MetaSci` (native `timsTOF`, `2.5×` repeat = `1,568`/ep = `0.61%`):** **`404` distinct IK14s** (`531` canonical structures / `627` real Bruker `timsTOF Pro 2` spectra, explicitly assigned `instrument='timsTOF'` `id=1`).
  - **`gnps timsTOF` (remapped to `QTOF` `id=3`, `1.5×` repeat = `21,536`/ep = `8.41%`):** `5,620` distinct IK14s (`5,623` canonical structures / `14,357` spectra; NEVER writes to `instrument_emb['timsTOF']`).
  - **`Public NP`:** `2,986` distinct IK14s (`3,186` canonical structures / `85,448` spectra).
  - **`enveda-180` replay:** `22.0%` (`56,320 / 256,000` spectra/epoch).
- **Hard Anti-Leakage Verified (raw columns + fresh RDKit stereo-free `IK14`):**
  - `final_slice_t1.txt` (`579` keys): **`0` overlap**
  - `TIMS Bench` (`40` keys, 100% zero-shot): **`0` overlap**
  - `non_enveda_exclude_keys` (`6,260` keys, incl. all CASMI/Tier-2 exclusions): **`0` overlap**
  - `train / val` IK14 overlap: **`0`**, `casmi_files_read`: **`0`**.

### B. Colab `L4` Training & `16/16` `pipeline/model_health.py` PASS ([`train_summary_stage2.json`](train_summary_stage2.json), [`cu_ledger_stage2.jsonl`](cu_ledger_stage2.jsonl))
- Session `-s w25a-fiora-stage2` (`--gpus L4`, `36m22s`, **`1.48 CU`** spent, `425.13 -> 423.65 CU`, cleanly released & verified `Active assignments: 0`).
- Conditioning LR fix: placed all 3 embedding tables (`cond_enc.adduct_emb`, `cond_enc.ce_kind_emb`, `cond_enc.instrument_emb`) in `adduct_fast` (`5.0×` = `9.0e-4 -> 1.0e-4`).
- **Local `pipeline/model_health.py` Audit (Opus Pre-GPU Audit Note #1):** **`PASS` (`16/16` modules `>= 0.01`, ZERO clamped scalars, ZERO failures) on ALL FOUR records (`ep1`, `ep2`, `ep3`, `best`):**

| Epoch | Step | `select_loss` | `adduct_emb` rel L2 | `ce_kind_emb` rel L2 | `instrument_emb` rel L2 | `min_rel_l2` (16/16) | `model_health.py` | `P3 blind` / `P3 stereo` (`366` cands) |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| `ep1` | 1,000 | `0.26583` | `0.01191` | `0.01041` | `0.02038` | `0.010331` | **`PASS`** | `0.0` / `0.0` |
| `ep2` | 2,000 | `0.26609` | `0.01464` | `0.01353` | `0.02241` | `0.013350` | **`PASS`** | `0.0` / `0.0` |
| **`ep3` (`best`)** | **3,000** | **`0.26577`** | **`0.01500`** | **`0.01501`** | **`0.02410`** | **`0.013655`** | **`PASS`** | **`0.0` / `0.0`** |

### C. 100% Zero-Shot `TIMS Bench (17)` Evaluation (`w25a_stage2` vs `w18b` — [`eval_stage2_report.json`](eval_stage2_report.json))

| Checkpoint / Signal (`TIMS Bench 17`, 100% zero-shot) | `w18b -> Stage-2` (`Δ`, 95% CI, `W/L`) | Full-Stack `w22b` & `0.501` (`a=0.14`, `nr`/`tw`/`nl`) |
|---|---|---|
| `ep1` `50/50` ens (`w18b + s2_ep1`) `u16_hybrid` | `0.5021 -> 0.5063` (**`+0.00417 [+0.0002, +0.0102]` CI > 0, `4W/0L`**) | exact `+0.00000` (`0W/0L`) all 6 modes |
| `ep2` `50/50` ens (`w18b + s2_ep2`) `u16_hybrid` | `0.5021 -> 0.5069` (**`+0.00481 [+0.0004, +0.0118]` CI > 0, `4W/0L`**) | exact `+0.00000` (`0W/0L`) all 6 modes |
| **`ep3` (`best`) `50/50` ens `u16_hybrid` (RECOMMENDED)** | **`0.5021 -> 0.5078` (`+0.00568 [+0.00084, +0.01183]` CI > 0, `5W/0L`)** | **exact `+0.00000` (`0W/0L`) all 6 modes** |
| **`ep3` (`best`) `50/50` ens `u16_entropy`** | **`0.4700 -> 0.5076` (`+0.03763 [+0.00351, +0.09871]` CI > 0, `6W/0L`)** | exact `+0.00000` (`0W/0L`) all 6 modes |
| **`ep3` (`best`) `50/50` ens `u16_cosine`** | **`0.4712 -> 0.5070` (`+0.03576 [+0.00140, +0.09746]` CI > 0, `4W/0L`)** | — |
| `ep3` (`best`) solo `u16_entropy` | `0.4700 -> 0.4781` (**`+0.00811`**, `7W/1L`, `+0.0913` over Stage-1 v2!) | exact `+0.00000` (`0W/0L`) all 6 modes |
| `ep3` (`best`) solo `u16_cosine` | `0.4712 -> 0.4753` (**`+0.00410`**, `6W/1L`) | — |
| `ep3` (`best`) solo `u16_hybrid` | `0.5021 -> 0.4723` (`-0.02981 [-0.1150, +0.0195]`, `4W/1L` — 1 rank 1→2 drop eliminated by `50/50` ens!) | exact `+0.00000` (`0W/0L`) all 6 modes |
| `ep3` (`best`) `a=0.20` (solo or `50/50`) | — | `-0.00980` (`nr`/`nl`) -> **keep `a=0.14`!** |

- **Official Holdout-Only `judge.py cube --tier dev04` Records (substituting Stage-2 strictly on 100% zero-shot `timsbench_plant_standards`, keeping Enveda/Public NP/GNPS frozen at exact `w18b`):**
  - [`judge_w25a_stage2_ep3_ens50_timsbench_w22b.json`](judge_w25a_stage2_ep3_ens50_timsbench_w22b.json): **`KEEP`** (`timsbench`: `noref 0.9118`, `twins 1.0000`, `nolib 0.9412`, exact `+0.0000` `0W/0L`).
  - [`judge_w25a_stage2_ep3_solo_timsbench_w22b.json`](judge_w25a_stage2_ep3_solo_timsbench_w22b.json): **`KEEP`** (`timsbench`: `0.9118 / 1.0000 / 0.9412`, exact `+0.0000` `0W/0L`).
  - [`judge_w25a_stage2_ep3_ens50_timsbench_0501.json`](judge_w25a_stage2_ep3_ens50_timsbench_0501.json): **`KEEP`** (`timsbench`: `0.9118 / 1.0000 / 0.9412`, exact `+0.0000` `0W/0L`).
- **Per-query score spread ratio (`s2_ep3 / w18b` on TIMS Bench `17`):** `hybrid = 1.0538×`, `entropy = 1.0355×`, `cosine = 1.0516×` (Stage-1 v2 on Enveda `168`: `1.0214× / 0.9999× / 1.0117×`) — all well under `1.25×`, and we still apply per-query z-scoring before `50/50` averaging for guaranteed scale invariance.
- **GPU-vs-CPU Parity (`r >= 0.9999` across `200` TIMS Bench rows) & Production Loader Verification (`weights_only=True`):**
  - `ep1`: `r = 0.99999066` (`max_abs_diff = 0.00977`), **`PASS`**
  - `ep2`: `r = 0.99998951` (`max_abs_diff = 0.01034`), **`PASS`**
  - **`ep3` (`best`):** **`r = 0.99998687`** (`max_abs_diff = 0.01169`), **`PASS`** (`16,011,781` params).
  - End-to-end `pipeline/fiora_timstof/prod_scorer.py::apply_fiora_v2_forward_slot` on `fiora_timstof_np_best.pt`: `200/200` finite scores, `max_mean_err = 4.44e-16`, `max_std_err = 1.11e-16` (`stdR == 1.0`, `0%` prior shrinkage), `weight=0.0` bit-exact OFF parity (`off_exact = True`).

### D. Stage-2 Checkpoint Inventory & Production Wiring Recommendation
| Artifact (local `build/` outside git) | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `build/w25a_timstof_np_fwd_finetune/colab_out_stage2/fiora_timstof_np_best.pt` (`== ep3`) | `128,244,679` | `4c80d834f12c729d33ab852a2f36b042ad4aa367db16e6b41e801e76cb35cce0` | **Recommended production checkpoint** (`16/16` health PASS, best `50/50` TIMS Bench `5W/0L` `CI > 0`) |
| `build/w25a_timstof_np_fwd_finetune/colab_out_stage2/fiora_timstof_np_ep1.pt` | `128,243,911` | `d6d483d4e59193a291418e9627bba3d04be6b861dc0574067916e7429ba61930` | Epoch 1 checkpoint (`16/16` health PASS) |
| `build/w25a_timstof_np_fwd_finetune/colab_out_stage2/fiora_timstof_np_ep2.pt` | `128,244,295` | `9802aa4fc439f3b0a32399e6ee95a146a34e8d68263fbbe7ac09e365cd9dc26e` | Epoch 2 checkpoint (`16/16` health PASS) |
| `build/w25a_timstof_np_fwd_finetune/colab_out_stage2/fiora_timstof_np_ep3.pt` | `128,244,679` | `4c80d834f12c729d33ab852a2f36b042ad4aa367db16e6b41e801e76cb35cce0` | Identical to `best` |

- **Recommended Production Wiring (Day-4 `Class 2A/2B` + `Class 3 Mass-VNP`):**
  1. **Implemented (`50/50` physical-mean ensemble `w18b + w25a_stage2_ep3`, `fiora_v2_weight = 0.14`, `fiora_v2_metric = "hybrid"`, `fiora_v2_max_spectra = 16`):** Packed into a single `weights_only=True` bundle `fiora_w18b_w25a_ens50.pt` (see Section 7 below).
  2. **Zero-code fallback:** Single-checkpoint swap of `fiora_v2_checkpoint` to `fiora_timstof_np_best.pt` at `weight = 0.14`.

---

## 7. Phase-3 Zero-`OptionSpec` Single-`.pt` Production Wiring (`fiora_timstof_ensemble_v1`)

### A. Direct Physical `0.5 * s1 + 0.5 * s2` (`raw_mean`) vs Per-Query Z-Score Verification ([`raw_vs_zscore_ens50_check.json`](raw_vs_zscore_ens50_check.json))
Because `s2_ep3 / w18b` per-query score spread ratio is `1.035–1.054×` (`<< 1.25×` per `AGENTS.md`), direct physical `0.5 * s1 + 0.5 * s2` matches or beats per-query z-score averaging on every headline metric while preserving exact `[0, 1]` **pool-size invariance** between the 100-candidate DB shortlist (`comb_v2_fiora + t0_gf05`) and the 25-candidate `mass_vnp` virtual pool (`C1_centered + t0_gf05`):

| Dataset / Metric (`50/50` ensemble vs `w18b`) | Direct Physical `0.5*s1 + 0.5*s2` (`raw_mean`) | Per-Query Z-Score `50/50` | `RAW - Z` |
|---|---|---|---|
| Stage-1 v2 Enveda (`168`) `u16_hybrid` | **`+0.03098 [+0.00912, +0.05443]` (`37W/19L`)** | `+0.03086 [+0.00896, +0.05428]` (`37W/19L`) | `+0.00012` |
| Stage-1 v2 Enveda (`168`) `u16_entropy` | **`+0.02722 [+0.00449, +0.05132]` (`38W/18L`)** | `+0.02454 [+0.00337, +0.04701]` (`38W/18L`) | `+0.00268` |
| Stage-1 v2 Enveda (`168`) `u16_cosine` | `+0.01402 [-0.00872, +0.03781]` (`33W/27L`) | `+0.01419 [-0.00862, +0.03801]` (`33W/27L`) | `-0.00017` |
| Stage-2 Zero-Shot TIMS (`17`) `u16_hybrid` | **`+0.00568 [+0.00084, +0.01183]` (`5W/0L`)** | `+0.00568 [+0.00084, +0.01183]` (`5W/0L`) | `+0.00000` |
| Stage-2 Zero-Shot TIMS (`17`) `u16_entropy` | **`+0.03762 [+0.00351, +0.09871]` (`6W/0L`)** | `+0.03762 [+0.00351, +0.09871]` (`6W/0L`) | `+0.00000` |
| Stage-2 Zero-Shot TIMS (`17`) `u16_cosine` | **`+0.03608 [+0.00140, +0.09803]` (`4W/0L`)** | `+0.03576 [+0.00140, +0.09746]` (`4W/0L`) | `+0.00032` |
| Full-stack `0.501` & `w22b` (`a=0.14`, Enveda & TIMS) | **exact `+0.00000` (`0W/0L`) across all 12 slices** | exact `+0.00000` (`0W/0L`) | `+0.00000` |

### B. Single-`.pt` `weights_only=True` Ensemble Bundle ([`fiora_ens50_bundle_manifest.json`](fiora_ens50_bundle_manifest.json))
- Built by [`pipeline/fiora_timstof/build_fiora_ens50_bundle.py`](../../fiora_timstof/build_fiora_ens50_bundle.py) using only plain Python primitives + lossless `float32` CPU tensors (`format = "fiora_timstof_ensemble_v1"`, `combine = "raw_mean"`, `weights = [0.5, 0.5]`, `torch.equal` verified on every member tensor after `weights_only=True` roundtrip):
  - **Install artifact (for integrator to install read-only into `/home/dean/mass-spec/build/w25a_timstof_np_fwd_finetune/fiora_w18b_w25a_ens50.pt` at merge):**
    - Source worktree path: `/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/fiora_w18b_w25a_ens50.pt`
    - Size: **`128,243,737` bytes** (`122.30 MiB` — `2,826` bytes **smaller** than one single `w18b` checkpoint because only `ema_state_dict` is packed per member!)
    - SHA-256: **`0c3039baa49c340ccd2a314e31f0648c73b57deb40208e06c6a03cccd9b08cae`**
    - Members: `0.5 × w18b_fiora_v2_ema` (`0ac0774d…`) + `0.5 × w25a_stage2_ep3_ema` (`4c80d834…`)

### C. Minimal Runtime Wiring & Opt-In Profiles (Clean `base_0501`, NO `w22b`)
- **Zero lines modified** in `pipeline/config.py` (`996` lines), `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`, and `pipeline/deploy/kaggle_upload.py` (`fiora_v2_bundle_files` automatically ships `fiora_w18b_w25a_ens50.pt`).
- **Modified runtime files (2 only):**
  - `pipeline/fiora_timstof/prod_scorer.py`: added `FioraEnsembleHandle`, `peek_ckpt_max_frags`, `load_fiora_bundle`, and `score_fiora_bundle_queries` (single-checkpoint path stays 100% bit-exact untouched; ensemble shares one `shared_gmap` across members & supports `2× T4` molecule sharding and `mcache["fiora_v2_model"]` reuse).
  - `pipeline/isomer_rank/mass_vnp.py`: `+5/-8` lines routing `mcache["fiora_v2_model"]` and `use_c1` fallback through `load_fiora_bundle` + `score_fiora_bundle_queries`, giving averaged `hybrid`, `entropy`, and `cosine` for both `comb_v2_fiora` and `w27a` `C1_centered + t0_gf05`.
- **Opt-in profiles (exact 1-option diff over clean `base_0501` parents, NO `library_promotion_guard`):**
  1. `pipeline/profiles/w25a_0501_fiora_ens50.json` (1-option diff over `w18_0500_lse_fiora_v2.json`)
  2. `pipeline/profiles/w25a_0508_w27a_fiora_ens50_frnt.json` (1-option diff over `w27a_0501_mvnp_c1_sufmax2_frnt.json` — Day-3 Slot #3 flagship stack!)

### D. Live Pure-RDKit `stage.py` Smoke, Kaggle `Batch` Selftest & Fast Test Suite ([`live_smoke_ens50_summary.json`](live_smoke_ens50_summary.json))
- **Live 2-mol pure-RDKit smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`, 4 runs total, [`run_live_smoke_ens50.py`](run_live_smoke_ens50.py)):**
  - `parity_main` (`214.2s`) vs `parity_branch` on `w27a_0501_mvnp_c1_sufmax2_frnt`: **exact `0.0` (`all_equal: true`, 200/200 rows)** bit-identical single-ckpt parity vs `main`!
  - `cand_ens50_frnt` (`234.2s`) on `w25a_0508_w27a_fiora_ens50_frnt`: `fiora_v2` `active=True`, `n_members=2`, `ensemble_format='fiora_timstof_ensemble_v1'`, `200/200` scored (`23.67s` CPU), `mass_vnp` `n_mol_errors=0`, `reused_models.fiora_v2=True`, `50/50` finite `fiora_entropy`/`fiora_cosine`/`score_p2`, live Rank-1 rescue (`ev-9e90a5499f0f0c88`, MRR `0.75`), non-zero live ensemble delta (`score max_abs_diff = 0.1210`).
  - `kaggle_commit_selftest` (`167.8s`, `KAGGLE_KERNEL_RUN_TYPE=Batch`, 2 lib-gated Enveda twins): **`commit_selftest PASS`** (`triggered=True`, `u2_enabled=True`, `c1_scorer_enabled=True`, `sufmax_enabled=True`, `50/50` finite `fiora_entropy`/`fiora_cosine`, `49/50` `db_fiora_finite_slots`, **`8/8` models reused incl. `fiora_v2=True`**, `n_mol_errors=0`, `output_discarded_unchanged=True`).
- **Tests:** `pipeline/tests/test_w25a_fiora_ens50_prod.py` (`5 passed`), `scripts/run_tests.sh fast` (**`1,429 passed, 0 failed` in `52.63s`**), `summary_registry.py validate` (`OK`).
