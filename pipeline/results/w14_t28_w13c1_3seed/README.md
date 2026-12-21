# Wave 14-4 T28: Multi-Seed `W13-C1` Deep Ensemble (`#75` + `E10-Step3`) — **`INCONCLUSIVE`**

- **Branch:** `exp-w14-t28-w13c1-3seed` (synced with `origin/main` `0dfac7d0`)
- **Track:** `track3`
- **Verdict:** **`INCONCLUSIVE`** (archived with **ZERO production code merged to `main`**, **ZERO CASMI reads**, single locked `sealed_1_3` read executed once after `rev-t28-presealed-v2 PASS`; full `ensemble_scorer.py` + `14` unit tests [`+ 7` repo-invariant tests = `21` total] remain preserved in branch history at commit `5a27d642`; note that the 4 evaluation/scoring scripts under `pipeline/results/w14_t28_w13c1_3seed/` import `pipeline.subformula_ranker.ensemble_scorer` from that commit `5a27d642` on `origin/exp-w14-t28-w13c1-3seed`).
- **Evaluated Candidate:** **`ens2_AB_last`** (`seedA` shipped `w13c1_subformula_v2_last.pt` + `seedB` ep 28 `w13c1_v2_seedB/last.pt`), per-query shortlist z-score calibrated (`spread_ratio_h2 = 1.003228x`, `spread_ratio_h1 = 1.011536x`), blended under `T33`'s locked conditional setting (`mode="mol_top1_pubchem"`, `w_base=0.020`, `w_pub=0.35`, `h1_frac=0.25`; note `T08`'s original standalone setting was `0.015/0.25`), `stdR == 1.0`, `max_abs_std_ratio_err = 4.44e-16`, `0%` prior shrinkage.

### Why Verdict Is `INCONCLUSIVE` (Not Shipped)
1. **Strict `AGENTS.md` neural non-regression check on Enveda natural products:** In `dev04_cube` (`noref` and `nolib`), `ens2_AB_last` vs shipped 1-seed `seedA_t07_t08` had an exact unrounded Enveda natural products change of **`-0.0000325`** (`ev-083fcd23cc8c93a5` dropped from place `22 -> 25`, `0` better / `1` worse in `nolib` and `noref`; `0/0` in `twins` and `0/0` on `timsbench`), which violates `AGENTS.md`'s rule against shipping a neural-model change that lowers Enveda natural products.
2. **All incremental CIs vs shipped 1-seed `seedA_t07_t08` cross zero:**
   - `sealed_1_3`: `default +0.000118 [-0.000413, +0.000725]`, `m6_sub1_calibrated +0.000081`, `Class2B_unannot +0.000624 [-0.001875, +0.003340]`.
   - `dev_2_3`: `overall +0.000160 [-0.000031, +0.000463]`, `m6_sub1_calibrated +0.000100`, `Class2B_unannot +0.000970 [-0.000125, +0.002231]`.
   - `dev04_cube`: `np_0_4 +0.0006 [-0.0005, +0.0020]`, `dev_pubchem_only +0.0004 [-0.0025, +0.0033]`, `dev_0_4 +0.0001 [-0.0008, +0.0010]` (per-molecule audit in [enveda_per_mol_diff_ens2_vs_seedA.json](enveda_per_mol_diff_ens2_vs_seedA.json); no `judge.py --out-json` `KEEP` record).
3. **Runtime / bundle cost & incomplete 3rd seed:** Adding `90.6 MB` of weights and `2×` `W13-C1` forward-pass cost is not justified by sub-`0.0001` `m6_sub1_calibrated` point estimates whose CIs cross zero; `seedC` halted at epoch `21/28` (`step 5,417`) due to sustained Colab L4 `503 Service Unavailable` outages. Default-OFF multi-seed checkpoint wiring remains available on `T34` for Wave 15 if stronger diverse checkpoints are trained.

## 1. Training Summary & Colab CU Spend (`model_health_and_checkpoints_receipt.json`)

Both new seeds trained under the exact locked `W13-C1` v2 recipe (`28` epochs, `epoch_size=131,072`, effective `B=512` via `64×8` + `memory_bank=256` + `grad_checkpointing`, `20%` sim subformula dropout, `L_same_formula K=4`, legacy `PG-01 real_mix` templates, `strip_stereo=False`, `use_instrument_token=False`, `attention_mask_mode="key"`, `15,330` banned IK14s excluded with `casmi_files_read=0`):

1. **`w13c1_v2_seedB` (`seed=102`, `-s w14-t28-seedB`) — COMPLETED 28/28 epochs (`step=7,522`, `stopped_early=False`):**
   - `7` Colab L4 segments (`24,619.1 s` = `6.8386 hr` total VM wall-time including chunked upload/download -> **`18.669 CU`** own L4 at `2.73 CU/hr`).
   - Epoch 28 held-out same-formula validation (EMA, `n=512`): `val_sf_top1=0.7949`, `val_sf_mrr=0.8757`, `val_fp_softT=0.3119` (beats `seedA` `0.3091`), `val_fp_binT35=0.4466` (beats `seedA` `0.4457`).
   - `pipeline/model_health.py`: **`PASS`** on both [seedB_ep28_last.record.json](seedB_ep28_last.record.json) and [seedB_ep28_best.record.json](seedB_ep28_best.record.json).
2. **`w13c1_v2_seedC` (`seed=103`, `-s w14-t28-seedC`) — PARTIAL 21/28 epochs (`step=5,417`, ending 60 steps after ep 20 across 5 completed L4 segments; Colab L4 `503` fallback):**
   - `6` L4 allocations (`5` completed training segments + `1` hung kernel setup, `18,913.3 s` = `5.2537 hr` -> `14.343 CU` own L4) plus `1` A100 probe (`737.6 s` -> `2.459 CU` wall / `1.15 CU` billed delta; aborted cleanly at step 100 by the live timing guard at `2.0119 s/step -> 20.098 CU > 10.0 CU`, saving ~19 CU). Total own CU: **`16.801 CU`**.
   - Epoch 21 held-out same-formula validation (EMA, `n=512`): `val_sf_top1=0.8086`, `val_sf_mrr=0.8841`, `val_fp_softT=0.3043`, `val_fp_binT35=0.4416`.
   - `pipeline/model_health.py`: **`PASS`** on both [seedC_ep21_last.record.json](seedC_ep21_last.record.json) and [seedC_ep21_best.record.json](seedC_ep21_best.record.json).
   - Across the full run, `colab_cu_ledger.jsonl` logged `17` total `0.0 CU` failed Colab allocation attempts (`503 Service Unavailable`); after `3` consecutive failed L4 attempts spaced ~7 min apart in the final fallback window (`0.0 CU` spent), stopped retrying per coordinator fallback policy (`#330`) and locked **`ens2_AB_last`**.

### Checkpoint & Artifact Manifest (outside git, in worktree `build/w14_t28_w13c1_3seed/`)

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `w13c1_v2_seedB/last.pt` (**locked `seedB`**) | `90,617,023` | `e1039fb2d26751b76ad8e09db64718bd6a04afb307399e45326ccc3f2b101512` |
| `w13c1_v2_seedB/best_ema.pt` | `90,618,455` | `17d7d1367152a37ce1e5d674139d76effe579fbbc3cfe3ead79ef0132fdb7e07` |
| `w13c1_v2_seedC/last.pt` (ep 21) | `90,617,023` | `f62343d2882ce52e593250cc378303479c7539c330c5c75b05b0c1ba71cac558` |
| `w13c1_v2_seedC/best_ema.pt` (ep 21) | `90,618,455` | `0fb9d28020c6563696924f07231f33380afa65d3d2c9ed6c9f6a0792b180781f` |
| `w13c1_v2_seedB_last_dev04_t07.parquet` | `20,550,697` | `bc8734215df72d5b503be2eb8cd6091de4f66b46717798db86234200c08eb84a` |
| `w13c1_v2_seedB_best_ema_dev04_t07.parquet` | `20,550,056` | `e5d4a7da2c80dafdfe18146822c4d083ab5c8f7d9f9aff7a1af55e29022dc02a` |
| `w13c1_v2_seedC_ep21_last_dev04_t07.parquet` | `20,549,176` | `6937dcd7bae3946b824658c1bcd5130981d3e59f523727258ec772642f7b1f5d` |
| `w13c1_v2_seedC_ep21_best_ema_dev04_t07.parquet` | `20,554,056` | `87e831f3e92936ec2be1c83256e49ee7ecf9664278cb02486f1c25bb0e83d1af` |
| `simulable_mask.npy` | `1,705,376` | `7340fd4320e5fee05935868d3afaa1b5b92f179bf4e0a293ce1787fb9ba3604f` |

## 2. `dev04_cube` & `boardsim_ac --split dev_2_3` Results (`0` CASMI / `0` `sealed_1_3` reads)

Records: [eval_3seed_ep17_dev04_dev23.json](eval_3seed_ep17_dev04_dev23.json) (contains `seedA_t07`, `ens2_AB_last`, `ens2_AB_ema` with `m6_sub1_calibrated` and paired `dev04_cube` vs `seedA_t07`), [eval_3seed_ep21_dev04_dev23.json](eval_3seed_ep21_dev04_dev23.json) (contains `seedC_ep21_last`, `ens3_ABC_ep21_last`, `ens3_ABC_ep21_ema`), and [preview_2seed_dev04_dev23.json](preview_2seed_dev04_dev23.json) (single-seed `seedB` arms).

All runs use `T07` bugfixed scoring (`use_per_candidate_formula=True`, `infer_missing_adduct=True`), strict `is_dev04` (`fold in 0..4`, `0` `external_check`), exact `cube_hooks.shortlist_mask(len(cand), ctx)` shortlist masking, per-query shortlist z-score calibration before averaging, and `T33`'s locked conditional setting (`mol_top1_pubchem`, `w_base=0.020`, `w_pub=0.35`, `h1_frac=0.25`, `max_abs_std_ratio_err = 4.4e-16`).

### Standalone `H12` (`0.75 * z_h2 + 0.25 * z_h1_bce`) MRR@25

| Arm | Spread (`h2` / `h1`) | `enveda_0_4` (`Top-1`) | `timsbench` | `np_0_4` | `gnps_0_4` | `all_dev04` |
|---|---:|---:|---:|---:|---:|---:|
| `seedA_t07` (1-seed, ep 26) | `1.000x / 1.000x` | `0.46619` (`0.3012`) | `0.31329` | `0.37588` | `0.41211` | `0.40480` |
| `seedB_last` (1-seed, ep 28) | `1.000x / 1.000x` | `0.45318` (`0.3012`) | `0.36493` | `0.37479` | `0.41358` | `0.40505` |
| **`ens2_AB_last` (2-seed, LOCKED)** | **`1.003x / 1.012x`** | `0.46155` (`0.3012`) | **`0.35198`** | **`0.37960`** | **`0.42008`** | **`0.41109` (`+0.0063`)** |
| `ens2_AB_ema` (2-seed) | `1.016x / 1.021x` | **`0.47245` (`0.3193`)** | `0.34721` | `0.37673` | `0.41800` | `0.40951` |
| `ens3_ABC_ep21_last` (partial `seedC`) | `1.139x / 1.025x` | `0.45760` (`0.2952`) | `0.34872` | `0.37360` | `0.41418` | `0.40529` |
| `ens3_ABC_ep21_ema` (partial `seedC`) | `1.294x / 1.061x` | `0.45928` (`0.2892`) | `0.34272` | `0.37827` | `0.41857` | `0.40954` |

### Stacked `dev04_cube` & `boardsim_ac --split dev_2_3` (`T08` `w_base=0.020, w_pub=0.35`)

| Arm | `dev04` `noref` vs `seedA_t07` (`env / tb / np / pub / dev04`) | `#75` `ev-70f7877841ae4d90` `w=0.020` | `dev_2_3` vs `seedA_t07` (`overall` `[95% CI]`) | `dev_2_3` vs `seedA_t07` (`def / m6 / m6_sub1`) | `dev_2_3` `Class2B` vs `seedA_t07` `[95% CI]` |
|---|---|---|---|---|---|
| `seedA_t07` (baseline) | `vs w=0: +0.0030 / +0.0000 / +0.0011 / +0.0168 / +0.0025` | **PASS** (0/3 reg) | `vs w=0: +0.00234` | `vs w=0: +0.00234 / +0.00207 / +0.00211` | `vs w=0: +0.00456` |
| **`ens2_AB_last` (2-seed)** | **`-0.0000325` (`ev-083fcd23cc8c93a5` `22->25`) / `+0.0000` / `+0.0006` / `+0.0004` / `+0.0001`** (`twins`: `env +0.0000, tb +0.0000`) | **PASS** (0/3 reg) | **`+0.00016` `[-0.000031, +0.000463]`** | **`+0.00016 / +0.00008 / +0.00010`** | **`+0.00097` `[-0.000125, +0.002231]`** |
| `ens2_AB_ema` | `+0.0000 / +0.0000 / +0.0001 / +0.0003 / -0.0001` | **PASS** (0/3 reg) | `+0.00006` `[-0.000188, +0.000419]` | `+0.00006 / +0.00002 / +0.00003` | `+0.00048` `[-0.000754, +0.001894]` |
| `ens3_ABC_ep21_last` | `+0.0000 / -0.0098 / +0.0000 / +0.0011 / +0.0006` | FAIL (`noref`/`nolib`) | `+0.00007` `[-0.000246, +0.000405]` | `+0.00007 / +0.00002 / +0.00004` | `+0.00070` `[-0.000811, +0.002103]` |
| `ens3_ABC_ep21_ema` | `+0.0000 / -0.0098 / -0.0001 / +0.0012 / +0.0004` | FAIL (`noref`/`nolib`) | `+0.00038` `[-0.000280, +0.000839]` | `+0.00038 / +0.00019 / +0.00023` | `+0.00238` `[-0.000821, +0.004846]` |

**Pre-sealed selection note & post-audit finding:** Before `sealed_1_3`, `ens2_AB_last` was selected over `ens2_AB_ema` and partial-epoch `ens3_ABC_ep21_*` because it passed the `#75` kill check on `ev-70f7877841ae4d90` at `w=0.020`, lifted standalone `all_dev04` by `+0.0063`, lifted stacked `np_0_4` by `+0.0006`, and lifted `boardsim_ac dev_2_3` `Class2B` by `+0.00097` (`m6_sub1_calibrated +0.00010`, `overall +0.00016`) over 1-seed `seedA_t07`. However, full unrounded per-molecule audit ([enveda_per_mol_diff_ens2_vs_seedA.json](enveda_per_mol_diff_ens2_vs_seedA.json)) confirmed a `-0.0000325` Enveda natural products drop (`ev-083fcd23cc8c93a5` place `22 -> 25`, `0` better / `1` worse in `nolib` and `noref`; `0/0` in `twins` and `timsbench`), and all incremental CIs vs `seedA_t07_t08` crossed zero, leading to the final **`INCONCLUSIVE`** ruling.

## 3. Single Locked `boardsim_ac --split sealed_1_3` Confirmation Read ([boardsim_sealed_1_3_locked.json](boardsim_sealed_1_3_locked.json))

Executed **once** after fresh read-only `rev-t28-presealed-v2 PASS` via `run_sealed_1_3_locked.py --sealed-confirm-locked` (`20 × 400` virtual boards, `526` sealed molecules, `max_abs_std_ratio_err = 4.44e-16`, `casmi_files_read = 0`):

| Comparison | `default` (`overall`) `[95% CI]` | `m6_joint` | `m6_sub1_calibrated` | `Class1_twins` `[95% CI]` | `Class2A_coconut` `[95% CI]` | `Class2B_unannot` `[95% CI]` | `Class3A_1hop` `[95% CI]` | `Class3B_cluster` `[95% CI]` |
|---|---|---|---|---|---|---|---|---|
| **`ens2_AB_last` vs `seedA_t07_t08`** | **`+0.000118`** `[-0.000413, +0.000725]` | **`+0.000069`** | **`+0.000081`** | `+0.000000` `[0.0, 0.0]` | `-0.000142` `[-0.000450, 0.0]` | **`+0.000624`** `[-0.001875, +0.003340]` | `+0.000107` `[0.0, +0.000305]` | `+0.000000` `[0.0, 0.0]` |
| **`ens2_AB_last` vs `base_no_w13c1` (`w=0`)** | **`+0.005449`** `[+0.001799, +0.009356]` | **`+0.003305`** | **`+0.003698`** | `+0.000028` `[0.0, +0.000087]` | `+0.003191` `[-0.000275, +0.009773]` | **`+0.023710`** `[+0.007078, +0.042582]` | `+0.000187` `[-0.000492, +0.001149]` | `-0.000293` `[-0.000843, 0.0]` |
| `seedA_t07_t08` vs `base_no_w13c1` (`w=0`) | `+0.005331` `[+0.001680, +0.009361]` | `+0.003235` | `+0.003617` | `+0.000028` `[0.0, +0.000087]` | `+0.003333` `[0.0, +0.009858]` | `+0.023086` `[+0.006254, +0.041918]` | `+0.000080` `[-0.000677, +0.001101]` | `-0.000293` `[-0.000843, 0.0]` |

All incremental point estimates vs `seedA_t07_t08` on `sealed_1_3` were positive (`default +0.000118`, `m6_joint +0.000069`, `m6_sub1_calibrated +0.000081`, `Class2B_unannot +0.000624`), but every incremental 95% CI crossed zero and `dev04` Enveda natural products had `-0.0000325` (`ev-083fcd23cc8c93a5` place `22 -> 25`, `0` better / `1` worse in `nolib` & `noref`), so `T28` is archived as **`INCONCLUSIVE`** and `seedB_last.pt` is NOT installed into `main/build/`.

## 4. Archived Checkpoint Reference (Not Installed to `main/build/`)

Checkpoints remain in the worktree's `build/w14_t28_w13c1_3seed/` (not installed into `/home/dean/mass-spec/build/`):

| Artifact | Worktree Path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `w13c1_v2_seedB_last.pt` | `w13c1_v2_seedB/last.pt` | `90,617,023` | `e1039fb2d26751b76ad8e09db64718bd6a04afb307399e45326ccc3f2b101512` |
| `w13c1_v2_seedB_last.record.json` | `w13c1_v2_seedB/last.record.json` | `2,147` | `e1706c215dde9550295fb27458b63def3c7fa541ac2dfac6dfe41b154bbe4dda` |
| `w13c1_v2_seedB_last_dev04_t07.parquet` | `w13c1_v2_seedB_last_dev04_t07.parquet` | `20,550,697` | `bc8734215df72d5b503be2eb8cd6091de4f66b46717798db86234200c08eb84a` |

