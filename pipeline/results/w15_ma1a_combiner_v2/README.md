# Wave 15: Unlocking `MA-1A-Joint-Rxn` Inside `combiner_v2` (0-CU Local Study)

## 1. Hypothesis and Guardrails

Bolt-on `T08` conditional blending (`w_pub = 0.35` outside `combiner_v2`) diluted our four other neural channels plus `raw_ana`, `raw_frag_v2`, and `raw_loss_v2` by 35% on genuinely unseen PubChem-only queries, while an offline `candidate_index_flags.parquet` coverage bug masked the drag on `public_natural_products` and CASMI. All four Wave 14/15 submissions carrying `T08` landed at `0.485–0.487` versus the clean `0.492` co-best (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`: `#59v2` + `#22` ON, `W13-C1 v2` uniform `w = 0.015`, no `T08`, no `T35`).

This 0-CU local CPU study tests unlocking **`MA-1A-Joint-Rxn`** (`w15_ma1a_joint_rxn_ema.pt`, SHA-256 `0a2d11eb8a0c...`) **inside `combiner_v2`** — leaving `raw_ana`, `raw_frag_v2`, `raw_loss_v2`, `prior`, and `formula` 100% frozen and unshrunk, with exact `stdR == 1.0`, `0%` prior shrinkage, and `w >= 0` on all spectral channels — strictly paired against the exact clean `0.492` baseline (incremental delta `vs 0.492`).

- **Zero GPU spend (`0.0 CU`)**, **zero CASMI reads (`casmi_files_read = 0` pre-review)**, **zero `sealed_1_3` reads**, and **zero `candidate_index_flags.parquet` reads outside `boardsim_ac`**.
- **Strict nested 5-fold OOF on `dev04_cube_dev` folds 0–4:** `timsbench_plant_standards` (`N = 17`) is excluded from every training fold (100% zero-shot holdout); `enveda_natural_products`, `public_natural_products`, and `gnps_timstof_stress` are scored strictly out-of-fold (`fold != val_fold`) on both `dev04` and `boardsim_ac dev_2_3`.
- **Parity check:** `apply_combiner_ext` matches `spectral_combiner_v2.apply_combiner` bit-for-bit on shipped `combiner_v2.json` (`max_abs_diff = 0.000e+00`).

## 2. Channel Orthogonality and Learned Weights

Within-molecule shortlist correlations across `dev04_cube_dev` (`334,208` rows, `3,370` molecules):

| Channel | `ranker` | `glacier` | `flare_v1` | `flare_v2` | `ma1a_h2` | `ma1a_h1` | Within-mol std (CV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ranker` | 1.0000 | 0.4724 | 0.7004 | 0.6909 | **0.3704** | 0.3589 | 0.0668 (0.345) |
| `glacier` | 0.4724 | 1.0000 | 0.4700 | 0.4675 | **0.3649** | 0.2468 | 0.1134 (0.546) |
| `flare_v1` | 0.7004 | 0.4700 | 1.0000 | **0.9409** | 0.5216 | 0.2692 | 0.0458 (0.402) |
| `flare_v2` | 0.6909 | 0.4675 | **0.9409** | 1.0000 | **0.5203** | 0.2624 | 0.0391 (0.395) |
| `ma1a_h2` | 0.3704 | 0.3649 | 0.5216 | 0.5203 | 1.0000 | 0.2526 | 0.0773 (**0.320**) |

`MA-1A-Joint-Rxn` (`ma1a_h2`) is the most orthogonal strong channel in the stack (`r = 0.36–0.52` against all shipped channels), whereas `flare_v1` is heavily redundant with `flare_v2` (`r = 0.9409`). When given all 5 channels (`5ch_oof_h0`), the L-BFGS listwise optimizer shrinks `flare_v1` from `18.17%` down to **`1.31%`** (`fold_std = 0.017`).

Full-dev simplex weights (mean ± fold std across 5 OOF folds):
- **Shipped `combiner_v2` (0.492):** `ranker = 0.2016`, `glacier = 0.3741`, `flare_v1 = 0.1817`, `flare_v2 = 0.2426` (+ external `W13-C1 v2` uniform `w = 0.015`, `h1 = 0.25`).
- **`swap_fl1_zerorefit_h0` (zero optimization):** `ranker = 0.2016`, `glacier = 0.3741`, `flare_v2 = 0.2426`, `ma1a = 0.1817`.
- **`swap_fl1_oof_h0` (4-ch swap, `h1_frac = 0.0`):** `ranker = 0.1860 ± 0.0080`, `glacier = 0.3172 ± 0.0050`, `flare_v2 = 0.1202 ± 0.0158`, `ma1a = 0.3767 ± 0.0206`.
- **`swap_fl1_oof_h25` (4-ch swap, `h1_frac = 0.25`):** `ranker = 0.1590 ± 0.0095`, `glacier = 0.3233 ± 0.0052`, `flare_v2 = 0.1495 ± 0.0147`, `ma1a = 0.3682 ± 0.0190`.
- **`5ch_oof_h0` (5-ch, `h1_frac = 0.0`):** `ranker = 0.1852`, `glacier = 0.3168`, `flare_v1 = 0.0131`, `flare_v2 = 0.1097`, `ma1a = 0.3753`.
- **`5ch_oof_h25` (5-ch, `h1_frac = 0.25`):** `ranker = 0.1577`, `glacier = 0.3224`, `flare_v1 = 0.0256`, `flare_v2 = 0.1285`, `ma1a = 0.3658`.
- **`sweep_4ch_w30_h0` (fixed 30% `ma1a`, shipped 3-ch ratio):** `ranker = 0.1724`, `glacier = 0.3201`, `flare_v2 = 0.2075`, `ma1a = 0.3000`.

## 3. Paired `dev04_cube_dev` Results vs Exact Clean `0.492` Baseline

All numbers are incremental paired MRR@25 deltas vs `0492_exact` (`wave_d_s4_t1a_v2_t1c` + `W13-C1 v2` uniform `w = 0.015`, `h1 = 0.25`, no `T08`) with live `t1a_v2` library matching and `t1c` `batch_delta_net` (`10,000`-rep paired bootstrap 95% CIs in [`dev04_combiner_v2_oof.json`](dev04_combiner_v2_oof.json)).

### `noref` (Primary Dev Mode)

| Arm | `enveda_0_4` (168) | `timsbench` (17) | `public_np_0_4` (844) | `np_0_4` (1,029) | `dev_pubchem_only` (501) | `gnps_0_4` (2,341) | `dev_0_4` (3,370) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0492_exact` (abs) | `0.8590` | `0.9118` | `0.6862` | `0.7182` | `0.7058` | `0.6232` | `0.6522` |
| `swap_fl1_zerorefit_h0` (18.2%) | `-0.0019` (+3/-4) | `-0.0294` (+0/-1) | `+0.0010` (+52/-48) | `+0.0000` | **`+0.0206`** `[+0.0109,+0.0312]` | `+0.0084` | `+0.0059` |
| `swap_fl1_oof_h0` (37.7%, H2) | **`+0.0031`** (+5/-4) | `-0.0392` (+0/-2) | `+0.0001` (+75/-67) | `-0.0000` | **`+0.0215`** `[+0.0084,+0.0351]` | `+0.0090` | **`+0.0063`** `[+0.0021,+0.0103]` |
| `swap_fl1_oof_h25` (36.8%, H1=0.25) | `-0.0037` (+4/-6) | `-0.0588` (+0/-2) | `+0.0007` (+75/-72) | `-0.0010` | `+0.0168` `[+0.0033,+0.0310]` | `+0.0079` | `+0.0052` |
| `5ch_oof_h0` (37.5%, H2) | **`+0.0031`** (+5/-4) | `-0.0392` (+0/-2) | `+0.0002` (+72/-66) | `+0.0000` | **`+0.0223`** `[+0.0094,+0.0359]` | `+0.0089` | **`+0.0062`** `[+0.0020,+0.0102]` |
| `5ch_oof_h25` (36.6%, H1=0.25) | `-0.0037` (+3/-6) | `-0.0588` (+0/-2) | `+0.0009` (+74/-69) | `-0.0008` | `+0.0191` `[+0.0056,+0.0336]` | `+0.0087` | `+0.0058` |
| `swap_fl1_oof_h0_permstd` (per-mol lock) | `+0.0001` (+5/-5) | `-0.0392` (+0/-2) | **`+0.0037`** (+80/-60) | **`+0.0024`** | **`+0.0250`** `[+0.0108,+0.0399]` | `+0.0080` | `+0.0063` |
| `sweep_4ch_w30_h0` (30% fixed, fl2 20.8%) | **`+0.0035`** (+5/-3) | `-0.0294` (+0/-1) | **`+0.0034`** (+76/-54) | **`+0.0028`** | **`+0.0224`** `[+0.0096,+0.0357]` | `+0.0084` | **`+0.0067`** `[+0.0029,+0.0105]` |

### `twins` and `nolib` (Core Arms vs `0492_exact`)

| Mode / Arm | `enveda_0_4` | `timsbench` | `public_np_0_4` | `np_0_4` | `dev_pubchem_only` | `gnps_0_4` | `dev_0_4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`twins`** `swap_fl1_zerorefit_h0` | `-0.0009` | `+0.0000` | `+0.0016` | `+0.0011` | `+0.0127` | `+0.0066` | `+0.0049` |
| **`twins`** `swap_fl1_oof_h0` | **`+0.0020`** | **`+0.0000`** | `-0.0003` | `+0.0001` | **`+0.0147`** | `+0.0071` | `+0.0049` |
| **`twins`** `swap_fl1_oof_h25` | `-0.0008` | `-0.0294` | `-0.0005` | `-0.0010` | `+0.0100` | `+0.0058` | `+0.0037` |
| **`twins`** `5ch_oof_h0` | **`+0.0020`** | **`+0.0000`** | `-0.0002` | `+0.0001` | **`+0.0155`** | `+0.0070` | `+0.0049` |
| **`twins`** `sweep_4ch_w30_h0` | **`+0.0023`** | **`+0.0000`** | **`+0.0028`** | **`+0.0027`** | **`+0.0163`** | `+0.0065` | `+0.0054` |
| **`nolib`** `swap_fl1_zerorefit_h0` | `+0.0031` | `-0.0294` | `+0.0010` | `+0.0008` | `+0.0203` | `+0.0090` | `+0.0065` |
| **`nolib`** `swap_fl1_oof_h0` | **`+0.0051`** | `-0.0588` | `-0.0005` | `-0.0006` | **`+0.0220`** | `+0.0107` | `+0.0072` |
| **`nolib`** `swap_fl1_oof_h25` | `-0.0037` | `-0.0588` | `+0.0006` | `-0.0011` | `+0.0174` | `+0.0097` | `+0.0064` |
| **`nolib`** `5ch_oof_h0` | **`+0.0051`** | `-0.0588` | `-0.0001` | `-0.0002` | **`+0.0228`** | `+0.0106` | `+0.0073` |
| **`nolib`** `sweep_4ch_w30_h0` | **`+0.0055`** | `-0.0294` | **`+0.0026`** | **`+0.0025`** | **`+0.0221`** | `+0.0095` | **`+0.0074`** |

Key `dev04` findings:
1. **Pure Head-2 (`h1_frac = 0.0`) decisively beats `h1_frac = 0.25`** across every arm: `+0.0068` to `+0.0088` higher on `enveda_0_4`, less drag on `timsbench`, and `+0.0046` higher on `dev_pubchem_only`. Even when L-BFGS fits free weights on `h2` and `h1` (`swap_fl1_free_h2_h1`: `h2 = 0.343`, `h1 = 0.058`), the small `h1` weight hurts `enveda_0_4` (`-0.0028` noref) and `timsbench` (`-0.0686`).
2. **Direct 4-ch swap (`flare_v1` dropped) matches 5-ch (`flare_v1` kept)** within `0.0001–0.0005` across all modes and slices because L-BFGS shrinks `flare_v1` to `1.3%`.
3. **Keeping `flare_v2 >= 20%` (`sweep_4ch_w30_h0`) or per-molecule `stdR == 1.0` (`swap_fl1_oof_h0_permstd`) recovers `public_np_0_4` and `np_0_4`:** unconstrained OOF (`37.7%` `ma1a`, `12.0%` `flare_v2`) mildly shrunk Enveda neural std (`0.968×`) and heavy-NP spread, whereas `sweep_4ch_w30_h0` is strictly positive on `enveda_0_4` (`+0.0035/+0.0023/+0.0055`), `public_np_0_4` (`+0.0034/+0.0028/+0.0026`), `np_0_4` (`+0.0028/+0.0027/+0.0025`), `dev_pubchem_only` (`+0.0224`), and `dev_0_4` (`+0.0067`), with only 1 TIMS Bench mover (`-0.0294`, `twins +0.0000`).

## 4. Coupled `boardsim_ac` `dev_2_3` Paired Results vs Exact Clean `0.492` Baseline

Evaluated across `20 × 400`-molecule stratified virtual boards (`1,175` primary molecules, `133,477/133,477 = 100.00%` `candidate_index_flags.parquet` coverage inside `boardsim_ac dev_2_3`, `sealed_1_3_read = False`, strict OOF per-molecule neural scores, external `W13-C1` / `T08` OFF, `delta_tier1_harms_2b = 0` for all standard arms; full JSON in [`boardsim_dev23_combiner_v2.json`](boardsim_dev23_combiner_v2.json)).

| Arm | `m6_sub1_calibrated` (95% CI) | `m6_joint` | `default` / `overall` | `C1_twins` | `C2A_coco` | `C2B_unann` | `C3A_1hop` | `C3B_clus` | `H_top1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0492_exact` (abs) | `0.4809` | `0.4893` | `0.4253` | `0.8954` | `0.7579` | `0.3642` | `0.0196` | `0.0139` | `0.3666` |
| `swap_fl1_zerorefit_h0` | **`+0.0031`** `[+0.0001,+0.0070]` | `+0.0028` | `+0.0038` | `+0.0040` | `-0.0041` | **`+0.0198`** | `-0.0006` | `+0.0004` | `0.3713` (+0.0047) |
| **`swap_fl1_oof_h0`** | **`+0.0060`** `[+0.0011,+0.0118]` | **`+0.0059`** | **`+0.0059`** | **`+0.0105`** | **`+0.0031`** | **`+0.0159`** | `-0.0008` | `+0.0007` | `0.3762` (+0.0096) |
| `swap_fl1_oof_h25` | **`+0.0061`** `[+0.0008,+0.0119]` | `+0.0058` | `+0.0070` | `+0.0071` | `+0.0020` | `+0.0256` | `-0.0002` | `+0.0006` | `0.3755` (+0.0089) |
| **`5ch_oof_h0`** | **`+0.0064`** `[+0.0015,+0.0122]` | **`+0.0063`** | **`+0.0064`** | **`+0.0105`** | **`+0.0050`** | **`+0.0164`** | `-0.0008` | `+0.0007` | **`0.3771`** (+0.0105) |
| `5ch_oof_h25` | **`+0.0063`** `[+0.0011,+0.0120]` | `+0.0059` | `+0.0072` | `+0.0071` | `+0.0032` | `+0.0251` | `-0.0002` | `+0.0006` | `0.3762` (+0.0096) |
| `swap_fl1_oof_h0_permstd` | **`+0.0059`** `[+0.0008,+0.0115]` | `+0.0058` | `+0.0057` | `+0.0104` | `+0.0034` | `+0.0140` | `-0.0002` | `+0.0005` | `0.3749` (+0.0083) |
| `sweep_4ch_w25_h0` (25% cap, `flare_v1` masked) | **`+0.0049`** `[+0.0010,+0.0093]` | `+0.0046` | `+0.0052` | `+0.0071` | `-0.0004` | `+0.0184` | `+0.0005` | `+0.0005` | `0.3735` (+0.0069) |
| **`sweep_4ch_w30_h0` (LOCKED 30% cap, `flare_v1` masked)** | **`+0.0047`** `[+0.0006,+0.0092]` | **`+0.0045`** | **`+0.0049`** | **`+0.0071`** | **`+0.0021`** | **`+0.0152`** | **`-0.0002`** | **`+0.0004`** | `0.3736` (+0.0070) |

Full `w25` and `w30` `boardsim_ac dev_2_3` receipts live in [`boardsim_dev23_w25_w30.json`](boardsim_dev23_w25_w30.json) (`100.00%` flag coverage, `drops_flare_v1_masked_in_eval = True` with `flare_v1` wiped to `NaN` across knowns & novels and `_prob_cache` cleared, `delta_tier1_harms_2b = 0`). Every single arm clears `0` at 95% confidence on `m6_sub1_calibrated`, delivering **~2.0–2.6× the `boardsim_ac` gain** of bolting `MA-1A` outside `combiner_v2` with `T08` (`+0.0047/+0.0060` vs `+0.0023`), while `sweep_4ch_w30_h0` lifts **all three in-DB strata (`Class1_twins +0.0071`, `Class2A_coconut +0.0021`, `Class2B_unannot +0.0152`)** simultaneously and keeps `Class3A/3B` completely intact (`-0.0002 / +0.0004`) via the `flare_v1 -> flare_v2` Track 2 specialist fallback.

## 5. `S0-2` Exposure-Bias Audit Inside `combiner_v2`

Full JSON in [`exposure_and_runtime_audit.json`](exposure_and_runtime_audit.json) (exact `S_sel` scaffold-clustered DiD vs `flare_v2`, `answers_in_pack = 0`):

| Combined Neural Signal | `train_mol` (ALL) DiD | `e180_only` DiD | `real_non_e180` DiD | `hard_neg` DiD |
|---|---:|---:|---:|---:|
| `sp_shipped_cv2` | `-0.131 [-0.151,-0.112]` | `-0.158` | `-0.025` | `+0.025` |
| `sp_0492_exact` (`w = 0.015`) | `-0.123 [-0.143,-0.105]` | `-0.153` | `-0.017` | `+0.024` |
| `sp_swap_fl1_zerorefit_h0` (`w = 18.2%`) | **`+0.035 [+0.012,+0.059]`** | `-0.144` | `+0.135` | `+0.013` |
| `sp_sweep_4ch_w25_h0` (`w = 25.0%`) | `+0.106 [+0.077,+0.138]` | `-0.123` | `+0.196` | `+0.007` |
| **`sp_sweep_4ch_w30_h0` (`w = 30.0%`, LOCKED)** | **`+0.155 [+0.122,+0.192]`** | `-0.107` | **`+0.238`** | `+0.004` |
| `sp_swap_fl1_oof_h0` (`w = 37.7%`) | `+0.210 [+0.171,+0.253]` | `-0.107` | **`+0.302`** | `+0.007` |
| `sp_swap_fl1_oof_h25` (`w = 36.8%`) | `+0.207 [+0.173,+0.242]` | `-0.096` | `+0.336` | `+0.038` |
| `ma1a_h2` (standalone) | `+0.606 [+0.549,+0.663]` | `+0.020` | `+0.647` | `+0.013` |

Downstream impact of exposure bias on `dev_pubchem_only`, `np_0_4`, and `timsbench`:
- **`dev_pubchem_only` (`N = 501`):** Exposure bias **does NOT hurt**. Under `swap_fl1_zerorefit_h0` (`w = 18.2%`, combined DiD `+0.035 z`), `dev_pubchem_only` gains `+0.0206` (`+59/-10`) overall, `+0.0255` on `0`-exposed-rival queries, and `+0.0205` on `>= 1` same-formula exposed-rival queries. Under `swap_fl1_oof_h0` (`w = 37.7%`), it still gains `+0.0215` (`+64/-24`), though losses rise from `10` to `24` (`22/25` nolib losses involve a `train_mol` decoy gaining ground; only `1/25` involves `e180_only`).
- **`np_0_4` (`N = 1,029`) & `timsbench` (`N = 17`):** Exposure bias from **`real_non_e180_train` (`+0.302 z`)** (NOT `e180_only`, which is `-0.107 z` and caused `0/77` `np_0_4` losses) IS the exact mechanism behind the `timsbench` drop and the flat `np_0_4` at `w = 37.7%`. Both TIMS Bench movers (`ev-054ce0e8ddfa13d8` and `ev-3f8ed88d00fd60bd`) were overtaken by a `real_non_e180` `is_train_mol = True` decoy; on `np_0_4` (`nolib`), `75/77` losses had a `train_mol` decoy gain relative to the unseen answer.

## 6. Kaggle `2× Tesla T4` Runtime and Disk Savings (Dropping `flare_v1`)

From live Kaggle `2× Tesla T4` logs (`mass-spec-pipeline-submit-reach-v4-full.log` and `w15_ma1a_sub2_0492`):
- **Ranker dataset disk saved:** **`381.3 MB`** (`flare_v1_last.pt` = `399,870,361 B`, `99.94M` params); replacing both `flare_v1` and `w13c1_v2` (`90.6 MB`) with `ma1a_joint_rxn_ema.pt` (`107.5 MB`) reduces total ranker dataset size by **`-365.2 MB`** net.
- **Startup saved:** `~6.9 s` (`4.0 s` `/tmp` copy + `2.91 s` `2× T4` model load).
- **GPU forward time saved:** `~2.13 s / 1,000` unique SMILES on `2× T4` -> **`~85 s` (~1.4 min)** on a 400-molecule test set or **`~255 s` (~4.3 min)** on a 1,200-molecule hidden test, plus eliminating `flare_v1` scoring on all Track 2 `deep_reach` Stage-2 virtual candidates (`~23/mol`). `flare_v2_ema.pt` stays for both `combiner_v2` and `deep_reach_stage1_mode = flare_v2`.

## 7. User-Approved Promotion (`sweep_4ch_w30_h0`) & Production Wiring

Following user approval to waive the single-molecule `timsbench` drop (`-0.0294`, `twins +0.0000`, driven by one `real_non_e180` training-exposed decoy) and promote the capped 4-channel swap **`sweep_4ch_w30_h0`**, the following opt-in (default-OFF) production artifacts are wired and verified:

1. **Locked combiner config:** [`combiner_v2_ma1a_w30.json`](combiner_v2_ma1a_w30.json) (SHA-256 `db57cd967045ecb60959840590ee205d4a69796d10b26847e823452aaec7481b`): 4 channels `["ranker", "glacier", "flare_v2", "subformula_ranker"]` (`flare_v1` dropped), simplex weights `0.172413 / 0.320051 / 0.207536 / 0.300000`, shipped full-population `iceberg_backfill_scale = 1.20026366`, exact fit-set `stdR == 1.0`, `0%` prior shrinkage, `aprior_weight = 0.0`.
2. **Production code (100% default-OFF invariant):**
   - `pipeline/isomer_rank/spectral_combiner_v2.py`: adds `"subformula_ranker"` to `ALLOWED_CHANNELS`.
   - `pipeline/subformula_ranker/scorer.py`: adds `score_stage_subformula_ranker_channel(...)` returning raw shortlist Head-2 (`h2`) logits (`routed_to_combiner_v2 = True`, fail-closed against `extra_ckpt_paths`).
   - `pipeline/isomer_rank/fusion.py` & `stage.py`: routes `subformula_ranker` inside `combiner_v2` before `apply_combiner_v2_and_aprior`, skips external `apply_stage_subformula_ranker`, and fails closed on missing `subformula_ranker_file`, accidental double-blending (`weight > 0` or `T08`), non-zero `subformula_ranker_h1_frac`, or `w13c1_extra_checkpoints`.
   - `pipeline/isomer_rank/virtual_np_stage.py`: keeps bit-exact legacy path for shipped 4-ch `combiner_v2`, and applies correlation-aware missing-channel renormalization (`scv2` math) on Track 2 virtual candidates when `flare_v1` is dropped and `subformula_ranker` is absent on virtuals.
   - `pipeline/isomer_rank/local_isomer_reranker.py`, `deep_reach_stage.py`, `specialist_multicond.py`: strictly gated `flare_v1 -> flare_v2` and `max_known_flare_v1 -> max_known_flare_v2` fallback when `flare_v1` is absent/all-NaN across a Track 2 pool (100% bit-exact whenever `flare_v1` is present; prevents monotone-positive Track 2 specialist collapse when `flare_v1` is dropped).
3. **Opt-in profile:** `pipeline/profiles/w15_ma1a_cv2_0492.json` — differs from exact clean `0.492` (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`) in only 8 keys (drops `flare_checkpoint` & `flare_adduct_weights`, enables `combiner_v2_ma1a_w30.json` + `w15_ma1a_joint_rxn_ema.pt` with `h1_frac = 0.0`, `weight = 0.0`, `T07 pcf+ima = True`, keeps `#59v2` + `#22` ON, NO `T08`, NO `T35`). Dry-run `kaggle_upload.py prepare` confirms `flare_v1_last.pt` omitted (`-382 MB`, `nothing uploaded`).
4. **Tests & 5-mol live Kaggle-parity smoke:** `pipeline/tests/test_w15_ma1a_combiner_v2_wire.py` verifies live-vs-offline `< 1e-5` parity, default-OFF invariance, fail-closed guards, Track 2 virtual combiner parity (`< 1e-12`), Track 2 specialist `flare_v1 -> flare_v2` fallback, and Kaggle profile parity; `scripts/run_tests.sh fast` passed `1,621/1,621`; live 5-mol unmocked smoke receipt is recorded in [`smoke_5mol_cv2_0492.json`](smoke_5mol_cv2_0492.json) (`5/5` ranked, `0` fallbacks, `4` Track 2 admissions, `0` warnings).
5. **Independent review & merge:** Cleared fresh read-only review [`rev_precasmi_pass.json`](rev_precasmi_pass.json) (`VERDICT: PASS` at `3cfdd6f0`, `60 passed, 0 failed`). Per explicit user direction on 7 December 2026, the external CASMI run was dropped (`casmi_files_read = 0`) and `w15_ma1a_cv2_0492` is promoted (`KEEP`) and merged onto `main`.
