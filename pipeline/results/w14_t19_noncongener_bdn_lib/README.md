# Wave 14 Task Card T19 (`E09`): Non-Congener (`Tanimoto < 0.60`) Promiscuity Margin & Within-Batch `batch_delta_net` Library Corroboration

- **Branch:** `exp-w14-t19-noncongener-bdn-lib`
- **Track:** `track1`
- **Verdict:** **`DROP`** (0 CU local CPU only, **`0` CASMI reads**, `0` `final_slice_t1.txt` reads, `0` cross-fold/train-dev transductive links)
- **Code & Tests:** [`pipeline/isomer_rank/batch_delta_net.py`](../../isomer_rank/batch_delta_net.py) (opt-in helpers, default OFF bit-exact `0.0` diff), [`pipeline/tests/test_w14_t19_noncongener_bdn_lib.py`](../../tests/test_w14_t19_noncongener_bdn_lib.py) (`5/5` passed)
- **Artifacts:** [`run_t19_dev04.py`](run_t19_dev04.py), [`dev04_t19_results.json`](dev04_t19_results.json), [`run_t19_boardsim.py`](run_t19_boardsim.py), [`boardsim_t19_dev_2_3.json`](boardsim_t19_dev_2_3.json), [`boardsim_t19_sealed_1_3.json`](boardsim_t19_sealed_1_3.json), [`summary.json`](summary.json)

---

## Executive Summary

We implemented opt-in non-congener library promiscuity margin (`lib_gap_noncongener`, strictly ignoring congener runner-ups with Morgan radius-2 2048-bit `Tanimoto >= 0.60`, never touching `lib_sim >= 0.85`, zero candidate score/prior input) and strictly within-batch `batch_delta_net` library corroboration (`bdn_lib_corrob`, within-batch `modcos >= 0.50` and neighbor top-1 `Tanimoto >= 0.55`) in [`batch_delta_net.py`](../../isomer_rank/batch_delta_net.py). Default behavior remains 100% bit-exact (`0.0` diff).

1. **Strict 5-fold nested OOF on `dev04` (`wave_d_s4_t1a_v2_t1c`) fails twins safety:** `nested_oof_all` (`4/5` folds `tau=0.02`, `1/5` fold `tau=0.10`) lifts `np_0_4 noref` by `+0.001798 [+0.000405, +0.003806]` (`np_cho +0.002162 [+0.000418, +0.005044]`, `enveda_0_4 +0.004762 [+0.000000, +0.014286]`, `timsbench +0.000000`), but regresses `twins`: `np_0_4 -0.000858 [-0.002268, +0.000162]` and **`enveda_0_4 -0.002976 [-0.008929, +0.000000]`** (breaching `enveda_0_4 >= 0.0000`). Soft Rank-2 demotion (`nested_oof_soft_rank2`) collapses to `+0.000000` on `noref` while still losing `-0.002976` on `enveda_0_4 twins`, because forcibly placing an unpromoted candidate at Rank 1 overrides `tot` even when the neural+prior stack already agreed with the demoted true twin.
2. **Best fixed cell passing all `dev04` and `boardsim_ac --split dev_2_3` gates (`unpromote__tau0.03__no_corrob`) fails on locked `sealed_1_3`:**
   - `dev04` (`wave_d_s4_t1a_v2_t1c`): `noref` `np_0_4 +0.001393 [+0.000470, +0.002527]` (`+9/-0`), `np_cho +0.001581 [+0.000488, +0.002999]` (`+8/-0`), `enveda_0_4 +0.001786 [+0.000000, +0.005357]` (`+1/-0`), `timsbench +0.000000`; `twins` `np_0_4 +0.000194 [-0.001004, +0.001571]` (`+3/-2`), `enveda_0_4 +0.000000`, `timsbench +0.000000`; `nolib +0.000000` exact.
   - `boardsim_ac --split dev_2_3` (`20 × 400`, `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, `470` clusters, `board0_parity == 0.0`): overall **`+0.000410 [+0.000008, +0.001194]`** (`Class1_twins +0.000104`, `Class2A_coconut +0.001272`, `Class2B_unannot +0.000545`, `Class3A/3B +0.000000`, `Δfpk = 0`).
   - **Single locked `boardsim_ac --split sealed_1_3` confirmation (`420` clusters):** overall **`+0.000024 [-0.000300, +0.000369]`** (`Class1_twins -0.000506 [-0.001581, +0.000000]`, `Class2A_coconut +0.000568 [+0.000000, +0.001787]`, `Class2B_unannot +0.000000`, `Class3A/3B +0.000000`, `Δfpk = 0`). The 95% CI straddles zero cleanly and Class 1 loss cancels Class 2A gain.
3. **`bdn_lib_corrob` shrinks net gain without saving Class 1 twins:** On `dev_2_3` at `tau=0.03`, enabling within-batch `bdn_lib_corrob` (`bdn_any` / `bdn_anchor`) protected `28–38` demoted marginal promotions (`145 -> 107/117` demoted board-mols), cutting `dev_2_3` overall gain from `+0.000410 [+0.000008, +0.001194]` to `+0.000154/+0.000157 [+0.000000, +0.000518]` while leaving `Class1_twins` unchanged (`+0.000104`).

---

## 1. `dev04` Evaluation (`dev04_t19_results.json`, vs `wave_d_s4_t1a_v2_t1c`)

All `bdn_lib_corrob` edges on `dev04` were restricted strictly to within-dataset, within-source-study, **within-fold** batches (`f"{base_batch_id}::fold{fold}"`), guaranteeing zero cross-fold or train-dev links.

| Variant | Mode | `np_0_4` Δ `[95% CI]` | `np_cho` Δ `[95% CI]` | `enveda_0_4` Δ `[95% CI]` | `timsbench` Δ | `dev_0_4` Δ `[95% CI]` |
|---|---|---:|---:|---:|---:|---:|
| `nested_oof_all` | `noref` | `+0.001798 [+0.000405, +0.003806]` | `+0.002162 [+0.000418, +0.005044]` | `+0.004762 [+0.000000, +0.014286]` | `+0.000000` | `+0.001380 [+0.000717, +0.002181]` |
| `nested_oof_all` | `twins` | `-0.000858 [-0.002268, +0.000162]` | `-0.000535 [-0.001883, +0.000465]` | **`-0.002976 [-0.008929, +0.000000]`** | `+0.000000` | `+0.000173 [-0.000658, +0.000994]` |
| `unpromote__tau0.03__no_corrob` | `noref` | `+0.001393 [+0.000470, +0.002527]` | `+0.001581 [+0.000488, +0.002999]` | `+0.001786 [+0.000000, +0.005357]` | `+0.000000` | `+0.001365 [+0.000875, +0.001914]` |
| `unpromote__tau0.03__no_corrob` | `twins` | `+0.000194 [-0.001004, +0.001571]` | `+0.000279 [-0.001418, +0.002208]` | `+0.000000 [+0.000000, +0.000000]` | `+0.000000` | `+0.000480 [-0.000356, +0.001281]` |
| `unpromote__tau0.03__bdn_anchor` | `noref` | `+0.001393 [+0.000470, +0.002527]` | `+0.001581 [+0.000488, +0.002999]` | `+0.001786 [+0.000000, +0.005357]` | `+0.000000` | `+0.001044 [+0.000603, +0.001563]` |
| `unpromote__tau0.03__bdn_anchor` | `twins` | `+0.000113 [-0.001069, +0.001458]` | `+0.000163 [-0.001534, +0.002092]` | `+0.000000 [+0.000000, +0.000000]` | `+0.000000` | `+0.000109 [-0.000712, +0.000890]` |
| `nested_oof_soft_rank2` | `noref` | `+0.000000 [+0.000000, +0.000000]` | `+0.000000 [+0.000000, +0.000000]` | `+0.000000 [+0.000000, +0.000000]` | `+0.000000` | `+0.000000 [+0.000000, +0.000000]` |
| `nested_oof_soft_rank2` | `twins` | `-0.000486 [-0.001458, +0.000000]` | `+0.000000 [+0.000000, +0.000000]` | **`-0.002976 [-0.008929, +0.000000]`** | `+0.000000` | `-0.000445 [-0.001039, +0.000000]` |

All variants produced exact `+0.000000` on `nolib` across all slices.

---

## 2. `boardsim_ac` Evaluation (`20 × 400` Boards, `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`)

Exact Board-0 parity vs `boardsim_ac.evaluate_board`: `max_abs_diff = 0.0e+00` (`casmi_files_read = 0`).

| Split | Variant | Overall Δ `[95% CI]` | `Class1_twins` Δ | `Class2A_coconut` Δ | `Class2B_unannot` Δ | `Class3A_1hop` Δ | `Class3B_cluster` Δ | `Δfpk` | Demoted Mols |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_2_3` (`470` clusters) | `unpromote__tau0.03__no_corrob` | **`+0.000410 [+0.000008, +0.001194]`** | `+0.000104` | `+0.001272` | `+0.000545` | `+0.000000` | `+0.000000` | `0` | `145` |
| `dev_2_3` (`470` clusters) | `unpromote__tau0.03__bdn_anchor` | `+0.000157 [+0.000000, +0.000518]` | `+0.000104` | `+0.000511` | `+0.000119` | `+0.000000` | `+0.000000` | `0` | `117` |
| `dev_2_3` (`470` clusters) | `unpromote__tau0.03__bdn_any` | `+0.000154 [+0.000000, +0.000515]` | `+0.000104` | `+0.000511` | `+0.000104` | `+0.000000` | `+0.000000` | `0` | `107` |
| `dev_2_3` (`470` clusters) | `soft_rank2__tau0.03__no_corrob` | `-0.000023 [-0.000092, +0.000000]` | `+0.000000` | `-0.000054` | `-0.000056` | `+0.000000` | `+0.000000` | `0` | `145` |
| **`sealed_1_3` (`420` clusters, locked)** | **`unpromote__tau0.03__no_corrob`** | **`+0.000024 [-0.000300, +0.000369]`** | **`-0.000506`** | `+0.000568` | `+0.000000` | `+0.000000` | `+0.000000` | `0` | `96` |

---

## 3. Proposed `graveyard.jsonl` Line (9 Keys, For Integrator Append)

```json
{"id": "w14-t19-noncongener-bdn-lib-05dec", "date": "2026-12-05", "track": "track1", "idea": "T19 / E09: Demoting marginal [eff_cut, 0.85) library hits when a non-congener scaffold (Morgan-2048 Tanimoto < 0.60) matches within tau_gap (Soft Rank-2 or Unpromote) while protecting hits corroborated by within-batch batch_delta_net neighbors (modcos >= 0.50, top-1 Tanimoto >= 0.55)", "verdict": "DROP", "evidence": "0-CU local eval (0 CASMI reads, 0 cross-fold links, lib_sim>=0.85 untouched): on dev04 vs wave_d_s4_t1a_v2_t1c, strict 5-fold nested OOF (nested_oof_all) read noref np_0_4 +0.001798 [+0.000405,+0.003806] / enveda +0.004762 but failed twins safety (enveda_0_4 twins -0.002976 [-0.008929,+0.000000], np_0_4 twins -0.000858); nested_oof_soft_rank2 read +0.000000 noref / -0.002976 enveda twins. Best gate-passing fixed cell (unpromote__tau0.03__no_corrob: dev04 noref np_0_4 +0.001393 [+0.000470,+0.002527], enveda +0.001786 / +0.000000 twins, timsbench +0.000000; boardsim dev_2_3 +0.000410 [+0.000008,+0.001194]) failed the single locked boardsim sealed_1_3 read: +0.000024 [-0.000300,+0.000369] (Class1_twins -0.000506 cancelling Class2A +0.000568, Class2B/3A/3B +0.000000, delta_fpk=0). Within-batch bdn_lib_corrob protected 28-38 demoted marginal promos on dev_2_3 (+0.000410 -> +0.000154/+0.000157) with 0 extra Class 1 saves.", "why_failed": "Even after excluding congener runner-ups (Tanimoto >= 0.60) and protecting >=0.85 hits, tight non-congener gaps (tau=0.03) yield only micro-gains that vanish on sealed_1_3 (+0.000024) as true Class 1 twins with unrelated spectral mimics cancel Class 2A rescues, while looser gaps (>=0.05) breach Enveda twins safety and within-batch BDN corroboration protects false scaffold-sharing hits.", "rule": "Do not wire non-congener (<0.60 Tanimoto) promiscuity demotion or within-batch BDN library corroboration guards on marginal [eff_cut, 0.85) promotions on top of wave_d_s4_t1a_v2_t1c.", "ref": "pipeline/results/w14_t19_noncongener_bdn_lib/README.md"}
```
