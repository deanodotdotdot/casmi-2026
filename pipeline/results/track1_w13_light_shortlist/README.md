# W13-A2: Light / Unannotated-NP Shortlist Expansion (`K=200` + Soft `npflag`/`npobt`)

- **Experiment ID:** `W13-A2` (`exp-w13a-light-pubonly-shortlist`, Track 1 — Path C2)
- **Baseline:** `wave_d_s4_t1a_v2_t1c` + `metasci_clean.parquet` (live `base_K100`, `100%` frozen post-shortlist priors, `0.0%` prior shrinkage; stacked runtime projected with `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59`)
- **Compute:** `6× L4` boundary shards (`394,143` rows, `0` failed) + `2× L4` `base_K100` backfill shards (`76,419` rows, `0` failed; `tf32_disabled=True`, `strip_stereo=False`), **0 CASMI reads**
- **Official Judge Verdict:** **`INCONCLUSIVE`** across all 4 evaluated variants (`judge.py dirs --tier dev04`, `noref` & `twins`) — **`dev_0_4` (`+0.0028 [+0.0011, +0.0047]`) and `dev_pubchem_only` (`+0.0063 [+0.0012, +0.0133]`) are strictly CI-positive, `enveda_0_4` (`+0.0000`) and `timsbench` (`+0.0000`) are bit-exact flat with `+0/-0`, and stacked Kaggle `2× T4` runtime is `139.6 min <= 220 min`, but `np_0_4` read `-0.0003 [-0.0009, +0.0001]` (`+1/-12`, `0` Top-1 flips `633 -> 633`), narrowly missing the `np_0_4 >= 0.0000` keep-gate clause.**
- **Production files changed:** None (`shortlist_size`, `npflag_shortlist_scale`, `npobt_before_shortlist`, and `shortlist_annotated_quota` already exist as opt-in options in `pipeline/config.py`, `pipeline/isomer_rank/stage.py`, and `pipeline/isomer_rank/shortlist.py`).

## Pre-Registered Prediction vs. Measured Outcome (`global_K200_half_noobt`, `noref`)
- **Pre-registered prediction:** `dev_0_4 +0.0025`, `dev_pubchem_only +0.0060`, `np_0_4 +0.0002`, `enveda_0_4 +0.0000`; board forecast `+0.001` to `+0.002`.
- **Measured (`judge_dirs_global_K200_half_noobt.json`):** `dev_0_4 +0.0028 [+0.0011, +0.0047]`, `dev_pubchem_only +0.0063 [+0.0012, +0.0133]`, `np_0_4 -0.0003 [-0.0009, +0.0001]` (`0` Top-1 flips), `enveda_0_4 +0.0000`, `timsbench +0.0000`, `np_cho -0.0004 [-0.0013, +0.0002]`.

---

## Step 1: `0-CU` Pre-Shortlist Recall Audit (`dev04`, `N = 3,370`, Live Fix 3 Pools)

Evaluated with exact `stage.py` pre-shortlist parity (`ens4_AB_ema` `zscore_mean`, `formate_equal`, `weighted-mean`, live Fix 3 `ppm=15.0, timstof_ppm_offset=1.45, window5_prior_ppm, top_high_mw=250`, `np_before_shortlist=True`, and `wave_d_s4_t1a_v2_t1c + metasci_clean.parquet` `noref` library promotion). Script: [`run_step1_audit.py`](run_step1_audit.py); JSON: [`step1_audit.json`](step1_audit.json).

| Variant | `NP04` (`1,029`) | `Enveda` (`168`) | `Dev04` (`3,370`) | `PubOnly` (`501`) | `Dev +/-` | `Pub +/-` | `SL Mult` | Stacked `2× T4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_K100` | `98.15% (+0/-0)` | `100.00%` | `90.77%` | `92.81%` | `+0/-0` | `+0/-0` | `1.000×` | `105.0 min` |
| `global_K200_full` | `98.64% (+5/-0)` | `100.00%` | `93.26%` | `96.61%` | `+84/-0` | `+19/-0` | `1.989×` | `139.6 min` |
| **`global_K200_half_noobt`** | `98.45% (+3/-0)` | `100.00%` | `93.14%` | `96.81%` | `+80/-0` | **`+20/-0`** | `1.989×` | **`139.6 min`** |
| `global_K200_half_noobt_aq100` | **`98.74% (+6/-0)`** | `100.00%` | **`93.26%`** | `96.81%` | **`+84/-0`** | **`+20/-0`** | `2.146×` | `145.1 min` |
| `unpromoted_K200_half_noobt_aq100` | `98.74% (+6/-0)` | `100.00%` | `93.03%` | `96.61%` | `+76/-0` | `+19/-0` | `1.986×` | `139.5 min` |
| `light350_K200_half_noobt_aq100` | `98.45% (+3/-0)` | `100.00%` | `91.45%` | `94.81%` | `+23/-0` | `+10/-0` | `1.414×` | `119.5 min` |

### Pseudo-Unannotated NP Diagnostic (`np_0_4`, `N = 1,029`)

Masking `in_coconut`, `in_taxonomy`, and `obtainable` on `np_0_4` answers only at pre-shortlist time (`mask_flags`) simulates unannotated/novel NPs on the hidden test:
- `base_K100`: `85.71%`; plain `global_K200_full`: `92.61% (+71/-0, light=+42)`; **`global_K200_half_noobt`: `96.79% (+114/-0, +11.08%, light=+71)`**; **`global_K200_half_noobt_aq100`: `97.18% (+118/-0, +11.47%, light=+74)`** (`+47` more rescues than plain `K=200`). Full PubChem-only masking: `90.96% -> 94.56% (+37/-0, light=+29)`.

---

## Step 2: Official `judge.py dirs --tier dev04` Results (`N = 3,370`, Zero Missing `is_dev04` Rows)

Scored all `394,143` superset net-new boundary rows (`6× L4` shards) plus all `76,419` `base_K100 \ dev04_cube` backfill rows (`2× L4` shards) with `colab_batch_score.py` (`glacier_v2,flare_v1,flare_v2,iceberg`, `tf32_disabled=True`, `strip_stereo=False`, `0` failed), merged with `dev04_cube` and local cached `ens4_AB_ema` (`805,016` unique pairs, `0` missing `is_dev04` rows), applied frozen `combiner_v2.json` + `frag_v2` + `ana` + `wave_d_s4_t1a_v2_t1c` (`metasci_clean.parquet` + `batch_delta_net`), and evaluated via official `pipeline/evaluation/judge.py dirs --tier dev04` ([`run_step2_eval.py`](run_step2_eval.py)).

### Primary `noref` Paired `ΔMRR@25` vs. Live `base_K100` (10,000-rep Bootstrap 95% CIs)

| Variant | `dev_0_4` (`3,370`) | `dev_pubchem_only` (`501`) | `gnps_0_4` (`2,341`) | `np_0_4` (`1,029`) | `enveda_0_4` (`168`) | `timsbench` (`17`) | `np_cho` (`717`) | Verdict |
|---|---|---|---|---|---|---|---|---|
| **`global_K200_half_noobt`** | **`+0.0028 [+0.0011, +0.0047]`** | **`+0.0063 [+0.0012, +0.0133]`** | **`+0.0042 [+0.0017, +0.0069]`** | `-0.0003 [-0.0009, +0.0001]` | **`+0.0000`** (`+0/-0`) | **`+0.0000`** (`+0/-0`) | `-0.0004 [-0.0013, +0.0002]` | `INCONCLUSIVE` |
| `global_K200_half_noobt_aq100` | `+0.0027 [+0.0010, +0.0047]` | `+0.0062 [+0.0010, +0.0131]` | `+0.0041 [+0.0016, +0.0069]` | `-0.0003 [-0.0009, +0.0001]` | `+0.0000` (`+0/-0`) | `+0.0000` (`+0/-0`) | `-0.0004 [-0.0013, +0.0002]` | `INCONCLUSIVE` |
| `unpromoted_K200_half_noobt_aq100` | `+0.0027 [+0.0010, +0.0047]` | `+0.0062 [+0.0010, +0.0131]` | `+0.0041 [+0.0016, +0.0069]` | `-0.0003 [-0.0009, +0.0001]` | `+0.0000` (`+0/-0`) | `+0.0000` (`+0/-0`) | `-0.0004 [-0.0013, +0.0002]` | `INCONCLUSIVE` |
| `light350_K200_half_noobt_aq100` | `+0.0005 [-0.0002, +0.0016]` | `+0.0010 [-0.0001, +0.0024]` | `+0.0008 [-0.0003, +0.0023]` | `-0.0001 [-0.0003, -0.0000]` | `+0.0000` (`+0/-0`) | `+0.0000` (`+0/-0`) | `-0.0001 [-0.0003, -0.0000]` | `INCONCLUSIVE` |

### `twins` Paired `ΔMRR@25` (`global_K200_half_noobt`)
- `dev_0_4`: **`+0.0023 [+0.0009, +0.0040]`** (`+32/-46`), `dev_pubchem_only`: **`+0.0014 [+0.0001, +0.0031]`** (`+6/-5`), `gnps_0_4`: **`+0.0036 [+0.0015, +0.0060]`**, `enveda_0_4`: **`+0.0000`**, `timsbench`: **`+0.0000`**, `np_0_4`: `-0.0004 [-0.0010, -0.0001]` (`+0/-12`, `0` Top-1 flips `742 -> 742`).

### Root Cause & Decision
- Expanding `K=100 -> 200` with `npflag_shortlist_scale=0.5, npobt_before_shortlist=False` delivers strong, statistically significant gains on `dev_0_4` (`+0.0028`, CI strictly `> 0`) and `dev_pubchem_only` (`+0.0063`, CI strictly `> 0`), with **zero** regression on real `timsTOF` (`enveda_0_4 +0.0000`, `timsbench +0.0000`) and `+11.08%` pseudo-unannotated NP recall.
- However, on already-annotated `public_np_0_4` (where `base_K100` already had `98.15%` recall), `11` newly-admitted `101..200` decoys intrude into tail ranks (`2–25`, zero Rank-1 flips), giving `np_0_4 noref -0.0003 [-0.0009, +0.0001]`.
- Per the strict `np_0_4 >= 0.0000` keep-gate clause and official `judge.py` **`INCONCLUSIVE`** verdict, production defaults remain unchanged (`K=100`). All 4 options already exist in `pipeline/config.py` if an optional PubChem-only / novel-NP insurance profile is ever desired (`~139.6 min` stacked `2× T4`).

### Proposed `pipeline/docs/graveyard.jsonl` Entry (Optional — if Coordinator Closes as `INCONCLUSIVE`/`DROP`)
```json
{"id": "w13a2-k200-soft-shortlist-04dec", "date": "2026-12-04", "track": "track1", "idea": "W13-A2: shortlist_size=200 paired with npflag_shortlist_scale=0.5, npobt_before_shortlist=False (with/without shortlist_annotated_quota=100 and light<=350/unpromoted gating), post-shortlist priors 100% frozen", "verdict": "INCONCLUSIVE", "evidence": "Official judge.py dirs --tier dev04 vs live wave_d_s4_t1a_v2_t1c + metasci (N=3,370, 0 missing is_dev04 rows, 6+2 L4 shards): global_K200_half_noobt gave dev_0_4 +0.0028 [+0.0011,+0.0047], dev_pubchem_only +0.0063 [+0.0012,+0.0133], gnps_0_4 +0.0042 [+0.0017,+0.0069], enveda_0_4 +0.0000, timsbench +0.0000, but np_0_4 -0.0003 [-0.0009,+0.0001] (+1/-12 tail-rank decoy intrusions on public_np_0_4, 0 Top-1 flips 633->633) and np_cho -0.0004 [-0.0013,+0.0002]; identical np_0_4 -0.0003 under aq100 and unpromoted gating, and light350 gave dev_0_4 +0.0005 / np_0_4 -0.0001", "why_failed": "On annotated public_np_0_4 (already 98.15% recall at K=100), 11 newly admitted 101..200 decoys intrude into tail ranks 2-25 (-0.0003 MRR), outweighing +1 rescued NP answer despite real CI-positive gains on dev_pubchem_only (+0.0063) and pseudo-unannotated NPs (+11.08% recall)", "rule": "Keep K=100 as default for annotated-NP-gated profiles; only enable shortlist_size=200 + npflag_shortlist_scale=0.5 + npobt_before_shortlist=False if explicitly targeting PubChem-only / unannotated-NP insurance (+35 min 2x T4) and accepting -0.0003 tail drift on annotated Public NP", "ref": "pipeline/results/track1_w13_light_shortlist/README.md"}
```
