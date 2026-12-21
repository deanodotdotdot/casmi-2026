# Experiment 3 Summary: `wave_d_s4` Shortlist Expansion (`K=200` + Softer `npflag`/`npobt`) & Remaining Cause 2 Formula Miss Audit (Dev Folds `0–4`)

**Strict CASMI Lock:** Evaluated exclusively on unseen dev folds `0–4` (`n = 3,370`: `168` Enveda natural products, `17` TIMS Bench plant standards, `844` Public natural products [`NP04 = 1,029`], and `2,341` GNPS timsTOF stress). Zero CASMI reads, zero GPU/Colab compute, zero commits/pushes.

**Machine-readable record:** [`exp3_results.json`](exp3_results.json) (full per-part outputs in `part3a_results.json`, `part3b_results.json`, `part3c_results.json`).

---

## Executive Verdict

1. **Part 3A & 3B (Shortlist Expansion on `wave_d_s4`):**
   - **On annotated natural products (`NP04`, `n = 1,029`), Cause 3 shortlist starvation is effectively solved by `wave_d_s4` (`K=100`):** `S4_base` already achieves `96.99%` Gate-4 recall on `NP04` (`100%` on Enveda and TIMS Bench Gate-3 hits). Expanding to `K=200` rescues only `+5` `Public NP` answers, and **`0 / 5` are lifted into the Top 25** by live `GLACIER v2 + FLARE v1+v2 + ICEBERG + frag_v2 + combiner_v2` (all 5 remain at ranks `152–586`), giving **`NP04 ΔMRR@25 = +0.00000`** under both `nolib` and `noref`.
   - **On harder OOD and PubChem-only molecules (`GNPS`, `PubOnly04`, `Dev04`), `K=200` + softer pre-shortlist `npflag`/`npobt` delivers a real, zero-loss gain:**
     - At `K=100`, `S4_base`'s full pre-shortlist `npflag=log(30) + npobt=log(3)` helps `Ann04` (`+16/-0`, `87.52% -> 88.08%`) but slightly hurts `PubOnly04` (`+1/-4`, `89.22% -> 88.62%`).
     - **`S4_K200_npflagHALF_noobt`** (`--shortlist-size 200 --npflag-before-shortlist --npflag-shortlist-scale 0.5 --no-npobt-before-shortlist`) rescues **`+70/-0`** Dev04 answers (`+3` NP, `+67` GNPS; **`+13/-0` PubChem-only**), and live `wave_d_s4` lifts **`20 / 70` (`28.6%`) into Top 25 (`5` Rank 1, `10` Top 5)** — including PubChem-only molecule `ev-dbb55a959d2d6029` jumping from Stage-1 rank `965` (evicted by `S4_base`'s full `npflag+npobt`) to shortlist rank `193` and **final rank `5`**.
     - Paired `noref` ΔMRR@25 vs `S4_base`: **`Dev04 +0.00232 [+0.00104, +0.00384]`** (`+20/-0`, Top-1 `+5`), **`GNPS +0.00333 [+0.00156, +0.00550]`**, **`Ann04 +0.00182 [+0.00060, +0.00334]`**, **`PubOnly04 +0.00513 [+0.00100, +0.01065]`** (`+7/-0`, Top-1 `+1`), **`Heavy >=500 Da +0.00030`**, **`NP04 +0.00000`**, **`Na/K-only +0.00000`**. (`nolib` deltas are nearly identical: `Dev04 +0.00233`, `PubOnly04 +0.00513`.)
     - **Zero decoy intrusion:** Across `30` non-transition stability molecules (`n_cands > 200`, already in `S4_base` Top-100), every expanded variant has **`+0/-0/=30` (`mean_delta = +0.00000`)**.
     - **Live Fix-3 synergy:** Among the `125` molecules newly rescued into Gate-3 by live Fix 3 (`14` NP, `111` GNPS), `K=200` rescues an additional **`+10` answers (`101/125 -> 111/125`, `14/14` NP)** beyond `S4_base`.
     - **Runtime:** `S4_K200` / `S4_K200_npflagHALF_noobt` is `1.98×` shortlist size -> **`~89.4 min / 540 min`** projected on Kaggle `2× T4` (vs `~55.0 min` for `S4_base`). `S4_K150` captures `76%` of the `Dev04` gain (`+0.00176`, `15/43` converted, `4` Rank 1) at `1.50×` (`~72.3 min`).
     - **Verdict on Fix 2:** **Low-risk, modest-ROI optional ship (`S4_K200_npflagHALF_noobt`)** specifically as PubChem-only/OOD insurance (`+0.0051` on `PubOnly04`, `+0.0023` on `Dev04`, `0` NP downside, `0` decoy drift, `~89 min` T4 runtime), NOT a major breakthrough on annotated natural products (`+0.0000` on `NP04`).

2. **Part 3C (Remaining Cause 2 Formula Miss Audit under `wave_d_s4` Live Fix 3):**
   - Live Fix 3 (`ppm=15, timstof_ppm_offset=1.45, window5_prior_ppm, top_high_mw=250`) achieves **`100.0%` Gate-3 recall on Enveda (`168/168`, `+2/-0`) and TIMS Bench (`17/17`)**, **`99.29%` on Public NP (`838/844`, `+12/-2`)**, **`99.42%` on `NP04` (`1,023/1,029`)**, and **`95.30%` on GNPS (`2,231/2,341`, `+111/-4`)**.
   - Only **`6` misses remain across all `1,029` `NP04` molecules** (all in `Public NP`): `1` permanently charged cation (`ev-2a6ecac08928e67a`, thiamine `C12H17N4OS+` whose index key differs by 1 H = `1.0078 Da`), `1` `-22.19 ppm` outlier, `3` `below_share` cuts, and `1` `>=500 Da` molecule at formula rank `338 > 250`.
   - Across `GNPS` (`110` remaining misses): `18` Gate-1 index misses (`17` valid-formula structures missing from index, `1` non-10-element formula), `45` Gate-2 misses (all `45` in `15–25 ppm`: `35` in `15–20 ppm`, `10` in `20–25 ppm`, `0` unsupported adducts), and `47` Gate-3 misses (`11` `no_usable_spectrum` with empty/unusable MS2, `35` `below_share`, `1` rank `>100` below `500 Da`).
   - **Only 1 cheap 0-CU Cause 2 patch is cleanly worth bundling:** **MS1-ppm fallback for `no_usable_spectrum`** molecules (when `n_spectra_usable == 0` in `formula_rank`, rank known enumerated formulas by `|ppm|` instead of returning 0 candidates — rescues **`11 / 11`** empty-MS2 GNPS molecules at `~0%` runtime/candidate overhead). Raising `top_high_mw` `250 -> 400` rescues only `+1` NP molecule; widening `ppm` to `20–25` or lowering `min_share` adds `1.2M–5.0M` candidates (`+25%–50%` candidate bloat) for mostly GNPS stress outliers (`0–1` NP Gate-2 rescues).

---

## Part 3A: Gate-4 Shortlist Recall on Full Dev Pool (`N = 3,370`, Unseen Folds `0–4`)

**Pre-shortlist scoring parity & cosine provenance:**
- Exact `stage.py` pre-shortlist scoring verified `0` mismatches vs `shortlist.rows()` on all 4 datasets: `zscore_mean(ens4_AB_ema)` (`formate_equal`, `weighted-mean`) + `Fix 3` `formula_llr` (`100.0%` matched from live `formula_rank`: `4,330/4,330` Enveda, `214/214` TIMS Bench, `26,055/26,055` Public NP, `69,448/69,448` GNPS) + `np_before_shortlist` + exact `stage.py` `flag_sl = _times(flag_np?, flag_obt?) ** npflag_shortlist_scale`.
- Note on `stage.py` scaling: when both `npflag_before_shortlist=True` and `npobt_before_shortlist=True`, `stage.py` applies `** npflag_shortlist_scale` to the product `flag_np * flag_obt`.
- Cosines: `Enveda`, `TIMS Bench`, `Public NP` (`4,734,547` rows) read all 4 exact full cosine caches (`v2v2_A_best_ema`, `v2v2_B_best_ema`, `sim67`, `final30B`). `GNPS` (`10,449,931` rows) combined exact `sim67` + exact cached `final30B` (`max_abs_diff = 5.36e-7`) + live `A_ema` & `B_ema` computed on all `449` boundary molecules plus `56` audit molecules (`1,929,778` rows, `1,671,403` unique SMILES), with **`0 / 56` GNPS screen errors** and **`0 / 652` Public NP screen errors**.

| Variant | `K` | `npflag` (scale) | `npobt` | `PubNP` (844) | `NP04` (1,029) | `GNPS` (2,341) | `Dev04` (3,370) | `Ann04` (2,869) | `PubOnly04` (501) | `Na/K` (37) | `>=500 Da` (793) | `NP +/-` | `Dev +/-` | `Pub +/-` | `SL Mult` |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S4_base` (`0.482`)** | 100 | ON (1.0) | ON | 96.56% | 96.99% | 84.28% | 88.16% | 88.08% | 88.62% | 78.38% | 87.89% | +0/-0 | +0/-0 | +0/-0 | 1.00× |
| `S4_K150` | 150 | ON (1.0) | ON | 96.92% | 97.28% | 85.99% | 89.44% | 89.33% | 90.02% | 86.49% | 89.16% | +3/-0 | +43/-0 | +7/-0 | 1.50× |
| **`S4_K200`** | 200 | ON (1.0) | ON | **97.16%** | **97.47%** | **87.14%** | **90.30%** | **90.17%** | 91.02% | **86.49%** | **89.41%** | **+5/-0** | **+72/-0** | +12/-0 | 1.98× |
| `S4_K200_npflagHALF` | 200 | ON (0.5) | ON | 96.92% | 97.28% | 87.10% | 90.21% | 90.07% | 91.02% | 86.49% | 89.41% | +3/-0 | +69/-0 | +12/-0 | 1.98× |
| **`S4_K200_npflagHALF_noobt`** | 200 | ON (0.5) | OFF | 96.92% | 97.28% | **87.14%** | 90.24% | 90.07% | **91.22%** | 83.78% | **89.41%** | +3/-0 | +70/-0 | **+13/-0** | 1.98× |
| `S4_K200_noflag_noobt` | 200 | OFF | OFF | 96.68% | 97.08% | 86.97% | 90.06% | 89.86% | 91.22% | 83.78% | 89.28% | +1/-0 | +65/-1 | +13/-0 | 1.98× |
| `S4_K300_npflagHALF_noobt` | 300 | ON (0.5) | OFF | 97.04% | 97.38% | 87.87% | 90.77% | 90.66% | 91.42% | 83.78% | 89.91% | +4/-0 | +88/-0 | +14/-0 | 2.94× |
| *`diag_K100_noflag_noobt`* | 100 | OFF | OFF | 95.73% | 96.31% | 84.02% | 87.77% | 87.52% | 89.22% | 78.38% | 87.89% | +0/-7 | +4/-17 | +4/-1 | 1.00× |

*(Enveda = `98.81%` [166/168 on legacy pool; `100.0%` 168/168 with live Fix 3], TIMS Bench = `100.0%` [17/17] across all variants. On the `125` live Fix-3 Gate-3-rescued molecules, Gate-4 recall rises from `101/125` [`13/14` NP, `88/111` GNPS] under `S4_base` to `111/125` [`14/14` NP, `97/111` GNPS] under `S4_K200` / `S4_K200_npflagHALF` / `S4_K200_npflagHALF_noobt`.)*

---

## Part 3B: Live Downstream `wave_d_s4` MRR@25 Impact (`103` Live-Scored Molecules, Full `N = 3,370` Paired CIs)

Scored live with `s3_arm3_v2.pt`, `s3_neg_v2.pt`, `flare_v1_last.pt`, `flare_v2_ema.pt`, `iceberg_timstof_inten_best.pt` (`backfill`), `frag_v2` (`l = 0.0`), `substructure ana`, `combiner_v2.json`, and `S5 e180 high_gate` (`0.90 / mm4`) on all `73` Gate-4 transition molecules (`5` Public NP + `68` GNPS) + `30` non-transition stability molecules (`10` Enveda, `10` Public NP, `10` GNPS with `n_cands > 200`). Cached `S4` baseline reproduced `forensic_0cu` to 4 decimals (`NP04 nolib 0.7532`, `NP04 noref 0.6666`, `Env noref 0.7916`, `GNPS noref 0.6119`); live vs cached parity on the 30 stability molecules was `29/30` exact; non-transition stability drift was **`+0.00000` (`+0/-0/=30`)** for all variants.

### Paired `ΔMRR@25` (`noref`, `S5 e180 high_gate`, 10,000-Bootstrap 95% CIs)

| Variant | `NP04` / `PubNP` | `GNPS` (2,341) | `Dev04` (3,370) | `Ann04` (2,869) | `PubOnly04` (501) | `Na/K` (37) | `>=500 Da` (793) | Rescued -> Top-25 (R1 / T5) | Projected `2× T4` |
|---|---|---|---|---|---|---|---|---|---:|
| `S4_base` | `0.6666` / `0.6383` | `0.6099` | `0.6272` | `0.6155` | `0.6946` | `0.3813` | `0.5923` | baseline | `55.0 min` |
| `S4_K150` | `+0.00000` | `+0.00253` `[+0.00096, +0.00446]` | `+0.00176` `[+0.00066, +0.00311]` (`+15/-0`) | `+0.00176` (`+11/-0`) | `+0.00176` `[+0.00014, +0.00428]` (`+4/-0`) | `+0.00000` | `+0.00030` (`+2/-0`) | `15/43` (`34.9%`; `4` R1 / `7` T5; `0/3` NP) | `72.3 min` |
| `S4_K200` | `+0.00000` | `+0.00324` `[+0.00146, +0.00539]` | `+0.00225` `[+0.00097, +0.00376]` (`+19/-0`) | `+0.00182` (`+13/-0`) | `+0.00473` `[+0.00067, +0.01018]` (`+6/-0`) | `+0.00000` | `+0.00030` (`+2/-0`) | `19/72` (`26.4%`; `5` R1 / `9` T5; `0/5` NP) | `89.4 min` |
| `S4_K200_npflagHALF` | `+0.00000` | `+0.00324` `[+0.00146, +0.00539]` | `+0.00225` `[+0.00097, +0.00376]` (`+19/-0`) | `+0.00182` (`+13/-0`) | `+0.00473` `[+0.00067, +0.01018]` (`+6/-0`) | `+0.00000` | `+0.00030` (`+2/-0`) | `19/69` (`27.5%`; `5` R1 / `9` T5; `0/3` NP) | `89.4 min` |
| **`S4_K200_npflagHALF_noobt`** | `+0.00000` | **`+0.00333`** `[+0.00156, +0.00550]` | **`+0.00232`** `[+0.00104, +0.00384]` (`+20/-0`) | `+0.00182` (`+13/-0`) | **`+0.00513`** `[+0.00100, +0.01065]` (`+7/-0`) | `+0.00000` | `+0.00030` (`+2/-0`) | **`20/70`** (`28.6%`; `5` R1 / `10` T5; `0/3` NP) | **`89.4 min`** |

*(`nolib` results are virtually identical: `S4_K200_npflagHALF_noobt` gives `Dev04 +0.00233 [+0.00105, +0.00385]`, `GNPS +0.00335`, `Ann04 +0.00184`, `PubOnly04 +0.00513`, `Heavy +0.00034`, `NP04 +0.00000`.)*

---

## Part 3C: Remaining Cause 2 (Formula Stage) Miss Audit under `wave_d_s4` Live Fix 3 (`N = 3,370`)

| Dataset (`n`) | Gate-1 Index | Gate-2 (`Leg -> Fix3`) | Gate-3 (`Leg -> Fix3`, `+R/-L`) | Top-1 Formula | Remaining Misses Breakdown |
|---|---:|---:|---:|---:|---|
| `Enveda` (168) | 168 (100.0%) | 168 -> **168 (100.0%)** | 166 -> **168 (100.0%, +2/-0)** | 142 (84.52%) | **0 misses** |
| `TIMS Bench` (17) | 17 (100.0%) | 17 -> **17 (100.0%)** | 17 -> **17 (100.0%, +0/-0)** | 16 (94.12%) | **0 misses** |
| `Public NP` (844) | 844 (100.0%) | 841 -> **842 (99.76%)** | 828 -> **838 (99.29%, +12/-2)** | 619 (73.34%) | **6 misses:** `1` charged cation `C12H17N4OS+` (`1 H` key offset), `1` `-22.2 ppm`, `3` `below_share`, `1` `>=500 Da` rank `338 > 250` |
| **`NP04` (1,029)** | **1,029 (100.0%)** | **1,026 -> 1,027 (99.81%)** | **1,011 -> 1,023 (99.42%, +14/-2)** | **777 (75.51%)** | **6 total misses** (`2` Gate-2, `4` Gate-3) |
| `GNPS` (2,341) | 2,323 (99.23%) | 2,204 -> **2,278 (97.31%, +74)** | 2,124 -> **2,231 (95.30%, +111/-4)** | 1,095 (46.77%) | **110 misses:** `18` Gate-1 (`17` missing structure, `1` non-10-el), `45` Gate-2 (all `15–25 ppm`), `47` Gate-3 (`11` `no_usable_spectrum`, `35` `below_share`, `1` `<500 Da` rank `>100`) |
| **`Dev04` (3,370)** | **3,352 (99.47%)** | **3,230 -> 3,305 (98.07%)** | **3,135 -> 3,254 (96.56%, +125/-6)** | **1,872 (55.55%)** | **116 total misses** (`18` G1, `47` G2, `51` G3; `0` unsupported adducts, `0` multi-component salts) |

### Cheap 0-CU Cause 2 Patch Counterfactuals

| Proposed 0-CU Patch | `NP04` Rescues | `GNPS` Rescues | Extra Candidates / Cost | Bundle Recommendation |
|---|---:|---:|---|---|
| **MS1-ppm fallback on `no_usable_spectrum`** | `0` | **`+11 / 11`** | ~0% (triggers only when `n_spectra_usable == 0`) | **WORTH BUNDLING** (clean defensive zero-overhead fix) |
| `top_high_mw: 250 -> 400` | `+1` | `0` | Tiny (`>=500 Da` full-cut molecules only) | **OPTIONAL** (`+1` NP molecule: `ev-5111bc1ecf62bf90`) |
| Widen `ppm: 15 -> 20` / `25` | `0` / `+1` | `+35` / `+45` | High (`+30–65%` formula enumeration & candidate bloat) | **DO NOT BUNDLE** (mostly GNPS mass-error tail) |
| Lower `min_share: 1.4e-5 -> 5e-6` / `1e-6` | `+2` / `+3` | `+21` / `+29` | Very high (`+1.20M` / `+2.58M` NP cands, `+2.50M` / `+4.99M` GNPS cands) | **DO NOT BUNDLE** (massive bloat for minimal NP gain) |
| Add `[M]+` radical-cation adduct | `0` | `0` | `0` (`0` misses in primary unseen dev folds) | **NOT NEEDED** |
