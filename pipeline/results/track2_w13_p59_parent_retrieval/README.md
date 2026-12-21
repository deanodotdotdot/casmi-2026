# Wave 13 Track 2 — `#59` v2 1-Hop COCONUT Parent Retrieval Upgrade (`wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2`)

- **Branch:** `exp-t2-p59-parent-retrieval`
- **Track:** Track 2 (`PG-06` `#2` ROI — Upgrading `#59` 1-Hop Unmeasured COCONUT Parent Retrieval)
- **Shipped Opt-In Profile:** [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2.json)
- **Baseline:** `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json` (`main` `f4f09c21`: `0.50*p_v1 + 0.50*p_v1_shift`, `#51a` e180-filtered, `tier1=0.82/1.5, tier2=0.70/1.0, tier3=0.60`, shipped `#59` `fb_lt2`, `modcos >= 0.60`, `mp >= 4`, `P=12`, `k=20`)
- **Compute:** Step 1 `0.0 CU` local CPU; Step 2 `25,577 / 25,577` union pairs scored on `1× L4` (`585.8 s`, `~0.44 CU`, `tf32_disabled=True`, `strip_stereo=False`, `0` failed, SHA-256 `05cd114c8cf3...`). **`0` CASMI files read**, **`0` self-`IK14` leaks**, **`0` writes to `main/build/`**, **`0` new external files**.
- **Verdict:** **`KEEP`** (`pareto1_fb_lt2_hyb60mp45_p4`: strict `fb_lt2` isolated fallback, `hybrid_60_mp >= 0.45`, `mp >= 4`, `max_parents_per_mol = 20`, `top_k_per_mol = 20`, `min_place = 4`, `+5.3 min` projected Kaggle `2× T4` overhead).
  - Official `judge.py lao --baseline-lao` vs `shipped_p59` on `reach_v4_tier_cal`: **`KEEP` (`noref`) / `KEEP` (`twins`)** — **`np_annotated ΔNet@25% = +0.0007 [+0.0002, +0.0012]`** (`+24/-19` noref, `+24/-18` twins), **`enveda_0_4 +0.0006`**, **`timsbench +0.0000 (+0/-0)`**, **`H_top1 = 0.0000` exact** across all `3,370` `dev_0_4` molecules in both modes!
  - Official `judge.py dirs` (`cond_a` vs `shipped_p59`): **`INCONCLUSIVE`** (all guards passed, zero `DROP`, `enveda_0_4 +0.0000`, `timsbench +0.0000`, `T1 596->596` noref / `726->726` twins).

---

## 1. Step 2 End-to-End `dev04` Evaluation (`step2_dev04_eval_report.json`)

All variants evaluated via strict 5-fold OOF frozen `v1` specialist (`0%` prior shrinkage, `protect_top_m=3`, `min_place=4`, `tier1_prob=None`, `H_top1 = 0.0000` exact) stacked on `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal` (`0.50*p_v1 + 0.50*p_v1_shift`, `#51a` e180-filtered) with 10,000-rep paired bootstrap vs `shipped_p59_p4`:

| Variant (Stacked on `reach_v4_tier_cal`) | Trigger & Metric | `np_annotated` `ΔNet@25%` (`noref`) | `np_annotated` (`twins`) | `enveda_0_4` | `timsbench` | `dev_pubchem_only` | `H_top1` | `genA` (`noref`/`twins`) | ΔKaggle | Gate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`pareto1_fb_lt2_hyb60mp45_p4` (Shipped)** | **`fb_lt2`, `hybrid_60_mp >= 0.45`, `P=20`** | **`+0.0007 [+0.0002, +0.0012]`** (`+24/-19`) | **`+0.0007 [+0.0002, +0.0012]`** (`+24/-18`) | **`+0.0006`** (`+3/-2`) | **`+0.0000`** (`+0/-0`) | `-0.0001` | **`0.0000`** | `1.996 / 1.313` | **`+5.3m`** | **`KEEP`** |
| `pareto1_fb_lt2_hyb60mp45_p8` (tail-only) | `fb_lt2`, `hybrid_60_mp >= 0.45`, `min_place=8` | `+0.0002 [-0.0001, +0.0006]` | `+0.0002 [-0.0001, +0.0005]` | `+0.0004` | `-0.0022` | `-0.0001` | `0.0000` | `1.343` | `+5.3m` | drop (`tb<0`) |
| `pareto2_p30_modcos40_p4` | `fb_lt2_or_p30`, `modcos >= 0.40`, `P=20` | `+0.0008 [+0.0003, +0.0014]` | `+0.0009 [+0.0004, +0.0015]` | `+0.0010` | `-0.0007` | `-0.0001` | `0.0000` | `1.211` | `+8.0m` | drop (`tb<0`) |
| `pareto3_p30_hyb60mp45_p4` | `fb_lt2_or_p30`, `hybrid_60_mp >= 0.45`, `P=20` | `+0.0010 [+0.0004, +0.0016]` (`+40/-51`) | `+0.0011 [+0.0005, +0.0017]` (`+40/-49`) | `+0.0009` | `-0.0007` (`+0/-1`) | `-0.0002` | `0.0000` | `2.431 / 1.524` | `+8.4m` | drop (`tb<0`) |

### Why `pareto1_fb_lt2_hyb60mp45_p4` Wins Cleanly
- **`timsbench` gate (`AGENTS.md`):** Both broadened-trigger configs (`fb_lt2_or_p30`) lower `timsbench` by `-0.0007` (`+0/-1`) and have more worse than better (`+40/-51` on `np_annotated`). Keeping the strict zero-displacement isolated fallback trigger (`!promoted & n_live < 2`) preserves **`timsbench = +0.0000 (+0/-0)`**, achieves more better than worse (`+24/-19` noref, `+24/-18` twins), lifts `enveda_0_4` to **`0.0636 (+0.0006)`** and `np_annotated` to **`0.0419 (+0.0007 [+0.0002, +0.0012])`** (`0.0422` in `twins`), and stays well inside the Kaggle runtime budget (`+5.3 min` vs `+8.4 min`).
- **Official `judge.py` Records:**
  - [`judge_lao_pareto1_fb_lt2_hyb60mp45_p4_vs_shipped_p59_p4_noref_dev04.json`](judge_lao_pareto1_fb_lt2_hyb60mp45_p4_vs_shipped_p59_p4_noref_dev04.json): **`KEEP`**
  - [`judge_lao_pareto1_fb_lt2_hyb60mp45_p4_vs_shipped_p59_p4_twins_dev04.json`](judge_lao_pareto1_fb_lt2_hyb60mp45_p4_vs_shipped_p59_p4_twins_dev04.json): **`KEEP`**
  - [`judge_dirs_pareto1_fb_lt2_hyb60mp45_p4_condA_vs_shipped_p59_p4_dev04.json`](judge_dirs_pareto1_fb_lt2_hyb60mp45_p4_condA_vs_shipped_p59_p4_dev04.json): **`INCONCLUSIVE`** (guards passed, zero `DROP`, `T1 596->596` noref / `726->726` twins, `enveda_0_4 +0.0000`, `timsbench +0.0000`).

---

## 2. Step 1 Recall & Branching Audit (`step1_parent_retrieval_sweep.json`, `0 CU`)

Single-pass vectorized Numba scan (`70.5 s`, `5,870,997` pairs) over existing `839,012`-row `coconut_glacier_parents.parquet` (`0` new GPU sims) + `79,082` 1-hop `CURATED_REACTIONS` candidates scored with `FLARE v2`:

- **Shipped `#59` (`fb_lt2`, `modcos >= 0.60`, `P=12, k=20`):** `Ev=6`, `TB=2`, `NP=34`, `Dev=54` (`7,182` pairs, `+0.0m` Kaggle).
- **`pareto1` (`fb_lt2`, `hybrid_60_mp >= 0.45`, `P=20, k=20`):** **`Ev=9 (+3, +50%)`**, `TB=2`, **`NP=53 (+19, +55.9%)`**, **`Dev=80 (+26)`** (`16,722` pairs, `+5.3m` Kaggle).
- `hybrid_60_mp = 0.50*modcos + 0.35*mod_entropy + 0.15*min(n_matched, 12)/12` beats raw `modcos` by `+5` NP hits at matched pair budget while preserving `timsbench`; widening `max_parents_per_mol: 12->20` at `k=20` beats widening `k: 20->40`; `FLARE v2` Stage-1 beats raw `parent_score` at every threshold.

---

## 3. Production Wiring (100% Opt-In, Legacy Bit-Exact, Zero New External Files)

- [`pipeline/formula_to_isomer/predicted_parent_index.py`](../../formula_to_isomer/predicted_parent_index.py): Added single-pass Numba `_modified_cosine_and_entropy_one` (verified bit-exact against `VNG._modified_cosine_one`) and opt-in `metric: str = "modcos"` (`"modcos"` legacy default vs `"hybrid_60_mp"`) in `find_predicted_grounded_parents` / `generate_predicted_parent_candidates`.
- [`pipeline/config.py`](../../config.py) (`932` lines `< 1,000`) & [`pipeline/deploy/notebook.py`](../../deploy/notebook.py): Added opt-in `deep_reach_predicted_parent_metric` (`"modcos"` default) and `deep_reach_predicted_parent_max_parents` (`12` default). Zero new CLI flags in `kaggle_upload.py`, zero new dataset artifacts.
- [`pipeline/isomer_rank/deep_reach_stage.py`](../../isomer_rank/deep_reach_stage.py): Passed `metric` and `max_parents_per_mol` into `_apply_predicted_parent_fallback`.
- [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2.json): Extends `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json` with ONLY `deep_reach_predicted_parent_min_modcos=0.45`, `deep_reach_predicted_parent_metric="hybrid_60_mp"`, and `deep_reach_predicted_parent_max_parents=20`.
- **Outside-git artifacts required in `main/build/`:** **NONE (`0` files).**
- **CASMI status:** Single locked external CASMI check **COMPLETE** (authorized by `rev-t2-p59-final` `#180 PASS` on `525b34d9`, coordinator `#181`).

---

## 4. Single Locked External CASMI Check (`casmi_external_check.json`, `0.0 CU` Local CPU)

Executed ONCE via `eval_casmi_w13_p59v2.py --casmi-locked --reviewer-pass-record pipeline/results/track2_w13_p59_parent_retrieval/reviewer_pass_record.md` (`7,175` net-new uncached CASMI pairs scored locally on CPU: `4,725` `casmi2022_transfer` + `2,450` `casmi2017`, `tf32_disabled=True`, `strip_stereo=False`, `failed=0`, `unsimulable=0`; zero fitting/tuning on CASMI):

| Dataset | Mode | `N` | `tier_cal_live` `Net@25%` | `p59_shipped` `Net@25%` | **`p59_v2` `Net@25%`** | **`ΔNet@25%` vs `p59_shipped` [95% CI] (`+`/`-`)** | `ΔNet@25%` vs `tier_cal_live` [95% CI] | `H_mrr25` | `H_top1` | `genA` |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| `casmi2022_transfer` | `noref` | 467 | `0.0044` | `0.0048` | **`0.0051`** | **`+0.0003 [-0.0001, +0.0008]` (`+12/-8`)** | **`+0.0007 [+0.0002, +0.0012]`** | `-0.0028` | **`0.0000`** | `0.998` |
| `casmi2022_transfer` | `twins` | 467 | `0.0046` | `0.0050` | **`0.0053`** | **`+0.0003 [-0.0001, +0.0008]` (`+12/-8`)** | **`+0.0007 [+0.0002, +0.0012]`** | `-0.0026` | **`0.0000`** | `0.938` |
| `casmi2017` | `noref` | 164 | `0.0186` | `0.0200` | `0.0190` | `-0.0010 [-0.0023, +0.0000]` (`+2/-9`) | `+0.0003 [-0.0003, +0.0013]` | `-0.0010` | **`0.0000`** | `1.110` |
| `casmi2017` | `twins` | 164 | `0.0186` | `0.0200` | `0.0190` | `-0.0010 [-0.0023, +0.0001]` (`+2/-8`) | `+0.0004 [-0.0003, +0.0013]` | `-0.0010` | **`0.0000`** | `0.902` |

- **Official `judge.py dirs --casmi-locked` (`judge_dirs_casmi_reach_v4_tier_cal_p59v2_vs_p59_shipped.json`):**
  - `casmi2022_transfer` `unseen_noref_annotated (key172, N=171)`: **`0.5546 -> 0.5547` (`+0.0001 [-0.0000, +0.0004]`, `+3/-1`, `T1 72->72`, `hit25 0.9123->0.9123`)**.
  - `casmi2017` `all (N=164)`: **`0.7389 -> 0.7389` (`+0.0000 [-0.0002, +0.0003]`, `T1 106->106`)**; `unseen_noref_annotated (N=16)`: `0.5578 -> 0.5573` (`-0.0005 [-0.0014, 0.0]`, `+0/-1`, `T1 6->6`).
  - Ready for merge to `main`.
