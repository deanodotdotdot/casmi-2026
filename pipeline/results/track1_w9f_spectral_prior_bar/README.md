# W9-F Track 1 Kill-Test: Spectral-Plausibility Prior Bar & Soft Cap (Idea #53)

- **Branch:** `exp-w9f-spectral-prior-bar` (base `main` at `ab8d78da`)
- **Date:** 2026-12-03
- **Compute / Reads:** `0` GPU CUs (CPU-only), `0` CASMI reads, `0` production files modified
- **Incremental Baseline:** `wave_d_s4_t1a_v2_t1c` (cube baseline `wave_d_s4_t1a`)
- **Overall Verdict:** **`DROP`** across all three sub-ideas (**#53a**, **#53b**, **#53c**)

## Executive Summary

We kill-tested three post-shortlist database/vendor prior bars and caps on top of `wave_d_s4_t1a_v2_t1c` across `dev04` (`noref`, `twins`, `nolib`, `N = 3,370`, 10,000-rep paired bootstrap 95% CIs), holding `lambda = 0.0143` (`pop`), pre-shortlist selection (`shortlist = 100`, `npflag_before_shortlist`, `npobt_before_shortlist`), and `t1a_v2` library promotion tiers strictly invariant:

1. **#53a (Spectral-disagreement bar on annotated/vendor prior `class_term + npflag + npobt`):** **`DROP`**.
   - Strict 5-fold OOF optimizing `dev_0_4 noref` selects **`baseline` on 5/5 folds** (`+0.0000`).
   - Strict 5-fold OOF optimizing `dev_pubchem_only noref` (subject to real-NP non-harm on training folds; folds `0,1,4 -> 53a_hinge_tau8_sc2`, `2 -> 53a_exp_tau6_sc4`, `3 -> 53a_hinge_tau6_sc4`) yields **`dev_pubchem_only noref = +0.0002 [-0.0003, +0.0007]`**, **`np_0_4 noref = -0.0005 [-0.0011, -0.0001]`**, **`enveda_0_4 noref = +0.0000`**, **`np_0_4 twins = -0.0004 [-0.0011, -0.0000]`**, **`dev_0_4 noref = -0.0002 [-0.0006, +0.0002]`**, **`np_non_obt noref = -0.0004 [-0.0011, +0.0000]`**, **`pseudo_pubchem_only = +0.0012 [+0.0004, +0.0024]`**, **`pseudo_non_obt = -0.0002 [-0.0004, -0.0000]`**.
   - Real `gap` massively beats its matched shuffled-`gap` negative control (`dev_0_4 = -0.0792`, `dev_pubchem_only = -0.0606`), proving `gap` is a genuine spectral-plausibility signal, but decaying excess annotated prior at `gap > tau` still fails the Keep Gate (`cond_trigger = False`, `cond_dev_nr = False`) because the `5–10%` of hard annotated NP answers with `gap > 3–4.5` rely on the database prior to rescue them from spectral decoys (`+0/-7` on `np_0_4`).
2. **#53b (Near-tie bar on `npobt = +1.10` vendor boost):** **`DROP`**.
   - Strict 5-fold OOF selects **`baseline` on 5/5 folds** under both `dev_0_4` and `dev_pubchem_only` objectives because every `(m, ramp)` point (`m in {0.5, 1.0, 2.0, 3.0}`, `step`, `linear_0_m`, `exp_after_m`) violates the real-NP non-harm guards (`np_0_4 noref` from `-0.0008` to `-0.0311`, `enveda_0_4 noref` from `-0.0011` to `-0.0434`, `np_0_4 twins` from `-0.0008` to `-0.0192`, `dev_0_4 noref` from `-0.0002` to `-0.0111`).
   - While `#53b` helps `np_non_obt` (`+0.0001` to `+0.0105`) and `pseudo_non_obt` (`+0.0007` to `+0.0259`), real `dev_pubchem_only` only moves `+0.0011` to `+0.0012` — and does **not** even beat its matched shuffled-`gap` negative control on `dev_pubchem_only` (`+0.0014` to `+0.0015`).
3. **#53c (Standalone `delta_max` prior-spread soft/hard cap):** **`DROP`**.
   - Strict 5-fold OOF selects **`baseline` on 5/5 folds** under both objectives because every `delta_max in {4.0, 5.5, 7.0, 8.5}` (`tanh` and `hard`) severely harms real natural products (`np_0_4 noref` `-0.0111` to `-0.0836`, `enveda_0_4 noref` `-0.0109` to `-0.1316`, `np_0_4 twins` `-0.0044` to `-0.0479`, `dev_0_4 noref` `-0.0036` to `-0.0451`, `np_non_obt noref` `-0.0021` to `-0.0284`).
   - Unlike Wave 2 ListNet (where Stage A spectral logits were calibrated jointly with Stage B `delta_max = 8.0`), `wave_d_s4_t1a_v2_t1c` (`combiner_v2`) was calibrated against the uncapped prior (median shortlist spread `8.72`, 90th pct `11.12`); capping it standalone trades massive real-NP losses (`-0.0147` to `-0.0593`) for `dev_pubchem_only` (`+0.0060` to `+0.0088`) and `pseudo_pubchem_only` (`+0.0391` to `+0.1049`).

---

## 1. Exact Baseline Parity & Diagnostics

- **Disabled parity (`max_abs_rr_diff` vs `wave_d_s4_t1a_v2_t1c` across `noref`/`twins`/`nolib`):**
  - `#53a` (`tau = inf`): **`0.0`**
  - `#53b` (`m = inf`): **`0.0`**
  - `#53c` (`delta_max = inf`): **`0.0`**
- **Shortlist diagnostics (`dev_0_4`, `3,358` molecules with non-empty shortlists):**
  - Molecules with `0` PubChem-only shortlist candidates: `2 / 3,358` (`0` in `np_0_4`); handled deterministically via `min_{j in shortlist(mol)} prior_db(j)`.
  - `prior` spread (`max - min` within shortlist) quantiles `[10%, 25%, 50%, 75%, 90%, 95%, 99%]`: `[5.50, 6.91, 8.72, 10.05, 11.12, 11.81, 13.22]`.
  - Answer `gap(c)` quantiles `[10%, 25%, 50%, 75%, 90%, 95%]`: `dev_pubchem_only = [0.00, 0.00, 0.00, 0.60, 2.50, 4.42]`, `np_0_4 = [0.00, 0.00, 0.00, 0.97, 2.80, 4.04]`.
  - Baseline `np_0_4 noref` MRR@25: real **`0.7181`**, `pseudo_pubchem_only` **`0.4066`**, `pseudo_non_obt` **`0.6351`**.

---

## 2. Strict 5-Fold OOF Selection Results (Paired vs `wave_d_s4_t1a_v2_t1c`)

All 8 OOF suites (`{53a, 53b, 53c, all53} × {dev_0_4, dev_pubchem_only}`) fail the Keep Gate (`KEEP_GATE = False`). Only `53a_oof_pubchem` (identical to `all53_oof_pubchem`) selects any non-baseline fold; the other 6 suites select `baseline` on `5/5` folds (`+0.0000`).

### `53a_oof_pubchem` / `all53_oof_pubchem` (`folds = [hinge_tau8_sc2, hinge_tau8_sc2, exp_tau6_sc4, hinge_tau6_sc4, hinge_tau8_sc2]`)

| Slice | `noref` Diff (95% CI) | `twins` Diff (95% CI) | `nolib` Diff (95% CI) |
|---|---|---|---|
| `dev_pubchem_only` (`n=501`) | `+0.0002 [-0.0003, +0.0007]` | `+0.0003 [-0.0002, +0.0008]` | `+0.0002 [-0.0003, +0.0007]` |
| `np_0_4` (`n=1,029`) | `-0.0005 [-0.0011, -0.0001]` | `-0.0004 [-0.0011, -0.0000]` | `-0.0005 [-0.0011, -0.0001]` |
| `enveda_0_4` (`n=168`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `timsbench` (`n=17`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_cho` (`n=717`) | `-0.0005 [-0.0014, -0.0000]` | `-0.0005 [-0.0014, -0.0000]` | `-0.0005 [-0.0014, -0.0000]` |
| `np_non_obt` (`n=275`) | `-0.0004 [-0.0011, +0.0000]` | `-0.0004 [-0.0011, +0.0000]` | `-0.0004 [-0.0011, +0.0000]` |
| `dev_0_4` (`n=3,370`) | `-0.0002 [-0.0006, +0.0002]` | `-0.0001 [-0.0005, +0.0003]` | `-0.0002 [-0.0006, +0.0002]` |
| `pseudo_pubchem_only` (`np_0_4`) | `+0.0012 [+0.0004, +0.0024]` | `+0.0004 [+0.0001, +0.0006]` | `+0.0012 [+0.0004, +0.0024]` |
| `pseudo_non_obt` (`np_0_4`) | `-0.0002 [-0.0004, -0.0000]` | `-0.0002 [-0.0004, -0.0000]` | `-0.0002 [-0.0004, -0.0000]` |
| Shuffled-`gap` control `dev_0_4` | `-0.0792 [-0.0873, -0.0713]` | `-0.0256 [-0.0308, -0.0204]` | `-0.0816 [-0.0899, -0.0733]` |
| Shuffled-`gap` control `dev_pubchem_only` | `-0.0606 [-0.0801, -0.0422]` | `-0.0117 [-0.0228, -0.0018]` | `-0.0599 [-0.0797, -0.0411]` |

---

## 3. Fixed-Grid Diagnostics (Separate from OOF, `noref` + `np_0_4 twins`, Paired vs `wave_d_s4_t1a_v2_t1c`)

Representative points across all 36 grid configs (full 36-config + 28-control JSON in [`exp53_prior_bar.json`](exp53_prior_bar.json)):

| Config | `dev_pubchem_only` `nr` | `np_0_4` `nr` | `enveda_0_4` `nr` | `np_0_4` `tw` | `np_non_obt` `nr` | `dev_0_4` `nr` | `pseudo_pubchem_only` `nr` | `pseudo_non_obt` `nr` | Shuffled ctrl `dev` / `pub` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `53a_exp_tau3_sc2` | `+0.0004` | `-0.0062` | `-0.0026` | `-0.0041` | `-0.0078` | `-0.0022` | `+0.0176` | `-0.0035` | `-0.0938` / `-0.0698` |
| `53a_exp_tau4.5_sc4` | `+0.0009` | `-0.0009` | `-0.0003` | `-0.0008` | `-0.0004` | `-0.0003` | `+0.0058` | `-0.0012` | `-0.0715` / `-0.0577` |
| `53a_exp_tau6_sc2` | `+0.0017` | `-0.0005` | `+0.0000` | `-0.0005` | `-0.0005` | `-0.0004` | `+0.0023` | `-0.0003` | `-0.0799` / `-0.0604` |
| `53a_exp_tau6_sc4` | `+0.0014` | `-0.0004` | `+0.0000` | `-0.0004` | `-0.0004` | `-0.0001` | `+0.0019` | `-0.0002` | `-0.0661` / `-0.0526` |
| `53a_hinge_tau6_sc4` | `+0.0013` | `-0.0005` | `+0.0000` | `-0.0004` | `-0.0004` | `-0.0002` | `+0.0019` | `-0.0002` | `-0.0829` / `-0.0621` |
| `53b_step_m0.5` | `+0.0012` | `-0.0246` | `-0.0395` | `-0.0143` | `+0.0099` | `-0.0089` | `+0.0153` | `+0.0203` | `-0.0144` / `+0.0015` |
| `53b_step_m3` | `+0.0012` | `-0.0029` | `-0.0015` | `-0.0024` | `+0.0001` | `-0.0002` | `+0.0045` | `+0.0014` | `-0.0122` / `+0.0015` |
| `53b_linear_0_m_m3` | `+0.0012` | `-0.0119` | `-0.0221` | `-0.0079` | `+0.0061` | `-0.0040` | `+0.0096` | `+0.0111` | `-0.0136` / `+0.0015` |
| `53b_exp_after_m_m3` | `+0.0011` | `-0.0008` | `-0.0011` | `-0.0008` | `+0.0002` | `-0.0002` | `+0.0024` | `+0.0007` | `-0.0092` / `+0.0014` |
| `53c_tanh_dmax4` | `-0.0108` | `-0.0593` | `-0.0973` | `-0.0355` | `-0.0168` | `-0.0295` | `+0.1047` | `-0.0091` | — |
| `53c_tanh_dmax7` | `+0.0060` | `-0.0241` | `-0.0405` | `-0.0140` | `-0.0040` | `-0.0088` | `+0.0523` | `+0.0006` | — |
| `53c_tanh_dmax8.5` | `+0.0088` | `-0.0147` | `-0.0278` | `-0.0087` | `-0.0021` | `-0.0036` | `+0.0391` | `+0.0019` | — |
| `53c_hard_dmax8.5` | `+0.0028` | `-0.0111` | `-0.0109` | `-0.0044` | `-0.0046` | `-0.0039` | `+0.0053` | `+0.0010` | — |

---

## 4. Official `judge.py cube --tier dev04` Records (vs `wave_d_s4_t1a` Cube Baseline)

Note: `wave_d_s4_t1a_v2_t1c` itself scores `np_0_4 noref = +0.0157 [+0.0104, +0.0215]` vs `wave_d_s4_t1a` (`judge_cube_dev04_t1a_v2_t1c_vs_t1a.json`). Every `#53` hook below scores **strictly lower** than `wave_d_s4_t1a_v2_t1c` on `np_0_4 noref`:

| Run | Logged? | `np_0_4` `noref` vs `t1a` | `dev_0_4` `noref` vs `t1a` | `dev_pubchem_only` `noref` vs `t1a` | Record |
|---|---|---:|---:|---:|---|
| `wave_d_s4_t1a_v2_t1c` (ref) | — | `+0.0157 [+0.0104, +0.0215]` | `+0.0074` | `+0.0020` | W9-D record |
| `53a_oof_pubchem` (best OOF) | **Yes** | `+0.0152 [+0.0099, +0.0210]` | `+0.0072` | `+0.0022` | [`judge_cube_dev04_53a_oof_pubchem_vs_t1a.json`](judge_cube_dev04_53a_oof_pubchem_vs_t1a.json) |
| `53a_exp_tau6_sc4` | `--no-log` | `+0.0153 [+0.0100, +0.0211]` | `+0.0073` | `+0.0034` | [`judge_cube_dev04_53a_exp_tau6_sc4_vs_t1a.json`](judge_cube_dev04_53a_exp_tau6_sc4_vs_t1a.json) |
| `53b_exp_m3` | `--no-log` | `+0.0149 [+0.0096, +0.0207]` | `+0.0072` | `+0.0031` | [`judge_cube_dev04_53b_exp_m3_vs_t1a.json`](judge_cube_dev04_53b_exp_m3_vs_t1a.json) |
| `53c_tanh_dmax85` | `--no-log` | `+0.0010 [-0.0072, +0.0091]` | `+0.0038` | `+0.0108` | [`judge_cube_dev04_53c_tanh_dmax85_vs_t1a.json`](judge_cube_dev04_53c_tanh_dmax85_vs_t1a.json) |

---

## 5. Proposed `pipeline/docs/graveyard.jsonl` Line (for Integrator)

```json
{"id":"w9f-spectral-prior-bar-03dec","date":"2026-12-03","track":"track1","idea":"Idea #53: Post-shortlist spectral-plausibility bar (#53a), near-tie npobt bar (#53b), and standalone delta_max prior-spread soft/hard cap (#53c) on wave_d_s4_t1a_v2_t1c","verdict":"DROP","evidence":"0-CU 5-fold OOF on dev04 vs wave_d_s4_t1a_v2_t1c (36 grid configs, 28 shuffled-gap controls, pseudo_pubchem_only + pseudo_non_obt counterfactuals): dev_0_4 OOF picks baseline on 5/5 folds for #53a, #53b, #53c, and combined (+0.0000); pubchem-guarded OOF picks baseline 5/5 for #53b/#53c and gives #53a dev_pubchem_only +0.0002 [-0.0003, +0.0007], np_0_4 -0.0005 [-0.0011, -0.0001], dev_0_4 -0.0002 [-0.0006, +0.0002], pseudo_pubchem_only +0.0012 [+0.0004, +0.0024] (beats shuffled-gap ctrl -0.0792/-0.0606 but fails gate); #53b hurts np_0_4 -0.0008..-0.0311 & enveda -0.0011..-0.0434 while failing shuffled-gap ctrl on dev_pubchem_only (+0.0011..+0.0012 vs +0.0014..+0.0015); #53c hurts np_0_4 -0.0111..-0.0836 & enveda -0.0109..-0.1316","why_failed":"On wave_d_s4_t1a_v2_t1c (combiner_v2), the uncapped prior (median shortlist spread 8.72) rescues the 5-10% of hard annotated NP answers with spectral gap > 3-4.5; any post-hoc decay/bar/cap on class_term+npflag+npobt trades real NP rescues away faster than it lifts real dev_pubchem_only","rule":"Do not add post-shortlist gap-based prior bars (#53a/#53b) or standalone delta_max prior caps (#53c) on top of combiner_v2 / wave_d_s4_t1a_v2_t1c; prior-scale compression only works when spectral weights are jointly refitted to match","ref":"pipeline/results/track1_w9f_spectral_prior_bar/README.md"}
```

## 6. Reproduce

```bash
.venv/bin/python -m pytest -q pipeline/tests/test_w9f_spectral_prior_bar.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/track1_w9f_spectral_prior_bar/run_kill_test.py
.venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 \
  --preset wave_d_s4_t1a --baseline wave_d_s4_t1a \
  --hook pipeline.results.track1_w9f_spectral_prior_bar.judge_hooks:hook_53a_oof_pubchem \
  --no-log
```
