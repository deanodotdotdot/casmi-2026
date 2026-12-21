# Wave 26C — Monotone Suffix-Maximum Two-Pointer Class 3 Placement (`w26c-c3-tail-placement`)

**Verdict: `KEEP`** (`0.0 CU` GPU spend, `0 MB` new assets, `0.0 s` extra inference runtime, `0` new `OptionSpec`s in `pipeline/config.py` [996 lines], `0` lines changed in `pipeline/isomer_rank/stage.py`, `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` overlap).

## 1. Hypothesis & First-Principles Mechanism

Wave 24B (`w24b_u2`) already scores Top-25 virtual natural products per eligible query (`lib_max < 0.80`) with the full 8-model Stage-2 neural verifier (`ens4 + GLACIER v2 + FIORA v2 + FLARE v1/v2 + W13-C1 + F7-AnaCross`), yet only inserts up to `k2=2, k3=1` candidates at Ranks 2–3 when `s_neural_virt - db_n[slot] >= 3.0`, discarding Ranks 4–25 of the scored virtual pool.

Phase-1 X-ray diagnostics (`step1_oracle_and_diagnostics.py`, `step1b_xray_harm_vs_rescue.py`) revealed why naive tail placement (`vn - db_n[slot] >= tau_tail`) failed (`0/210` configs passed `Enveda/TIMS/C1` gates) and why old `cal_r1` (`v0_n - db_n[0] >= tau1`) suffered `H_top1 = 27–30/8,000` and `TIMS = -0.00099` up to `tau1 = 5.0`:

- DB Top-25 is ordered by total score (`spectral + prior + formula + BDN`), not monotonically by `db_n` (`sp_cv2_fiora`). Comparing a virtual candidate only to `db_n[slot]` allows a weaker virtual (`vn < max(db_n)`) to jump ahead of a low-`db_n`/high-prior DB candidate and displace a much stronger DB match sitting lower down.
- Replacing `db_n[i]` with the monotone suffix maximum `d_suffix_max[i] = max_{m >= i, finite} db_n[m]` (preserving `NaN` on slots where `db_n[i]` itself is `NaN`, so `deep_reach` novels at Ranks 4–10 are never cheaply displaced) fixes both problems in ~15 lines of pure Python:
  1. **Rank 1 (`d_suffix_max[0] == dmax`)**: `v0_n - dmax >= tau1` with `lib_max < 0.60` yields **`H_top1 == 0/8,000`, `Enveda = +0.00000`, `TIMS = +0.00000`, `Class 1 = +0.00000`** all the way down to `tau1 = 2.0` (first non-zero `H_top1` occurs only at `tau1 = 1.5`: `8/8,000`).
  2. **Ranks 2–25 (Order-Preserving Two-Pointer Merge)**: Walks DB `di = 1..24` and `elig` (`score_p2` descending, `k_max = 25`) simultaneously, inserting `elig[vi]` ahead of `db[di]` iff `vn - d_suffix_max[di] >= delta(di)` (`delta_r2 = 2.0` at `di == 1`, `delta_tail = 0.5` at `di >= 2`). Preserves both DB relative order and `score_p2` virtual order, eliminates **100% of TIMS Bench harm (`0` obs moved)**, leaves only **1 Enveda obs** moved (Class 2B Rank `17 -> 24`, `Ev_m7 = -0.00008`), and **doubles Class 3A/3B Top-25 rescues (`120 -> 245`)**.

## 2. Exact Baseline Parity & Oracle Headroom (`base_0501_w22b`, `regime_blind_oof`)

- Baseline parity verified to `0.00000`: `base_0501_w22b = 0.50707`, `w24b KEEP1 = 0.51260`, `w24b cal_r1 nested OOF = 0.51293`, `w24b cal_r1 fixed = 0.51416`.
- Theoretical `score_p2`-ordered oracle headroom above `w24b KEEP1` (`lib_max < 0.80`): `+0.00699` (`0.51959`) under `KEEP1`, and `+0.01655` (`0.52915`, `+0.01499` above `cal_r1 fixed`) with Rank 1 unlocked (`NP-637` headroom: `+0.08359` 3A / `+0.09086` 3B KEEP1; `+0.19369` 3A / `+0.20780` 3B R1-unlocked).

## 3. Coupled `boardsim_ac dev_2_3` Results (`n_boot = 10,000`, `base_0501_w22b`)

All results pass 100% of Keep Gates (`m7` and `m6_sub1` 95% CIs wholly `> 0`, `Enveda >= -0.0002` vs both `w24b` and `base`, `TIMS Bench = +0.00000`, `Class 1 >= -0.0002`, `H_top1 = 0.000000`, positive real `NP-637` 3A & 3B on all 3 cohorts).

### A. Strict Nested 5-Fold OOF & Frozen Operating Points (`regime_blind_oof`, `phase1_10k_bootstrap_report.json`)

| Policy | Protocol | `m7` | `Δ vs w24b K1` [95% CI] | `Δ vs calR1 OOF` [95% CI] | `Δ vs calR1 Fix` [95% CI] | `Δ m6 vs K1` [95% CI] | `Ev` / `TB` / `C1` (vs K1) | `C2A` / `C2B` / `C3A` / `C3B` | `NP-637` `Δ3A` / `Δ3B` | `H_top1` |
|---|---|---:|---|---|---|---|---|---|---|---:|
| `UNIFIED_3param_OOF_ge3` (`tau1>=3`) | Strict Nested OOF | 0.51603 | +0.00343 `[+.00154, +.00599]` | +0.00309 `[+.00131, +.00579]` | +0.00187 `[+.00072, +.00378]` | +0.00326 `[+.00157, +.00558]` | `-0.00008` / `+0.00000` / `-0.00011` | `+0.00265` / `-0.00008` / `+0.00931` / `+0.00544` | +0.04238 / +0.04952 | 0.00000 |
| `UNIFIED_3param_OOF_ge2` (`tau1>=2`) | Strict Nested OOF | 0.51666 | +0.00406 `[+.00199, +.00694]` | +0.00372 `[+.00177, +.00679]` | +0.00250 `[+.00113, +.00488]` | +0.00404 `[+.00205, +.00688]` | `-0.00008` / `+0.00000` / `-0.00011` | `+0.00265` / `-0.00008` / `+0.01203` / `+0.00669` | +0.04552 / +0.05266 | 0.00000 |
| `K1_2param_twoptr_OOF` (KEEP1) | Strict Nested OOF | 0.51385 | +0.00125 `[+.00027, +.00378]` | +0.00092 `[-.00009, +.00368]` | -0.00031 `[-.00238, +.00281]` | +0.00155 `[+.00045, +.00461]` | `-0.00008` / `+0.00000` / `-0.00011` | `+0.00038` / `-0.00321` / `+0.00524` / `+0.00544` | +0.03296 / +0.04088 | 0.00000 |
| `v2_u2_sufmax_cal_r1_t30` (`t3, d2=2, dt=.5`) | Frozen OOF | 0.51623 | +0.00363 `[+.00169, +.00618]` | +0.00329 `[+.00150, +.00596]` | +0.00207 `[+.00086, +.00396]` | +0.00343 `[+.00168, +.00574]` | `-0.00008` / `+0.00000` / `-0.00011` | `+0.00265` / **`+0.00148`** / `+0.00915` / `+0.00544` | +0.03846 / +0.04416 | 0.00000 |
| `v2_u2_sufmax_cal_r1_t20` (`t2, d2=2, dt=.5`) | Frozen OOF | 0.51686 | +0.00426 `[+.00216, +.00711]` | +0.00392 `[+.00195, +.00695]` | +0.00270 `[+.00129, +.00508]` | +0.00421 `[+.00218, +.00705]` | `-0.00008` / `+0.00000` / `-0.00011` | `+0.00265` / **`+0.00148`** / `+0.01187` / `+0.00669` | +0.04238 / +0.04965 | 0.00000 |
| `v2_u2_sufmax_k1` (`d2=2, dt=.5`, KEEP1) | Frozen OOF | 0.51405 | +0.00145 `[+.00048, +.00396]` | +0.00112 `[+.00013, +.00387]` | -0.00011 `[-.00219, +.00300]` | +0.00172 `[+.00061, +.00478]` | `-0.00008` / `+0.00000` / `-0.00011` | `+0.00038` / `-0.00164` / `+0.00508` / `+0.00544` | +0.02904 / +0.03552 | 0.00000 |

### B. Frozen-Mean Production Weights Replay (`MV.V2_U2_STAGE2_WEIGHTS`, `prod_w26c_parity_report.json`)

Literal `pipeline/isomer_rank/mass_vnp.py` achieved **`0 / 8,000` placement mismatches** across all 3 new modes and both legacy W24B modes on both `regime_blind_oof` and frozen production weights:

| Production Mode | `m7` (Frozen Prod) | `Δ vs w24b K1` [95% CI] | `Δ vs w24b calR1` [95% CI] | `Ev` / `TB` / `C1` | `C2A` / `C2B` / `C3A` / `C3B` | `NP-637` `Δ3A` / `Δ3B` | `H_top1` |
|---|---:|---|---|---|---|---|---:|
| `v2_u2_k1_r2r3_t30_k25` (W24B ref) | 0.51238 | — | -0.00153 | — | — | — | 0.00000 |
| `v2_u2_cal_r1_r2r3_t30_k25` (W24B ref) | 0.51391 | +0.00153 `[+.00010, +.00343]` | — | +0.00000 / +0.00000 / +0.00000 | +0.00227 / +0.00156 / +0.00190 / -0.00028 | +0.00392 / +0.00157 | 0.00000 |
| **`v2_u2_sufmax_cal_r1_t30`** | **0.51606** | **+0.00368** `[+.00166, +.00616]` | **+0.00215** `[+.00083, +.00389]` | `-0.00008` / `+0.00000` / `-0.00008` | `+0.00269` / **`+0.00157`** / `+0.00927` / `+0.00538` | **+0.03771** / **+0.04373** | **0.00000** |
| **`v2_u2_sufmax_cal_r1_t20`** | **0.51669** | **+0.00431** `[+.00214, +.00708]` | **+0.00278** `[+.00124, +.00498]` | `-0.00008` / `+0.00000` / `-0.00008` | `+0.00269` / **`+0.00157`** / `+0.01199` / `+0.00663` | **+0.04164** / **+0.04922** | **0.00000** |
| **`v2_u2_sufmax_k1`** | **0.51388** | **+0.00150** `[+.00052, +.00388]` | -0.00003 `[-.00210, +.00292]` | `-0.00008` / `+0.00000` / `-0.00008` | `+0.00042` / `-0.00155` / `+0.00520` / `+0.00538` | **+0.02908** / **+0.03588** | **0.00000** |

Cross-baseline robustness on `base_0501` (without `w22b`): identical lifts (`+0.00362` for `t30`, `+0.00426` for `t20`, `+0.00145` for `k1`; `TB = +0.00000`, `Ev = -0.00008`, `C1 = -0.00011`, `H_top1 = 0.00000`).

## 4. Production Wiring & Live Pure-RDKit `stage.py` Smokes

- **New opt-in modes** (`pipeline/isomer_rank/mass_vnp.py`, choices added to `pipeline/config.py` line 262, `0` new `OptionSpec`s, `996` lines total, `0` lines changed in `stage.py`, reusing shipped `$INPUTS/w24b_u2_tier01_rxns`):
  - `v2_u2_sufmax_cal_r1_t30` -> `pipeline/profiles/w26c_0506_libguard_mvnp_v2_u2_sufmax_calr1.json` (primary flagship) & `pipeline/profiles/w26c_0501_mvnp_v2_u2_sufmax_calr1.json` (clean hedge without `w22b`)
  - `v2_u2_sufmax_cal_r1_t20` -> `pipeline/profiles/w26c_0506_libguard_mvnp_v2_u2_sufmax_t20.json` (full zero-harm frontier)
  - `v2_u2_sufmax_k1` -> `pipeline/profiles/w26c_0506_libguard_mvnp_v2_u2_sufmax_k1.json` (strict `KEEP1` twin)
- **Live 2-mol pure-RDKit `stage.py` smokes** (`MASS_SPEC_DISABLE_FAST_CHEM=1`, 5 runs, `live_smoke_pure_rdkit_summary.json`):
  - `OFF` parity vs `main`: `all_equal = True`, `max_abs_diff = 0.0` (`200` rows).
  - Live `A_noref` Enveda rescues: `base_off` MRR `0.25` -> `sufmax_calr1` **MRR `0.75`** (`ev-9e90a5499f0f0c88` Rank 1, `inserted=8`, `r1=1, r2=3, tail=4`, `errors=0`) and `sufmax_k1` **MRR `0.50`** (`ev-9e90a5499f0f0c88` Rank 2, `rank1_locked_verified=True`, `errors=0`).
  - Live `KAGGLE_KERNEL_RUN_TYPE=Batch` `commit_selftest` PASS: `triggered=True`, `u2_enabled=True`, `sufmax_enabled=True`, `n_rxns=109`, `n_tier2_parents=0`, `n_mol_errors=0`, `8/8` models reused, `output_discarded_unchanged=True`.
- **No new `build/` files required** at merge (reuses read-only `/home/dean/mass-spec/build/w24b_u2_tier01_rxns/`).

## 5. Proposed Integrator Updates at Merge

Propose adding the `w26c_0506_libguard_mvnp_v2_u2_sufmax_*` opt-in profiles and Phase-1/2 `boardsim_ac dev_2_3` readings to `pipeline/CURRENT.md` and `pipeline/HISTORY.md` once merged by the integrator.
