# Wave 27A — Joint Class 3 Virtual Scorer & Virtual-vs-DB Placer (`w27a-c3-joint-scorer-placer`)

**Verdict: `KEEP` (Phase 1 + Phase 2 Complete — Ready for Opus Pre-Merge Audit)**  
`0.0 CU` GPU spend · `0 MB` new assets (reuses shipped `$INPUTS/w24b_u2_tier01_rxns`) · `0.0 s` extra inference runtime · `0` lines in `stage.py` · `0` lines in `fusion.py` · `0` lines in `orth_anacross/prod_scorer.py` · `0` new `OptionSpec`s in `config.py` (stays `996` lines `< 1000`) · `0` CASMI reads · `0` `sealed_1_3` reads · `0` `final_slice_t1.txt` overlap · `0%` prior shrinkage.

## 1. Executive Summary & Super-Additive Tier-0 Breakthrough

Wave 26C (`w26c_t30 = 0.51623` OOF / `0.51606` prod; `w26c_t20 = 0.51686` OOF / `0.51669` prod) left `+0.03059` verified oracle headroom inside `w24b`'s already-scored Top-25 virtuals: `+0.01813` in virtual-vs-virtual ranking (`score_p2`) and `+0.01246` in virtual-vs-DB placement (`sufmax`).

Phase-1 error X-rays (`step1_parity_and_xray.py`) and strict double-nested 5-fold OOF sweeps (`regime_blind_oof`, `n_boot = 10,000`) uncovered a **super-additive synergy** between two clean, low-DOF, 100% **Tier-0** upgrades (requiring **zero lines outside `pipeline/isomer_rank/mass_vnp.py` + `mass_vnp_mode` choices in `pipeline/config.py`**):

1. **Arm A (`C1_centered_3a_only` — Scale-Preserving Centered Un-Collapsed Virtual Scorer):**
   - Replaces `mass_vnp.py`'s collapsed within-query z-score `z_cv2` (which gave `FIORA v2` only `5.2%` weight and amplified noise whenever a channel was flat) with **21 strictly non-negative linear weights** (`V2_U2_C1_STAGE2_WEIGHTS`) over scale-preserving centered individual channels `(x - mean_q(x)) / physical_scale` (`c_cv2, c_rk_mean, c_g2_ent, c_g2_cos, c_fi_ent, c_fi_cos, c_fl1, c_fl2, c_w13_h2, c_w13_h1, c_ana, c_ppm`) plus the 9 clean route/parent features.
   - Lifts standalone Top-25 virtual reranking OOF MRR by **`+0.01045`** on `3a` (`0.35533 -> 0.36578`) and **`+0.00442`** on `3b` (`0.24627 -> 0.25069`), with **half the train-val gap** of W24B (`+0.0041` vs `+0.0076`), crushing monotone XGBoost (`-0.017` MRR worse, `+0.021..+0.029` gap).
   - Alone on fixed `w26c_t20`: **`+0.00079`** (`0.51686 -> 0.51765`, `H_top1 = 0`).
2. **Arm B (`sufmax_v2` — Tier-0 Matched `GLACIER+FIORA` + Self-Confidence Gap `gap_p2`):**
   - Adds two strictly monotone Tier-0 placement upgrades using signals **already passed to `mass_vnp.py`**:
     - **Matched forward-model reinforcement** `s_m = comb_v2_fiora + 0.5*(g2_hybrid/0.10) + 0.5*(fiora_hybrid/0.10)` applied identically to **both** virtual and DB inside `_compute_suffix_max_guarded` (`t0_gf05`), while strictly preserving `NaN` protection on `deep_reach` novel DB slots.
     - **Rank-1 virtual self-confidence bonus** `+a_gap * min(max(0, score_p2(v0) - score_p2(v1)), 8.0)` (optionally `+a_np * log1p(n_par_t0 + n_par_t1)`) inside the Rank-1 gate (`r1_lib_gate = 0.60`), separating true Class-3 `v0` outliers (median gap `+2.41`) from in-DB decoy pools (median gap `+0.54`, `AUC = 0.7839`).
   - Alone on old `w24b` scorer: **`+0.00118`** (`0.51686 -> 0.51804`, `H_top1 = 0`, `Ev/TB/C1/C2B = +0.00000`).
3. **Arm C (Joint `Arm A + Arm B` — Super-Additive Synergy, Smashing `0.520`!):**
   - Together, **strict double-nested 5-fold OOF (`ArmC_T0_OOF_unbuf`)** achieves **`m7 = 0.52009`** (**`+0.00323`** vs `w26c_t20`, **`+0.00386`** vs `w26c_t30`, **`+0.00749`** vs `w24b K1`, **`+0.01302`** vs `base_0501_w22b` — **64% more than the sum of Arm A + Arm B alone!**), with **`H_top1 = 0/8,000`**, `Ev = +0.00002`, `TB = +0.00000`, `C1 = +0.00000`, `C2B = +0.00075`, and `+0.02860` / `+0.03722` real `NP-637` 3A/3B lifts above `w26c_t20` (positive on all 3 cohorts).
   - **Pure Tier-0 strictly dominates Tier-1 (`F7-AnaCross` DB cache):** `0.52009` vs `0.51959` (`+0.00050` higher `m7`, `+0.01050` higher `NP3A`, `+0.01633` higher `NP3B`, zero DB-side `anacross` exposure risk, zero edits outside `mass_vnp.py`).

## 2. Production-Interface Audit & Phase-2 Wiring

Audited `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py` (lines 2377–2426), and `pipeline/isomer_rank/mass_vnp.py`:
- **DB-side signals ALREADY passed into `apply_mass_vnp_post_stage` (`0` lines in `stage.py`/`fusion.py`):**
  - `cv2_new_sp_short` (`comb_v2_fiora`), `per_ckpt_cos`, `raw_ranker_cos_before_flare`, **`raw_glacier_before_iceberg` (`g2_hybrid`)**, **`raw_fiora_v2_short` (`fiora_hybrid`)**, `raw_fl_v1_short`, `raw_fl_v2_short`, `raw_ice_short`, `library` (`lib_max`), `spec`, `col`, and `ranked`.
- **Wired in `pipeline/isomer_rank/mass_vnp.py` + `pipeline/config.py` (4 opt-in `mass_vnp_mode` choices, 5 opt-in profiles):**
  - `_glacier_score_virtuals(..., return_components=True)` returns `(g2_hybrid, g2_cos, g2_ent)` from already-computed scan similarities at `0.0 s` extra cost (`return_components=False` preserves bit-exact legacy return).
  - FIORA extracts `fiora_entropy` and `fiora_cosine` directly from `score_candidate_queries` at `0.0 s` extra cost.
  - `build_runtime_db_anchors` attaches `key_to_g2` and `key_to_fiora` onto `anchors[mi]` (preserving exact 2-tuple return `(anchors, key_to_cv2)`).
  - Pure `score_stage2_c1_centered(...)` + `_combine_matched_neural(...)` + backward-compatible `place_mass_vnp_sufmax(...)`.
  - **4 Opt-In Modes & 5 Profiles** (all reusing shipped `$INPUTS/w24b_u2_tier01_rxns`):
    1. `v2_u2_c1_sufmax2_flag` -> `w27a_0506_libguard_mvnp_c1_sufmax2_flag` (Primary Flagship, `+0.875` cliff buffer: `t0_gf05`, `a_gap=0.3, a_np=0.0, tau1=3.0`)
    2. `v2_u2_c1_sufmax2_frnt` -> `w27a_0506_libguard_mvnp_c1_sufmax2_frnt` & clean hedge `w27a_0501_mvnp_c1_sufmax2_frnt` (Full Frontier, `+0.50` cliff buffer: `t0_gf05`, `a_gap=0.3, a_np=0.5, tau1=3.0`)
    3. `v2_u2_c1_sufmax2_t275` -> `w27a_0506_libguard_mvnp_c1_sufmax2_t275` (High Frontier, `+0.25` cliff buffer: `t0_gf05`, `a_gap=0.3, a_np=0.5, tau1=2.75`)
    4. `v2_u2_c1_sufmax2_k1` -> `w27a_0506_libguard_mvnp_c1_sufmax2_k1` (Strict `KEEP1` Twin, `allow_rank1=False`, unconditional `H_top1 == 0`)

## 3. Definitive `n_boot = 10,000` Paired Cluster Bootstrap Results (`base_0501_w22b`, `regime_blind_oof`)

Exact `0.00000` baseline parity verified: `base_0501_w22b = 0.50707`, `w24b K1 = 0.51260`, `w26c_t30 OOF = 0.51623` (`Prod = 0.51606`), `w26c_t20 OOF = 0.51686` (`Prod = 0.51669`), `w26c_k1 OOF = 0.51405` (`Prod = 0.51388`).

| Policy / Mode | Tier | Protocol | `m7` | `Δ vs t30` [95% CI] | `Δ vs t20` [95% CI] | `Δ m6 vs t20` [95% CI] | `Ev` / `TB` / `C1` (vs t20) | `C2A` / `C2B` / `C3A` / `C3B` | `NP-637 Δ3A / Δ3B` (vs t20) | `H_top1` | Cliff Buf | Gates |
|---|---|---|---:|---|---|---|---|---|---|---:|---:|---|
| `ArmA_C1_w26c_t20` | T0 | OOF scorer | 0.51765 | +0.00142 `[-.00011,+.00233]` | +0.00079 `[-.00021,+.00127]` | +0.00092 `[-.00025,+.00144]` | -.00001 / +.00000 / +.00000 | +.00003 / +.00096 / +.00313 / +.00065 | +.00058 / +.00061 | 0 | +0.25 | CI |
| `ArmB_T0_gap_OOF` | T0 | Nested OOF | 0.51804 | +0.00181 `[+.00052,+.00540]` | +0.00118 `[+.00000,+.00436]` | +0.00146 `[+.00000,+.00539]` | +.00000 / +.00000 / +.00000 | +.00000 / +.00000 / +.00471 / +.00292 | +.01795 / +.01962 | 0 | OOF | CI=0 |
| `ArmB_T1_ana050_gf05_OOF` | T1 | Nested OOF | 0.51788 | +0.00165 `[+.00060,+.00473]` | +0.00102 `[+.00024,+.00367]` | +0.00135 `[+.00044,+.00461]` | +.00000 / +.00000 / +.00000 | -.00025 / +.00010 / +.00487 / +.00213 | +.00749 / +.00876 | 0 | OOF | PASS |
| **`ArmC_T0_OOF_unbuf`** | **T0** | **2×Nested OOF** | **0.52009** | **+0.00386** `[+.00209,+.00784]` | **+0.00323** `[+.00161,+.00687]` | **+0.00400** `[+.00203,+.00861]` | **+.00002 / +.00000 / +.00000** | -.00011 / **+.00075** / **+.01435** / **+.00524** | **+.02860 / +.03722** | **0** | OOF | **PASS** |
| `ArmC_T1_OOF_unbuf` | T1 | 2×Nested OOF | 0.51959 | +0.00336 `[+.00152,+.00699]` | +0.00273 `[+.00108,+.00591]` | +0.00329 `[+.00130,+.00728]` | -.00001 / +.00000 / +.00000 | +.00007 / +.00120 / +.01083 / +.00507 | +.01810 / +.02089 | 0 | OOF | PASS |
| **`v2_u2_c1_sufmax2_flag` (OOF)** | **T0** | **OOF+Frozen** | **0.51936** | **+0.00313** `[+.00108,+.00594]` | **+0.00250** `[+.00052,+.00492]` | **+0.00306** `[+.00066,+.00610]` | -.00001 / +.00000 / +.00000 | +.00003 / **+.00046** / +.01066 / +.00445 | +.01262 / +.01722 | **0** | **+0.88** | **PASS** |
| **`v2_u2_c1_sufmax2_frnt` (OOF)** | **T0** | **OOF+Frozen** | **0.51965** | **+0.00342** `[+.00155,+.00676]` | **+0.00279** `[+.00109,+.00578]` | **+0.00342** `[+.00136,+.00716]` | -.00001 / +.00000 / +.00000 | +.00003 / **+.00046** / +.01229 / +.00445 | **+.02448 / +.03449** | **0** | **+0.50** | **PASS** |
| **`v2_u2_c1_sufmax2_t275` (OOF)** | **T0** | **OOF+Frozen** | **0.51980** | **+0.00357** `[+.00182,+.00716]` | **+0.00294** `[+.00132,+.00615]` | **+0.00360** `[+.00165,+.00761]` | -.00001 / +.00000 / +.00000 | +.00003 / **+.00046** / +.01310 / +.00445 | **+.02762 / +.04103** | **0** | **+0.25** | **PASS** |
| **`v2_u2_c1_sufmax2_flag` (PROD)** | **T0** | **Literal Prod** | **0.51930** | **+0.00324** `[+.00105,+.00595]` | **+0.00261** `[+.00047,+.00490]` | **+0.00317** `[+.00059,+.00606]` | **+.00000 / +.00000 / +.00000** | +.00005 / **+.00063** / +.01089 / +.00470 | +.01435 / +.01973 | **0** | **+0.88** | **PASS** |
| **`v2_u2_c1_sufmax2_frnt` (PROD)** | **T0** | **Literal Prod** | **0.51930** | **+0.00324** `[+.00105,+.00595]` | **+0.00261** `[+.00047,+.00490]` | **+0.00317** `[+.00059,+.00606]` | **+.00000 / +.00000 / +.00000** | +.00005 / **+.00063** / +.01089 / +.00470 | **+.02543 / +.03622** | **0** | **+0.50** | **PASS** |
| **`v2_u2_c1_sufmax2_t275` (PROD)** | **T0** | **Literal Prod** | **0.51973** | **+0.00367** `[+.00186,+.00712]` | **+0.00304** `[+.00130,+.00612]` | **+0.00371** `[+.00162,+.00754]` | **+.00000 / +.00000 / +.00000** | +.00005 / **+.00063** / +.01334 / +.00470 | **+.02857 / +.04172** | **0** | **+0.25** | **PASS** |
| **`v2_u2_c1_sufmax2_k1` (PROD vs k1)** | **T0** | **Literal Prod** | **0.51478** | **+0.00090** `[+.00005,+.00127]` | **+0.00090** `[+.00005,+.00127]` | **+0.00112** `[+.00009,+.00157]` | **+.00000 / +.00000 / +.00000** | +.00005 / -.00018 / +.00409 / +.00183 | +.00626 / +.00948 | **0** | `KEEP1` | **Strict** |

- **Cross-baseline `base_0501` (without `w22b`, `n_boot = 10,000`):** identical lifts and `H_top1 = 0`: `ArmC_T0_OOF_unbuf` `0.51592` (`+0.00386 / +0.00323`), `flag` `0.51519` (`+0.00313 / +0.00250`), `frnt` `0.51548` (`+0.00342 / +0.00279`), `t275` `0.51562` (`+0.00357 / +0.00294`).
- **Real `NP-637` per-cohort lifts (ALL strictly positive across all 3 cohorts, ON TOP of `w26c_t20`):**
  - `frnt` (PROD): 3A Enveda `+0.04177`, GNPS `+0.02236`, TIMS `+0.01589`; 3B Enveda `+0.05216`, GNPS `+0.03277`, TIMS `+0.04519`.
  - `t275` (PROD): 3A Enveda `+0.04177`, GNPS `+0.02621`, TIMS `+0.01589`; 3B Enveda `+0.07438`, GNPS `+0.03502`, TIMS `+0.04519`.
  - `flag` (PROD): 3A Enveda `+0.01426`, GNPS `+0.01433`, TIMS `+0.01589`; 3B Enveda `+0.01769`, GNPS `+0.01951`, TIMS `+0.04519`.

## 4. Phase-2 Verification (E2E `0 / 8,000` Parity + Live Pure-RDKit `stage.py` Smokes)

1. **Exact E2E Production Scorer + Placement Parity (`check_prod_w27a_parity.py` -> `prod_w27a_parity_report.json`):**
   - `MV.score_stage2_c1_centered` vs Phase-1: `max_abs_diff < 1e-12`, `0` query order diffs across `base`, `3a`, `3b`.
   - **`0 / 8,000` placement mismatches** (and `0` NP-637 3A/3B mismatches) across **ALL 9 modes** (`4` new W27A modes + `3` legacy W26C modes + `2` legacy W24B modes) under **BOTH** `regime_blind_oof` AND frozen-mean production scoring!
   - Exact 5-decimal match to `phase1_10k_bootstrap_report.json` (`0.00000` diff on `flag`, `frnt`, `t275`, and all 10k bootstrap CIs).
2. **Live 2-Molecule Pure-RDKit `stage.py` Smokes (`run_live_smoke_pure_rdkit.py` -> `live_smoke_pure_rdkit_summary.json`, `MASS_SPEC_DISABLE_FAST_CHEM=1`, 5 jobs):**
   - **OFF parity vs `main` (`w22b_0501_libguard`):** **`all_equal = True`, `max_abs_diff = 0.0`**.
   - **Live `A_noref` Enveda (`w27a_0506_libguard_mvnp_c1_sufmax2_frnt`):** Rescued `ev-9e90a5499f0f0c88` from `rank = null` (`rr = 0.0`) to **Rank 1 (`rr = 1.0`, `source = mass_vnp`)**, raising 2-mol MRR `0.25 -> 0.75` (`ev-094a8dcf313cf975` untouched at Rank 2). Live `c1_channel_health`: `50/50` finite on `g2_cos`, `g2_ent`, `fiora_entropy`, `fiora_cosine`, `score_p2`; `47/50` DB `t0_gf05` (exact 3 `deep_reach` novels protected); `r1_gap_p2_max = 4.8667`; `errors = 0`.
   - **Live `A_noref` Enveda (`w27a_0506_libguard_mvnp_c1_sufmax2_k1`):** Rescued `ev-9e90a5499f0f0c88` to **Rank 2 (`rr = 0.5`)** with **`rank1_locked_verified = True`** (`0.25 -> 0.50` MRR, `errors = 0`).
   - **Live Kaggle Batch `commit_selftest` (`KAGGLE_KERNEL_RUN_TYPE=Batch`, `w27a_0506_libguard_mvnp_c1_sufmax2_frnt`):** `triggered = True`, `c1_scorer_enabled = True`, `sufmax_enabled = True`, `u2_enabled = True`, `50/50` finite C1 channels, `49/50` DB `t0_gf05`, **`8/8` models reused**, `errors = 0`, **`output_discarded_unchanged = True`**.
3. **Unit & Full Test Suite:** `pipeline/tests/test_w27a_c1_sufmax2.py` + `scripts/run_tests.sh full` PASS (`0` failures).
