# Wave 24B: Unsupervised U2 Natural-Product Reactions on Clean Tier-0/1 Parents (`w24b-u2-tier01-rxns`)

**Status:** **Phase-1 + Phase-2 + Phase-3 Production Wiring COMPLETE — ALL 12/12 Keep Gate suites PASS (`n_boot = 10,000`, `CI > 0`), `0 / 8,000` E2E placement mismatches, `0.0` pure-RDKit OFF parity, live `KAGGLE_KERNEL_RUN_TYPE=Batch` `commit_selftest PASS`** — ready for fresh read-only Opus Pre-Merge audit.

## Hypothesis & Design

Wave 23B (`w23b_mass_vnp_v3_reach`) combined `U1` (`+1.88M` Tier-2 PubMed/NP parents) with `U2` (`+42` strictly unsupervised NP reactions = `109` total reactions) and failed Keep Gates (`Enveda -0.00345`, `Class 1 -0.00042`, `Class 2A -0.00144`) because noisy Tier-2 PubMed parents injected false high-`s_neural` decoys.

Wave 24B isolates **`U2` alone (`+42` unsupervised NP reactions, `109` total reactions) on `w20c`'s proven clean `1,113,305` Tier-0/1 Bioactive parents — ZERO Tier-2 parents (`n_tier2_parents = 0`)**:

- **Zero Tier-2 PubMed parents:** `clean_parents.parquet` (`38.33 MiB`), `lib_consensus.npz` (`110.79 MiB`), and `cascades_2step.json` (`0.09 MiB`, Top-20) are byte-exact copies of shipped `w20c`.
- **Top-35 / Top-50 cascade expansion rejected at `0.0 CU`:** In W23B's `u2_cascades_top50_report.json`, expanding Top-20 to Top-35 cascades (`U2b_m35_42_casc35`) added `+55.6` candidates/mol for `0` Class 3B R@25 gain and lowered 3B MRR (`0.1991 -> 0.1976`). Keeping Top-20 preserves speed and precision.
- **Asset bundle size (`phase1_asset_size_measured.json`):** `149.25 MiB` (`+16,888 B` vs `w20c`'s `149.23 MiB`, well under `< 175 MiB`), `42/42` U2 SMIRKS verified under pure RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`), `0` `final_slice_t1.txt` overlap, `0` CASMI reads.
- **Production code diff:** Minimal, fail-closed `use_u2: bool = False` flag in `pipeline/isomer_rank/mass_vnp.py` (`OFF`, `v1`, and `v2` bit-exact untouched; `pipeline/isomer_rank/stage.py` = 0 lines changed; `pipeline/config.py` = 996 lines, 0 lines changed).

## Phase-1 Stage-1 Results (`phase1_stage1_prod_report.json`, `boardsim_ac dev_2_3`, `n = 1,175`)

Exact production enumeration (`use_u2=True` on `prod_assets_v2_u2/`, strict 5-fold OOF with 14 non-negative features, `regime_blind_3a` weights, `max_surviving_3b_parent_tanimoto = 0.719512 < 0.72`):

- **Fast Kill Gate (`>= +2.0%` rel Stage-1 R@25 vs `w20c_5b`):** **PASS** (`+4.38%` 3A, `+6.87%` 3B regime-blind).
- **Candidate budget:** `2,905.6` cands/mol (3A) / `2,898.5` (3B) = `1.1115x` `w20c_5b` (`4.00 h` projected Kaggle `2x T4`).

| Regime & Slice | `n` | Pool Recall | R@25 (`w24b`) | R@25 (`w20c_5b`) | `ΔR@25` (95% cluster CI) | Rel Lift | MRR@25 (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **3A Overall (`dev_2_3`)** | 1,175 | 48.43% (569) | **42.64%** (501) | 40.85% (480) | **+0.01787** `[+0.01007, +0.02730]` | **+4.38%** | 0.31026 (`+0.01626`) |
| 3A Real-NP 637 | 637 | 66.41% (423) | **62.48%** (398) | 61.07% (389) | **+0.01413** `[+0.00318, +0.02556]` | +2.31% | 0.47554 (`+0.01521`) |
| 3A Enveda natural products | 105 | 95.24% (100) | **94.29%** (99) | 93.33% (98) | **+0.00952** `[+0.00000, +0.02941]` | +1.02% | 0.82008 (`+0.00763`) |
| 3A TIMS Bench plant standards | 13 | 100.00% (13) | 92.31% (12) | 92.31% (12) | `+0.00000` `[+0.00000, +0.00000]` | 0.00% | 0.78022 (`-0.03602`) |
| 3A GNPS-COCONUT | 519 | 59.73% (310) | **55.30%** (287) | 53.76% (279) | **+0.01541** `[+0.00379, +0.02907]` | +2.87% | 0.39821 (`+0.01802`) |
| 3A GNPS-NP-Analog | 538 | 27.14% (146) | **19.15%** (103) | 16.91% (91) | **+0.02230** `[+0.01030, +0.04052]` | **+13.19%** | 0.11456 (`+0.01750`) |
| **3B (`regime_blind_3a`) Overall** | 1,175 | 35.15% (413) | **30.47%** (358) | 28.51% (335) | **+0.01957** `[+0.01158, +0.02921]` | **+6.87%** | 0.20010 (`+0.01027`) |
| 3B (`regime_blind_3a`) Real-NP 637 | 637 | 53.69% (342) | **48.35%** (308) | 46.31% (295) | **+0.02041** `[+0.00946, +0.03246]` | +4.41% | 0.32677 (`+0.01537`) |
| **3B (`regime_blind_3a`) Enveda** | 105 | 86.67% (91) | **80.95%** (85) | 77.14% (81) | **+0.03810** `[+0.00917, +0.07843]` | **+4.94%** | 0.58486 (`+0.01463`) |
| 3B (`regime_blind_3a`) TIMS Bench | 13 | 100.00% (13) | 92.31% (12) | 92.31% (12) | `+0.00000` `[+0.00000, +0.00000]` | 0.00% | 0.59062 (`-0.09228`) |
| 3B (`regime_blind_3a`) GNPS-COCO | 519 | 45.86% (238) | **40.66%** (211) | 38.92% (202) | **+0.01734** `[+0.00586, +0.02976]` | +4.46% | 0.26794 (`+0.01822`) |
| 3B (`regime_blind_3a`) GNPS-Analog | 538 | 13.20% (71) | **9.29%** (50) | 7.43% (40) | **+0.01859** `[+0.00844, +0.03627]` | **+25.00%** | 0.05012 (`+0.00424`) |

## Exact Literal Production Parity (`prod_phase2_parity_report.json`)

Verified BEFORE any GPU run on `20` stratified molecules (`5` Enveda, `5` TIMS Bench, `5` GNPS-COCO, `5` GNPS-Analog = `1,500` Top-25 rows, `46,032` 3A + `45,870` 3B full Stage-1 candidates) against literal `pipeline/isomer_rank/mass_vnp.py` (`_enumerate_v2_e2_and_e3_screen_one_mol(..., use_u2=True)` + `_merge_v2_chunk_candidates`):

- `n_missing_in_literal_mv = 0`
- `stage1_cand_set_sym_diff = 0` on both `3a` and `3b`
- **`0 / 1,500` differing rows (`max_abs_diff = 0.000e+00`) across all 12 provenance columns** (`n_par_t0`, `n_par_t1`, `n_par_e1`, `n_par_e3`, `n_par`, `ps_modcos`, `best_logodds_raw`, `best_logodds`, `batch_ps_modcos`, `ps_2step`, `lo_2step`, `any_vng67`)
- **`25.0 / 25` overlap (`mean_jaccard_at_25 = 1.0`, `20/20` exact ordered Top-25 matches)** on both `3a` and `3b`.

## Phase-2 Colab T4 Delta Pack & Cost (`phase2_delta_pack_manifest.json`)

- **3-way T4 cache invariance verified (`0.000e+00`, `0` NaN mismatches):** `w19a ∩ w20c` (`22,059` rows), `w19a ∩ w23b` (`12,913` rows), `w20c ∩ w23b` (`18,304` rows).
- **Full Top-25 union:** `31,078` `(mol, smiles)` pairs (`29,823` = `95.96%` pointwise cached across `w19a=19,517`, `w20c=8,923`, `w23b=1,383`).
- **Colab T4 delta pass:** **`1,255` net-new pairs** + `249` 10-mol T4 parity overlap = **`1,504` pairs** (`1,417` unique SMILES) + fresh full-slate `anacross_3a` (`t72_violations=0`) and `anacross_3b` (`t72_violations=0`, `zero_3a_into_3b_copy=true`).
- **Blind tarball:** `phase2_delta_data.tar.gz` (`57.42 MB`, SHA-256 `8f09ea12b5f5bb5d...`, `0` truth columns).
- **Calibrated Colab T4 estimate:** **`~18.4 min` (`~0.37 CU` nominal @ `1.20 CU/hr`, `~0.60 CU` conservative @ `1.96 CU/hr`, hard cap `1.5 CU`)**.
- **Pre-GPU Local Verification (`0.0 CU`):**
  - `--launch-colab --dry-run`: PASS (`15` uploads, timeout `3420s`, cap `1.5 CU`, session `-s w24b-u2-tier01-p2`).
  - `--smoke-parity-local 1`: PASS (`phase2_local_parity_smoke.json`: `10/10` channels CPU vs Cached-T4 `r >= 0.999994`, `0` NaN mismatches, `31.5s`).
  - `phase2_eval_coupled_boardsim.py --dry-run-synthetic --n-boot 200`: PASS (verifies evaluator end-to-end against both `base_0501` and `base_0501_w22b` baselines; synthetic output kept in `build/` only, never committed).

## Phase-2 GPU Scoring & Coupled `boardsim_ac dev_2_3` Results (**VERDICT: KEEP**)

### Colab T4 Execution & 10-Molecule GPU Parity (`phase2_delta_score_meta.json`, `phase2_parity_merge_report.json`)
- **Colab T4 run (`-s w24b-u2-tier01-p2`, `T4` only):** GPU compute `1,191.8 s` (`19.9 min`; Stages 1–5 on `1,504` delta pairs / `1,417` unique SMILES + fresh Stage-6 `anacross_3a` `182.9 s` `blind_max_abs = 0.0` + fresh `anacross_3b` `181.7 s` `blind_max_abs = 0.0`), total session wall `1,938.7 s`, VM verified stopped (`colab sessions` confirmed `w24b-u2-tier01-p2` released; account balance `457.74 -> 455.73 CU` with concurrent `w18d` L4 at `2.73 CU/hr`, so T4 net spend `~0.53 CU`).
- **10-molecule T4 parity (`249` overlap pairs across `w19a=91`, `w20c=57`, `w23b=101`):** **16/16 pointwise channels PASS** (`nan_mismatch = 0`, `pearson_r >= 0.99999998`, `max_abs <= 6.56e-4`). Merged `top25_neural_scores_dev23.parquet` (`31,078` rows, SHA-256 `9d401121ee3ecb6e...`).

### Standalone Stage-2 OOF Reranking (`w24b_u2` vs `w20c_5b`, `phase2_coupled_boardsim_report.json`)
All Stage-2 weights are strictly non-negative (`global_min_weight = 0.000000`, `0%` prior shrinkage):

| Mode & Slice | `n` | `3A` MRR@25 (`w20c -> w24b`, `Δ`) | `3B` MRR@25 (`w20c -> w24b`, `Δ`) | `3A` R@25 (`w20c -> w24b`) | `3B` R@25 (`w20c -> w24b`) |
|---|---:|---:|---:|---:|---:|
| **`nested_cond_oof` Overall** | 1,175 | 0.34031 -> **0.35533** (`+0.01502`) | 0.23617 -> **0.24997** (`+0.01380`) | 40.85% -> **42.64%** | 28.51% -> **30.47%** |
| `nested_cond_oof` Enveda | 105 | 0.84981 -> **0.85924** (`+0.00943`) | 0.65543 -> **0.68253** (`+0.02710`) | 93.33% -> **94.29%** | 77.14% -> **80.95%** |
| `nested_cond_oof` TIMS Bench | 13 | 0.82308 -> **0.82692** (`+0.00384`) | 0.79487 -> **0.79945** (`+0.00458`) | 92.31% -> 92.31% | 92.31% -> 92.31% |
| `nested_cond_oof` GNPS-COCO | 519 | 0.45428 -> **0.46909** (`+0.01481`) | 0.32278 -> **0.34140** (`+0.01862`) | 53.76% -> **55.30%** | 38.92% -> **40.66%** |
| `nested_cond_oof` GNPS-Analog | 538 | 0.11926 -> **0.13584** (`+0.01658`) | 0.05729 -> **0.06407** (`+0.00678`) | 16.91% -> **19.15%** | 7.43% -> **9.29%** |
| **`regime_blind_oof` Overall** | 1,175 | 0.34031 -> **0.35533** (`+0.01502`) | 0.23399 -> **0.24627** (`+0.01228`) | 40.85% -> **42.64%** | 28.51% -> **30.47%** |
| `regime_blind_oof` Enveda | 105 | 0.84981 -> **0.85924** (`+0.00943`) | 0.64099 -> **0.67171** (`+0.03072`) | 93.33% -> **94.29%** | 77.14% -> **80.95%** |
| `regime_blind_oof` TIMS Bench | 13 | 0.82308 -> **0.82692** (`+0.00384`) | 0.79316 -> 0.76538 (`-0.02778`, R@5 84.6% -> **92.3%**) | 92.31% -> 92.31% | 92.31% -> 92.31% |

### Coupled `boardsim_ac dev_2_3` vs Shipped Flagship `w22b + w20c` (`base_0501_w22b`, `n_boot = 10,000`)

**ALL 12/12 Keep Gate suites PASS (`base_0501_w22b` & `base_0501` × 6 policies).** `w24b_u2` delivers a rock-solid **`+0.00066` (10,000-rep 95% CI `[+0.00008, +0.00097]`, strictly `> 0`)** canonical `m7_probes` lift and **`+0.00081` (`[+0.00010, +0.00119]`)** `m6_sub1` lift over `w22b + w20c` across EVERY fixed AND strict nested 5-fold OOF policy, with **ZERO negative strata anywhere** (`Enveda +0.00000`, `TIMS Bench +0.00000`, `Class 1 +0.00000`, `Class 2A +0.00000`, `Class 2B +0.00025`, `Class 3A +0.00330`, `Class 3B +0.00033`):

| Policy (`base_0501_w22b`, `regime_blind`) | `w22b + w20c` `m7` | **`w22b + w24b_u2` `m7`** | **`Δ m7` vs `w20c` (10k-rep 95% CI)** | `Δ m6_sub1` (10k-rep 95% CI) | `Δ NP-637` | `Ev` / `TB` vs `w20c` | `C1` / `C2A` / `C2B` / `C3A` / `C3B` vs `w20c` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`KEEP1` fixed (`t30_k25`)** | 0.51194 | **0.51260** | **`+0.00066`** `[+0.00008, +0.00097]` | **`+0.00081`** `[+0.00010, +0.00119]` | `+0.00095` | `0.00000` / `0.00000` | `0.00000` / `0.00000` / `+0.00025` / **`+0.00330`** / `+0.00033` |
| **`cal_r1` fixed (`t9_lg60`)** | 0.51350 | **0.51416** | **`+0.00066`** `[+0.00008, +0.00097]` | **`+0.00081`** `[+0.00010, +0.00119]` | `+0.00104` | `0.00000` / `0.00000` | `0.00000` / `0.00000` / `+0.00025` / **`+0.00330`** / `+0.00033` |
| **`cal_r1` strict nested OOF** | 0.51227 | **0.51293** | **`+0.00066`** `[+0.00008, +0.00097]` | **`+0.00081`** `[+0.00010, +0.00119]` | `+0.00109` | `0.00000` / `0.00000` | `0.00000` / `0.00000` / `+0.00025` / **`+0.00330`** / `+0.00033` |

*(Non-blind `nested_cond_oof` policies give `+0.00066` `[+0.00008, +0.00097]` identically: `0.51262` KEEP1, `0.51418` fixed `cal_r1`, `0.51295` nested OOF `cal_r1`. On `base_0501`, `w24b_u2` delivers the exact same `+0.00066` `[+0.00008, +0.00097]` lift: `0.50843` / `0.50999` / `0.50877` regime-blind.)*

## Phase-3 Production Wiring, E2E Parity & Live Pure-RDKit Verification

- **Zero-bloat wiring (`0` new `OptionSpec`s, `pipeline/config.py` = `996` lines `< 1000`, `pipeline/isomer_rank/stage.py` = `0` lines changed):**
  - Added two opt-in modes to `mass_vnp_mode` (`pipeline/config.py:262` & `pipeline/isomer_rank/mass_vnp.py`):
    - `v2_u2_k1_r2r3_t30_k25` (`KEEP1`, `H_top1 == 0.0000`, `V2_U2_STAGE1_WEIGHTS` [14, all `>= 0`] & `V2_U2_STAGE2_WEIGHTS` [16, all `>= 0`], `0%` prior shrinkage)
    - `v2_u2_cal_r1_r2r3_t30_k25` (`cal_r1`, `tau1=9.0`, `r1_lib_gate=0.60`, `ps1_min=0.0`)
  - Added two opt-in profiles extending `w22b + w20c`: `pipeline/profiles/w24b_0506_libguard_mvnp_v2_u2.json` and `pipeline/profiles/w24b_0506_libguard_mvnp_v2_u2_calr1.json` (`mass_vnp_dir: "$INPUTS/w24b_u2_tier01_rxns"`), registered in `test_w12_fallback_19_22.py`, `test_reach_v3_wire.py`, and `test_w9g_metasci_wire.py`.
  - Fixed Opus Note A (`if use_u2 and tier > 1: continue` in `mass_vnp.py`, unit-tested so `use_u2=False` stays bit-exact even on synthetic Tier-2 tables) and Opus Note E (dynamic `n_3a_copied_into_3b == 0` check in `phase2_build_delta_pool.py`).
- **Exact E2E Stage-1 + Stage-2 + Placement Parity & Frozen-Mean Replay (`prod_phase3_e2e_parity_report.json`):**
  - Stage-1 score formula (`3,414,132` 3A + `3,405,773` 3B rows): `max_abs_diff = 4.263e-14`.
  - Stage-2 score formula (`86,988` rows across `base`/`3a`/`3b`, `1,500` rows across 20 stratified mols): `max_abs_diff = 5.329e-15` (20-mol `3.553e-15`).
  - Placement parity (`MV.place_mass_vnp_keep1` & `MV.place_mass_vnp_cal_r1` vs offline evaluator across all `8,000` `base_0501_w22b` probe observations and `190` 20-mol probe observations): **`0 / 8,000` mismatches (`0 / 190` on 20 mols)** on BOTH modes!
  - Frozen-mean production weights replay (`base_0501_w22b`): `v2_u2_k1_r2r3_t30_k25` = **`0.51238`** (`+0.00531` vs base, `+0.00042` vs `w20c` frozen prod `0.51196`, `Ev=-0.00000`, `TB=+0.00000`, `H1=0`); `v2_u2_cal_r1_r2r3_t30_k25` = **`0.51391`** (`+0.00684` vs base, `+0.00043` vs `w20c` frozen prod `0.51348`, `Ev=-0.00000`, `TB=+0.00000`, `H1=0`, `48` Rank-1 swaps).
- **Live 2-Molecule Pure-RDKit `stage.py` Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`, `live_smoke_pure_rdkit_summary.json`, `5` runs):**
  - `OFF` parity vs `main` (`w22b_0501_libguard`): **`all_equal = true`, `rows = 200`, `max_abs_diff = 0.0`**.
  - Live `w24b_0506_libguard_mvnp_v2_u2` (`KEEP1`): `u2_enabled = true`, `n_rxns = 109`, `n_u2_rxns = 42`, `n_tier2_parents = 0`, `rank1_locked_verified = true`, `n_mol_errors = 0`, `fast_chem_available = false`; rescues `ev-9e90a5499f0f0c88` from `rank=None` (`MRR 0.25`) to **`rank=2` (`MRR 0.50`)**.
  - Live `w24b_0506_libguard_mvnp_v2_u2_calr1` (`cal_r1`): `n_rxns = 109`, `n_tier2_parents = 0`, `n_mol_errors = 0`, rescues `ev-9e90a5499f0f0c88` to **`rank=1` (`MRR 0.75`)**.
  - Live `KAGGLE_KERNEL_RUN_TYPE=Batch` `commit_selftest`: **`triggered = true`, `u2_enabled = true`, `n_rxns = 109`, `n_tier2_parents = 0`, `n_mol_errors = 0`, `rank1_locked_verified = true`, `output_discarded_unchanged = true`** (8/8 models reused in memory, `6,371` S1 cands + `50` S2 cands in `24.55 s` pure RDKit).

### Assets Ready for Read-Only Install at Merge (`chmod 444`)

Source staged in worktree `build/w24b_u2_tier01_rxns/prod_assets/` (`156,496,971 B` = `149.25 MiB < 175 MiB`; install read-only into `/home/dean/mass-spec/build/w24b_u2_tier01_rxns/` at merge):

| File | Bytes | MiB | SHA-256 |
|---|---:|---:|---|
| `clean_parents.parquet` | 40,193,375 | 38.33 | `e40130a19812756ca817d54bc6f6bbecc5f963168485cab7499d4703294525c2` |
| `lib_consensus.npz` | 116,174,865 | 110.79 | `eb7b3a1ff2734d6cd5f768a0d2986a73f28012f1c518869411d2fa378b6a3d31` |
| `rxn_logodds.json` | 37,335 | 0.04 | `fb1650a0b671310011d1539462dcf1cacfd409adc19103b49278d1bd4d766e49` |
| `cascades_2step.json` | 91,396 | 0.09 | `21513acdec9805653bba31b9c29be70d238a3805d99ca981a57093a34b260178` |

## Phase-2 Commands (Reproducibility)

```bash
# 1. Run Colab T4 delta scoring (~18.4 min, ~0.37-0.60 CU, auto-stops VM in finally)
.venv/bin/python -I pipeline/results/w24b_u2_tier01_rxns/phase2_colab_score_delta.py \
  --launch-colab --gpu T4 --max-cu-budget 1.5 --timeout-seconds 3600

# 2. Verify 10-mol GPU parity & merge into full 31,078-pair neural parquet
.venv/bin/python -I pipeline/results/w24b_u2_tier01_rxns/phase2_colab_score_delta.py \
  --verify-and-merge

# 3. Evaluate coupled boardsim_ac dev_2_3 vs w22b + w20c (fixed + strict nested 5-fold OOF cal_r1)
nice -n 10 .venv/bin/python -I pipeline/results/w24b_u2_tier01_rxns/phase2_eval_coupled_boardsim.py \
  --n-boot 2000
```
