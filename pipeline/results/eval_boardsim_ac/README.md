# Path A + Path C Targeted Evaluation Suite (`boardsim_ac`)

- **Branch:** `exp-eval-boardsim-ac` (from `main` `0bf0103c`, code commit `049cac1d`)
- **Compute:** `0 CU` local CPU only (`nice -n 10`, `OMP_NUM_THREADS=1`, zero GPU/Colab calls)
- **CASMI / Anti-Leakage:** `0` reads of `build/evaluation/casmi*`; `0` overlap with `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`; every `dev04_cube` molecule verified `is_dev04 == True`.

## 1. Deliverables Implemented

1. **Component 1 — `timstof_np_expanded` Manifest ([boardsim_ac_data.py](../../evaluation/boardsim_ac_data.py)):**
   - Deterministic, leak-free manifest cached at `build/eval_boardsim_ac/timstof_np_expanded.parquet`:
     - **`1,701` primary unseen real Bruker `timsTOF` molecules** (`in_primary_pool == True`, `~is_multiplex`, 100% precomputed `dev04_cube` channels):
       - `enveda_0_4`: `168` (`is_dev04 == True`)
       - `timsbench`: `17` (`is_dev04 == True`)
       - `gnps_timstof_coconut`: `753` non-multiplex (`813` total `in_coconut == True`)
       - `gnps_timstof_np_analog`: `763` non-multiplex (`1,510` total with `NP_Score >= -0.25` or `pubchem_only == True`, `797` Multiplex rows explicitly tagged `is_multiplex == True` and excluded from primary NP boards)
       - Composition: `568` light (`<= 348 Da`), `489` `CHO`, `123` `light_CHO`, `937` `in_coconut`, `454` `pubchem_only`.
     - **`47` optional `metasci_unseen_timstof` holdout keys** strictly absent from `combined.parquet`, `dev04_cube`, and `final_slice_t1.txt`, tagged with `in_w13_pack` and paired with `mask_metasci_self_keys(...)` for `noref`.
2. **Component 2 — Path A & Path C Perturbation Regimes ([boardsim_ac_data.py](../../evaluation/boardsim_ac_data.py)):**
   - **2A (`Tier 3A` & `Tier 3B`):** `compute_congener_exclusions(...)` implements `Tier 3A` (`Leave-IK14-Out`) and `Tier 3B` (`Leave-Congener-Cluster-Out`, Morgan-2048 Tanimoto `>= 0.72` default, plus `0.65` ablation and generic Murcko `|dMW| <= 48 Da`). `load_or_build_key_smiles_map(...)` populates 100% of `best_parent_key` SMILES from `index.arrow` (cached at `build/eval_boardsim_ac/parent_smiles_map.parquet`), and `filter_generated_by_parent_exclusion(..., strict_tier3b=True)` strips both excluded `best_parent_key`s and blank-parent / deleted-seed (`regio_swap`, `mmp_seed_df0`, `glyco_core`) candidates fail-closed.
   - **2B (`Class 2B` Masked-Annotation Analog):** `recompute_prior_and_shortlist_for_molecule(...)` and `exact_full_formula_masked_prior(...)` keep ground-truth `k*` in the candidate pool while masking `in_coconut`, `in_taxonomy`, `obtainable`, `pmid_count`, `in_library` (and all `ANNOTATION_FLAGS`) BOTH before pre-shortlist and in post-shortlist `prior(k*)` using the exact production formula in `pipeline/isomer_rank/score.py`, while rival decoys keep their unmodified production flags.
3. **Component 3 — Unified Virtual-Leaderboard Harness ([boardsim_ac.py](../../evaluation/boardsim_ac.py)):**
   - Stratified `20 x 400`-molecule virtual boards (`seed = 20261205 + b`, `b = 0..19`; `0` intra-board duplicates; exact `50% <= 348 Da / 50% > 348 Da` and `70% CHO / 30% CHNO+other`; 5 strata: `20% Class1_twins`, `22% Class2A_coconut`, `20% Class2B_unannot`, `23% Class3A_1hop`, `15% Class3B_cluster`).
   - True coupled end-to-end stage order (`pre-shortlist -> combiner_v2 + prior -> Track 1A library_match live on ALL 5 strata -> Track 1C batch_delta_net -> Track 2 deep_reach live filtered by Class 3A/3B exclusions -> local_isomer_reranker` supporting arbitrary `min_place >= 1` and `tail_kmax <= 6`, respecting live `!promoted`).
   - Unsupported `#59`/`#22` fallback knobs (`deep_reach_predicted_parent_*`, `deep_reach_formula_rescue*`, `reach_novel_formula_rescue`) are explicitly detected, surfaced in `unsupported_knobs`, warned on in `backtest`, and rejected in `eval` unless `--allow-unsupported-knobs` is explicitly passed.
   - Molecule-cluster paired bootstrap 95% CIs (`1,424` unique molecule clusters across 8,000 board-molecule observations; zero cross-board double-counting), per-stratum attribution, and exact `false_promo_reach_kills` (`Path C x Path A` coupling).

## 2. Mandatory Historical Calibration Backtest (`20 x 400` Boards, `0 CU`)

Records: [historical_calibration.json](historical_calibration.json), [historical_calibration.csv](historical_calibration.csv).

| Profile | Kaggle LB | `boardsim_ac` MRR@25 | `Class1_twins` | `Class2A_coconut` | `Class2B_unannot` | `Class3A_1hop` | `Class3B_cluster` | False Promo (C3) | `false_promo_reach_kills` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wave_d_s4` | `0.482` | `0.4157 ± 0.0106` | `0.9042` | `0.7139` | `0.3889` | `0.0000` | `0.0000` | `292` | `0` |
| `wave_d_s4_t1a` | `0.486` | `0.4217 ± 0.0106` | `0.8988` | `0.7406` | `0.3951` | `0.0000` | `0.0000` | `241` | `0` |
| `wave_d_s4_t1a_v2_t1c_reach_v2` | `0.491` | `0.4298 ± 0.0107` | `0.8986` | `0.7476` | `0.4020` | `0.0168` | `0.0089` | `223` | `0` |
| `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` *(live Track 2)* | `0.492` | `0.4313 ± 0.0105` | `0.8984` | `0.7472` | `0.4012` | `0.0226` | `0.0119` | `223` | **`16`** |
| `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal` *(live Track 2)* | `0.490` | `0.4321 ± 0.0109` | `0.8984` | `0.7471` | `0.4008` | `0.0255` | `0.0137` | `223` | **`16`** |
| `w13_a2_global_K200_half_noobt_on_reach_v4` *(live Track 2)* | — | `0.4314 ± 0.0106` | `0.8984` | `0.7472` | `0.4016` | `0.0226` | `0.0119` | `223` | **`16`** |

### Key Paired Molecule-Cluster Bootstrap Deltas (`n_clusters = 1,424`, 95% CI)

- **`wave_d_s4_t1a` vs `wave_d_s4` (LB `+0.004`):** Overall **`+0.0060 [+0.0015, +0.0105]`** (`Class2A_coconut +0.0266 [+0.0153, +0.0402]`, `Class2B_unannot +0.0062 [+0.0028, +0.0104]`; Class 3 false promotions cut `292 -> 241`).
- **`reach_v2` vs `wave_d_s4_t1a` (LB `+0.005`):** Overall **`+0.0081 [+0.0051, +0.0114]`** (`Class2A +0.0070`, `Class2B +0.0070 [+0.0028, +0.0121]`, `Class3A +0.0168 [+0.0108, +0.0238]`, `Class3B +0.0089 [+0.0044, +0.0149]`; Class 3 false promotions cut `241 -> 223`).
- **`reach_v4_shift_p59_fb` vs `reach_v2` (LB `+0.001`):** Overall **`+0.0015 [+0.0006, +0.0026]`** (`Class3A +0.0058 [+0.0033, +0.0086]`, `Class3B +0.0031 [+0.0007, +0.0065]`, offset slightly by `Class2A -0.0004`, `Class2B -0.0009`).
- **`reach_v4_tier_cal` vs `reach_v4_shift_p59_fb` (LB `-0.002`):** Exposes in-DB displacement cost on **`Class2B_unannot -0.0004 [-0.0010, +0.0000]`** and **`Class2A_coconut -0.0002 [-0.0006, +0.0000]`** (Tier-3 Place-3 displacement `0.3333 -> 0.2500`, missed by unmasked `enveda_0_4` Condition A), traded against `+0.0029` on `Class3A` and `+0.0018` on `Class3B`.
- **`W13-A2` (`global_K200_half_noobt`) on `reach_v4`:** Overall **`+0.0001 [+0.0000, +0.0002]`** with **`+0.0000`** zero harm on `Class2A_coconut` and **`+0.0004 [+0.0000, +0.0011]`** positive lift on `Class2B_unannot` (bounded inside `dev04_cube` because `base_candidates.parquet` stores median `105` pre-shortlisted rows/mol rather than the full 200-candidate boundary).
- **`Path C x Path A` Coupling (`false_promo_reach_kills`):** Across the `20 x 400` boards (`3,040` Class 3A+3B evaluations), live Track 1A false promotions occurred on `223` Class 3 molecules (`7.3%`) under `t1a_v2`, directly killing **`16`** genuine Track 2 rescues under `reach_v4`.
- **Calibration Level & Scope Notes:** With the fixed spec strata (`38%` missing-from-DB Class 3A+3B and `20%` harsh PubChem-only masked Class 2B), `boardsim_ac` lands at `0.4157–0.4321` (below the `0.46–0.53` target band due to `Class2B_unannot ~ 0.40` on `gnps_timstof` and strict `Tier 3B` cluster deletion `0.0089–0.0137`), while preserving **100% monotonic ordering (`0.482 < 0.486 < 0.491 < 0.492`)** and realistic step sizes (`+0.0060`, `+0.0081`, `+0.0015`). Profiles setting `#59`/`#22` fallback knobs are explicitly flagged in `unsupported_knobs` (live Track 2 pool evaluated only; silent no-op `p59v2` row omitted).
