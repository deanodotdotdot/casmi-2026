# Wave 14 T02: Zero-Noise Leaderboard Class-Share Probes & `M6` Algebraic Solver

- **Branch:** `exp-w14-t02-lb-probes` (from `main` `01aba021`)
- **Compute:** `0 CU` local CPU only (`OMP_NUM_THREADS=1 nice -n 10`, `251.3 s` for full `20 x 400` `boardsim_ac` replay across 4 historical profiles)
- **CASMI / Anti-Leakage:** `0` reads of `build/evaluation/casmi*`; `0` imports of `pipeline.results.*` in production code.

## 1. Four Deterministic `NO_SEED_PROBES` (`pipeline/submission.py`)

Added four rank-preserving / specialist-ordered zero-noise probes to `PROBE_CLASS_ADDITIVE`, `NO_SEED_PROBES`, and `PROBES` in [pipeline/submission.py](../../submission.py) (with constant parity in [pipeline/deploy/kaggle_upload.py](../../deploy/kaggle_upload.py)):

1. **`generated-at-place`**: Keeps `is_generated == True` rows at their exact emitted rank `r in 1..25` and fills every `is_generated == False` slot with distinct `< 90 Da` `PROBE_FILLERS` (`25` unique valid SMILES and `competition_key`s).
2. **`generated-only`**: Removes every database candidate and places only generated candidates in specialist order `(-specialist_prob, -score, key)` at Ranks `1..k`, padded to `25` with distinct `< 90 Da` `PROBE_FILLERS` (gracefully falls back to `(-score, key)` when `specialist_prob` is absent in standard `RANKED_SCHEMA`).
3. **`unannotated-db-at-place`**: Removes every generated candidate, every library-promoted match (`promoted == True`), and every annotated DB candidate, keeping only unannotated DB candidates (`is_generated == False & !promoted & PubChem-only`, zero `ANNOTATION_FLAGS`) at their exact emitted rank `r in 1..25`, filling all other slots with distinct `< 90 Da` `PROBE_FILLERS`.
4. **`non-promoted-at-place`**: Blanks every molecule whose Rank 1 has `promoted == True` with `25` distinct `< 90 Da` `PROBE_FILLERS`, keeping `!promoted` molecules unchanged at their exact emitted ranks (so `S_baseline - S_probe` equals the exact promoted-Rank-1 contribution with zero sampling noise).

### Production Column Resolution (`ranked.parquet`)

- **`is_generated`**: Uses explicit `is_generated` column when present; otherwise treats any non-empty `source` outside `{"index", "library", "known", "db"}` as generated (matching `fusion.py`'s `SOURCE = "index"` vs `deep_reach_stage.py`'s `"deep_reach*"` / `"predicted_vnp1"` tags).
- **`promoted`**: Reads `RANKED_SCHEMA`'s native `promoted` boolean column.
- **`specialist_prob`**: Uses explicit `specialist_prob` when present; otherwise treats it as constant `0.0` so `generated-only` falls back cleanly to `(-score, key)`.
- **Annotation flags (`unannotated-db-at-place`)**: Checks explicit `pubchem_only`, `is_annotated`/`annotated`, or `ANNOTATION_FLAGS` columns on `ranked.parquet`; when absent (standard `RANKED_SCHEMA`), joins `(molecule_id, key)` against sibling `formula_to_isomer/candidates.parquet` using `pipeline.isomer_rank.score.ANNOTATION_FLAGS` (failing closed with `FileNotFoundError` if neither is available).

## 2. Measurement `M6`: Algebraic Hidden-Board Class-Share Solver

Script: [calibrate_shares.py](calibrate_shares.py) | Record: [m6_class_shares.json](m6_class_shares.json).

Using `boardsim_ac` (`20 x 400` stratified unseen real Bruker `timsTOF` virtual boards, `8,000` observations across `1,424` unique molecule clusters), we extracted exact per-class `(Rank 1, Ranks 2-25, Absent, MRR@25)` vectors across all 4 historical Kaggle-calibrated profiles (`wave_d_s4` `0.482`, `wave_d_s4_t1a` `0.486`, `reach_v2` `0.491`, `reach_v4_shift_p59_fb` `0.492`) and solved on the probability simplex (`w >= 0, sum(w) = 1`) against `probes_2026-11-30.json` (`[43.3% Rank 1, 15.3% Ranks 2-25, 41.4% Absent]`):

| Fit | `Class1_twins` | `Class2A_coconut` | `Class2B_unannot` | `Class3A_1hop` | `Class3B_cluster` | `Class3_total` | RMSE | Max Abs Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boardsim_ac` default | `0.2000` | `0.2200` | `0.2000` | `0.2300` | `0.1500` | `0.3800` | — | — |
| `probe_only_482` (exact 4-eq) | `0.2423` | `0.3467` | `0.0397` | `0.2248` | `0.1466` | `0.3714` | `0.00000` | `0.00000` |
| **`joint_probes_and_lb_c3ratio`** *(primary)* | **`0.3398`** | **`0.1807`** | **`0.1147`** | **`0.2208`** | **`0.1440`** | **`0.3648`** | **`0.00095`** | **`0.00144`** |
| `joint_probes_and_lb_free` | `0.3164` | `0.2204` | `0.0967` | `0.0000` | `0.3664` | `0.3664` | `0.00049` | `0.00091` |

### Key `M6` Takeaways

- **Missing-from-DB (`Class 3`) is tightly pinned at `36.5%–37.1%`** across all fits (LP identifiability interval `[31.6%, 40.9%]`), leaving **`62.9%–63.5%` in-DB**.
- **Existing probes + 4 LB points cannot separate `Class 1` (`[10.5%, 46.1%]`), `Class 2A` (`[0.0%, 55.0%]`), `Class 2B` (`[0.0%, 25.7%]`), or `Class 3A` vs `Class 3B`**, because `wave_d_s4` alone trades `Class 1 + Class 2B` against `Class 2A`.
- The joint fit shifts mass from `Class 2B` (`20% -> 11.5%`) into `Class 1` (`20% -> 34.0%`), explaining why `boardsim_ac`'s default `(20/22/20/23/15)` scores `0.4157–0.4313` while the public board scores `0.482–0.492` (`+0.061` higher baseline) while preserving exact step sizes (`0.481 -> 0.485 -> 0.492 -> 0.493`, max residual `0.0014`).

## 3. Measurement `M12`: Exact Additive Partitioning & Expected `0.492` Probe Readings

Record: [m12_probe_calibration.json](m12_probe_calibration.json).

Across all `8,000` board-molecule observations on `boardsim_ac` under `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` (`0.492`):

- **Exact additive partition error:**
  - Molecule-level promotion split (`base == promoted_mols + non-promoted-at-place`): **`max_err = 0.000e+00`**
  - 4-way slot-level partition (`base == promoted_slots + generated-at-place + unannotated-db-at-place + annotated-unpromoted-db-at-place`): **`max_err = 0.000e+00`**
  - Unpromoted-molecule 3-way slot partition: **`max_err = 0.000e+00`**
  - Overall `max_partition_err = 0.0 < 1e-12` (**PASS**).

### Per-Stratum Probe Selectivity & Expected Kaggle Readings (`0.492` Baseline)

| Metric / Probe | `Class1` | `Class2A` | `Class2B` | `Class3A` | `Class3B` | Expected (`boardsim` default) | **Expected (`M6` joint)** | Expected (`M6` `482`-only) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `0.492` | `0.8984` | `0.7472` | `0.4012` | `0.0226` | `0.0119` | `0.4313` | **`0.4930`** | `0.4995` |
| `generated-at-place` | `0.0000` | `0.0000` | `0.0000` | `0.0226` | `0.0119` | `0.0070` | **`0.0067`** | `0.0068` |
| `generated-only` | `0.0000` | `0.0000` | `0.0000` | `0.1009` | `0.0525` | `0.0311` | **`0.0298`** | `0.0304` |
| `unannotated-db-at-place` | `0.0000` | `0.0000` | `0.4012` | `0.0000` | `0.0000` | `0.0802` | **`0.0460`** | `0.0159` |
| `non-promoted-at-place` | `0.2458` | `0.7096` | `0.3826` | `0.0173` | `0.0116` | `0.2875` | **`0.2611`** | `0.3264` |
| `Baseline - non-promoted` (`Class 1`) | `0.6526` | `0.0376` | `0.0186` | `0.0052` | `0.0003` | `0.1438` | **`0.2319`** | `0.1731` |

- `unannotated-db-at-place` is **100% Class-2B-pure** (`0.0000` on all other strata), directly reading `w_C2B ~ S_probe / 0.4012`.
- `generated-at-place` and `generated-only` are **100% Class-3-pure** (`0.0000` on Classes 1, 2A, 2B), directly measuring live Track 2 contribution (`~0.007`) and Track 2 specialist ceiling (`~0.030`).
- `non-promoted-at-place` separates `Class 1 = 20%` (`0.144` diff) vs `24%` (`0.173` diff) vs `34%` (`0.232` diff) with zero sampling noise.
