# Wave 16 Experiment 4A: `F7-AnaCross` `e180`-Relative Audit & True Full-Shortlist Replay

Branch `rex-swarm/4-045659/w16-anacross-audit`. Verdict in `summary.json`: **DROP** (for `e180`-exclusion and gating as an upgrade over shipped `w15_0492_anacross` at `w=0.25`; **shipped `w15_0492_anacross` [`0.494` public best] is validated by true full-shortlist replay and should stay unchanged**). No production code in `pipeline/orth_anacross/`, `pipeline/isomer_rank/stage.py`, or `pipeline/config.py` was edited (`+0` lines).

## Key Conclusions

1. **Reference pool vs retrieved relatives (`dev04` folds 0–4, `3,358` shortlisted molecules, `0 CU`):**
   - Although **65.5%** (`177,497 / 271,096`) of allowed reference structures in `F7-AnaCross`'s retrieval pool are `enveda-180` (`e180`)-only, only **11.4%** of retrieved top-8 relatives across `dev04` are `e180`-only (`9.8%` on `enveda_0_4`, `7.3%` on `timsbench`, `4.0%` on `public_np_0_4`, `14.7%` on `gnps_0_4`, `11.5%` on `S_conf`).
   - Excluding `e180` relatives costs only `1.0%–2.3%` candidate coverage (`86.1% -> 85.1%` on Enveda, `88.7% -> 87.7%` on TIMS Bench).
   - On the TIMS Bench slip molecule `ev-054ce0e8ddfa13d8`, `38.8%` (`191 / 492`) of top-8 retrieved relatives are `e180`-only (`5.3x` the TIMS Bench average), while the true answer (`SKOLRLSBMUGVOY`) has `5` real relatives (`max_T = 0.425`) and `0` `e180` relatives.

2. **Part A — Excluding `e180` relatives does NOT upgrade `F7-AnaCross` or fix its `S_conf` / TIMS Bench issues:**
   - **Frozen `S_conf` (`881` mols, `sconf_e180_audit.json`):** `real_only` (`0% e180`) leaves `B_full` native `np_eq` union essentially flat (`+0.00743` vs `+0.00783` for `full_all_xset`), does **not** fix the `S_conf` Enveda dip (`-0.00640` vs `-0.00659`), does **not** fix `S_conf` TIMS Bench (`-0.00586` vs `-0.00664`), and does **not** reduce training-exposure DiD (`+0.2650 z` vs `+0.2573 z`, strict gate **FAIL**). Quality gating (`max_rel_tanimoto >= 0.45..0.60`, `min_real >= 2`) lowers `np_eq` union (`+0.00318..+0.00856`) and still fails `exposure_did` (`+0.159..+0.197 z`).
   - **Clean `0.492` (`flare_v1` kept, `dev04_full_shortlist_replay.json` & `boardsim_full_shortlist_replay.json`):** At `w = 0.25`, `full_real` (`0% e180`) is slightly **worse** than shipped `full_all`: `boardsim_ac dev_2_3` `m6_sub1` `+0.0037 [+0.0014, +0.0066]` vs `+0.0039 [+0.0015, +0.0067]` (`C2B` `+0.0162` vs `+0.0178`), `dev04` `noref` `+0.0045` vs `+0.0048`, and identical on Enveda (`-0.0039`) and TIMS Bench (`-0.0294`, `ev-054ce0e8ddfa13d8` still slips Rank 1 -> Rank 2).
   - **Why:** `F7-AnaCross` already receives `rel_is_e180` as an explicit structural-edit feature and `RefSpectra._choose` prefers real spectra whenever a key has both. Removing `e180`-only relatives at inference removes `+0.0016` of `C2B` lift without fixing exposure bias (which lives in the checkpoint's candidate/graph pathway, not `e180` retrieval).
   - **What fixes `ev-054ce0e8ddfa13d8`:** Tanimoto gating `max_rel_tanimoto >= 0.60` (`0492+full_real_t060_w0.25`) eliminates the TIMS Bench slip (`+0.0000`) and cuts the Enveda dip (`-0.0039 -> -0.0006`) because `ev-054ce0e8ddfa13d8`'s answer only has `max_T = 0.425`, but it sacrifices ~30% of the `dev04` / `boardsim_ac` gain (`dev04 +0.0033` vs `+0.0048`; `t050` drops `boardsim_ac` `+0.0039 -> +0.0026`). Lowering weight to `w = 0.05` also avoids the slip (`tims +0.0000`, `env -0.0012`) at half the `dev04` gain (`+0.0023`).

3. **Part B — True Full-Shortlist Replay Validates Shipped `w15_0492_anacross` (`0.494`):**
   - Scoring all `13,272` non-singleton formula-group contexts across the `K = 100` shortlist (exact `prod_scorer.py` cross-set exclusion, `stdR == 1.0`, `0%` prior shrinkage, `nolib` skipped) **matches or slightly exceeds** the prior partial answer-formula-only replay:
     - Clean `0.492` (`flare_v1` kept) + `F7-AnaCross` (`w = 0.25`): `boardsim_ac dev_2_3` `m6_sub1` **`+0.0039 [+0.0015, +0.0067]`** (partial: `+0.0038`), `C2B` **`+0.0178`** (partial: `+0.0169`); `dev04` `noref` `+0.0048` (answer-formula-only on same 3,358 mols: `+0.0045`, GNPS `+0.0074` vs `+0.0070`, Enveda `-0.0039` vs `-0.0039`, TIMS Bench `-0.0294` vs `-0.0294`).
     - Stacked on `w30` (`w = 0.25`): `boardsim_ac` `m6_sub1` `+0.0071` vs `0492` (`+0.0023` incremental vs `w30`), matching partial `+0.0071`.
     - Stacked on `oof_h0` (`w = 0.25`): `boardsim_ac` `m6_sub1` `+0.0088` vs `0492` (`+0.0026` incremental vs `oof_h0`), matching partial `+0.0087`.
   - Note: The `-0.0036` difference on `enveda_0_4` between `partial_shipped` (`-0.0003`) and `full_all` (`-0.0039`) comes entirely from the inspected `enveda_0_4` molecules absent from `s_sel + s_conf`, not from non-answer formula groups (`partial_full_all_af` also reads `-0.0039`).

## Detailed Results

### 1. Top-8 Relative `e180` Composition (`relatives_audit_and_bench.json`, `0 CU`)

| Dataset (`is_dev04 == True`) | Mols | Top-8 `e180`-Only | Answer-Formula `e180`-Only | Node Coverage (`all -> real`) | All-`e180` Nodes |
|---|---:|---:|---:|---:|---:|
| Enveda natural products (`enveda_0_4`) | 168 | 9.8% | 9.5% | 86.1% -> 85.1% | 1.9% |
| TIMS Bench plant standards (`timsbench`) | 17 | 7.3% | 6.9% | 88.7% -> 87.7% | 1.4% |
| Public natural products (`public_np_0_4`) | 843 | 4.0% | 3.5% | 86.1% -> 85.5% | 0.8% |
| GNPS timsTOF stress (`gnps_0_4`) | 2,330 | 14.7% | 14.2% | 80.0% -> 77.7% | 3.7% |
| **All `dev04` shortlisted** | **3,358** | **11.4%** | **10.3%** | **81.9% -> 80.1%** | **2.9%** |
| Frozen `S_conf` | 881 | 11.5% | 10.5% | 83.3% -> 81.5% | 2.8% |
| TIMS Bench slip `ev-054ce0e8ddfa13d8` | 1 | **38.8%** | — | 52.0% -> 49.0% | 3.0% |

CPU benchmark (15 mols: 10 Enveda + 5 TIMS Bench, 2 seeds, 6 CPU threads): `answer_formula` = `17.30 s/mol` (`74.9 ms/unit`), `full_shortlist` = `15.94 s/mol` (`60.4 ms/unit`).

### 2. Frozen `S_conf` (`881` mols) Scorecard & Exposure DiD (`sconf_e180_audit.json`)

| Variant | `B_full` Native `np_eq` Union | `S_conf` Enveda | `S_conf` TIMS Bench | Exposure DiD (`train_pos`, vs `flare_v2`) | Strict Gate |
|---|---:|---:|---:|---:|---|
| `baseline_shipped_all` | `+0.00781` | `-0.00659` | `-0.00664` | `+0.2572 z` (`hi +0.3680`) | FAIL |
| `full_all_xset` (full-shortlist excl.) | `+0.00783` | `-0.00659` | `-0.00664` | `+0.2573 z` (`hi +0.3681`) | FAIL |
| `real_only` (`0% e180`) | `+0.00743` | `-0.00640` | `-0.00586` | `+0.2650 z` (`hi +0.3688`) | FAIL |
| `real_fallback_hybrid` | `+0.00734` | `-0.00634` | `-0.00579` | `+0.2639 z` (`hi +0.3685`) | FAIL |
| `real_only_min2` | `+0.00856` | `-0.00734` | `-0.00538` | `+0.1966 z` (`hi +0.2998`) | FAIL |
| `real_only_t045` | `+0.00467` | `-0.00696` | `-0.00556` | `+0.1639 z` (`hi +0.2656`) | FAIL |
| `real_only_t050` | `+0.00338` | `-0.00957` | `-0.00624` | `+0.1591 z` (`hi +0.2655`) | FAIL |
| `real_only_t060` | `+0.00679` | `-0.00808` | `-0.00605` | `+0.1945 z` (`hi +0.3103`) | FAIL |

### 3. True Full-Shortlist vs Partial Replay on Clean `0.492` (`flare_v1` Kept)

| Arm (`vs clean 0.492`) | `dev04` Enveda (`noref`) | `dev04` TIMS (`noref`) | `dev04` GNPS (`noref`) | `dev04` All (`noref`) | `boardsim_ac` `m6_sub1` | `boardsim_ac` `C2B` |
|---|---:|---:|---:|---:|---:|---:|
| `partial_shipped_w0.25` | `-0.0003` | `-0.0294` | `+0.0070` | `+0.0047` | `+0.0038 [+0.0015,+0.0067]` | `+0.0169` |
| `partial_full_all_af_w0.25` | `-0.0039` | `-0.0294` | `+0.0070` | `+0.0045` | — | — |
| **`full_all_w0.25` (true full-shortlist)** | **`-0.0039`** | **`-0.0294`** | **`+0.0074`** | **`+0.0048`** | **`+0.0039 [+0.0015,+0.0067]`** | **`+0.0178`** |
| `full_real_w0.25` (`0% e180`) | `-0.0039` | `-0.0294` | `+0.0071` | `+0.0045` | `+0.0037 [+0.0014,+0.0066]` | `+0.0162` |
| `full_fallback_w0.25` | `-0.0039` | `-0.0294` | `+0.0072` | `+0.0046` | `+0.0037 [+0.0013,+0.0065]` | `+0.0161` |
| `full_all_w0.15` | `-0.0008` | `-0.0294` | `+0.0045` | `+0.0029` | `+0.0032 [+0.0010,+0.0060]` | `+0.0135` |
| `full_all_w0.05` | `-0.0012` | `+0.0000` | `+0.0031` | `+0.0023` | — | — |
| `full_real_t050_w0.25` | `-0.0046` | `-0.0294` | `+0.0052` | `+0.0029` | `+0.0026 [+0.0006,+0.0050]` | `+0.0132` |
| `full_real_t060_w0.25` | `-0.0006` | `+0.0000` | `+0.0051` | `+0.0033` | — | — |

## Compute, Governance & Scope Disclosures

- **Colab GPU spend:** **`2.27 CU` total** (`<= 2.50 CU` approved cap in `#17`/`#54`): `0.38 CU` (run 1, excluded results dir) + `0.15 CU` (run 2, standalone path lookup) + `1.74 CU` (run 3 on NVIDIA L4, scoring both complete full-shortlist bundles `full_all` and `full_real`, `1,353,376` total units / `641,746` total slate jobs x 2 seeds, `P3 blind_max_abs == 0.0` exact, `spread_ratio == 1.0118`). Session `w16-anacross-audit` stopped cleanly after every run (`0` active sessions, balance `1065.37 CU`).
- **Pre-GPU review receipt:** Reviewed by `@rev-astra-anacross-4a` (`#42`, `BLOCKED` on 5 issues); all 5 blockers fixed at `f2c78334`, verified in `parity_check.json` v2 (`PASS`), and cleared by `@coordinator` (`#54`).
- **Strict locks & read-provenance disclosure:** `casmi_files_read = 0` and zero `external_check` rows entered any reported metric. `pack_bundles.py` enforced read-time parquet predicate filters (`is_dev04 == True`, `fold in ["0".."4"]`, `dataset in DEV_DATASETS`, `molecule_id in want_mids`, and filtered `hide_noref.parquet` reads) via `retrieval.Manifest`. However, `audit_relatives_and_bench.py` and `evaluate_all.py` (via `dev04_cube.load_cube` and `boardsim_ac.BoardSimContext`) read the `dev04_cube` parquet tables into memory before filtering to `is_dev04 == True` (`DEV_DATASETS`); because `dev04_cube` contains `external_check` rows on disk, this archive does **not** claim zero `external_check` disk reads for those two scripts. `boardsim_ac` strictly evaluated `dev_2_3` only (`sealed_confirm_locked=False`). The full `dev04` cube replay evaluated all `3,358` shortlisted `is_dev04 == True` (folds 0–4) molecules, which includes molecules whose clusters overlap `sealed_1_3` (no `sealed_1_3` board episodes were evaluated).
- **Saved local tensors (outside git, under `build/w16_anacross_audit/scored/`):**
  - `full_all_z.npz` (`25,535,103` bytes, `bundle_digest` `3e689ffdc019...`, `P3 blind_max_abs = 0.0`)
  - `full_real_z.npz` (`25,221,055` bytes, `bundle_digest` `c5eac93b9d4d...`, `0` `e180` entries, `P3 blind_max_abs = 0.0`)

## Files

- `audit_relatives_and_bench.py` & `relatives_audit_and_bench.json`: 0-CU top-8 relative `e180` composition audit and CPU scoring benchmark.
- `pack_bundles.py`, `colab_score_bundles.py`, `launch_colab.sh`: fail-closed bundle packer, Colab GPU scorer (`<= 2.50 CU`), and watchdog script.
- `check_parity.py` & `parity_check.json`: 0-CU parity, tamper-rejection, and cumulative-CU dry-run verification.
- `evaluate_all.py`: reproducible offline evaluator (`S_conf` scorecard + `exposure_did`, `dev04_cube` true full-shortlist replay, `boardsim_ac dev_2_3` replay).
- `sconf_e180_audit.json`, `dev04_full_shortlist_replay.json`, `boardsim_full_shortlist_replay.json`: full structured evaluation records.
- `summary.json`: structured experiment summary (`experiment_summary/v1`).
