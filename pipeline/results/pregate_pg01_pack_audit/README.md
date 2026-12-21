# PG-01: Unified timsTOF Pack Domain-Shortcut Audit & Tanimoto-Stratified Hard Negatives

- **Branch:** `exp-pg01-pack-shortcut-hardneg`
- **Track:** `track3` (mandatory `0-CU` local CPU pre-gate ahead of `W13-C1` and `W13-C2` GPU launches)
- **Compute / Privacy:** `0 CU` (100% local CPU), `0` CASMI files read, `0` `IK14` leakage (`15,330` `collect_banned_keys()` strictly excluded)
- **Gate Verdict:** **`PASS` (`INFRA`)** — all four `PG-01` deliverables verified and unit-tested.

## Summary of Findings & Gate Outputs

1. **Severe Baseline Domain Shortcut (`AUC = 0.9939`):** Without augmentation, a 5-fold `IK14`-disjoint `HistGradientBoostingClassifier` separates `sim_spectra.parquet` (`glacier_v2_coconut`, `glacier_v2_cho50k`) from `real_spectra.parquet` (`real_e180`, `real_other`) on the shared 3-adduct support (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, without using the adduct feature) at **`HGBC AUC = 0.99389`** and **`LogReg AUC = 0.98976`**. The top shortcut features are `num_peaks` (`99.9–100.0%` of simulated spectra hit the 100-peak cap vs `22.0%` `real_e180` and `8.0%` `real_other`), `frac_lt_001` (`32.4–43.1%` of simulated peaks lie below the `0.001` real cleaning floor vs `0.0%` in `real_spectra`), `ce_ev_clipped` / `is_stepped_ce` (`100%` stepped `40 eV` in `glacier_v2_coconut`, `0%` in `glacier_v2_cho50k`), and `min_inten` / `q50_inten`.
2. **CPU On-the-Fly Sim-Matching Augmentation (`AUC = 0.5198 < 0.60` PASS):** Pure-NumPy online real-profile pairing ([`sim_augment.py`](sim_augment.py), [`sim_augmentation_spec.json`](sim_augmentation_spec.json)) pairs each simulated spectrum on-the-fly with a random real spectrum template from the training split of `real_spectra.parquet` (`1.5M` pool), applying intensity-weighted survival thinning (`I^0.65`), `13C` (`+1.00335 Da`) backfill when precursor stripping leaves `len(frags) < target_n_peaks`, rank-order-preserving intensity mapping with boundary-safe log-normal jitter (`sigma = 0.03`), precursor-ratio alignment, and joint `(ce_ev, is_stepped_ce)` alignment. This drives held-out `IK14`-disjoint `sim_aug vs real` down to **`HGBC AUC = 0.51975`** and **`LogReg AUC = 0.51152`** (`< 0.60` target), collapses 5-class OvR AUC on `glacier_v2_coconut` (`0.99862 -> 0.51156`) and `glacier_v2_cho50k` (`0.99664 -> 0.50635`), and improves zero-shot `sim vs enveda_0_4` (`0.001`-cleaned) alignment from `0.98337 -> 0.88883` (`LogReg 0.96773 -> 0.74990`), beating `real_other vs enveda_0_4` (`0.99321`) and tracking `real_e180 vs enveda_0_4` (`0.83558`).
   - **Adduct-Ratio Note for `W13-C1` / `W13-C2`:** Including `adduct_id` leaves `sim_aug vs real` at `HGBC = 0.67670` (`LogReg = 0.60584`, `adduct_id` permutation drop `0.1628`) purely because `sim_spectra` is `50% [M+H]+ / 45% [M-H]- / 5% [M+CH2O2-H]-` while `real_spectra` is `71% / 24% / 4.5%`. Trainers should sample simulated adducts in the same ratio as real shared-3 adducts inside each batch.
3. **Tanimoto-Stratified Hard Negatives (`formula_hard_negatives_tanimoto_v2_csr.npz`):** Built via vectorized `uint64` popcount (`np.bitwise_count`) over `morgan4096_packed.npy` (cross-checked against `build/formula_to_isomer/index`: `104,856 / 104,926` training formulas present) with `cap_cho = 128`, `cap_other = 32`, and **`0` `IK14` leakage** against all `15,330` `collect_banned_keys()`.
   - **Worktree artifact (pending fresh reviewer `PASS` before main `build/` install):**
     - Path: `/home/dean/mass-spec-exp-pg01-pack-shortcut-hardneg/build/w13_unified_timstof_pack/formula_hard_negatives_tanimoto_v2_csr.npz`
     - Size: `69,543,995` bytes (`66.32 MiB`)
     - SHA-256: `87e75cde2c14cfe37d550b72571d02d7cf6b272b850e0dd64f143472ad357f19`
   - **Stratification impact (`v1 CSR` -> `v2 CSR`):** Global `0.45 <= Tanimoto < 0.95` share nearly doubled from **`12.67% -> 24.75%`** across `17,828,410` edges (`675,414` query molecules), near-duplicate `>= 0.95` collisions dropped from `3.98% -> 0.009%`, and **`100.0%` (`337,656 / 337,656`)** of training molecules with at least one close isomer in their same-formula pool now have **`>= 50%`** of their sampled negatives in `0.45 <= Tanimoto < 0.95` (up from `6.87%` in `v1` — a `7.3x` increase).
4. **`attention_mask_mode` Contract Audit (Critical Spec Correction):**
   - `pipeline/flare/model.py:92` defaults `DEFAULT_DREAMS_ARGS["attention_mask_mode"] = "legacy_query"`.
   - Both `pipeline/flare/_dreams.py:156` and `pipeline/isomer_rank/dreams_layers.py:157` define `ATTENTION_MASK_MODES = ("legacy_query", "key")`.
   - Passing `"key_padding"` (written in the spec prose) raises **`ValueError: unknown attention_mask_mode 'key_padding'; expected one of ('legacy_query', 'key')`**.
   - **Mandatory `W13-C1` / `W13-C2` Config:** Pass **`attention_mask_mode="key"`** explicitly to `FlareMaxSimModel.build(...)` (`pipeline/flare/model.py:1187`), `FlareMaxSimModel.from_pretrained(...)` (`pipeline/flare/model.py:1266`), and ranker `DreamsBackbone` constructors.

---

## 1. Domain-Shortcut Classifier Results (5-Fold `IK14`-Disjoint CV)

Evaluated on `8,000` spectra per major domain (`real_e180`, `real_other`, `glacier_v2_coconut`, `glacier_v2_cho50k`) plus all `718` `enveda_0_4` spectra (folds `0..4` only; `590` on shared 3 adducts; zero `external_check` or CASMI reads).

| Comparison (Shared 3 Adducts, No Adduct Feature) | Baseline HGBC AUC | Baseline LogReg AUC | Augmented HGBC AUC | Augmented LogReg AUC |
|---|---:|---:|---:|---:|
| **`sim` vs `real` (`e180` + `other`)** | **0.99389** | **0.98976** | **0.51975** | **0.51152** |
| `sim` vs `real` (with `adduct_id`) | 0.99615 | 0.99295 | 0.67670 | 0.60584 |
| `sim` vs `enveda_0_4` (`0.001`-cleaned) | 0.98337 | 0.96773 | 0.88883 | 0.74990 |
| `glacier_v2_coconut` vs `real_e180` | 0.99628 | 0.99506 | 0.73819 | 0.72719 |
| `glacier_v2_coconut` vs `real_other` | 1.00000 | 0.99948 | 0.77261 | 0.75477 |
| `glacier_v2_coconut` vs `enveda_0_4` (`0.001`-cleaned) | 0.99319 | 0.97818 | 0.88734 | 0.74807 |
| `glacier_v2_cho50k` vs `real_e180` | 0.99127 | 0.98893 | 0.74113 | 0.72507 |
| `glacier_v2_cho50k` vs `real_other` | 0.99992 | 0.99935 | 0.77430 | 0.75126 |
| `glacier_v2_cho50k` vs `enveda_0_4` (`0.001`-cleaned) | 0.98703 | 0.98056 | 0.89028 | 0.74965 |
| Reference: `real_e180` vs `enveda_0_4` (`0.001`-cleaned) | 0.83558 | 0.70420 | 0.83558 | 0.70420 |
| Reference: `real_other` vs `enveda_0_4` (`0.001`-cleaned) | 0.99321 | 0.93209 | 0.99321 | 0.93209 |
| **5-Class OvR Macro AUC** | **0.97926** | **0.95495** | **0.71391** | **0.67910** |
| 5-Class OvR: `glacier_v2_coconut` | 0.99862 | 0.99760 | **0.51156** | **0.50432** |
| 5-Class OvR: `glacier_v2_cho50k` | 0.99664 | 0.99541 | **0.50635** | **0.50014** |

### Top Baseline Shortcut Features (Permutation AUC Drop on Fold 0)

1. `num_peaks`: `0.12552`
2. `frac_lt_001`: `0.04777`
3. `ce_ev_clipped`: `0.00698`
4. `min_inten`: `0.00584`
5. `q50_inten`: `0.00495`

After augmentation, the largest single-feature permutation AUC drop across all 23 features is `0.01209` (`min_inten`).

---

## 2. Tanimoto-Stratified Hard Negatives (`v1` vs `v2`)

| Metric | Existing `v1` CSR (`cap_other=8`, uniform) | New `v2` CSR (`cap_cho=128`, `cap_other=32`, stratified) |
|---|---:|---:|
| Query molecules indexed | Formula-level (`104,848` formulas) | Per-query (`675,414` train `mol_idx`) |
| Total negative edges | `1,358,759` (formula slots) | `17,828,410` (mean `53.97` CHO / `13.82` non-CHO) |
| `Tanimoto < 0.30` | `78.11%` | `70.44%` |
| `0.30 <= Tanimoto < 0.45` | `5.24%` | `4.80%` |
| **`0.45 <= Tanimoto < 0.95` (close hard isomers)** | **`12.67%`** | **`24.75%`** |
| `Tanimoto >= 0.95` (near-duplicate collisions) | `3.98%` | `0.009%` |
| Queries with `>= 1` close isomer sampled | `33.21%` | **`50.00%`** (`337,656 / 675,414`) |
| Queries with `>= 50%` close isomers | `6.87%` | **`50.00%`** (**`100.0%`** compliance when available) |
| Banned `IK14` leaks (`15,330` `collect_banned_keys()`) | `0` | **`0`** |

CSR arrays in `formula_hard_negatives_tanimoto_v2_csr.npz`: `query_mol_indices` (`int32`), `query_formula_keys` (`uint64`), `query_is_cho` (`bool`), `indptr` (`int64`), `mol_indices` (`int32`, valid indices into `molecules.parquet` and `morgan4096_packed.npy`), `tanimoto_q8` (`uint8`, `round(T * 255)`), `cap_cho` (`int32(128)`), `cap_other` (`int32(32)`).

---

## 3. Artifacts & Reproducibility

- [`sim_augment.py`](sim_augment.py): Pure-NumPy CPU on-the-fly sim-matching augmentation module (`0` `torch` imports).
- [`sim_augmentation_spec.json`](sim_augmentation_spec.json): Reproducible augmentation parameters, verified AUC metrics, and `attention_mask_mode="key"` contract.
- [`run_pg01_domain_audit.py`](run_pg01_domain_audit.py): Reproducible `0-CU` domain-shortcut audit script (`domain_audit.json`).
- [`build_hard_negatives_v2.py`](build_hard_negatives_v2.py): Vectorized `uint64` popcount builder for `formula_hard_negatives_tanimoto_v2_csr.npz` (`hard_negatives_v2_audit.json`).
- [`audit_report.json`](audit_report.json): Combined machine-readable audit report.
- [`summary.json`](summary.json): Registry-validated `experiment_summary/v1` record (`INFRA`).
- [`pipeline/tests/test_pg01_pack_audit.py`](../../tests/test_pg01_pack_audit.py): Unit, determinism, rank-order, `attention_mask_mode`, main-build write-guard, Tanimoto parity, and `0`-leakage tests.
