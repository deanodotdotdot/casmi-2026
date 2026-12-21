# Wave 3-A: Non-Backfill `[M+Na]+` / `[M+K]+` ICEBERG Forward Channel (`exp-w3-iceberg-na`)

- **Verdict:** **DROP** (`0 CU`, `0` CASMI reads, strict `dev04` folds `0–4`)
- **Branch / Track:** `exp-w3-iceberg-na` (`track3`)
- **Baseline:** `wave_d_s4_t1a` on `dev04_cube` (`noref`, `twins`, `nolib`)
- **Code:** `pipeline/isomer_rank/iceberg_na_channel.py`
- **Tests:** `pipeline/tests/test_iceberg_na.py`
- **Records:** `colab_plan_dev04.json`, `pilot_diagnostics.json`, `judge_dev04_oof.json`, `judge_dev04_w010.json`, `judge_dev04_w030.json`, `summary.json`

## 1. Hypothesis

In `wave_d_s4_t1a`, `ICEBERG 2.1 timsTOF` (`iceberg_timstof_inten_best.pt`) runs only in `backfill` mode when `GLACIER v2` is absent (`NaN`). Multi-adduct molecules that have BOTH `[M+H]+`/`[M-H]-` AND `[M+Na]+`/`[M+K]+` query spectra currently ignore their `[M+Na]+`/`[M+K]+` spectra. Because alkali-metal cationized fragmentation differs from `[M+H]+`, a strictly `[M+Na]+`/`[M+K]+`-only ICEBERG forward channel (applied only to multi-adduct molecules with GLACIER coverage, `weight >= 0`, `0%` spectral-to-prior shrinkage, frozen priors) might add orthogonal discrimination without repeating `iceberg-ensemble-every-molecule-27nov`.

## 2. `dev04_cube` Coverage & Simulation Store Audit

Audited via `pipeline/isomer_rank/iceberg_na_channel.py --mode plan` (`colab_plan_dev04.json`, `0 CU`, `0` CASMI reads):

| Dataset | Total Mols (`dev04`) | Valid `[M+Na]+`/`[M+K]+` | Multi-Adduct `with_g2` (`dev04`) | Backfill-Only (`no_g2`) | Uncached Multi `(SMILES, adduct)` Pairs |
|---|---:|---:|---:|---:|---:|
| `enveda_natural_products` | 171 (168) | 35 (32 Na, 8 K) | **35 (35)** | 0 | 4,000 (3,200 Na + 800 K) |
| `timsbench_plant_standards` | 17 (17) | 9 (9 Na, 1 K) | **9 (9)** | 0 | 1,000 (900 Na + 100 K) |
| `public_natural_products` | 867 (844) | 360 (282 Na, 119 K) | **344 (336)** | 16 | 36,399 (24,973 Na + 11,426 K) |
| `gnps_timstof_stress` | 2,347 (2,341) | 376 (372 Na, 29 K) | **354 (352)** | 22 | 37,111 (34,311 Na + 2,800 K) |
| **Total (union SMILES)** | **3,402 (3,370)** | **780** | **742 (732)** | **38** | **76,180** (61,299 Na + 14,881 K) |

- Read-only `build/iceberg_timstof/simulations` holds only `379 / 61,678` (`0.61%`) multi-adduct `[M+Na]+` SMILES and `0 / 14,881` (`0.0%`) `[M+K]+` SMILES (`76,180` uncached pairs `> 10,000` CPU threshold; Colab `L4` plan estimated at `11.5 min` / `~0.93 CU` in `colab_plan_dev04.json`).
- Before requesting any Colab GPU allocation, we ran a **100% 0-CU CPU pilot** scoring **all 44 multi-adduct molecules** (`4,400` shortlist rows) on the two primary timsTOF NP target datasets: `Enveda` (35 mols) + `TIMS Bench` (9 mols).

## 3. Pilot Signal & Orthogonality (`Enveda` + `TIMS Bench`, n=44)

From `pilot_diagnostics.json`:

| Dataset (`has_na_k_with_mh`) | N | Pure ICEBERG Na/K MRR@25 (Top-1) | Pure GLACIER v2 MRR@25 (Top-1) | Within-Mol Spearman(Na/K, G2) | Within-Mol Std (Na/K vs G2) |
|---|---:|---:|---:|---:|---:|
| `enveda_natural_products` | 35 | **0.1767** (11.4%) | **0.4990** (34.3%) | mean **0.3025**, med 0.2584 | 0.0728 vs 0.1549 |
| `timsbench_plant_standards` | 9 | **0.1380** (11.1%) | **0.4005** (22.2%) | mean **0.1148**, med 0.0610 | 0.0526 vs 0.1181 |

- **Orthogonality vs Signal-to-Noise:** Within-molecule Spearman vs GLACIER v2 is indeed much lower (`0.11–0.30`) than `[M+H]+` ICEBERG (`0.66`), **but** pure `[M+Na]+`/`[M+K]+` ICEBERG MRR@25 is only `0.138–0.177` (vs `0.401–0.499` for pure GLACIER v2 and `0.8712` `noref` / `0.9242` `twins`/`nolib` for `wave_d_s4_t1a` on the same 44 molecules).

## 4. Strict 5-Fold OOF & Official `judge.py cube --tier dev04` Results

- **5-Fold OOF (`weight >= 0`, `0%` shrinkage, frozen priors):** Selected **`w = 0.0` on 5/5 folds (`{'0': 0.0, '1': 0.0, '2': 0.0, '3': 0.0, '4': 0.0}`)** for BOTH `zscore` and `raw_centered`.
- **Zero positive weight improved ANY molecule (`+0` better across every tested `w > 0`)**:

| Variant (`judge.py cube --tier dev04`) | Mode | `np_0_4` (1,029) | `enveda_0_4` (168) | `timsbench` (17) | `np_cho` (717) | `dev_pubchem_only` (501) | `has_na_k_with_mh` (44) |
|---|---|---:|---:|---:|---:|---:|---:|
| **OOF (`w = 0.0` all 5 folds)** (`judge_dev04_oof.json`) | `noref` / `twins` / `nolib` | `+0.0000` (+0/-0) | `+0.0000` (+0/-0) | `+0.0000` (+0/-0) | `+0.0000` (+0/-0) | `+0.0000` (+0/-0) | `+0.0000` (+0/-0) |
| **Fixed `w = 0.10` (`zscore`)** (`judge_dev04_w010.json`) | `noref` | `-0.0005` `[-0.0015,+0.0000]` (+0/-2) | `-0.0031` `[-0.0092,+0.0000]` (+0/-2) | `+0.0000` (+0/-0) | `-0.0000` (+0/-1) | `+0.0000` (+0/-0) | **`-0.0119`** `[-0.0455,+0.0000]` (+0/-2) |
| **Fixed `w = 0.10` (`zscore`)** (`judge_dev04_w010.json`) | `twins` | `-0.0000` (+0/-1) | `-0.0001` (+0/-1) | `+0.0000` (+0/-0) | `-0.0000` (+0/-1) | `+0.0000` (+0/-0) | **`-0.0005`** `[-0.0016,+0.0000]` (+0/-1) |
| **Fixed `w = 0.10` (`zscore`)** (`judge_dev04_w010.json`) | `nolib` | `-0.0005` `[-0.0015,+0.0000]` (+0/-2) | `-0.0031` `[-0.0092,+0.0000]` (+0/-2) | `+0.0000` (+0/-0) | `-0.0000` (+0/-1) | `+0.0000` (+0/-0) | **`-0.0119`** `[-0.0455,+0.0000]` (+0/-2) |
| **Fixed `w = 0.30` (`zscore`)** (`judge_dev04_w030.json`) | `noref` | `-0.0010` `[-0.0025,+0.0000]` (+0/-3) | `-0.0031` `[-0.0092,+0.0000]` (+0/-2) | `-0.0294` `[-0.0882,+0.0000]` (+0/-1) | `-0.0007` (+0/-2) | `+0.0000` (+0/-0) | **`-0.0233`** `[-0.0574,+0.0000]` (+0/-3) |
| **Fixed `w = 0.30` (`zscore`)** (`judge_dev04_w030.json`) | `twins` | `-0.0005` `[-0.0015,+0.0000]` (+0/-2) | `-0.0001` (+0/-1) | `-0.0294` `[-0.0882,+0.0000]` (+0/-1) | `-0.0007` (+0/-2) | `+0.0000` (+0/-0) | **`-0.0119`** `[-0.0352,+0.0000]` (+0/-2) |
| **Fixed `w = 0.30` (`zscore`)** (`judge_dev04_w030.json`) | `nolib` | `-0.0010` `[-0.0025,+0.0000]` (+0/-3) | `-0.0031` `[-0.0092,+0.0000]` (+0/-2) | `-0.0294` `[-0.0882,+0.0000]` (+0/-1) | `-0.0007` (+0/-2) | `+0.0000` (+0/-0) | **`-0.0233`** `[-0.0574,+0.0000]` (+0/-3) |

## 5. Conclusion

**DROP (`0 CU`).** Although `[M+Na]+`/`[M+K]+` ICEBERG 2.1 timsTOF is genuinely uncorrelated with GLACIER v2 (Spearman `0.11–0.30`), its standalone ranking accuracy on alkali-metal adducts (`MRR@25 = 0.138–0.177`) is far below `wave_d_s4_t1a` (`0.8712` `noref` / `0.9242` `twins` on the same 44 multi-adduct molecules). Every positive weight strictly hurts (`+0` better / `-2` to `-3` worse), and 5-fold OOF zeroes it out (`w = 0.0` on 5/5 folds). Spending `~0.93 CU` on Colab `L4` for the remaining 71,180 `public_np`/`gnps` pairs is **not warranted**. Keep ICEBERG 2.1 strictly in `backfill` mode (`wave_d_s4_t1a`).
