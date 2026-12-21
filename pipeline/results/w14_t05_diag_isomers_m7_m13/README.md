# Wave 14 T05 (`M13`): Structural Edit-Type Close-Isomer Matrix Across All 11+ Channels (0 CU)

Branch `exp-w14-t05-diag-m7-m13` (`0` GPU CU, 100% local CPU, `0` CASMI files read, excludes `fold == "external_check"`).

## Executive Summary

Extending `PG-04`'s close-isomer protocol (same molecular formula, Morgan `r=2` 2048-bit `Tanimoto >= 0.50`, shortlist true-vs-rival pairs) across all `20,961` `dev04` close-isomer pairs (`10,294` on `np_0_4`, `2,178` on `enveda_0_4`, `91` on `timsbench`, `8,025` on `public_np_0_4`, `10,667` on `gnps_0_4`; `18,127` unique SMILES pairs) and all channels reveals five findings.

**Primary `W13-C1 H1+H2` definition:** All primary `W13-C1 H1+H2` metrics (`w13c1_h12_shipped_75_25`) use the exact shipped pipeline blend `0.75 * z_h2 + 0.25 * z_h1_bce` with z-scores computed over each molecule's shortlist ([`scorer.py`](../../subformula_ranker/scorer.py#L97-L108), [`config.py`](../../config.py#L234)). The unshipped `50/50` all-candidate `h12_blend` column from `w13c1_v2_dev04_scores.parquet` is retained separately and explicitly labelled `w13c1_h12_50_50_not_shipped` for comparison.

1. **`W13-C1 H1+H2 (75/25 shipped)` is the point-estimate leader among standalone spectral channels on close isomers** (`0.900` on `enveda_0_4`, `0.860` on `np_0_4`, `0.849` on `dev_0_4`), beating `FLARE v2` by `+0.082 [+0.042, +0.121]` on `enveda_0_4` and `+0.048 [+0.031, +0.065]` on `np_0_4`, and beating `GLACIER v2` on `dev_0_4` (`+0.015 [+0.002, +0.028]`; the 95% CIs vs `GLACIER v2` cross zero on `enveda_0_4` `[−0.001, +0.084]` and `np_0_4` `[−0.008, +0.030]`). It rescues **`72.5%`** of `GLACIER v2`'s close-isomer failures on `np_0_4` (`79.1%` on `enveda_0_4`, `71.0%` on `timsbench`).
2. **Positional `-CH3/-OCH3` and positional `-OH` are the hardest edit types — and where shipped `W13-C1 H1+H2` delivers its largest statistically significant gains on `np_0_4`**:
   - `methyl_methoxy_position` (`n=842` `np_0_4`, all polarities): `GLACIER v2` drops to `0.728` (`0.783` `pos_only` `n=313`, `0.500` `neg_only` `n=79`, `0.731` `both_pol` `n=442`) and `FLARE v2` to `0.711`, whereas shipped `W13-C1 H1+H2` reaches **`0.828`** (`+0.101 [+0.052, +0.151]` vs `GLACIER v2`, `+0.116 [+0.076, +0.160]` vs `FLARE v2`).
   - `hydroxyl_position` (`n=1,328` `np_0_4`): shipped `W13-C1 H1+H2` reaches **`0.853`** (`+0.055 [+0.012, +0.096]` vs `GLACIER v2` `0.799`, `+0.068 [+0.030, +0.103]` vs `FLARE v2` `0.785`). On `enveda_0_4` (`n=350`), shipped `W13-C1` beats `FLARE v2` (`+0.097 [+0.021, +0.165]`), while `W13-C1 − GLACIER v2` (`+0.066 [-0.009, +0.135]`) crosses zero.
   - `sugar_position` on `enveda_0_4` (`n=527`): shipped `W13-C1 H1+H2` reaches **`0.939`**, beating `FLARE v2` (`+0.135 [+0.043, +0.230]`), while `W13-C1 − GLACIER v2` (`+0.097 [-0.005, +0.213]`) crosses zero.
3. **`W13-C1` `H1` and `H2` specialize in complementary edit types**, explaining why `H1+H2` (`0.860` `np_0_4`, `0.900` `enveda_0_4`) beats both `H1` (`0.755` / `0.807`) and `H2` (`0.803` / `0.824`) by `+5–10 pp`:
   - **`H1` (fingerprint head)** leads `hydroxyl_position` (`0.822` vs `H2` `0.772` on `np_0_4`; `0.854` vs `0.771` on `enveda_0_4`) and `enveda_0_4` `sugar_position` (`0.932` vs `0.803`, rescuing `96.4%` of `GLACIER v2` failures).
   - **`H2` (subformula-peak head)** leads `methyl_methoxy_position` (`0.771` vs `H1` `0.671`), `ring_scaffold_change` (`0.791` vs `0.727`), `other_functional_group` (`0.857` vs `0.744`), `[M-H]-_only` (`0.854` vs `0.689`), and `CHNO` (`0.830` vs `0.790`).
4. **`[M+Na]+_only` adduct coverage gap (`GLACIER v2` absent)**: `GLACIER v2` has `0%` coverage on `[M+Na]+_only`. On `dev_0_4 [M+Na]+_only` (`137` pairs across `19` molecules: `8` of `19` molecules and `94` of `137` pairs from GNPS stress, `11` molecules from `np_0_4`), `ICEBERG` backfill is `0.474 [0.342, 0.697]` and `combiner_v2 (spectral)` is `0.686 [0.579, 0.752]`, whereas shipped `W13-C1 H1+H2` reaches `0.796 [0.574, 0.916]` (molecule-clustered paired difference vs `ICEBERG` = `+0.321 [-0.032, +0.534]`, 95% CI crosses zero) and `FLARE v2` `0.766 [0.575, 0.889]`. On `np_0_4 [M+Na]+_only` (`43` pairs across `11` molecules), sample size is small and 95% CIs are wide: shipped `W13-C1 H1+H2` is `0.605 [0.395, 0.813]` vs `ICEBERG` `0.546 [0.322, 0.813]` (both 95% CIs covering `0.50`), `W13-C1 H2` `0.674 [0.447, 0.904]`, `FLARE v2` `0.651 [0.391, 0.865]`, and `combiner_v2 (spectral)` `0.698 [0.509, 0.871]`.
5. **Stereoisomers (`n = 0` in shortlist)**: `competition_key()` ([`structures.py`](../../formula_to_isomer/structures.py#L84-L103)) removes stereochemistry and canonicalizes tautomers before taking `InChIKey[:14]`. Because shortlist candidates are deduplicated by `competition_key`, zero (`0 / 221,437`) same-formula pairs share a flat `IK14` or `competition_key`; pure stereoisomers never compete as rivals under the competition metric.

---

## 1. Pairwise Close-Isomer Accuracy by Dataset (`Tanimoto >= 0.50`)

Pairwise win rate (`1.0` if `score(true) > score(rival)`, `0.5` tie, `0.0` loss) over all pairs where both candidates have finite scores. `Reference` uses `lib_twins_t1a` and covers the **`1,328` of `2,654`** close-isomer pairs where `has_ref` is true for both members and `lib_twins_t1a` has finite values for both members.

| Dataset Slice | Pairs (Mols) | `GLACIER v2` | `ICEBERG` | `ranker_ens4` | `FLARE v1` | `FLARE v2` | `W13-C1 H1` | `W13-C1 H2` | `W13-C1 (75/25 ship)` | `W13-C1 (50/50 unship)` | `comb_v2 (spec)` | `comb_v2 (tot)` | `Reference` (`n`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` | 2,178 (160) | 0.859 | — | 0.855 | 0.827 | 0.818 | 0.807 | 0.824 | **0.900** | 0.898 | 0.941 | 0.979 | 0.915 (165) |
| `timsbench` | 91 (15) | 0.659 | — | 0.819 | **0.824** | 0.769 | 0.637 | 0.714 | 0.758 | 0.769 | 0.912 | 0.978 | 1.000 (8) |
| `public_np_0_4` | 8,025 (677) | 0.849 | 0.546 (43) | 0.824 | 0.801 | 0.811 | 0.743 | 0.798 | **0.850** | 0.847 | 0.916 | 0.957 | 0.776 (942) |
| **`np_0_4`** | **10,294 (852)** | 0.850 | 0.546 (43) | 0.831 | 0.807 | 0.812 | 0.755 | 0.803 | **0.860** | 0.857 | 0.921 | 0.962 | 0.799 (1,115) |
| `np_cho` | 8,186 (600) | 0.853 | 0.536 (42) | 0.836 | 0.806 | 0.811 | 0.749 | 0.798 | **0.856** | 0.853 | 0.920 | 0.956 | 0.794 (1,021) |
| `np_chno` | 1,983 (229) | 0.842 | 1.000 (1) | 0.815 | 0.815 | 0.824 | 0.790 | 0.830 | **0.885** | 0.883 | 0.932 | 0.989 | 0.844 (90) |
| `gnps_0_4` | 10,667 (1,613) | 0.819 | 0.442 (94) | 0.764 | 0.797 | 0.797 | 0.671 | 0.809 | **0.838** | 0.831 | 0.893 | 0.936 | 0.866 (213) |
| **`dev_0_4`** | **20,961 (2,465)** | 0.834 | 0.474 (137) | 0.797 | 0.802 | 0.805 | 0.712 | 0.806 | **0.849** | 0.844 | 0.907 | 0.949 | 0.809 (1,328) |

---

## 2. Structural Edit-Type Matrix (`RDKit rdFMCS`)

Every `Tanimoto >= 0.50` pair was classified into 6 mutually exclusive edit types using RDKit `rdFMCS` (`CompareElements`, `CompareOrderExact`, `RingMatchesRingOnly=True`, `CompleteRingsOnly=True`, 1-second timeout), sp3 pyranose/furanose glycoside detection (excluding lactones), generic Bemis-Murcko scaffolds, and preserved functional-group profiles.

**Classifier caveats:**
- **1-second `rdFMCS` timeouts:** `2,153 / 18,127` (`11.9%`) unique pairs hit the 1-second `rdFMCS` timeout (returning best-so-far MCS). On `np_0_4`, timeout rates by edit type are `40.6%` (`1,181 / 2,909`) for `sugar_position`, `14.5%` (`193 / 1,328`) for `hydroxyl_position`, `8.4%` (`261 / 3,094`) for `other_functional_group`, `8.2%` (`174 / 2,121`) for `ring_scaffold_change`, and `5.6%` (`47 / 842`) for `methyl_methoxy_position`.
- **`sugar_position` boundary rule:** When both pair members share the same number of detected sugar rings (`>= 1`), the classifier assigns `sugar_position` if non-MCS atoms touch a sugar ring OR if the full-molecule generic Bemis-Murcko scaffold differs. On `np_0_4`, `2,250 / 2,909` (`77.3%`) have non-MCS atoms touching a sugar ring, while `659 / 2,909` (`22.7%`) are assigned via differing aglycone/linker scaffolds with no non-MCS atom touching a sugar ring.

### `np_0_4` (`10,294` pairs, `852` queries)

| Edit Type | Pairs (Mols) | `GLACIER v2` | `ranker_ens4` | `FLARE v1` | `FLARE v2` | `W13-C1 H1` | `W13-C1 H2` | `W13-C1 (75/25 ship)` | `comb_v2 (spec)` | `Reference` (`n`) | `W13(ship) − GL` [95% CI] | `GL`-Fail Rescue (`W13 ship` / `FL2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(a) hydroxyl_position` | 1,328 (306) | 0.799 | 0.826 | 0.811 | 0.785 | 0.822 | 0.772 | **0.853** | 0.931 | 0.788 (156) | **`+0.055 [+0.012, +0.096]`** | **76.3%** / 65.0% |
| `(b) methyl_methoxy_position` | 842 (281) | 0.728 | 0.730 | 0.726 | 0.711 | 0.671 | 0.771 | **0.828** | 0.850 | 0.727 (139) | **`+0.101 [+0.052, +0.151]`** | **73.8%** / 60.9% |
| `(c) sugar_position` | 2,909 (193) | **0.865** | 0.836 | 0.803 | 0.823 | 0.782 | 0.778 | 0.857 | 0.922 | 0.790 (305) | `-0.008 [-0.052, +0.037]` | **71.2%** / 61.6% |
| `(d) ring_scaffold_change` | 2,121 (506) | 0.827 | 0.796 | 0.776 | 0.784 | 0.727 | 0.791 | **0.832** | 0.907 | 0.756 (211) | `+0.007 [-0.030, +0.041]` | **68.5%** / 65.7% |
| `(e) stereoisomer` | 0 (0) | — | — | — | — | — | — | — | — | — | Collapsed by `competition_key` | — |
| `(f) other_functional_group` | 3,094 (524) | **0.906** | 0.879 | 0.852 | 0.861 | 0.744 | 0.857 | 0.894 | 0.946 | 0.875 (304) | `-0.011 [-0.032, +0.012]` | **74.7%** / 67.7% |

### `enveda_0_4` (`2,178` pairs, `160` timsTOF queries — closest to hidden test)

| Edit Type | Pairs (Mols) | `GLACIER v2` | `ranker_ens4` | `FLARE v2` | `W13-C1 H1` | `W13-C1 H2` | `W13-C1 (75/25 ship)` | `comb_v2 (spec)` | `W13(ship) − GL` [95% CI] | `W13(ship) − FL2` [95% CI] | `GL`-Fail Rescue (`H1` / `H2` / `ship`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(a) hydroxyl_position` | 350 (66) | 0.814 | 0.779 | 0.783 | 0.854 | 0.771 | **0.880** | 0.920 | `+0.066 [-0.009, +0.135]` | **`+0.097 [+0.021, +0.165]`** | **80.0%** / 53.8% / 75.4% |
| `(b) methyl_methoxy_position` | 200 (58) | 0.795 | 0.805 | 0.775 | 0.655 | 0.835 | **0.885** | 0.920 | `+0.090 [-0.005, +0.188]` | **`+0.110 [+0.051, +0.188]`** | 70.7% / 75.6% / **87.8%** |
| `(c) sugar_position` | 527 (30) | 0.843 | 0.916 | 0.805 | 0.932 | 0.803 | **0.939** | 0.911 | `+0.097 [-0.005, +0.213]` | **`+0.135 [+0.043, +0.230]`** | **96.4%** / 50.6% / 79.5% |
| `(d) ring_scaffold_change` | 504 (106) | 0.899 | 0.821 | 0.809 | 0.760 | 0.863 | **0.919** | 0.966 | `+0.020 [-0.024, +0.067]` | **`+0.109 [+0.051, +0.167]`** | 66.7% / **82.4%** / 80.4% |
| `(f) other_functional_group` | 597 (105) | 0.888 | **0.891** | 0.873 | 0.760 | 0.836 | 0.866 | 0.965 | `-0.022 [-0.081, +0.040]` | `-0.007 [-0.062, +0.046]` | 71.6% / 68.7% / **76.1%** |

### Polarity Breakdown of `methyl_methoxy_position` (`np_0_4`, `n=842`)

`GLACIER v2`'s `0.728` overall accuracy on `methyl_methoxy_position` spans all polarities and is weakest in negative-only mode (`0.500`), not positive-only mode (`0.783`):

| Polarity (`methyl_methoxy_position`, `np_0_4`) | Pairs (Mols) | `GLACIER v2` | `FLARE v2` | `W13-C1 H1` | `W13-C1 H2` | `W13-C1 (75/25 ship)` | `comb_v2 (spec)` | `W13(ship) − GL` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pos_only` | 313 (110) | 0.783 | 0.709 | 0.655 | 0.818 | **0.831** | 0.875 | `+0.048 [-0.014, +0.112]` |
| `neg_only` | 79 (32) | 0.500 | 0.683 | 0.797 | 0.709 | **0.873** | 0.797 | **`+0.373 [+0.186, +0.519]`** |
| `both_pol` | 442 (136) | 0.731 | 0.720 | 0.665 | 0.749 | **0.821** | 0.844 | **`+0.090 [+0.023, +0.154]`** |

---

## 3. Stratification by Polarity, Adduct Class, and Element Class (`np_0_4` + `dev_0_4` `[M+Na]+`)

| Stratum | Scope | Pairs (Mols) | `GLACIER v2` | `ICEBERG` | `ranker_ens4` | `FLARE v2` | `W13-C1 H1` | `W13-C1 H2` | `W13-C1 (75/25 ship)` | `comb_v2 (spec)` | `W13(ship) − GL` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pos_only` | `np_0_4` | 2,011 (244) | 0.807 | — | 0.777 | 0.790 | 0.754 | 0.789 | **0.839** | 0.906 | **`+0.032 [+0.001, +0.063]`** |
| `neg_only` | `np_0_4` | 2,384 (163) | 0.853 | — | 0.846 | 0.840 | 0.706 | 0.831 | **0.876** | 0.924 | `+0.024 [-0.021, +0.071]` |
| `both_pol` | `np_0_4` | 5,856 (434) | **0.863** | — | 0.844 | 0.810 | 0.778 | 0.797 | 0.862 | 0.927 | `-0.001 [-0.027, +0.026]` |
| `[M+H]+_only` | `np_0_4` | 1,263 (150) | 0.817 | — | 0.789 | 0.786 | 0.777 | 0.803 | **0.843** | 0.897 | `+0.026 [-0.011, +0.065]` |
| `[M+Na]+_any` | `np_0_4` | 2,864 (267) | 0.837 | 0.546 (43) | 0.816 | 0.801 | 0.739 | 0.784 | **0.848** | 0.919 | `+0.015 [-0.024, +0.053]` |
| `[M+Na]+_only` | `np_0_4` | 43 (11) | — | 0.546 `[0.322, 0.813]` | 0.628 | 0.651 | 0.512 | **0.674** | 0.605 `[0.395, 0.813]` | 0.698 | (no `GLACIER v2`) |
| `[M+Na]+_only` | `dev_0_4` | 137 (19) | — | 0.474 `[0.342, 0.697]` | 0.701 | 0.766 | 0.715 | 0.766 | **0.796** `[0.574, 0.916]` | 0.686 | (no `GLACIER v2`) |
| `[M-H]-_only` | `np_0_4` | 1,769 (106) | **0.903** | — | 0.885 | 0.867 | 0.689 | 0.854 | 0.882 | 0.945 | `-0.021 [-0.068, +0.026]` |
| `CHO` | `np_0_4` | 8,186 (600) | 0.853 | 0.536 (42) | 0.836 | 0.811 | 0.749 | 0.798 | **0.856** | 0.920 | `+0.004 [-0.019, +0.028]` |
| **`CHNO`** | `np_0_4` | 1,983 (229) | 0.842 | 1.000 (1) | 0.815 | 0.824 | 0.790 | 0.830 | **0.885** | 0.932 | **`+0.043 [+0.011, +0.075]`** |

---

## 4. Actionable Takeaways for `T12`, `T29`, `T30`, and `T32`

- **For `T12` (combiner / channel integration & regime weighting)**:
  - Keep **both** `W13-C1 H1` and `H2` in the blend: the shipped `75/25` blend (`0.860` `np_0_4`, `0.900` `enveda_0_4`) beats both heads alone (`H1` `0.755`/`0.807`, `H2` `0.803`/`0.824`) by `+5–10 pp`, because `H1` leads `-OH` and `enveda_0_4` glycosylation position while `H2` leads `-CH3/-OCH3`, `[M-H]-_only` (`0.854` vs `H1` `0.689`), `ring_scaffold_change`, and `CHNO`.
  - Prioritize `W13-C1` weight in **`CHNO`** (`+0.043 [+0.011, +0.075]` over `GLACIER v2`) and **`pos_only`** (`+0.032 [+0.001, +0.063]` over `GLACIER v2`). On `[M+Na]+_only` (where `GLACIER v2` is absent), `dev_0_4` (`19` mols: `8` of `19` molecules and `94` of `137` pairs from GNPS stress, `11` molecules from `np_0_4`) gives shipped `W13-C1` `0.796` vs `ICEBERG` `0.474` (molecule-clustered paired difference `+0.321 [-0.032, +0.534]`, 95% CI crosses zero), and `np_0_4` (`11` mols) is too small to separate them (`0.605` vs `0.546`, both 95% CIs covering `0.50`).
- **For `T29` / `T30` (neural ranker / `W13-C1` / `FLARE` upgrades)**:
  - Hard-negative mining for close-isomer contrastive training should explicitly oversample **`methyl_methoxy_position`** (weakest edit type across all channels: `0.711` `FLARE v2`, `0.728` `GLACIER v2`, `0.828` shipped `W13-C1`) and **`hydroxyl_position`** (`0.785` `FLARE v2`, `0.799` `GLACIER v2`).
  - `W13-C1 H1` lags `H2` sharply on `[M-H]-_only` (`0.689` vs `0.854`) and `methyl_methoxy_position` (`0.671` vs `0.771`); strengthening `H1`'s negative-mode and O-/C-methylation representation (or polarity-conditioned `H1`/`H2` weighting) is a clear target.
- **For `T32` (simulator / `GLACIER v3` / `[M+Na]+` coverage)**:
  - Confirms and sharpens `PG-04`: `GLACIER v2`'s largest close-isomer deficits are **`methyl_methoxy_position` (`0.728` overall across polarities: `0.783` `pos_only`, `0.500` `neg_only`, `0.731` `both_pol`)**, **`hydroxyl_position` (`0.799`)**, **`pos_only` overall (`0.807` vs `0.903` `[M-H]-_only`)**, and **`[M+Na]+_only` zero coverage** (where `ICEBERG` sits at `0.474–0.546`).

## Artifacts

- [`run_isomer_edit_matrix.py`](run_isomer_edit_matrix.py): Reproducible CPU-only diagnostic script (`0` CU, `0` CASMI; note that the 1-second `rdFMCS` wall-clock timeout can cause ~1–2 pair boundary variation across runs under machine load).
- [`isomer_edit_matrix.json`](isomer_edit_matrix.json): Full machine-readable matrix across all datasets, edit types, polarities, adduct classes, element classes, paired deltas, 95% cluster-bootstrap CIs, classifier diagnostics, and `GLACIER v2`-failure rescue rates.
- [`isomer_edit_matrix.csv`](isomer_edit_matrix.csv): Tidy CSV table of all slice × channel accuracies and 95% CIs.
- [`summary.json`](summary.json): `experiment_summary/v1` registry record (`verdict: "INFRA"`).
