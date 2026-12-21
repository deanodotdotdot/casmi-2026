# Wave 14-3 T24 — Unlabelled Real Bruker timsTOF NP Style Templates (`DROP`)

- **Branch:** `exp-w14-t24-timstof-templates`
- **Track:** Track 3 (Spectral modeling / sim-to-real augmentation)
- **Compute / Leakage:** `0 CU` local CPU (`46.72s` template build + `120.88s` PG-01 kill-test + `14.72s` descriptive stats), `0` CASMI files read, `0` labels used from unlabelled pools, `836` spectra overlapping `enveda_0_4` (folds 0-4, `<= 10 ppm` & cosine `>= 0.90`) excluded.
- **Verdict:** **`DROP`** (failed mandatory `<= 0.75` HGBC AUC kill gate: `timstof_np_unlabelled` vs `enveda_0_4` clean001 shared-3 HGBC AUC = **`0.99071`** `[0.98519, 0.99542]`, regressing `+0.10188` vs `"legacy"` `0.88883` `[0.86773, 0.90809]` and `+0.00734` vs unaugmented `raw` `0.98337` `[0.97802, 0.98808]`).

## Hypothesis

Replacing legacy `PG-01` `real_mix` templates (`~54.2%` `real_combined_e180` + `~45.8%` other real spectra) in `pipeline/subformula_ranker/sim_augment.py` (`template_source="legacy"`) with adduct-, polarity-, precursor-m/z-, and collision-energy-matched unlabelled real Bruker `timsTOF` natural-product spectra from the `516k` pool (`timsbench_27studies_spectra.parquet` + `track3_timstof_ssl_piper/spectra.parquet`) closes the `0.88883` `enveda_0_4` domain-classifier gap to `<= 0.75` HGBC AUC for `W13-C1` / `T25` / `T28` / `T32` training.

## Unlabelled Bruker timsTOF Template Pool

Built by [`build_timstof_template_table.py`](build_timstof_template_table.py) (audit in [`template_table_audit.json`](template_table_audit.json)):

| Pool | Rows on disk | Deduplicated non-overlap rows | `enveda_0_4` overlap excluded | Ingested rows |
|---|---:|---:|---:|---:|
| `build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet` | `317,375` | `287,914` (`overlaps_piper_study=False`) | `242` | `287,672` |
| `build/track3_timstof_ssl_piper/spectra.parquet` | `244,137` | `228,167` (`kept & ~excluded_overlap`) | `594` | `227,573` |
| **Combined pool** | **`561,512`** | **`516,081`** | **`836`** | **`515,245`** |

- **Template table artifact:** `/home/dean/mass-spec-exp-w14-t24-timstof-templates/build/w14_t24_timstof_templates/timstof_np_templates.npz`
  - **Size:** `455,092` bytes (`0.434 MB`, `< 5 MB` limit, pure NumPy `allow_pickle=False`)
  - **SHA-256:** `8b3b2fcc2e8daefad4fb5ba5458e10e40c91d1543b57136736dbbbd8da996a62`
  - **Structure:** `47` `(polarity, adduct_class, mz_bin, ce_bin)` bins, `14,309` reservoir-sampled real `timsTOF` templates storing peak count, 16-knot intensity quantiles, precursor Survival Yield (`SY`), CE metadata, and low-intensity unassigned noise-peak statistics.

## Mandatory 0-CU Kill-Test Results (Exact PG-01 Protocol)

Evaluated by [`run_t24_domain_killtest.py`](run_t24_domain_killtest.py) (exact `PG-01` 5-fold `IK14`-disjoint `GroupKFold` HGBC + Logistic Regression on the 23 model-visible spectrum features, `n_per_domain=8000`, `seed=20261204`, `500`-replicate `IK14`-cluster bootstrap 95% CIs; verbatim from [`domain_killtest.json`](domain_killtest.json)):

### Primary: `GLACIER v2` (`glacier_v2_coconut` + `glacier_v2_cho50k`, `n=16,000`) vs `enveda_0_4` (`clean001`, shared-3 adducts `n=590`; `15,508` unique `IK14`)

| Arm | `clean001` shared-3 HGBC AUC [95% CI] | `clean001` shared-3 LogReg AUC [95% CI] | `raw` shared-3 HGBC AUC [95% CI] | `clean001` `[M+H]+`-only HGBC AUC [95% CI] |
|---|---:|---:|---:|---:|
| `raw` (unaugmented) | `0.98337` `[0.97802, 0.98808]` | `0.96773` `[0.96008, 0.97491]` | `0.95226` `[0.9405, 0.96328]` | `0.97266` `[0.9643, 0.98144]` |
| `legacy` (`PG-01` `real_mix`) | `0.88883` `[0.86773, 0.90809]` | `0.74990` `[0.71786, 0.77578]` | `0.96353` `[0.95428, 0.97169]` | `0.88498` `[0.85754, 0.91151]` |
| **`timstof_np_unlabelled`** | **`0.99071`** `[0.98519, 0.99542]` | `0.96373` `[0.95476, 0.97243]` | `0.99129` `[0.98574, 0.99563]` | `0.99105` `[0.98362, 0.99718]` |
| `timstof_np_unlabelled_keep_sim_ce` (ablation) | `0.97597` `[0.96599, 0.98466]` | `0.93939` `[0.92604, 0.95159]` | `0.97850` `[0.96891, 0.98726]` | `0.98391` `[0.97203, 0.99387]` |

### Alkali Check: `[M+Na]+` `ICEBERG` (`n=2,000`, `e20/e40/e60`) vs `enveda_0_4` `[M+Na]+` (`clean001`, `n=44`)

| Arm | HGBC AUC [95% CI] | LogReg AUC [95% CI] |
|---|---:|---:|
| `raw_iceberg_mna_vs_enveda04_mna` | `0.99943` `[0.99863, 0.99994]` | `0.99806` `[0.99399, 1.0]` |
| `timstof_alkali_iceberg_mna_vs_enveda04_mna` | `0.97984` `[0.96057, 0.99542]` | `0.97022` `[0.94869, 0.98732]` |

## Why It Failed

Descriptive statistics below are computed by [`compute_descriptive_stats.py`](compute_descriptive_stats.py) and stored verbatim in [`descriptive_stats.json`](descriptive_stats.json):

| Dataset / Pool | Rows | Median `num_peaks` | Median `min_inten` | Median `q50_inten` | Median `frac_lt_01` | Median `prec_ratio` | `frac_stepped_ce` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` (`clean001`, all) | `718` | `71.0` | `0.00251` | `0.01079` | `0.4718` | `0.00303` | `0.3440` (`247/718`) |
| `enveda_0_4` (`clean001`, shared-3) | `590` | `72.0` | `0.00216` | `0.00999` | `0.5000` | `0.00252` | `0.3119` (`184/590`) |
| `timsbench_27studies` (non-piper, 20k sample) | `20,000` | `22.0` | `0.04414` | `0.12043` | `0.0000` | `0.09455` | `0.1736` (`0.1738` full `287,914`) |
| `piper_ssl` (kept non-overlap, 20k sample) | `20,000` | `33.0` | `0.01364` | `0.07947` | `0.0000` | `1.00000` | `0.0000` (`0/228,167`) |
| `timstof_np_unlabelled` augmented sims | `16,000` | `12.0` | `0.06494` | `0.18017` | `0.0000` | `0.00767` | `0.4164` |

1. **Intensity floor & dynamic range mismatch:** `enveda_0_4` (`clean001`, all `718` / shared-3 `590`) has median `num_peaks = 71.0 / 72.0`, `min_inten = 0.00251 / 0.00216`, `q50_inten = 0.01079 / 0.00999`, `frac_lt_005 = 0.2279 / 0.2683`, and `frac_lt_01 = 0.4718 / 0.5000`. In contrast, `timsbench_27studies` (`20,000`-row sample of `287,914` non-piper rows) has median `num_peaks = 22.0`, `min_inten = 0.04414` (`17.6x` higher floor than `enveda_0_4` all), `q50_inten = 0.12043`, and `frac_lt_01 = 0.0000`; `piper_ssl` (`20,000`-row sample of `228,167` kept rows) has median `num_peaks = 33.0`, `min_inten = 0.01364` (`5.4x` higher floor), `q50_inten = 0.07947`, `frac_lt_01 = 0.0000`, and `precursor_peak_ratio = 1.00000`.
2. **Collision-energy, stepped-CE, and protonated-bin sparsity mismatch:** `enveda_0_4` spans `20–80 eV` (median `40.0 eV`, `0%` missing CE, `31.19%` stepped CE on shared-3). In `timsbench_27studies` (`287,914` non-piper rows), `138,879` rows (`48.24%`) have missing CE, while `build_timstof_template_table.py`'s stepped-CE rule (`","` or `"-"` in `ce_raw`) flags `50,046 / 287,914` (`17.38%`) of non-piper `timsbench_27studies` rows (MZmine merged near-identical CEs like `[30.16, 30.14]`) and `2,102 / 14,309` (`14.69%`) of stored templates as stepped (`piper_ssl` is `100%` single `20 eV`, `0` stepped). Combined with exact adduct/CE bin matching — where `[M+H]+` sims match protonated bins built from only `2,782` labelled `timsbench_27studies` rows (`0.54%` of the `515,245` ingested pool, yielding median `10.0` peaks on the `5,412` CE-40 `[M+H]+` sims and `12.0` peaks overall) — `41.64%` of augmented sims carry the stepped-CE flag (overshooting `enveda_0_4` shared-3's `31.19%`). Even when preserving `GLACIER v2` sim CE (`timstof_np_unlabelled_keep_sim_ce`), HGBC AUC remains `0.97597` (`0.98391` on `[M+H]+`) because peak-count, intensity-floor, and precursor-ratio distributions remain far from `enveda_0_4`.
3. **Polarity coverage:** Both unlabelled `timsTOF` pools are `100%` positive mode (`0` negative-mode spectra), though the failure is identical on `[M+H]+`-only (`0.99105` vs `legacy` `0.88498`), confirming polarity is not the root cause.
4. **Why `"legacy"` beats it:** `"legacy"` `PG-01` `real_mix` already contains `54.21%` (`7,791 / 14,371` shared-3 eval rows) `real_combined_e180` (Bruker `timsTOF` acquired with `20–80 eV` stepped CE and `~0.001` floor, closely matching `enveda_0_4`), which is why `"legacy"` achieves `0.88883` (`LogReg 0.74990`) while the `516k` public unlabelled `timsTOF` pools move simulated spectra *away* from `enveda_0_4` (`0.99071`).

## Proposed `pipeline/docs/graveyard.jsonl` Line (9 Keys)

```json
{"id": "w14-t24-timstof-templates-05dec", "date": "2026-12-05", "track": "track3", "idea": "W14-3 T24: Replace legacy PG-01 real_mix templates in sim_augment.py with adduct/mass/polarity/CE-matched unlabelled real Bruker timsTOF NP style templates from the 516k pool (timsbench_27studies + piper_ssl) to close the 0.889 Enveda domain-classifier gap to <=0.75 AUC", "verdict": "DROP", "evidence": "0-CU exact PG-01 5-fold IK14-disjoint HGBC/LogReg kill-test vs enveda_0_4 clean001 shared-3 (n=16,000 sim vs 590 enveda_0_4, 0 CASMI reads, 515,245 overlap-free pool rows -> 0.434 MB 47-bin 14,309-template NPZ): raw GLACIER v2 HGBC=0.98337 [0.97802,0.98808] (LogReg 0.96773), legacy PG-01 HGBC=0.88883 [0.86773,0.90809] (LogReg 0.74990), timstof_np_unlabelled HGBC=0.99071 [0.98519,0.99542] (LogReg 0.96373, +0.10188 worse than legacy, >0.75 kill gate). Same failure on [M+H]+-only (0.99105 vs legacy 0.88498), keep-sim-CE ablation (0.97597), and ICEBERG [M+Na]+ alkali templates vs enveda_0_4 [M+Na]+ (0.99943 -> 0.97984).", "why_failed": "Public unlabelled timsTOF pools (timsbench_27studies MZmine/MetaboScape and Piper 20 eV) are heavily intensity-thresholded (median min_inten 0.0136-0.0441 vs 0.00251 on enveda_0_4, median 22-33 peaks vs 71, 0% negative mode; 48.24% missing CE and 17.38% MZmine merged-CE stepped flags on timsbench, with only 2,782 labelled protonated rows [0.54% of pool] yielding median 10 peaks on CE-40 [M+H]+ sims and 41.64% stepped sims vs 31.19% on enveda_0_4 shared-3), whereas legacy PG-01 real_mix already includes 54.21% (7,791/14,371) real_combined_e180 timsTOF spectra with 20-80 eV stepped CE and 0.001 floor.", "rule": "Do not replace legacy PG-01 real_mix templates in sim_augment.py with timsbench_27studies or piper_ssl unlabelled timsTOF style templates for W13-C1/T25/T28/T32; keep legacy PG-01 templates (or e180-matched high-dynamic-range stepped-CE timsTOF templates) as default.", "ref": "pipeline/results/w14_t24_timstof_templates/README.md"}
```

## Artifacts

- [`build_timstof_template_table.py`](build_timstof_template_table.py): Unlabelled 516k `timsTOF` template builder with `enveda_0_4` overlap audit.
- [`template_table_audit.json`](template_table_audit.json): Exact row counts, overlap exclusions, bin stats, and `.npz` SHA-256.
- [`run_t24_domain_killtest.py`](run_t24_domain_killtest.py): Exact `PG-01` 5-fold `IK14`-disjoint kill-test script.
- [`domain_killtest.json`](domain_killtest.json): Full HGBC/LogReg AUCs, 95% bootstrap CIs, permutation importances, and `[M+Na]+` ICEBERG alkali check.
- [`compute_descriptive_stats.py`](compute_descriptive_stats.py): Descriptive statistics script backing all pool/Enveda/augmented-sim summary numbers.
- [`descriptive_stats.json`](descriptive_stats.json): Exact descriptive statistics cited verbatim in this report.
- [`summary.json`](summary.json): Validated `experiment_summary/v1` record.
