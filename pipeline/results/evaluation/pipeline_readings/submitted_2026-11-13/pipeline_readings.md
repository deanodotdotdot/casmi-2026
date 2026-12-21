# The pipeline on the evaluation datasets

2026-11-13. Written by [`scripts/pipeline_summary.py`](scripts/pipeline_summary.py) from [`pipeline_readings/summary.json`](pipeline_readings/summary.json), so every figure is the
records' unless it is marked **(legacy: path)** or **(board)**; [`pipeline_readings/per_molecule.csv`](pipeline_readings/per_molecule.csv) has one row per molecule and view.
Run the script again whenever the pipeline changes.

**The pipeline read here** is the current default, run over the six [evaluation datasets](README.md): 12,185 molecules in the default three-spectrum view, and the
one- and eight-spectrum views of the three small sets. Its stages:

- **the isomer stage**: a formula is handed on while one of its known structures keeps a posterior of at least 1.4e-05, at most 100 formulas (the cut by share);
- **the ranking stage, tier 0** (the default): the class prior, the literature counts and the formula score, a = 3.891, λ = 0.0999;
- **the ranking stage, tier 1**: tier 0 plus the contrastive ranker's cosine, a = 2.0887, λ = 0.5, b = 70.0; the ranker is `sim67`, trained with simulated spectra ([simulated_finetune](../simulated_finetune/README.md)); λ and b chosen by MRR@25 on the evaluation datasets' development folds since 13 November 2026 ([ranking_evidence](../isomer_rank/ranking_evidence.md));
- **the ranking stage, tier 3** (the tier submitted from 13 November 2026): tier 1's score plus the fragment terms (f = 6.1797, l = 1.3153) and the analogue term (an = 9.4392) over each molecule's first 100 candidates ([ranking_evidence](../isomer_rank/ranking_evidence.md)); its analogue search hides the molecule's own reference spectra here, in every condition. Tier 2 (the fragment terms alone) is read on its own page ([evaluation_fragments](../isomer_rank/evaluation_fragments.md)).

**The pipeline as submitted** (11 November 2026: the isomer stage's fixed cut of 20 formulas and the weights of that day) made the two submissions the public board
scored, 0.188 and 0.264. Its page as written then, with its records, is kept:
[pipeline_readings/submitted_2026-11-11/pipeline_readings.md](pipeline_readings/submitted_2026-11-11/pipeline_readings.md). **The current pipeline on the board**: tier 1 scored **0.328** on 2026-11-13 03:29 UTC (submission 58293714, notebook version 10; predicted 0.355, range 0.33 to 0.37; the submitted pipeline's tier 1 scored 0.264, the pipeline of 12 November's tier 1 0.348); tier 3 scored **0.371** on 2026-11-13 01:45 UTC (submission 58291408, notebook version 9; predicted 0.4, range 0.37 to 0.44; the submitted pipeline's tier 1 scored 0.264, the pipeline of 12 November's tier 1 0.348). Tier 0 of the current pipeline has not been submitted. The submitted pipeline's three board readings stay beside its own readings below.

Nothing was fitted or tuned on these datasets by this page. MRR@25 throughout; intervals are 95 % bootstraps over molecules. The words used:

- **library off**: the score alone. **No reference**: the library rule on, every reference spectrum of the molecule hidden. **Twins hidden**: the library rule on, only the
  copies of the molecule's own query acquisitions hidden.
- **board-like**: twins hidden, and a molecule whose structure only the spectral libraries hold scored 0 (on the hidden test such a molecule is in no index).
- **the ranker never saw**: the ranker was not trained on the molecule's measured spectra (`trained_on` false).

## Summary

- **Against the pipeline as submitted**, board-like, paired by molecule: tier 0 Enveda natural products +0.006, TIMS Bench plant standards +0.000, CASMI 2017 +0.019, CASMI 2022 transfer +0.018, Public natural products +0.020, GNPS timsTOF stress +0.096; tier 1 Enveda natural products +0.061, TIMS Bench plant standards +0.147, CASMI 2017 +0.050, CASMI 2022 transfer +0.055, Public natural products +0.060, GNPS timsTOF stress +0.129; tier 3 against its tier 1 Enveda natural products +0.065, TIMS Bench plant standards +0.147, CASMI 2017 +0.090, CASMI 2022 transfer +0.097, Public natural products +0.075, GNPS timsTOF stress +0.137. No dataset reads lower with an interval below zero.
  Tier 1's figures hold molecules the ranker was trained on; the rows over the molecules it never saw are in the table below.
- **CASMI 2022 transfer** is the set whose readings matched the public board for the submitted pipeline (one factor, 0.88, within 0.9 %).
  Board-like it now reads tier 0 0.233, tier 1 0.357, tier 3 0.399, and the answer among tier 3's 25 guesses for 71.4 %.
- **The ranker was trained on the measured spectra of 8,338 of the 12,185 molecules.** Tier-1 figures on Public natural products and GNPS timsTOF stress are read on the molecules it never saw.
- **The ranker helps poorly documented answers most and famous ones least.** Never-seen molecules, library off, tier 1 minus tier 0 by the answer's PubMed records: none +0.31, 1-9 +0.23, 10-99 +0.20, 100+ +0.05.
- **CASMI 2022 transfer's misses are answers ranked too low, not answers out of reach**: the answer is among the candidates for 98.3 % and among tier 3's 25 for 71.4 %; of the 126 answers found and outside the 25, 63.5 % are PubChem-only.
- **Enveda natural products and TIMS Bench plant standards** are the 188 molecules of the legacy test-like slice.
- **On the public board** the current pipeline's tier 1 scored 0.328 **(board)** (predicted 0.355, range 0.33 to 0.37), against 0.348 for the pipeline of 12 November (-0.020) and 0.264 for the submitted pipeline's tier 1 (+0.064). The current pipeline's tier 3 scored 0.371 **(board)** (predicted 0.4, range 0.37 to 0.44), against 0.348 for the pipeline of 12 November (+0.023) and 0.264 for the submitted pipeline's tier 1 (+0.107). Since the pipeline of 12 November, tier 1's weights were chosen by MRR@25 and tier 3's fragment and analogue terms added ([ranking_evidence](../isomer_rank/ranking_evidence.md)). CASMI 2022 transfer's never-seen molecules with no reference left read +0.015 for the weights and +0.053 for the terms; the board read −0.020 and +0.043. **The evidence terms transferred; the weights chosen on the development folds did not.**

## How it was run

[`scripts/pipeline_readings.py`](scripts/pipeline_readings.py) takes each dataset's query file through the spectra step and the three stages before the ranking once
(`--spectra-state raw`), then runs the ranking stage as tiers 0, 1 and 3 under three library conditions. This script collates and writes the page.

| name here | what the library rule sees |
|---|---|
| library off | nothing |
| no reference | every reference spectrum filed under any key of the molecule hidden (`manifests/identity_exclusion.parquet`) |
| twins hidden | only the library rows that are copies of the molecule's own query acquisitions hidden (`manifests/acquisition_twins.parquet`) |

- **The spectra step and the two formula stages were not run again** for this reading: nothing in them has changed since the run of 11 November 2026, so its outputs were
  reused (`--reuse`), with its hide files. Only the isomer stage and the ranking stage ran.
- TIMS Bench plant standards and CASMI 2017 publish no adduct; their `__conditional_adducts` files are used, whose adduct is inferred from the answer's mass.
- The library rule does not depend on the tier, so tiers 1 and 3 under a library condition are assembled from tier 0's promoted candidates and the tier's library-off order.
- Tier 3's analogue search hides every reference spectrum of the molecule in all three conditions (the `noref` hide file): the hidden test's molecules mostly have none.

## Per dataset

Three spectra offered. "Among candidates" is the answer among the known isomers handed to the ranking; "formula first" is the answer's formula ranked first of those
with a known structure.

| dataset | molecules | among candidates | formula first | candidates (median) | tier 0, library off | tier 1 | tier 3 | tier 0, no reference | tier 1 | tier 3 | tier 0, twins hidden | tier 1 | tier 3 | tier 3 hit@25, twins hidden |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 0.988 | 0.784 | 3,012 | 0.753 | 0.858 | 0.852 | 0.634 | 0.710 | 0.720 | 0.832 | 0.850 | 0.854 | 0.971 |
| TIMS Bench plant standards | 17 | 1.000 | 0.882 | 4,562 | 0.760 | 0.909 | 0.912 | 0.640 | 0.797 | 0.772 | 0.912 | 0.971 | 0.971 | 1.000 |
| CASMI 2017 | 164 | 0.994 | 0.683 | 3,636 | 0.253 | 0.447 | 0.542 | 0.232 | 0.374 | 0.455 | 0.617 | 0.674 | 0.714 | 0.902 |
| CASMI 2022 transfer | 468 | 0.983 | 0.607 | 2,811 | 0.192 | 0.353 | 0.393 | 0.187 | 0.339 | 0.379 | 0.233 | 0.357 | 0.399 | 0.714 |
| Public natural products | 3,332 | 0.982 | 0.597 | 2,730 | 0.356 | 0.670 | 0.694 | 0.320 | 0.596 | 0.628 | 0.517 | 0.704 | 0.720 | 0.936 |
| GNPS timsTOF stress | 8,033 | 0.911 | 0.321 | 4,998 | 0.328 | 0.720 | 0.752 | 0.319 | 0.696 | 0.729 | 0.588 | 0.745 | 0.771 | 0.868 |

This table counts a structure that no database other than the spectral libraries is known to hold as findable, because the isomer index holds it (1 of CASMI 2022 transfer, 22 of Public natural products, 1,795 of GNPS timsTOF stress); the board-like tables count it as a miss.

## Against the pipeline as submitted

The same molecules under the pipeline of 11 November 2026 → under the current one, paired by molecule: the difference with its 95 % interval. Tiers 0, 1 and 3 are
board-like; "library off" is the score alone. **Tier 3 is set against the submitted pipeline's tier 1**: the ranking submitted then against the one submitted now.

| set | molecules | answer among the candidates | candidates (median) | tier 0 | tier 1 | tier 3 | hit@25 (tier 1) | hit@25 (tier 3) | tier 0, library off | tier 1, library off | tier 3, library off |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| Enveda natural products | 171 | 98.2 % → 98.8 % | 3,504 → 3,012 | 0.826 → 0.832 (+0.006 [+0.000, +0.018]) | 0.789 → 0.850 (+0.061 [+0.028, +0.097]) | 0.789 → 0.854 (+0.065 [+0.033, +0.103]) | 0.947 → 0.959 (+0.012 [-0.012, +0.041]) | 0.947 → 0.971 (+0.023 [-0.006, +0.053]) | 0.751 → 0.753 (+0.002 [+0.000, +0.006]) | 0.563 → 0.858 (+0.295 [+0.234, +0.355]) | 0.563 → 0.852 (+0.289 [+0.232, +0.344]) |
| TIMS Bench plant standards | 17 | 100.0 % → 100.0 % | 4,894 → 4,562 | 0.912 → 0.912 (+0.000 [+0.000, +0.000]) | 0.824 → 0.971 (+0.147 [+0.039, +0.275]) | 0.824 → 0.971 (+0.147 [+0.039, +0.275]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 0.760 → 0.760 (+0.000 [+0.000, +0.000]) | 0.564 → 0.909 (+0.345 [+0.118, +0.574]) | 0.564 → 0.912 (+0.347 [+0.102, +0.583]) |
| CASMI 2017 | 164 | 97.6 % → 99.4 % | 3,944 → 3,636 | 0.599 → 0.617 (+0.019 [+0.001, +0.043]) | 0.624 → 0.674 (+0.050 [+0.020, +0.086]) | 0.624 → 0.714 (+0.090 [+0.054, +0.131]) | 0.835 → 0.896 (+0.061 [+0.018, +0.110]) | 0.835 → 0.902 (+0.067 [+0.024, +0.116]) | 0.245 → 0.253 (+0.008 [+0.000, +0.021]) | 0.418 → 0.447 (+0.029 [-0.028, +0.088]) | 0.418 → 0.542 (+0.124 [+0.064, +0.181]) |
| CASMI 2022 transfer | 468 | 95.9 % → 98.3 % | 2,535 → 2,811 | 0.215 → 0.233 (+0.018 [+0.005, +0.032]) | 0.302 → 0.357 (+0.055 [+0.026, +0.085]) | 0.302 → 0.399 (+0.097 [+0.068, +0.128]) | 0.615 → 0.667 (+0.051 [+0.013, +0.090]) | 0.615 → 0.714 (+0.098 [+0.060, +0.137]) | 0.179 → 0.192 (+0.013 [+0.003, +0.025]) | 0.278 → 0.353 (+0.074 [+0.043, +0.106]) | 0.278 → 0.393 (+0.114 [+0.082, +0.146]) |
| Public natural products | 3,332 | 93.0 % → 98.2 % | 2,488 → 2,730 | 0.497 → 0.517 (+0.020 [+0.016, +0.025]) | 0.640 → 0.700 (+0.060 [+0.050, +0.069]) | 0.640 → 0.716 (+0.075 [+0.065, +0.086]) | 0.877 → 0.928 (+0.051 [+0.041, +0.061]) | 0.877 → 0.929 (+0.052 [+0.042, +0.062]) | 0.343 → 0.356 (+0.013 [+0.010, +0.016]) | 0.567 → 0.670 (+0.103 [+0.089, +0.116]) | 0.567 → 0.694 (+0.128 [+0.115, +0.142]) |
| GNPS timsTOF stress | 8,033 | 78.9 % → 91.1 % | 3,605 → 4,998 | 0.492 → 0.588 (+0.096 [+0.089, +0.102]) | 0.535 → 0.663 (+0.129 [+0.121, +0.137]) | 0.535 → 0.672 (+0.137 [+0.130, +0.145]) | 0.595 → 0.713 (+0.118 [+0.111, +0.127]) | 0.595 → 0.715 (+0.120 [+0.112, +0.128]) | 0.296 → 0.328 (+0.032 [+0.028, +0.035]) | 0.547 → 0.720 (+0.173 [+0.165, +0.182]) | 0.547 → 0.752 (+0.205 [+0.196, +0.214]) |
| CASMI 2022 transfer, the molecules the ranker never saw | 396 | 98.5 % → 98.7 % | 2,646 → 2,755 | 0.136 → 0.137 (+0.001 [-0.006, +0.008]) | 0.239 → 0.278 (+0.039 [+0.010, +0.067]) | 0.239 → 0.327 (+0.089 [+0.058, +0.121]) | 0.591 → 0.624 (+0.033 [-0.008, +0.073]) | 0.591 → 0.677 (+0.086 [+0.045, +0.129]) | 0.129 → 0.129 (+0.001 [-0.006, +0.009]) | 0.233 → 0.285 (+0.052 [+0.020, +0.084]) | 0.233 → 0.334 (+0.101 [+0.068, +0.134]) |
| Public natural products, the molecules the ranker never saw | 867 | 93.8 % → 98.2 % | 3,067 → 3,063 | 0.574 → 0.591 (+0.016 [+0.007, +0.026]) | 0.578 → 0.656 (+0.079 [+0.060, +0.097]) | 0.578 → 0.676 (+0.098 [+0.079, +0.117]) | 0.847 → 0.883 (+0.037 [+0.016, +0.059]) | 0.847 → 0.888 (+0.042 [+0.021, +0.062]) | 0.417 → 0.426 (+0.009 [+0.004, +0.014]) | 0.416 → 0.579 (+0.163 [+0.137, +0.191]) | 0.416 → 0.614 (+0.198 [+0.173, +0.224]) |
| GNPS timsTOF stress, the molecules the ranker never saw | 2,347 | 84.5 % → 90.7 % | 1,609 → 2,462 | 0.394 → 0.430 (+0.036 [+0.028, +0.044]) | 0.395 → 0.455 (+0.059 [+0.049, +0.069]) | 0.395 → 0.466 (+0.071 [+0.061, +0.081]) | 0.453 → 0.508 (+0.056 [+0.046, +0.067]) | 0.453 → 0.511 (+0.059 [+0.048, +0.070]) | 0.267 → 0.285 (+0.019 [+0.014, +0.024]) | 0.373 → 0.496 (+0.122 [+0.108, +0.138]) | 0.373 → 0.572 (+0.199 [+0.183, +0.214]) |
| CASMI 2022 transfer, **never seen and no reference spectrum left** | 373 | 98.9 % → 98.9 % | 2,652 → 2,812 | 0.101 → 0.099 (-0.002 [-0.007, +0.004]) | 0.210 → 0.247 (+0.037 [+0.007, +0.068]) | 0.210 → 0.300 (+0.090 [+0.058, +0.124]) | 0.579 → 0.611 (+0.032 [-0.013, +0.075]) | 0.579 → 0.668 (+0.088 [+0.046, +0.131]) | 0.103 → 0.101 (-0.002 [-0.007, +0.003]) | 0.216 → 0.252 (+0.036 [+0.005, +0.070]) | 0.216 → 0.305 (+0.089 [+0.056, +0.122]) |
| Public natural products, **never seen and no reference spectrum left** | 35 | 94.3 % → 97.1 % | 1,083 → 2,033 | 0.381 → 0.381 (+0.000 [+0.000, +0.000]) | 0.422 → 0.420 (-0.002 [-0.103, +0.093]) | 0.422 → 0.483 (+0.061 [-0.035, +0.163]) | 0.857 → 0.800 (-0.057 [-0.171, +0.057]) | 0.857 → 0.886 (+0.029 [-0.057, +0.143]) | 0.388 → 0.388 (+0.000 [+0.000, +0.000]) | 0.429 → 0.453 (+0.024 [-0.084, +0.127]) | 0.429 → 0.516 (+0.087 [-0.017, +0.191]) |
| GNPS timsTOF stress, **never seen and no reference spectrum left** | 138 | 84.8 % → 87.7 % | 1,826 → 2,088 | 0.145 → 0.156 (+0.011 [-0.000, +0.028]) | 0.281 → 0.348 (+0.067 [+0.016, +0.118]) | 0.281 → 0.433 (+0.152 [+0.102, +0.202]) | 0.587 → 0.674 (+0.087 [+0.029, +0.145]) | 0.587 → 0.710 (+0.123 [+0.058, +0.189]) | 0.164 → 0.175 (+0.011 [-0.000, +0.028]) | 0.324 → 0.395 (+0.072 [+0.014, +0.127]) | 0.324 → 0.476 (+0.152 [+0.094, +0.211]) |

What changed between the two: the isomer stage's cut and the ranking weights fitted on its lists ([formula_to_isomer/posterior_cut.md](../formula_to_isomer/posterior_cut.md)); tier 1's ranker, `sim67` in place of `final30` ([simulated_finetune](../simulated_finetune/README.md)); tier 1's λ and b chosen by MRR@25 on the evaluation datasets, and tiers 2 and 3, the fragment and analogue terms ([ranking_evidence](../isomer_rank/ranking_evidence.md)).

**To judge what a change will do on the public board, read the rows "never seen and no reference spectrum left"**, CASMI 2022 transfer's first: the molecules within reach
that the ranker was not trained on and that have no reference spectrum left once their own copies are hidden. Most of the hidden test is of that kind. The whole-dataset rows
gain mostly on molecules with a reference spectrum or a trained-on ranker, and that gain did not show on the board
([what the submission of 12 November 2026 taught](submission_2026-11-12.md)).

## Beside the public board

The board: tier 0 0.188, tier 1 0.264 **(board)**, hit@25 about 0.544 ([shuffle probe](../isomer_rank/shuffle_probe.md)). **Those three scores are the submitted
pipeline's**, so they are set beside its readings. "Scale" is the one factor that best maps a set's three board-like readings onto the board's, and "largest miss" what is left
at that factor.

**The pipeline as submitted** ([its record](pipeline_readings/submitted_2026-11-11/summary.json)):

| set | molecules | out of reach | tier 0 | tier 1 | hit@25 | tier 1 − tier 0 | MRR when hit | scale | largest miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 0.0 % | 0.826 [0.776, 0.874] | 0.789 [0.735, 0.840] | 0.947 [0.912, 0.977] | -0.037 [-0.078, -0.001] | 0.83 | 0.40 | 75.4 % |
| TIMS Bench plant standards | 17 | 0.0 % | 0.912 [0.824, 1.000] | 0.824 [0.696, 0.941] | 1.000 [1.000, 1.000] | -0.088 [-0.196, -0.010] | 0.82 | 0.37 | 80.3 % |
| CASMI 2017 | 164 | 0.0 % | 0.599 [0.536, 0.661] | 0.624 [0.553, 0.688] | 0.835 [0.774, 0.890] | +0.025 [-0.015, +0.066] | 0.75 | 0.51 | 61.2 % |
| CASMI 2022 transfer | 468 | 0.2 % | 0.215 [0.185, 0.250] | 0.302 [0.267, 0.336] | 0.615 [0.568, 0.658] | +0.086 [+0.061, +0.112] | 0.49 | 0.88 | 0.9 % |
| Public natural products | 3,332 | 0.7 % | 0.497 [0.482, 0.512] | 0.640 [0.626, 0.654] | 0.877 [0.866, 0.889] | +0.143 [+0.131, +0.155] | 0.73 | 0.52 | 37.1 % |
| GNPS timsTOF stress | 8,033 | 22.4 % | 0.492 [0.481, 0.503] | 0.535 [0.524, 0.546] | 0.595 [0.584, 0.606] | +0.043 [+0.038, +0.047] | 0.90 | 0.63 | 65.4 % |
| **the board** | | | **0.188** | **0.264** | **0.544** | +0.076 | 0.49 | | |

CASMI 2022 transfer is the one set that maps onto the board with one factor: × 0.88 it gives 0.190, 0.266 and 0.542. The other sets are too easy in level and wrong in shape.

**The current pipeline**, the same board-like readings:

| set | molecules | out of reach | tier 0 | tier 1 | tier 3 | hit@25 (tier 3) | tier 3 − tier 1 | MRR when hit (tier 3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 0.0 % | 0.832 [0.782, 0.877] | 0.850 [0.803, 0.892] | 0.854 [0.807, 0.897] | 0.971 [0.942, 0.994] | +0.004 [-0.013, +0.024] | 0.88 |
| TIMS Bench plant standards | 17 | 0.0 % | 0.912 [0.824, 1.000] | 0.971 [0.912, 1.000] | 0.971 [0.912, 1.000] | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 0.97 |
| CASMI 2017 | 164 | 0.0 % | 0.617 [0.552, 0.680] | 0.674 [0.613, 0.734] | 0.714 [0.656, 0.771] | 0.902 [0.854, 0.945] | +0.040 [+0.018, +0.065] | 0.79 |
| CASMI 2022 transfer | 468 | 0.2 % | 0.233 [0.200, 0.269] | 0.357 [0.320, 0.394] | 0.399 [0.360, 0.437] | 0.714 [0.673, 0.754] | +0.042 [+0.028, +0.058] | 0.56 |
| Public natural products | 3,332 | 0.7 % | 0.517 [0.503, 0.530] | 0.700 [0.687, 0.713] | 0.716 [0.703, 0.729] | 0.929 [0.920, 0.938] | +0.016 [+0.010, +0.021] | 0.77 |
| GNPS timsTOF stress | 8,033 | 22.4 % | 0.588 [0.577, 0.598] | 0.663 [0.654, 0.673] | 0.672 [0.662, 0.682] | 0.715 [0.706, 0.725] | +0.009 [+0.007, +0.011] | 0.94 |
| CASMI 2022 transfer / the ranker never saw | 396 | 0.2 % | 0.137 [0.109, 0.166] | 0.278 [0.242, 0.315] | 0.327 [0.290, 0.365] | 0.677 [0.631, 0.725] | +0.050 [+0.032, +0.068] | 0.48 |
| CASMI 2022 transfer / absent from train, reference and MassSpecGym | 373 | 0.3 % | 0.099 [0.076, 0.124] | 0.244 [0.210, 0.281] | 0.297 [0.260, 0.334] | 0.665 [0.617, 0.713] | +0.053 [+0.035, +0.072] | 0.45 |
| GNPS timsTOF stress / the ranker never saw | 2,347 | 43.8 % | 0.430 [0.411, 0.449] | 0.455 [0.436, 0.475] | 0.466 [0.445, 0.486] | 0.511 [0.492, 0.532] | +0.011 [+0.007, +0.015] | 0.91 |
| Public natural products / the ranker never saw | 867 | 0.0 % | 0.591 [0.564, 0.619] | 0.656 [0.628, 0.683] | 0.676 [0.649, 0.703] | 0.888 [0.866, 0.908] | +0.020 [+0.010, +0.029] | 0.76 |
| **the board, the current pipeline** | | | not submitted | **0.328** | **0.371** | | | |

At the factor that mapped the submitted pipeline's CASMI 2022 readings onto the board (0.88), the current pipeline's CASMI 2022 readings project to 0.206 under tier 0, 0.314 under tier 1 and 0.351 under tier 3: a projection from one dataset of 468 molecules. The pipeline of 12 November scored 0.348 where this projection, made from its own readings, gave 0.302: the board has read above it since the ranker learned from simulated spectra. The board gave tier 1 **0.328**: +0.014 against the projection and +0.064 against the submitted pipeline's 0.264. The board gave tier 3 **0.371**: +0.020 against the projection and +0.107 against the submitted pipeline's 0.264.

### Beside the archived pipeline

The archived pipeline was read on CASMI 2022's 392 molecules outside the cleaned table (legacy: `results/benchmark/casmi2022/README.md`) and on the board (legacy:
`results/kaggle/submissions.csv`). Ours is the 373 of those enrolled here that are absent from every corpus, board-like.

| method | CASMI 2022, new molecules | public board |
|---|---:|---:|
| archived: library search alone (`cosine_padded`) | 0.040 | 0.169 |
| ours as submitted: tier 0 | 0.101 [0.076, 0.124] | 0.188 |
| ours now: tier 0 | 0.099 [0.076, 0.124] | no submission |
| archived: the same ranker with a prior (S4 `merge_prior`) | 0.198 | 0.253 |
| ours as submitted: tier 1 | 0.207 [0.175, 0.238] | 0.264 |
| ours now: tier 1 | 0.244 [0.210, 0.281] | 0.328 |
| ours now: tier 3 (fragments and analogues) | 0.297 [0.260, 0.334] | 0.371 |
| archived: trees with fragment, simulated-spectrum and analogue signals (`combined3`) | 0.297 | 0.359 |
| archived: the same, regrouped training (S1) | 0.331 | 0.387 |

Tier 1 is where the archived pipeline's S4 was; what the archive added after that was worth +0.13 on both. Tier 3 adds two of the archive's evidence families (fragments and analogues) as terms of the same score rather than as features of trees.

## The ranker's training exposure

The shipped ranker, `sim67` (since 12 November 2026; before it the archived `final30`), was trained on the cleaned table without the 5,806 keys of the legacy tiers, as
`final30` was (legacy: `results/ranker/final30.json`), and on simulated spectra of 815,245 annotated structures without a library spectrum, none of them a molecule of the
cleaned table ([simulated_finetune](../simulated_finetune/README.md)). For every molecule of these datasets, "in a legacy tier" equals membership of that list, so
**trained on** is: in the cleaned table and not in a legacy tier. `per_molecule.csv` has the `trained_on` column. A molecule never trained on can still have had a simulated
spectrum of its structure in training (191 of CASMI 2022 transfer's 468 answers are in the simulated list).

| dataset | molecules | trained on | never seen |
|---|---:|---:|---:|
| Enveda natural products | 171 | 0 | 171 |
| TIMS Bench plant standards | 17 | 0 | 17 |
| CASMI 2017 | 164 | 115 | 49 |
| CASMI 2022 transfer | 468 | 72 | 396 |
| Public natural products | 3,332 | 2,465 | 867 |
| GNPS timsTOF stress | 8,033 | 5,686 | 2,347 |

Library off, tier 0 → tier 1 (the paired gain):

| dataset | never seen | trained on |
|---|---|---|
| CASMI 2017 | 0.191 → 0.307, +0.117 [+0.005, +0.224] (49) | 0.279 → 0.507, +0.228 [+0.145, +0.307] (115) |
| CASMI 2022 transfer | 0.129 → 0.285, +0.155 [+0.121, +0.193] (396) | 0.533 → 0.727, +0.194 [+0.103, +0.286] (72) |
| Public natural products | 0.426 → 0.579, +0.153 [+0.124, +0.181] (867) | 0.331 → 0.702, +0.370 [+0.354, +0.386] (2,465) |
| GNPS timsTOF stress | 0.285 → 0.496, +0.210 [+0.195, +0.227] (2,347) | 0.346 → 0.813, +0.467 [+0.456, +0.478] (5,686) |

The two columns differ in documentation as well as in exposure, so the comparison is made within documentation strata. Reachable molecules whose answer is among the
candidates, pooled over the six datasets, library off:

| the answer's PubMed records | never seen: molecules | tier 0 | tier 1 | gain | trained on: molecules | tier 0 | tier 1 | gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 618 | 0.063 | 0.376 | +0.312 [+0.282, +0.343] | 1,704 | 0.125 | 0.726 | +0.601 [+0.582, +0.619] |
| 1 to 9 | 682 | 0.268 | 0.500 | +0.232 [+0.199, +0.266] | 2,615 | 0.305 | 0.798 | +0.493 [+0.477, +0.509] |
| 10 to 99 | 558 | 0.529 | 0.733 | +0.204 [+0.168, +0.242] | 1,835 | 0.571 | 0.918 | +0.347 [+0.329, +0.366] |
| 100 or more | 883 | 0.818 | 0.872 | +0.054 [+0.029, +0.080] | 1,012 | 0.786 | 0.947 | +0.161 [+0.140, +0.183] |

The clean evidence for the current checkpoint is the molecules it never saw. For a ranker retrained on the datasets' folds, every molecule becomes usable.

## What CASMI 2022 transfer says the misses are

| CASMI 2022 transfer, all 468 | |
|---|---:|
| answers with no PubMed record | 57.9 % |
| PubChem-only answers | 46.6 % |
| no reference spectrum left | 79.9 % |
| never seen by the ranker | 84.6 % |
| answer among the candidates | 98.3 % |
| answer's formula ranked first | 60.7 % |

Board-like, by the answer's class and documentation:

| | molecules | among candidates | tier 0 | tier 1 | tier 3 | hit@25 (tier 3) | hit@100 (tier 3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| annotated answers | 250 | 0.976 | 0.334 | 0.427 | 0.474 | 0.792 | 0.844 |
| PubChem-only answers | 218 | 0.991 | 0.118 | 0.275 | 0.312 | 0.624 | 0.761 |
| no PubMed record | 271 | | 0.052 | 0.223 | 0.262 | 0.627 | |
| 1 to 9 | 120 | | 0.298 | 0.384 | 0.450 | 0.775 | |
| 10 to 99 | 32 | | 0.633 | 0.694 | 0.734 | 0.875 | |
| 100 or more | 45 | | 0.867 | 0.848 | 0.849 | 0.956 | |
| AnalytiCon (natural products) | 391 | 0.987 | 0.128 | 0.269 | 0.319 | | |
| eMolecules (commercial) | 77 | 0.961 | 0.770 | 0.801 | 0.803 | | |

- 126 answers are among the candidates and outside tier 3's 25. 63.5 % of them are PubChem-only, the median rank of their formula is 1, and 83 are beyond place 100. The formula is right; the structure loses among its isomers.
- **What this does to the shuffle probe's reading.** The probe gave a hit@25 of about 0.54 on the board for the submitted pipeline, first read as 28 to 40 % of the test in no
  database. On CASMI 2022 transfer nearly every answer is in the index and many still miss the 25, so a known molecule ranked below 25 explains most of such misses; read against
  this set, about 12 % of the test is out of reach ([the submitted pipeline's page](pipeline_readings/submitted_2026-11-11/pipeline_readings.md)).

## The number of spectra, and the library rule

The same molecules offered one, three and eight spectra. Paired differences in MRR@25.

| | molecules | spectra used (1 / 3 / 8 offered) | tier 1, library off: 3 − 1 | tier 0, twins hidden: 3 − 1 | tier 1, twins hidden: 3 − 1 | tier 1, twins hidden: 8 − 3 | answer first, tier 0, twins hidden (1 / 3 / 8) |
|---|---:|---|---:|---:|---:|---:|---|
| Enveda natural products | 171 | 1.00 / 2.53 / 4.29 | +0.132 [+0.074, +0.189] | -0.070 [-0.117, -0.025] | -0.004 [-0.062, +0.056] | +0.015 [-0.001, +0.033] | 86.0 % / 76.0 % / 77.2 % |
| CASMI 2017 | 164 | 1.00 / 1.44 / 1.44 | +0.070 [+0.003, +0.149] | +0.012 [-0.082, +0.102] | +0.058 [-0.015, +0.135] | +0.000 [+0.000, +0.000] | 51.8 % / 52.4 % / 52.4 % |
| CASMI 2022 transfer | 468 | 1.00 / 2.96 / 7.12 | +0.019 [+0.004, +0.035] | +0.009 [-0.003, +0.021] | +0.018 [+0.004, +0.033] | +0.003 [-0.007, +0.012] | 17.1 % / 18.2 % / 17.9 % |

"3 − 1" is over the molecules with more than one spectrum (148, 72, 462).

- The library rule promotes a candidate at a *mean* cosine of 0.7 over the query spectra, and each further spectrum can pull a true match's mean under the cut-off. Where the
  "tier 0, twins hidden: 3 − 1" column is below zero, that is what it shows: the open question on the rule (mean or best spectrum).

## Other readings

- **GNPS timsTOF stress by chemistry group**, board-like: confirmed multiplex products (1,566; 26.4 % reachable) 0.041 → 0.122 → 0.142; multiplex-related (633; 24.8 % reachable) 0.075 → 0.126 → 0.146; other provenance (5,834; 97.2 % reachable) 0.790 → 0.867 → 0.871 (tier 0 → tier 1 → tier 3).
- **The formula stages** rank the answer's formula first for 78.4 % of Enveda natural products, 88.2 % of TIMS Bench plant standards, 68.3 % of CASMI 2017, 60.7 % of CASMI 2022 transfer, 59.7 % of Public natural products, 32.1 % of GNPS timsTOF stress. GNPS precursors are written to three decimals; Public natural products' precursors are mostly calculated, which flatters the formula stages there.

## For a combiner

Notes for work on a combiner that trusts the literature counts when they exist and the ranker when they do not.

- **Judge it on molecules the ranker never saw** (`trained_on` false in `per_molecule.csv`). On the others the cosine is in-sample and a combiner will learn to trust it too much.
- **The size of the prize.** Never-seen molecules, library off, by the answer's PubMed records: tier 0 reads 0.063 / 0.268 / 0.529 / 0.818 and tier 1 0.376 / 0.500 / 0.733 / 0.872. Taking the better tier per stratum is the least a combiner should reach.
- **CASMI 2022 transfer is the yardstick, and it is an external check.** The datasets keep it outside routine fitting (`fold = external_check`). Read a finished candidate on it; do
  not fit or tune on it. Its board-like figures to beat: tier 1 0.357 [0.320, 0.394], hit@25 0.667; by class, annotated 0.427 and PubChem-only 0.275; by PubMed records 0.223 / 0.384 / 0.694 / 0.848.
- **What the board rewards.** 57.9 % of CASMI 2022 transfer's answers have no PubMed record and 46.6 % are PubChem-only. The larger loss is the
  PubChem-only answer ranked below its annotated isomers: the class prior gives the PubChem-only class one third.
- **Where the per-candidate data are** (gitignored, on the box): `build/evaluation_runs/<dataset>/<view>/` of the checkout that ran `pipeline_readings.py`.
  - `formula_to_isomer/candidates.parquet`: every candidate with `formula_rank`, `formula_llr`, the source flags and the literature counts; `formulas.parquet` and
    `molecules.parquet` there have each formula's posterior and the molecule's confidence.
  - `isomer_rank_t1_nolib/ranked.parquet`: the best 100 per molecule under tier 1 with `score`, `prior`, `formula` and `spectral`. `isomer_rank_t0_nolib/` is the same under tier 0.
  - `isomer_rank_t0_twins/` and `isomer_rank_t0_noref/`: the library rule's promotions (`promoted`, `library_cosine`) under the two hiding conditions.
- **Folds.** `fold` is the datasets' global molecule fold (0 to 4, or `external_check`). Tier 0's weights are fitted on the legacy dev tiers; tiers 1 to 3's on the development
  folds' molecules the ranker never saw (`pipeline/isomer_rank/fit.py --population evaluation`), so the development datasets' never-seen rows here are read with weights fitted
  on them (the out-of-fold readings are [ranking_evidence](../isomer_rank/ranking_evidence.md)'s); CASMI 2022 transfer and CASMI 2017 are not.

## Caveats

- CASMI 2022 transfer has 468 molecules, Orbitrap spectra where the test is timsTOF, and adducts taken from the organiser's key. The factor that maps it onto the board was fitted to
  three board readings of the submitted pipeline that are not independent, one of them with a standard error of 0.055 to 0.078.
- The archived pipeline's CASMI figures are on 392 molecules under its own conditions; ours are on the molecules of those enrolled here.
- The ranker's 3,000 validation molecules count as trained on here.
- TIMS Bench plant standards and CASMI 2017 are read with adducts inferred from the answer's mass.
- Public natural products' precursors are mostly calculated, not measured.

## Reproduce

```sh
.venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_readings.py --processes 16      # all six, three spectra
.venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_readings.py --view up_to_1_spectrum \
    --datasets enveda_natural_products casmi2017 casmi2022_transfer                              # and --view up_to_8_spectra
.venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_summary.py                      # summary.json, per_molecule.csv, this page
```

`--reuse <an earlier run's tree>` runs only the isomer stage and the ranking when the formula stages are unchanged; `--evaluation`, `--index`, `--reference`, `--library` and
`--ranker` name the inputs when they are not under this checkout's `build/`; `--cosines` reads the ranker's cosines from the caches of `pipeline/isomer_rank/cosine_cache.py` and
`--structures` names tier 3's fingerprint table. The whole run takes about 45 minutes on 16 free processes.
