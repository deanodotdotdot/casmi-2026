# The pipeline on the evaluation datasets

2026-11-18. Written by [`scripts/pipeline_summary.py`](../../scripts/pipeline_summary.py) from [`pipeline_readings/summary.json`](summary.json), so every figure is the
records' unless it is marked **(legacy: path)** or **(board)**; [`pipeline_readings/per_molecule.csv`](per_molecule.csv) has one row per molecule and view.
Run the script again whenever the pipeline changes.

**The pipeline read here** is the current one, run over the six [evaluation datasets](../../README.md): 12,185 molecules in the default three-spectrum view, and the
one- and eight-spectrum views of the three small sets. Its stages, and the ranking stage's sets of weights read here
([the names](../../../../isomer_rank/README.md#the-sets-of-weights)):

- **the isomer stage**: a formula is handed on while one of its known structures keeps a posterior of at least 1.4e-05, at most 100 formulas (the cut by share);
- **`formula-only`**: the class prior, the literature counts and the formula score, a = 3.891, λ = 0.0999; it needs no spectrum model;
- **`ranker-glacier`**, the ranking stage's default until 17 November 2026: the same terms on the ranker's weights plus the contrastive ranker's cosine, a = 2.0887, λ = 0.0143, b = 24.8251; the ranker is `sim67`, trained with simulated spectra ([simulated_finetune](../../../simulated_finetune/README.md)), in place of the archived `final30` since 12 November 2026; the weights are those of 12 November 2026, fitted on the legacy dev tiers (λ and b chosen by MRR@25 on the development folds were shipped on 13 November and withdrawn: they scored lower on the board, [ranking_evidence](../../../isomer_rank/ranking_evidence.md)); and GLACIER's term: each molecule's first 100 candidates get c = 17.767 times GLACIER's simulated-spectrum cosine ([simulated_feature](../../../simulated_feature/README.md)). On the public board the term moved the ranker from 0.348 (sim67 without it, notebook version 8) to 0.392.
- **`ranker-fragments-analogues`**: the ranker's terms **without GLACIER's term** plus the fragment terms (f = 2.3578, l = 0.2871) and the analogue term (an = 3.1566), each computed from the ranker's score over each molecule's first 100 candidates; the three weights are fitted together, inside each answer's same-formula, same-class candidates, on the natural-product development datasets ([joint_evidence](../../../isomer_rank/joint_evidence.md)). They were fitted without GLACIER's term, so this set runs without it. Its analogue search hides the molecule's own reference spectra here, in every condition.
- **`ranker-glacier-fragments-analogues`**, the ranking stage's default since the user's decisions of 16 to 17 November 2026 (the candidate "refit" of [the design](../../../../docs/ranking-stage-decoupled.md), section 7a): the ranker's terms, GLACIER's term (c = 17.767) and the fragment and analogue terms (f = 3.0212, l = -0.1639, an = 2.2037, the equal centring), the three weights fitted around GLACIER's term on the natural-product development datasets ([combined_set](../../../isomer_rank/combined_set.md)). Its analogue search hides the molecule's own reference spectra here, in every condition.

**The pipeline as submitted** (11 November 2026: the isomer stage's fixed cut of 20 formulas and the weights of that day) made the two submissions the public board
scored, 0.188 with `formula-only` and 0.264 with the ranker. Its page as written then, with its records, is kept:
[pipeline_readings/submitted_2026-11-11/pipeline_readings.md](../../pipeline_readings/submitted_2026-11-11/pipeline_readings.md). **The current pipeline on the board**: `ranker-glacier` scored **0.392** on 2026-11-13 19:54 UTC (submission 58319770, notebook mass-spec-pipeline-submit-glacier version 1; predicted 0.387, range 0.369 to 0.404; the submitted pipeline's ranker scored 0.264); `ranker-fragments-analogues` scored **0.386** on 2026-11-13 17:23 UTC (submission 58316440, notebook mass-spec-pipeline-submit version 12; predicted 0.39, range 0.37 to 0.41; the submitted pipeline's ranker scored 0.264); `ranker-glacier-fragments-analogues` scored **0.409** on 2026-11-15 02:57 UTC (submission 58365931, notebook mass-spec-pipeline-submit-refit version 1; predicted 0.42, range 0.405 to 0.435; the submitted pipeline's ranker scored 0.264). `formula-only` of the current pipeline has not been submitted. The submitted pipeline's three board readings stay beside its own readings below. The pipeline of 12 November 2026 (sim67's ranker without GLACIER's term, on the weights the fragment and analogue set still stands on) scored 0.348 with the ranker **(board)**; its page and records are kept: [pipeline_readings/submitted_2026-11-12/pipeline_readings.md](../../pipeline_readings/submitted_2026-11-12/pipeline_readings.md). The pipeline of 13 November 2026 (morning) (the ranker's λ and b chosen by MRR@25 on the development folds (λ = 0.5, b = 70), and the fragment and analogue weights fitted one on another on those) scored 0.328 with the ranker and 0.371 with the fragment and analogue terms **(board)**; its page and records are kept: [pipeline_readings/submitted_2026-11-13/pipeline_readings.md](../../pipeline_readings/submitted_2026-11-13/pipeline_readings.md).

Nothing was fitted or tuned on these datasets by this page. MRR@25 throughout; intervals are 95 % bootstraps over molecules. The words used:

- **library off**: the score alone. **No reference**: the library rule on, every reference spectrum of the molecule hidden. **Twins hidden**: the library rule on, only the
  copies of the molecule's own query acquisitions hidden.
- **board-like**: twins hidden, and a molecule whose structure only the spectral libraries hold scored 0 (on the hidden test such a molecule is in no index).
- **the ranker never saw**: the ranker was not trained on the molecule's measured spectra (`trained_on` false).

## Summary

- **Against the pipeline as submitted**, board-like, paired by molecule: `formula-only` Enveda natural products +0.006, TIMS Bench plant standards +0.000, CASMI 2017 +0.019, CASMI 2022 transfer +0.018, Public natural products +0.020, GNPS timsTOF stress +0.096; `ranker-glacier` against the submitted ranker Enveda natural products +0.030, TIMS Bench plant standards +0.059, CASMI 2017 +0.069, CASMI 2022 transfer +0.079, Public natural products +0.048, GNPS timsTOF stress +0.125; `ranker-fragments-analogues` against the submitted ranker Enveda natural products +0.035, TIMS Bench plant standards +0.059, CASMI 2017 +0.079, CASMI 2022 transfer +0.093, Public natural products +0.066, GNPS timsTOF stress +0.127; `ranker-glacier-fragments-analogues` against the submitted ranker Enveda natural products +0.041, TIMS Bench plant standards +0.059, CASMI 2017 +0.085, CASMI 2022 transfer +0.112, Public natural products +0.065, GNPS timsTOF stress +0.129. No dataset reads lower with an interval below zero.
  The ranker's figures hold molecules it was trained on; the rows over the molecules it never saw are in the table below.
- **CASMI 2022 transfer** is the set whose readings matched the public board for the submitted pipeline (one factor, 0.88, within 0.9 %).
  Board-like it now reads `formula-only` 0.233, `ranker-glacier` 0.381, `ranker-fragments-analogues` 0.395, `ranker-glacier-fragments-analogues` 0.413, and the answer among `ranker-glacier-fragments-analogues`'s 25 guesses for 72.0 %.
- **The ranker was trained on the measured spectra of 8,338 of the 12,185 molecules.** The ranker's figures on Public natural products and GNPS timsTOF stress are read on the molecules it never saw.
- **The ranker helps poorly documented answers and hurts famous ones.** Never-seen molecules, library off, `ranker-glacier` minus `formula-only` by the answer's PubMed records: none +0.42, 1-9 +0.28, 10-99 +0.20, 100+ -0.07.
- **CASMI 2022 transfer's misses are answers ranked too low, not answers out of reach**: the answer is among the candidates for 98.3 % and among `ranker-fragments-analogues`'s 25 for 71.6 %; of the 125 answers found and outside the 25, 72.0 % are PubChem-only.
- **Enveda natural products and TIMS Bench plant standards** are the 188 molecules of the legacy test-like slice.
- **On the public board** the current pipeline's `ranker-glacier` scored 0.392 **(board)** (predicted 0.387, range 0.369 to 0.404), against 0.264 for the submitted pipeline's ranker (+0.128). The current pipeline's `ranker-fragments-analogues` scored 0.386 **(board)** (predicted 0.39, range 0.37 to 0.41), against 0.264 for the submitted pipeline's ranker (+0.122). The current pipeline's `ranker-glacier-fragments-analogues` scored 0.409 **(board)** (predicted 0.42, range 0.405 to 0.435), against 0.264 for the submitted pipeline's ranker (+0.145). `ranker-glacier`: three changes lie between it and the submitted pipeline's ranker: the cut by share, which alone left the board at 0.264 (notebook version 6); the ranker trained with simulated spectra, which moved it to 0.348 (versions 7 and 8; [simulated_finetune](../../../simulated_finetune/README.md)); and GLACIER's term, which moved it to 0.392 ([simulated_feature](../../../simulated_feature/README.md)). The rows over the molecules the ranker never saw that have no reference spectrum left (the table below) read the three changes together as a gain, smaller than the board's; the whole sets read the cut by share alone as a gain the board did not show ([why](../../submission_2026-11-12.md)). `ranker-fragments-analogues` stands on the ranker without GLACIER's term (0.348) and adds the fragment and analogue terms, their weights fitted together on natural products only ([joint_evidence](../../../isomer_rank/joint_evidence.md)). The pipeline of 13 November 2026 (morning) chose the ranker's weights by MRR@25 on development folds that are mostly GNPS timsTOF stress: against the weights of 12 November they cost 0.020 on the board, and its fragment and analogue terms added 0.043; the current `ranker-fragments-analogues` is +0.015 against that pipeline's set with the same terms ([ranking_evidence](../../../isomer_rank/ranking_evidence.md)). `ranker-glacier-fragments-analogues` adds to `ranker-glacier` the fragment, loss and analogue terms fitted around GLACIER's term: +0.017 on the board, under the board's noise of 0.03 ([combined_set](../../../isomer_rank/combined_set.md)); it is the default on the user's decisions of 16 to 17 November 2026.

## How it was run

[`scripts/pipeline_readings.py`](../../scripts/pipeline_readings.py) takes each dataset's query file through the spectra step and the three stages before the ranking once
(`--spectra-state raw`), then runs the ranking stage with the sets `formula-only`, `ranker-glacier`, `ranker-fragments-analogues` and `ranker-glacier-fragments-analogues` under three library conditions. This script collates and writes the page.

| name here | what the library rule sees |
|---|---|
| library off | nothing |
| no reference | every reference spectrum filed under any key of the molecule hidden (`manifests/identity_exclusion.parquet`) |
| twins hidden | only the library rows that are copies of the molecule's own query acquisitions hidden (`manifests/acquisition_twins.parquet`) |

- **The spectra step and the two formula stages were not run again** for this reading: nothing in them has changed since the run of 11 November 2026, so its outputs were
  reused (`--reuse`), with its hide files. Only the isomer stage and the ranking stage ran.
- TIMS Bench plant standards and CASMI 2017 publish no adduct; their `__conditional_adducts` files are used, whose adduct is inferred from the answer's mass.
- The library rule does not depend on the set of weights, so `ranker-glacier`, `ranker-fragments-analogues` and `ranker-glacier-fragments-analogues` under a library condition are assembled from `formula-only`'s promoted candidates and the set's library-off order.
- The analogue search of `ranker-fragments-analogues` and `ranker-glacier-fragments-analogues` hides every reference spectrum of the molecule in all three conditions (the `noref` hide file): the hidden test's molecules mostly have none.

## Per dataset

Three spectra offered. "Among candidates" is the answer among the known isomers handed to the ranking; "formula first" is the answer's formula ranked first of those
with a known structure. The sets: F = `formula-only`, G = `ranker-glacier`, A = `ranker-fragments-analogues`, D = `ranker-glacier-fragments-analogues` (the default).

| dataset | molecules | among candidates | formula first | candidates (median) | F, library off | G, library off | A, library off | D, library off | F, no reference | G, no reference | A, no reference | D, no reference | F, twins hidden | G, twins hidden | A, twins hidden | D, twins hidden | D hit@25, twins hidden |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 0.988 | 0.784 | 3,012 | 0.753 | 0.722 | 0.721 | 0.765 | 0.634 | 0.620 | 0.638 | 0.663 | 0.832 | 0.819 | 0.824 | 0.830 | 0.971 |
| TIMS Bench plant standards | 17 | 1.000 | 0.882 | 4,562 | 0.760 | 0.721 | 0.716 | 0.794 | 0.640 | 0.647 | 0.625 | 0.654 | 0.912 | 0.882 | 0.882 | 0.882 | 1.000 |
| CASMI 2017 | 164 | 0.994 | 0.683 | 3,636 | 0.253 | 0.507 | 0.502 | 0.530 | 0.232 | 0.413 | 0.430 | 0.439 | 0.617 | 0.693 | 0.702 | 0.708 | 0.933 |
| CASMI 2022 transfer | 468 | 0.983 | 0.607 | 2,811 | 0.192 | 0.373 | 0.380 | 0.401 | 0.187 | 0.357 | 0.368 | 0.386 | 0.233 | 0.381 | 0.395 | 0.413 | 0.720 |
| Public natural products | 3,332 | 0.982 | 0.597 | 2,730 | 0.356 | 0.638 | 0.661 | 0.664 | 0.320 | 0.576 | 0.603 | 0.601 | 0.517 | 0.691 | 0.709 | 0.707 | 0.939 |
| GNPS timsTOF stress | 8,033 | 0.911 | 0.321 | 4,998 | 0.328 | 0.723 | 0.716 | 0.735 | 0.319 | 0.698 | 0.695 | 0.710 | 0.588 | 0.742 | 0.748 | 0.752 | 0.864 |

This table counts a structure that no database other than the spectral libraries is known to hold as findable, because the isomer index holds it (1 of CASMI 2022 transfer, 22 of Public natural products, 1,795 of GNPS timsTOF stress); the board-like tables count it as a miss.

## Against the pipeline as submitted

The same molecules under the pipeline of 11 November 2026 → under the current one, paired by molecule: the difference with its 95 % interval. The sets are
board-like; "library off" is the score alone. **`ranker-glacier`, `ranker-fragments-analogues` and `ranker-glacier-fragments-analogues` are set against the submitted pipeline's ranker**: the ranking submitted then against the ones submitted since.

| set | molecules | answer among the candidates | candidates (median) | `formula-only` | `ranker-glacier` | `ranker-fragments-analogues` | `ranker-glacier-fragments-analogues` | hit@25 (`ranker-glacier`) | hit@25 (`ranker-fragments-analogues`) | hit@25 (`ranker-glacier-fragments-analogues`) | `formula-only`, library off | `ranker-glacier`, library off | `ranker-fragments-analogues`, library off | `ranker-glacier-fragments-analogues`, library off |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Enveda natural products | 171 | 98.2 % → 98.8 % | 3,504 → 3,012 | 0.826 → 0.832 (+0.006 [+0.000, +0.018]) | 0.789 → 0.819 (+0.030 [-0.000, +0.062]) | 0.789 → 0.824 (+0.035 [+0.008, +0.066]) | 0.789 → 0.830 (+0.041 [+0.010, +0.074]) | 0.947 → 0.965 (+0.018 [-0.012, +0.047]) | 0.947 → 0.977 (+0.029 [+0.006, +0.053]) | 0.947 → 0.971 (+0.023 [+0.000, +0.053]) | 0.751 → 0.753 (+0.002 [+0.000, +0.006]) | 0.563 → 0.722 (+0.159 [+0.099, +0.222]) | 0.563 → 0.721 (+0.158 [+0.104, +0.211]) | 0.563 → 0.765 (+0.202 [+0.145, +0.260]) |
| TIMS Bench plant standards | 17 | 100.0 % → 100.0 % | 4,894 → 4,562 | 0.912 → 0.912 (+0.000 [+0.000, +0.000]) | 0.824 → 0.882 (+0.059 [-0.049, +0.176]) | 0.824 → 0.882 (+0.059 [-0.049, +0.176]) | 0.824 → 0.882 (+0.059 [-0.049, +0.176]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) | 0.760 → 0.760 (+0.000 [+0.000, +0.000]) | 0.564 → 0.721 (+0.156 [-0.093, +0.384]) | 0.564 → 0.716 (+0.151 [-0.082, +0.371]) | 0.564 → 0.794 (+0.230 [-0.041, +0.488]) |
| CASMI 2017 | 164 | 97.6 % → 99.4 % | 3,944 → 3,636 | 0.599 → 0.617 (+0.019 [+0.001, +0.043]) | 0.624 → 0.693 (+0.069 [+0.032, +0.108]) | 0.624 → 0.702 (+0.079 [+0.042, +0.118]) | 0.624 → 0.708 (+0.085 [+0.047, +0.125]) | 0.835 → 0.933 (+0.098 [+0.049, +0.146]) | 0.835 → 0.921 (+0.085 [+0.037, +0.134]) | 0.835 → 0.933 (+0.098 [+0.049, +0.146]) | 0.245 → 0.253 (+0.008 [+0.000, +0.021]) | 0.418 → 0.507 (+0.089 [+0.027, +0.148]) | 0.418 → 0.502 (+0.084 [+0.026, +0.146]) | 0.418 → 0.530 (+0.112 [+0.051, +0.171]) |
| CASMI 2022 transfer | 468 | 95.9 % → 98.3 % | 2,535 → 2,811 | 0.215 → 0.233 (+0.018 [+0.005, +0.034]) | 0.302 → 0.381 (+0.079 [+0.051, +0.110]) | 0.302 → 0.395 (+0.093 [+0.065, +0.121]) | 0.302 → 0.413 (+0.112 [+0.084, +0.142]) | 0.615 → 0.699 (+0.083 [+0.047, +0.120]) | 0.615 → 0.716 (+0.100 [+0.066, +0.135]) | 0.615 → 0.720 (+0.105 [+0.070, +0.141]) | 0.179 → 0.192 (+0.013 [+0.003, +0.024]) | 0.278 → 0.373 (+0.095 [+0.062, +0.128]) | 0.278 → 0.380 (+0.101 [+0.071, +0.131]) | 0.278 → 0.401 (+0.123 [+0.090, +0.154]) |
| Public natural products | 3,332 | 93.0 % → 98.2 % | 2,488 → 2,730 | 0.497 → 0.517 (+0.020 [+0.016, +0.025]) | 0.640 → 0.689 (+0.048 [+0.037, +0.059]) | 0.640 → 0.706 (+0.066 [+0.056, +0.076]) | 0.640 → 0.705 (+0.065 [+0.053, +0.075]) | 0.877 → 0.931 (+0.054 [+0.044, +0.064]) | 0.877 → 0.935 (+0.057 [+0.048, +0.067]) | 0.877 → 0.933 (+0.056 [+0.046, +0.065]) | 0.343 → 0.356 (+0.013 [+0.010, +0.016]) | 0.567 → 0.638 (+0.071 [+0.057, +0.085]) | 0.567 → 0.661 (+0.094 [+0.081, +0.108]) | 0.567 → 0.664 (+0.098 [+0.085, +0.112]) |
| GNPS timsTOF stress | 8,033 | 78.9 % → 91.1 % | 3,605 → 4,998 | 0.492 → 0.588 (+0.096 [+0.089, +0.102]) | 0.535 → 0.659 (+0.125 [+0.117, +0.132]) | 0.535 → 0.661 (+0.127 [+0.119, +0.134]) | 0.535 → 0.663 (+0.129 [+0.121, +0.137]) | 0.595 → 0.712 (+0.117 [+0.109, +0.125]) | 0.595 → 0.715 (+0.120 [+0.112, +0.128]) | 0.595 → 0.714 (+0.119 [+0.112, +0.128]) | 0.296 → 0.328 (+0.032 [+0.028, +0.035]) | 0.547 → 0.723 (+0.175 [+0.166, +0.185]) | 0.547 → 0.716 (+0.169 [+0.160, +0.178]) | 0.547 → 0.735 (+0.188 [+0.178, +0.197]) |
| CASMI 2022 transfer, the molecules the ranker never saw | 396 | 98.5 % → 98.7 % | 2,646 → 2,755 | 0.136 → 0.137 (+0.001 [-0.006, +0.009]) | 0.239 → 0.309 (+0.070 [+0.041, +0.101]) | 0.239 → 0.321 (+0.083 [+0.056, +0.110]) | 0.239 → 0.345 (+0.106 [+0.075, +0.139]) | 0.591 → 0.664 (+0.073 [+0.035, +0.114]) | 0.591 → 0.679 (+0.088 [+0.051, +0.126]) | 0.591 → 0.689 (+0.099 [+0.061, +0.141]) | 0.129 → 0.129 (+0.001 [-0.006, +0.009]) | 0.233 → 0.314 (+0.081 [+0.048, +0.113]) | 0.233 → 0.324 (+0.091 [+0.061, +0.121]) | 0.233 → 0.347 (+0.114 [+0.080, +0.147]) |
| Public natural products, the molecules the ranker never saw | 867 | 93.8 % → 98.2 % | 3,067 → 3,063 | 0.574 → 0.591 (+0.016 [+0.008, +0.026]) | 0.578 → 0.640 (+0.063 [+0.044, +0.082]) | 0.578 → 0.656 (+0.078 [+0.059, +0.097]) | 0.578 → 0.661 (+0.083 [+0.063, +0.103]) | 0.847 → 0.892 (+0.045 [+0.025, +0.065]) | 0.847 → 0.896 (+0.050 [+0.031, +0.069]) | 0.847 → 0.898 (+0.052 [+0.032, +0.073]) | 0.417 → 0.426 (+0.009 [+0.004, +0.015]) | 0.416 → 0.533 (+0.117 [+0.090, +0.143]) | 0.416 → 0.550 (+0.134 [+0.110, +0.159]) | 0.416 → 0.569 (+0.153 [+0.128, +0.180]) |
| GNPS timsTOF stress, the molecules the ranker never saw | 2,347 | 84.5 % → 90.7 % | 1,609 → 2,462 | 0.394 → 0.430 (+0.036 [+0.028, +0.045]) | 0.395 → 0.458 (+0.063 [+0.053, +0.073]) | 0.395 → 0.459 (+0.063 [+0.053, +0.074]) | 0.395 → 0.461 (+0.066 [+0.056, +0.077]) | 0.453 → 0.509 (+0.056 [+0.046, +0.067]) | 0.453 → 0.512 (+0.059 [+0.049, +0.070]) | 0.453 → 0.512 (+0.059 [+0.048, +0.070]) | 0.267 → 0.285 (+0.019 [+0.014, +0.024]) | 0.373 → 0.561 (+0.187 [+0.171, +0.202]) | 0.373 → 0.532 (+0.159 [+0.145, +0.173]) | 0.373 → 0.587 (+0.214 [+0.199, +0.230]) |
| CASMI 2022 transfer, **never seen and no reference spectrum left** | 373 | 98.9 % → 98.9 % | 2,652 → 2,812 | 0.101 → 0.099 (-0.002 [-0.007, +0.003]) | 0.210 → 0.280 (+0.071 [+0.040, +0.102]) | 0.210 → 0.294 (+0.084 [+0.055, +0.114]) | 0.210 → 0.318 (+0.109 [+0.078, +0.143]) | 0.579 → 0.654 (+0.075 [+0.035, +0.118]) | 0.579 → 0.670 (+0.091 [+0.056, +0.131]) | 0.579 → 0.681 (+0.102 [+0.064, +0.142]) | 0.103 → 0.101 (-0.002 [-0.007, +0.003]) | 0.216 → 0.290 (+0.074 [+0.042, +0.108]) | 0.216 → 0.300 (+0.084 [+0.053, +0.114]) | 0.216 → 0.326 (+0.110 [+0.077, +0.143]) |
| Public natural products, **never seen and no reference spectrum left** | 35 | 94.3 % → 97.1 % | 1,083 → 2,033 | 0.381 → 0.381 (+0.000 [+0.000, +0.000]) | 0.422 → 0.480 (+0.058 [-0.042, +0.163]) | 0.422 → 0.497 (+0.075 [-0.029, +0.187]) | 0.422 → 0.524 (+0.102 [+0.012, +0.195]) | 0.857 → 0.914 (+0.057 [+0.000, +0.143]) | 0.857 → 0.914 (+0.057 [+0.000, +0.143]) | 0.857 → 0.914 (+0.057 [+0.000, +0.143]) | 0.388 → 0.388 (+0.000 [+0.000, +0.000]) | 0.429 → 0.503 (+0.075 [-0.032, +0.179]) | 0.429 → 0.530 (+0.101 [-0.016, +0.214]) | 0.429 → 0.558 (+0.130 [+0.032, +0.229]) |
| GNPS timsTOF stress, **never seen and no reference spectrum left** | 138 | 84.8 % → 87.7 % | 1,826 → 2,088 | 0.145 → 0.156 (+0.011 [-0.000, +0.027]) | 0.281 → 0.395 (+0.114 [+0.058, +0.173]) | 0.281 → 0.406 (+0.124 [+0.074, +0.174]) | 0.281 → 0.420 (+0.138 [+0.085, +0.193]) | 0.587 → 0.717 (+0.130 [+0.072, +0.196]) | 0.587 → 0.717 (+0.130 [+0.072, +0.196]) | 0.587 → 0.739 (+0.152 [+0.087, +0.217]) | 0.164 → 0.175 (+0.011 [-0.000, +0.029]) | 0.324 → 0.450 (+0.126 [+0.065, +0.190]) | 0.324 → 0.447 (+0.123 [+0.071, +0.180]) | 0.324 → 0.470 (+0.146 [+0.090, +0.207]) |
| CASMI 2022 transfer, **never seen, no reference spectrum left, annotated answer** | 172 | 98.3 % → 97.7 % | 2,442 → 2,811 | 0.143 → 0.147 (+0.004 [-0.001, +0.012]) | 0.286 → 0.330 (+0.044 [-0.007, +0.094]) | 0.286 → 0.367 (+0.081 [+0.035, +0.130]) | 0.286 → 0.378 (+0.092 [+0.043, +0.141]) | 0.762 → 0.773 (+0.012 [-0.046, +0.070]) | 0.762 → 0.808 (+0.046 [-0.006, +0.099]) | 0.762 → 0.802 (+0.041 [-0.017, +0.099]) | 0.147 → 0.150 (+0.004 [-0.001, +0.012]) | 0.299 → 0.347 (+0.047 [-0.008, +0.101]) | 0.299 → 0.380 (+0.080 [+0.031, +0.131]) | 0.299 → 0.389 (+0.089 [+0.035, +0.143]) |

What changed between the two: the isomer stage's cut and the ranking weights fitted on its lists ([formula_to_isomer/posterior_cut.md](../../../formula_to_isomer/posterior_cut.md)); the ranker, `sim67` in place of `final30`, with its weights refitted ([simulated_finetune](../../../simulated_finetune/README.md)); since 13 November 2026 GLACIER's simulated-spectrum term in the default set ([simulated_feature](../../../simulated_feature/README.md)); `ranker-fragments-analogues`, the fragment and analogue terms on the ranker's score without GLACIER's term ([joint_evidence](../../../isomer_rank/joint_evidence.md)); and `ranker-glacier-fragments-analogues`, the default since 17 November 2026, GLACIER's term and those terms together ([combined_set](../../../isomer_rank/combined_set.md)).

**To judge what a change will do on the public board, read the rows "never seen and no reference spectrum left"**, CASMI 2022 transfer's first: the molecules within reach
that the ranker was not trained on and that have no reference spectrum left once their own copies are hidden. Most of the hidden test is of that kind. The whole-dataset rows
gain mostly on molecules with a reference spectrum or a trained-on ranker, and that gain did not show on the board
([what the submission of 12 November 2026 taught](../../submission_2026-11-12.md)). **Of CASMI 2022 transfer's rows, read the one of the annotated answers**: of the
board's eight moves between the nine pipelines it scored, the six that use no GLACIER simulation followed about 0.57 of the gain on those, within 0.01; the two
that use GLACIER's simulations (the ranker retrained with them, GLACIER's term) moved the board more than that, and the gain on the PubChem-only answers of the
same molecules forecast the board neither way ([the record](../../board_moves/board_moves.md)).

## Beside the public board

The board: `formula-only` 0.188, the ranker 0.264 **(board)**, hit@25 about 0.544 ([shuffle probe](../../../isomer_rank/shuffle_probe.md)). **Those three scores are the submitted
pipeline's**, so they are set beside its readings. "Scale" is the one factor that best maps a set's three board-like readings onto the board's, and "largest miss" what is left
at that factor.

**The pipeline as submitted** ([its record](../../pipeline_readings/submitted_2026-11-11/summary.json)):

| set | molecules | out of reach | `formula-only` | the ranker | hit@25 | the ranker − `formula-only` | MRR when hit | scale | largest miss |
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

| set | molecules | out of reach | `formula-only` | `ranker-glacier` | `ranker-fragments-analogues` | `ranker-glacier-fragments-analogues` | hit@25 (`ranker-glacier-fragments-analogues`) | `ranker-glacier-fragments-analogues` − `ranker-glacier` | MRR when hit (`ranker-glacier-fragments-analogues`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 0.0 % | 0.832 [0.782, 0.877] | 0.819 [0.769, 0.864] | 0.824 [0.776, 0.872] | 0.830 [0.782, 0.876] | 0.971 [0.942, 0.994] | +0.010 [-0.001, +0.024] | 0.85 |
| TIMS Bench plant standards | 17 | 0.0 % | 0.912 [0.824, 1.000] | 0.882 [0.765, 0.971] | 0.882 [0.765, 0.971] | 0.882 [0.765, 0.971] | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 0.88 |
| CASMI 2017 | 164 | 0.0 % | 0.617 [0.553, 0.680] | 0.693 [0.629, 0.753] | 0.702 [0.641, 0.761] | 0.708 [0.650, 0.769] | 0.933 [0.896, 0.970] | +0.015 [+0.003, +0.030] | 0.76 |
| CASMI 2022 transfer | 468 | 0.2 % | 0.233 [0.201, 0.268] | 0.381 [0.341, 0.420] | 0.395 [0.356, 0.432] | 0.413 [0.374, 0.449] | 0.720 [0.682, 0.761] | +0.032 [+0.021, +0.044] | 0.57 |
| Public natural products | 3,332 | 0.7 % | 0.517 [0.503, 0.532] | 0.689 [0.676, 0.702] | 0.706 [0.694, 0.718] | 0.705 [0.692, 0.716] | 0.933 [0.925, 0.941] | +0.016 [+0.012, +0.020] | 0.76 |
| GNPS timsTOF stress | 8,033 | 22.4 % | 0.588 [0.577, 0.598] | 0.659 [0.649, 0.669] | 0.661 [0.651, 0.671] | 0.663 [0.653, 0.674] | 0.714 [0.704, 0.724] | +0.004 [+0.003, +0.005] | 0.93 |
| CASMI 2022 transfer / the ranker never saw | 396 | 0.2 % | 0.137 [0.109, 0.166] | 0.309 [0.272, 0.345] | 0.321 [0.285, 0.359] | 0.345 [0.307, 0.386] | 0.689 [0.641, 0.735] | +0.036 [+0.023, +0.050] | 0.50 |
| CASMI 2022 transfer / absent from train, reference and MassSpecGym | 373 | 0.3 % | 0.099 [0.075, 0.124] | 0.278 [0.243, 0.315] | 0.291 [0.254, 0.328] | 0.316 [0.280, 0.355] | 0.678 [0.630, 0.727] | +0.038 [+0.025, +0.052] | 0.47 |
| GNPS timsTOF stress / the ranker never saw | 2,347 | 43.8 % | 0.430 [0.410, 0.449] | 0.458 [0.439, 0.478] | 0.459 [0.439, 0.479] | 0.461 [0.442, 0.480] | 0.512 [0.492, 0.533] | +0.003 [+0.001, +0.005] | 0.90 |
| Public natural products / the ranker never saw | 867 | 0.0 % | 0.591 [0.563, 0.618] | 0.640 [0.613, 0.669] | 0.656 [0.630, 0.682] | 0.661 [0.635, 0.688] | 0.898 [0.879, 0.917] | +0.020 [+0.013, +0.027] | 0.74 |
| **the board, the current pipeline** | | | not submitted | **0.392** | **0.386** | **0.409** | | | |

At the factor that mapped the submitted pipeline's CASMI 2022 readings onto the board (0.88), the current pipeline's CASMI 2022 readings project to 0.206 under `formula-only`, 0.336 under `ranker-glacier`, 0.348 under `ranker-fragments-analogues` and 0.364 under `ranker-glacier-fragments-analogues`: a projection from one dataset of 468 molecules. The board has read above this projection since the ranker learned from simulated spectra. The board gave `ranker-glacier` **0.392**: +0.056 against the projection and +0.128 against the submitted pipeline's ranker, 0.264. The board gave `ranker-fragments-analogues` **0.386**: +0.038 against the projection and +0.122 against the submitted pipeline's ranker, 0.264. The board gave `ranker-glacier-fragments-analogues` **0.409**: +0.045 against the projection and +0.145 against the submitted pipeline's ranker, 0.264.

### Beside the archived pipeline

The archived pipeline was read on CASMI 2022's 392 molecules outside the cleaned table (legacy: `results/benchmark/casmi2022/README.md`) and on the board (legacy:
`results/kaggle/submissions.csv`). Ours is the 373 of those enrolled here that are absent from every corpus, board-like.

| method | CASMI 2022, new molecules | public board |
|---|---:|---:|
| archived: library search alone (`cosine_padded`) | 0.040 | 0.169 |
| ours as submitted: `formula-only` | 0.101 [0.076, 0.124] | 0.188 |
| ours now: `formula-only` | 0.099 [0.075, 0.124] | no submission |
| archived: the same ranker with a prior (S4 `merge_prior`) | 0.198 | 0.253 |
| ours as submitted: the ranker | 0.207 [0.175, 0.238] | 0.264 |
| ours now: `ranker-glacier` | 0.278 [0.243, 0.315] | 0.392 |
| ours now: `ranker-fragments-analogues` | 0.291 [0.254, 0.328] | 0.386 |
| ours now: `ranker-glacier-fragments-analogues` | 0.316 [0.280, 0.355] | 0.409 |
| archived: trees with fragment, simulated-spectrum and analogue signals (`combined3`) | 0.297 | 0.359 |
| archived: the same, regrouped training (S1) | 0.331 | 0.387 |

The ranker's set is where the archived pipeline's S4 was; what the archive added after that was worth +0.13 on both. `ranker-fragments-analogues` adds two of the archive's evidence families (fragments and analogues) as terms of the same score rather than as features of trees.

## The ranker's training exposure

The shipped ranker, `sim67` (since 12 November 2026; before it the archived `final30`), was trained on the cleaned table without the 5,806 keys of the legacy tiers, as
`final30` was (legacy: `results/ranker/final30.json`), and on simulated spectra of 815,245 annotated structures without a library spectrum, none of them a molecule of the
cleaned table ([simulated_finetune](../../../simulated_finetune/README.md)). For every molecule of these datasets, "in a legacy tier" equals membership of that list, so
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

Library off, `formula-only` → `ranker-glacier` (the paired gain):

| dataset | never seen | trained on |
|---|---|---|
| CASMI 2017 | 0.191 → 0.432, +0.241 [+0.116, +0.371] (49) | 0.279 → 0.540, +0.261 [+0.174, +0.347] (115) |
| CASMI 2022 transfer | 0.129 → 0.314, +0.184 [+0.146, +0.223] (396) | 0.533 → 0.700, +0.167 [+0.072, +0.266] (72) |
| Public natural products | 0.426 → 0.533, +0.107 [+0.074, +0.140] (867) | 0.331 → 0.674, +0.343 [+0.326, +0.361] (2,465) |
| GNPS timsTOF stress | 0.285 → 0.561, +0.276 [+0.258, +0.293] (2,347) | 0.346 → 0.789, +0.444 [+0.432, +0.455] (5,686) |

The two columns differ in documentation as well as in exposure, so the comparison is made within documentation strata. Reachable molecules whose answer is among the
candidates, pooled over the six datasets, library off:

| the answer's PubMed records | never seen: molecules | `formula-only` | `ranker-glacier` | gain | trained on: molecules | `formula-only` | `ranker-glacier` | gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 618 | 0.063 | 0.486 | +0.423 [+0.389, +0.456] | 1,704 | 0.125 | 0.755 | +0.631 [+0.613, +0.649] |
| 1 to 9 | 682 | 0.268 | 0.552 | +0.285 [+0.252, +0.319] | 2,615 | 0.305 | 0.797 | +0.491 [+0.475, +0.508] |
| 10 to 99 | 558 | 0.529 | 0.725 | +0.196 [+0.158, +0.235] | 1,835 | 0.571 | 0.879 | +0.309 [+0.289, +0.329] |
| 100 or more | 883 | 0.818 | 0.744 | -0.074 [-0.104, -0.043] | 1,012 | 0.786 | 0.872 | +0.086 [+0.063, +0.112] |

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

| | molecules | among candidates | `formula-only` | `ranker-glacier` | `ranker-fragments-analogues` | `ranker-glacier-fragments-analogues` | hit@25 (`ranker-fragments-analogues`) | hit@100 (`ranker-fragments-analogues`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| annotated answers | 250 | 0.976 | 0.334 | 0.468 | 0.499 | 0.505 | 0.836 | 0.904 |
| PubChem-only answers | 218 | 0.991 | 0.118 | 0.281 | 0.275 | 0.308 | 0.578 | 0.739 |
| no PubMed record | 271 | | 0.052 | 0.255 | 0.251 | 0.288 | 0.620 | |
| 1 to 9 | 120 | | 0.298 | 0.406 | 0.460 | 0.447 | 0.808 | |
| 10 to 99 | 32 | | 0.633 | 0.712 | 0.732 | 0.754 | 0.844 | |
| 100 or more | 45 | | 0.867 | 0.835 | 0.847 | 0.837 | 0.956 | |
| AnalytiCon (natural products) | 391 | 0.987 | 0.128 | 0.301 | 0.314 | 0.337 | | |
| eMolecules (commercial) | 77 | 0.961 | 0.770 | 0.789 | 0.802 | 0.799 | | |

- 125 answers are among the candidates and outside `ranker-fragments-analogues`'s 25. 72.0 % of them are PubChem-only, the median rank of their formula is 1, and 73 are beyond place 100. The formula is right; the structure loses among its isomers.
- **What this does to the shuffle probe's reading.** The probe gave a hit@25 of about 0.54 on the board for the submitted pipeline, first read as 28 to 40 % of the test in no
  database. On CASMI 2022 transfer nearly every answer is in the index and many still miss the 25, so a known molecule ranked below 25 explains most of such misses; read against
  this set, about 12 % of the test is out of reach ([the submitted pipeline's page](../../pipeline_readings/submitted_2026-11-11/pipeline_readings.md)).

## Other readings

- **GNPS timsTOF stress by chemistry group**, board-like: confirmed multiplex products (1,566; 26.4 % reachable) 0.041 → 0.104 → 0.115 → 0.113; multiplex-related (633; 24.8 % reachable) 0.075 → 0.130 → 0.131 → 0.136; other provenance (5,834; 97.2 % reachable) 0.790 → 0.866 → 0.866 → 0.868 (`formula-only` → `ranker-glacier` → `ranker-fragments-analogues` → `ranker-glacier-fragments-analogues`).
- **The formula stages** rank the answer's formula first for 78.4 % of Enveda natural products, 88.2 % of TIMS Bench plant standards, 68.3 % of CASMI 2017, 60.7 % of CASMI 2022 transfer, 59.7 % of Public natural products, 32.1 % of GNPS timsTOF stress. GNPS precursors are written to three decimals; Public natural products' precursors are mostly calculated, which flatters the formula stages there.

## For a combiner

Notes for work on a combiner that trusts the literature counts when they exist and the ranker when they do not.

- **Judge it on molecules the ranker never saw** (`trained_on` false in `per_molecule.csv`). On the others the cosine is in-sample and a combiner will learn to trust it too much.
- **The size of the prize.** Never-seen molecules, library off, by the answer's PubMed records: `formula-only` reads 0.063 / 0.268 / 0.529 / 0.818 and `ranker-glacier` 0.486 / 0.552 / 0.725 / 0.744. Taking the better set per stratum is the least a combiner should reach.
- **CASMI 2022 transfer is the yardstick, and it is an external check.** The datasets keep it outside routine fitting (`fold = external_check`). Read a finished candidate on it; do
  not fit or tune on it. Its board-like figures to beat: `ranker-glacier` 0.381 [0.341, 0.420], hit@25 0.699; by class, annotated 0.468 and PubChem-only 0.281; by PubMed records 0.255 / 0.406 / 0.712 / 0.835.
- **What the board rewards.** 57.9 % of CASMI 2022 transfer's answers have no PubMed record and 46.6 % are PubChem-only. The larger loss is the
  PubChem-only answer ranked below its annotated isomers: the class prior gives the PubChem-only class one third.
- **Where the per-candidate data are** (gitignored, on the box): `<runs>/<dataset>/<view>/` of the checkout that ran `pipeline_readings.py` (this summary's `runs`).
  - `formula_to_isomer/candidates.parquet`: every candidate with `formula_rank`, `formula_llr`, the source flags and the literature counts; `formulas.parquet` and
    `molecules.parquet` there have each formula's posterior and the molecule's confidence.
  - `isomer_rank_ranker_glacier_nolib/ranked.parquet`: the best 100 per molecule under `ranker-glacier` with `score`, `prior`, `formula`, `spectral` and `simulated`. `isomer_rank_formula_only_nolib/` is the same under `formula-only`.
  - `isomer_rank_formula_only_twins/` and `isomer_rank_formula_only_noref/`: the library rule's promotions (`promoted`, `library_cosine`) under the two hiding conditions.
- **Folds.** `fold` is the datasets' global molecule fold (0 to 4, or `external_check`). The weights of `formula-only` and the ranker are fitted on the legacy dev tiers. `ranker-fragments-analogues`'s three evidence
  weights are fitted on the never-seen molecules of Enveda natural products, TIMS Bench plant standards and Public natural products (`pipeline/isomer_rank/fit.py --fit
  fragments`), so those rows are read here with weights fitted on them (their out-of-fold readings are [joint_evidence](../../../isomer_rank/joint_evidence.md)'s).
  GNPS timsTOF stress, CASMI 2022 transfer and CASMI 2017 take no part in any fit of `ranker-fragments-analogues`.

## Treatments read beside the default

A treatment is a run of the ranking stage beside the standard ones (pipeline_readings.py `--q`, `--annotated-first` or `--treatment-set`), library off,
assembled under the library conditions as every set is. Each is set against the default set on the same molecules, paired by molecule (95 % bootstrap
interval). No board score belongs to a treatment: none was submitted.

### `ranker_glacier_fragments_analogues__annotated_first`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| GNPS timsTOF stress, every molecule | 8033 | 0.6632 | 0.6241 | -0.0391 [-0.0430, -0.0351] | 80 / 579 | 0.714 → 0.668 | 0.6211, 0.5027, -0.1183 [-0.1253, -0.1119] |

Not read with this treatment: Enveda natural products, TIMS Bench plant standards, CASMI 2017, CASMI 2022 transfer, Public natural products.

### `ranker_glacier_fragments_analogues__share_0p05`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| GNPS timsTOF stress, every molecule | 8033 | 0.6632 | 0.6608 | -0.0024 [-0.0033, -0.0014] | 71 / 157 | 0.714 → 0.714 | 0.6211, 0.6189, -0.0021 [-0.0034, -0.0008] |

Not read with this treatment: Enveda natural products, TIMS Bench plant standards, CASMI 2017, CASMI 2022 transfer, Public natural products.

### `ranker_glacier_fragments_analogues__share_0p15`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| GNPS timsTOF stress, every molecule | 8033 | 0.6632 | 0.6624 | -0.0008 [-0.0014, -0.0001] | 54 / 90 | 0.714 → 0.714 | 0.6211, 0.6207, -0.0003 [-0.0012, +0.0005] |

Not read with this treatment: Enveda natural products, TIMS Bench plant standards, CASMI 2017, CASMI 2022 transfer, Public natural products.

### `ranker_mean_of_three_glacier_fragments_substructure_npflag__set`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| Enveda natural products, every molecule | 171 | 0.8295 | 0.8489 | +0.0194 [+0.0024, +0.0388] | 10 / 6 | 0.971 → 0.965 | 0.6633, 0.6892, +0.0259 [+0.0056, +0.0485] |
| TIMS Bench plant standards, every molecule | 17 | 0.8824 | 0.9314 | +0.0490 [-0.0196, +0.1471] | 2 / 1 | 1.000 → 1.000 | 0.6544, 0.7475, +0.0931 [-0.0539, +0.2452] |
| CASMI 2017, every molecule | 164 | 0.7082 | 0.7160 | +0.0078 [-0.0089, +0.0265] | 14 / 14 | 0.933 → 0.933 | 0.4392, 0.4647, +0.0255 [+0.0020, +0.0509] |
| CASMI 2022 transfer, every molecule | 468 | 0.4132 | 0.4203 | +0.0071 [-0.0055, +0.0197] | 84 / 63 | 0.720 → 0.731 | 0.3858, 0.3999, +0.0141 [+0.0008, +0.0273] |
| CASMI 2022 transfer, never seen, no reference spectrum left (the stratum) | 373 | 0.3184 | 0.3249 | +0.0064 [-0.0089, +0.0219] | 79 / 61 | 0.681 → 0.692 | 0.3184, 0.3249, +0.0064 [-0.0086, +0.0220] |
| CASMI 2022 transfer, the stratum, annotated answer (the key row) | 172 | 0.3784 | 0.4026 | +0.0242 [+0.0028, +0.0464] | 45 / 29 | 0.802 → 0.814 | 0.3784, 0.4026, +0.0242 [+0.0030, +0.0465] |
| CASMI 2022 transfer, the stratum, PubChem-only answer | 201 | 0.2671 | 0.2584 | -0.0088 [-0.0304, +0.0114] | 34 / 32 | 0.577 → 0.587 | 0.2671, 0.2584, -0.0088 [-0.0303, +0.0113] |
| Public natural products, every molecule | 3332 | 0.7048 | 0.7250 | +0.0202 [+0.0155, +0.0250] | 448 / 180 | 0.933 → 0.939 | 0.5986, 0.6300, +0.0314 [+0.0252, +0.0375] |

Not read with this treatment: GNPS timsTOF stress.

### `ranker_mean_of_three_glacier_fragments_substructure_npflag_embedding__set`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| Enveda natural products, every molecule | 171 | 0.8295 | 0.8518 | +0.0223 [+0.0037, +0.0440] | 10 / 6 | 0.971 → 0.965 | 0.6633, 0.6961, +0.0328 [+0.0075, +0.0594] |
| TIMS Bench plant standards, every molecule | 17 | 0.8824 | 0.9314 | +0.0490 [-0.0196, +0.1373] | 2 / 1 | 1.000 → 1.000 | 0.6544, 0.7426, +0.0882 [-0.0490, +0.2451] |
| CASMI 2017, every molecule | 164 | 0.7082 | 0.7226 | +0.0144 [-0.0038, +0.0341] | 16 / 13 | 0.933 → 0.933 | 0.4392, 0.4712, +0.0320 [+0.0074, +0.0587] |
| CASMI 2022 transfer, every molecule | 468 | 0.4132 | 0.4229 | +0.0097 [-0.0029, +0.0219] | 85 / 67 | 0.720 → 0.731 | 0.3858, 0.4011, +0.0153 [+0.0017, +0.0296] |
| CASMI 2022 transfer, never seen, no reference spectrum left (the stratum) | 373 | 0.3184 | 0.3280 | +0.0095 [-0.0054, +0.0247] | 79 / 65 | 0.681 → 0.689 | 0.3184, 0.3280, +0.0095 [-0.0059, +0.0248] |
| CASMI 2022 transfer, the stratum, annotated answer (the key row) | 172 | 0.3784 | 0.4071 | +0.0287 [+0.0059, +0.0533] | 47 / 31 | 0.802 → 0.826 | 0.3784, 0.4071, +0.0287 [+0.0067, +0.0530] |
| CASMI 2022 transfer, the stratum, PubChem-only answer | 201 | 0.2671 | 0.2603 | -0.0069 [-0.0283, +0.0129] | 32 / 34 | 0.577 → 0.572 | 0.2671, 0.2603, -0.0069 [-0.0274, +0.0132] |
| Public natural products, every molecule | 3332 | 0.7048 | 0.7256 | +0.0209 [+0.0157, +0.0261] | 451 / 185 | 0.933 → 0.939 | 0.5986, 0.6308, +0.0322 [+0.0264, +0.0381] |

Not read with this treatment: GNPS timsTOF stress.

### `ranker_mean_of_three_glacier_fragments_substructure_npflag_obtainable__set`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| CASMI 2017, every molecule | 164 | 0.7082 | 0.7222 | +0.0141 [-0.0056, +0.0355] | 19 / 14 | 0.933 → 0.933 | 0.4392, 0.5030, +0.0638 [+0.0331, +0.0970] |
| CASMI 2022 transfer, every molecule | 468 | 0.4132 | 0.4385 | +0.0253 [+0.0104, +0.0409] | 111 / 57 | 0.720 → 0.742 | 0.3858, 0.4229, +0.0372 [+0.0208, +0.0535] |
| CASMI 2022 transfer, never seen, no reference spectrum left (the stratum) | 373 | 0.3184 | 0.3465 | +0.0280 [+0.0104, +0.0475] | 104 / 55 | 0.681 → 0.702 | 0.3184, 0.3465, +0.0280 [+0.0100, +0.0461] |
| CASMI 2022 transfer, the stratum, annotated answer (the key row) | 172 | 0.3784 | 0.4508 | +0.0724 [+0.0431, +0.1022] | 68 / 21 | 0.802 → 0.837 | 0.3784, 0.4508, +0.0724 [+0.0428, +0.1034] |
| CASMI 2022 transfer, the stratum, PubChem-only answer | 201 | 0.2671 | 0.2572 | -0.0100 [-0.0334, +0.0112] | 36 / 34 | 0.577 → 0.587 | 0.2671, 0.2572, -0.0100 [-0.0328, +0.0099] |

Not read with this treatment: Enveda natural products, TIMS Bench plant standards, Public natural products, GNPS timsTOF stress.

### `ranker_mean_of_three_glacier_fragments_substructure_npflag_obtainable_refit_c__set`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| CASMI 2017, every molecule | 164 | 0.7082 | 0.7574 | +0.0493 [+0.0145, +0.0858] | 29 / 12 | 0.933 → 0.957 | 0.4392, 0.5577, +0.1185 [+0.0714, +0.1654] |
| CASMI 2022 transfer, every molecule | 468 | 0.4132 | 0.4165 | +0.0034 [-0.0228, +0.0283] | 98 / 115 | 0.720 → 0.714 | 0.3858, 0.3984, +0.0127 [-0.0137, +0.0412] |
| CASMI 2022 transfer, never seen, no reference spectrum left (the stratum) | 373 | 0.3184 | 0.3166 | -0.0018 [-0.0340, +0.0293] | 89 / 112 | 0.681 → 0.662 | 0.3184, 0.3166, -0.0018 [-0.0325, +0.0290] |
| CASMI 2022 transfer, the stratum, annotated answer (the key row) | 172 | 0.3784 | 0.5011 | +0.1227 [+0.0772, +0.1693] | 80 / 30 | 0.802 → 0.895 | 0.3784, 0.5011, +0.1227 [+0.0792, +0.1695] |
| CASMI 2022 transfer, the stratum, PubChem-only answer | 201 | 0.2671 | 0.1587 | -0.1084 [-0.1450, -0.0715] | 9 / 82 | 0.577 → 0.463 | 0.2671, 0.1587, -0.1084 [-0.1468, -0.0751] |

Not read with this treatment: Enveda natural products, TIMS Bench plant standards, Public natural products, GNPS timsTOF stress.

### `ranker_mean_of_three_glacier_fragments_substructure_npshare_before__set`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| Enveda natural products, every molecule | 171 | 0.8295 | 0.8444 | +0.0149 [-0.0040, +0.0377] | 9 / 10 | 0.971 → 0.965 | 0.6633, 0.6788, +0.0154 [-0.0084, +0.0420] |
| TIMS Bench plant standards, every molecule | 17 | 0.8824 | 0.9314 | +0.0490 [-0.0196, +0.1373] | 2 / 1 | 1.000 → 1.000 | 0.6544, 0.7475, +0.0931 [-0.0441, +0.2353] |
| CASMI 2017, every molecule | 164 | 0.7082 | 0.7130 | +0.0048 [-0.0152, +0.0251] | 16 / 17 | 0.933 → 0.939 | 0.4392, 0.4563, +0.0171 [-0.0063, +0.0436] |
| CASMI 2022 transfer, every molecule | 468 | 0.4132 | 0.4458 | +0.0326 [+0.0190, +0.0480] | 116 / 56 | 0.720 → 0.758 | 0.3858, 0.4235, +0.0377 [+0.0220, +0.0534] |
| CASMI 2022 transfer, never seen, no reference spectrum left (the stratum) | 373 | 0.3184 | 0.3571 | +0.0387 [+0.0216, +0.0568] | 112 / 54 | 0.681 → 0.727 | 0.3184, 0.3571, +0.0387 [+0.0202, +0.0569] |
| CASMI 2022 transfer, the stratum, annotated answer (the key row) | 172 | 0.3784 | 0.3949 | +0.0165 [-0.0077, +0.0423] | 43 / 41 | 0.802 → 0.808 | 0.3784, 0.3949, +0.0165 [-0.0092, +0.0426] |
| CASMI 2022 transfer, the stratum, PubChem-only answer | 201 | 0.2671 | 0.3248 | +0.0577 [+0.0326, +0.0842] | 69 / 13 | 0.577 → 0.657 | 0.2671, 0.3248, +0.0577 [+0.0345, +0.0832] |
| Public natural products, every molecule | 3332 | 0.7048 | 0.7186 | +0.0138 [+0.0085, +0.0192] | 410 / 272 | 0.933 → 0.937 | 0.5986, 0.6209, +0.0223 [+0.0161, +0.0288] |

Not read with this treatment: GNPS timsTOF stress.

### `ranker_mean_of_three_glacier_fragments_substructure_npshare_before_embedding__set`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| Enveda natural products, every molecule | 171 | 0.8295 | 0.8484 | +0.0189 [+0.0008, +0.0415] | 9 / 8 | 0.971 → 0.965 | 0.6633, 0.6886, +0.0253 [+0.0014, +0.0510] |
| TIMS Bench plant standards, every molecule | 17 | 0.8824 | 0.9314 | +0.0490 [-0.0196, +0.1373] | 2 / 1 | 1.000 → 1.000 | 0.6544, 0.7377, +0.0833 [-0.0588, +0.2305] |
| CASMI 2017, every molecule | 164 | 0.7082 | 0.7187 | +0.0105 [-0.0081, +0.0308] | 18 / 14 | 0.933 → 0.939 | 0.4392, 0.4621, +0.0229 [-0.0015, +0.0479] |
| CASMI 2022 transfer, every molecule | 468 | 0.4132 | 0.4486 | +0.0354 [+0.0219, +0.0507] | 115 / 50 | 0.720 → 0.763 | 0.3858, 0.4245, +0.0387 [+0.0230, +0.0552] |
| CASMI 2022 transfer, never seen, no reference spectrum left (the stratum) | 373 | 0.3184 | 0.3606 | +0.0421 [+0.0239, +0.0602] | 111 / 48 | 0.681 → 0.732 | 0.3184, 0.3606, +0.0421 [+0.0246, +0.0608] |
| CASMI 2022 transfer, the stratum, annotated answer (the key row) | 172 | 0.3784 | 0.4036 | +0.0252 [-0.0008, +0.0513] | 43 / 37 | 0.802 → 0.814 | 0.3784, 0.4036, +0.0252 [+0.0002, +0.0517] |
| CASMI 2022 transfer, the stratum, PubChem-only answer | 201 | 0.2671 | 0.3237 | +0.0566 [+0.0333, +0.0825] | 68 / 11 | 0.577 → 0.662 | 0.2671, 0.3237, +0.0566 [+0.0330, +0.0812] |
| Public natural products, every molecule | 3332 | 0.7048 | 0.7184 | +0.0137 [+0.0085, +0.0189] | 417 / 268 | 0.933 → 0.937 | 0.5986, 0.6210, +0.0224 [+0.0161, +0.0289] |

Not read with this treatment: GNPS timsTOF stress.

### `ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| Enveda natural products, every molecule | 171 | 0.8295 | 0.8585 | +0.0290 [+0.0079, +0.0536] | 15 / 4 | 0.971 → 0.965 | 0.6633, 0.7158, +0.0525 [+0.0247, +0.0817] |
| TIMS Bench plant standards, every molecule | 17 | 0.8824 | 0.9412 | +0.0588 [+0.0000, +0.1471] | 2 / 0 | 1.000 → 1.000 | 0.6544, 0.7917, +0.1373 [+0.0294, +0.2647] |
| CASMI 2017, every molecule | 164 | 0.7082 | 0.7234 | +0.0153 [-0.0084, +0.0397] | 22 / 13 | 0.933 → 0.939 | 0.4392, 0.4906, +0.0514 [+0.0220, +0.0850] |
| CASMI 2022 transfer, every molecule | 468 | 0.4132 | 0.4643 | +0.0512 [+0.0346, +0.0685] | 144 / 40 | 0.720 → 0.776 | 0.3858, 0.4479, +0.0621 [+0.0436, +0.0813] |
| CASMI 2022 transfer, never seen, no reference spectrum left (the stratum) | 373 | 0.3184 | 0.3793 | +0.0608 [+0.0401, +0.0824] | 137 / 38 | 0.681 → 0.745 | 0.3184, 0.3793, +0.0608 [+0.0399, +0.0814] |
| CASMI 2022 transfer, the stratum, annotated answer (the key row) | 172 | 0.3784 | 0.4500 | +0.0716 [+0.0392, +0.1033] | 67 / 24 | 0.802 → 0.843 | 0.3784, 0.4500, +0.0716 [+0.0406, +0.1059] |
| CASMI 2022 transfer, the stratum, PubChem-only answer | 201 | 0.2671 | 0.3187 | +0.0516 [+0.0265, +0.0769] | 70 / 14 | 0.577 → 0.662 | 0.2671, 0.3187, +0.0516 [+0.0259, +0.0763] |
| Public natural products, every molecule | 3332 | 0.7048 | 0.7364 | +0.0316 [+0.0259, +0.0375] | 537 / 187 | 0.933 → 0.943 | 0.5986, 0.6510, +0.0524 [+0.0457, +0.0595] |

Not read with this treatment: GNPS timsTOF stress.

### `ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable_refit_c__set`

| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |
|---|---:|---:|---:|---|---|---|---|
| Enveda natural products, every molecule | 171 | 0.8295 | 0.8857 | +0.0562 [+0.0293, +0.0864] | 21 / 1 | 0.971 → 0.988 | 0.6633, 0.7697, +0.1063 [+0.0705, +0.1431] |
| TIMS Bench plant standards, every molecule | 17 | 0.8824 | 0.9706 | +0.0882 [+0.0000, +0.2059] | 3 / 0 | 1.000 → 1.000 | 0.6544, 0.8309, +0.1765 [+0.0686, +0.3039] |
| CASMI 2017, every molecule | 164 | 0.7082 | 0.7698 | +0.0616 [+0.0253, +0.0981] | 27 / 11 | 0.933 → 0.957 | 0.4392, 0.5632, +0.1240 [+0.0762, +0.1730] |
| CASMI 2022 transfer, every molecule | 468 | 0.4132 | 0.4620 | +0.0488 [+0.0249, +0.0725] | 150 / 75 | 0.720 → 0.784 | 0.3858, 0.4443, +0.0586 [+0.0339, +0.0841] |
| CASMI 2022 transfer, never seen, no reference spectrum left (the stratum) | 373 | 0.3184 | 0.3754 | +0.0569 [+0.0288, +0.0876] | 141 / 72 | 0.681 → 0.751 | 0.3184, 0.3754, +0.0569 [+0.0286, +0.0854] |
| CASMI 2022 transfer, the stratum, annotated answer (the key row) | 172 | 0.3784 | 0.5014 | +0.1230 [+0.0753, +0.1727] | 77 / 32 | 0.802 → 0.866 | 0.3784, 0.5014, +0.1230 [+0.0751, +0.1722] |
| CASMI 2022 transfer, the stratum, PubChem-only answer | 201 | 0.2671 | 0.2675 | +0.0003 [-0.0333, +0.0344] | 64 / 40 | 0.577 → 0.652 | 0.2671, 0.2675, +0.0003 [-0.0317, +0.0331] |
| Public natural products, every molecule | 3332 | 0.7048 | 0.7338 | +0.0290 [+0.0215, +0.0372] | 603 / 319 | 0.933 → 0.952 | 0.5986, 0.6566, +0.0580 [+0.0490, +0.0674] |

Not read with this treatment: GNPS timsTOF stress.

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

`--reuse <an earlier run's tree>` runs only the isomer stage and the ranking when the formula stages are unchanged; `--evaluation`, `--index`, `--reference`, `--library`,
`--ranker` and `--glacier` name the inputs when they are not under this checkout's `build/`; `--cosines` reads the ranker's cosines from the caches of
`pipeline/isomer_rank/cosine_cache.py` and `--structures` names `ranker-fragments-analogues`'s fingerprint table. The whole run takes about 45 minutes on 16 free processes.
