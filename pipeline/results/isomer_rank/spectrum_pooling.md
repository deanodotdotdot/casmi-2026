# How a molecule's spectra are pooled into the ranker's and GLACIER's cosines: read, not adopted (17 November 2026)

**The result.** No way of pooling a molecule's spectra beats the default's on the development folds by more than the noise, and the best one found does not gain on the external check. The best, chosen after a search over 36 variants (GLACIER's cosine weighted by m/z, and its positive and negative spectra as two terms), reads against the default pooling with b and c refitted the same way +0.0044 [-0.0033, +0.0119] under no reference and +0.0069 [+0.0014, +0.0130] board-like on the development folds, and on CASMI 2022 transfer's key row (never seen, no reference spectrum left, annotated answer) +0.0034 [-0.0153, +0.0202] board-like; on the PubChem-only answers of the same stratum -0.0090 [-0.0216, +0.0035]. Nothing is made a scorer or a set of weights.

**A side finding, not about the pooling.** Refitting b and c alone (the ranker's and GLACIER's weights) by the conditional log-likelihood of the answer among each molecule's 100 shortlisted candidates, every other weight held, halves them (b 24.8251 to 12.97, c 17.767 to 10.08) and gains on the development folds (+0.0214 [+0.0146, +0.0283] no reference, +0.0098 [+0.0048, +0.0154] board-like) and on the key row (+0.0366 [+0.0201, +0.0558]), but loses on the PubChem-only answers (-0.0491 [-0.0708, -0.0305]): lighter spectral terms leave more of the order to the class term of the prior, which favours annotated candidates. GNPS timsTOF stress's PubChem-only answers did not warn of it (-0.0013 [-0.0089, +0.0064] board-like). The shortlist was held: in a set of weights b also chooses the shortlist, so this refit is not a set as it stands.

## How it was measured

The default set (`ranker-glacier-fragments-analogues`) scores each candidate with b times the adduct-weighted mean over the molecule's spectra of the ranker's cosine, plus c times the mean over its comparable spectra of GLACIER's matched-peak cosine. The harness (`scripts/spectrum_pooling.py`) keeps every (candidate, spectrum) cosine of both models for each molecule's shortlisted candidates: the ranker's from the cosine caches (`build/evaluation_cosines/sim67/`), GLACIER's computed again per spectrum from the stores of simulations with `simulated.py`'s comparison (nothing simulated). It replaces the two pooled columns and re-orders the default set's library-off 100 (its `ranked.parquet`); the library conditions are assembled as `pipeline_readings.py` does. With the default pooling and b, c as shipped it gives every place of the reading in the branch `pubchem-only-share`: 0 places differ on the development folds, 0 on the stress set and 0 on the external check.

- **The shortlist is held**: the default's first 100 by the ranker's score. A pooling of the ranker's cosine would also change the shortlist; that is not read here.
- **b and c refitted**: by the conditional log-likelihood of the answer among the molecule's 100, every other weight held, cross-fitted (fitted on four folds, read on the fifth). A variant is compared with the default pooling refitted the same way, so that the comparison is of the pooling alone. **Held**: b and c as shipped, only for the variants that keep the cosines' scale (with the two modes, each mode's term at the full b or c, so a molecule with both modes counts its spectral evidence twice: not a fair control).
- **The molecules**: folds 0 to 4 of Enveda natural products (168) and TIMS Bench plant standards (17), and the molecules of Public natural products the ranker never saw (844). MRR@25 under no reference (every reference spectrum of the molecule hidden) and board-like (the query's own twins hidden); paired by molecule, 95 % bootstrap interval.
- **What standardisation can do.** Within one molecule a constant added to one spectrum's cosines moves every candidate alike, so a z-score across the candidates acts only through its division: it re-weights each spectrum by one over the spread of its cosines. For the same reason the softmax log-probability per spectrum, summed over spectra (a product of experts), orders the candidates exactly as the sum of the cosines, its temperature taken into b; it is read as the sum. The normal scores (by rank) and the z-score over the candidates of one formula are not of this kind.

## The development folds

Each row changes one thing (the combinations: two). θ: b, c (two of each with the two modes), fitted on every development fold. Within the formula: the term alone among the shortlisted candidates of the answer's formula, the answer's median place and the share first (the default: the ranker 6 and 18.2%, GLACIER 5 and 22.9%).

| variant | θ | refitted vs default refitted: no reference | board-like | held vs default: no reference | board-like | within the formula: ranker | GLACIER |
|---|---|---|---|---|---|---|---|
| a: ranker z over all candidates | 1.40, 10.32 | +0.0016 [-0.0026, +0.0057] | +0.0006 [-0.0027, +0.0037] | – | – | 6, 17.8% | 5, 22.9% |
| a: ranker z over same formula | 1.33, 10.91 | +0.0000 [-0.0056, +0.0055] | -0.0003 [-0.0044, +0.0036] | – | – | 6, 17.9% | 5, 22.9% |
| a: ranker z over the shortlist | 0.96, 10.64 | +0.0012 [-0.0038, +0.0058] | +0.0015 [-0.0019, +0.0047] | – | – | 6, 17.8% | 5, 22.9% |
| a: ranker normal scores (rank) | 1.45, 10.70 | -0.0034 [-0.0079, +0.0014] | +0.0007 [-0.0023, +0.0041] | – | – | 6, 16.6% | 5, 22.9% |
| a: ranker sum over spectra (= softmax log-probability, product of experts) | 6.55, 10.04 | -0.0045 [-0.0098, +0.0006] | -0.0023 [-0.0060, +0.0017] | – | – | 6, 18.2% | 5, 22.9% |
| a: ranker z over all candidates, summed | 0.73, 10.21 | -0.0053 [-0.0109, +0.0001] | -0.0031 [-0.0074, +0.0009] | – | – | 6, 17.8% | 5, 22.9% |
| a: GLACIER z over the shortlist | 13.68, 0.78 | -0.0070 [-0.0138, +0.0001] | -0.0011 [-0.0066, +0.0046] | – | – | 6, 18.2% | 6, 20.6% |
| a: GLACIER normal scores (rank) | 13.44, 0.98 | -0.0106 [-0.0181, -0.0031] | -0.0045 [-0.0103, +0.0014] | – | – | 6, 18.2% | 6, 21.6% |
| a: GLACIER z over same formula | 13.88, 0.81 | -0.0084 [-0.0157, -0.0008] | -0.0021 [-0.0077, +0.0035] | – | – | 6, 18.2% | 6, 20.4% |
| a: GLACIER sum over spectra | 12.77, 5.46 | -0.0018 [-0.0068, +0.0029] | +0.0016 [-0.0018, +0.0049] | – | – | 6, 18.2% | 5, 22.9% |
| a: both z (all; shortlist) | 1.49, 0.80 | -0.0101 [-0.0173, -0.0021] | -0.0040 [-0.0100, +0.0024] | – | – | 6, 17.8% | 6, 20.6% |
| b: ranker max | 11.55, 10.31 | -0.0039 [-0.0114, +0.0037] | -0.0017 [-0.0081, +0.0049] | -0.0098 [-0.0186, -0.0001] | -0.0032 [-0.0106, +0.0043] | 6, 17.8% | 5, 22.9% |
| b: ranker mean of best two | 12.71, 10.25 | -0.0031 [-0.0084, +0.0021] | -0.0012 [-0.0057, +0.0034] | -0.0038 [-0.0100, +0.0029] | +0.0002 [-0.0050, +0.0058] | 6, 18.3% | 5, 22.9% |
| b: ranker weight by peak count | 12.91, 10.05 | -0.0016 [-0.0043, +0.0009] | -0.0014 [-0.0035, +0.0005] | – | – | 6, 18.3% | 5, 22.9% |
| b: ranker weight by spread | 12.93, 10.05 | -0.0003 [-0.0027, +0.0019] | -0.0001 [-0.0022, +0.0019] | – | – | 6, 18.3% | 5, 22.9% |
| b: ranker weight by 1/spread | 12.94, 10.13 | -0.0017 [-0.0044, +0.0008] | -0.0010 [-0.0031, +0.0007] | – | – | 6, 17.8% | 5, 22.9% |
| b: GLACIER max | 13.08, 8.15 | -0.0045 [-0.0105, +0.0017] | -0.0001 [-0.0050, +0.0049] | -0.0074 [-0.0146, -0.0003] | -0.0040 [-0.0094, +0.0013] | 6, 18.2% | 5, 23.7% |
| b: GLACIER mean of best two | 12.92, 9.76 | -0.0001 [-0.0023, +0.0024] | -0.0002 [-0.0018, +0.0014] | +0.0005 [-0.0027, +0.0037] | +0.0008 [-0.0015, +0.0032] | 6, 18.2% | 5, 22.5% |
| b: GLACIER weight by peak count | 12.92, 10.27 | +0.0009 [-0.0010, +0.0031] | +0.0006 [-0.0003, +0.0019] | – | – | 6, 18.2% | 5, 23.5% |
| b: both max | 11.56, 8.27 | -0.0126 [-0.0210, -0.0036] | -0.0071 [-0.0143, +0.0007] | -0.0185 [-0.0285, -0.0074] | -0.0096 [-0.0179, -0.0013] | 6, 17.8% | 5, 23.7% |
| c: ranker modes as two terms | 9.42, 7.58, 10.08 | -0.0015 [-0.0071, +0.0039] | -0.0009 [-0.0056, +0.0037] | -0.0137 [-0.0201, -0.0070] | -0.0089 [-0.0143, -0.0036] | 6, 18.1% | 5, 22.9% |
| c: GLACIER modes as two terms | 12.88, 9.71, 3.82 | +0.0010 [-0.0045, +0.0065] | +0.0024 [-0.0014, +0.0063] | -0.0072 [-0.0137, -0.0010] | -0.0032 [-0.0077, +0.0009] | 6, 18.2% | 5, 23.2% |
| c: both modes as two terms | 8.49, 8.56, 9.86, 3.90 | -0.0013 [-0.0085, +0.0057] | +0.0007 [-0.0048, +0.0061] | -0.0164 [-0.0228, -0.0102] | -0.0084 [-0.0134, -0.0034] | 6, 18.1% | 5, 23.2% |
| d: adduct weights equal | 13.13, 10.30 | -0.0005 [-0.0048, +0.0038] | +0.0007 [-0.0032, +0.0046] | -0.0003 [-0.0052, +0.0050] | +0.0002 [-0.0046, +0.0050] | 6, 17.4% | 5, 22.9% |
| d: [M+Na]+ weight 0.5 | 13.09, 10.16 | -0.0009 [-0.0038, +0.0018] | -0.0010 [-0.0039, +0.0016] | +0.0012 [-0.0013, +0.0039] | +0.0013 [-0.0011, +0.0039] | 6, 18.4% | 5, 22.9% |
| d: [M+Na]+ weight 1 | 13.00, 10.31 | -0.0029 [-0.0071, +0.0011] | -0.0013 [-0.0052, +0.0021] | -0.0003 [-0.0044, +0.0038] | +0.0004 [-0.0035, +0.0043] | 6, 17.9% | 5, 22.9% |
| d: [M+Na]+ weight 0 | 12.66, 10.06 | +0.0001 [-0.0029, +0.0030] | -0.0001 [-0.0024, +0.0024] | -0.0002 [-0.0022, +0.0019] | -0.0014 [-0.0030, -0.0001] | 6, 18.0% | 5, 22.9% |
| e: GLACIER raw intensities | 14.23, 5.78 | -0.0073 [-0.0149, +0.0007] | -0.0021 [-0.0076, +0.0037] | -0.0129 [-0.0221, -0.0039] | -0.0062 [-0.0128, +0.0006] | 6, 18.2% | 7, 16.2% |
| e: GLACIER m/z-weighted | 13.23, 9.87 | +0.0018 [-0.0052, +0.0087] | +0.0032 [-0.0027, +0.0092] | +0.0043 [-0.0030, +0.0114] | +0.0012 [-0.0046, +0.0069] | 6, 18.2% | 5, 23.4% |
| e: GLACIER entropy similarity | 12.88, 11.72 | +0.0025 [-0.0027, +0.0079] | +0.0017 [-0.0020, +0.0058] | +0.0019 [-0.0035, +0.0073] | -0.0013 [-0.0051, +0.0024] | 6, 18.2% | 5, 24.5% |
| e: GLACIER tolerance 0.005 Da | 13.04, 10.10 | +0.0003 [-0.0023, +0.0029] | +0.0006 [-0.0015, +0.0025] | -0.0011 [-0.0040, +0.0017] | -0.0005 [-0.0026, +0.0017] | 6, 18.2% | 5, 22.9% |
| e: GLACIER tolerance 0.02 Da | 13.04, 9.85 | -0.0023 [-0.0047, -0.0001] | -0.0017 [-0.0041, +0.0002] | -0.0025 [-0.0055, +0.0005] | -0.0015 [-0.0039, +0.0008] | 6, 18.2% | 5, 22.7% |
| combo: {"g_cos": "m/z-weighted", "g_modes": true} (chosen) | 12.99, 10.04, 3.57 | +0.0044 [-0.0033, +0.0119] | +0.0069 [+0.0014, +0.0130] | -0.0008 [-0.0101, +0.0078] | -0.0004 [-0.0068, +0.0057] | 6, 18.2% | 5, 23.6% |
| combo: {"g_cos": "entropy similarity", "g_modes": true} | 12.80, 10.68, 4.83 | +0.0012 [-0.0062, +0.0086] | +0.0012 [-0.0041, +0.0066] | -0.0011 [-0.0090, +0.0066] | -0.0030 [-0.0079, +0.0016] | 6, 18.2% | 5, 25.1% |
| combo: {"g_cos": "m/z-weighted", "r_t": "z_all"} | 1.43, 10.03 | +0.0037 [-0.0037, +0.0108] | +0.0047 [-0.0010, +0.0107] | – | – | 6, 17.8% | 5, 23.4% |
| combo: {"g_cos": "entropy similarity", "g_info": "peaks"} | 12.86, 11.79 | +0.0017 [-0.0041, +0.0070] | +0.0020 [-0.0020, +0.0062] | – | – | 6, 18.2% | 5, 24.9% |

**The chosen variant**: combo: {"g_cos": "m/z-weighted", "g_modes": true}, refitted (θ 12.992, 10.042, 3.574). Why: the largest pooled gain over the default pooling refitted the same way, under no reference (+0.0044 [-0.0033, +0.0119]) and board-like (+0.0069 [+0.0014, +0.0130]), among the 32 single changes and 4 combinations; within the noise under no reference, and chosen after a search, so it is read as the best candidate, not as a found gain.

| the chosen variant against the default refitted | n | no reference | board-like |
|---|---:|---|---|
| Enveda natural products | 168 | -0.0095 [-0.0255, +0.0060] | +0.0022 [+0.0001, +0.0052] |
| TIMS Bench plant standards | 17 | +0.0294 [-0.0196, +0.0980] | +0.0294 [+0.0000, +0.0882] |
| Public natural products, never seen | 844 | +0.0066 [-0.0022, +0.0152] | +0.0074 [+0.0005, +0.0146] |
| the three, pooled | 1029 | +0.0044 [-0.0033, +0.0119] | +0.0069 [+0.0014, +0.0130] |

## The guard: GNPS timsTOF stress, never seen, folds 0 to 4 (read, never fitted on)

| comparison | answers | n | no reference | board-like |
|---|---|---:|---|---|
| chosen vs default | every | 2341 | +0.0116 [+0.0074, +0.0158] | +0.0035 [+0.0011, +0.0063] |
| chosen vs default | annotated | 1841 | +0.0120 [+0.0079, +0.0162] | +0.0048 [+0.0026, +0.0072] |
| chosen vs default | pubchem-only | 500 | +0.0102 [-0.0034, +0.0239] | -0.0012 [-0.0100, +0.0075] |
| control (default pooling, b and c refitted) vs default | every | 2341 | +0.0058 [+0.0024, +0.0093] | +0.0019 [-0.0002, +0.0042] |
| control (default pooling, b and c refitted) vs default | annotated | 1841 | +0.0071 [+0.0039, +0.0104] | +0.0028 [+0.0011, +0.0047] |
| control (default pooling, b and c refitted) vs default | pubchem-only | 500 | +0.0011 [-0.0098, +0.0121] | -0.0013 [-0.0089, +0.0064] |
| chosen vs control: the pooling's own effect | every | 2341 | +0.0058 [+0.0028, +0.0089] | +0.0016 [-0.0002, +0.0034] |
| chosen vs control: the pooling's own effect | annotated | 1841 | +0.0049 [+0.0021, +0.0078] | +0.0020 [+0.0004, +0.0038] |
| chosen vs control: the pooling's own effect | pubchem-only | 500 | +0.0092 [-0.0008, +0.0198] | +0.0001 [-0.0050, +0.0054] |

## The external check (read once)

Read once, with the chosen variant and, declared before the reading, the control beside it (the default pooling with b and c refitted the same way), so that the pooling's own effect is read apart from the refit's. Board-like (twins hidden), paired by molecule:

| CASMI 2022 transfer | n | chosen vs default | control (default pooling, b and c refitted) vs default | chosen vs control: the pooling's own effect |
|---|---:|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | +0.0399 [+0.0159, +0.0637] | +0.0366 [+0.0201, +0.0558] | +0.0034 [-0.0153, +0.0202] |
| PubChem-only answers of the same stratum | 201 | -0.0581 [-0.0820, -0.0365] | -0.0491 [-0.0708, -0.0305] | -0.0090 [-0.0216, +0.0035] |
| the whole stratum (never seen, no reference spectrum left) | 373 | -0.0129 [-0.0300, +0.0043] | -0.0096 [-0.0244, +0.0038] | -0.0033 [-0.0136, +0.0075] |
| whole dataset | 468 | -0.0099 [-0.0241, +0.0032] | -0.0074 [-0.0191, +0.0038] | -0.0026 [-0.0113, +0.0058] |
| CASMI 2017, whole dataset | 164 | +0.0098 [-0.0021, +0.0227] | +0.0106 [-0.0020, +0.0257] | -0.0009 [-0.0119, +0.0097] |

The forecast (the board has moved by 0.26 to 0.57 of the key row's gain): the pooling's own effect moves the board by +0.001 to +0.002; the chosen variant with its refit, 0.419 to 0.432 against 0.409, all of it from the refit (the control alone: 0.418 to 0.430), inside the board's noise of 0.03, and the PubChem-only answers, which the key row leaves out, lose.

## Cost

Nothing ships. GLACIER's cosine weighted by m/z and split by mode would cost what the current one does (the same simulations and the same matching; not measured on Kaggle).

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py prepare --datasets enveda_natural_products timsbench_plant_standards public_natural_products casmi2022_transfer casmi2017 gnps_timstof_stress --processes 4
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py development
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py combos --combo '{"g_cos": "m/z-weighted", "g_modes": true}' '{"g_cos": "entropy similarity", "g_modes": true}' '{"g_cos": "m/z-weighted", "r_t": "z_all"}' '{"g_cos": "entropy similarity", "g_info": "peaks"}'
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py choose --variant 'combo: {"g_cos": "m/z-weighted", "g_modes": true}' --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py guard
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py external
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py page

The runs read: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share` (view `up_to_3_spectra`): the default set's library-off runs and formula-only's library runs. The per-spectrum cosines are kept in this checkout's `build/isomer_rank/spectrum_pooling/`. The record: [spectrum_pooling.json](spectrum_pooling.json).
