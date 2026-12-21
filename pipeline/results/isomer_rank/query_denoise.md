# Cleaner query spectra for the spectral terms: read, not adopted (17 November 2026)

**The result.** No stricter cleaning of the query spectra helps the spectral terms of the default set (`ranker-glacier-fragments-analogues`) beyond the noise. Of about 60 variants (13 filters, each on one term and on all four), one gains on Enveda natural products with an interval above 0: GLACIER's cosine read without isotope peaks (no reference +0.0089 [+0.0009, +0.0188]; board-like +0.0050 [0.0000, +0.0129]), in the same direction on Public natural products never seen (+0.0023 [-0.0007, +0.0054]). Read once on the external check, it does not carry: on CASMI 2022 transfer's key row (never seen, no reference spectrum left, annotated answer; 172 molecules) board-like MRR@25 moves by +0.0051 [-0.0000, +0.0127], the PubChem-only answers of the same stratum (201) lose 0.0072 [-0.0169, -0.0003], the whole dataset moves by -0.0011 [-0.0057, +0.0029] and CASMI 2017 by -0.0032 [-0.0102, +0.0020]. The board forecast is 0.410 to 0.412 against 0.409, inside the board's noise of 0.03. Nothing is proposed.

Three readings stand behind that. (1) Most filters hurt the ranker's cosine: the contrastive model was trained on spectra cleaned as they are now, and fewer or reweighted peaks move its input away from what it learnt (the 20 strongest peaks: Enveda -0.015; square-rooted intensities: -0.019). (2) GLACIER's, the fragment and the analogue terms already read only the strongest peaks with square-rooted weights (the 60 strongest at 0.5 % of the base peak or more, the 40 strongest at 1 % or more, the analogue prefilter's 60 strongest), so most filters change little of what they read. (3) Inside the answer's formula, no filter makes any term alone better at placing the answer first among its formula's shortlisted isomers by more than noise; removing isotope peaks makes GLACIER's term alone slightly worse there (Enveda: placed first 27.7 % before, 25.3 % after), so its small gain in the full score is not a better reading of isomers.

With the five spectral weights (b, c, f, l, an) refitted under each filter as a control, no filter gains either; the best, every term without isotope peaks, reads -0.0023 pooled. The harness is exact: with no filter it gives every place of the default set's reading (0 places differ over the 1,029 development molecules, the 2,341 molecules of the guard and the 632 of the external check), and the stage itself, run with the filter as a constant of a set of weights, gives the harness's places on Enveda natural products (0 of 168 differ).

## The query spectra

Per query spectrum after the current cleaning (clean/peaks.py; the placeholder test file cleaned here the same way), medians over spectra. "Explained" is the share of peaks (and of intensity) within the formula scorer's tolerance of an ion of a sub-formula of the answer's formula (pipeline/formula_rank/score.py: its ion space, carriers and tolerance of 5 mDa or 10 ppm), over every peak. An isotope peak lies 1.00336 Da above a more intense one (within 0.01 Da or 20 ppm).

| spectra of | molecules | spectra | peaks (median, 90th centile, max) | intensity in the top 10 / 30 / 60 peaks | peaks below 1 % / 5 % of the base peak | isotope peaks | peaks explained | intensity explained |
|---|---:|---:|---|---|---|---:|---:|---:|
| Enveda natural products | 171 | 432 | 70.5, 292.8, 300 | 79% / 95% / 100% | 61% / 85% | 23% | 85% | 97% |
| Public natural products, never seen | 867 | 2208 | 53, 300, 300 | 78% / 95% / 100% | 38% / 79% | 9% | 71% | 93% |
| CASMI 2022 transfer | 468 | 1384 | 26, 85.7, 286 | 89% / 100% / 100% | 0% / 67% | 0% | 67% | 96% |
| placeholder test file (data/competition/test.parquet) | 400 | 1213 | 52, 162, 300 | 90% / 98% / 100% | 66% / 86% | 30% | no answer | no answer |

The placeholder test file has a median of 230 raw peaks; the cleaning leaves 52. After the cleaning the query spectra are dominated by a few peaks: the 10 strongest hold 79 % to 90 % of the intensity, and most peaks are below 1 % of the base peak (61 % on Enveda natural products, 66 % on the placeholder test file). The timsTOF spectra hold many isotope peaks (median 23 % of the peaks on Enveda natural products and 30 % on the placeholder test file, against 9 % on Public natural products and none on CASMI 2022 transfer's Orbitrap spectra). The answer's sub-formulas explain most of the intensity (93 % to 97 %) but not all peaks (67 % to 85 %). The union over a molecule's handed-on formulas (up to 100) explains nearly every peak, so `expl` keeps nearly everything.

## Each term alone inside the answer's formula

The answer's place among the shortlisted candidates of its formula by the term's value alone (ties shared), over the development molecules whose answer is shortlisted with at least one rival of its formula: the median place and the share placed first.

**Enveda natural products** (molecules: 166)

| filter | the ranker's cosine | GLACIER's cosine | the fragment and loss terms | the analogue term |
|---|---|---|---|---|
| none | 4, 22.3% | 3, 27.7% | 19, 1.8% | 2.5, 31.3% |
| top20 | 4, 22.3% | 3, 26.5% | 19.25, 1.2% | 2.5, 30.7% |
| top40 | 4, 22.3% | 3, 28.3% | 18.75, 1.8% | 3, 30.1% |
| top60 | 4, 24.7% | 3, 27.7% | 19, 1.8% | 2.75, 30.7% |
| top100 | 4, 22.3% | 3, 27.7% | 19, 1.8% | 2.5, 31.3% |
| floor0.005 | 3.75, 23.5% | 3, 27.7% | 19, 1.8% | 2, 31.9% |
| floor0.01 | 4, 24.1% | 3.5, 28.3% | 19, 1.8% | 2.5, 30.7% |
| floor0.02 | 4, 24.1% | 3, 25.9% | 20.25, 0.6% | 2.25, 30.7% |
| floor0.05 | 4.5, 20.5% | 3.5, 27.1% | 19.75, 0.6% | 3, 28.9% |
| iso | 5, 22.3% | 3.5, 25.3% | 19.5, 1.2% | 2.5, 27.7% |
| expl | 4, 21.1% | 3, 28.3% | 18.75, 1.8% | 2.5, 30.7% |
| expl_pf | 4, 20.5% | 3, 28.3% | 19, 1.2% | 2.5, 30.7% |
| sqrt | 6.5, 13.9% | 3, 27.7% | 19, 1.8% | 2.5, 28.3% |
| merged | 4, 21.1% | 3, 28.9% | 18.25, 1.8% | 2.5, 31.3% |

**TIMS Bench plant standards** (molecules: 17)

| filter | the ranker's cosine | GLACIER's cosine | the fragment and loss terms | the analogue term |
|---|---|---|---|---|
| none | 5, 17.6% | 4, 11.8% | 35, 0.0% | 3, 29.4% |
| top20 | 6, 23.5% | 4, 11.8% | 31.5, 0.0% | 4, 29.4% |
| top40 | 5, 23.5% | 5, 11.8% | 34, 0.0% | 3, 29.4% |
| top60 | 5, 17.6% | 4, 11.8% | 35, 0.0% | 3, 29.4% |
| top100 | 5, 17.6% | 4, 11.8% | 35, 0.0% | 3, 29.4% |
| floor0.005 | 6, 17.6% | 4, 11.8% | 35, 0.0% | 3, 29.4% |
| floor0.01 | 6, 23.5% | 4, 11.8% | 35, 0.0% | 3, 29.4% |
| floor0.02 | 5, 11.8% | 5, 11.8% | 44, 0.0% | 3, 29.4% |
| floor0.05 | 5, 11.8% | 5, 5.9% | 44, 0.0% | 3.5, 29.4% |
| iso | 5, 23.5% | 4, 17.6% | 39, 0.0% | 3, 29.4% |
| expl | 5, 5.9% | 3, 11.8% | 35, 0.0% | 3, 29.4% |
| expl_pf | 5, 17.6% | 4, 5.9% | 35, 0.0% | 3, 29.4% |
| sqrt | 3, 17.6% | 4, 11.8% | 35, 0.0% | 3, 23.5% |
| merged | 5, 17.6% | 4, 5.9% | 35.5, 0.0% | 3, 29.4% |

**Public natural products, never seen** (molecules: 792)

| filter | the ranker's cosine | GLACIER's cosine | the fragment and loss terms | the analogue term |
|---|---|---|---|---|
| none | 6, 15.5% | 6, 21.1% | 18, 5.9% | 3, 27.7% |
| top20 | - | 6, 20.1% | 18.5, 5.9% | 3, 27.2% |
| top40 | - | 6, 20.8% | 17.75, 5.9% | 3, 27.4% |
| top60 | - | 6, 21.2% | 18, 5.9% | 3, 27.8% |
| top100 | - | 6, 21.1% | 18, 5.9% | 3, 28.2% |
| floor0.005 | - | 6, 21.1% | 18, 5.9% | 3, 28.2% |
| floor0.01 | - | 6, 20.7% | 18, 5.9% | 3, 27.0% |
| floor0.02 | - | 6, 19.4% | 18, 5.3% | 3.5, 26.9% |
| floor0.05 | - | 7, 18.6% | 19, 4.8% | 4.25, 22.4% |
| iso | - | 6, 20.8% | 17.5, 5.9% | 3, 27.3% |
| expl | - | 6, 20.8% | 17.75, 5.9% | 3, 28.9% |
| expl_pf | - | 5, 20.1% | 17.5, 5.8% | 3, 28.9% |
| sqrt | - | 6, 21.1% | 18, 5.9% | 3.5, 26.9% |
| merged | - | 6, 21.3% | 18, 5.8% | 3, 27.8% |

## The full score, weights held (development folds 0 to 4)

MRR@25 paired by molecule against the default set, with a 95 % bootstrap interval; "no reference": every reference spectrum of the molecule hidden; board-like: the twins hidden. Each line applies one filter to one term (or to all four).

| filter, term | Enveda, no reference | Enveda, board-like | TIMS Bench, no reference | Public NP never seen, no reference | pooled, no reference | pooled, board-like |
|---|---|---|---|---|---|---|
| top20 on cosine | -0.0153 [-0.0404, +0.0066] | -0.0039 [-0.0205, +0.0099] | -0.0441 [-0.1078, +0.0098] | +0.0000 [+0.0000, +0.0000] | -0.0032 [-0.0072, +0.0005] | -0.0008 [-0.0034, +0.0014] |
| top20 on glacier | +0.0037 [-0.0052, +0.0145] | +0.0028 [-0.0052, +0.0128] | +0.0049 [-0.0147, +0.0294] | +0.0038 [-0.0004, +0.0082] | +0.0038 [-0.0002, +0.0078] | +0.0023 [-0.0007, +0.0055] |
| top20 on frag | -0.0010 [-0.0031, +0.0000] | -0.0000 [-0.0001, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0009 [-0.0017, +0.0035] | +0.0005 [-0.0015, +0.0027] | +0.0001 [-0.0017, +0.0019] |
| top20 on ana | -0.0067 [-0.0175, +0.0014] | -0.0047 [-0.0133, +0.0002] | +0.0098 [+0.0000, +0.0294] | -0.0020 [-0.0059, +0.0020] | -0.0026 [-0.0064, +0.0012] | -0.0014 [-0.0045, +0.0013] |
| top20 on all | -0.0198 [-0.0438, +0.0022] | -0.0045 [-0.0208, +0.0088] | -0.0441 [-0.1078, +0.0098] | +0.0016 [-0.0035, +0.0072] | -0.0026 [-0.0088, +0.0031] | -0.0002 [-0.0044, +0.0038] |
| top40 on cosine | -0.0060 [-0.0252, +0.0123] | +0.0003 [-0.0130, +0.0126] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0010 [-0.0041, +0.0019] | +0.0001 [-0.0020, +0.0021] |
| top40 on glacier | +0.0019 [-0.0022, +0.0088] | +0.0019 [-0.0021, +0.0089] | +0.0000 [+0.0000, +0.0000] | +0.0006 [-0.0032, +0.0043] | +0.0008 [-0.0022, +0.0039] | -0.0002 [-0.0030, +0.0026] |
| top40 on frag | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| top40 on ana | -0.0008 [-0.0094, +0.0080] | +0.0026 [-0.0013, +0.0091] | +0.0000 [+0.0000, +0.0000] | -0.0008 [-0.0041, +0.0023] | -0.0008 [-0.0037, +0.0022] | +0.0001 [-0.0023, +0.0025] |
| top40 on all | -0.0071 [-0.0267, +0.0115] | -0.0038 [-0.0193, +0.0097] | -0.0049 [-0.0147, +0.0000] | +0.0007 [-0.0027, +0.0041] | -0.0006 [-0.0048, +0.0035] | -0.0010 [-0.0043, +0.0022] |
| top60 on cosine | -0.0045 [-0.0216, +0.0111] | +0.0084 [+0.0001, +0.0194] | +0.0098 [+0.0000, +0.0294] | +0.0000 [+0.0000, +0.0000] | -0.0006 [-0.0033, +0.0020] | +0.0014 [+0.0000, +0.0033] |
| top60 on glacier | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0002 [-0.0001, +0.0007] | +0.0001 [-0.0001, +0.0005] | +0.0001 [-0.0001, +0.0005] |
| top60 on frag | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| top60 on ana | -0.0038 [-0.0104, +0.0001] | -0.0004 [-0.0015, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0006 [-0.0015, +0.0028] | -0.0002 [-0.0023, +0.0018] | +0.0000 [-0.0014, +0.0015] |
| top60 on all | -0.0040 [-0.0199, +0.0106] | +0.0059 [-0.0049, +0.0170] | +0.0098 [+0.0000, +0.0294] | +0.0006 [-0.0014, +0.0029] | +0.0000 [-0.0031, +0.0031] | +0.0011 [-0.0011, +0.0034] |
| top100 on cosine | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| top100 on glacier | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| top100 on frag | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| top100 on ana | -0.0013 [-0.0087, +0.0040] | +0.0016 [-0.0009, +0.0050] | +0.0000 [+0.0000, +0.0000] | +0.0014 [-0.0000, +0.0032] | +0.0009 [-0.0008, +0.0028] | +0.0007 [-0.0001, +0.0020] |
| top100 on all | -0.0013 [-0.0087, +0.0040] | +0.0016 [-0.0009, +0.0050] | +0.0000 [+0.0000, +0.0000] | +0.0014 [-0.0000, +0.0032] | +0.0009 [-0.0008, +0.0028] | +0.0007 [-0.0001, +0.0020] |
| floor0.005 on cosine | +0.0015 [-0.0086, +0.0128] | +0.0054 [-0.0008, +0.0146] | -0.0294 [-0.0882, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0023, +0.0018] | +0.0009 [-0.0001, +0.0024] |
| floor0.005 on glacier | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| floor0.005 on frag | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| floor0.005 on ana | -0.0002 [-0.0025, +0.0018] | -0.0004 [-0.0016, +0.0004] | +0.0098 [+0.0000, +0.0294] | +0.0002 [-0.0023, +0.0028] | +0.0003 [-0.0018, +0.0023] | -0.0002 [-0.0007, +0.0003] |
| floor0.005 on all | +0.0015 [-0.0088, +0.0128] | +0.0055 [-0.0008, +0.0146] | -0.0294 [-0.0882, +0.0000] | +0.0002 [-0.0023, +0.0028] | -0.0001 [-0.0031, +0.0027] | +0.0008 [-0.0004, +0.0024] |
| floor0.01 on cosine | -0.0043 [-0.0186, +0.0103] | +0.0021 [-0.0084, +0.0129] | -0.0294 [-0.0882, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0012 [-0.0037, +0.0012] | +0.0003 [-0.0012, +0.0022] |
| floor0.01 on glacier | +0.0029 [-0.0011, +0.0099] | +0.0025 [-0.0015, +0.0089] | +0.0098 [+0.0000, +0.0294] | +0.0007 [-0.0018, +0.0033] | +0.0012 [-0.0010, +0.0035] | -0.0002 [-0.0021, +0.0014] |
| floor0.01 on frag | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| floor0.01 on ana | -0.0032 [-0.0104, +0.0013] | +0.0000 [-0.0001, +0.0001] | +0.0098 [+0.0000, +0.0294] | +0.0012 [-0.0014, +0.0038] | +0.0006 [-0.0019, +0.0029] | +0.0003 [-0.0006, +0.0012] |
| floor0.01 on all | -0.0043 [-0.0205, +0.0118] | +0.0050 [-0.0066, +0.0171] | -0.0302 [-0.0899, +0.0000] | +0.0014 [-0.0022, +0.0049] | -0.0001 [-0.0042, +0.0036] | +0.0008 [-0.0018, +0.0034] |
| floor0.02 on cosine | -0.0114 [-0.0291, +0.0054] | +0.0021 [-0.0080, +0.0131] | -0.0392 [-0.1275, +0.0196] | +0.0000 [+0.0000, +0.0000] | -0.0025 [-0.0056, +0.0003] | +0.0002 [-0.0015, +0.0020] |
| floor0.02 on glacier | +0.0036 [-0.0028, +0.0119] | +0.0035 [-0.0010, +0.0109] | -0.0343 [-0.1029, +0.0196] | +0.0021 [-0.0013, +0.0061] | +0.0018 [-0.0015, +0.0053] | +0.0017 [-0.0005, +0.0042] |
| floor0.02 on frag | +0.0002 [-0.0028, +0.0030] | +0.0012 [+0.0000, +0.0033] | +0.0000 [+0.0000, +0.0000] | +0.0005 [-0.0015, +0.0027] | +0.0004 [-0.0012, +0.0023] | +0.0005 [-0.0011, +0.0024] |
| floor0.02 on ana | -0.0046 [-0.0162, +0.0059] | -0.0015 [-0.0123, +0.0081] | +0.0098 [+0.0000, +0.0294] | +0.0018 [-0.0018, +0.0057] | +0.0009 [-0.0030, +0.0044] | +0.0004 [-0.0022, +0.0029] |
| floor0.02 on all | -0.0103 [-0.0272, +0.0062] | +0.0018 [-0.0084, +0.0128] | -0.0659 [-0.1534, -0.0098] | -0.0024 [-0.0080, +0.0031] | -0.0047 [-0.0099, +0.0005] | -0.0001 [-0.0035, +0.0036] |
| floor0.05 on cosine | -0.0105 [-0.0330, +0.0134] | +0.0017 [-0.0100, +0.0150] | -0.0441 [-0.1176, +0.0098] | +0.0000 [+0.0000, +0.0000] | -0.0025 [-0.0065, +0.0015] | +0.0001 [-0.0018, +0.0022] |
| floor0.05 on glacier | +0.0031 [-0.0074, +0.0141] | +0.0024 [-0.0074, +0.0132] | -0.0098 [-0.1176, +0.1081] | -0.0017 [-0.0075, +0.0046] | -0.0010 [-0.0067, +0.0048] | -0.0000 [-0.0037, +0.0036] |
| floor0.05 on frag | +0.0013 [-0.0001, +0.0036] | +0.0013 [-0.0000, +0.0036] | -0.0049 [-0.0147, +0.0000] | +0.0012 [-0.0021, +0.0049] | +0.0011 [-0.0017, +0.0042] | +0.0003 [-0.0021, +0.0027] |
| floor0.05 on ana | +0.0000 [-0.0102, +0.0111] | +0.0020 [-0.0019, +0.0089] | +0.0098 [+0.0000, +0.0294] | -0.0061 [-0.0122, -0.0002] | -0.0048 [-0.0101, +0.0002] | -0.0006 [-0.0043, +0.0029] |
| floor0.05 on all | -0.0267 [-0.0525, +0.0003] | -0.0057 [-0.0186, +0.0056] | -0.0784 [-0.1765, +0.0000] | -0.0120 [-0.0211, -0.0029] | -0.0155 [-0.0242, -0.0066] | -0.0056 [-0.0119, +0.0002] |
| iso on cosine | +0.0013 [-0.0118, +0.0150] | +0.0025 [-0.0069, +0.0119] | +0.0294 [-0.0294, +0.1176] | +0.0000 [+0.0000, +0.0000] | +0.0007 [-0.0017, +0.0032] | +0.0004 [-0.0010, +0.0019] |
| iso on glacier | +0.0089 [+0.0009, +0.0188] | +0.0050 [+0.0000, +0.0129] | +0.0098 [+0.0000, +0.0294] | +0.0023 [-0.0007, +0.0054] | +0.0035 [+0.0006, +0.0067] | +0.0015 [-0.0005, +0.0037] |
| iso on frag | +0.0012 [-0.0000, +0.0034] | +0.0010 [-0.0001, +0.0030] | +0.0000 [+0.0000, +0.0000] | +0.0006 [-0.0004, +0.0020] | +0.0007 [-0.0002, +0.0019] | +0.0000 [-0.0003, +0.0004] |
| iso on ana | -0.0042 [-0.0141, +0.0037] | +0.0011 [-0.0020, +0.0042] | +0.0098 [+0.0000, +0.0294] | -0.0001 [-0.0028, +0.0027] | -0.0006 [-0.0037, +0.0022] | +0.0002 [-0.0019, +0.0026] |
| iso on all | -0.0051 [-0.0188, +0.0085] | -0.0017 [-0.0119, +0.0052] | +0.0245 [-0.0294, +0.1176] | +0.0021 [-0.0017, +0.0064] | +0.0013 [-0.0031, +0.0055] | -0.0002 [-0.0033, +0.0029] |
| expl on cosine | -0.0025 [-0.0138, +0.0083] | +0.0010 [-0.0086, +0.0108] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0004 [-0.0023, +0.0012] | +0.0002 [-0.0013, +0.0016] |
| expl on glacier | +0.0001 [+0.0000, +0.0004] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0012 [-0.0013, +0.0039] | +0.0010 [-0.0012, +0.0032] | +0.0006 [-0.0016, +0.0029] |
| expl on frag | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0002 [-0.0007, +0.0011] | +0.0001 [-0.0006, +0.0009] | +0.0003 [-0.0003, +0.0009] |
| expl on ana | -0.0001 [-0.0008, +0.0004] | -0.0002 [-0.0009, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0012 [-0.0018, +0.0046] | +0.0010 [-0.0015, +0.0036] | +0.0011 [-0.0014, +0.0036] |
| expl on all | -0.0039 [-0.0141, +0.0044] | -0.0007 [-0.0089, +0.0056] | +0.0000 [+0.0000, +0.0000] | +0.0003 [-0.0035, +0.0043] | -0.0004 [-0.0040, +0.0029] | -0.0002 [-0.0034, +0.0028] |
| expl_pf on cosine | -0.0079 [-0.0202, +0.0019] | -0.0053 [-0.0153, +0.0026] | -0.0098 [-0.0294, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0015 [-0.0035, +0.0001] | -0.0010 [-0.0026, +0.0002] |
| expl_pf on glacier | -0.0040 [-0.0109, +0.0000] | +0.0000 [-0.0000, +0.0001] | -0.0294 [-0.0882, +0.0000] | -0.0032 [-0.0073, +0.0008] | -0.0038 [-0.0077, -0.0004] | -0.0015 [-0.0044, +0.0011] |
| expl_pf on frag | +0.0010 [+0.0000, +0.0030] | +0.0010 [+0.0000, +0.0030] | -0.0392 [-0.1176, +0.0000] | -0.0002 [-0.0031, +0.0026] | -0.0006 [-0.0034, +0.0020] | +0.0001 [-0.0018, +0.0020] |
| expl_pf on ana | -0.0001 [-0.0008, +0.0004] | -0.0002 [-0.0009, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0012 [-0.0018, +0.0046] | +0.0010 [-0.0015, +0.0036] | +0.0011 [-0.0014, +0.0036] |
| expl_pf on all | -0.0100 [-0.0243, +0.0023] | -0.0033 [-0.0137, +0.0049] | -0.0667 [-0.1706, +0.0000] | -0.0038 [-0.0087, +0.0012] | -0.0058 [-0.0106, -0.0012] | -0.0019 [-0.0055, +0.0015] |
| sqrt on cosine | -0.0193 [-0.0417, +0.0031] | -0.0061 [-0.0214, +0.0092] | +0.0294 [-0.0588, +0.1373] | +0.0000 [+0.0000, +0.0000] | -0.0027 [-0.0067, +0.0011] | -0.0010 [-0.0036, +0.0015] |
| sqrt on ana | +0.0028 [-0.0068, +0.0132] | +0.0032 [-0.0000, +0.0094] | +0.0196 [+0.0000, +0.0490] | -0.0029 [-0.0073, +0.0018] | -0.0016 [-0.0058, +0.0024] | -0.0009 [-0.0043, +0.0022] |
| sqrt on all | -0.0200 [-0.0427, +0.0023] | +0.0001 [-0.0125, +0.0142] | +0.0882 [+0.0000, +0.2059] | -0.0029 [-0.0073, +0.0018] | -0.0042 [-0.0099, +0.0011] | -0.0014 [-0.0054, +0.0023] |
| merged on cosine | +0.0046 [-0.0020, +0.0139] | +0.0051 [-0.0013, +0.0144] | +0.0098 [+0.0000, +0.0294] | +0.0000 [+0.0000, +0.0000] | +0.0009 [-0.0002, +0.0025] | +0.0008 [-0.0002, +0.0024] |
| merged on glacier | +0.0010 [-0.0003, +0.0031] | +0.0009 [-0.0004, +0.0030] | +0.0000 [+0.0000, +0.0000] | +0.0005 [-0.0009, +0.0021] | +0.0006 [-0.0006, +0.0020] | +0.0009 [-0.0000, +0.0022] |
| merged on frag | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0003 [-0.0000, +0.0009] | +0.0003 [-0.0000, +0.0008] | +0.0002 [-0.0001, +0.0007] |
| merged on ana | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0006 [+0.0000, +0.0018] | +0.0005 [+0.0000, +0.0015] | +0.0005 [+0.0000, +0.0015] |
| merged on all | +0.0036 [-0.0011, +0.0111] | +0.0036 [-0.0006, +0.0112] | +0.0098 [+0.0000, +0.0294] | +0.0001 [-0.0018, +0.0020] | +0.0008 [-0.0009, +0.0027] | +0.0014 [+0.0001, +0.0030] |

## The control: b, c, f, l and an refitted under each filter

The five weights fitted by the conditional log-likelihood of the answer within its formula's shortlisted candidates (fit.py's evidence fit, here over every class of the formula and with b too), on the development molecules, once without a filter and once with each filter on all four terms; each reading against the refit without a filter. The refit without a filter against the default set: no reference +0.0135 [+0.0042, +0.0234], board-like +0.0015 [-0.0062, +0.0093].

| filter | b | c | f | l | an | Enveda, no reference | pooled, no reference | pooled, board-like |
|---|---:|---:|---:|---:|---:|---|---|---|
| none | 12.01 | 10.27 | 1.37 | 0.16 | 3.09 | (the reference) | |  |
| top20 | 12.30 | 10.12 | 1.29 | 0.17 | 3.05 | -0.0172 [-0.0378, +0.0010] | -0.0015 [-0.0081, +0.0052] | -0.0004 [-0.0062, +0.0053] |
| top40 | 12.23 | 10.26 | 1.36 | 0.13 | 3.04 | -0.0094 [-0.0271, +0.0068] | -0.0033 [-0.0078, +0.0012] | -0.0028 [-0.0069, +0.0010] |
| top60 | 12.16 | 10.21 | 1.37 | 0.15 | 3.06 | -0.0042 [-0.0167, +0.0046] | -0.0021 [-0.0057, +0.0012] | -0.0015 [-0.0046, +0.0015] |
| top100 | 12.00 | 10.26 | 1.37 | 0.15 | 3.08 | -0.0041 [-0.0114, -0.0001] | +0.0003 [-0.0016, +0.0026] | +0.0002 [-0.0017, +0.0025] |
| floor0.005 | 12.03 | 10.31 | 1.37 | 0.16 | 3.05 | +0.0006 [-0.0093, +0.0132] | -0.0008 [-0.0034, +0.0020] | -0.0010 [-0.0028, +0.0007] |
| floor0.01 | 12.05 | 10.24 | 1.31 | 0.18 | 3.04 | -0.0079 [-0.0192, +0.0015] | -0.0043 [-0.0081, -0.0009] | -0.0031 [-0.0059, -0.0007] |
| floor0.02 | 12.09 | 10.14 | 1.35 | 0.13 | 3.09 | -0.0098 [-0.0234, +0.0018] | -0.0055 [-0.0111, -0.0005] | -0.0023 [-0.0067, +0.0017] |
| floor0.05 | 13.26 | 9.18 | 1.30 | 0.10 | 2.98 | -0.0333 [-0.0566, -0.0111] | -0.0174 [-0.0272, -0.0082] | -0.0044 [-0.0117, +0.0027] |
| iso | 11.87 | 10.43 | 1.28 | 0.11 | 3.11 | -0.0016 [-0.0171, +0.0136] | -0.0023 [-0.0066, +0.0020] | -0.0023 [-0.0059, +0.0016] |
| expl | 11.90 | 10.11 | 1.33 | 0.12 | 3.15 | +0.0027 [-0.0009, +0.0074] | -0.0005 [-0.0050, +0.0040] | +0.0005 [-0.0033, +0.0047] |
| expl_pf | 11.69 | 9.74 | 1.13 | 0.04 | 3.19 | +0.0002 [-0.0111, +0.0119] | +0.0005 [-0.0050, +0.0064] | +0.0020 [-0.0023, +0.0062] |
| sqrt | 12.03 | 10.52 | 1.44 | 0.17 | 3.30 | -0.0078 [-0.0225, +0.0060] | -0.0030 [-0.0102, +0.0042] | +0.0017 [-0.0041, +0.0074] |
| merged | 11.92 | 10.18 | 1.38 | 0.17 | 3.11 | -0.0004 [-0.0034, +0.0026] | -0.0012 [-0.0035, +0.0013] | -0.0011 [-0.0025, +0.0002] |

## The chosen variant

**iso on glacier**. Why: the one variant whose gain on Enveda natural products under no reference has an interval above 0 (+0.0089 [+0.0009, +0.0188]; board-like +0.0050 [0.0000, +0.0129]), in the same direction on Public natural products never seen (+0.0023 [-0.0007, +0.0054]) and pooled (+0.0035 [+0.0006, +0.0067]); one term, no model input changed, nothing to ship. Chosen among about 60 variants, so its interval is not corrected for the choice.

## The guard: GNPS timsTOF stress, never seen, folds 0 to 4

Read before the external check, never fitted on (the protocol's added section): the chosen variant against the default set.

| answers | n | no reference | board-like |
|---|---:|---|---|
| every answer | 2341 | -0.0002 [-0.0009, +0.0004] | -0.0001 [-0.0003, +0.0000] |
| annotated answers | 1841 | +0.0000 [-0.0005, +0.0007] | -0.0001 [-0.0003, +0.0000] |
| PubChem-only answers | 500 | -0.0009 [-0.0030, +0.0002] | +0.0001 [-0.0000, +0.0002] |

## The external check (read once)

Read once, on 2026-11-17 15:45:40, with the chosen variant; paired by molecule against the default set, board-like (twins hidden) and under no reference.

| CASMI 2022 transfer | n | default set, board-like | with the filter | difference, board-like | rise / fall | difference, no reference |
|---|---:|---:|---:|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3835 | +0.0051 [-0.0000, +0.0127] | 4 / 1 | +0.0051 [-0.0000, +0.0127] |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2600 | -0.0072 [-0.0169, -0.0003] | 3 / 6 | -0.0072 [-0.0169, -0.0003] |
| the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3169 | -0.0015 [-0.0071, +0.0039] | 7 / 7 | -0.0015 [-0.0071, +0.0039] |
| whole dataset | 468 | 0.4132 | 0.4120 | -0.0011 [-0.0057, +0.0029] | 8 / 7 | -0.0002 [-0.0050, +0.0045] |
| CASMI 2017, whole dataset | 164 | 0.7082 | 0.7049 | -0.0032 [-0.0102, +0.0020] | 3 / 5 | +0.0025 [-0.0069, +0.0139] |

The forecast: the board has moved by 0.26 to 0.57 of the key row's gain, so 0.410 to 0.412 against 0.409, within the board's noise of 0.03.

## Follow-up: isotope peaks folded into their parent for GLACIER's term

Read on 17 November 2026, after the external check above and choosing nothing on it. **The result.** Folding isotope peaks into their parent does not give stronger evidence than dropping them. At the tolerance of the first reading, 0.01 Da, folding (a) gains about as much as dropping (b) on Enveda natural products under no reference, but its interval includes 0 (+0.0097 [-0.0016, +0.0238] against +0.0089 [+0.0009, +0.0188]). It does better board-like (+0.0090 [+0.0010, +0.0199] against +0.0050) and on Public natural products never seen. Both make GLACIER's term alone slightly worse inside the answer's formula. The variant does not meet the follow-up's rule (4 of 5 folds gaining with an interval above 0 under no reference), so nothing is added to the stage branch.

**Most of these "isotope peaks" are not isotopes.** One hydrogen (1.00783 Da) lies only 4.47 mDa from 13C - 12C (1.00336 Da), inside 0.01 Da and inside 0.005 Da. Among the pairs that the 0.01 Da rule calls isotopes, those within 2 mDa of 13C are 39 % on Enveda natural products, 49 % on the placeholder test file and 6 % on CASMI 2022 transfer; those within 2 mDa of one hydrogen are 28 %, 20 % and 78 %. The shares in the description table above (23 % of Enveda's peaks, 30 % of the test file's) count both kinds. That is why the check on CASMI 2022 transfer fails: the variant changes GLACIER's cosine for 323 of its 468 molecules, not none. At 0.002 Da, the one tolerance here that tells the two apart, folding true isotope peaks changes almost nothing: Enveda +0.0008 [+0.0001, +0.0018], board-like 0. So the small gains at 0.005 to 0.01 Da come mostly from peaks one hydrogen apart (fragment pairs that differ by a hydrogen), not from isotopes. The proposed mechanism, monoisotopic simulations leaving isotope intensity unmatched, is not what the data show.

GLACIER's term only, every weight held, development folds 0 to 4. Public NP is split by whether the peaks GLACIER's term reads hold an isotope peak (a peak 1.00336 Da above a more intense one, within 0.01 Da or 20 ppm). "Folds gaining" counts Enveda's five folds whose mean no-reference difference is above 0. "Inside" is GLACIER's term alone inside the answer's formula on Enveda: median place, share placed first (no filter: 3, 27.7 %). "Test mix" weighs the pooled no-reference change by the placeholder test file's molecules over five bins of that isotope share.

| variant | Enveda, no reference | Enveda, board-like | folds gaining | TIMS Bench, no reference | Public NP with isotope peaks | Public NP without | inside | CASMI 2022 molecules changed | test mix |
|---|---|---|---:|---|---|---|---|---:|---:|
| (b) isotope peaks dropped (a peak 1.00336 Da above a more intense one, within max(0.01 Da, 20 ppm)) | +0.0089 [+0.0009, +0.0188] | +0.0050 [+0.0000, +0.0129] | 4 of 5 | +0.0098 [+0.0000, +0.0294] | +0.0030 [-0.0008, +0.0073] (n 637) | +0.0000 [+0.0000, +0.0000] (n 207) | 3.5, 25.3% | not read | +0.0071 |
| (a) each isotope peak's intensity added to its monoisotopic parent (M+1, and M+2 at 2.00671 Da), then removed; max(0.01 Da, 20 ppm) | +0.0097 [-0.0016, +0.0238] | +0.0090 [+0.0010, +0.0199] | 4 of 5 | +0.0000 [+0.0000, +0.0000] | +0.0052 [+0.0000, +0.0106] (n 637) | +0.0024 [+0.0000, +0.0073] (n 207) | 3, 24.1% | 323 of 468 | +0.0057 |
| (c) as (a), within 0.005 Da | +0.0038 [+0.0001, +0.0105] | +0.0000 [+0.0000, +0.0000] | 4 of 5 | +0.0000 [+0.0000, +0.0000] | +0.0042 [+0.0004, +0.0082] (n 637) | -0.0000 [-0.0001, +0.0000] (n 207) | 3.5, 24.1% | 242 of 468 | +0.0053 |
| (c) as (a), within 0.01 Da | +0.0097 [-0.0016, +0.0238] | +0.0090 [+0.0010, +0.0199] | 4 of 5 | +0.0000 [+0.0000, +0.0000] | +0.0052 [+0.0000, +0.0106] (n 637) | +0.0024 [+0.0000, +0.0073] (n 207) | 3, 24.1% | 323 of 468 | +0.0057 |
| as (a), within 0.002 Da: the only tolerance here that tells 13C (1.00336 Da) from one hydrogen (1.00783 Da) | +0.0008 [+0.0001, +0.0018] | +0.0000 [+0.0000, +0.0000] | 4 of 5 | +0.0000 [+0.0000, +0.0000] | +0.0010 [-0.0003, +0.0023] (n 637) | +0.0000 [+0.0000, +0.0000] (n 207) | 3, 27.7% | 135 of 468 | +0.0012 |

Public natural products' never-seen molecules of folds 0 to 4 hold no timsTOF spectrum (0 of 844), so Enveda natural products (168) and TIMS Bench plant standards (17) are the only timsTOF evidence. "Public NP without" can still move under a fold variant: its rule also folds M+2 peaks (2.00671 Da), which the split's rule does not count. The expected change on a set with the test file's isotope share (median 26 % of the peaks GLACIER reads; 311 of its 400 molecules above 20 %) is about +0.005 to +0.007 under no reference for (a) and (b) at 0.01 Da, and +0.001 at 0.002 Da. These are low-confidence numbers: the bin of 20 % to 30 %, where most test molecules fall, shows -0.004 for (a) and -0.001 for (b) among 134 development molecules, and the bin above 30 % holds only 43. CASMI 2022 transfer, measured on an Orbitrap, holds few true isotope peaks and cannot test this. Reproduce: `query_denoise.py glacier-terms DATASET` for each development dataset (and `casmi2022_transfer --population all` as the check), then `query_denoise.py isotopes` and `page`.


## What this reading did and did not do

- **The ranker's cosine under a filter** was computed on Enveda natural products and TIMS Bench plant standards only: embedding a query spectrum took about 0.2 s on this shared box, and Public natural products' 2,200 spectra under each filter did not fit the time. On Public natural products every "on cosine" line reads the default's cosine, and "on all" means GLACIER's, the fragment and the analogue terms there. The control's refit reads the same way.
- **The shortlist is held at the default's.** A filter of the ranker's cosine would also change which 100 candidates the other terms score; here the shortlisted candidates' cosines change and the rest keep their default score.
- **The choice was made among about 60 variants**, so the chosen interval on Enveda natural products is not corrected for the choice. The guard (GNPS timsTOF stress, never seen, folds 0 to 4, read before the external check) shows no effect: 10 of 2,341 molecules move.
- **`expl` and `expl_pf`** use the formula scorer's ion space (pipeline/formula_rank/score.py, `pairs` and `match`): every sub-formula of the formula, its carriers and its tolerance. `expl_pf` filters per candidate formula for GLACIER's, the fragment and the ranker's terms; the analogue term reads the union.
- **The refit without a filter** gains +0.0135 [+0.0042, +0.0234] pooled under no reference over the shipped weights, but in sample (fitted and read on the same development molecules, over every class of the answer's formula, b included): not a proposal, a note.

## Cost

Filtering is cheap: removing isotope peaks from the placeholder test file's 1,213 cleaned spectra takes 0.09 s; the other filters less, the merged spectra 0.08 s (377 more spectra, which the ranker would embed). The stage option was built and checked (the set `ranker-glacier-fragments-analogues-iso`, the filter named `glacier_query_filter`, on the branch `exp-query-denoise-stage`) but is not proposed; it needs no file shipped beyond the code and the set's JSON.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py describe
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py capture DATASET        # each of the six
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py terms enveda_natural_products --check-ranker
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py terms timsbench_plant_standards
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py terms public_natural_products --ranker-filters
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py development --control
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py choose --label "iso on glacier" --choice '{"glacier": "iso"}' --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py terms gnps_timstof_stress --filters none iso --ranker-filters
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py terms casmi2022_transfer --population all --filters none iso --ranker-filters   # and casmi2017
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py external
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py page

The runs read: the default set's runs of the branch `pubchem-only-share` (`/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/`, view `up_to_3_spectra`), re-run here library off to keep every candidate's scorer values (`capture`, the first 100 checked equal to the reading's); the per-candidate terms are in this checkout's `build/isomer_rank/query_denoise/`. The record: [query_denoise.json](query_denoise.json).
