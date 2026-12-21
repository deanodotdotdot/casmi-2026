# MIST's predicted fingerprint as a ranking term (17 November 2026)

**The result.** MIST's term does not help on the molecules MIST never saw; it helps on the molecules it saw, because it remembers them. Fitted on the development molecules that neither MIST nor the ranker saw (97 usable), its weight is negative in every fold. Fitted on every development molecule (MIST saw 852 of 1,029), w = 7.57, and the cross-fitted gain under no reference is +0.040 [+0.030, +0.050]: +0.048 on the molecules MIST saw and +0.004 [-0.011, +0.022] on those it never saw. On the external check, CASMI 2022 transfer's key row (never seen by the ranker, no reference spectrum left, annotated answer; 172 molecules, 47 of them seen by MIST) moves by +0.006 [-0.010, +0.022] board-like, and its molecules MIST never saw by -0.002. The PubChem-only answers of the same stratum move by +0.003 [-0.011, +0.015], and CASMI 2017 by +0.011 [-0.002, +0.026]. The forecast is 0.410 to 0.412 against 0.409, inside the board's noise of 0.03. The term is built into the stage as the named set `ranker-glacier-fragments-analogues-mist`; the default set and its output are unchanged. Whether the term helps on the hidden test depends on how many of its molecules MIST saw, and no local reading measures that.

## The term

MIST (`pipeline/mist`, the MIST 2026 release's `mist_msg_aug` checkpoint; public weights trained on public data, permitted by [other_data.md](../../../other_data.md), "MIST 2026 release") predicts 4,096 fingerprint bit probabilities from one [M+H]+ or [M+Na]+ spectrum under a precursor formula. For each of a molecule's shortlisted candidates (the default set's first 100 by the ranker's score) the term compares the prediction under the candidate's own formula with the candidate's binary Morgan fingerprint (radius 2, 4,096 bits, as MIST was trained), and is centred within the formula over its shortlisted candidates (the equal centring of the fragment and analogue terms). A molecule without a positive [M+H]+ or [M+Na]+ spectrum gets no term. The new score is the default set's score plus w times the term; every other weight is held.

Variants (24): the measure (`cos` the cosine of the prediction and the bits; `tani` the Tanimoto of the bits predicted above 0.5; `tani19` the same above the checkpoint's calibrated threshold 0.1879; `ll` the Bernoulli log likelihood, clipped at 1e-7; `ll3` clipped at 1e-3; `llconf` over the bits predicted at p <= 0.1 or p >= 0.9), the pooling over the molecule's spectra (`pred` the mean prediction scored; `score` each spectrum scored, the scores averaged) and the scale (`raw` centred; `std` centred and divided by the standard deviation within the formula). w is fitted by fit.py's conditional log likelihood: the answer within its comparison set (the shortlisted candidates of its formula and class), the default set's score the offset, every set weighing the same, L2 1e-4.

The harness (`scripts/mist_term.py`) re-orders every candidate of the default set's library-off run (the per-candidate capture of the loss decomposition, `scripts/mist_term_capture.py`; for GNPS timsTOF stress the run's best 100) and assembles the library conditions as `pipeline_readings.py` does. At w = 0 it gives every place of the reading in the branch `pubchem-only-share`: 0 places differ over the 1,029 development molecules, 0 on the external check and 0 on the stress set.

## Exposure: MIST saw most development molecules

MIST was trained on MassSpecGym, which holds most of the development molecules (the exposure audit of the enumerate-and-score branch, `build/isomer_search/exposure/exposure.parquet`).

| development molecules (folds 0 to 4) | molecules | MIST never saw | with a positive spectrum | both | comparison sets for the fit: MIST never saw / saw |
|---|---:|---:|---:|---:|---|
| Enveda natural products | 168 | 15 | 141 | 8 | 8 / 128 |
| TIMS Bench plant standards | 17 | 1 | 17 | 1 | 1 / 16 |
| Public natural products, never seen by the ranker | 844 | 161 | 659 | 100 | 88 / 525 |
| total | 1029 | 177 | 817 | 109 | 97 / 669 |

97 molecules that neither MIST nor the ranker saw can enter the fit: fewer than the 100 the enumerate-and-score design registered as the least population for a claim on unseen molecules. Both fits are read below.

## Each measure alone inside the answer's formula

The answer's place among the shortlisted candidates of its formula (median 92 candidates when MIST never saw the molecule; ties count half), by each term alone, and the median over molecules of the term's Spearman correlation with the ranker's cosine and with GLACIER's cosine over those candidates (pooling `score`, the scale changes nothing inside a formula).

| term | MIST never saw: median place | first | mean 1/place | Spearman with the ranker / GLACIER | MIST saw: median place | first | mean 1/place | Spearman |
|---|---:|---:|---:|---|---:|---:|---:|---|
| (molecules) | 98 | | | | 680 | | | |
| ranker cosine | 10 | 0.143 | 0.274 |  | 5 | 0.178 | 0.335 |  |
| GLACIER cosine | 8.5 | 0.153 | 0.277 |  | 4 | 0.260 | 0.416 |  |
| fragment | 11 | 0.082 | 0.199 |  | 19 | 0.046 | 0.147 |  |
| analogue | 4 | 0.276 | 0.417 |  | 3 | 0.296 | 0.462 |  |
| cos, score, raw | 9 | 0.143 | 0.279 | 0.24 / 0.24 | 1 | 0.599 | 0.685 | 0.40 / 0.41 |
| tani, score, raw | 8.5 | 0.153 | 0.276 | 0.23 / 0.23 | 1 | 0.585 | 0.675 | 0.40 / 0.41 |
| tani19, score, raw | 9 | 0.153 | 0.282 | 0.24 / 0.22 | 1 | 0.582 | 0.679 | 0.40 / 0.41 |
| ll, score, raw | 10 | 0.143 | 0.262 | 0.20 / 0.17 | 1 | 0.557 | 0.662 | 0.37 / 0.39 |
| ll3, score, raw | 11.5 | 0.153 | 0.268 | 0.19 / 0.17 | 1 | 0.575 | 0.672 | 0.37 / 0.40 |
| llconf, score, raw | 11.5 | 0.143 | 0.265 | 0.20 / 0.17 | 1 | 0.556 | 0.664 | 0.37 / 0.40 |
| cos, pred, raw | 9 | 0.143 | 0.281 | 0.24 / 0.24 | 1 | 0.597 | 0.685 | 0.40 / 0.41 |
| ll, pred, raw | 11 | 0.153 | 0.265 | 0.21 / 0.17 | 1 | 0.565 | 0.666 | 0.37 / 0.39 |

On the molecules MIST never saw, MIST's term alone places the answer about as well as the ranker's and GLACIER's cosines, and is only weakly correlated with them. On the molecules it saw it places the answer first more than half the time: it remembers them.

## The full score on the development folds

Each variant with w fitted on the development molecules MIST never saw ("unseen fit") and on every development molecule ("all fit"). Gains are MRR@25 under no reference (every reference spectrum of the molecule hidden), paired by molecule against the default set, cross-fitted by fold (w fitted on four folds, read on the fifth), with a 95 % bootstrap interval over molecules.

| variant | unseen fit: w | gain, every molecule | gain, MIST never saw | all fit: w | gain, every molecule | gain, MIST never saw | gain, MIST saw |
|---|---:|---|---|---:|---|---|---|
| cos, pred, raw | -2.787 | -0.0316 [-0.0390, -0.0242] | -0.0030 [-0.0163, +0.0105] | 8.326 | +0.0351 [+0.0260, +0.0447] | -0.0008 [-0.0180, +0.0174] | +0.0425 [+0.0319, +0.0541] |
| cos, pred, std | -0.401 | -0.0301 [-0.0371, -0.0231] | -0.0026 [-0.0145, +0.0103] | 1.069 | +0.0322 [+0.0231, +0.0421] | -0.0053 [-0.0236, +0.0133] | +0.0400 [+0.0294, +0.0515] |
| cos, score, raw | -2.842 | -0.0311 [-0.0384, -0.0238] | -0.0033 [-0.0171, +0.0105] | 8.441 | +0.0342 [+0.0254, +0.0438] | -0.0043 [-0.0198, +0.0122] | +0.0422 [+0.0317, +0.0535] |
| cos, score, std | -0.398 | -0.0296 [-0.0363, -0.0226] | -0.0024 [-0.0142, +0.0104] | 1.074 | +0.0318 [+0.0228, +0.0415] | -0.0081 [-0.0256, +0.0086] | +0.0401 [+0.0295, +0.0516] |
| tani, pred, raw | -2.409 | -0.0379 [-0.0462, -0.0298] | -0.0003 [-0.0131, +0.0134] | 6.627 | +0.0362 [+0.0265, +0.0460] | -0.0024 [-0.0167, +0.0126] | +0.0442 [+0.0332, +0.0556] |
| tani, pred, std | -0.327 | -0.0351 [-0.0429, -0.0273] | -0.0081 [-0.0247, +0.0075] | 0.825 | +0.0331 [+0.0238, +0.0427] | -0.0025 [-0.0194, +0.0154] | +0.0405 [+0.0298, +0.0518] |
| tani, score, raw | -2.639 | -0.0433 [-0.0520, -0.0345] | -0.0056 [-0.0205, +0.0098] | 7.149 | +0.0377 [+0.0281, +0.0478] | -0.0016 [-0.0164, +0.0137] | +0.0459 [+0.0349, +0.0578] |
| tani, score, std | -0.335 | -0.0374 [-0.0457, -0.0292] | -0.0077 [-0.0243, +0.0079] | 0.872 | +0.0366 [+0.0266, +0.0470] | -0.0048 [-0.0226, +0.0135] | +0.0452 [+0.0337, +0.0574] |
| tani19, pred, raw | -2.262 | -0.0376 [-0.0456, -0.0296] | -0.0030 [-0.0164, +0.0107] | 7.398 | +0.0380 [+0.0284, +0.0487] | +0.0004 [-0.0134, +0.0163] | +0.0459 [+0.0342, +0.0583] |
| tani19, pred, std | -0.274 | -0.0293 [-0.0366, -0.0222] | -0.0027 [-0.0162, +0.0110] | 0.888 | +0.0378 [+0.0281, +0.0486] | -0.0014 [-0.0165, +0.0142] | +0.0460 [+0.0342, +0.0585] |
| tani19, score, raw (chosen) | -2.240 | -0.0360 [-0.0440, -0.0278] | -0.0034 [-0.0167, +0.0102] | 7.571 | +0.0401 [+0.0303, +0.0505] | +0.0038 [-0.0114, +0.0219] | +0.0476 [+0.0363, +0.0599] |
| tani19, score, std | -0.292 | -0.0318 [-0.0394, -0.0242] | -0.0036 [-0.0172, +0.0102] | 0.910 | +0.0388 [+0.0290, +0.0494] | +0.0021 [-0.0139, +0.0200] | +0.0465 [+0.0352, +0.0590] |
| ll, pred, raw | -0.006 | -0.0335 [-0.0413, -0.0253] | +0.0045 [-0.0078, +0.0187] | 0.017 | +0.0302 [+0.0210, +0.0395] | -0.0164 [-0.0363, +0.0031] | +0.0399 [+0.0293, +0.0509] |
| ll, pred, std | -0.474 | -0.0298 [-0.0374, -0.0219] | +0.0015 [-0.0133, +0.0168] | 1.072 | +0.0288 [+0.0198, +0.0380] | -0.0067 [-0.0273, +0.0132] | +0.0362 [+0.0259, +0.0464] |
| ll, score, raw | -0.006 | -0.0345 [-0.0423, -0.0263] | +0.0041 [-0.0084, +0.0184] | 0.017 | +0.0301 [+0.0209, +0.0397] | -0.0166 [-0.0367, +0.0031] | +0.0399 [+0.0291, +0.0512] |
| ll, score, std | -0.487 | -0.0303 [-0.0380, -0.0223] | +0.0015 [-0.0134, +0.0167] | 1.072 | +0.0312 [+0.0220, +0.0405] | -0.0067 [-0.0272, +0.0132] | +0.0390 [+0.0289, +0.0496] |
| ll3, pred, raw | -0.008 | -0.0349 [-0.0431, -0.0269] | +0.0013 [-0.0123, +0.0162] | 0.022 | +0.0313 [+0.0216, +0.0411] | -0.0124 [-0.0337, +0.0097] | +0.0404 [+0.0293, +0.0522] |
| ll3, pred, std | -0.510 | -0.0335 [-0.0413, -0.0251] | +0.0013 [-0.0133, +0.0163] | 1.060 | +0.0307 [+0.0215, +0.0397] | -0.0074 [-0.0283, +0.0129] | +0.0386 [+0.0285, +0.0493] |
| ll3, score, raw | -0.008 | -0.0357 [-0.0440, -0.0275] | +0.0005 [-0.0135, +0.0154] | 0.022 | +0.0319 [+0.0222, +0.0417] | -0.0097 [-0.0319, +0.0137] | +0.0406 [+0.0293, +0.0520] |
| ll3, score, std | -0.523 | -0.0340 [-0.0418, -0.0256] | +0.0010 [-0.0142, +0.0164] | 1.052 | +0.0317 [+0.0225, +0.0411] | -0.0071 [-0.0280, +0.0131] | +0.0398 [+0.0297, +0.0506] |
| llconf, pred, raw | -0.009 | -0.0327 [-0.0408, -0.0247] | +0.0016 [-0.0119, +0.0166] | 0.023 | +0.0315 [+0.0215, +0.0414] | -0.0074 [-0.0295, +0.0158] | +0.0395 [+0.0285, +0.0512] |
| llconf, pred, std | -0.516 | -0.0333 [-0.0410, -0.0251] | -0.0015 [-0.0179, +0.0142] | 1.050 | +0.0301 [+0.0209, +0.0389] | -0.0079 [-0.0285, +0.0127] | +0.0379 [+0.0279, +0.0482] |
| llconf, score, raw | -0.009 | -0.0348 [-0.0430, -0.0267] | +0.0014 [-0.0124, +0.0166] | 0.023 | +0.0308 [+0.0211, +0.0405] | -0.0080 [-0.0301, +0.0154] | +0.0389 [+0.0276, +0.0504] |
| llconf, score, std | -0.523 | -0.0322 [-0.0400, -0.0239] | +0.0011 [-0.0164, +0.0187] | 1.051 | +0.0308 [+0.0217, +0.0401] | -0.0078 [-0.0284, +0.0127] | +0.0389 [+0.0287, +0.0493] |

Fitted on the molecules MIST never saw, every variant's w is negative (nil for the log likelihoods, whose scale is large), and the term then loses on the molecules MIST saw. Fitted on every molecule, w is large and the gain comes from the molecules MIST saw; on those it never saw, the gain is within noise of 0 either way. With f, l and an fitted together with w (the record's `joint`), no reading improves on the fits of w alone.

**The chosen variant**: `tani19, score, raw`, w = 7.5708 (the all fit). Why: the development molecules that neither MIST nor the ranker saw hold 97 with a positive spectrum and a comparison set (under the 100 the enumerate-and-score design registered); their fitted weight is negative in every fold (-0.8 to -4.4) while every weight reads within noise on them, so w is fitted on every development molecule (852 of 1,029 seen by MIST: the weight is inflated). Of the 24 variants, tani19|score|raw has the largest cross-fitted gain under no reference on every development molecule (+0.040 [+0.030, +0.050]) and also the largest on the molecules MIST never saw (+0.004 [-0.011, +0.022]).

| molecules | n | no reference | board-like (twins hidden) |
|---|---:|---|---|
| Enveda natural products, every | 168 | +0.0454 [+0.0225, +0.0724] | +0.0202 [+0.0029, +0.0421] |
| Enveda natural products, MIST never saw | 15 | +0.0051 [-0.0010, +0.0140] | -0.0005 [-0.0014, +0.0000] |
| Enveda natural products, MIST saw | 153 | +0.0494 [+0.0245, +0.0780] | +0.0223 [+0.0046, +0.0457] |
| Enveda natural products, positive-capable, MIST never saw | 8 | +0.0095 [-0.0018, +0.0241] | -0.0009 [-0.0027, +0.0000] |
| TIMS Bench plant standards, every | 17 | +0.1373 [+0.0294, +0.2647] | +0.0588 [+0.0000, +0.1471] |
| TIMS Bench plant standards, MIST never saw | 1 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| TIMS Bench plant standards, MIST saw | 16 | +0.1458 [+0.0312, +0.2812] | +0.0625 [+0.0000, +0.1562] |
| TIMS Bench plant standards, positive-capable, MIST never saw | 1 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| Public natural products, never seen by the ranker, every | 844 | +0.0373 [+0.0267, +0.0482] | +0.0191 [+0.0115, +0.0274] |
| Public natural products, never seen by the ranker, MIST never saw | 161 | +0.0036 [-0.0133, +0.0236] | -0.0065 [-0.0196, +0.0072] |
| Public natural products, never seen by the ranker, MIST saw | 683 | +0.0453 [+0.0326, +0.0581] | +0.0252 [+0.0156, +0.0344] |
| Public natural products, never seen by the ranker, positive-capable, MIST never saw | 100 | +0.0059 [-0.0207, +0.0365] | -0.0105 [-0.0330, +0.0114] |
| the three, pooled, every | 1029 | +0.0403 [+0.0305, +0.0507] | +0.0200 [+0.0122, +0.0281] |
| the three, pooled, MIST never saw | 177 | +0.0037 [-0.0115, +0.0220] | -0.0060 [-0.0182, +0.0070] |
| the three, pooled, MIST saw | 852 | +0.0479 [+0.0367, +0.0603] | +0.0254 [+0.0174, +0.0344] |
| the three, pooled, positive-capable, MIST never saw | 109 | +0.0061 [-0.0196, +0.0326] | -0.0097 [-0.0297, +0.0102] |

(At the full-population w, not cross-fitted; the cross-fitted rows are in the variants' table.)

## The guard: GNPS timsTOF stress

The development datasets hold one PubChem-only answer, so the chosen variant was also read, before the external check, on GNPS timsTOF stress's molecules of folds 0 to 4 that the ranker never saw (read, not fitted; from the run's best 100 per molecule):

| GNPS timsTOF stress, never seen by the ranker | n | board-like | no reference |
|---|---:|---|---|
| every | 2341 | +0.0062 [+0.0034, +0.0091] | +0.0109 [+0.0069, +0.0151] |
| annotated answers | 1841 | +0.0066 [+0.0035, +0.0101] | +0.0106 [+0.0061, +0.0151] |
| PubChem-only answers | 500 | +0.0046 [-0.0026, +0.0122] | +0.0121 [+0.0016, +0.0223] |
| PubChem-only answers, MIST never saw | 228 | +0.0034 [-0.0102, +0.0167] | +0.0032 [-0.0133, +0.0202] |
| annotated answers, MIST never saw | 1174 | -0.0006 [-0.0024, +0.0010] | -0.0004 [-0.0032, +0.0022] |
| positive-capable | 2318 | +0.0062 [+0.0032, +0.0095] | +0.0110 [+0.0064, +0.0156] |

## The external check (read once)

The chosen variant at w = 7.5708, paired by molecule against the default set, board-like (twins hidden):

| CASMI 2022 transfer | n | default set | with the term | difference | rise / fall |
|---|---:|---:|---:|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3839 | +0.0055 [-0.0104, +0.0221] | 14 / 11 |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2698 | +0.0027 [-0.0105, +0.0146] | 16 / 8 |
| the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3224 | +0.0040 [-0.0060, +0.0141] | 30 / 19 |
| whole dataset | 468 | 0.4132 | 0.4156 | +0.0024 [-0.0058, +0.0106] | 33 / 20 |
| whole dataset, MIST never saw | 337 | 0.3485 | 0.3479 | -0.0007 [-0.0081, +0.0063] | 23 / 15 |
| whole dataset, positive-capable | 222 | 0.4618 | 0.4669 | +0.0051 [-0.0128, +0.0220] | 33 / 20 |
| key row, positive-capable | 70 | 0.3664 | 0.3800 | +0.0135 [-0.0256, +0.0529] | 14 / 11 |
| key row, MIST never saw | 125 | 0.3693 | 0.3672 | -0.0021 [-0.0126, +0.0060] | 9 / 8 |
| key row, positive-capable, MIST never saw | 52 | 0.3367 | 0.3317 | -0.0050 [-0.0294, +0.0141] | 9 / 8 |
| PubChem-only answers of the stratum, positive-capable | 91 | 0.2843 | 0.2902 | +0.0060 [-0.0199, +0.0317] | 16 / 8 |
| PubChem-only answers of the stratum, MIST never saw | 182 | 0.2503 | 0.2502 | -0.0001 [-0.0119, +0.0114] | 13 / 7 |
| CASMI 2017, whole dataset | 164 | 0.7082 | 0.7193 | +0.0111 [-0.0024, +0.0257] | 15 / 8 |
| CASMI 2017, whole dataset, MIST never saw | 55 | 0.5902 | 0.5973 | +0.0071 [-0.0257, +0.0425] | 8 / 5 |
| CASMI 2017, whole dataset, positive-capable | 142 | 0.7000 | 0.7128 | +0.0129 [-0.0028, +0.0309] | 15 / 8 |

The forecast: the board has moved by 0.26 to 0.57 of the key row's gain, so 0.410 to 0.412 against 0.409; differences under 0.03 on the board are noise.

The external check was read once with the chosen variant. One correction followed, and the same variant was counted again as bookkeeping (the record keeps both counts under `external.recount`). The correction: for each formula, MIST reads one precursor formula. The harness first took the formula of the formula's first candidate in the default set's order. That formula has one hydrogen too many when the candidate is a permanent cation, and the stage cannot know that order. MIST now reads the most common formula of the uncharged candidates (`fingerprint_term.formula_of`), and w was fitted again (7.5805 to 7.5708). Every row of CASMI 2022 transfer is the same in both counts; CASMI 2017 moved from +0.0106 to +0.0111.

## The stage

- `pipeline/isomer_rank/fingerprint_term.py` computes the term (`tani19, score, raw`). `scorers.mist_fingerprint` is its scorer. The combiner has the scorer `mist` with the weight `mi`. The score holds the term, and `ranked.parquet` writes no column for it, so the contract ranked/v4 is unchanged. The record names the term under `config.mist`.
- `--mist CHECKPOINT` is an option of `stage.py`, `pipeline/run.py` and `pipeline/submission.py`. The default checkpoint is `build/mist/mist_msg_aug.ckpt`. `pipeline/mist/` holds the MIST code, taken from the branch `design/enumerate-and-score`, with its tests (`pipeline/tests/test_mist.py`).
- The set `ranker-glacier-fragments-analogues-mist` (`weight_sets/`) is the default set's block, with every number unchanged, plus `mi` and MIST's setting. `scripts/mist_term.py weights` writes it from the record. It is not the default.
- The check of the stage against the harness (`scripts/mist_term_stage_check.py`): the stage with the set on CASMI 2022 transfer (467 molecules) and on TIMS Bench plant standards (17), library off, on the default set's inputs. Every answer's place and every molecule's first 100 equal the harness's. The default set with this branch's code writes a `ranked.parquet` equal to the reading's on TIMS Bench plant standards and CASMI 2017.
- Tests: `pipeline/tests/test_fingerprint_term.py`, with a MIST of random weights against the direct calculation, the formula rule and the set.

## Cost on Kaggle

On CASMI 2022 transfer's 222 molecules with a positive spectrum (654 spectra, 1,478 formulas), the term took 137 s, 121 s of it MIST, on 4 processes of this shared box (load about 35 on 32 cores). The cost grows with the number of formulas times the number of spectra. For the hidden test's about 400 molecules (about 370 with a positive spectrum), the estimate is 200 to 300 s on the notebook's 4 cores. This is not measured on Kaggle. What must ship: MIST's checkpoint, `mist_msg_aug.ckpt`, 289,222,437 bytes, as a dataset; `pipeline/mist/*.py` and `fingerprint_term.py` in the code archive, which ships `.py` files already; and a `--mist` path in the notebook. torch and RDKit are in the notebook already. `kaggle_upload.py` knows the weight `mi` but does not yet ship the checkpoint.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term_capture.py DATASET [IDS_FILE]   # every candidate's scorer values; Public natural products with the ids of its molecules the ranker never saw
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term_features.py DATASET --processes 6   # MIST_CHECKPOINT names the checkpoint
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py development
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py choose --variant "tani19|score|raw" --fit all --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py weights
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py external
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term_stage_check.py casmi2022_transfer --processes 4

The runs read: the default set's runs in the branch `pubchem-only-share` (`MIST_TERM_TREE`), view `up_to_3_spectra`. The exposure audit is in the enumerate-and-score worktree (`MIST_EXPOSURE`). The record is [mist_term.json](mist_term.json).

## What next

- Read the hidden test's exposure to MIST, by the competition's train structures or a board probe, before any submission of the set: the gain rests on it.
- Look for a variant that gains on the molecules MIST never saw, for example MIST's prediction inside the ranker's own fit. None of the 24 here does.


## Follow-up: why the term does not add on the molecules MIST never saw (17 November 2026, the manager's questions)

`scripts/mist_term_followup.py` (record: [mist_term_followup.json](mist_term_followup.json)). Of the 177 development molecules MIST never saw, 109 have a positive spectrum and therefore the term. In 98 of them the answer is shortlisted with other candidates of its formula (median 92 candidates).

**Alone and in pairs, on the same 98 molecules and candidates.** The answer's median place inside its formula: MIST's term 9 (first 15 %), the ranker's cosine 10, GLACIER's cosine 8.5, the fragment term 11, the analogue term 4 (first 28 %), the prior alone 2.5, and the default score 2 (first 43 %). The "alone" reading is right, but it compares MIST with single spectral terms. The default score is much stronger, and it holds the analogue term, with which MIST's term correlates at 0.59 (Spearman, median over molecules; with the ranker's cosine 0.24, GLACIER's 0.22, the fragment term 0.17). Sums of terms standardised inside the formula, gain in the answer's reciprocal place: the ranker plus MIST against the ranker alone +0.059 [-0.004, +0.123], against +0.078 [+0.011, +0.147] for the ranker plus GLACIER. MIST added to the ranker and GLACIER gives +0.040 [-0.014, +0.097]. MIST added to the ranker, GLACIER and the analogue term gives -0.003 [-0.046, +0.042].

**Dose-response, no fitting** (the default score plus w times the term, the 177 molecules MIST never saw). No weight gains with an interval that excludes 0. The best is w = 1: under no reference +0.007 [-0.000, +0.018], board-like +0.003 [-0.001, +0.011]; on the 109 molecules with a positive spectrum +0.012 [-0.001, +0.030] and +0.005 [-0.002, +0.018]. At w = 7.57 the readings are +0.004 [-0.012, +0.022] and -0.006 [-0.018, +0.007]. The standardised term at the scaled weights reads the same. The record has every weight.

**Why the fitted weight is negative.**

- The comparison sets are not the cause, but they leave little room: 97 sets, median 34 candidates (2 to 99). The default score already places the answer first in 41 of them (median place 2), and MIST's median place in them is 4.
- The centring is not the cause: the uncentred term gives the same w (-2.29).
- The offset is the main cause. With no offset, w = +6.0. With the ranker set's score as the offset, w = +1.5. With GLACIER's term added to the offset, w = -0.02. With the fragment terms also added, w = -0.09. With the analogue term also added (the default score), w = -2.29. MIST's evidence is held by GLACIER's term and, above all, by the analogue term.
- The offset's scale explains the rest: the default score is overconfident inside these sets (its fitted scale alone is 0.61). With that scale free, MIST's w is -0.27, that is about 0.
- The 97 molecules are a noisy sample but not the cause: the bootstrap interval of w is [-6.3, +0.9], with 95 % of resamples negative, and the five folds give -0.8 to -4.5.

The line is closed: on the molecules MIST never saw, its term duplicates the analogue term and GLACIER's evidence, and the score already holds both. The set `ranker-glacier-fragments-analogues-mist` stays as recorded, and no second set was written.
