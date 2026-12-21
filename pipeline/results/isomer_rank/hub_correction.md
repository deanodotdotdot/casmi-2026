# A hub correction of the ranker's cosine: read, not adopted (17 November 2026)

**The result.** A hub correction subtracts from a candidate's cosine its mean cosine to other molecules' spectra, so that
structures that lie close to many spectra ("hubs") do not win by that alone. Every form read here adds nothing to the
default set (`ranker-glacier-fragments-analogues`) beyond a refit of the ranker's weight b, which the same fit makes. On
the development folds the best form, the mean over the 10 nearest query spectra of the other molecules (`knn10`), adds
+0.0017 [−0.0003, +0.0041] board-like to its control (b refitted, no hub term). On CASMI 2022 transfer's key row it
loses 0.0066 [−0.0147, −0.0006] against that control. The hubs are not what makes the first-placed wrong candidates win:
the answers lie closer to the mean spectrum than the other candidates do, and the fitted weight of the global hub
statistic is positive, not negative. The correction is not made a scorer of the stage.

## What was read

The ranker's cosine cos(c) is the adduct-weighted mean of the cosines between candidate c's structure embedding and the
molecule's spectrum embeddings. The new score is the default set's score with one more term:

    new score(c) = score(c) − b0 · cos(c) + b · cos(c) + h · hub(c)          (b0 = 24.8251, the default's b)

| hub(c) | what it is |
|---|---|
| `blind` | c's cosine to the dataset's normalised mean query embedding (the caches' `blind.npy`) |
| `mean` | the mean of c's cosines to every spectrum of the other molecules of the dataset (the global CSLS term) |
| `mode` | per spectrum of the molecule, the mean over the other molecules' spectra of the same ionisation mode; pooled with the adduct weights |
| `knn10`, `knn50`, `knn200` | per spectrum, the mean of c's cosines to the k spectra of the other molecules nearest to that spectrum; pooled with the adduct weights (the local CSLS term) |
| `isf10`, `isf30`, `isf100` | (1/T) · log of the mean over the other molecules' spectra of exp(T · cosine): the normaliser of the inverted softmax at temperature 1/T |

b and h are fitted together by the conditional log-likelihood of the answer among the molecule's first 100, library
off, every other weight held. A control fits b alone (h = 0). A second control also frees the multipliers of GLACIER's
term, the fragment and loss terms (one multiplier: the run keeps the two summed) and the analogue term. The fixed forms
use no fit: b0 · (cos − α · hub). The symmetric CSLS, 2 cos − r(c) − r(s), is b0 · (cos − r(c)/2) up to a constant per
molecule, because r(s) of the molecule's spectra is the same for each of its candidates; it is the row "fixed: b0 (cos −
0.5 …)".

The harness ([scripts/hub_correction.py](scripts/hub_correction.py)) reorders the default set's library-off run of each
evaluation dataset (each molecule's first 100 with every term) and assembles the library conditions as
`pipeline_readings.py` does. The shortlist is held at the default's: only the order inside the first 100 changes. With
b = b0 and h = 0 it gives every place of the reading in the branch `pubchem-only-share`: 0 places differ over the 1,029
development molecules, the 2,341 molecules of the stress set and the 632 of the external check. The cosine caches do not
keep the candidates' structure embeddings, so the harness embeds each molecule's first 100 again with `sim67.pt`
(about 397,000 structures in about 3 minutes on 4 processes). The embeddings give the run's cosines within 5.4e−7.

The development molecules: folds 0 to 4 of Enveda natural products (168), TIMS Bench plant standards (17) and the
molecules of Public natural products the ranker never saw (844). Every fit is cross-fitted: the weights are fitted on
four folds, pooled over the three datasets, and the fifth fold is read.

## The hubs described (no fit)

Within each molecule's candidates of one formula (groups of 3 or more among the first 100):

| | Enveda natural products | TIMS Bench plant standards | Public natural products, never seen |
|---|---:|---:|---:|
| correlation of cos with the global hub (`blind`) | 0.14 | 0.35 | 0.19 |
| correlation of cos with the local hub (`knn50`) | 0.60 | 0.22 | 0.77 |
| first-placed wrong candidate of the answer's formula: share with a higher `blind` than the answer | 45 % of 53 | 3 of 6 | 56 % of 422 |
| the same: share with a higher `knn50` | 68 % | 3 of 6 | 77 % |
| the answers' `blind`, z-score within the molecule | +0.27 | +0.53 | +0.49 |
| `blind`, z-score: annotated against PubChem-only candidates | −0.02 / +0.01 | −0.21 / +0.11 | −0.01 / +0.01 |
| `blind`, z-score: candidates with 0, 1, 2 sugar rings | −0.02, +0.16, +0.11 | 0.00, −0.21 (14 candidates) | −0.04, +0.24, +0.31 |
| correlation of a molecule's mean `blind` with its heavy atoms | 0.00 | −0.02 | −0.17 |

The global hub statistic varies little among a formula's candidates: its spread within a molecule is a standard
deviation of 0.014 to 0.031, against 0.08 for the cosine. It does not separate the first-placed wrong candidates from
the answers (about half of the pairs either way). The answers themselves lie closer to the mean spectrum than their
molecule's average candidate. Sugars go with a slightly higher `blind`; the class and the size do not. The local
statistic does prefer the winners, but it is mostly the cosine again: the spectra nearest the molecule's own spectra
resemble them, so a candidate close to its own spectra is close to them too.

## The development folds

Cross-fitted, paired by molecule, 95 % bootstrap interval. "No reference" hides every reference spectrum of the
molecule; "board-like" hides the twins. The last two columns pair each fitted variant with its control (b refitted, h =
0).

| variant | b (each fold) | h (each fold) | pooled, no reference | pooled, board-like | Enveda, no reference | Enveda, board-like | Public NP never seen, no reference | against the control: no reference | against the control: board-like |
|---|---|---|---|---|---|---|---|---|---|
| control: refit b only (h = 0) | 11.8 to 13.0 | | +0.0125 [+0.0044, +0.0205] | +0.0050 [−0.0011, +0.0109] | +0.0093 [−0.0092, +0.0280] | +0.0068 [−0.0062, +0.0202] | +0.0139 [+0.0055, +0.0228] | | |
| a: blind | 11.7 to 13.0 | +0.1 to +0.4 | +0.0131 [+0.0050, +0.0210] | +0.0050 [−0.0011, +0.0109] | +0.0095 [−0.0088, +0.0282] | +0.0068 [−0.0063, +0.0202] | +0.0139 [+0.0056, +0.0230] | +0.0005 [−0.0001, +0.0017] | −0.0000 [−0.0002, +0.0002] |
| mean | 11.7 to 13.0 | +0.1 to +1.2 | +0.0130 [+0.0049, +0.0210] | +0.0049 [−0.0011, +0.0109] | +0.0093 [−0.0092, +0.0280] | +0.0068 [−0.0063, +0.0202] | +0.0139 [+0.0056, +0.0228] | +0.0005 [−0.0000, +0.0016] | −0.0000 [−0.0001, +0.0000] |
| b: mode | 11.6 to 12.8 | +1.3 to +3.3 | +0.0139 [+0.0062, +0.0221] | +0.0057 [−0.0002, +0.0115] | +0.0123 [−0.0045, +0.0306] | +0.0066 [−0.0064, +0.0199] | +0.0144 [+0.0064, +0.0230] | +0.0014 [−0.0003, +0.0035] | +0.0007 [−0.0005, +0.0023] |
| b: knn10 (chosen) | 12.3 to 14.6 | −3.0 to −0.8 | +0.0143 [+0.0056, +0.0227] | +0.0067 [+0.0001, +0.0130] | +0.0102 [−0.0086, +0.0309] | +0.0079 [−0.0062, +0.0240] | +0.0153 [+0.0068, +0.0246] | +0.0018 [−0.0005, +0.0044] | +0.0017 [−0.0003, +0.0041] |
| b: knn50 | 12.4 to 14.9 | −3.5 to −1.2 | +0.0117 [+0.0033, +0.0199] | +0.0059 [−0.0004, +0.0120] | +0.0032 [−0.0149, +0.0209] | +0.0049 [−0.0075, +0.0167] | +0.0141 [+0.0060, +0.0230] | −0.0008 [−0.0034, +0.0017] | +0.0009 [−0.0008, +0.0028] |
| b: knn200 | 12.2 to 14.4 | −3.2 to −1.0 | +0.0126 [+0.0039, +0.0208] | +0.0060 [−0.0003, +0.0121] | +0.0064 [−0.0112, +0.0237] | +0.0049 [−0.0075, +0.0167] | +0.0146 [+0.0062, +0.0235] | +0.0001 [−0.0023, +0.0024] | +0.0010 [−0.0009, +0.0028] |
| d: isf10 | 12.3 to 13.6 | −4.0 to −2.6 | +0.0114 [+0.0031, +0.0195] | +0.0046 [−0.0017, +0.0106] | +0.0024 [−0.0174, +0.0209] | +0.0038 [−0.0084, +0.0156] | +0.0133 [+0.0050, +0.0223] | −0.0011 [−0.0042, +0.0017] | −0.0004 [−0.0026, +0.0018] |
| d: isf30 | 12.2 to 13.6 | −2.5 to −0.8 | +0.0130 [+0.0049, +0.0211] | +0.0047 [−0.0014, +0.0106] | +0.0065 [−0.0122, +0.0253] | +0.0067 [−0.0062, +0.0201] | +0.0145 [+0.0062, +0.0233] | +0.0005 [−0.0014, +0.0025] | −0.0003 [−0.0010, +0.0004] |
| d: isf100 | 12.0 to 13.4 | −1.6 to −0.2 | +0.0140 [+0.0058, +0.0220] | +0.0051 [−0.0012, +0.0110] | +0.0096 [−0.0088, +0.0277] | +0.0068 [−0.0061, +0.0202] | +0.0150 [+0.0067, +0.0243] | +0.0015 [−0.0003, +0.0034] | +0.0001 [−0.0009, +0.0014] |
| control: refit b, c, f+l, an (h = 0) | 11.4 to 12.4 | | +0.0228 [+0.0129, +0.0326] | +0.0092 [+0.0013, +0.0170] | +0.0178 [−0.0017, +0.0381] | +0.0096 [−0.0072, +0.0272] | +0.0244 [+0.0133, +0.0348] | | |
| the same with `blind` | 11.5 to 12.5 | −0.3 to −0.0 | +0.0231 [+0.0129, +0.0329] | +0.0091 [+0.0014, +0.0170] | +0.0148 [−0.0056, +0.0363] | +0.0096 [−0.0071, +0.0272] | +0.0254 [+0.0142, +0.0360] | | |
| fixed: b0 (cos − 0.5 mean) (c: the symmetric CSLS) | 24.8 | −12.4 | −0.0011 [−0.0055, +0.0032] | −0.0004 [−0.0037, +0.0027] | −0.0038 [−0.0136, +0.0039] | −0.0005 [−0.0074, +0.0050] | −0.0003 [−0.0052, +0.0045] | | |
| fixed: b0 (cos − 1 mean) | 24.8 | −24.8 | −0.0040 [−0.0104, +0.0023] | −0.0004 [−0.0056, +0.0047] | −0.0098 [−0.0235, +0.0016] | −0.0027 [−0.0127, +0.0053] | −0.0022 [−0.0091, +0.0049] | | |
| fixed: b0 (cos − 0.5 knn10) (c, local) | 24.8 | −12.4 | +0.0067 [−0.0014, +0.0150] | +0.0038 [−0.0018, +0.0099] | −0.0126 [−0.0326, +0.0083] | +0.0033 [−0.0116, +0.0206] | +0.0104 [+0.0016, +0.0192] | | |
| fixed: b0 (cos − 1 knn10) | 24.8 | −24.8 | −0.0121 [−0.0256, +0.0005] | −0.0078 [−0.0187, +0.0027] | −0.0213 [−0.0476, +0.0069] | +0.0020 [−0.0182, +0.0234] | −0.0105 [−0.0244, +0.0043] | | |
| fixed: b0 (cos − 0.5 knn50) | 24.8 | −12.4 | +0.0054 [−0.0016, +0.0125] | +0.0027 [−0.0026, +0.0080] | −0.0073 [−0.0218, +0.0061] | −0.0018 [−0.0142, +0.0086] | +0.0083 [+0.0004, +0.0164] | | |
| fixed: b0 (cos − 1 knn50) | 24.8 | −24.8 | −0.0133 [−0.0243, −0.0016] | −0.0080 [−0.0165, +0.0005] | −0.0056 [−0.0268, +0.0160] | +0.0061 [−0.0106, +0.0244] | −0.0143 [−0.0267, −0.0010] | | |

TIMS Bench plant standards (17 molecules) moves by 0.000 board-like under every fitted variant. Every gain against the
default comes from the refit of b (from 24.8 to about 12.5). The hub term adds at most +0.002 to it, inside the noise;
the global forms get a positive weight, the opposite of a hub correction; and the fixed forms, with nothing fitted, lose
or do nothing. `knn10` was chosen to be read on the external check because it gains most against the default and is the
only form with a negative weight in every fold. It was read with its control, so that the change could be split between
the refit of b and the hub term.

## The reference queries

At test time the "other queries" are the other molecules of the hidden test. The within-molecule correlation of each
statistic computed from the dataset's own spectra with the same computed from a random 400-molecule subset of the
dataset, or from another dataset's spectra (Enveda natural products' for the others, CASMI 2022 transfer's for Enveda):

| statistic | 400-molecule subset: Public NP / GNPS stress / CASMI 2022 | another dataset: Enveda / Public NP / CASMI 2022 / CASMI 2017 |
|---|---|---|
| mean | 0.98 / 0.98 / 1.00 | 0.40 / 0.50 / 0.46 / 0.52 |
| knn10 | 0.87 / 0.76 / 0.98 | 0.59 / 0.72 / 0.64 / 0.61 |
| isf100 | 0.65 / 0.58 / 0.96 | 0.23 / 0.41 / 0.28 / 0.29 |

(Enveda natural products, TIMS Bench plant standards and CASMI 2017 have fewer than 400 molecules: their subset is the
whole.) The statistics depend much on which spectra they are computed from: another dataset's spectra keep only 0.2 to
0.7 of the order. The development reading of `knn10` at the weights of every fold moves little with the reference
(pooled board-like +0.0066 own, +0.0058 with the subset, +0.0052 with another dataset; the refit of b alone gives
+0.0050), because the term moves little. Had the term gained, a reference shipped with the code would have been the
safer choice: it does not depend on the batch.

## The guard and the external check (read once)

GNPS timsTOF stress, molecules the ranker never saw, folds 0 to 4, read before the external check (board-like): every
answer (2,341) +0.0014 [−0.0006, +0.0035]; annotated answers (1,841) +0.0016 [−0.0003, +0.0034]; PubChem-only answers
(500) +0.0008 [−0.0062, +0.0083]. The hub term's own part, against its control, is within ±0.0001 in each. No warning.

CASMI 2022 transfer, board-like (twins hidden), paired by molecule against the default set. Two variants were read:
the chosen one and its control (b refitted, h = 0), to split the change; the chosen variant's reading is the one that
counts.

| CASMI 2022 transfer | n | default | knn10 | knn10 − default | control − default | knn10 − control |
|---|---:|---:|---:|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3839 | +0.0055 [−0.0166, +0.0267] | +0.0120 [−0.0110, +0.0337] | −0.0066 [−0.0147, −0.0006] |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2330 | −0.0342 [−0.0533, −0.0176] | −0.0344 [−0.0533, −0.0175] | +0.0002 [−0.0007, +0.0012] |
| the whole stratum | 373 | 0.3184 | 0.3025 | −0.0159 [−0.0293, −0.0027] | −0.0130 [−0.0266, +0.0007] | −0.0029 [−0.0065, −0.0001] |
| the whole dataset | 468 | 0.4132 | 0.3996 | −0.0136 [−0.0250, −0.0026] | −0.0111 [−0.0227, +0.0006] | −0.0025 [−0.0056, −0.0002] |
| CASMI 2017, the whole dataset | 164 | 0.7082 | 0.7156 | +0.0075 [−0.0050, +0.0208] | +0.0074 [−0.0052, +0.0207] | +0.0001 [−0.0008, +0.0009] |

The forecast by the protocol's rule (the board has moved by 0.26 to 0.57 of the key row's gain): 0.410 to 0.412 against
0.409, inside the board's noise of 0.03. The manager's regression over the ten scored pipelines (0.44 × key-row change +
0.63 × PubChem-only-row change; not the repository's rule): −0.019.

The hub term loses on the key row against its control. The refit of b (to about 13) loses 0.034 on the PubChem-only
answers, which the stress set's guard did not show.

## Cost

Not a scorer, so nothing ships. Had it been one: the stage's ranker computes every candidate's structure embedding
(`contrastive.cosines`, which would have to keep the shortlisted ones), and `knn10` needs one product of the shortlisted candidates' embeddings with the test's spectrum embeddings
per molecule (about 400 × 100 × 1,500 × 1,024 multiply-adds), estimated at under 5 s on 4 cores. Not measured on
Kaggle.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py vectors
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py stats
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py describe
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py development
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py choose --variant "own knn10" --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py stability
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py external

The runs read: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share` (view
`up_to_3_spectra`), the default set's library-off runs and formula-only's library runs, and the cosine caches
`build/evaluation_cosines/sim67/` of the main checkout. The embeddings and statistics are in this checkout's
`build/isomer_rank/hubness/` (0.9 GB). The record: [hub_correction.json](hub_correction.json).
