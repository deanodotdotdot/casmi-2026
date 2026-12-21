# Which adducts a molecule formed, as evidence about its structure (18 November 2026)

**Result: not proposed.** A model of which adducts a structure forms, trained on the host's timsTOF library, has real
signal, but it adds nothing to the vendor set
(`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`). The rule written before any external
reading was not met, so CASMI 2022 transfer and CASMI 2017 were not read. The stage was not changed.

Harness: [`scripts/adduct_propensity.py`](scripts/adduct_propensity.py) (`describe`, `train`, `dev`, `check`;
`external` was not run). Records: `adduct_propensity_describe.json`, `adduct_propensity_model.json`,
`adduct_propensity_dev.json`, `adduct_propensity_check.json`.

## The host's library

In the cleaned table, `enveda-180` holds 182,941 molecules. Their sets of monomer adducts vary: 64 distinct sets.
[M+H]+ alone covers 54 %, [M+H]+ with [M-H]- 27 %, [M-H]- alone 4.8 %. The set is therefore not a fixed listing. The
library also lists dimers ([2M+Na]+ for 30 % of molecules). The host's natural-product examples (250 molecules) and the
placeholder test file list no dimer, and they list far more sodium (24 % against 4.8 %) and ammonium (14 % against 0.9 %).

A logistic regression on a Morgan fingerprint (radius 2, 2,048 bits) predicts each adduct's presence. The table gives the
AUC, 5-fold cross-validated by molecule on `enveda-180`, and the AUC on the natural-product examples of a model trained
on all of `enveda-180`:

| adduct | share in enveda-180 | AUC, cross-validated | AUC, natural-product examples |
|---|---:|---:|---:|
| [M+H]+ | 0.914 | 0.78 | 0.63 |
| [M+Na]+ | 0.048 | 0.75 | 0.56 |
| [M+NH4]+ | 0.009 | 0.66 | 0.51 |
| [M+K]+ | 0.003 | 0.61 | 0.42 |
| [M-H]- | 0.360 | 0.92 | 0.77 |
| [M+CH2O2-H]- | 0.056 | 0.91 | 0.77 |
| [M+Cl]- | 0.006 | 0.80 | 0.64 |
| negative mode at all | 0.410 | 0.92 | 0.80 |

Structure predicts the negative-mode adducts well, and the prediction transfers. The positive-mode adducts transfer
poorly.

## The term and its development reading

t(m) = log P(S | m). It is the sum over the modelled adducts of log p if the adduct was observed and log(1 - p) if it
was not. Variant `query_modes` (the task's) uses the adducts of the query's own ion modes. Variant `both_modes` uses
every adduct and the presence of each mode. An adduct outside the vocabulary adds nothing. t is centred per molecule
and added with weight w to the vendor set's score of the first 100 candidates. The model was trained without any
answer of the six evaluation datasets and without the held-out list (2 molecules of `enveda-180` were removed).

The harness reproduces the recorded development reading exactly: the vendor set minus the same set without its vendor
column, all six cells and every count of molecules up and down (`adduct_propensity_check.json`).

The term alone: on Enveda natural products plus TIMS Bench plant standards (183 molecules whose answer is in the first
100), the answer is above 58 % (`query_modes`) or 61 % (`both_modes`) of its competitors. Chance is 50 %, and the
intervals exclude it. The answer is first among a tenth of its competitors for only 12 % and 11 % of molecules, against
10 % by chance.

Folds 0 to 4, w fitted out of fold, board-like MRR@25 paired against the vendor set (the vendor set reads 0.864 on
Enveda plus TIMS and 0.695 on Public natural products, never seen):

| variant | w by fold | Enveda + TIMS (185) | Public natural products, never seen (844) | rule |
|---|---|---:|---:|---|
| query_modes | 0.047, 0.023, 0.010, -0.007, 0.059 | +0.0027 [0.0000, +0.0081] | -0.0004 [-0.0020, +0.0013] | not met (an interval includes 0, one weight is negative, Public natural products loses) |
| both_modes | 0.003, 0.001, 0.020, 0.022, 0.038 | +0.0000 [-0.0081, +0.0081] | -0.0000 [-0.0018, +0.0018] | not met (the interval includes 0) |

When every weight is free, w stays positive but small (0.029 and 0.019). At fixed larger weights (in sample, not used
to choose), no weight gains on Enveda plus TIMS outside the noise, and w = 1 loses 0.020 and 0.042 on Public natural
products. TIMS Bench plant standards' queries carry no adduct or ion mode, so the term is zero there.

## Cost on Kaggle, if it were wired

The model is 75,200 bytes (nine coefficient vectors). The term for the first 100 candidates of 400 molecules (40,000
fingerprints) takes 4.1 s on one core; every candidate (about 1.7 million) would take about 175 s on one core (scaled,
not measured). It would enter the ranking stage as a scorer after the shortlist with its own weight, absent from every
shipped set (off by default). It was not wired.
