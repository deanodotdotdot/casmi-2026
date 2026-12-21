# A learned natural-product prior for the PubChem-only class (17 November 2026)

Branch `exp-learned-np-prior`, made from `exp-structure-prior` (whose harness, tables and pseudo-PubChem-only view it
uses). The question: the class-share form of the prior divides the PubChem-only class's third in proportion to
exp(w × NP-likeness) (RDKit Contrib `NP_Score`), and on CASMI 2022 transfer that gains +0.055 [+0.037, +0.076] on the
201 PubChem-only answers of the stratum ([structure_prior.md](structure_prior.md), form B). Does a classifier trained
for exactly this separation (a natural product against the PubChem-only structures of its own formula) do better in
place of NP-likeness?

**The answer: no.** The gradient-boosted classifier separates natural products from their PubChem-only isomers far
better than NP-likeness on held-out formulas of the index (AUC 0.939 against 0.655) and wins on the development views
(0.64/0.36 objective +0.019 against +0.014). On the external check it does not: on CASMI 2022 transfer's PubChem-only
answers it gains +0.045 [+0.027, +0.066] where NP-likeness gains +0.055, and on the key row +0.004 [−0.012, +0.021]
where NP-likeness gains +0.000; paired against NP-likeness, −0.010 [−0.029, +0.007] and +0.004 [−0.006, +0.014]. The
classifier learns what COCONUT holds; the PubChem-only answers of CASMI 2022 are natural products COCONUT does not hold.
By the task's rule (beat NP-likeness on the PubChem-only row without losing on the key row) nothing is shipped: no
scorer in the stage, no set, the default unchanged.

Written by [`scripts/learned_np_prior.py`](scripts/learned_np_prior.py) and
[`scripts/learned_np_prior_contrast.py`](scripts/learned_np_prior_contrast.py); the features by
[`pipeline/isomer_rank/np_classifier.py`](../../isomer_rank/np_classifier.py); the record
[learned_np_prior.json](learned_np_prior.json).

## The classifier

- **Training pairs, from the isomer index** (`build/formula_to_isomer/index`, read memory-mapped): 220,000 COCONUT
  structures (`in_coconut`; formulas of mass 200 to 700 that hold at least one PubChem-only structure; of 354,898), each
  paired with one PubChem-only structure (no annotation flag) drawn at random from its own formula: the comparison the
  prior makes. Every pair holding a structure whose competition key is an answer of any of the six evaluation datasets
  or of the held-out list was removed (3,099 pairs; 13,761 keys). No answer of any fold or dataset is trained on, so
  the classifier never saw any development or external answer. A tenth of the formulas (by a hash of the formula key)
  is held out: 390,638 rows to train, 43,164 held out.
- **Stereochemistry.** The index stores COCONUT's structures without stereo (0.14 % of the positives' SMILES carry `@`)
  and PubChem's with it (25.8 % of the negatives'). The number of *defined* stereocentres would teach the source, not
  the chemistry, so it is not a feature; the *possible* stereocentres (assigned or not) are, and the Morgan
  fingerprint ignores stereo.
- **Features** (`np_classifier.py`): Morgan counts, radius 2, folded to 2,048 (log1p), and 29 descriptors: NP_Score, its
  fragment confidence and SA_Score (computed from the same fingerprint, equal to Contrib's), possible stereocentres,
  sp3 fraction, rings, aromatic rings, ring systems, largest ring, macrocycles, bridgeheads, spiro atoms, sugar-like
  rings, counts of C, N, O, S, P, halogens, O/C, N/C, amides, sulfonamides, donors, acceptors, a charge, aromatic N,
  methyls. 0.77 ms per SMILES on one process of this (loaded) box.
- **Models**, on CPU, what the environment has: scikit-learn's logistic regression (L2, C 0.1) and xgboost (300 trees,
  depth 7; LightGBM is not installed; nothing was installed). Each calibrated by Platt's on the held-out pairs, so the
  output is a log-odds at even odds of a natural product and a PubChem-only isomer.

| score | AUC, held-out formulas' pairs | held-out natural products among their formula's PubChem-only isomers (400; median 163 isomers, at most 600 read): median place | first | in the first 10 |
|---|---:|---:|---:|---:|
| NP-likeness (NP_Score) | 0.655 | 18 | 0.138 | 0.407 |
| SA_Score (higher in natural products) | 0.639 | not read | | |
| logistic regression | 0.894 | 6 | 0.195 | 0.610 |
| gradient boosting (xgboost) | **0.939** | **2** | **0.412** | **0.770** |

The largest standardised weights of the logistic regression's descriptors: NP_Score +1.09, SA_Score +0.86, NP_Score's
fragment confidence +0.80, O count −0.49, ring systems −0.49, acceptors −0.46, N count +0.40.

## The development reading

The other branch's every-candidate views (its second follow-up): Enveda natural products (168) and Public natural
products' never-seen molecules of folds 0 to 4 (843), 1,011 molecules, every candidate's scorer values from the default
set's rerun, the shortlist drawn again in each view. **The real view** reads the annotated answers as they are; **the
pseudo-PubChem-only view** re-classes each answer as PubChem-only (flags off, literature counts 0). The annotated class
keeps NP-likeness at develop2's w_annotated of the held-out fold (0.565 on every fold), as on the other branch. The
PubChem-only class's spread is exp(w × the column), every candidate's value computed (4.6 M candidates). Board-like
MRR@25, paired against the default. The harness reproduces the default on every molecule (0 differ) and the other
branch's NP-likeness grid to the fourth decimal.

The rule (the manager's): maximise 0.64 × the real view's change + 0.36 × the pseudo view's change, pooled; the
smallest weight within 0.001 of the maximum. Chosen on every development fold, and cross-fitted (each fold read at the
weight chosen on the other four).

| PubChem-only class by | form | w chosen | real view | pseudo view | pseudo answers in the shortlist | objective | cross-fitted objective |
|---|---|---:|---|---|---:|---:|---:|
| (default; w_annotated alone) | — | 0 | +0.0023 [−0.0019, +0.0067] | +0.0001 | 0.794 | +0.0015 | |
| NP-likeness | B, after the shortlist | 2.47 | −0.0026 [−0.0082, +0.0031] (46 up, 81 down) | +0.0443 [+0.0354, +0.0536] | 0.794 | +0.0143 | +0.0132 |
| NP-likeness | C, before the shortlist | 2.47 | −0.0025 [−0.0082, +0.0031] | +0.0493 [+0.0396, +0.0594] | 0.866 | +0.0162 | +0.0146 |
| logistic regression | B | 0.75 | +0.0017 [−0.0026, +0.0061] (52 up, 56 down) | +0.0257 [+0.0197, +0.0322] | 0.794 | +0.0103 | +0.0101 |
| logistic regression | C | 1.0 | +0.0011 [−0.0036, +0.0060] | +0.0344 [+0.0277, +0.0418] | 0.876 | +0.0131 | +0.0120 |
| **gradient boosting** | **B** | **1.25** | −0.0012 [−0.0063, +0.0038] (48 up, 76 down) | **+0.0549** [+0.0448, +0.0647] | 0.794 | **+0.0190** | **+0.0185** |
| gradient boosting | C | 1.25 | −0.0011 [−0.0061, +0.0041] | +0.0685 [+0.0574, +0.0805] | 0.903 | +0.0240 | +0.0240 |

Paired against NP-likeness (both at their chosen weights, form B): real view +0.0013 [−0.0020, +0.0046], pseudo view
+0.0106 [+0.0017, +0.0197]; form C, pseudo view +0.0193 [+0.0092, +0.0297]. The full grid is in the record.

**The choice (before the external check): gradient boosting, form B, w_pubchem_only 1.25** (w_annotated 0.565 on
NP-likeness). Form B because the external check is read after the shortlist, the form NP-likeness's +0.055 was read
in; C is information. The logistic regression is below NP-likeness on the rule and was not read further.

**Inside the annotated class** the classifier was not tried: every COCONUT member is a positive of its training, so it
can only say "in COCONUT" there; the annotated class keeps NP-likeness.

## The guard (GNPS timsTOF stress, never seen, folds 0 to 4; read, never fitted)

Read with the kept-100 harness after the shortlist, each class's normaliser from the kept rows and a sample of 100
candidates per molecule and class beyond them (the other branch's from a sample of 300).

| PubChem-only class by | annotated answers (1,841) | PubChem-only answers (500, mostly synthetic products) |
|---|---|---|
| gradient boosting, 1.25 (the choice) | −0.0009 [−0.0027, +0.0010] (20 up, 26 down) | +0.0052 [−0.0052, +0.0155] (36 up, 27 down) |
| NP-likeness, 2.47 (the other branch's normaliser) | −0.0004 [−0.0022, +0.0013] (22 up, 29 down) | −0.0008 [−0.0091, +0.0074] (24 up, 22 down) |
| NP-likeness, 2.47 (this harness's sampled normaliser) | +0.0001 [−0.0014, +0.0018] | +0.0016 [−0.0066, +0.0096] |
| logistic regression, 0.75 | −0.0004 [−0.0020, +0.0012] | +0.0124 [+0.0056, +0.0203] (29 up, 15 down) |

No warning: neither class loses beyond noise.

## The external check (read once, with the choice)

CASMI 2022 transfer and CASMI 2017, board-like (twins hidden), the default's kept 100 re-ranked (after the shortlist),
each class's normaliser over every candidate. The default set against the choice (gradient boosting, w_pubchem_only
1.25; w_annotated 0.565 on NP-likeness). Fitted on every development fold.

| dataset | row | molecules | MRR@25 default → choice | paired difference [95 %] | hit@25 default → choice | answer in the default's shortlist | NP-likeness at 2.47 (the other branch's reading) |
|---|---|---:|---|---|---|---:|---|
| CASMI 2022 transfer | key row: never seen, no reference left, annotated answer | 172 | 0.3784 → 0.3827 | **+0.0043 [−0.0123, +0.0212]** (22 up, 26 down) | 0.802 → 0.797 | 0.889 | +0.0004 [−0.0165, +0.0166] (17 up, 33 down) |
| CASMI 2022 transfer | the same stratum, PubChem-only answer | 201 | 0.2671 → 0.3120 | **+0.0448 [+0.0265, +0.0655]** (60 up, 6 down) | 0.577 → 0.627 | 0.716 | +0.0546 [+0.0366, +0.0758] (64 up, 3 down) |
| CASMI 2022 transfer | the whole stratum | 373 | 0.3184 → 0.3446 | +0.0261 [+0.0132, +0.0402] (82 up, 32 down) | 0.681 → 0.705 | 0.796 | +0.0296 [+0.0168, +0.0439] |
| CASMI 2022 transfer | whole dataset | 468 | 0.4132 → 0.4338 | +0.0207 [+0.0100, +0.0321] (84 up, 35 down) | 0.720 → 0.739 | 0.823 | +0.0234 [+0.0127, +0.0347] |
| CASMI 2017 | key row | 16 | 0.3985 → 0.4003 | +0.0019 [−0.0057, +0.0108] (2 up, 3 down) | 0.875 → 0.875 | 0.938 | +0.0018 |
| CASMI 2017 | PubChem-only answers | 4 | 0.4028 → 0.6750 | +0.2722 [+0.0444, +0.5222] (3 up, 0 down) | 1.000 → 1.000 | 1.000 | +0.2847 |
| CASMI 2017 | the whole stratum | 20 | 0.3993 → 0.4553 | +0.0559 [+0.0020, +0.1370] (5 up, 3 down) | 0.900 → 0.900 | 0.950 | +0.0584 |
| CASMI 2017 | whole dataset | 164 | 0.7082 → 0.7163 | +0.0081 [−0.0041, +0.0225] (9 up, 10 down) | 0.933 → 0.933 | 0.963 | +0.0072 |

**Disclosed: a second variant read in the same run.** The other branch's form B with NP-likeness (2.4665, its own
normaliser) was read beside the choice, as a check that this harness gives its numbers: it does, to the fourth decimal
on every row (the last column). It is not a new variant, and it chose nothing. The paired contrast of the two readings
(gradient boosting minus NP-likeness, molecule by molecule): CASMI 2022 transfer's key row +0.0039 [−0.0059, +0.0143]
(29 up, 13 down), PubChem-only row −0.0098 [−0.0289, +0.0069] (26 up, 34 down), stratum −0.0035 [−0.0140, +0.0072],
whole −0.0028 [−0.0115, +0.0058].

- **The forecast** by the repository's rule (the board has moved by 0.26 to 0.57 of the key row's gain): +0.001 to
  +0.002, 0.409 → 0.410 to 0.411; under the board's noise of 0.03.
- **The manager's regression over the ten scored pipelines** (0.44 × the key row's change + 0.63 × the PubChem-only
  row's change; not the repository's rule): +0.030 for the choice, +0.035 for NP-likeness at 2.47.

## Why the development views and the external check disagree

A property of the answers, no rank (read after the external check; it chose nothing): each answer's place among its
molecule's PubChem-only candidates (every formula; a median of about 2,700 to 2,900) by each score.

| answers | n | NP-likeness: median place (share of candidates above) | logistic regression | gradient boosting |
|---|---:|---|---|---|
| Enveda natural products, never seen, folds 0 to 4 | 166 | 63 (3.4 %) | 80.5 (3.6 %) | 35 (1.7 %) |
| Public natural products, never seen, folds 0 to 4 | 828 | 48.5 (2.3 %) | 76 (3.5 %) | 30 (1.2 %) |
| CASMI 2022 transfer, stratum, annotated answers | 168 | 28.5 (2.1 %) | 68 (5.2 %) | 26 (1.6 %) |
| CASMI 2022 transfer, stratum, **PubChem-only answers** | 201 | **35 (2.5 %)** | 96 (6.1 %) | **40 (2.2 %)** |

On the development answers (documented natural products, most of them in COCONUT's chemistry) gradient boosting halves
NP-likeness's place; on CASMI 2022 transfer's PubChem-only answers (natural products sold by AnalytiCon that COCONUT
does not hold) it is no better. A classifier trained on "in COCONUT against not in COCONUT" learns COCONUT's chemistry;
the pseudo-PubChem-only view re-classes COCONUT-like answers, so it rewards exactly that, and it cannot stand for
natural products outside COCONUT. The logistic regression is worse than NP-likeness on every row of this table even
though its held-out AUC is far higher: the pairs' negatives are mostly not natural-product-like, and the answers'
nearest competitors are.

## The cost on Kaggle (had it been shipped; not measured on Kaggle)

- Every candidate's features and both models' log-odds ran at about 12,900 structures per second on six processes of
  this box (Public natural products: 2.59 M structures in 201 s, xgboost's prediction included): about 210 s for the
  1.8 M candidates of 400 molecules on four cores at this box's speed, against NP-likeness alone at about 260 s (the
  other branch's measurement; this featuriser computes NP-likeness from the same fingerprint, so the classifier would
  replace that cost, not add to it).
- Files: the logistic regression is 47 KB as a Python literal (it would ship in `code.zip`); the gradient-boosted model
  is xgboost's JSON, 3.2 MB, and would need xgboost in the notebook (not among the shipped wheels; Kaggle's image was
  not checked) or a NumPy tree evaluator (not written).

## What this does not settle

- **A combination**: NP-likeness and the classifier's log-odds together in the PubChem-only class's spread, fitted on
  the pseudo view, was not read (it would need a new external reading).
- **Other positives**: natural products outside COCONUT (other natural-product databases that `other_data.md` permits,
  or PubChem compounds with an organism link) as positives, so that the classifier does not learn COCONUT's
  membership; not tried.
- **Form C** (the class-share form before the shortlist) with the classifier reads +0.024 on the development objective
  against NP-likeness's +0.016; it was not read on the external check.

## Reproduce

    P=pipeline/results/isomer_rank/scripts/learned_np_prior.py
    .venv/bin/python -I $P sample && .venv/bin/python -I $P featurize --processes 6 && .venv/bin/python -I $P train --processes 6
    .venv/bin/python -I $P within --processes 3
    .venv/bin/python -I $P score --processes 6 && .venv/bin/python -I $P score-all --processes 6
    .venv/bin/python -I $P develop-full
    .venv/bin/python -I $P guard --variants "xgb B 1.25 (chosen)" xgb 1.25 --variants "NP B 2.47 (the other branch's)" np_full 2.4665 \
        --variants "NP B 2.47, this harness's sampled normaliser" np 2.4665 --variants "lr B 0.75" lr 0.75
    .venv/bin/python -I $P external --name "xgb B 1.25 (chosen on development)" --col xgb --w 1.25 --check   # once
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/learned_np_prior_contrast.py
    .venv/bin/python -I $P record

It reads the other branch's prepared tables in `/home/dean/mass-spec-exp-structure-prior/build/structure_prior/`, the
default set's runs of branch `pubchem-only-share`, and the loss decomposition's every-candidate rerun (the other
branch's `CAPTURE`), all read only. Outputs go to `build/learned_np_prior/` (about 0.45 GB).
