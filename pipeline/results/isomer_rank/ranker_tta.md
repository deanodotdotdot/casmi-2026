# Test-time augmentation of the query for the ranker's cosine: read, not adopted (17 November 2026)

**The result.** Averaging the ranker's cosine over several views of the query spectrum (the energy token moved,
fewer peaks, the square roots of the intensities, peaks dropped at random, the adduct or the precursor changed) adds
nothing. The model's order hardly changes under these views: the rank correlation with the given view is 0.94 or more
for every view but two on Enveda natural products, and 0.96 or more on Public natural products for every view read
there but the square root (0.92); the two that differ most (square root, 3 % threshold) are worse alone. The best set by a rule written before the external check, the
given view with the top 60 peaks, the peaks above 1 % and the square roots, gains +0.0026 [−0.0005, +0.0061]
board-like on the development folds, below the rule's +0.005. Read once on CASMI 2022 transfer, it loses 0.0017
[−0.0099, +0.0043] on the key row (172 molecules) and 0.0030 [−0.0094, +0.0016] on its PubChem-only answers. A view
also costs much more than expected: the spectrum encoder is a transformer, about 380 s per view on Kaggle for the
public test file (estimated). No set of weights is proposed; the stage is unchanged.

## What was read

The ranker (`sim67`) embeds a query spectrum from its 100 most intense peaks (intensities relative to the base peak),
the precursor m/z as a pseudo-peak, an adduct token and a collision-energy token (5 eV bins, multi-hot, or `unknown`).
A *view* changes one of these inputs. Each view of each query spectrum is embedded with `sim67`, and a candidate's
cosine is read with one view alone, or averaged over several views in one of two ways:

- **cos-mean**: the mean over the views of the candidate's cosine to each view;
- **emb-mean**: the cosine with the normalised mean of the views' embeddings.

Either is then pooled over the molecule's spectra by the stage's own arithmetic (the archive's adduct weights).

| view | what changes |
|---|---|
| given | nothing: the stage's input |
| e_unknown | the energy token is `unknown` |
| e_minus, e_plus | every marked 5 eV bin moved one bin down or up (`unknown` stays `unknown`) |
| e_single | a spectrum with two or more energy bins: the mean of its views with each bin alone |
| top60, top40 | only the 60 or 40 most intense peaks |
| rel01, rel03 | only the peaks at or above 1 % or 3 % of the base peak |
| sqrt | the square roots of the intensities (the featuriser renormalises them to the base peak) |
| drop0 to drop7 | each peak kept with probability 0.8 (fixed seeds per draw, molecule and spectrum) |
| a_unknown | the adduct token is `unknown` |
| prec_formula | the precursor pseudo-peak at the m/z of the candidate formula's exact mass for the spectrum's adduct |

**The score.** The default set's score with the ranker's term replaced: score − b0 · cos + b · cos_view, b0 = 24.8251.
b is either held at b0, or *relative*: b0 times the ratio of the weights that the answers' conditional
log-likelihood fits to the variant's cosine and to the run's cosine on the same folds (the ranker-ensemble branch's
scaling, so that only the cosine changes). Every fit is cross-fitted: fitted on four folds pooled over the
development datasets, read on the fifth.

**The harness** ([scripts/ranker_tta.py](scripts/ranker_tta.py)) reorders the default set's library-off run of each
dataset (each molecule's first 100 with every term) and assembles the library conditions as `pipeline_readings.py`
does; its machinery is the hub-correction experiment's. The shortlist is held at the default's: only the order inside
the first 100 changes (order only). It embeds each molecule's first 100 candidates again with `sim67`. With the given
view it gives every place of the reading in the branch `pubchem-only-share`: 0 places differ over the 1,029
development molecules, the 300 of the stress sample and the 632 of the external check, and the cosines agree with the
run's within 5.4e−7. The given view's spectrum embeddings are the cosine caches' own; embedded again they
agree exactly.

The development molecules: folds 0 to 4 of Enveda natural products (168 with candidates), TIMS Bench plant standards
(17) and the molecules of Public natural products the ranker never saw (844).

## Do the views disagree?

Hardly. Spearman's rank correlation of each view's cosine with the given view's, among the shortlisted candidates of
the answer's formula (molecules with 3 or more; median over molecules). For comparison, the ranker-ensemble branch
measured the same correlation, shortlisted only, at 0.83 between sim67 and sim50, whose mean did not gain, and at 0.59
between sim67 and final30, whose mean did.

| view | Enveda natural products (166) | TIMS Bench plant standards (17) | Public natural products, never seen (793) |
|---|---:|---:|---:|
| e_unknown | 0.986 | 1.000 | not embedded |
| e_minus | 0.977 | 1.000 | 0.992 |
| e_plus | 0.964 | 1.000 | 0.990 |
| e_single (changes the 173 stepped spectra of 423) | 0.997 | 1.000 | not embedded |
| top60 | 0.982 | 0.997 | 0.998 |
| top40 | 0.951 | 0.981 | not embedded |
| rel01 | 0.943 | 0.947 | 0.981 |
| rel03 | 0.872 | 0.868 | not embedded |
| sqrt | 0.850 | 0.800 | 0.917 |
| drop0 to drop7 | 0.943 to 0.953 | 0.889 to 0.950 | 0.959 (drop0) |
| a_unknown | 0.975 | 0.976 | not embedded |
| prec_formula | 0.999 | 0.999 | not embedded |

TIMS Bench plant standards states no energy, so the energy views do not change it. Every view but two is at 0.94 or
more on Enveda natural products and at 0.96 or more on Public natural products. The two that differ more, the square
root (0.85) and the 3 % threshold (0.87), are worse alone (below). The model is robust to these changes of its input,
so averaging over them has little to average. The precursor recomputed from the candidate formula (a median of 4 ppm
from the given precursor) changes nothing (0.999).

## The development folds

Folds 0 to 4, MRR@25 paired by molecule against the default set, 95 % bootstrap interval, cross-fitted b relative to
sim67's (the cosine-mean unless named). "No reference" hides every reference spectrum of the molecule; "board-like"
hides the twins. Embedding ran at about 3 spectra a second per process on the shared machine, so every view was
embedded for Enveda natural products and TIMS Bench plant standards (185 molecules, 467 spectra), and only `sqrt`,
`rel01`, `top60` and `drop0` for Public natural products' never-seen molecules (2,148 spectra).

**Each view alone** (Enveda natural products and TIMS Bench plant standards; TIMS Bench moves by at most one place):

| view alone | Enveda, no reference | Enveda, board-like |
|---|---|---|
| e_unknown | −0.0011 [−0.0101, +0.0084] | −0.0009 [−0.0099, +0.0087] |
| e_minus | +0.0011 [−0.0074, +0.0102] | +0.0004 [−0.0083, +0.0094] |
| e_plus | +0.0029 [−0.0120, +0.0177] | +0.0038 [−0.0061, +0.0152] |
| e_single | +0.0003 [−0.0012, +0.0017] | +0.0000 [−0.0015, +0.0015] |
| top60 | −0.0041 [−0.0209, +0.0111] | +0.0073 [−0.0006, +0.0180] |
| top40 | −0.0103 [−0.0284, +0.0067] | −0.0034 [−0.0152, +0.0068] |
| rel01 | −0.0043 [−0.0188, +0.0099] | +0.0024 [−0.0077, +0.0134] |
| rel03 (dropped) | −0.0171 [−0.0364, +0.0010] | +0.0011 [−0.0096, +0.0123] |
| sqrt | −0.0137 [−0.0334, +0.0076] | −0.0034 [−0.0174, +0.0108] |
| drop0 | +0.0046 [−0.0024, +0.0134] | +0.0059 [+0.0001, +0.0138] |
| a_unknown (dropped) | −0.0090 [−0.0256, +0.0065] | −0.0033 [−0.0161, +0.0076] |
| prec_formula (dropped: the same as given) | +0.0011 [+0.0000, +0.0032] | +0.0011 [+0.0000, +0.0032] |

**Sets read on Enveda natural products and TIMS Bench plant standards only** (pooled over the two):

| set | pooled, no reference | pooled, board-like |
|---|---|---|
| energy (given, −1, +1) | +0.0045 [−0.0022, +0.0138] | +0.0049 [−0.0015, +0.0136] |
| energy (given, unknown, −1, +1) | +0.0013 [−0.0084, +0.0116] | +0.0018 [−0.0076, +0.0117] |
| energy (given, single bins) | −0.0000 [−0.0012, +0.0009] | −0.0002 [−0.0014, +0.0006] |
| peaks (100, 60, 40, 1 %, 3 %) | +0.0003 [−0.0121, +0.0129] | +0.0036 [−0.0061, +0.0136] |
| dropout (given + 8 draws) | +0.0054 [−0.0039, +0.0157] | +0.0019 [−0.0064, +0.0104] |
| adduct (given, unknown) | −0.0086 [−0.0220, +0.0050] | −0.0041 [−0.0148, +0.0054] |
| every view but the formula precursor (19) | +0.0037 [−0.0058, +0.0138] | +0.0031 [−0.0063, +0.0132] |

**The candidate sets, on all three development datasets** (1,029 molecules):

| set | b (by fold) | pooled, no reference | pooled, board-like | Enveda, board-like | Public NP never seen, no reference | Public NP never seen, board-like |
|---|---|---|---|---|---|---|
| peaks (given, top60, rel01) | 25.08 to 25.36 | +0.0002 [−0.0038, +0.0041] | +0.0002 [−0.0028, +0.0032] | +0.0074 [+0.0004, +0.0168] | −0.0002 [−0.0046, +0.0042] | −0.0012 [−0.0044, +0.0019] |
| **peaks and square root (given, top60, rel01, sqrt): chosen** | 25.86 to 26.34 | +0.0026 [−0.0011, +0.0068] | +0.0026 [−0.0005, +0.0061] | +0.0094 [−0.0004, +0.0217] | +0.0021 [−0.0017, +0.0063] | +0.0013 [−0.0018, +0.0047] |
| the same, emb-mean | 25.43 to 25.89 | +0.0021 [−0.0017, +0.0064] | +0.0023 [−0.0008, +0.0058] | +0.0094 | +0.0015 | +0.0009 |
| the same, b held at b0 | 24.83 | +0.0028 [−0.0014, +0.0074] | +0.0025 [−0.0006, +0.0058] | +0.0063 | +0.0036 | +0.0018 |
| square root (given, sqrt) | 25.92 to 26.58 | +0.0018 [−0.0028, +0.0066] | −0.0000 [−0.0033, +0.0034] | +0.0033 [−0.0033, +0.0132] | +0.0005 [−0.0043, +0.0054] | −0.0007 [−0.0042, +0.0029] |
| dropout (given, drop0) | 24.05 to 24.48 | −0.0015 [−0.0057, +0.0027] | −0.0005 [−0.0038, +0.0028] | +0.0058 [+0.0000, +0.0137] | −0.0026 [−0.0073, +0.0021] | −0.0018 [−0.0058, +0.0019] |
| peaks, square root and dropout | 25.57 to 26.03 | +0.0025 [−0.0016, +0.0070] | +0.0019 [−0.0013, +0.0055] | +0.0096 [−0.0002, +0.0217] | +0.0017 [−0.0026, +0.0067] | +0.0004 [−0.0030, +0.0040] |

Enveda natural products, the closest set to the hidden test, gains up to +0.009 board-like under several sets, inside
its noise of ±0.012; Public natural products' 844 never-seen molecules move by less than 0.004. The emb-mean and the
cos-mean read the same, and holding b at b0 reads the same as the relative b: the cosine's spread barely changes.

**The rule**, written into the record before any reading of the stress set or of the external check (and amended,
also before, when the energy views of Public natural products could not be embedded in the time): choose the
candidate set with the highest pooled board-like difference; propose a set of weights only if it gains at least
+0.005 pooled under both no reference and board-like with the no-reference interval above 0, Enveda natural products
board-like does not lose, and the stress guard loses no more than 0.01 on either class. The chosen set, peaks and
square root with the cosine-mean (b = 26.09 relative, fitted on all five folds), gains +0.0026 on both: below the
rule's +0.005, so no set of weights is proposed. It was read once on the stress guard and the external check for the
record.

**The energy views of Public natural products**, embedded after the external check had been read (they were not
ready before it, so the energy set was not a candidate): the set energy (given, −1, +1), cos-mean, b relative, on all
three development datasets gains +0.0008 [−0.0021, +0.0039] under no reference and +0.0025 [+0.0002, +0.0050]
board-like (Enveda natural products +0.0064 board-like, Public natural products never seen +0.0017). Had it been a
candidate, the rule's tie-break (within 0.001 of the best, fewer views) would have chosen it over the peaks and square
root (+0.0026), and it too would have stayed below the +0.005 needed to propose a set. It cannot be read on CASMI 2022
transfer, which states no energy (every view equals the given one there); it was not read on the external check.

## The guard and the external check (read once)

**The stress guard**, read before the external check: GNPS timsTOF stress, never seen by the ranker, folds 0 to 4, the
ranker-ensemble branch's sample (150 PubChem-only and 150 annotated answers, seed 0), the chosen set at b = 26.09:

| GNPS timsTOF stress, never seen | n | board-like | no reference | hit@25 board-like |
|---|---:|---|---|---|
| every answer | 300 | −0.0005 [−0.0019, +0.0003] | −0.0052 [−0.0113, −0.0007] | 0.673 → 0.673 |
| annotated answers | 150 | −0.0013 [−0.0041, +0.0004] | −0.0051 [−0.0140, +0.0006] | 0.420 → 0.420 |
| PubChem-only answers | 150 | +0.0002 [−0.0001, +0.0006] | −0.0053 [−0.0138, +0.0004] | 0.927 → 0.927 |

No warning by the rule (no loss beyond 0.01 board-like).

**The external check**, board-like (twins hidden), paired by molecule against the default set, order only:

| CASMI 2022 transfer | n | default | chosen set | difference | hit@25 |
|---|---:|---:|---:|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3767 | −0.0017 [−0.0099, +0.0043] | 0.802 → 0.808 |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2642 | −0.0030 [−0.0094, +0.0016] | 0.577 → 0.572 |
| the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3161 | −0.0024 [−0.0073, +0.0016] | 0.681 → 0.681 |
| whole dataset | 468 | 0.4132 | 0.4113 | −0.0019 [−0.0057, +0.0013] | 0.720 → 0.720 |
| CASMI 2017, whole dataset | 164 | 0.7082 | 0.7093 | +0.0011 [−0.0074, +0.0068] | 0.933 → 0.933 |

CASMI 2022 transfer and the stress set state no collision energy, so the energy views could not have moved them; the
chosen set holds none. The forecast by the protocol's rule (the board has moved by 0.26 to 0.57 of the key row's
gain): 0.408 to 0.409 against 0.409, no change. The manager's regression over the ten scored pipelines (0.44 ×
key-row change + 0.63 × PubChem-only-row change; not the repository's rule): −0.003.

Not done, because no set gained on development: the re-shortlisted reading (the stage run with the variant's cosine
choosing the shortlist), and whether the views add to the mean of three checkpoints.

## Cost

A view is not cheap. The spectrum encoder is DreaMS's transformer over 101 rows: on the public test file its 1,213
spectra took 111.6 s on this box with 4 torch threads (`dry_run_tier1.json`), about 92 ms a spectrum, against 0.08 ms
for a candidate's structure; the spectra are 28 % of one checkpoint's cosine time (403 s here, 1,380 s on Kaggle). One
more view of every spectrum is then about 112 s here and, scaled by Kaggle's 3.4, about 380 s on Kaggle for the
public test file and about 470 s for 1,500 hidden spectra (estimated, not measured). A view that leaves a spectrum's
model input unchanged needs no new embedding (top 60 for a spectrum of 60 peaks or fewer; every energy view for a
spectrum without a stated energy), so the cost depends on the spectra. The set peaks and square root (three more
views) needed 2.3 views' worth of new embeddings for Enveda natural products (241, 323 and 423 of its 423 spectra)
and 1.7 for CASMI 2022 transfer (260, 659 and 1,384 of 1,384): for 1,500 hidden spectra about 800 to 1,100 s more
on Kaggle (estimated, not measured), as much as one more checkpoint of the ranker ensemble (about 1,000 s). Nothing
ships: no set is proposed.
Embedding cannot be cut by trimming the padding rows: the encoder's output moves by up to 0.047 when the batch is cut
to its longest spectrum, so every view was embedded at the full 101 rows, as the stage does.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py vectors --datasets enveda_natural_products timsbench_plant_standards public_natural_products casmi2022_transfer casmi2017 gnps_timstof_stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py views --datasets enveda_natural_products timsbench_plant_standards
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py views --datasets public_natural_products --views sqrt,rel01,top60,drop0
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py views --datasets casmi2022_transfer casmi2017 gnps_timstof_stress --views sqrt,rel01,top60
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py development --datasets enveda_natural_products timsbench_plant_standards --correlations --extra '{"dropout (given + 8 draws)": [...], "all (every view but the formula precursor)": [...]}'
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py development --correlations --sets --extra-only --extra '{"peaks (given, top 60, 1 %)": ["given", "top60", "rel01"], ...}'
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py choose --variant "peaks and square root (given, top 60, 1 %, sqrt) [cos-mean, b relative]" --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py external
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py tables

The exact sets of the two `development` runs are in the record (`variants`, each with its views and datasets).
The runs read: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share` (view
`up_to_3_spectra`), the default set's library-off runs and formula-only's library runs; the cosine caches
`build/evaluation_cosines/sim67/` of the main checkout; the stress sample of the ranker-ensemble branch
(`build/ranker_ensemble/subsets/gnps_timstof_stress/molecules.txt` in its checkout). The embeddings are in this
checkout's `build/isomer_rank/tta/`. The record: [ranker_tta.json](ranker_tta.json).
