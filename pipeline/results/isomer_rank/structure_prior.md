# Priors on the candidate's structure and documentation, on the default set (17 November 2026)

Branch `exp-structure-prior`. The question: does natural-product-likeness (RDKit Contrib `NP_Score`), the
synthetic-accessibility score (Contrib `SA_Score`) or the organism prior (the annotated class's share spread in
proportion to 1 + `n_taxa`) improve the default set of weights, `ranker-glacier-fragments-analogues`? The archive's
structure columns (`poolstruct`) took its pipeline from 0.387 to 0.404 on the public board, and the organism prior
read +0.020 [-0.005, +0.046] on CASMI 2022 transfer's key row on a set without GLACIER's term
([organism_prior_test.md](organism_prior_test.md)). Neither had been read on the default set.

Written by [`scripts/structure_prior.py`](scripts/structure_prior.py) (records: [structure_prior.json](structure_prior.json), the follow-up [structure_prior_followup.json](structure_prior_followup.json)); the columns by
[`pipeline/isomer_rank/structure_prior.py`](../../isomer_rank/structure_prior.py).

## How it was measured

- **The baseline** is the default set's library-off runs of the reading of branch `pubchem-only-share` (its
  per_molecule.csv is the baseline, molecule by molecule). The harness reproduces the default's board-like places
  exactly on every molecule of the five datasets read (0 differ).
- **The harness re-ranks inside the default's kept 100 only.** A new term moves the kept candidates among themselves
  (both classes and every formula of the kept list); it cannot bring in a candidate the default placed after 100, and
  it does not re-shortlist: GLACIER's, the fragment and the analogue terms stay on the candidates that had them. The
  answer is in the kept 100 for 98.8 % of Enveda natural products, 100 % of TIMS Bench plant standards, 94.5 % of
  Public natural products' never-seen molecules, 82.9 % of CASMI 2022 transfer and 96.9 % of CASMI 2017.
- **Board-like**: the twins hidden (formula-only's library hits under that condition first, then the order), an
  unreachable answer counts 0, MRR@25; 95 % bootstrap intervals over molecules, 2,000 resamples.
- **The terms**: NP-likeness and the SA score of each kept candidate's SMILES (every kept SMILES scored; none failed),
  added to the score times a weight; the organism prior replaces the class term's equal division inside each class by
  a division in proportion to (1 + n_taxa)^w over every candidate of the molecule (the stage's `score.class_term`
  with `spread`), w = 1 as recorded and 0.5 tabled.
- **The fit**: the conditional log-likelihood of the answer among its molecule's kept candidates (softmax), the
  default's score a fixed offset, L2 1e-4, library off. The development molecules: folds 0 to 4 that the ranker never
  saw, Enveda natural products (168), TIMS Bench plant standards (17), Public natural products (844): 1,029. Each
  held-out fold is read with weights fitted on the other four.
- **The documentation mix.** The fit molecules' answers have PubMed-record strata 0: 10 %, 1-9: 32 %, 10-99: 21 %,
  100+: 38 %; CASMI 2022 transfer's answers 58 %, 26 %, 7 %, 10 % (a composition fact of the
  [reading](../evaluation/readings/pubchem-only-share/pipeline_readings.md)). The `mix` fits weight each molecule by
  the ratio of the two shares; the last column below weights each molecule's gain the same way. The fit molecules hold
  **one** PubChem-only answer among 1,029.

## The development reading (folds 0 to 4, cross-fitted)

Board-like MRR@25, the variant minus the default, paired by molecule.

| variant | weighting | weights (all folds) | Enveda natural products | TIMS Bench plant standards | Public natural products, never seen | pooled | weighted to CASMI 2022's mix |
|---|---|---|---|---|---|---|---|
| (a) w_np · NP-likeness | flat | np +1.070 | +0.0107 [+0.0019, +0.0215] (9 up, 2 down) | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | +0.0040 [-0.0026, +0.0106] (66 up, 52 down) | +0.0050 [-0.0005, +0.0106] (75 up, 54 down) | +0.0023 |
| (a) w_np · NP-likeness | mix | np +0.691 | +0.0074 [+0.0002, +0.0168] (8 up, 2 down) | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | +0.0047 [-0.0010, +0.0103] (58 up, 36 down) | +0.0050 [+0.0001, +0.0097] (66 up, 38 down) | +0.0022 |
| (b) w_sa · SA score | flat | sa +0.599 | +0.0036 [-0.0009, +0.0108] (3 up, 3 down) | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | +0.0016 [-0.0027, +0.0063] (37 up, 42 down) | +0.0019 [-0.0018, +0.0058] (40 up, 45 down) | +0.0016 |
| (b) w_sa · SA score | mix | sa +0.590 | +0.0036 [-0.0008, +0.0108] (3 up, 3 down) | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | +0.0015 [-0.0029, +0.0059] (36 up, 43 down) | +0.0018 [-0.0019, +0.0056] (39 up, 46 down) | +0.0017 |
| (c) both | flat | np +1.054, sa +0.025 | +0.0107 [+0.0017, +0.0221] (9 up, 2 down) | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | +0.0037 [-0.0030, +0.0103] (66 up, 54 down) | +0.0048 [-0.0008, +0.0103] (75 up, 56 down) | +0.0021 |
| (c) both | mix | np +0.469, sa +0.328 | +0.0061 [+0.0005, +0.0139] (8 up, 3 down) | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | +0.0024 [-0.0028, +0.0078] (51 up, 47 down) | +0.0030 [-0.0014, +0.0076] (59 up, 50 down) | +0.0014 |
| (d) both, PubChem-only class only | flat | np_pub -0.234, sa_pub -5.527 | +0.0010 [+0.0000, +0.0029] (3 up, 0 down) | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | +0.0045 [+0.0017, +0.0078] (32 up, 0 down) | +0.0038 [+0.0016, +0.0066] (35 up, 0 down) | +0.0028 |
| (d) both, PubChem-only class only | mix | np_pub -0.195, sa_pub -3.198 | +0.0010 [+0.0000, +0.0026] (3 up, 0 down) | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | +0.0045 [+0.0018, +0.0078] (32 up, 0 down) | +0.0038 [+0.0016, +0.0066] (35 up, 0 down) | +0.0028 |
| (e) the organism prior as recorded (exponent 1) | flat | none fitted | +0.0274 [+0.0099, +0.0488] (16 up, 1 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0204 [+0.0090, +0.0309] (121 up, 67 down) | +0.0222 [+0.0124, +0.0326] (139 up, 68 down) | -0.0085 |
| (e) the organism prior as recorded (exponent 1) | mix | none fitted | +0.0274 [+0.0097, +0.0483] (16 up, 1 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0204 [+0.0093, +0.0319] (121 up, 67 down) | +0.0222 [+0.0129, +0.0324] (139 up, 68 down) | -0.0085 |
| (f) organism + (a) | flat | np +0.887 | +0.0319 [+0.0118, +0.0538] (17 up, 1 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0253 [+0.0139, +0.0371] (133 up, 68 down) | +0.0269 [+0.0171, +0.0370] (152 up, 69 down) | -0.0066 |
| (f) organism + (a) | mix | np +0.620 | +0.0289 [+0.0107, +0.0515] (16 up, 1 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0262 [+0.0146, +0.0376] (130 up, 65 down) | +0.0272 [+0.0170, +0.0377] (148 up, 66 down) | -0.0064 |
| (f) organism + (c) | flat | np +0.539, sa +0.503 | +0.0307 [+0.0123, +0.0515] (17 up, 1 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0239 [+0.0124, +0.0348] (131 up, 66 down) | +0.0256 [+0.0161, +0.0357] (150 up, 67 down) | -0.0069 |
| (f) organism + (c) | mix | np +0.175, sa +0.621 | +0.0271 [+0.0087, +0.0486] (16 up, 1 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0250 [+0.0142, +0.0356] (130 up, 67 down) | +0.0259 [+0.0167, +0.0363] (148 up, 68 down) | -0.0071 |
| (f) organism + (d) | flat | np_pub -0.209, sa_pub -5.223 | +0.0288 [+0.0105, +0.0501] (16 up, 1 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0253 [+0.0146, +0.0364] (132 up, 63 down) | +0.0264 [+0.0169, +0.0362] (150 up, 64 down) | -0.0051 |
| (f) organism + (d) | mix | np_pub -0.199, sa_pub -3.151 | +0.0288 [+0.0104, +0.0496] (16 up, 1 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0252 [+0.0140, +0.0367] (131 up, 63 down) | +0.0264 [+0.0165, +0.0364] (149 up, 64 down) | -0.0051 |
| organism, exponent 0.5 | flat | none fitted | +0.0203 [+0.0077, +0.0356] (13 up, 0 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0174 [+0.0091, +0.0265] (109 up, 41 down) | +0.0186 [+0.0108, +0.0264] (124 up, 41 down) | -0.0040 |
| organism, exponent 0.5 | mix | none fitted | +0.0203 [+0.0075, +0.0351] (13 up, 0 down) | +0.0588 [+0.0000, +0.1471] (2 up, 0 down) | +0.0174 [+0.0089, +0.0260] (109 up, 41 down) | +0.0186 [+0.0111, +0.0261] (124 up, 41 down) | -0.0040 |
| organism 0.5 + (c) | flat | np +0.736, sa +0.297 | +0.0274 [+0.0127, +0.0460] (16 up, 0 down) | +0.0882 [+0.0000, +0.1765] (3 up, 0 down) | +0.0191 [+0.0101, +0.0282] (119 up, 47 down) | +0.0216 [+0.0133, +0.0299] (138 up, 47 down) | -0.0014 |
| organism 0.5 + (c) | mix | np +0.298, sa +0.460 | +0.0238 [+0.0092, +0.0422] (14 up, 0 down) | +0.0882 [+0.0294, +0.1765] (3 up, 0 down) | +0.0195 [+0.0106, +0.0284] (114 up, 48 down) | +0.0213 [+0.0133, +0.0297] (131 up, 48 down) | -0.0017 |

By the answer's PubMed records (pooled development molecules, the variant's own weighting):

| variant | weighting | 0 | 1-9 | 10-99 | 100+ |
|---|---|---|---|---|---|
| (a) w_np · NP-likeness | flat | -0.0013 [-0.0059, +0.0020] (n 104) | +0.0094 [-0.0051, +0.0234] (n 324) | +0.0035 [-0.0063, +0.0127] (n 212) | +0.0039 [-0.0034, +0.0114] (n 389) |
| (a) w_np · NP-likeness | mix | -0.0012 [-0.0054, +0.0024] (n 104) | +0.0087 [-0.0025, +0.0193] (n 324) | +0.0051 [-0.0034, +0.0143] (n 212) | +0.0036 [-0.0037, +0.0108] (n 389) |
| (b) w_sa · SA score | flat | -0.0008 [-0.0028, +0.0010] (n 104) | +0.0088 [+0.0004, +0.0188] (n 324) | -0.0016 [-0.0090, +0.0056] (n 212) | -0.0011 [-0.0063, +0.0035] (n 389) |
| (b) w_sa · SA score | mix | -0.0009 [-0.0032, +0.0009] (n 104) | +0.0103 [+0.0013, +0.0206] (n 324) | -0.0019 [-0.0090, +0.0055] (n 212) | -0.0025 [-0.0071, +0.0013] (n 389) |
| (c) both | flat | -0.0016 [-0.0060, +0.0019] (n 104) | +0.0096 [-0.0038, +0.0239] (n 324) | +0.0024 [-0.0073, +0.0125] (n 212) | +0.0038 [-0.0033, +0.0112] (n 389) |
| (c) both | mix | -0.0009 [-0.0028, +0.0009] (n 104) | +0.0062 [-0.0042, +0.0178] (n 324) | +0.0045 [-0.0034, +0.0129] (n 212) | +0.0005 [-0.0054, +0.0066] (n 389) |
| (d) both, PubChem-only class only | flat | +0.0017 [+0.0002, +0.0042] (n 104) | +0.0049 [+0.0009, +0.0110] (n 324) | +0.0014 [+0.0001, +0.0032] (n 212) | +0.0049 [+0.0010, +0.0104] (n 389) |
| (d) both, PubChem-only class only | mix | +0.0017 [+0.0002, +0.0040] (n 104) | +0.0049 [+0.0009, +0.0112] (n 324) | +0.0014 [+0.0001, +0.0030] (n 212) | +0.0049 [+0.0008, +0.0105] (n 389) |
| (e) the organism prior as recorded (exponent 1) | flat | -0.0274 [-0.0522, -0.0033] (n 104) | +0.0012 [-0.0177, +0.0202] (n 324) | +0.0456 [+0.0272, +0.0664] (n 212) | +0.0402 [+0.0262, +0.0559] (n 389) |
| (e) the organism prior as recorded (exponent 1) | mix | -0.0274 [-0.0548, -0.0043] (n 104) | +0.0012 [-0.0174, +0.0198] (n 324) | +0.0456 [+0.0269, +0.0672] (n 212) | +0.0402 [+0.0253, +0.0552] (n 389) |
| (f) organism + (a) | flat | -0.0295 [-0.0562, -0.0053] (n 104) | +0.0120 [-0.0075, +0.0326] (n 324) | +0.0461 [+0.0270, +0.0696] (n 212) | +0.0440 [+0.0288, +0.0600] (n 389) |
| (f) organism + (a) | mix | -0.0296 [-0.0563, -0.0047] (n 104) | +0.0129 [-0.0066, +0.0327] (n 324) | +0.0482 [+0.0283, +0.0694] (n 212) | +0.0427 [+0.0277, +0.0585] (n 389) |
| (f) organism + (c) | flat | -0.0290 [-0.0537, -0.0055] (n 104) | +0.0115 [-0.0084, +0.0303] (n 324) | +0.0415 [+0.0211, +0.0623] (n 212) | +0.0432 [+0.0283, +0.0589] (n 389) |
| (f) organism + (c) | mix | -0.0293 [-0.0553, -0.0060] (n 104) | +0.0104 [-0.0083, +0.0284] (n 324) | +0.0467 [+0.0269, +0.0677] (n 212) | +0.0423 [+0.0272, +0.0589] (n 389) |
| (f) organism + (d) | flat | -0.0249 [-0.0526, -0.0008] (n 104) | +0.0067 [-0.0134, +0.0274] (n 324) | +0.0477 [+0.0293, +0.0701] (n 212) | +0.0449 [+0.0303, +0.0613] (n 389) |
| (f) organism + (d) | mix | -0.0249 [-0.0517, -0.0002] (n 104) | +0.0067 [-0.0132, +0.0265] (n 324) | +0.0476 [+0.0293, +0.0677] (n 212) | +0.0448 [+0.0297, +0.0616] (n 389) |
| organism, exponent 0.5 | flat | -0.0182 [-0.0351, -0.0051] (n 104) | +0.0049 [-0.0087, +0.0182] (n 324) | +0.0306 [+0.0161, +0.0467] (n 212) | +0.0334 [+0.0207, +0.0473] (n 389) |
| organism, exponent 0.5 | mix | -0.0182 [-0.0353, -0.0052] (n 104) | +0.0049 [-0.0091, +0.0182] (n 324) | +0.0306 [+0.0165, +0.0472] (n 212) | +0.0334 [+0.0208, +0.0465] (n 389) |
| organism 0.5 + (c) | flat | -0.0173 [-0.0359, -0.0026] (n 104) | +0.0127 [-0.0035, +0.0293] (n 324) | +0.0256 [+0.0115, +0.0408] (n 212) | +0.0371 [+0.0238, +0.0517] (n 389) |
| organism 0.5 + (c) | mix | -0.0174 [-0.0330, -0.0043] (n 104) | +0.0117 [-0.0044, +0.0286] (n 324) | +0.0309 [+0.0170, +0.0478] (n 212) | +0.0345 [+0.0216, +0.0491] (n 389) |

What the development folds say:

- **NP-likeness alone** gains little: +0.005 pooled, its interval touching 0; the mix fit lowers its weight from 1.07
  to 0.69 and moves the reading by nothing. The SA score alone and both together read less.
- **The organism prior** reads the largest gain, +0.022 [+0.013, +0.032] pooled, but all of it on well-documented
  answers (10-99 and 100+ PubMed records: +0.046 and +0.040). On the answers without a PubMed record it **loses**
  0.027 [-0.052, -0.003], and weighted to CASMI 2022 transfer's documentation mix it reads **-0.0085**. The hidden
  test's answers are documented like CASMI 2022 transfer's, not like the development folds'. With NP-likeness added
  the same holds (-0.0064 weighted to the mix).
- **The terms on the PubChem-only class only** (d) fit an SA weight of -5.5 (mix: -3.2): they push complex
  PubChem-only candidates down, which helps every stratum of answers that are not PubChem-only. The development
  folds hold one PubChem-only answer, so they cannot tell what the terms do to a PubChem-only answer: the fit is not
  identifiable there. It is the PubChem-only share again ([pubchem_only_share.md](pubchem_only_share.md)), by other
  means.

## The choice (written before the external check)

Rule: the hidden test's answers are documented like CASMI 2022 transfer's, so the variant with the largest
development gain **weighted to CASMI 2022 transfer's documentation mix**, leaving out the variants whose terms act on
the PubChem-only class alone (d and organism + d: not identifiable on folds holding one PubChem-only answer). That is
**(a) NP-likeness with the mix fit, w_np = 0.691** (+0.0022 weighted to the mix; (a) flat +0.0023 is the same
reading, and the mix fit is the one fitted to the target). Every organism variant reads below 0 weighted to the mix.

## The external check (read once, with the choice)

CASMI 2022 transfer and CASMI 2017, board-like MRR@25, the default set against the default set with w_np = 0.691 ·
NP-likeness on every row of its kept 100 (the harness's reading: the first reading, the one that counts). Fitted on
every development fold with the mix weighting.

Variant `a_np/mix`: weights {'np': 0.6907}, organism exponent 0.0.

| dataset | row | molecules | default | variant | paired difference [95 %] |
|---|---|---:|---:|---:|---|
| casmi2022_transfer | whole dataset | 468 | 0.4132 | 0.4201 | +0.0069 [+0.0006, +0.0134] (61 up, 27 down) |
| casmi2022_transfer | never seen, no reference left (stratum) | 373 | 0.3184 | 0.3269 | +0.0084 [+0.0008, +0.0167] (59 up, 26 down) |
| casmi2022_transfer | key row: stratum, annotated answer | 172 | 0.3784 | 0.3916 | +0.0132 [-0.0003, +0.0278] (32 up, 10 down) |
| casmi2022_transfer | stratum, PubChem-only answer | 201 | 0.2671 | 0.2715 | +0.0044 [-0.0042, +0.0130] (27 up, 16 down) |
| casmi2017 | whole dataset | 164 | 0.7082 | 0.7164 | +0.0083 [+0.0013, +0.0185] (12 up, 3 down) |
| casmi2017 | never seen, no reference left (stratum) | 20 | 0.3993 | 0.4140 | +0.0147 [+0.0022, +0.0337] (5 up, 1 down) |
| casmi2017 | key row: stratum, annotated answer | 16 | 0.3985 | 0.4043 | +0.0059 [-0.0003, +0.0134] (3 up, 1 down) |
| casmi2017 | stratum, PubChem-only answer | 4 | 0.4028 | 0.4528 | +0.0500 [+0.0000, +0.1250] (2 up, 0 down) |

**On CASMI 2022 transfer's key row** (never seen by the ranker, no reference spectrum left, annotated answer; 172
molecules) NP-likeness gains +0.013 [-0.000, +0.028] (32 up, 10 down), and on the PubChem-only answers of the same
stratum (201) +0.004 [-0.004, +0.013] (27 up, 16 down): it gains on both and loses on neither, though neither interval
clears 0. The whole stratum (373) gains +0.008 [+0.001, +0.017] and the whole dataset +0.007 [+0.001, +0.013]; CASMI
2017 +0.008 [+0.001, +0.019]. The warning of the records holds in part: the gain is small, a third of the archive's
+0.031 on CASMI 2022's new molecules (which stacked 22 structure columns in trees, on another pipeline).

**The forecast.** The public board has moved by 0.26 to 0.57 of the key row's gain: +0.003 to +0.008, from 0.409 to
0.412 to 0.416. That is under the board's noise of 0.03: one submission cannot confirm it.

**Not read on the external check**: the organism prior and every other variant. The organism prior's development
reading (a loss weighted to the hidden test's likely documentation) is why it was not chosen; its earlier reading on
CASMI 2022 transfer's key row (+0.020, on a set without GLACIER's term) is a row of annotated answers, the ones it
favours, and says nothing of the PubChem-only ones.

## The set in the stage

The choice gains on both rows of CASMI 2022 transfer and loses on neither, so it is made a set of the stage:
**`ranker-glacier-fragments-analogues-nplike`**, a new file in `pipeline/isomer_rank/weight_sets/` written by
`scripts/structure_prior.py write-set` from [the record](structure_prior.json): the default set's block entry for entry
and np = 0.6907. The default set, its file and its output are unchanged.

- **The scorer `np`** ([`structure_prior.py`](../../isomer_rank/structure_prior.py), `term`; the stage, after the
  shortlist scorers): np times the natural-product-likeness of each shortlisted candidate (the first 100 by the
  ranker's score), added to the prior once the shortlist is drawn, so the shortlist does not move; 0 on every other
  row. It is written in the `prior` column and the `score` (ranked/v4 unchanged), and the record holds
  `config.natural_product_likeness`. A weights file can carry a column `np`.
- **The harness applied the term to every row of the kept 100; the stage applies it to the shortlisted rows.** On all
  five datasets the stage's board-like place equals the harness's on every molecule (0 differ), so the stage's reading
  is the harness's. The default set through the changed stage writes the baseline's `ranked.parquet` unchanged on
  Enveda natural products (every row and value).
- The stage end to end, library off, on the baseline's candidates, cosine caches and GLACIER's stores (the weight
  fitted on every development fold, so the development rows are in-sample for its one number):

| dataset | molecules | default | the set | paired difference [95 %] | stage seconds (5 processes) | NP-likeness: rows, seconds |
|---|---:|---:|---:|---|---:|---|
| Enveda natural products | 168 | 0.8304 | 0.8378 | +0.0074 [+0.0004, +0.0172] (8 up, 2 down) | 87.4 | 17,045, 4.2 s |
| TIMS Bench plant standards | 17 | 0.8824 | 0.8824 | +0.0000 [+0.0000, +0.0000] (0 up, 0 down) | 17.6 | 1,700, 0.8 s |
| Public natural products, never seen (folds 0 to 4) | 844 | 0.6631 | 0.6673 | +0.0042 [-0.0014, +0.0099] (59 up, 39 down) | 386.5 | 332,024, 35.1 s |
| CASMI 2022 transfer | 468 | 0.4132 | 0.4201 | +0.0069 [+0.0007, +0.0136] (61 up, 27 down) | 99.5 | 46,102, 10.8 s |
| CASMI 2017 | 164 | 0.7082 | 0.7164 | +0.0083 [+0.0015, +0.0181] (12 up, 3 down) | 51.8 | 16,300, 4.1 s |

(These NP seconds computed the SA score too; the stage now computes NP-likeness alone.)

## The cost on Kaggle

- **Files**: none new. The NP model (`rdkit/Contrib/NP_Score/publicnp.model.gz`) is inside RDKit's wheel, which the
  ranker's dataset already ships (`rdkit-2026.3.3`, checked in the cp312 wheel). The code ships
  `structure_prior.py` and the set's file in `code.zip` as it ships every module and set.
- **Time**, measured on this (shared, loaded) box: NP-likeness alone costs 0.35 ms per SMILES on one process and 0.14
  ms per SMILES of wall time on four (pool start included). For 400 molecules:

| candidates scored | SMILES (400 molecules) | 1 process | 4 processes |
|---|---:|---:|---:|
| the shortlist (the set as built: at most 100 per molecule) | 40,000 | 14 s | 6 s |
| the first 300 per molecule | 120,000 | 42 s | 17 s |
| every candidate (Enveda natural products' mean, 4,600 per molecule) | 1,840,000 | 650 s | 260 s |

  The Kaggle CPU was not timed (not measured); scale by its speed against this box's.

## What this does not settle

- **Re-shortlisting.** The term moves the candidates among the shortlist only. NP-likeness in the prior of every
  candidate, before the shortlist is drawn, would change which candidates get GLACIER's, the fragment and the analogue
  terms; it was not read (it needs GLACIER's simulations of the new shortlisted structures and NP-likeness of every
  candidate: about 260 s on four processes for 400 molecules).
- **The board.** The forecast, +0.003 to +0.008, is under the board's noise; a submission of this set alone cannot be
  told from the default's on the board.
- **The organism prior** was not read on the external check (it was not chosen). On the development folds it is a
  documentation prior: it helps the answers with many PubMed records and hurts those with none.
- **NP-likeness or SA on the PubChem-only class alone** cannot be fitted on these development folds (one PubChem-only
  answer); GNPS timsTOF stress holds many but is a stress set that is not fitted on.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py prepare --processes 5   # the tables (40 s)
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py develop                 # the development reading
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py external --variant a_np --weighting mix   # once
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py stage --datasets enveda_natural_products timsbench_plant_standards public_natural_products casmi2022_transfer casmi2017
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py record && .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py write-set

The baseline is the reading of branch `pubchem-only-share` (its runs under
`/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share/`; `--runs` names another).

# Follow-up (17 November 2026, afternoon): the class-share form and a weight for the PubChem-only class

The manager asked for two ways to make the prior stronger: a weight for the PubChem-only class fitted on development,
and the class-share form, which divides each class's share among its candidates in proportion to exp(w_class · NP):

    prior(c) = log(share of c's class) + w_class · NP(c) − log(sum over the molecule's candidates of that class of exp(w_class · NP)) + λ · pop(c)

The classes keep their shares (2/3 and 1/3) exactly. The stage computes it with `score.class_term`'s spread
(`structure_prior.share_spread`), for every candidate: NP-likeness of every candidate was computed for the development
molecules, the guard's (a sample of up to 300 per molecule and class, each standing for its share of the class) and the
external datasets'.

## The weights

- **w_annotated** is fitted inside the annotated class: the answer against its molecule's annotated kept candidates,
  the default's score the offset (the class term cancels).
- **w_pubchem_only** is fitted on comparisons of each development answer against its molecule's PubChem-only
  candidates only, the class term dropped. **The assumption: PubChem-only natural-product answers look like annotated
  ones in NP-likeness.** With the default's score as offset (the kept candidates): **w_pubchem_only = 2.47**; without
  any offset, against every PubChem-only candidate of the molecule: 2.09. Natural-product-likeness separates a natural
  product from the PubChem-only crowd strongly; with the spectral score known, a little more strongly.
- **One weight** for both classes, fitted on the whole kept list in the class-share form: 0.16.
- Fitted on every development fold with the mix weighting: w_annotated 0.565, w_pubchem_only 2.466; across the held-out
  folds w_pubchem_only lies between 2.36 and 2.59.

**The check of the assumption** (a property of the answers' structures, no rank read):

| structures | n | NP-likeness: 10 % | 25 % | median | 75 % | 90 % | share above 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| development answers (never seen, folds 0 to 4) | 1,029 | 0.32 | 0.96 | 1.71 | 2.25 | 2.82 | 0.741 |
| CASMI 2022 transfer, stratum, PubChem-only answers (201) | 201 | 0.45 | 1.18 | 1.97 | 2.47 | 2.85 | 0.806 |
| CASMI 2022 transfer, stratum, annotated answers (172) | 172 | 0.81 | 1.21 | 2.05 | 2.68 | 3.05 | 0.826 |
| CASMI 2022 transfer, every PubChem-only answer | 218 | -0.25 | 0.96 | 1.88 | 2.43 | 2.83 | 0.743 |
| development molecules' PubChem-only candidates | 4,609,938 | -1.84 | -1.4 | -0.78 | -0.05 | 0.67 | 0.065 |
| development molecules' annotated candidates | 124,609 | -0.64 | 0.43 | 1.63 | 2.61 | 3.14 | 0.653 |

CASMI 2022 transfer's PubChem-only answers of the stratum are as natural-product-like as the development answers
(median 1.97 against 1.71; 81 % against 74 % above 1), and far more than the PubChem-only candidates they compete with
(median −0.78; 6.5 % above 1). The assumption holds for those answers.

## The development reading of the forms (after the shortlist: the kept 100 re-ranked; cross-fitted, mix weighting)

| form | pooled (1,029 molecules) | weighted to CASMI 2022's mix | Enveda natural products | Public natural products, never seen | answers with 0 PubMed records | 100+ |
|---|---|---:|---|---|---|---|
| (A) the recorded set: w_np · NP added, one weight, after the shortlist | +0.0050 [+0.0005, +0.0099] (66 up, 38 down) | +0.0022 | +0.0074 [+0.0001, +0.0174] (8 up, 2 down) | +0.0047 [-0.0007, +0.0103] (58 up, 36 down) | -0.0012 [-0.0055, +0.0023] (5 up, 7 down) | +0.0036 [-0.0035, +0.0108] (20 up, 9 down) |
| class-share form, one weight, after the shortlist | +0.0011 [-0.0006, +0.0030] (26 up, 17 down) | +0.0001 | +0.0032 [+0.0000, +0.0092] (4 up, 0 down) | +0.0007 [-0.0010, +0.0026] (22 up, 17 down) | -0.0001 [-0.0005, +0.0003] (2 up, 3 down) | +0.0020 [+0.0001, +0.0053] (11 up, 4 down) |
| (B) class-share form, two weights, after the shortlist | -0.0027 [-0.0081, +0.0027] (49 up, 79 down) | -0.0050 | -0.0023 [-0.0120, +0.0074] (5 up, 7 down) | -0.0029 [-0.0096, +0.0035] (44 up, 72 down) | -0.0053 [-0.0112, -0.0001] (5 up, 13 down) | +0.0008 [-0.0087, +0.0099] (15 up, 16 down) |
| class-share form, two weights, w_pubchem_only fitted without the offset | -0.0018 [-0.0075, +0.0034] (46 up, 77 down) | -0.0074 | +0.0009 [-0.0054, +0.0088] (4 up, 6 down) | -0.0023 [-0.0087, +0.0042] (42 up, 71 down) | -0.0102 [-0.0231, -0.0015] (4 up, 14 down) | +0.0034 [-0.0051, +0.0119] (15 up, 14 down) |

TIMS Bench plant standards: no molecule moves under any form.

**The guard** (GNPS timsTOF stress, never seen, folds 0 to 4; read with the weights fitted on every development fold;
its PubChem-only answers are mostly synthetic products; information, not a veto):

| form | annotated answers (1,841) | PubChem-only answers (500) |
|---|---|---|
| (A) the recorded set: w_np · NP added, one weight, after the shortlist | +0.0003 [-0.0010, +0.0017] (19 up, 20 down) | +0.0016 [-0.0034, +0.0071] (20 up, 13 down) |
| class-share form, one weight, after the shortlist | -0.0004 [-0.0013, +0.0002] (9 up, 7 down) | +0.0037 [+0.0003, +0.0082] (13 up, 3 down) |
| (B) class-share form, two weights, after the shortlist | -0.0004 [-0.0022, +0.0015] (22 up, 29 down) | -0.0008 [-0.0092, +0.0077] (24 up, 22 down) |
| class-share form, two weights, w_pubchem_only fitted without the offset | -0.0002 [-0.0017, +0.0015] (19 up, 28 down) | -0.0005 [-0.0084, +0.0074] (25 up, 20 down) |

**Why the two-weight form loses on development.** With w_pubchem_only = 2.47 the PubChem-only class's third of the prior
goes to its most natural-product-like candidates. On the development folds every answer is annotated, and its strongest
PubChem-only competitors are often its own stereoisomers and close analogues deposited only in PubChem, which are as
natural-product-like as the answer: the form lifts them by up to about +5 in the score. The form trades annotated
answers for PubChem-only natural-product answers, and these folds hold one PubChem-only answer, so they can show only
the cost.

## The choice between the forms (written before the second external reading)

Rule (the manager's): choose among (A) the recorded set, one weight after the shortlist; (B) the class-share form with
two weights after the shortlist; (C) the same before the shortlist, by the pooled development reading, ties (within
0.002) to the simpler, A before B before C. (C) is read with the stage end to end, its two weights fitted on every
development fold (in-sample), on the development datasets the stage could run in the time.

**(C), the class-share form with two weights before the shortlist**, read with the stage end to end: on Enveda natural
products 0.8304 → 0.8274, −0.0030 [−0.0127, +0.0067] (3 up, 9 down), where (A) reads +0.0074; on TIMS Bench plant
standards no molecule moves. Drawing the shortlist with the form changed about 14 % of Enveda's shortlisted structures
(2,364 new ones for GLACIER to simulate, 0.14 s each on this box: 336 s), and the share of annotated answers inside the
shortlist went from 0.988 to 0.982 (167 molecules; the one PubChem-only answer stays in). Public natural products could
not be read in the time (about 46,000 new structures to simulate, near two hours); it is not read.

**The choice: (A), the recorded set** `ranker-glacier-fragments-analogues-nplike`. It reads +0.0050 pooled against
−0.0027 for (B), and (C) loses where it was read. No second set is written. The second external reading below is (A)'s,
with hit@25 and the share of answers inside the shortlist added (the shortlist is the default's: (A) does not move it).

## The second external reading (disclosed), with the chosen set (A)

Read once more with (A) because the follow-up asks for hit@25 and the share of answers inside the shortlist beside the
rows; the paired MRR differences are the first reading's (the bootstrap intervals differ in the last digit).

| dataset | row | molecules | MRR@25 default → set | paired difference [95 %] | hit@25 default → set | answer in the shortlist (default's) |
|---|---|---:|---|---|---|---:|
| casmi2022_transfer | whole dataset | 468 | 0.4132 → 0.4201 | +0.0069 [+0.0006, +0.0134] (61 up, 27 down) | 0.720 → 0.724 | 0.823 |
| casmi2022_transfer | never seen, no reference left (stratum) | 373 | 0.3184 → 0.3269 | +0.0084 [+0.0004, +0.0165] (59 up, 26 down) | 0.681 → 0.686 | 0.796 |
| casmi2022_transfer | key row: stratum, annotated answer | 172 | 0.3784 → 0.3916 | +0.0132 [-0.0008, +0.0278] (32 up, 10 down) | 0.802 → 0.802 | 0.889 |
| casmi2022_transfer | stratum, PubChem-only answer | 201 | 0.2671 → 0.2715 | +0.0044 [-0.0042, +0.0129] (27 up, 16 down) | 0.577 → 0.587 | 0.716 |
| casmi2017 | whole dataset | 164 | 0.7082 → 0.7164 | +0.0083 [+0.0014, +0.0181] (12 up, 3 down) | 0.933 → 0.933 | 0.963 |
| casmi2017 | never seen, no reference left (stratum) | 20 | 0.3993 → 0.4140 | +0.0147 [+0.0024, +0.0324] (5 up, 1 down) | 0.900 → 0.900 | 0.950 |
| casmi2017 | key row: stratum, annotated answer | 16 | 0.3985 → 0.4043 | +0.0059 [-0.0003, +0.0139] (3 up, 1 down) | 0.875 → 0.875 | 0.938 |
| casmi2017 | stratum, PubChem-only answer | 4 | 0.4028 → 0.4528 | +0.0500 [+0.0000, +0.1250] (2 up, 0 down) | 1.000 → 1.000 | 1.000 |

The forecast is unchanged: +0.003 to +0.008, 0.412 to 0.416. 28 % of the PubChem-only row's answers are outside the
shortlist (0.716 inside), which (A) cannot reach.

## Information only: the class-share form (B) on the external datasets (a third reading, not a choice)

**Disclosed:** after the choice of (A) was committed, (B) was also read on CASMI 2022 transfer and CASMI 2017, with the
weights fitted on every development fold (w_annotated 0.565, w_pubchem_only 2.47), and the shortlist the form would draw
before the shortlist was counted. Why: the development folds hold one PubChem-only answer, so they can show only (B)'s
cost, and the question of this follow-up is what the form does to PubChem-only natural-product answers. It changes no
choice here; adopting (B) would rest on the external check, which the protocol forbids, so it is a question for the
manager and the user, for a board probe.

| dataset | row | molecules | MRR@25 default → set | paired difference [95 %] | hit@25 default → set | answer in the shortlist (default's) |
|---|---|---:|---|---|---|---:|
| casmi2022_transfer | whole dataset | 468 | 0.4132 → 0.4366 | +0.0234 [+0.0127, +0.0347] (83 up, 39 down) | 0.720 → 0.744 | 0.823 |
| casmi2022_transfer | never seen, no reference left (stratum) | 373 | 0.3184 → 0.3481 | +0.0296 [+0.0168, +0.0439] (81 up, 36 down) | 0.681 → 0.711 | 0.796 |
| casmi2022_transfer | key row: stratum, annotated answer | 172 | 0.3784 → 0.3788 | +0.0004 [-0.0165, +0.0166] (17 up, 33 down) | 0.802 → 0.796 | 0.889 |
| casmi2022_transfer | stratum, PubChem-only answer | 201 | 0.2671 → 0.3218 | +0.0546 [+0.0366, +0.0758] (64 up, 3 down) | 0.577 → 0.637 | 0.716 |
| casmi2017 | whole dataset | 164 | 0.7082 → 0.7153 | +0.0072 [-0.0055, +0.0217] (10 up, 9 down) | 0.933 → 0.939 | 0.963 |
| casmi2017 | never seen, no reference left (stratum) | 20 | 0.3993 → 0.4577 | +0.0584 [+0.0029, +0.1383] (5 up, 3 down) | 0.900 → 0.900 | 0.950 |
| casmi2017 | key row: stratum, annotated answer | 16 | 0.3985 → 0.4002 | +0.0018 [-0.0032, +0.0092] (2 up, 3 down) | 0.875 → 0.875 | 0.938 |
| casmi2017 | stratum, PubChem-only answer | 4 | 0.4028 → 0.6875 | +0.2847 [+0.0694, +0.5347] (3 up, 0 down) | 1.000 → 1.000 | 1.000 |

The share of answers inside the shortlist, the default's and with the form before the shortlist (the development
datasets' never-seen molecules of folds 0 to 4; CASMI 2022 transfer's stratum):

| dataset | answers | molecules | default | class-share form before the shortlist |
|---|---|---:|---:|---:|
| enveda_natural_products | annotated answers | 167 | 0.988 | 0.982 |
| enveda_natural_products | PubChem-only answers | 1 | 1.000 | 1.000 |
| timsbench_plant_standards | annotated answers | 17 | 1.000 | 1.000 |
| public_natural_products | annotated answers | 844 | 0.942 | 0.941 |
| casmi2022_transfer | annotated answers | 172 | 0.889 | 0.895 |
| casmi2022_transfer | PubChem-only answers | 201 | 0.716 | 0.821 |

What (B) says: on CASMI 2022 transfer it leaves the key row flat (+0.0004 [−0.0165, +0.0166], 17 up, 33 down) and lifts
the PubChem-only answers by **+0.055 [+0.037, +0.076] (64 up, 3 down)**; the whole stratum +0.030 [+0.017, +0.044],
the whole dataset +0.023 [+0.013, +0.035]. Drawn before the shortlist, the form would bring 0.716 → 0.821 of those
answers inside the shortlist (annotated 0.890 → 0.895); that reading of MRR was not made (GLACIER's simulations of the
new structures). Its forecast by the key row's rule is about 0 on the board; the rule was built on moves that changed
annotated answers, and the board's response to PubChem-only answers is untested. A board reading of (B) would measure
how many natural-product PubChem-only answers the hidden test holds: by CASMI 2022 transfer's mix, about +0.02 to the
whole if they are as common as there, nothing if the hidden test's PubChem-only answers are synthetic (the guard's
PubChem-only answers, mostly synthetic: −0.0008 [−0.0092, +0.0077]).

**The stage runs the class-share form.** A set naming `np_annotated` and `np_pubchem_only` (and `np_before_shortlist`)
divides each class's share by `structure_prior.share_spread` in `score.prior` (every candidate's NP-likeness; 38 s for
Enveda natural products' 786,615 candidates on six processes). Run end to end after the shortlist with the development
weights (held in memory; no set file is written, since (B) was not chosen), it reads Enveda natural products 0.8304 →
0.8279 and places every molecule as the harness does (0 differ). Before the shortlist it is (C) above.

## The follow-up's cost on Kaggle

NP-likeness of every candidate (the class-share form needs it for the division): about 260 s on four processes for
400 molecules (measured rate, above; the Kaggle CPU not timed). Before the shortlist, the new shortlisted structures
cost nothing extra on Kaggle, where GLACIER simulates every shortlisted structure anyway.

Reproduce the follow-up: `structure_prior.py np-all` (every candidate's NP-likeness; `--sample 300` for the guard),
`prepare --datasets gnps_timstof_stress`, `develop2`, `answers-np`, `shortlist-share`, `stage --weights
dev-share-two-before-shortlist` and `dev-share-two-after-shortlist`, `external --variant a_np --weighting mix --tag
second_reading_A` and (information only) `--form share_two --tag information_B_share_two`.

# Second follow-up (17 November 2026): a pseudo-PubChem-only development view and the weight grid

The development folds hold one PubChem-only answer, so they could not choose w_pubchem_only. **The pseudo-PubChem-only
view** re-classes each development answer as PubChem-only: every source flag off and its literature counts 0, so it
competes inside the PubChem-only class with that class's term. The shortlist is drawn again under that prior from every
candidate's scorer values (the manager's rerun of the default set that keeps them, its order checked equal to the
reading's; here the class term recomputed from the flags equals the recorded prior exactly, and the real view
reproduces the default's board-like places on every molecule). An answer that falls out of the first 100 loses its
GLACIER, fragment and analogue terms, as in the real run.

Limits: the structures are still those of documented natural products; a candidate that enters a shortlist in a view
and that the default did not shortlist **has no GLACIER, fragment or analogue term** (it was not simulated; the
default's shortlisted candidates keep theirs wherever they are shortlisted); the equal centring of the fragment and
analogue terms is not recomputed when the shortlist changes. Read on Enveda natural products (168) and Public natural
products' never-seen molecules of folds 0 to 4 (843; the rerun holds no TIMS Bench plant standards, where no molecule
moved under any form).

**The view against the real thing** (a comparison of levels, not a tuning): under the default set the pseudo view reads
board-like MRR@25 0.537 with 0.794 of its answers inside the shortlist (Enveda natural products
0.721 and 0.917; Public natural products
0.501 and 0.770), against CASMI 2022
transfer's PubChem-only row at 0.267 and 0.716. The shortlist share is near; the MRR is twice as high (the development
molecules' spectra and structures are easier for the spectral terms than CASMI's), so the pseudo view's gains are
gains on easier molecules and its scale is not CASMI's.

## The weight grid (development, pooled over 1,011 molecules; w_annotated "fitted" is develop2's on the other folds)

Board-like MRR@25 change against the default on each view, and the pseudo view's share of answers inside the shortlist
(the default's: 0.794).

| form | w_annotated | w_pubchem_only | real view (annotated answers) | pseudo view (PubChem-only-like answers) | pseudo, in the shortlist | 0.64 real + 0.36 pseudo | 0.5 / 0.5 | 0.8 / 0.2 |
|---|---|---:|---|---|---:|---:|---:|---:|
| B | 0.565 (fitted) | 0.0 | +0.0023 [-0.0019, +0.0067] | +0.0001 [-0.0015, +0.0018] | 0.794 | +0.0015 | +0.0012 | +0.0019 |
| B | 0.565 (fitted) | 0.5 | +0.0023 [-0.0020, +0.0068] | +0.0128 [+0.0092, +0.0170] | 0.794 | +0.0061 | +0.0076 | +0.0044 |
| B | 0.565 (fitted) | 1.0 | +0.0011 [-0.0033, +0.0058] | +0.0236 [+0.0182, +0.0295] | 0.794 | +0.0092 | +0.0123 | +0.0056 |
| B | 0.565 (fitted) | 1.5 | -0.0022 [-0.0072, +0.0031] | +0.0343 [+0.0275, +0.0415] | 0.794 | +0.0109 | +0.0160 | +0.0051 |
| B | 0.565 (fitted) | 2.0 | -0.0020 [-0.0075, +0.0037] | +0.0393 [+0.0314, +0.0476] | 0.794 | +0.0129 | +0.0186 | +0.0063 |
| B | 0.565 (fitted) | 2.47 | -0.0026 [-0.0082, +0.0031] | +0.0443 [+0.0354, +0.0536] | 0.794 | +0.0143 | +0.0209 | +0.0068 |
| B | 0.565 (fitted) | 3.0 | -0.0044 [-0.0104, +0.0013] | +0.0444 [+0.0349, +0.0543] | 0.794 | +0.0132 | +0.0200 | +0.0054 |
| B | 0 | 0.0 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0.794 | +0.0000 | +0.0000 | +0.0000 |
| B | 0 | 0.5 | -0.0001 [-0.0007, +0.0005] | +0.0138 [+0.0097, +0.0181] | 0.794 | +0.0049 | +0.0069 | +0.0027 |
| B | 0 | 1.0 | -0.0022 [-0.0041, -0.0007] | +0.0258 [+0.0197, +0.0322] | 0.794 | +0.0079 | +0.0118 | +0.0034 |
| B | 0 | 1.5 | -0.0056 [-0.0089, -0.0029] | +0.0376 [+0.0300, +0.0458] | 0.794 | +0.0100 | +0.0160 | +0.0030 |
| B | 0 | 2.0 | -0.0077 [-0.0116, -0.0042] | +0.0461 [+0.0371, +0.0561] | 0.794 | +0.0117 | +0.0192 | +0.0031 |
| B | 0 | 2.47 | -0.0083 [-0.0126, -0.0042] | +0.0493 [+0.0399, +0.0597] | 0.794 | +0.0124 | +0.0205 | +0.0032 |
| B | 0 | 3.0 | -0.0095 [-0.0143, -0.0050] | +0.0483 [+0.0383, +0.0589] | 0.794 | +0.0113 | +0.0194 | +0.0021 |
| C | 0.565 (fitted) | 0.0 | +0.0023 [-0.0018, +0.0064] | +0.0008 [-0.0010, +0.0027] | 0.796 | +0.0018 | +0.0015 | +0.0020 |
| C | 0.565 (fitted) | 0.5 | +0.0024 [-0.0021, +0.0070] | +0.0141 [+0.0103, +0.0185] | 0.823 | +0.0066 | +0.0083 | +0.0047 |
| C | 0.565 (fitted) | 1.0 | +0.0012 [-0.0033, +0.0058] | +0.0261 [+0.0204, +0.0321] | 0.847 | +0.0102 | +0.0137 | +0.0062 |
| C | 0.565 (fitted) | 1.5 | -0.0022 [-0.0072, +0.0028] | +0.0379 [+0.0313, +0.0460] | 0.863 | +0.0122 | +0.0179 | +0.0058 |
| C | 0.565 (fitted) | 2.0 | -0.0019 [-0.0076, +0.0037] | +0.0445 [+0.0367, +0.0535] | 0.868 | +0.0148 | +0.0213 | +0.0074 |
| C | 0.565 (fitted) | 2.47 | -0.0025 [-0.0080, +0.0030] | +0.0493 [+0.0394, +0.0592] | 0.866 | +0.0162 | +0.0234 | +0.0079 |
| C | 0.565 (fitted) | 3.0 | -0.0043 [-0.0102, +0.0017] | +0.0495 [+0.0399, +0.0593] | 0.854 | +0.0151 | +0.0226 | +0.0065 |
| C | 0 | 0.0 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0.794 | +0.0000 | +0.0000 | +0.0000 |
| C | 0 | 0.5 | -0.0001 [-0.0007, +0.0005] | +0.0150 [+0.0108, +0.0197] | 0.821 | +0.0053 | +0.0075 | +0.0029 |
| C | 0 | 1.0 | -0.0022 [-0.0043, -0.0006] | +0.0284 [+0.0223, +0.0350] | 0.846 | +0.0088 | +0.0131 | +0.0039 |
| C | 0 | 1.5 | -0.0056 [-0.0089, -0.0030] | +0.0413 [+0.0337, +0.0491] | 0.861 | +0.0113 | +0.0179 | +0.0038 |
| C | 0 | 2.0 | -0.0072 [-0.0114, -0.0034] | +0.0502 [+0.0406, +0.0596] | 0.865 | +0.0135 | +0.0215 | +0.0043 |
| C | 0 | 2.47 | -0.0082 [-0.0127, -0.0042] | +0.0548 [+0.0447, +0.0666] | 0.863 | +0.0145 | +0.0233 | +0.0044 |
| C | 0 | 3.0 | -0.0094 [-0.0144, -0.0050] | +0.0542 [+0.0442, +0.0649] | 0.855 | +0.0135 | +0.0224 | +0.0033 |

B is the class-share form after the shortlist, C before it. The real view's cost of w_pubchem_only grows slowly (about
−0.003 at 2.47 with w_annotated fitted; w_annotated = 0 costs more, since w_annotated's own gain, +0.0023, goes too); the
pseudo view's gain grows to about +0.05 at 2.47 and is flat beyond. Drawing the shortlist with the form (C) brings 0.866
of the pseudo answers inside it against 0.794 and adds about +0.005 to the pseudo view's gain over B.

## The choice (written and committed before the fourth CASMI reading)

Rule (the manager's): the (form, w_annotated, w_pubchem_only) of the grid that maximises 0.64 × the real view's change
+ 0.36 × the pseudo view's change, pooled; within 0.001 of the maximum, the smallest w_pubchem_only; form C if its
pseudo-view change at those weights beats B's. **Chosen: C, w_annotated 0.565, w_pubchem_only 2.47** (0.64/0.36:
+0.0162; no other point within 0.001). The same point maximises the 0.5/0.5 and 0.8/0.2
objectives. Its set: `ranker-glacier-fragments-analogues-npshare-before` (np_annotated 0.5654, the development fit on every fold; np_pubchem_only 2.47;
np_before_shortlist true). The class-share form after the shortlist at the development fit's weights (0.5654, 2.4665) is
written too, as `ranker-glacier-fragments-analogues-npshare`, so that either can be run later.

## The fourth external reading (disclosed): the chosen set, before the shortlist, through the stage

`ranker-glacier-fragments-analogues-npshare-before` (np_annotated 0.5654, np_pubchem_only 2.47, drawn before the
shortlist) run end to end with the library off on the baseline's inputs, GLACIER simulating every structure the form
brings into the shortlist (this worktree's cache). This is the fourth reading of CASMI 2022 transfer and CASMI 2017 in
this experiment: the first (NP-likeness added, the set of the morning) is the one the protocol counts; the second
added hit@25; the third read the class-share form after the shortlist as information. This one reads the second
follow-up's choice, made by the rule above before it.

| dataset | row | molecules | MRR@25 default → set | paired difference [95 %] | hit@25 default → set | answer in the shortlist default → set |
|---|---|---:|---|---|---|---|
| casmi2022_transfer | whole dataset | 468 | 0.4132 → 0.4376 | +0.0244 [+0.0140, +0.0359] (91 up, 41 down) | 0.720 → 0.758 | 0.823 → 0.870 |
| casmi2022_transfer | never seen, no reference left (stratum) | 373 | 0.3184 → 0.3493 | +0.0308 [+0.0174, +0.0452] (89 up, 38 down) | 0.681 → 0.729 | 0.796 → 0.855 |
| casmi2022_transfer | key row: stratum, annotated answer | 172 | 0.3784 → 0.3785 | +0.0001 [-0.0163, +0.0174] (18 up, 35 down) | 0.802 → 0.796 | 0.889 → 0.895 |
| casmi2022_transfer | stratum, PubChem-only answer | 201 | 0.2671 → 0.3243 | +0.0572 [+0.0387, +0.0789] (71 up, 3 down) | 0.577 → 0.672 | 0.716 → 0.821 |
| casmi2017 | whole dataset | 164 | 0.7082 → 0.7151 | +0.0069 [-0.0067, +0.0218] (10 up, 10 down) | 0.933 → 0.939 | 0.963 → 0.957 |
| casmi2017 | never seen, no reference left (stratum) | 20 | 0.3993 → 0.4577 | +0.0583 [+0.0021, +0.1379] (5 up, 3 down) | 0.900 → 0.900 | 0.950 → 0.950 |
| casmi2017 | key row: stratum, annotated answer | 16 | 0.3985 → 0.4002 | +0.0017 [-0.0042, +0.0097] (2 up, 3 down) | 0.875 → 0.875 | 0.938 → 0.938 |
| casmi2017 | stratum, PubChem-only answer | 4 | 0.4028 → 0.6875 | +0.2847 [+0.0694, +0.5347] (3 up, 0 down) | 1.000 → 1.000 | 1.000 → 1.000 |

The key-row forecast (the repository's rule: the board has moved by 0.26 to 0.57 of the key row's gain): +0.0000 to +0.0001,
0.409 to 0.409. **The manager's regression, not the repository's rule** (0.44 × key-row change +
0.63 × PubChem-only-row change, error about 0.02): +0.0361, about 0.445.

**The harness's limit, measured.** The full-table harness of the grid, which gives a new shortlist entrant no GLACIER,
fragment or analogue term, reads the chosen set on CASMI 2022 transfer at 0.4367 against the stage's
0.4376 (19 of 468 molecules placed differently; key row 0.3790 against
0.3785, PubChem-only row 0.3218 against 0.3243): the missing terms of the
entrants move the reading by about 0.001 to 0.003. The stage simulated 5,518 new structures for CASMI 2022 transfer (530 s,
0.096 s each on this box) and the class-share form's NP-likeness of 1.7 million candidates took 75 s on six processes.
The class-share form after the shortlist run through the stage places every molecule of Enveda natural products as the
harness does (above).

## The cost on Kaggle of the class-share form

NP-likeness of every candidate: about 260 s on four processes for 400 molecules (the rate measured above; the Kaggle CPU
was not timed). Before the shortlist, the structures the form brings into the shortlist cost nothing extra on Kaggle,
where GLACIER simulates every shortlisted structure anyway. No new files.

**What the fourth reading says, and what it does not.** The chosen set holds CASMI 2022 transfer's key row (+0.0001, but
18 up and 35 down: more of its annotated answers fall than rise, by small steps) and lifts its PubChem-only answers by
+0.057 [+0.039, +0.079] (71 up, 3 down), the answers inside the shortlist from 0.716 to 0.821. It agrees with the third
reading (the form after the shortlist: +0.055) and adds +0.002 by the shortlist. By the repository's key-row rule the
board would not move; by the manager's regression it would gain about +0.036. The two disagree because the board's
response to PubChem-only answers has not been measured by any submission; a submission of this set is that measurement.
Its cost if the hidden test's PubChem-only answers are synthetic: the guard (GNPS timsTOF stress's PubChem-only answers,
mostly synthetic) read −0.0008 [−0.0092, +0.0077] for the form after the shortlist; the form before the shortlist was not
read on the guard (its candidates' NP-likeness was sampled, not computed for every candidate).

Reproduce the second follow-up: `structure_prior.py pseudo` (the view's check and the grid; it reads the manager's
rerun of the default set under `CAPTURE`), `write-share-sets`, `stage --weights
ranker-glacier-fragments-analogues-npshare-before --datasets casmi2022_transfer casmi2017`.
