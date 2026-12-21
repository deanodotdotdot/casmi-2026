# The failure study, part `spectrum`: what the query spectra hold (19 November 2026)

This page asks whether the query spectra hold the information to pick the answer, and what the scorers do with them.
It reads the default set of weights, `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`
(public board 0.420), library off, on three evaluation datasets: CASMI 2022 transfer (468 molecules), CASMI 2017 (164)
and Enveda natural products (171), view `up_to_3_spectra`. It fits nothing and tries no fix. Two other parts of the
study read the spectral models and single cases; they are not repeated here.

A re-run of the ranking stage on main's code keeps every candidate's raw scorer values. It gives every kept row of the
three saved runs the same key at the same place, with the same score to the last digit (the table "Reproduction" below).

**Words used here.** The *within-formula place* of a term is where that term alone puts the answer among the
shortlisted candidates of the answer's formula: the share of the other candidates it puts above the answer (0: the
answer is the term's first; 1: its last; 0.5: a random order). The *adduct groups* are the earlier look's: *well read*
[M+H]+, [M-H]- and [M+NH4]+; *poorly read* the formate adduct [M+CH2O2-H]-, [M+Cl]-, [M+Na]+ and [M+K]+. A molecule
is "well-read adducts only", "poorly read adducts only" or "both". Intervals are 95 % bootstrap intervals over
molecules unless a table says otherwise.

## The answers

**1. The adduct.** On CASMI 2022 transfer the effect holds. The 138 molecules whose spectra are all of poorly read
adducts score MRR@25 0.336 [0.272, 0.403], the 328 of well-read adducts only 0.519 [0.471, 0.564]: a difference of
−0.183 [−0.259, −0.103]. It holds in each of the dataset's three strata (−0.165 [−0.282, −0.040] on the 172 annotated
answers never seen with no reference left, −0.136 [−0.241, −0.029] on the 201 PubChem-only answers, −0.232
[−0.442, −0.018] on the other 95). CASMI 2017 has no poorly read adduct (only [M+H]+ and [M-H]-), so it cannot test the
effect. Enveda natural products has only 8 molecules of poorly read adducts only (0.750 against 0.832, −0.082
[−0.355, +0.143]: not measurable), but 53 molecules with both kinds, and on these the same molecule's poorly read
spectrum is read worse than its well-read one.

The term that carries the effect is the ranker's cosine. On CASMI 2022 transfer its within-formula place is 0.30 for
poorly read molecules against 0.16 for well-read ones (+0.14 [+0.08, +0.20]). GLACIER's term is worse by +0.07
[+0.01, +0.13], the analogue term by +0.06 [+0.01, +0.12], and the fragment term and the prior not at all (−0.01,
−0.00). On Enveda natural products, read on the same molecule, the ranker places the answer 0.17 [0.10, 0.25] worse from
a poorly read spectrum than from a well-read one (51 molecules), GLACIER 0.11 [0.04, 0.18] worse (22), and the fragment
term 0.07 [−0.00, 0.15]. Of the three checkpoints, the two fine-tuned on GLACIER's simulated [M+H]+ spectra (sim67,
sim50) lose most on poorly read adducts (+0.17 and +0.16); the archived final30 loses least (+0.07 [+0.01, +0.12]).

The mechanism, from the code:

- **The ranker** (contrastive.py, featurise.py, model.py) embeds each spectrum with its adduct as an input: a learned
  token for each of 51 adducts (plus `unknown`), added to the spectrum's encoding with an energy token; the precursor
  m/z enters as a pseudo-peak. It then pools a molecule's spectra by the archive's fixed adduct weights: 1 for [M+H]+
  and [M-H]-, 0.4 for [M+NH4]+, 0.3 for the formate adduct, 0.2 for [M+Na]+, [M+K]+ and [M+Cl]-. The pooling is a
  weighted *mean*, so a molecule whose spectra are all of one poorly read adduct is read from them alone at full
  weight. When a molecule has both kinds, the well-read spectrum decides: on Enveda's 51 such molecules the pooled
  cosine places the answer at 0.11, the well-read spectra alone at 0.12 and the poorly read alone at 0.33.
  The adduct input itself does almost nothing. Embedding the same spectra with the token `unknown`, with the token of
  the mode's [M+H]+ or [M-H]-, or (for [M+NH4]+, formate and [M+Cl]-) as the intact molecule's ion with the precursor
  moved, changes the answer's within-formula place by at most 0.07 on any adduct of the three datasets, and never
  brings a poorly read adduct near the well-read ones (formate on CASMI 2022 transfer: 0.30 as read, 0.34 with the
  [M-H]- token). So the ranker reads these spectra poorly because of their peaks, not because of the adduct it is told.
- **GLACIER's term** (simulated.py) always compares with one simulation, [M+H]+ at 35 eV. It compares the [M+H]+
  family ([M+H]+, [M+NH4]+, the water losses) as it is, and the whole negative mode ([M-H]-, the formate adduct,
  [M+Cl]-) with the simulation moved by −2 protons, each below the intact ion minus 1.5 Da. It leaves [M+Na]+ and
  [M+K]+ out: a molecule whose spectra are all [M+Na]+ or [M+K]+ gets no GLACIER term (58 of CASMI 2022's 138 poorly
  read molecules). Within a molecule it takes the plain mean over the spectra it compares, so a formate spectrum
  counts as much as an [M-H]- one. Read spectrum by spectrum, GLACIER places the answer at 0.31, 0.27 and 0.24 (CASMI
  2022 transfer, CASMI 2017, Enveda) from an [M-H]- spectrum against 0.13, 0.13 and 0.09 from an [M+H]+ one: for this
  term the whole negative mode is poorly read, not only the formate and chloride adducts. A real [M+H]+ spectrum of the
  answer, compared as the term compares, matches an [M-H]- query at 0.11 to 0.36 (by dataset) against 0.71 to 0.82 for
  a real spectrum of the query's own adduct. So even a perfect [M+H]+ simulator would read the negative mode poorly
  under this rule.
- **The fragment term** (fragments.py, fragment_term.py) reads the adduct explicitly: Na+ and K+ as charge carriers of
  the fragments, the protonated or deprotonated molecule as a reference ion for the losses. It takes the plain mean
  over usable spectra. It shows no adduct effect.
- **The analogue term** searches the library by neutral mass within the query's polarity, any adduct.

**2. The spectrum's content.** Spectra of poorly read adducts hold fewer fragment peaks: on CASMI 2022 transfer a
median of 11 ([M+Na]+), 12 ([M+Cl]-) and 16 (formate) against 24 ([M+H]+) and 27 ([M+NH4]+); [M-H]- has 14. [M+Na]+
spectra keep much of their intensity at the precursor (median share 0.11 on CASMI 2022 transfer, 0.43 on Enveda). The
few peaks explain part of the effect, not all of it. Holding the fragment peaks, the intensity left at the precursor
and the precursor m/z in a linear fit, the ranker's adduct effect falls only from +0.15 to +0.12 [+0.07, +0.18] (CASMI
2022 transfer) and from +0.21 to +0.17 [+0.09, +0.26] (Enveda); within the same molecule on Enveda it falls from
+0.18 to +0.14 [+0.07, +0.21]. GLACIER's adduct effect does not fall at all. But the outcome shows an interaction: on
CASMI 2022 transfer the poorly read molecules lose −0.298 [−0.415, −0.175] MRR in the third of molecules with the
fewest fragment peaks, −0.191 [−0.332, −0.050] in the middle third, and nothing in the third with the most (+0.041
[−0.156, +0.247], only 19 molecules). The well-read molecules do not depend on the number of peaks. The other content
measures matter little: intensity left at the precursor makes the ranker and GLACIER worse (about +0.2 per unit of
share), and the precursor m/z and the collision energy show no consistent effect. A second spectrum of the other mode
helps: CASMI 2017's 72 molecules with one spectrum of each mode score 0.692 against 0.522 for its 92 with one spectrum
(not a controlled comparison); CASMI 2022 transfer cannot test the number of spectra (455 molecules have three spectra of
one adduct). Whether the information is in the
spectrum at all differs by adduct (question 4's real spectra): a real reference spectrum of the query's own adduct
puts the answer first among its formula's candidates with one for 66 % to 90 % of [M+H]+ query spectra and 78 % to
93 % of formate and [M-H]- ones on CASMI 2017 and Enveda (CASMI 2022 transfer has only 6 to 9 such spectra), but only
27 % (15 spectra, CASMI 2022 transfer) and 64 % (22, Enveda) of [M+Na]+ ones. An [M+Na]+ spectrum holds less that
tells isomers apart; a formate spectrum holds it, and the scorers do not read it.

**3. Distinguishing evidence.** By the pipeline's own fragment annotation, the answer and the candidate placed first
are often indistinguishable. For the beaten answers (places 2 to 25), no query peak is explained by one and not the
other in 43 % of CASMI 2022 transfer's 198, 48 % of CASMI 2017's 73 and 59 % of Enveda's 34. The median spectrum has no
peak that only the answer explains. Where peaks differ, they favour the winner more often: the weight only the answer
explains is 0.03, 0.03 and 0.01 per spectrum, the weight only the winner explains 0.04, 0.06 and 0.05, and the answer
explains more weight alone than the winner in only 28 %, 19 % and 15 % of the molecules. The statement of
`exp-fragment-term` holds: some isomer also explains 98 % to 100 % of the weight the answer explains. Behind it lie two
further facts. The answer's bond-cut fragments explain only about a third of a spectrum's weight (0.33 to 0.39), and the
average isomer explains about half to two thirds of the answer's explained peaks (0.49 to 0.65). The fragment term
gives the winner 0.06 to 0.19 score units more than the answer on average; the winner leads by 1.1 to 2.7 in all.

**4. The ceiling from real spectra.** With the query's own twins hidden, the answer has a real reference spectrum for
90 molecules of CASMI 2022 transfer (76 under the query's adduct), 143 of CASMI 2017 and 169 of Enveda. A real
spectrum of the same adduct matches the query well (best cosine, mean per molecule, 0.74 to 0.79); one of another adduct
does not (median best cosine 0.04 to 0.09 on CASMI 2022 transfer). The adduct matters far more than the instrument
class. Ranking the answer's formula's candidates that have a reference spectrum (a median of 5, 10 and 6 per molecule)
by the real spectra puts the answer first for 74 %, 73 % and 81 % (cosine, the query's adduct; 43, 117 and 139
molecules). So real spectra do not separate every isomer: for one molecule in four to one in five another isomer's real
spectrum matches the query as well or better. On the same candidates, GLACIER's term with its simulations puts the
answer first for 75 %, 55 % and 68 %, and the same comparison with the real spectra for 82 %, 74 % and 86 % (28, 113
and 122 molecules): a perfect simulator would gain 7 to 19 points of "first" on these few candidates. GLACIER's
simulation of the answer matches the query at 0.46, 0.41 and 0.52 on average, a real spectrum at 0.80, 0.71 and 0.81.

**The share of the lost score.** On CASMI 2022 transfer, molecules of poorly read adducts only are 29 % of the
molecules and hold 36 % of the lost score (1 − MRR@25 summed: 91.6 of 251.1). What they lose beyond the well-read
molecules' rate is 25.3 [14.3, 35.8], 10 % [6, 14] of the lost score; at the well-read rate the dataset's MRR@25 would
rise by about 0.054. Among the 172 annotated answers never seen with no reference left, they are 35 % of the molecules
(61) and hold 42 % of the lost score; among the 201 PubChem-only answers 28 % and 32 %. On CASMI 2017 the share is 0
(no such molecule). On Enveda natural products it is 7 % (8 molecules), with an excess of 2 % [−4, 10]; Enveda's 53
molecules with both kinds score 0.870, as well as the rest. The negative mode, which GLACIER's term reads poorly, costs
CASMI 2022 transfer 8 % of its lost score beyond the positive-only rate (its 182 negative-only molecules score 0.392
against 0.509), and nothing on CASMI 2017 (0.534 against 0.525, 21 molecules) or Enveda (13 molecules). A larger share
sits on the beaten answers that the fragment annotation cannot tell from the winner (question 3): 25 % of the lost
score on CASMI 2022 transfer (86 molecules), 35 % on CASMI 2017 (35) and 42 % on Enveda (20). These groups overlap
(the table "The lost score these findings touch").

**Is "the adduct" a cause?** Yes, a cause and not a marker, through two scorers, and a moderate one. In the ranker's
cosine the same molecule is read worse from its poorly read spectrum, with the number of peaks held, and most so by
the checkpoints fine-tuned on [M+H]+ simulations alone; the adduct the ranker is told makes no difference, so the cause
is what the model makes of these adducts' peaks (how many such spectra it trained on is another part's question). In GLACIER's term it is a cause by design:
the term compares the whole negative mode with a shifted [M+H]+ simulation, which even a perfect simulator could not
make work, and it does not read [M+Na]+ at all. The effect is strongest where the spectrum holds few fragment peaks,
and the poorly read adducts are the ones with few peaks; with many peaks it vanishes (on few molecules). For
[M+Na]+ part of the loss is in the spectrum itself: even its real reference spectra tell isomers apart poorly. It is
not a marker of a compound class that the other terms find hard: the prior and the fragment term read both groups
alike, and the poorly read group has fewer isomers per formula, not more. It accounts for about a tenth of CASMI 2022
transfer's lost score, none of CASMI 2017's and little of Enveda's; most of the loss is on well-read molecules. The kind
of fix it points to: a GLACIER comparison or simulation per ionisation mode and adduct, and ranker training that
includes spectra of the poorly read adducts.

## The tables

`scripts/spectrum_analyse.py` writes the tables between the two markers below; the per-molecule figures are in
[spectrum_per_molecule.csv](spectrum_per_molecule.csv) (key: `dataset`, `molecule_id`; `place` is the answer's place,
`pct_*` the within-formula places, `q3_*` and `q4_*` questions 3 and 4).

<!-- the tables: written by scripts/spectrum_analyse.py -->

### Reproduction of the saved runs

| dataset | candidates | every kept row's key at its saved place | largest score difference | molecules whose recorded place this run gives | molecules placed beyond the 100 kept rows (no recorded place) | not a candidate |
|---|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | 1717803 | yes | 0.0e+00 | 411 of 411 | 49 (all beyond place 100: True) | 8 |
| CASMI 2017 | 744558 | yes | 0.0e+00 | 159 of 159 | 4 (all beyond place 100: True) | 1 |
| Enveda natural products | 786615 | yes | 0.0e+00 | 169 of 169 | 0 (all beyond place 100: True) | 2 |

### 1. The adduct

#### Outcome by adduct group (library off)

| dataset | adduct group | molecules | MRR@25 [95 % interval] | answer first | places 2 to 5 | places 6 to 25 | in the first 100, beyond 25 | outside the first 100 | not a candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | well-read adducts only | 328 | 0.519 [0.471, 0.564] | 41 % | 25 % | 15 % | 8 % | 11 % | 1 % |
| CASMI 2022 transfer | both | 1 | 0.250 [0.250, 0.250] | 0 % | 100 % | 0 % | 0 % | 0 % | 0 % |
| CASMI 2022 transfer | poorly read adducts only | 138 | 0.336 [0.272, 0.403] | 22 % | 25 % | 22 % | 17 % | 10 % | 3 % |
| CASMI 2022 transfer | difference: poorly read only minus well-read only |  | -0.183 [-0.259, -0.103] |  |  |  |  |  |  |
| CASMI 2017 | well-read adducts only | 164 | 0.596 [0.532, 0.654] | 46 % | 29 % | 15 % | 6 % | 2 % | 1 % |
| Enveda natural products | well-read adducts only | 110 | 0.832 [0.774, 0.888] | 74 % | 21 % | 3 % | 3 % | 0 % | 0 % |
| Enveda natural products | both | 53 | 0.870 [0.781, 0.943] | 83 % | 9 % | 2 % | 2 % | 0 % | 4 % |
| Enveda natural products | poorly read adducts only | 8 | 0.750 [0.500, 0.938] | 62 % | 25 % | 0 % | 12 % | 0 % | 0 % |
| Enveda natural products | difference: poorly read only minus well-read only |  | -0.082 [-0.355, 0.143] |  |  |  |  |  |  |

#### Outcome by adduct (molecules whose spectra are all of one adduct)

| dataset | adduct | molecules | MRR@25 | first | places 2 to 25 | beyond 25 or absent | ranker cosine | GLACIER | fragment | analogue | prior | fragment peaks per spectrum (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | [M+CH2O2-H]- | 59 | 0.309 [0.221, 0.404] | 17 % | 56 % | 27 % | 0.29 [0.22, 0.36] | 0.26 [0.20, 0.33] | 0.34 [0.28, 0.40] | 0.20 [0.14, 0.26] | 0.27 [0.20, 0.35] | 15 |
| CASMI 2022 transfer | [M+Cl]- | 20 | 0.347 [0.190, 0.524] | 20 % | 55 % | 25 % | 0.31 [0.19, 0.44] | 0.23 [0.12, 0.35] | 0.20 [0.10, 0.30] | 0.23 [0.12, 0.35] | 0.29 [0.16, 0.42] | 12 |
| CASMI 2022 transfer | [M+H]+ | 162 | 0.572 [0.506, 0.636] | 46 % | 35 % | 19 % | 0.14 [0.11, 0.18] | 0.12 [0.09, 0.15] | 0.28 [0.24, 0.32] | 0.17 [0.13, 0.21] | 0.21 [0.17, 0.26] | 24 |
| CASMI 2022 transfer | [M+NH4]+ | 63 | 0.499 [0.404, 0.600] | 37 % | 51 % | 13 % | 0.13 [0.08, 0.17] | 0.18 [0.13, 0.24] | 0.34 [0.28, 0.41] | 0.19 [0.12, 0.27] | 0.31 [0.24, 0.39] | 28 |
| CASMI 2022 transfer | [M+Na]+ | 58 | 0.348 [0.245, 0.460] | 28 % | 38 % | 34 % | 0.32 [0.24, 0.41] | not measured | 0.23 [0.17, 0.31] | 0.26 [0.18, 0.34] | 0.22 [0.15, 0.30] | 11 |
| CASMI 2022 transfer | [M-H]- | 103 | 0.449 [0.367, 0.533] | 36 % | 41 % | 23 % | 0.22 [0.17, 0.28] | 0.29 [0.24, 0.36] | 0.27 [0.22, 0.32] | 0.15 [0.11, 0.20] | 0.29 [0.23, 0.35] | 15 |
| CASMI 2017 | [M+H]+ | 70 | 0.525 [0.436, 0.623] | 37 % | 51 % | 11 % | 0.19 [0.14, 0.26] | 0.14 [0.09, 0.19] | 0.30 [0.25, 0.35] | 0.16 [0.11, 0.22] | 0.11 [0.07, 0.15] | 19 |
| CASMI 2017 | [M-H]- | 22 | 0.509 [0.329, 0.685] | 41 % | 36 % | 23 % | 0.16 [0.09, 0.23] | 0.21 [0.11, 0.33] | 0.30 [0.21, 0.39] | 0.16 [0.06, 0.27] | 0.13 [0.07, 0.21] | 10 |
| Enveda natural products | [M+CH2O2-H]- | 4 | 0.750 [0.250, 1.000] | 75 % | 0 % | 25 % | 0.36 [0.07, 0.75] | 0.30 [0.04, 0.73] | 0.43 [0.24, 0.53] | 0.14 [0.03, 0.31] | 0.02 [0.00, 0.05] | 10 |
| Enveda natural products | [M+H]+ | 47 | 0.855 [0.771, 0.934] | 79 % | 19 % | 2 % | 0.11 [0.05, 0.17] | 0.05 [0.02, 0.09] | 0.32 [0.25, 0.38] | 0.04 [0.02, 0.07] | 0.01 [0.01, 0.02] | 61 |
| Enveda natural products | [M+NH4]+ | 5 | 0.767 [0.533, 1.000] | 60 % | 40 % | 0 % | 0.11 [0.03, 0.20] | 0.12 [0.03, 0.20] | 0.24 [0.08, 0.44] | 0.04 [0.01, 0.09] | 0.00 [0.00, 0.01] | 104 |
| Enveda natural products | [M-H]- | 9 | 0.944 [0.833, 1.000] | 89 % | 11 % | 0 % | 0.14 [0.02, 0.30] | 0.24 [0.12, 0.36] | 0.35 [0.17, 0.52] | 0.10 [0.01, 0.25] | 0.03 [0.00, 0.07] | 27 |

The columns from 'ranker cosine' to 'prior': the answer's mean within-formula place by that term alone (0 first, 1 last, 0.5 random), with its 95 % interval, over the molecules whose answer is shortlisted with at least one isomer.

#### The answer's within-formula place by each term alone, by adduct group

| dataset | adduct group | molecules | ranker cosine (mean of three) | sim67 alone | sim50 alone | final30 alone | GLACIER | fragment | analogue | prior | whole score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | well-read adducts only | 286 | 0.16 [0.14, 0.19] | 0.17 [0.14, 0.20] | 0.17 [0.15, 0.20] | 0.22 [0.19, 0.25] | 0.18 [0.16, 0.21] | 0.29 [0.26, 0.32] | 0.17 [0.14, 0.20] | 0.26 [0.22, 0.29] | 0.08 [0.06, 0.10] |
| CASMI 2022 transfer | both | 1 | 0.18 [0.18, 0.18] | 0.07 [0.07, 0.07] | 0.34 [0.34, 0.34] | 0.56 [0.56, 0.56] | 0.13 [0.13, 0.13] | 0.50 [0.50, 0.50] | 0.74 [0.74, 0.74] | 0.04 [0.04, 0.04] | 0.03 [0.03, 0.03] |
| CASMI 2022 transfer | poorly read adducts only | 117 | 0.30 [0.25, 0.36] | 0.34 [0.29, 0.40] | 0.33 [0.28, 0.38] | 0.29 [0.24, 0.34] | 0.25 [0.20, 0.31] | 0.28 [0.24, 0.32] | 0.23 [0.19, 0.28] | 0.25 [0.20, 0.30] | 0.15 [0.12, 0.19] |
| CASMI 2022 transfer | difference: poorly read only minus well-read only |  | 0.14 [0.08, 0.20] | 0.17 [0.11, 0.23] | 0.16 [0.10, 0.22] | 0.07 [0.01, 0.12] | 0.07 [0.01, 0.13] | -0.01 [-0.06, 0.04] | 0.06 [0.01, 0.12] | -0.00 [-0.07, 0.06] | 0.07 [0.03, 0.11] |
| CASMI 2017 | well-read adducts only | 158 | 0.15 [0.12, 0.18] | 0.18 [0.15, 0.22] | 0.18 [0.15, 0.22] | 0.18 [0.15, 0.22] | 0.14 [0.11, 0.18] | 0.28 [0.24, 0.31] | 0.14 [0.11, 0.18] | 0.14 [0.11, 0.17] | 0.05 [0.04, 0.07] |
| Enveda natural products | well-read adducts only | 110 | 0.09 [0.06, 0.13] | 0.11 [0.07, 0.15] | 0.11 [0.07, 0.15] | 0.14 [0.10, 0.18] | 0.09 [0.06, 0.12] | 0.30 [0.25, 0.34] | 0.06 [0.04, 0.09] | 0.02 [0.01, 0.02] | 0.02 [0.01, 0.03] |
| Enveda natural products | both | 51 | 0.11 [0.08, 0.16] | 0.13 [0.09, 0.17] | 0.13 [0.10, 0.17] | 0.20 [0.14, 0.26] | 0.13 [0.08, 0.18] | 0.26 [0.20, 0.32] | 0.06 [0.03, 0.10] | 0.01 [0.00, 0.03] | 0.01 [0.00, 0.03] |
| Enveda natural products | poorly read adducts only | 8 | 0.27 [0.10, 0.50] | 0.37 [0.18, 0.59] | 0.31 [0.16, 0.50] | 0.17 [0.05, 0.36] | 0.40 [0.16, 0.64] | 0.31 [0.15, 0.47] | 0.14 [0.04, 0.24] | 0.01 [0.00, 0.03] | 0.12 [0.00, 0.35] |
| Enveda natural products | difference: poorly read only minus well-read only |  | 0.17 [0.00, 0.40] | 0.27 [0.08, 0.48] | 0.20 [0.05, 0.39] | 0.03 [-0.10, 0.22] | 0.31 [0.07, 0.57] | 0.01 [-0.15, 0.18] | 0.08 [-0.03, 0.19] | -0.01 [-0.02, 0.01] | 0.11 [-0.02, 0.34] |

Mean within-formula place (0 first, 1 last, 0.5 random) [95 % interval]. GLACIER's mean is over the molecules it scores: it scores none whose spectra are all [M+Na]+ or [M+K]+.

#### Per spectrum: the answer's within-formula place by each spectral term read on one spectrum alone

| dataset | spectrum's adduct | spectra | molecules | ranker cosine | sim67 | sim50 | final30 | GLACIER | fragment | fragment peaks (median) | precursor's share of the intensity (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | [M+CH2O2-H]- | 161 | 55 | 0.30 [0.26, 0.34] | 0.34 [0.29, 0.38] | 0.32 [0.28, 0.37] | 0.26 [0.23, 0.30] | 0.29 [0.25, 0.33] | 0.36 [0.33, 0.40] | 16 | 0.00 |
| CASMI 2022 transfer | [M+Cl]- | 53 | 18 | 0.32 [0.24, 0.41] | 0.33 [0.24, 0.41] | 0.35 [0.26, 0.44] | 0.34 [0.26, 0.42] | 0.23 [0.16, 0.29] | 0.22 [0.17, 0.28] | 12 | 0.00 |
| CASMI 2022 transfer | [M+H]+ | 412 | 140 | 0.15 [0.13, 0.17] | 0.16 [0.14, 0.18] | 0.16 [0.14, 0.19] | 0.23 [0.21, 0.26] | 0.13 [0.11, 0.15] | 0.28 [0.25, 0.30] | 22 | 0.00 |
| CASMI 2022 transfer | [M+NH4]+ | 179 | 61 | 0.15 [0.12, 0.18] | 0.15 [0.12, 0.18] | 0.18 [0.14, 0.21] | 0.19 [0.16, 0.23] | 0.22 [0.19, 0.26] | 0.37 [0.34, 0.41] | 27 | 0.00 |
| CASMI 2022 transfer | [M+Na]+ | 137 | 47 | 0.35 [0.30, 0.40] | 0.38 [0.33, 0.44] | 0.38 [0.33, 0.43] | 0.34 [0.29, 0.39] | not measured | 0.28 [0.24, 0.32] | 12 | 0.11 |
| CASMI 2022 transfer | [M-H]- | 263 | 88 | 0.23 [0.20, 0.26] | 0.24 [0.21, 0.28] | 0.23 [0.20, 0.26] | 0.27 [0.23, 0.30] | 0.31 [0.27, 0.34] | 0.29 [0.26, 0.32] | 14 | 0.00 |
| CASMI 2017 | [M+H]+ | 138 | 138 | 0.16 [0.13, 0.21] | 0.19 [0.15, 0.24] | 0.20 [0.15, 0.24] | 0.20 [0.16, 0.24] | 0.13 [0.10, 0.16] | 0.28 [0.24, 0.32] | 26 | 0.10 |
| CASMI 2017 | [M-H]- | 91 | 91 | 0.15 [0.11, 0.18] | 0.20 [0.15, 0.24] | 0.18 [0.14, 0.22] | 0.16 [0.12, 0.20] | 0.27 [0.22, 0.32] | 0.31 [0.26, 0.35] | 10 | 0.39 |
| Enveda natural products | [M+CH2O2-H]- | 36 | 27 | 0.27 [0.19, 0.38] | 0.33 [0.24, 0.42] | 0.29 [0.20, 0.38] | 0.25 [0.16, 0.34] | 0.35 [0.26, 0.46] | 0.34 [0.27, 0.41] | 14 | 0.00 |
| Enveda natural products | [M+Cl]- | 4 | 4 | 0.28 [0.09, 0.53] | 0.30 [0.12, 0.58] | 0.44 [0.21, 0.69] | 0.22 [0.09, 0.38] | 0.32 [0.03, 0.61] | 0.38 [0.12, 0.65] | 22 | 0.06 |
| Enveda natural products | [M+H]+ | 216 | 132 | 0.11 [0.09, 0.13] | 0.12 [0.10, 0.14] | 0.13 [0.11, 0.15] | 0.17 [0.14, 0.20] | 0.09 [0.07, 0.11] | 0.33 [0.30, 0.36] | 35 | 0.00 |
| Enveda natural products | [M+K]+ | 8 | 8 | 0.63 [0.51, 0.75] | 0.61 [0.42, 0.79] | 0.58 [0.42, 0.73] | 0.68 [0.55, 0.78] | not measured | 0.41 [0.23, 0.58] | 8 | 0.24 |
| Enveda natural products | [M+NH4]+ | 28 | 23 | 0.15 [0.09, 0.21] | 0.15 [0.09, 0.21] | 0.15 [0.09, 0.22] | 0.27 [0.18, 0.38] | 0.15 [0.08, 0.23] | 0.30 [0.23, 0.38] | 106 | 0.00 |
| Enveda natural products | [M+Na]+ | 34 | 34 | 0.35 [0.27, 0.44] | 0.40 [0.31, 0.49] | 0.40 [0.31, 0.49] | 0.35 [0.27, 0.44] | not measured | 0.35 [0.27, 0.42] | 10 | 0.42 |
| Enveda natural products | [M-2H2O+H]+ | 1 | 1 | 0.17 [0.17, 0.17] | 0.10 [0.10, 0.10] | 0.18 [0.18, 0.18] | 0.37 [0.37, 0.37] | 0.05 [0.05, 0.05] | 0.39 [0.39, 0.39] | 65 | 0.00 |
| Enveda natural products | [M-H2O+H]+ | 6 | 6 | 0.22 [0.04, 0.41] | 0.26 [0.12, 0.38] | 0.18 [0.02, 0.36] | 0.32 [0.07, 0.59] | 0.11 [0.01, 0.28] | 0.47 [0.23, 0.72] | 47 | 0.05 |
| Enveda natural products | [M-H]- | 95 | 80 | 0.18 [0.14, 0.22] | 0.22 [0.17, 0.27] | 0.21 [0.16, 0.25] | 0.18 [0.13, 0.23] | 0.24 [0.20, 0.28] | 0.28 [0.24, 0.33] | 22 | 0.04 |

Intervals: bootstrap over spectra (a molecule's spectra are not independent; the per-molecule tables above are the ones to draw conclusions from).

#### The same molecule's well-read and poorly read spectra (molecules with both)

| dataset | term | molecules | well-read spectra: mean place | poorly read spectra: mean place | paired difference, poorly read minus well-read [95 % interval] |
|---|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | ranker cosine (mean of three) | 1 | 0.20 | 0.35 | 0.16 [0.16, 0.16] |
| CASMI 2022 transfer | GLACIER | 0 | not measured | not measured | not measured |
| CASMI 2022 transfer | fragment | 1 | 0.50 | 0.50 | 0.00 [0.00, 0.00] |
| Enveda natural products | ranker cosine (mean of three) | 51 | 0.16 | 0.34 | 0.17 [0.10, 0.25] |
| Enveda natural products | GLACIER | 22 | 0.19 | 0.30 | 0.11 [0.04, 0.18] |
| Enveda natural products | fragment | 49 | 0.30 | 0.37 | 0.07 [-0.00, 0.15] |

Each spectrum read alone, then the mean over the molecule's spectra of each kind; the difference is paired by molecule.

#### The ranker's adduct input: the same spectra read under another adduct token (a diagnostic, not a fix)

| dataset | spectrum's adduct | spectra | molecules | ranker cosine place as read | token `unknown` minus as read | token of the protonated or deprotonated molecule minus as read | as the intact ion minus as read | final30 alone as read | final30: protonated token minus as read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | [M+CH2O2-H]- | 161 | 55 | 0.30 | 0.04 [0.01, 0.07] | 0.04 [0.00, 0.08] | 0.04 [-0.01, 0.08] | 0.27 | 0.06 [0.02, 0.11] |
| CASMI 2022 transfer | [M+Cl]- | 53 | 18 | 0.32 | -0.01 [-0.09, 0.05] | -0.06 [-0.13, 0.01] | -0.04 [-0.10, 0.01] | 0.35 | -0.07 [-0.16, 0.01] |
| CASMI 2022 transfer | [M+H]+ | 412 | 140 | 0.16 | 0.00 [-0.01, 0.01] | 0.00 [0.00, 0.00] |  | 0.24 | 0.00 [0.00, 0.00] |
| CASMI 2022 transfer | [M+NH4]+ | 179 | 61 | 0.15 | 0.00 [-0.02, 0.03] | 0.00 [-0.02, 0.03] | -0.00 [-0.02, 0.02] | 0.19 | 0.02 [-0.00, 0.04] |
| CASMI 2022 transfer | [M+Na]+ | 134 | 46 | 0.34 | -0.00 [-0.05, 0.04] | -0.00 [-0.05, 0.04] |  | 0.35 | 0.02 [-0.01, 0.06] |
| CASMI 2022 transfer | [M-H]- | 257 | 86 | 0.23 | 0.04 [0.01, 0.06] | 0.00 [0.00, 0.00] |  | 0.27 | 0.00 [0.00, 0.00] |
| CASMI 2017 | [M+H]+ | 138 | 138 | 0.16 | 0.00 [-0.01, 0.01] | 0.00 [0.00, 0.00] |  | 0.20 | 0.00 [0.00, 0.00] |
| CASMI 2017 | [M-H]- | 91 | 91 | 0.15 | 0.01 [-0.01, 0.03] | 0.00 [0.00, 0.00] |  | 0.16 | 0.00 [0.00, 0.00] |
| Enveda natural products | [M+CH2O2-H]- | 36 | 27 | 0.26 | -0.00 [-0.04, 0.03] | 0.02 [-0.01, 0.06] | 0.04 [-0.00, 0.09] | 0.24 | 0.04 [0.01, 0.07] |
| Enveda natural products | [M+Cl]- | 4 | 4 | 0.28 | 0.03 [-0.10, 0.15] | 0.05 [-0.02, 0.11] | 0.04 [0.02, 0.08] | 0.22 | 0.06 [-0.07, 0.18] |
| Enveda natural products | [M+H]+ | 216 | 132 | 0.11 | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] |  | 0.16 | 0.00 [0.00, 0.00] |
| Enveda natural products | [M+K]+ | 8 | 8 | 0.63 | 0.07 [-0.09, 0.23] | 0.07 [-0.11, 0.26] |  | 0.68 | 0.03 [-0.07, 0.13] |
| Enveda natural products | [M+NH4]+ | 28 | 23 | 0.15 | 0.02 [-0.02, 0.07] | 0.02 [-0.02, 0.07] | 0.00 [-0.03, 0.05] | 0.23 | 0.01 [-0.04, 0.07] |
| Enveda natural products | [M+Na]+ | 34 | 34 | 0.35 | -0.01 [-0.08, 0.05] | -0.03 [-0.10, 0.05] |  | 0.35 | -0.02 [-0.10, 0.06] |
| Enveda natural products | [M-H2O+H]+ | 6 | 6 | 0.22 | -0.00 [-0.03, 0.03] | -0.01 [-0.03, 0.02] |  | 0.32 | -0.02 [-0.04, 0.01] |
| Enveda natural products | [M-H]- | 95 | 80 | 0.19 | 0.02 [-0.00, 0.05] | 0.00 [0.00, 0.00] |  | 0.19 | 0.00 [0.00, 0.00] |

The answer's within-formula place by the mean of the three checkpoints' cosines on one spectrum, the spectrum embedded with its own adduct token (as read), with `unknown`, with [M+H]+ or [M-H]- by mode (peaks and precursor kept), or as the intact molecule's ion ([M+NH4]+ as [M+H]+, the formate adduct and [M+Cl]- as [M-H]-, the precursor moved and the peaks above it dropped). Negative is better. Differences paired by molecule (each molecule's spectra of that adduct averaged).

#### Which spectrum decides when a molecule has both? (each term pooled as the score pools it)

| dataset | term | molecules | all spectra: mean place | well-read spectra only | poorly read spectra only | |all - well-read only| (mean) | |all - poorly read only| (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | ranker cosine (adduct-weighted mean: 1 for [M+H]+ and [M-H]-, 0.4 [M+NH4]+, 0.3 formate, 0.2 [M+Na]+, [M+K]+, [M+Cl]-) | 1 | 0.18 | 0.15 | 0.35 | 0.03 [0.03, 0.03] | 0.17 [0.17, 0.17] |
| CASMI 2022 transfer | fragment (plain mean over usable spectra) | 1 | 0.50 | 0.50 | 0.50 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Enveda natural products | ranker cosine (adduct-weighted mean: 1 for [M+H]+ and [M-H]-, 0.4 [M+NH4]+, 0.3 formate, 0.2 [M+Na]+, [M+K]+, [M+Cl]-) | 51 | 0.11 | 0.12 | 0.33 | 0.02 [0.01, 0.02] | 0.26 [0.20, 0.33] |
| Enveda natural products | GLACIER (plain mean over the spectra it compares; [M+Na]+ and [M+K]+ left out) | 22 | 0.19 | 0.18 | 0.30 | 0.04 [0.02, 0.06] | 0.13 [0.07, 0.19] |
| Enveda natural products | fragment (plain mean over usable spectra) | 49 | 0.25 | 0.28 | 0.35 | 0.07 [0.04, 0.10] | 0.14 [0.10, 0.19] |

#### The lost score by adduct group

| dataset | adduct group | molecules | share of molecules | lost score (sum of 1 - reciprocal place) | share of the lost score | lost score per molecule |
|---|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | well-read adducts only | 328 | 70 % | 157.7 | 63 % | 0.481 |
| CASMI 2022 transfer | both | 1 | 0 % | 0.8 | 0 % | 0.750 |
| CASMI 2022 transfer | poorly read adducts only | 138 | 29 % | 91.6 | 36 % | 0.664 |
| CASMI 2022 transfer | all | 468 | 100 % | 251.1 | 100 % | 0.536 |
| CASMI 2017 | well-read adducts only | 164 | 100 % | 66.2 | 100 % | 0.404 |
| CASMI 2017 | all | 164 | 100 % | 66.2 | 100 % | 0.404 |
| Enveda natural products | well-read adducts only | 110 | 64 % | 18.4 | 68 % | 0.168 |
| Enveda natural products | both | 53 | 31 % | 6.9 | 25 % | 0.130 |
| Enveda natural products | poorly read adducts only | 8 | 5 % | 2.0 | 7 % | 0.250 |
| Enveda natural products | all | 171 | 100 % | 27.3 | 100 % | 0.160 |

The excess: what the poorly read molecules lose beyond the well-read molecules' rate.

| dataset | molecules of poorly read adducts only | lost score per molecule beyond the well-read ones | excess lost score | share of the dataset's lost score | MRR@25 the dataset would gain at the well-read rate |
|---|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | 138 | 0.183 [0.103, 0.259] | 25.3 [14.3, 35.8] | 10 % [6, 14] | 0.054 |
| Enveda natural products | 8 | 0.082 [-0.143, 0.355] | 0.7 [-1.1, 2.8] | 2 % [-4, 10] | 0.004 |

#### CASMI 2022 transfer: what else differs between the adduct groups (possible markers)

| adduct group | molecules | precursor m/z (median) | candidates of the answer's formula (median) | of them shortlisted (median) | annotated answer | fragment peaks per spectrum (median) | prior's place (mean) | seen by the ranker or with a reference left |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| well-read adducts only | 328 | 379 | 392 | 99 | 60 % | 22 | 0.26 | 23 % |
| poorly read adducts only | 138 | 508 | 113 | 72 | 61 % | 13 | 0.25 | 14 % |

#### By stratum

| dataset | stratum | adduct group | molecules | MRR@25 | ranker cosine place | GLACIER place | fragment place |
|---|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | never seen, no reference left, PubChem-only answer | well-read adducts only | 144 | 0.360 [0.298, 0.425] | 0.17 [0.12, 0.21] | 0.19 [0.15, 0.24] | 0.28 [0.23, 0.34] |
| CASMI 2022 transfer | never seen, no reference left, PubChem-only answer | poorly read adducts only | 57 | 0.225 [0.149, 0.307] | 0.29 [0.21, 0.37] | 0.26 [0.15, 0.37] | 0.29 [0.23, 0.37] |
| CASMI 2022 transfer | never seen, no reference left, PubChem-only answer | difference: poorly read only minus well-read only |  | -0.136 [-0.241, -0.029] | 0.12 [0.03, 0.21] | 0.06 [-0.05, 0.18] | 0.01 [-0.07, 0.10] |
| CASMI 2022 transfer | never seen, no reference left, annotated answer | well-read adducts only | 109 | 0.523 [0.447, 0.593] | 0.20 [0.16, 0.25] | 0.21 [0.16, 0.26] | 0.31 [0.26, 0.35] |
| CASMI 2022 transfer | never seen, no reference left, annotated answer | both | 1 | 0.250 [0.250, 0.250] | 0.18 [0.18, 0.18] | 0.13 [0.13, 0.13] | 0.50 [0.50, 0.50] |
| CASMI 2022 transfer | never seen, no reference left, annotated answer | poorly read adducts only | 61 | 0.358 [0.264, 0.456] | 0.32 [0.25, 0.40] | 0.26 [0.20, 0.34] | 0.27 [0.21, 0.34] |
| CASMI 2022 transfer | never seen, no reference left, annotated answer | difference: poorly read only minus well-read only |  | -0.165 [-0.282, -0.040] | 0.12 [0.03, 0.21] | 0.06 [-0.03, 0.14] | -0.03 [-0.11, 0.05] |
| CASMI 2022 transfer | the other 95 | well-read adducts only | 75 | 0.819 [0.735, 0.896] | 0.10 [0.06, 0.13] | 0.14 [0.09, 0.19] | 0.27 [0.22, 0.33] |
| CASMI 2022 transfer | the other 95 | poorly read adducts only | 20 | 0.587 [0.396, 0.775] | 0.28 [0.15, 0.42] | 0.19 [0.09, 0.32] | 0.26 [0.17, 0.37] |
| CASMI 2022 transfer | the other 95 | difference: poorly read only minus well-read only |  | -0.232 [-0.442, -0.018] | 0.18 [0.05, 0.33] | 0.06 [-0.05, 0.19] | -0.01 [-0.12, 0.12] |
| CASMI 2017 | never seen by the ranker | well-read adducts only | 49 | 0.497 [0.383, 0.602] | 0.20 [0.14, 0.27] | 0.13 [0.08, 0.18] | 0.31 [0.24, 0.38] |
| CASMI 2017 | seen by the ranker | well-read adducts only | 115 | 0.639 [0.566, 0.711] | 0.12 [0.09, 0.16] | 0.15 [0.11, 0.19] | 0.27 [0.23, 0.30] |
| Enveda natural products | all | well-read adducts only | 110 | 0.832 [0.774, 0.888] | 0.09 [0.06, 0.13] | 0.09 [0.06, 0.12] | 0.30 [0.25, 0.34] |
| Enveda natural products | all | both | 53 | 0.870 [0.781, 0.943] | 0.11 [0.08, 0.16] | 0.13 [0.08, 0.18] | 0.26 [0.20, 0.32] |
| Enveda natural products | all | poorly read adducts only | 8 | 0.750 [0.500, 0.938] | 0.27 [0.10, 0.50] | 0.40 [0.16, 0.64] | 0.31 [0.15, 0.47] |
| Enveda natural products | all | difference: poorly read only minus well-read only |  | -0.082 [-0.355, 0.143] | 0.17 [0.00, 0.40] | 0.31 [0.07, 0.57] | 0.01 [-0.15, 0.18] |

### 2. The spectrum's content

#### Content by spectrum adduct

| dataset | adduct | spectra | peaks (median) | fragment peaks (median) | peaks the fragment scorer keeps (median) | precursor's share of the intensity (median) | share above the fragment region (median) | fragment scorer's weight on the intact ion (mean) | precursor m/z (median) | highest collision energy, eV (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | [M+CH2O2-H]- | 175 | 20 | 16 | 17 | 0.00 | 0.00 | 0.01 | 585 | not recorded |
| CASMI 2022 transfer | [M+Cl]- | 59 | 13 | 12 | 12 | 0.00 | 0.00 | 0.05 | 441 | not recorded |
| CASMI 2022 transfer | [M+H]+ | 478 | 43 | 24 | 24 | 0.00 | 0.00 | 0.00 | 336 | not recorded |
| CASMI 2022 transfer | [M+NH4]+ | 188 | 34 | 27 | 27 | 0.00 | 0.00 | 0.00 | 528 | not recorded |
| CASMI 2022 transfer | [M+Na]+ | 176 | 15 | 11 | 11 | 0.11 | 0.11 | 0.00 | 475 | not recorded |
| CASMI 2022 transfer | [M-H]- | 308 | 26 | 14 | 14 | 0.00 | 0.00 | 0.00 | 371 | not recorded |
| CASMI 2017 | [M+H]+ | 142 | 39 | 26 | 26 | 0.10 | 0.10 | 0.00 | 360 | 30 |
| CASMI 2017 | [M-H]- | 93 | 21 | 10 | 10 | 0.39 | 0.39 | 0.00 | 431 | 35 |
| Enveda natural products | [M+CH2O2-H]- | 37 | 32 | 14 | 15 | 0.00 | 0.10 | 0.09 | 502 | 50 |
| Enveda natural products | [M+Cl]- | 4 | 31 | 22 | 24 | 0.06 | 0.42 | 0.17 | 457 | 50 |
| Enveda natural products | [M+H]+ | 218 | 114 | 34 | 34 | 0.00 | 0.01 | 0.00 | 314 | 50 |
| Enveda natural products | [M+K]+ | 8 | 46 | 8 | 8 | 0.24 | 0.54 | 0.00 | 464 | 50 |
| Enveda natural products | [M+NH4]+ | 28 | 242 | 106 | 40 | 0.00 | 0.00 | 0.01 | 506 | 50 |
| Enveda natural products | [M+Na]+ | 35 | 30 | 10 | 10 | 0.43 | 0.54 | 0.00 | 401 | 50 |
| Enveda natural products | [M-2H2O+H]+ | 1 | 98 | 65 | 40 | 0.00 | 0.00 | 0.00 | 259 | 35 |
| Enveda natural products | [M-H2O+H]+ | 6 | 142 | 47 | 40 | 0.05 | 0.05 | 0.00 | 206 | 50 |
| Enveda natural products | [M-H]- | 95 | 49 | 22 | 22 | 0.04 | 0.05 | 0.00 | 372 | 50 |

Fragment peaks: at or above 1 % of the base peak and below the intact molecule's ion minus 1.5 Da (the [M+H]+ of an [M+NH4]+ spectrum, the [M-H]- of a formate or chloride spectrum). The share above the fragment region holds the precursor and the intact ion.

#### Does the place depend on the content once the adduct is held? (per spectrum, linear fits)

| dataset | term | spectra | molecules | poorly read adduct: effect alone | poorly read adduct: effect with the content held | log(1 + fragment peaks) | share above the fragment region | precursor m/z / 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | ranker cosine (mean of three) | 1196 | 404 | 0.15 [0.09, 0.20] | 0.12 [0.07, 0.18] | -0.028 [-0.057, 0.001] | 0.194 [0.058, 0.339] | -0.002 [-0.012, 0.009] |
| CASMI 2022 transfer | GLACIER | 1062 | 360 | 0.07 [0.01, 0.13] | 0.07 [0.01, 0.13] | 0.030 [0.002, 0.057] | 0.235 [0.061, 0.405] | 0.004 [-0.008, 0.015] |
| CASMI 2022 transfer | fragment | 1194 | 404 | 0.01 [-0.04, 0.05] | -0.02 [-0.07, 0.02] | 0.034 [0.007, 0.062] | 0.105 [-0.020, 0.228] | 0.025 [0.016, 0.034] |
| CASMI 2017 | ranker cosine (mean of three) | 229 | 158 | no poorly read adduct | no poorly read adduct | -0.043 [-0.085, -0.003] | -0.061 [-0.221, 0.089] | 0.003 [-0.018, 0.022] |
| CASMI 2017 | GLACIER | 229 | 158 | no poorly read adduct | no poorly read adduct | -0.047 [-0.092, 0.000] | -0.020 [-0.177, 0.136] | -0.005 [-0.022, 0.013] |
| CASMI 2017 | fragment | 228 | 158 | no poorly read adduct | no poorly read adduct | -0.020 [-0.074, 0.031] | 0.085 [-0.073, 0.240] | -0.014 [-0.034, 0.006] |
| Enveda natural products | ranker cosine (mean of three) | 428 | 169 | 0.21 [0.13, 0.29] | 0.17 [0.09, 0.26] | 0.019 [-0.006, 0.043] | 0.206 [0.068, 0.356] | 0.002 [-0.011, 0.013] |
| Enveda natural products | GLACIER | 386 | 169 | 0.21 [0.10, 0.33] | 0.22 [0.09, 0.35] | -0.001 [-0.029, 0.030] | 0.015 [-0.121, 0.152] | -0.004 [-0.019, 0.010] |
| Enveda natural products | fragment | 424 | 169 | 0.03 [-0.03, 0.09] | 0.08 [0.01, 0.16] | 0.041 [0.011, 0.072] | 0.021 [-0.095, 0.137] | -0.010 [-0.029, 0.006] |

Coefficients of a linear fit of the answer's within-formula place (0 first, 1 last) on one spectrum; positive is worse; intervals by bootstrap over molecules.


Within the molecule (molecules with spectra of both kinds; each molecule's mean taken out, so the compound is held):

| dataset | term | spectra | molecules | poorly read adduct: effect alone | with the content held | log(1 + fragment peaks) | share above the fragment region |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | ranker cosine (mean of three) | 149 | 52 | 0.18 [0.11, 0.26] | 0.14 [0.07, 0.21] | 0.005 [-0.067, 0.082] | 0.185 [-0.146, 0.507] |
| Enveda natural products | GLACIER | 59 | 22 | 0.12 [0.05, 0.19] | 0.10 [-0.03, 0.21] | 0.000 [-0.079, 0.086] | 0.103 [-0.185, 0.505] |
| Enveda natural products | fragment | 143 | 50 | 0.07 [-0.01, 0.14] | 0.08 [-0.03, 0.18] | 0.011 [-0.044, 0.077] | -0.005 [-0.207, 0.242] |

#### Outcome by the number of spectra (per molecule)

| dataset | adduct group | spectra | molecules | MRR@25 | ranker cosine place | GLACIER place | fragment place | modes of the molecules (+, -, or both) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | poorly read adducts only | 3 | 134 | 0.338 [0.272, 0.403] | 0.30 [0.25, 0.35] | 0.25 [0.20, 0.31] | 0.27 [0.23, 0.32] | + (57), +- (1), - (76) |
| CASMI 2022 transfer | well-read adducts only | 3 | 320 | 0.516 [0.467, 0.561] | 0.16 [0.13, 0.18] | 0.19 [0.16, 0.21] | 0.28 [0.26, 0.31] | + (218), - (102) |
| CASMI 2017 | well-read adducts only | 1 | 92 | 0.522 [0.438, 0.604] | 0.19 [0.14, 0.24] | 0.15 [0.11, 0.20] | 0.30 [0.25, 0.35] | + (70), - (21) |
| CASMI 2017 | well-read adducts only | 2 | 72 | 0.692 [0.601, 0.775] | 0.10 [0.06, 0.14] | 0.13 [0.09, 0.18] | 0.25 [0.20, 0.31] | +- (72) |
| Enveda natural products | both | 2 | 9 | 0.722 [0.444, 1.000] | 0.10 [0.05, 0.15] | 0.13 [0.04, 0.23] | 0.19 [0.14, 0.25] | + (5), +- (4) |
| Enveda natural products | both | 3 | 44 | 0.901 [0.823, 0.973] | 0.11 [0.07, 0.16] | 0.13 [0.07, 0.19] | 0.27 [0.20, 0.34] | + (11), +- (33) |
| Enveda natural products | poorly read adducts only | 3 | 5 | 0.800 [0.600, 1.000] | 0.21 [0.09, 0.34] | 0.41 [0.12, 0.70] | 0.25 [0.05, 0.46] | + (1), +- (3), - (1) |
| Enveda natural products | well-read adducts only | 1 | 22 | 0.850 [0.714, 0.970] | 0.14 [0.04, 0.26] | 0.11 [0.04, 0.20] | 0.26 [0.16, 0.36] | + (18), - (4) |
| Enveda natural products | well-read adducts only | 2 | 24 | 0.706 [0.565, 0.833] | 0.11 [0.05, 0.19] | 0.14 [0.08, 0.21] | 0.31 [0.21, 0.41] | + (4), +- (18), - (2) |
| Enveda natural products | well-read adducts only | 3 | 64 | 0.874 [0.812, 0.928] | 0.07 [0.04, 0.11] | 0.06 [0.04, 0.09] | 0.30 [0.25, 0.36] | + (32), +- (29), - (3) |

Groups of at least 5 molecules. CASMI 2022 transfer has three spectra for 455 of its molecules, all of one adduct; CASMI 2017's two-spectrum molecules have one spectrum of each mode.

#### Outcome by fragment-peak tertile, adduct group held (per molecule)

| dataset | adduct group | fragment peaks per spectrum (tertile of the dataset) | molecules | MRR@25 | ranker cosine place | GLACIER place | fragment place |
|---|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | well-read adducts only | fewest (up to 14) | 84 | 0.543 [0.449, 0.636] | 0.23 [0.17, 0.30] | 0.20 [0.14, 0.26] | 0.26 [0.21, 0.31] |
| CASMI 2022 transfer | well-read adducts only | middle (14 to 26) | 107 | 0.600 [0.526, 0.677] | 0.13 [0.10, 0.18] | 0.13 [0.10, 0.17] | 0.28 [0.23, 0.33] |
| CASMI 2022 transfer | well-read adducts only | most (above 26) | 137 | 0.441 [0.375, 0.513] | 0.14 [0.10, 0.18] | 0.22 [0.18, 0.27] | 0.32 [0.27, 0.37] |
| CASMI 2022 transfer | both | middle (14 to 26) | 1 | 0.250 [0.250, 0.250] | 0.18 [0.18, 0.18] | 0.13 [0.13, 0.13] | 0.50 [0.50, 0.50] |
| CASMI 2022 transfer | poorly read adducts only | fewest (up to 14) | 70 | 0.245 [0.169, 0.329] | 0.39 [0.31, 0.47] | 0.29 [0.20, 0.37] | 0.31 [0.24, 0.37] |
| CASMI 2022 transfer | poorly read adducts only | middle (14 to 26) | 49 | 0.409 [0.299, 0.527] | 0.24 [0.17, 0.32] | 0.21 [0.13, 0.30] | 0.25 [0.18, 0.33] |
| CASMI 2022 transfer | poorly read adducts only | most (above 26) | 19 | 0.483 [0.306, 0.679] | 0.18 [0.09, 0.27] | 0.28 [0.18, 0.39] | 0.27 [0.18, 0.36] |
| CASMI 2017 | well-read adducts only | fewest (up to 13) | 47 | 0.500 [0.389, 0.612] | 0.19 [0.12, 0.27] | 0.16 [0.10, 0.22] | 0.29 [0.22, 0.37] |
| CASMI 2017 | well-read adducts only | middle (13 to 26) | 61 | 0.652 [0.556, 0.745] | 0.14 [0.09, 0.19] | 0.12 [0.08, 0.17] | 0.27 [0.21, 0.32] |
| CASMI 2017 | well-read adducts only | most (above 26) | 55 | 0.628 [0.516, 0.727] | 0.12 [0.07, 0.17] | 0.16 [0.10, 0.23] | 0.28 [0.22, 0.34] |
| Enveda natural products | well-read adducts only | fewest (up to 22) | 31 | 0.795 [0.674, 0.909] | 0.15 [0.06, 0.24] | 0.08 [0.04, 0.12] | 0.24 [0.16, 0.33] |
| Enveda natural products | well-read adducts only | middle (22 to 48) | 38 | 0.904 [0.825, 0.974] | 0.05 [0.03, 0.09] | 0.10 [0.05, 0.15] | 0.29 [0.22, 0.37] |
| Enveda natural products | well-read adducts only | most (above 48) | 41 | 0.795 [0.697, 0.882] | 0.09 [0.05, 0.15] | 0.09 [0.04, 0.14] | 0.34 [0.27, 0.40] |
| Enveda natural products | both | fewest (up to 22) | 21 | 0.857 [0.714, 0.976] | 0.07 [0.05, 0.10] | 0.07 [0.03, 0.13] | 0.19 [0.14, 0.26] |
| Enveda natural products | both | middle (22 to 48) | 16 | 0.887 [0.713, 1.000] | 0.16 [0.07, 0.25] | 0.18 [0.07, 0.31] | 0.25 [0.16, 0.36] |
| Enveda natural products | both | most (above 48) | 16 | 0.871 [0.717, 1.000] | 0.12 [0.05, 0.21] | 0.14 [0.07, 0.23] | 0.34 [0.22, 0.45] |
| Enveda natural products | poorly read adducts only | fewest (up to 22) | 5 | 1.000 [1.000, 1.000] | 0.20 [0.07, 0.33] | 0.20 [0.02, 0.50] | 0.35 [0.14, 0.54] |
| Enveda natural products | poorly read adducts only | middle (22 to 48) | 3 | 0.333 [0.000, 0.500] | 0.38 [0.09, 0.97] | 0.73 [0.51, 0.96] | 0.23 [0.07, 0.53] |

The difference, poorly read adducts only minus well-read adducts only, at the same fragment-peak tertile:

| dataset | tertile | poorly read molecules | well-read molecules | MRR@25 difference | ranker cosine place difference | GLACIER place difference |
|---|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | fewest | 70 | 84 | -0.298 [-0.415, -0.175] | 0.15 [0.05, 0.25] | 0.09 [-0.02, 0.20] |
| CASMI 2022 transfer | middle | 49 | 107 | -0.191 [-0.332, -0.050] | 0.11 [0.03, 0.20] | 0.07 [-0.02, 0.18] |
| CASMI 2022 transfer | most | 19 | 137 | 0.041 [-0.156, 0.247] | 0.04 [-0.06, 0.14] | 0.06 [-0.05, 0.17] |
| Enveda natural products | fewest | 5 | 31 | 0.205 [0.095, 0.330] | 0.05 [-0.11, 0.22] | 0.13 [-0.06, 0.43] |

#### Collision energy (CASMI 2017 and Enveda natural products; not recorded for CASMI 2022 transfer)

| dataset | highest energy of the spectrum | spectra | molecules | ranker cosine place | GLACIER place | fragment place | fragment peaks (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2017 | 0 to 30 eV | 33 | 32 | 0.18 [0.10, 0.27] | 0.11 [0.05, 0.17] | 0.34 [0.24, 0.43] | 13 |
| CASMI 2017 | 30 to 50 eV | 194 | 124 | 0.16 [0.13, 0.19] | 0.20 [0.17, 0.23] | 0.28 [0.25, 0.31] | 17 |
| CASMI 2017 | 50 to more eV | 2 | 2 | 0.03 [0.02, 0.03] | 0.03 [0.02, 0.04] | 0.30 [0.28, 0.31] | 21 |
| Enveda natural products | 0 to 30 eV | 28 | 28 | 0.12 [0.06, 0.19] | 0.12 [0.07, 0.19] | 0.22 [0.16, 0.28] | 20 |
| Enveda natural products | 30 to 50 eV | 125 | 99 | 0.15 [0.12, 0.19] | 0.15 [0.11, 0.20] | 0.31 [0.27, 0.34] | 32 |
| Enveda natural products | 50 to more eV | 275 | 147 | 0.19 [0.16, 0.22] | 0.16 [0.14, 0.19] | 0.34 [0.32, 0.37] | 26 |

Intervals over spectra.

### 3. Distinguishing evidence: the answer against the candidate placed first (answer at places 2 to 25)

| dataset | molecules | first-placed candidate of the answer's formula | no peak explained by one and not the other | no peak explained differently at all | kept peaks per spectrum (median) | peaks only the answer explains, per spectrum (median) | peaks only the first explains, per spectrum (median) | weight only the answer explains (mean) | weight only the first explains (mean) | weight both explain (mean) | intensity only the answer explains (mean) | intensity only the first explains (mean) | molecules where the answer explains more weight alone than the first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | 198 | 191 | 43 % (86) | 42 % (83) | 18 | 0.0 | 0.0 | 0.03 [0.02, 0.04] | 0.04 [0.03, 0.05] | 0.27 [0.24, 0.31] | 0.03 [0.02, 0.04] | 0.05 [0.03, 0.07] | 28 % |
| CASMI 2017 | 73 | 73 | 48 % (35) | 47 % (34) | 18 | 0.0 | 0.0 | 0.03 [0.02, 0.05] | 0.06 [0.03, 0.10] | 0.34 [0.29, 0.39] | 0.02 [0.01, 0.04] | 0.04 [0.02, 0.06] | 19 % |
| Enveda natural products | 34 | 34 | 59 % (20) | 59 % (20) | 28 | 0.0 | 0.0 | 0.01 [0.00, 0.01] | 0.05 [0.02, 0.08] | 0.30 [0.24, 0.37] | 0.00 [0.00, 0.01] | 0.05 [0.02, 0.09] | 15 % |

Weight: the fragment scorer's peak weight (square-root intensity, summing to 1 over a spectrum's kept peaks), per spectrum, averaged over the molecule's usable spectra. Intensity: the peak's share of the spectrum's raw intensity.

| dataset | molecules | fragment term: first minus answer (score units) | favours the first | favours the answer | level | whole lead of the first | of it: ranker cosine | GLACIER | analogue | prior | whole lead where no peak tells them apart |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | 198 | 0.06 [0.00, 0.12] | 32 % | 28 % | 40 % | 2.67 [2.40, 2.99] | 1.25 [0.98, 1.54] | 0.70 [0.46, 0.95] | 0.04 [-0.03, 0.10] | 0.63 [0.39, 0.88] | 2.42 [2.03, 2.83] |
| CASMI 2017 | 73 | 0.09 [-0.05, 0.26] | 30 % | 23 % | 47 % | 2.02 [1.61, 2.50] | 1.36 [0.96, 1.84] | 1.00 [0.59, 1.43] | -0.09 [-0.24, 0.06] | -0.35 [-0.73, -0.02] | 1.62 [1.18, 2.18] |
| Enveda natural products | 34 | 0.19 [0.06, 0.36] | 29 % | 15 % | 56 % | 1.09 [0.74, 1.55] | 0.93 [0.54, 1.32] | 0.48 [0.22, 0.76] | 0.04 [-0.09, 0.16] | -0.55 [-0.79, -0.33] | 1.00 [0.53, 1.64] |

#### The answer and its isomers share the explained peaks (every molecule with a shortlisted answer)

| dataset | molecules | n | weight the answer explains | intensity the answer explains | share of the isomers that explain the answer's explained peaks (weighted) | the answer's explained weight that some isomer also explains |
|---|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | all | 407 | 0.34 [0.32, 0.37] | 0.38 [0.35, 0.41] | 0.49 [0.47, 0.52] | 0.98 [0.97, 0.99] |
| CASMI 2022 transfer | answer first | 165 | 0.41 [0.37, 0.45] | 0.45 [0.41, 0.50] | 0.43 [0.39, 0.47] | 0.96 [0.94, 0.98] |
| CASMI 2022 transfer | answer beaten (places 2 to 25) | 198 | 0.31 [0.27, 0.34] | 0.34 [0.30, 0.38] | 0.52 [0.49, 0.56] | 0.99 [0.97, 1.00] |
| CASMI 2017 | all | 158 | 0.39 [0.36, 0.43] | 0.31 [0.28, 0.34] | 0.59 [0.56, 0.63] | 1.00 [0.99, 1.00] |
| CASMI 2017 | answer first | 76 | 0.42 [0.38, 0.47] | 0.32 [0.28, 0.37] | 0.54 [0.49, 0.59] | 0.99 [0.98, 1.00] |
| CASMI 2017 | answer beaten (places 2 to 25) | 73 | 0.37 [0.32, 0.43] | 0.30 [0.26, 0.35] | 0.62 [0.57, 0.67] | 1.00 [1.00, 1.00] |
| Enveda natural products | all | 169 | 0.33 [0.30, 0.36] | 0.32 [0.29, 0.35] | 0.57 [0.53, 0.60] | 1.00 [0.99, 1.00] |
| Enveda natural products | answer first | 130 | 0.34 [0.31, 0.38] | 0.32 [0.29, 0.36] | 0.54 [0.51, 0.58] | 0.99 [0.98, 1.00] |
| Enveda natural products | answer beaten (places 2 to 25) | 34 | 0.31 [0.25, 0.38] | 0.33 [0.25, 0.41] | 0.65 [0.58, 0.72] | 1.00 [1.00, 1.00] |

#### The lost score these findings touch

| dataset | molecules | lost score (sum of 1 - reciprocal place) | answer beaten at places 2 to 25 | of them, no peak tells the answer from the first | poorly read adducts only | their excess over the well-read rate | negative mode only | its excess over the positive-only rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | 468 | 251.1 | 58 % (198) | 25 % (86) | 36 % (138) | 10 % | 44 % (182) | 8 % |
| CASMI 2017 | 164 | 66.2 | 77 % (73) | 35 % (35) | 0 % (0) | none | 15 % (21) | -0 % |
| Enveda natural products | 171 | 27.3 | 74 % (34) | 42 % (20) | 7 % (8) | 2 % | 5 % (13) | -1 % |

Each cell: the share of the dataset's lost score on those molecules (their number). The groups overlap; an excess is what the group loses beyond the comparison group's rate, the part a cause of that group could account for.

### 4. The ceiling from real spectra (the query's own twins hidden)

| dataset | molecules | answer with a reference spectrum (any adduct) | under the query's adduct | best cosine, any adduct (mean) | best cosine, same adduct | best cosine, same adduct and instrument class | best entropy similarity, same adduct | GLACIER's comparison with the real spectrum, same adduct | GLACIER's comparison with its simulation of the answer (the same molecules) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | 468 | 90 | 76 | 0.69 [0.63, 0.75] | 0.79 [0.75, 0.82] | 0.78 [0.75, 0.82] | 0.70 [0.65, 0.74] | 0.79 [0.74, 0.84] | 0.46 [0.40, 0.52] |
| CASMI 2017 | 164 | 143 | 136 | 0.75 [0.72, 0.78] | 0.74 [0.71, 0.77] | 0.70 [0.66, 0.73] | 0.63 [0.60, 0.66] | 0.71 [0.67, 0.74] | 0.41 [0.38, 0.44] |
| Enveda natural products | 171 | 169 | 167 | 0.77 [0.74, 0.79] | 0.77 [0.74, 0.79] | 0.67 [0.61, 0.72] | 0.72 [0.70, 0.74] | 0.81 [0.79, 0.83] | 0.52 [0.49, 0.56] |

Per query spectrum, the best over the answer's reference spectra, then the mean over the molecule's spectra; the mean over molecules [95 % interval].

#### Real reference spectra by adduct and instrument match (pairs of a query spectrum and the answer's reference spectra)

| dataset | adduct | instrument class | pairs | molecules | best cosine per query spectrum (median) | best entropy (median) | GLACIER's comparison (median) | best cosine at 0.7 or more |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | other | other | 2271 | 58 | 0.04 | 0.12 | 0.04 | 7 % |
| CASMI 2022 transfer | other | same | 2907 | 68 | 0.09 | 0.23 | 0.08 | 10 % |
| CASMI 2022 transfer | same | other | 1554 | 52 | 0.77 | 0.68 | 0.80 | 60 % |
| CASMI 2022 transfer | same | same | 1910 | 72 | 0.84 | 0.75 | 0.85 | 77 % |
| CASMI 2017 | other | other | 6106 | 136 | 0.46 | 0.50 | 0.48 | 29 % |
| CASMI 2017 | other | same | 2543 | 115 | 0.12 | 0.32 | 0.14 | 19 % |
| CASMI 2017 | same | other | 2345 | 135 | 0.75 | 0.66 | 0.74 | 59 % |
| CASMI 2017 | same | same | 1221 | 113 | 0.75 | 0.63 | 0.73 | 59 % |
| Enveda natural products | other | other | 44719 | 166 | 0.44 | 0.53 | 0.54 | 24 % |
| Enveda natural products | other | same | 348 | 37 | 0.05 | 0.13 | 0.05 | 1 % |
| Enveda natural products | same | other | 25573 | 167 | 0.86 | 0.81 | 0.88 | 77 % |
| Enveda natural products | same | same | 267 | 46 | 0.77 | 0.72 | 0.78 | 59 % |

#### What a perfect [M+H]+ simulation can read of each adduct (GLACIER's term's own comparison, the query's twins hidden)

| dataset | query adduct | query spectra with an [M+H]+ reference of the answer | molecules | best comparison with an [M+H]+ reference, as the term reads it (mean) | best comparison with a reference of the query's own adduct (mean) | spectra with both | own adduct minus [M+H]+ (paired, per spectrum) | answer first by its [M+H]+ references (query spectra) | answer first by references of the query's adduct (query spectra) | the same by the plain cosine (every adduct read) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | [M+CH2O2-H]- | 9 | 3 | 0.02 | 0.74 | 3 | 0.63 [0.58, 0.70] | not measured | 83 % (6) | 67 % (6) |
| CASMI 2022 transfer | [M+H]+ | 138 | 46 | 0.82 | 0.82 | 138 | 0.00 [0.00, 0.00] | 83 % (93) | 83 % (93) | 82 % (93) |
| CASMI 2022 transfer | [M+NH4]+ | 21 | 7 | 0.34 | 0.78 | 15 | 0.29 [0.12, 0.44] | 25 % (12) | 100 % (6) | 100 % (6) |
| CASMI 2022 transfer | [M+Na]+ | 24 | 8 | not measured | not measured | 0 | not measured | not measured | not measured | 27 % (15) |
| CASMI 2022 transfer | [M-H]- | 27 | 9 | 0.11 | 0.71 | 21 | 0.56 [0.41, 0.70] | 25 % (12) | 33 % (9) | 33 % (9) |
| CASMI 2017 | [M+H]+ | 116 | 116 | 0.69 | 0.69 | 116 | 0.00 [0.00, 0.00] | 70 % (101) | 70 % (101) | 66 % (101) |
| CASMI 2017 | [M-H]- | 83 | 83 | 0.22 | 0.72 | 79 | 0.52 [0.44, 0.58] | 36 % (69) | 83 % (65) | 78 % (65) |
| Enveda natural products | [M+CH2O2-H]- | 32 | 25 | 0.21 | 0.71 | 27 | 0.48 [0.37, 0.59] | 50 % (26) | 80 % (15) | 93 % (15) |
| Enveda natural products | [M+Cl]- | 4 | 4 | 0.21 | 0.38 | 2 | 0.32 [0.00, 0.63] | 67 % (3) | not measured | not measured |
| Enveda natural products | [M+H]+ | 216 | 132 | 0.85 | 0.85 | 216 | 0.00 [0.00, 0.00] | 90 % (190) | 90 % (190) | 88 % (190) |
| Enveda natural products | [M+K]+ | 8 | 8 | not measured | not measured | 0 | not measured | not measured | not measured | not measured |
| Enveda natural products | [M+NH4]+ | 28 | 23 | 0.58 | 0.67 | 26 | 0.05 [-0.06, 0.16] | 59 % (22) | 83 % (12) | 92 % (12) |
| Enveda natural products | [M+Na]+ | 33 | 33 | not measured | not measured | 0 | not measured | not measured | not measured | 64 % (22) |
| Enveda natural products | [M-H2O+H]+ | 6 | 6 | 0.80 | 0.73 | 5 | -0.06 [-0.12, -0.01] | 100 % (6) | 100 % (3) | 100 % (3) |
| Enveda natural products | [M-H]- | 89 | 77 | 0.36 | 0.82 | 89 | 0.48 [0.43, 0.53] | 51 % (74) | 83 % (69) | 86 % (69) |

GLACIER's term compares every comparable query spectrum with an [M+H]+ simulation (moved by -2 protons for a negative-mode query) and leaves [M+Na]+ and [M+K]+ out. Here a real [M+H]+ spectrum of each candidate stands in for the simulation: the best a perfect [M+H]+ simulator could do under the term's rule. Intervals over spectra.

#### Would ranking by real reference spectra put the answer first among its formula's candidates that have one?

| dataset | reference spectra read | similarity | molecules (answer and at least one isomer with a reference) | answer first by the real spectra | candidates with a reference (median) | answer first in the pipeline (library off) | first in both |
|---|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | the query's adduct | cosine | 43 | 74 % | 5 | 67 % | 51 % |
| CASMI 2022 transfer | the query's adduct | entropy | 43 | 74 % | 5 | 67 % | 53 % |
| CASMI 2022 transfer | the query's adduct | glacier style | 38 | 84 % | 5 | 71 % | 61 % |
| CASMI 2022 transfer | any adduct of the query's mode | cosine | 53 | 72 % | 5 | 66 % | 51 % |
| CASMI 2022 transfer | any adduct of the query's mode | entropy | 53 | 75 % | 5 | 66 % | 55 % |
| CASMI 2022 transfer | any adduct of the query's mode | glacier style | 44 | 84 % | 5 | 68 % | 59 % |
| CASMI 2017 | the query's adduct | cosine | 117 | 73 % | 10 | 42 % | 38 % |
| CASMI 2017 | the query's adduct | entropy | 117 | 74 % | 10 | 42 % | 38 % |
| CASMI 2017 | the query's adduct | glacier style | 117 | 74 % | 10 | 42 % | 38 % |
| CASMI 2017 | any adduct of the query's mode | cosine | 125 | 78 % | 10 | 43 % | 39 % |
| CASMI 2017 | any adduct of the query's mode | entropy | 125 | 78 % | 10 | 43 % | 39 % |
| CASMI 2017 | any adduct of the query's mode | glacier style | 125 | 78 % | 10 | 43 % | 41 % |
| Enveda natural products | the query's adduct | cosine | 139 | 81 % | 6 | 75 % | 63 % |
| Enveda natural products | the query's adduct | entropy | 139 | 86 % | 6 | 75 % | 67 % |
| Enveda natural products | the query's adduct | glacier style | 137 | 88 % | 6 | 74 % | 67 % |
| Enveda natural products | any adduct of the query's mode | cosine | 145 | 86 % | 6 | 74 % | 66 % |
| Enveda natural products | any adduct of the query's mode | entropy | 145 | 87 % | 6 | 74 % | 69 % |
| Enveda natural products | any adduct of the query's mode | glacier style | 145 | 88 % | 6 | 74 % | 69 % |

#### The same candidates, ranked by the pipeline and by real spectra (like for like)

| dataset | reference spectra read | candidates | molecules | candidates per molecule (median) | answer first by the real spectra (cosine) | answer first by the pipeline's score | answer first by the ranker's cosine | answer first by GLACIER's simulations | answer first by GLACIER's comparison with the real spectra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | the query's adduct | every candidate of the answer's formula with a reference | 43 | 5 | 74 % | 79 % | 67 % |  |  |
| CASMI 2022 transfer | the query's adduct | of them, those GLACIER scores | 28 | 3 |  |  |  | 75 % | 82 % |
| CASMI 2022 transfer | any adduct of the query's mode | every candidate of the answer's formula with a reference | 53 | 5 | 72 % | 79 % | 70 % |  |  |
| CASMI 2022 transfer | any adduct of the query's mode | of them, those GLACIER scores | 34 | 3 |  |  |  | 74 % | 82 % |
| CASMI 2017 | the query's adduct | every candidate of the answer's formula with a reference | 117 | 10 | 73 % | 59 % | 48 % |  |  |
| CASMI 2017 | the query's adduct | of them, those GLACIER scores | 113 | 6 |  |  |  | 55 % | 74 % |
| CASMI 2017 | any adduct of the query's mode | every candidate of the answer's formula with a reference | 125 | 10 | 78 % | 60 % | 49 % |  |  |
| CASMI 2017 | any adduct of the query's mode | of them, those GLACIER scores | 121 | 6 |  |  |  | 55 % | 79 % |
| Enveda natural products | the query's adduct | every candidate of the answer's formula with a reference | 139 | 6 | 81 % | 83 % | 68 % |  |  |
| Enveda natural products | the query's adduct | of them, those GLACIER scores | 122 | 4 |  |  |  | 68 % | 86 % |
| Enveda natural products | any adduct of the query's mode | every candidate of the answer's formula with a reference | 145 | 6 | 86 % | 82 % | 67 % |  |  |
| Enveda natural products | any adduct of the query's mode | of them, those GLACIER scores | 131 | 4 |  |  |  | 68 % | 87 % |

The last two columns hold the comparison of GLACIER's term fixed and change only the spectrum compared: GLACIER's simulation, or a real reference spectrum of each candidate (a perfect simulator of that spectrum).

<!-- end of the tables -->

## What was not measured

- The ranker's training exposure by adduct (how many training spectra of each adduct the checkpoints saw): another
  part of the study reads the models' training.
- Instrument effects on CASMI 2022 transfer and CASMI 2017: each dataset is one instrument class (Orbitrap, QTOF), so
  only the reference spectra vary in instrument.
- The collision energy of CASMI 2022 transfer: not recorded.
- Peaks that GLACIER's simulations (rather than the bond-cut fragments) tell apart: question 3 uses the fragment
  scorer's annotation only, as asked.
- The board-like condition (twins hidden) is used only for question 4; every other figure is library off.

## How to reproduce

From the worktree root (`/home/dean/mass-spec-study-spectrum`), on the CPU; every input is read-only, and the outputs go
to this checkout's `build/failure_study/spectrum/`:

```
for d in enveda_natural_products casmi2022_transfer casmi2017; do
  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_capture.py $d 3       # the stage re-run, checked
  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_per_spectrum.py $d 2  # per spectrum, per peak
  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_reference.py $d       # real reference spectra
  OMP_NUM_THREADS=4 .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_adduct_token.py $d 4  # the ranker's adduct input
done
.venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_analyse.py                                # the tables and the CSV
```

The capture takes about a minute per dataset and checks itself against the saved run's `ranked.parquet`; the
per-spectrum and reference steps take under a minute each; the adduct-input diagnostic embeds every query spectrum four
times with each checkpoint (7, 4 and 22 minutes for Enveda, CASMI 2017 and CASMI 2022 transfer on 4 threads) and checks
its "as read" cosines against the cosine caches. The scripts' docstrings say what each reads and writes.
