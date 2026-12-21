# The failure study: single cases read one by one

*The failure study of 19 November 2026, the part `cases`. Branch `study-cases`. Read, not fitted: no weight, no
term and no pipeline code is changed.*

This part reads 40 failures and 12 successes of the default set of weights one by one, the way a chemist would, to find
causes that statistics over all molecules could miss. The frame is the study's: the set
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (public board 0.420), library off, view
`up_to_3_spectra`, on CASMI 2022 transfer, CASMI 2017 and Enveda natural products. A **failure** is an answer that is
among the candidates and is not first. The **winner** is the candidate in place 1.

With 40 cases, every count on this page is a guide, not a measurement. One reader assigned the kinds; nobody checked
the reading of the spectra a second time.

## The answers

1. **Five kinds of failure cover the sample.** (1) A twin isomer that the spectrum cannot separate: 11 cases.
   (2) Another skeleton or class, but the spectrum shows only what both structures share: 12. (3) The spectrum holds
   evidence for the answer, and a term outweighs it: 9. (4) The spectrum points to the winner, through a misleading ion
   or a doubtful label: 6. (5) The answer's candidate row holds a non-standard structure: 2.
2. **About one failure in four is avoidable in principle** (11 of 40): the 9 of kind 3, where the spectrum (or, for
   2 of them, the library's reference spectra) favours the answer, 5 of them clearly; and the 2 of kind 5, which a
   fix of the stored structure would help. The other 29 are not avoidable with these spectra: the two structures give
   the same ions, or the ions favour the winner.
3. **The datasets fail in different ways.** Weighted to each dataset's real mix of places, twins are about 65 % of
   Enveda natural products' failures; on CASMI 2022 transfer's annotated answers half are kind 2, where the spectrum
   shows only a sugar loss, an adduct loss or generic terpene ions; on its PubChem-only answers about half are
   kind 3: in 2 of those 4 cases the prior's class share places an annotated isomer above the answer that the
   spectral terms prefer, in 2 GLACIER's term outweighs weak evidence. CASMI 2017 has no twin in its 8 cases and the
   most cases of kind 4 (3).
4. **Which term pushed the winner up most:** the ranker's cosine in 20 of 40 cases, GLACIER's term in 12, the prior
   in 5, the analogue term in 2, the fragment term in 1. The winner leads by less than 0.5 score units in 11 cases, 7
   of them twins: there the order is a coin toss between isomers.
5. **Successes differ from failures in one way I can name.** In 10 of 12 successes the ranker's cosine or GLACIER's
   term alone puts the answer first among its formula's shortlisted isomers; in failures this happens in 6 of 40.
   And the runner-up of a success is an annotated structure in 5 of 12, while the winner of a failure is annotated in
   32 of 40. Similarity does not separate them: the median Tanimoto similarity of the runner-up to the answer is 0.43
   in successes and of the winner 0.40 in failures. The ranker's cosine is the largest term of the score, so the first
   finding is partly what a success means; put simply, a molecule succeeds when no annotated isomer scores as well
   with the spectral models.
6. **Two causes that the statistics may not see.** First, a stored structure that is not the molecule's usual form:
   Enveda's emodin is held as a non-aromatic keto tautomer and fusidic acid as its carboxylate anion, and the
   structure-based terms read both badly (cases F39, F40). It is rare: a crude check flags 14 of the 792 answers of the
   three datasets, and by eye only 3 of them are such odd forms. Second, doubtful labels: in 3 cases (F19, F26, F37)
   the spectrum, and for F37 the reference spectra too (library cosine 0.88 for the winner against 0.56 for the
   answer), fit the winner and not the answer.
7. **The hidden test** (the section at the end): the records say what it is and which local dataset it is thought to
   resemble, but not the shares of its kinds of molecules.

## The failure kinds

Counts of the 40 failures by kind and stratum, then the share of each stratum's failures with each case weighted by
the number of failures it stands for (the sample drew two thirds from places 2 to 25 and one third from beyond place
25, which is not the failures' own mix).

| kind | avoidable in principle? | CASMI 2022 annotated (12) | CASMI 2022 PubChem-only (8) | CASMI 2017 (8) | Enveda (12) | all (40) |
|---|---|---:|---:|---:|---:|---:|
| 1. a twin isomer that the spectrum cannot separate | no | 3 | 2 | 0 | 6 | 11 |
| 2. another skeleton or class, but the spectrum shows only what both share | not with these spectra | 6 | 1 | 3 | 2 | 12 |
| 3. the spectrum holds evidence for the answer, and a term outweighs it | yes | 2 | 4 | 2 | 1 | 9 |
| 4. the spectrum points to the winner (a misleading ion or a doubtful label) | no | 1 | 1 | 3 | 1 | 6 |
| 5. the answer's candidate row holds a non-standard structure | yes, by a data fix | 0 | 0 | 0 | 2 | 2 |

| kind | CASMI 2022 annotated | CASMI 2022 PubChem-only | CASMI 2017 | Enveda |
|---|---:|---:|---:|---:|
| 1. twin | 0.30 | 0.23 | 0.00 | 0.65 |
| 2. shared ions only | 0.50 | 0.14 | 0.49 | 0.22 |
| 3. evidence outweighed | 0.15 | 0.49 | 0.22 | 0.03 |
| 4. points to the winner | 0.05 | 0.14 | 0.28 | 0.03 |
| 5. non-standard structure | 0.00 | 0.00 | 0.00 | 0.06 |

What each kind is:

1. **A twin isomer that the spectrum cannot separate.** The winner has the answer's skeleton and groups with one group,
   sugar, methyl or double bond in another place: a flavone 5-O- against 7-O-glycoside, diosmetin against chrysoeriol,
   esculin against cichoriin, an ursane against an oleanane acid. The spectra hold only ions that both give. Where
   the library holds reference spectra of both, the query matches them alike (esculin 0.92 against cichoriin 0.87,
   diosmetin 0.86 against chrysoeriol 0.84), or matches the winner's as well as a true match would (rhoifolin 0.92).
   The order is decided by small differences in the terms, or by the prior when one twin is PubChem-only (F13, F17).
   *Not avoidable from the spectrum.* A fix would have to be a prior that knows which twin nature makes more often.
2. **Shared ions only.** The winner is another skeleton of the same class (a grayanane against a labdane
   diterpenoid, a guaianolide against an eudesmanolide with the same esters) or another class, and the spectrum shows
   only what both share: the loss of a sugar chain whose aglycone leaves as a neutral, the loss of an adduct, generic
   hydrocarbon ions of terpenes, or noise. The ranker's cosine decides most of them (9 of 12) on evidence that, to my
   reading, is not there. *Not avoidable with these spectra*; perhaps with other energies or the other polarity.
3. **Evidence outweighed.** The spectrum favours the answer, and a term outweighs it. By the spectral models in 6
   cases: an oleanane saponin whose hexose-then-pentose losses and aglycone ion only the answer explains (F08), two
   cases seen only through the library's reference spectra (F28 0.54 against 0.25; F38 0.43 against 0.18), and three
   with weak evidence. By the prior's class share in 3 cases (F14, F16, F25): a PubChem-only answer that the
   spectral terms or the fragment term prefer loses to an annotated isomer. *Avoidable in principle.*
4. **The spectrum points to the winner.** In 3 cases a strong ion that a chemist reads as one group suits the winner:
   a methyl-radical loss read as a methoxy (F10), a CO2 loss read as a free acid (F21), a water-plus-CO2 loss read as a
   gibberellin acid (F27). In 3 cases the main ions do not fit the answer at all: a phthalate ion (F26), a
   pivaloyl ion and a phenylethylamine ion (F19), and a 6-methoxyflavone A-ring ion, with the winner's reference
   spectra matching better than the answer's (F37). *Not avoidable*: the pipeline did what the spectrum says, and these three labels deserve a
   second look.
5. **A non-standard structure.** The answer's candidate row holds emodin as a keto tautomer with a non-aromatic ring
   (F39) and fusidic acid as its carboxylate anion (F40). The key is right, because it is computed from the canonical
   tautomer, but the ranker's cosine, GLACIER's simulation and the analogue term read the odd structure badly.
   *Avoidable by a data fix*, and rare (see answer 6).

The answer's place among its formula's shortlisted isomers by each term, median per kind (1 is best; 'success' is the
12 successes):

| kind | ranker's cosine | GLACIER | fragment | analogue | prior |
|---|---:|---:|---:|---:|---:|
| 1. twin | 11 | 7 | 15 | 2 | 4 |
| 2. shared ions only | 24 | 10.5 | 13 | 7 | 3 |
| 3. evidence outweighed | 39 | 11 | 22 | 30 | 18 |
| 4. points to the winner | 42 | 63 | 40 | 36 | 11 |
| 5. non-standard structure | 68 | 55 | 22 | 68 | 1 |
| success | 1 | 1 | 5.5 | 2 | 4 |

Two answers of the 40 were outside the shortlist of 100 (F18 at place 121, F26 at place 1136), so GLACIER, the
fragment and the analogue terms never read them. The shortlist is not a main cause in this sample.

## The cases

Per stratum, a table row per case and then the reading. The SMILES are the candidate rows' own. *Tanimoto* is the
Morgan fingerprint similarity (radius 2, 2,048 bits) of the answer and the winner (for a success, place 2).
*Evidence in the spectrum* says whether the spectrum, read by a chemist, favours the answer; *pushed by* gives the
terms' differences, winner minus answer, in score units. The library cosines are the stage's own, with the query's
library twins hidden; they exist only where the library holds the molecule's spectra.

### CASMI 2022 transfer, annotated answers (never seen by the ranker, no reference spectrum left)

| case | molecule | place | answer | winner (place 1) | Tanimoto | adducts | kind |
|---|---|---:|---|---|---:|---|---|
| F01 | `ev-267a96c570e005ed` | 5 | Apigenin 5-O-neohesperidoside: `CC1OC(OC2C(Oc3cc(O)cc4oc(-c5ccc(O)cc5)cc(=O)c34)OC(CO)C(O)C2O)C(O)C(O)C1O` | Apigenin 7-neohesperidoside: `CC1OC(OC2C(Oc3cc(O)c4c(=O)cc(-c5ccc(O)cc5)oc4c3)OC(CO)C(O)C2O)C(O)C(O)C1O` | 0.82 | [M-H]- | 1 twin |
| F02 | `ev-0d5aeb6fd6b2ac72` | 13 | `N#CC=C1CCC(O)CC1OC1OC(CO)C(O)C(O)C1O` | `NCCc1ccc(O)c(OC2OC(CO)C(O)C(O)C2O)c1` | 0.30 | [M+Na]+ | 2 shared ions only |
| F03 | `ev-337b36dedd8ee8f6` | 16 | conyzanol B: `C=C1CCC2C(C)(C(=O)O)CCCC2(C)C1CCC1(O)C(OC)OC(OC)C1O` | `CC(=O)OC1C2CCC3C(C)(O)C4CC(O)C(C)(C)C4(O)C(O)CC13CC2(C)O` | 0.16 | [M+CH2O2-H]- | 2 shared ions only |
| F04 | `ev-338ce12f7eea4253` | 2 | methylharmine: `CCc1nccc2c1[nH]c1cc(OC)ccc12` | 1-ethyl-8-methoxy-9H-pyrido[3,4-b]indole: `CCc1nccc2c1[nH]c1c(OC)cccc12` | 0.56 | [M+H]+ | 1 twin |
| F05 | `ev-893df8e98c89bb4a` | 2 | `CC1=C2CC(C(C)(C)OC3OC(CO)C(O)C(O)C3O)CCC2(C)CCC1=O` | `CC1=CC(=O)CC2(C)CCC(C(C)(C)OC3OC(CO)C(O)C(O)C3O)CC12` | 0.54 | [M+H]+ | 1 twin |
| F06 | `ev-2b6671703ba03e21` | 2 | `CC1(C)OC(=O)C=CC2(C)C1CC(=O)C1(C)C2CCC(C)(C(OC2OC(CO)C(O)C(O)C2O)c2ccoc2)C12OC2C(=O)O` | `CC1(C)OC(=O)CC(OC2OC(CO)C(O)C(O)C2O)C2(C)C1CC(=O)C1(C)C2CCC2(C)C(c3ccoc3)OC(=O)C3OC321` | 0.47 | [M+NH4]+ | 2 shared ions only |
| F07 | `ev-699f33e3b4870303` | 3 | `CC1(C)C2CCC1(C)C(OC1OC(COC3OCC(O)(CO)C3O)C(O)C(O)C1O)C2` | `CC1(C)C2CCC(COC3OC(COC4OCC(O)(CO)C4O)C(O)C(O)C3O)C1C2` | 0.60 | [M+CH2O2-H]- | 2 shared ions only |
| F08 | `ev-326b46f65dfd51b3` | 19 | `COC(=O)C1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(OC6OCC(OC7OC(CO)C(O)C(O)C7O)C(O)C6O)C(C)(CO)C5CCC43C)C2C1` | `C[C@@H]1CC[C@@]2(CC[C@@]3(C(=CC[C@H]4[C@]3(CC[C@@H]5[C@@]4(CC[C@@H](C5(C)C)O[C@]6([C@H]([C@@H]([C@@H](CO6)O)O)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O)CO)C)C)[C@@H]2[C@H]1C)C(=O)O)C(=O)O` | 0.48 | [M+CH2O2-H]- | 3 evidence outweighed |
| F09 | `ev-09733de3db5ba48d` | 48 | `CCCC(O)c1ccc(=O)oc1CO` | `CC1CC(O)C=CC(O)C=CC(=O)O1` | 0.13 | [M+CH2O2-H]- | 2 shared ions only |
| F10 | `ev-b0da6d87fb8c43cf` | 78 | `CC1(O)C(=O)C=Cc2c1ccc(O)c2CO` | Eugenitin: `COc1cc2oc(C)cc(=O)c2c(O)c1C` | 0.12 | [M-H]- | 4 points to the winner |
| F11 | `ev-68e085893651eede` | 44 | `C=C1CCCC(C)(C)C12CC=C(C(=O)O)CC2` | Costic acid: `C=C(C(=O)O)C1CCC2(C)CCCC(=C)C2C1` | 0.30 | [M+H]+ | 2 shared ions only |
| F12 | `ev-fc6ec116cb4be897` | 28 | `CC(=O)OC(C1CC(C)C2C(O)(O1)C(O)C1(C)C3=CCC4C(C)(C)C(OC5OCC(O)C(O)C5O)CCC45CC35CCC21C)C(C)(C)O` | `C[C@@H]1[C@@H]([C@@H]([C@H]([C@@H](O1)OC(=O)[C@@]23CC[C@@]4(C(=CC[C@H]5[C@]4(CC[C@@H]6[C@@]5(C[C@@H]([C@@H]([C@@]6(C)C(=O)OC)O)O)C)C)[C@@H]2CC(CC3)(C)C)CO)O)O)O` | 0.21 | [M+CH2O2-H]- | 3 evidence outweighed |

- **F01** (same aglycone, same sugar, other attachment position (apigenin 5-O- vs 7-O-neohesperidoside); evidence in the spectrum: no; pushed by ranker cosine +0.94, analogue +0.41, GLACIER +0.26). The winner is apigenin 7-O-neohesperidoside (rhoifolin), the answer the rarer 5-O isomer: the same aglycone and the same disaccharide on another hydroxyl. The three [M-H]- spectra show the aglycone ion m/z 269.045 at 100 % after the loss of the disaccharide (C12H20O9) and a small rhamnose loss (m/z 431); both structures explain every peak, and the weak radical aglycone ion (268, 2 %) does not settle the position. The ranker's cosine, the analogue term (rhoifolin has many library relatives) and GLACIER each favour the well-known 7-O isomer by a little. The library agrees: the query matches rhoifolin's own reference spectra at a library cosine of 0.92, as well as a true match would.
- **F02** (another class (cyanogenic glucoside vs dopamine glucoside); evidence in the spectrum: no; pushed by ranker cosine +4.3). The answer is a cyanogenic glucoside (a hydroxylated cyclohexylidene-acetonitrile glucoside); the winner is dopamine 3-O-glucoside, a phenylethylamine glycoside of the same formula. The three [M+Na]+ spectra hold the sodiated precursor and a trace of a hexose loss; the rest is noise, so the spectra hold no evidence either way. The ranker's cosine on these sodium spectra, which it reads badly, decides (0.43 against 0.29); GLACIER does not read [M+Na]+.
- **F03** (another skeleton of the same class (labdane acid vs grayanotoxane diterpenoid); evidence in the spectrum: no; pushed by ranker cosine +4.7, prior +1.1 (npobt, popularity)). The answer is conyzanol B, a labdane diterpenoid acid with an acetal side chain; the winner is grayanotoxin I, a famous grayanane diterpenoid of the same formula (Tanimoto 0.16). The formate-adduct spectra show only the loss of formic acid to [M-H]- (m/z 411) and noise, so they hold no structural evidence. The ranker's cosine and the prior (the winner is sold and has 123 PubMed records) decide.
- **F04** (same skeleton, a group moved (7- vs 8-methoxy 1-ethyl-beta-carboline); evidence in the spectrum: no; pushed by GLACIER +0.52 against ranker -0.49: a tie (margin 0.07)). Answer and winner are 1-ethyl-beta-carbolines that differ only in where the methoxy group sits (7 against 8). The [M+H]+ spectra hold the precursor and the methyl-radical loss of an aromatic methoxy (m/z 212.094), which both give. The two spectral models split, and the winner leads by 0.07 score units: a coin toss between isomers that the spectrum cannot tell apart.
- **F05** (same skeleton, a group moved (eudesmane glucosides with the enone in another place); evidence in the spectrum: cannot tell; pushed by analogue +0.43, ranker cosine +0.22, against GLACIER -0.57: a tie (margin 0.09)). Both are 11-O-glucosides of eudesmane sesquiterpenoids with a methyl enone; the double bond and the ketone sit in other places of the bicyclic skeleton. The [M+H]+ spectra show the loss of glucose plus water (m/z 219.174) and a series of hydrocarbon ions, of which the strong m/z 111.080 (C7H11O+) may come from the enone ring, but neither structure explains it by a simple bond cut, and I cannot say which it favours. The terms split and the winner leads by 0.09.
- **F06** (same class, another arrangement (two limonoid glucosides: A-ring seco acid vs closed lactones); evidence in the spectrum: cannot tell; pushed by ranker cosine +2.8, analogue +0.75, against prior -1.0 and GLACIER -1.0). Both are limonoid 17-O-glucosides of the same formula: the answer has an opened D ring (a free acid beside the epoxide) and an unsaturated A-ring lactone; the winner has the D-ring lactone closed and the glucose on the A ring (Tanimoto 0.47). The [M+NH4]+ spectra are dominated by small hydrocarbon ions (m/z 161.060, 105.070) that bond cuts of neither structure explain; I cannot read the difference from them. The ranker's cosine and the analogue term decide against the prior and GLACIER, which both prefer the answer.
- **F07** (same sugar chain on another skeleton of the same class (bornyl vs pinanyl apiosyl-glucoside); evidence in the spectrum: no; pushed by ranker cosine +2.6). Both are monoterpene 6-O-apiosyl-glucosides: the answer on a bornane (camphane) alcohol, the winner on a pinane (myrtanyl) alcohol. The formate-adduct spectra show [M-H]- (m/z 447), the loss of the apiose (m/z 315) and sugar ions (m/z 161, 101, 71); the monoterpene leaves as a neutral and leaves no ion, so the spectra say nothing about which monoterpene it is. The ranker's cosine decides. The query matches the winner's reference spectra at a library cosine of 0.87: the two give the same spectrum.
- **F08** (same class, another aglycone and other sugars (oleanane methyl-ester saponin with hexose-pentose vs ursane diacid with two hexoses; winner PubChem-only); evidence in the spectrum: yes; pushed by ranker cosine +4.9, GLACIER +1.1, against the fragment term -0.7 and the prior -0.9). The answer is an oleanane saponin (a C-30 methyl ester, a C-28 acid) with a hexose on a pentose at C-3; the winner is an ursane-type diacid with two hexoses, a PubChem-only structure. The formate-adduct spectra read clearly: [M-H]- m/z 809, the loss of a hexose to m/z 647, then of a pentose to the aglycone ion m/z 515.337 (C31H47O6-), which the answer explains and the winner cannot (its sugars are two hexoses, its aglycone C30). The spectrum holds the evidence, the fragment term sees it, but the ranker's cosine (0.57 against 0.40) and GLACIER outweigh it.
- **F09** (another class (a 2-pyrone vs a ten-membered macrolide); evidence in the spectrum: cannot tell; pushed by ranker cosine +2.3, prior +1.1 (the NP share)). The answer is a small 2-pyrone with a hydroxybutyl and a hydroxymethyl group; the winner is a ten-membered macrolide (a decarestrictine-like lactone, Tanimoto 0.13). The weak formate-adduct spectra hold a few ions (m/z 153.091 after a CO2 loss from [M-H]-, 151.075, 135.080) among background peaks (m/z 146.960, 118.965); a CO2 loss suits a pyrone but also a lactone, so I cannot tell. The ranker's cosine and the natural-product-likeness share of the prior (3.2 against 1.3) put the macrolide first.
- **F10** (another class (a dihydronaphthalenone vs a methoxy-chromone, eugenitin); evidence in the spectrum: weak, and the main peak misleads; pushed by GLACIER +10.0, ranker cosine +4.7, against the fragment term -0.7). The answer is a fungal dihydronaphthalenone with a tertiary carbinol and a hydroxymethyl group; the winner is eugenitin, a methoxy-methyl-chromone. The [M-H]- spectra are dominated by a methyl-radical loss (m/z 204.042), which a chemist reads first as an aromatic methoxy, the winner's group; the water loss (m/z 201.055) and the C2H4O loss (m/z 175.039) suit the answer's aliphatic hydroxyls, and the fragment term sees them. GLACIER, which predicts the methoxy's methyl loss for eugenitin (cosine 0.76 against 0.20), and the ranker's cosine bury the answer at place 78.
- **F11** (another skeleton of the same class (chamigrane vs eudesmane sesquiterpene acid, costic acid); evidence in the spectrum: no; pushed by ranker cosine +2.4, prior +1.1, analogue +1.0). The answer is a spiro chamigrane sesquiterpene acid; the winner is costic acid, a eudesmane acid of the same formula (Tanimoto 0.30). The [M+H]+ spectra show the losses of water and of formic acid (m/z 217, 189) and the usual series of terpene hydrocarbon ions (m/z 81 to 147), which both skeletons give; nothing in them separates the two. The ranker's cosine, the analogue term and the prior (costic acid is common and sold) all favour the winner.
- **F12** (another class (a cimicifuga cycloartane xyloside acetate vs a PubChem-only oleanane ester glycoside); evidence in the spectrum: weak (an acetate ion suits the answer); pushed by ranker cosine +3.9). The answer is a 9,19-cyclolanostane xyloside with an acetylated side chain from Actaea; the winner is a PubChem-only oleanane with a methyl ester and a deoxyhexose ester (Tanimoto 0.21). The formate-adduct spectra are mostly noise; their base peak, m/z 59.013 (the acetate anion), suits the answer's acetyl group, but both structures explain it by a bond cut and the evidence is thin. The ranker's cosine (0.45 against 0.32) decides.

### CASMI 2022 transfer, PubChem-only answers (never seen by the ranker, no reference spectrum left)

| case | molecule | place | answer | winner (place 1) | Tanimoto | adducts | kind |
|---|---|---:|---|---|---:|---|---|
| F13 | `ev-5f6955832cb01f68` | 3 | `CC1CCC2C(C(CCC2(C13CC4=C(C=C5CN(C(=O)C5=C4O3)C(CCC(=O)O)C(=O)O)O)C)O)(C)C` | `CC1CCC2C(C)(C)C(O)CCC2(C)C12Cc1c(O)cc3c(c1O2)CN(C(CCC(=O)O)C(=O)O)C3=O` | 0.80 | [M+H]+ | 1 twin |
| F14 | `ev-7e616bb6691a2123` | 3 | `COC1=C(C=CC(=C1)C(=O)OC2=CC(=CC(=C2CC(=O)O)O)O)O` | `Cc1cc(O)cc(O)c1C(=O)Oc1c(O)cc(C)c(C(=O)O)c1O` | 0.28 | [M+NH4]+ | 3 evidence outweighed |
| F15 | `ev-f7842d45b1e80929` | 9 | `C1[C@@]([C@H]([C@@H](O1)OC[C@@H]2[C@H]([C@@H]([C@H]([C@@H](O2)OCC3=CC4=C(C=C3)OCO4)O)O)O)O)(CO)O` | `O=C(O)C(OC1OC(COC2OCC(O)C(O)C2O)C(O)C(O)C1O)c1ccccc1` | 0.32 | [M+CH2O2-H]- | 3 evidence outweighed |
| F16 | `ev-92d71ca00fc334b5` | 2 | `CC\1=CC(=O)N/C1=C\C=C(/C)\CC/C=C(\CCC=C(C)C)/C(=O)O` | `CC12CC=C3NC(=O)C=C3C1CCC13CC(CCC12)C(O)(CO)C3` | 0.15 | [M+H]+ | 3 evidence outweighed |
| F17 | `ev-098814e384784aeb` | 2 | `C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)OC[C@@H]2[C@H]([C@@H]([C@H]([C@@H](O2)OC3=C(C=CC(=C3)CC=C)O)O)O)O)O)O)O` | `C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)OC[C@@H]2[C@H]([C@@H]([C@H]([C@@H](O2)OC3=C(C=C(C=C3)CC=C)O)O)O)O)O)O)O` | 0.85 | [M+CH2O2-H]- | 1 twin |
| F18 | `ev-9235629f448407e8` | 121 | `C[C@@H]1C[C@H]2[C@@H](C(O[C@]3(C1[C@]4(CC[C@@]56C[C@@]57CC[C@@H](C(C7CCC6[C@@]4([C@H]3O)C)(C)C)O)C)O2)(C)C)O` | `CC(=C)[C@@H]1CC[C@H]2[C@@]3(CC[C@@H]([C@]3(CC[C@@]24[C@@]1(C4)CCC(=O)O)C)[C@H]5CC(OC5)[C@@H](C(C)(C)O)O)C` | 0.19 | [M+NH4]+ | 2 shared ions only |
| F19 | `ev-bfed4b3ff5b1955e` | 67 | `CC(C)CNC(=O)CC(C1=CC=CC=C1)O` | `CC(C)(C)C(=O)NCC(C1=CC=CC=C1)O` | 0.51 | [M+H]+ | 4 points to the winner |
| F20 | `ev-161a2e6ebe16fb62` | 29 | `CC(=CCC1=C2C(=C3C(=C1O)C(=O)C(=CO3)C4=CC(=C(C=C4)O)O)CC(C(O2)(C)C)O)C` | `C=C(C)C(O)Cc1c(O)cc2occ(-c3ccc(O)c(CC=C(C)C)c3O)c(=O)c2c1O` | 0.38 | [M-H]- | 3 evidence outweighed |

- **F13** (same skeleton, a group moved (the lactam carbonyl on the other side of an isoindolinone meroterpenoid; answer PubChem-only); evidence in the spectrum: no; pushed by prior +2.4 (the class), ranker cosine +1.8). Answer and winner are drimane-isoindolinone meroterpenoids with a glutamic-acid unit that differ only in which side of the isoindolinone carries the lactam carbonyl (Tanimoto 0.80). The [M+H]+ spectra show the loss of the drimane part (m/z 308.077) and ions of the isoindolinone-glutamate part, which have the same masses for both. The prior decides: the answer is PubChem-only and the winner, its annotated twin, takes the larger class share.
- **F14** (same class, another arrangement (two depsides of the same formula: a vanillate ester vs an orsellinate ester; answer PubChem-only); evidence in the spectrum: no (the key ions are isobaric); pushed by prior +3.6 (the class), against GLACIER -1.7 and analogue -1.1). Both are depsides: the answer is a vanillic-acid ester of a dihydroxyphenylacetic acid (PubChem-only), the winner an orsellinic-acid ester of a dihydroxy-methylbenzoic acid (annotated). The [M+NH4]+ spectra are dominated by m/z 151.039 (C8H7O3+), which is the vanilloyl ion of the answer but also the orsellinoyl ion of the winner, and m/z 169.050 is likewise shared. The spectral terms favour the answer (GLACIER 0.74 against 0.65, the analogue term), and the prior's class share alone puts the annotated winner first, by 0.44.
- **F15** (another class with the same sugars (piperonyl apiosyl-glucoside vs mandelic acid xylosyl-glucoside; answer PubChem-only); evidence in the spectrum: weak; pushed by GLACIER +3.3, ranker cosine +1.1, prior +0.6). The answer is a piperonyl-alcohol glycoside (a methylenedioxy-benzyl alcohol with apiose on glucose), PubChem-only; the winner is mandelic acid with xylose on glucose, annotated. The formate-adduct spectra show the pentose loss (m/z 313) and sugar ions; the aglycone anions of both would be C8H7O3- at m/z 151.040, so the masses do not separate them, and only the chemistry of the adduct (an acid would rather give [M-H]- than a formate adduct) speaks weakly for the answer. GLACIER and the ranker's cosine favour the winner.
- **F16** (another class (a PubChem-only linear polyene pyrrolinone acid vs an annotated pentacyclic diterpenoid lactam); evidence in the spectrum: yes, moderately (the spectral models agree on the answer); pushed by prior +3.3 (the class and the NP share), against GLACIER -2.0). The answer is a linear polyprenyl chain ending in a pyrrol-2-one ylidene and a carboxylic acid (PubChem-only); the winner is a pentacyclic diterpenoid with a fused pyrrolone (Tanimoto 0.15). In the [M+H]+ spectra the conjugated pyrrolinone ions (m/z 162.091, 148.075) and a series of acyclic hydrocarbon ions suit the answer, which explains more of the intensity by bond cuts; GLACIER (0.49 against 0.38) and the fragment term agree. The prior's class share and the natural-product-likeness of the polycyclic winner (3.3 against 1.9) outweigh them.
- **F17** (same aglycone, same sugar, other attachment position (hydroxychavicol 3-O- vs 4-O-rutinoside; answer PubChem-only); evidence in the spectrum: no; pushed by prior +1.05 (the class); margin 0.27). Answer and winner are rutinosides of hydroxychavicol (4-allylcatechol) that differ only in which of the two catechol hydroxyls carries the sugar. The formate-adduct spectra hold one ion, the aglycone anion m/z 149.060 after the loss of the whole rutinose, which both give. The spectral terms lean to the answer by a little; the class share of the prior (the winner is annotated) puts the winner first.
- **F18** (another skeleton of the same class (a cimigenol-type cycloartane vs a seco-triterpenoid acid, both PubChem-only); the answer left out of the shortlist; evidence in the spectrum: cannot tell; pushed by ranker cosine +5.9 (and GLACIER, absent for the answer, +8.2)). The answer is a cycloartane triterpenoid with a spiroketal side chain of the cimigenol type; the winner is a ring-A-seco triterpenoid acid with a tetrahydrofuran side chain (Tanimoto 0.19). The [M+NH4]+ spectra show sequential water losses (m/z 453, 435, 417) and a dense series of hydrocarbon ions that bond cuts of neither structure explain. The ranker's cosine (0.34 against 0.54) left the answer at place 121, outside the shortlist, so GLACIER, the fragment and the analogue terms never read it.
- **F19** (same class, another arrangement (N-isobutyl 3-hydroxy-3-phenylpropanamide vs N-(2-hydroxy-2-phenylethyl)pivalamide; both PubChem-only); evidence in the spectrum: the spectrum supports the winner (doubt about the label); pushed by GLACIER +7.9, ranker cosine +3.1, fragment +1.8). The two amides share the formula but join their parts the other way round. The [M+H]+ spectra hold a base peak C8H10N+ (m/z 120.081, the loss of pivalic acid) and the pivaloyl ion C5H9O+ (m/z 85.065); both need a phenyl-C-C-N chain or a tert-butyl-carbonyl, which the winner has and the answer lacks, and only the winner explains them by bond cuts. Every spectral term agrees with that reading; I cannot see how the answer would give these ions, so either it rearranges unusually or the label is doubtful.
- **F20** (same class, groups arranged otherwise (two prenylated isoflavones: a chromane ring and a catechol B ring vs open hydroxy-prenyl chains; answer PubChem-only); evidence in the spectrum: weak (B-ring ions suit the answer); pushed by GLACIER +3.8). Both are prenylated isoflavones: the answer closes one prenyl into a hydroxy-dimethylchromane ring and has a plain catechol B ring (PubChem-only); the winner keeps an open hydroxy-methylbutenyl chain and carries a prenyl on the B ring (annotated, Lupinus albus). The [M-H]- spectra are dominated by the loss of C4H8O (m/z 365.102), which both give; the small ions m/z 149.023 and 133.028 fit a B ring without a prenyl, the answer's, but they are weak. GLACIER (0.35 against 0.14) decides.

### CASMI 2017 (never seen by the ranker)

| case | molecule | place | answer | winner (place 1) | Tanimoto | adducts | kind |
|---|---|---:|---|---|---:|---|---|
| F21 | `ev-4273f8b478d02428` | 4 | `CC1CCC2(C)C(CC(O)C(O)C23CO3)C1(C)CCC1=CC(O)OC1=O` | `C[C@@]12CCC[C@@]([C@H]1[C@@H]([C@]34[C@H]2CC[C@H](C3)[C@](C4)(CO)O)C(=O)O)(C)C(=O)O` | 0.15 | [M+H]+,[M-H]- | 4 points to the winner |
| F22 | `ev-fb46ddcdeaa2b6d8` | 21 | `CC=C(C)C(=O)OC1(C)C(=O)OC2C1CCC1(C)C(OC(C)=O)CC=C(C)C21` | `CC=C(C)C(=O)OC1CC=C(C)C2C3OC(=O)C(C)C3CC(OC(C)=O)C12C` | 0.49 | [M+H]+ | 2 shared ions only |
| F23 | `ev-0975e8352276aec4` | 5 | Melilitocarpan B: `COc1ccc2c(c1O)OCC1c3ccc(O)cc3OC21` | `COc1cc(C2COc3cc(O)ccc3C2=O)ccc1O` | 0.37 | [M+H]+,[M-H]- | 2 shared ions only |
| F24 | `ev-8debabc0fce80b1f` | 2 | `C=C1C(=O)OC2C1CCC(C)=C1CCC(=O)OC12C` | `C=C1C(=O)OC2C=C(C)CCC=C(C(=O)O)CCC12` | 0.34 | [M+H]+ | 2 shared ions only |
| F25 | `ev-a61cef2eafb20874` | 3 | `CN1CCC2=CNC3=C2C(=C(C=C3)O)C1C4=CC=C(C=C4)O` | `CN1C(=O)C2(CCNC2c2ccc(O)cc2)c2ccccc21` | 0.24 | [M+H]+ | 3 evidence outweighed |
| F26 | `ev-d8fe903365e4e91b` | 1136 | `CC=CC#CC#CC=CC=CC(CCOC(C)=O)OC(C)=O` | `CCCCCOC(=O)C1=CC=CC=C1C(=O)OC/C=C/C#C` | 0.17 | [M+H]+ | 4 points to the winner |
| F27 | `ev-ef5a429ad30513fb` | 30 | `CC12C(=O)OC3CC4C5=C(CCC4C4(CCC1(O)OC4)C32)C(=O)CO5` | `C[C@]12[C@H]3[C@@H]([C@@]45C[C@@H](CC[C@H]4[C@@]3([C@@H]6[C@H]([C@@H]1O)O6)OC2=O)C(=C)C5)C(=O)O` | 0.16 | [M+H]+ | 4 points to the winner |
| F28 | `ev-1135055679bf1150` | 27 | `O=C(O)C1=Cc2cc(O)c(O)cc2C(c2ccc(O)c(O)c2)C1C(=O)O` | Psoromic acid: `COc1cc(C(=O)O)c2c(c1C)OC(=O)c1c(C)cc(O)c(C=O)c1O2` | 0.14 | [M-H]- | 3 evidence outweighed |

- **F21** (another skeleton of the same class (a clerodane hydroxybutenolide vs a PubChem-only kaurane diacid); evidence in the spectrum: weak (a CO2 loss leans to the winner's acids); pushed by ranker cosine +1.3, GLACIER +0.8, against analogue -0.6). The answer is a clerodane diterpenoid with a spiro-epoxide and a hydroxybutenolide; the winner is a PubChem-only kaurane-type diterpenoid with two carboxylic acids (Tanimoto 0.15); place 2 is the answer's twin with the butenolide's hydroxyl and carbonyl swapped. The QTOF spectra show a CO2 loss in negative mode (m/z 321.207), which a chemist reads first as a free acid, and a long series of water losses in positive mode, which both give. The ranker's cosine and GLACIER lean to the winner, the analogue term to the answer.
- **F22** (same ester groups on another skeleton of the same class (an eudesmanolide vs a guaianolide, both with an angelate or tiglate and an acetate); evidence in the spectrum: no; pushed by ranker cosine +4.8, GLACIER +3.5). Both are sesquiterpene lactones carrying the same two esters (a C5 unsaturated acid and an acetate): the answer on an eudesmane skeleton, the winner on a guaiane skeleton. The [M+H]+ spectrum shows the loss of both acids (m/z 231.137) and then water and CO; these ions have the same masses for both skeletons, and a short spectrum of four peaks cannot separate them. The ranker's cosine and GLACIER both prefer the winner.
- **F23** (another skeleton of the same class (a pterocarpan vs a methoxy-isoflavanone); evidence in the spectrum: cannot tell (mixed small ions); pushed by ranker cosine +1.7, against prior -1.5; margin 0.47). The answer is melilotocarpan B, a pterocarpan with a methoxy and two hydroxyls; the winner and place 2 are isoflavanones with a guaiacyl B ring (the methoxy and the hydroxyl swapped between them). The QTOF spectra show the methoxy's methyl-radical loss (m/z 270.053) in negative mode and m/z 123.044 in positive mode, which all three give; the small ions m/z 133.031 (only the answer) and 147.045 (only the winner) point in opposite directions. The ranker's cosine prefers the isoflavanones against the prior.
- **F24** (another skeleton of the same class (a seco-guaianolide with a second lactone vs a germacranolide acid); evidence in the spectrum: no (the key losses are isobaric); a tie; pushed by fragment +0.35, GLACIER +0.40, against ranker -0.70; margin 0.03). Both are alpha-methylene-gamma-lactone sesquiterpenoids: the answer has a second, six-membered lactone, the winner a ring of ten carbons with a free carboxylic acid. The [M+H]+ spectrum shows losses of water and of CH2O2 (m/z 217.122), which reads as formic acid from the winner's acid but is also water plus CO from the answer's lactones, and many hydrocarbon ions. The winner leads by 0.03: a coin toss.
- **F25** (another class (a PubChem-only aryl azepino-indole vs an annotated spiro-oxindole); evidence in the spectrum: yes (an ion only the answer explains); pushed by prior +3.6 (the class), against the fragment term -0.7). The answer is a 4-aryl tetrahydro-azepino-indole with an N-methyl (PubChem-only); the winner is an N-methyl spiro-pyrrolidine oxindole (annotated; Tanimoto 0.24). The [M+H]+ spectrum shows the loss of the hydroxyphenyl unit (m/z 189.101, both) and the loss of C3H7N (m/z 238.086, 19 %), the N-methyl-ethylamine bridge of the answer, which only the answer explains; the fragment term sees it. The spectral terms are level, and the class share of the prior puts the annotated winner first.
- **F26** (another class (an aliphatic polyacetylene diacetate vs a PubChem-only phthalate diester); the answer far outside the shortlist; evidence in the spectrum: the spectrum supports the winner (doubt about the label or the spectrum); pushed by ranker cosine +15.5, GLACIER +13.8, against prior -6.9). The answer is a C14 polyacetylene diacetate from burdock; the winner is a phthalate diester of a pentyl and a pentenynyl alcohol (PubChem-only). The [M+H]+ spectrum has as its main fragment m/z 149.023 (C8H5O3+), the protonated phthalic anhydride that marks every phthalate, and m/z 121.028; the answer has no aromatic ring and cannot give it. The ranker's cosine for the answer is 0.02, so it ends at place 1136; either the label is doubtful or the spectrum holds a phthalate contaminant.
- **F27** (another class (an annotated C19 polycyclic lactone vs a PubChem-only gibberellin-type acid); evidence in the spectrum: weak, against the answer (a water-plus-CO2 loss suits the winner's acid); pushed by ranker cosine +4.3, prior +1.8, analogue +1.1, against GLACIER -1.4). The answer is a C19 heptacyclic nor-terpenoid with a lactone, a hemiketal and a furanone; the winner is a gibberellin-type acid with an exocyclic methylene, a lactone and an epoxide (Tanimoto 0.16). The single [M+H]+ spectrum shows one fragment, the loss of H2O plus CO2 (m/z 285.150), which a chemist reads as a free acid beside a hydroxyl, the winner's; only the winner explains it. The ranker's cosine, the prior and the analogue term push the winner.
- **F28** (another class (a 1-aryl-dihydronaphthalene dicarboxylic acid lignan vs psoromic acid, a depsidone); evidence in the spectrum: yes, through the reference spectra (my reading of the ions was mixed); pushed by ranker cosine +5.4, GLACIER +4.3, prior +1.1). The answer is a cyclolignan with two carboxylic acids and two catechols; the winner is psoromic acid, a well-known depsidone with a methoxy, an aldehyde and an acid (Tanimoto 0.14). The [M-H]- spectrum shows the loss of CO2 (m/z 313), of two CO2 (m/z 269.080, the base peak), which suits the answer's two acids, and of CO2 plus methanol (m/z 281.044), which suits the winner's methoxy; my reading of the ions points both ways. Both have reference spectra, and they settle it: the query matches the answer's at a library cosine of 0.54 and psoromic acid's at 0.25. The ranker's cosine and GLACIER favour psoromic acid strongly all the same.

### Enveda natural products

| case | molecule | place | answer | winner (place 1) | Tanimoto | adducts | kind |
|---|---|---:|---|---|---:|---|---|
| F29 | `ev-7405d259e5f8df97` | 2 | (-)-Mesocorydaline: `COc1cc2c(cc1OC)C1C(C)c3ccc(OC)c(OC)c3CN1CC2` | `CCOc1c(OC)ccc2c1CN1CCc3cc(OC)c(OC)cc3C1C2` | 0.55 | [M+H]+ | 1 twin |
| F30 | `ev-85cd8c8452d2f771` | 2 | `O=c1ccc2cc(OC3OC(CO)C(O)C(O)C3O)c(O)cc2o1` | `O=c1ccc2cc(O)c(OC3OC(CO)C(O)C(O)C3O)cc2o1` | 0.93 | [M+H]+,[M-H]- | 1 twin |
| F31 | `ev-06df5c26fa65d7a6` | 3 | `O=C(O)CC1C(=O)OC2C3COC(=O)c4cc(O)c(O)c(O)c4-c4c(cc(O)c(O)c4O)C(=O)OC2C(OC(=O)c2cc(O)c(O)c4c2C1C(O)C(=O)O4)C(OC(=O)c1cc(O)c(O)c(O)c1)O3` | `O=C(OC1OC2COC(=O)c3cc(O)c(O)c(O)c3-c3c(cc(O)c(O)c3O)C(=O)OC(C1O)C2OC(=O)c1cc(O)c(O)c(O)c1-c1c(C(=O)O)cc(O)c(O)c1O)c1cc(O)c(O)c(O)c1` | 0.51 | [M+NH4]+ | 2 shared ions only |
| F32 | `ev-0ffdec290a86913c` | 2 | `CC1CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CC(O)C(O)C(C)(CO)C5CCC43C)C2C1C` | `CC1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CC(O)C(O)C(C)(CO)C5CCC43C)C2C1` | 0.73 | [M+NH4]+ | 1 twin |
| F33 | `ev-a600673c8e25cb03` | 2 | Diosmetin: `COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1O` | Chrysoeriol: `COc1cc(-c2cc(=O)c3c(O)cc(O)cc3o2)ccc1O` | 0.81 | [M+H]+,[M-H]- | 1 twin |
| F34 | `ev-14e8c0b6e21a74f7` | 2 | Honokiol: `C=CCc1ccc(O)c(-c2ccc(O)c(CC=C)c2)c1` | `C=CCc1ccc(O)c(-c2cc(C=CC)ccc2O)c1` | 0.52 | [M-H]- | 1 twin |
| F35 | `ev-c17a71ea6d300a1d` | 4 | `COc1cc(C2Oc3c(O)cc(C4Oc5cc(O)cc(O)c5C(=O)C4O)cc3C2CO)ccc1O` | `COc1cc(C2Oc3cc(C4Oc5cc(O)cc(O)c5C(=O)C4O)ccc3OC2CO)ccc1O` | 0.67 | [M+H]+,[M-H]- | 2 shared ions only |
| F36 | `ev-553133c960abcdee` | 2 | `CC1CCC2(OC1)OC1CC3C4CC=C5CC(OC6OC(CO)C(OC7OC(C)C(O)C(O)C7O)C(O)C6OC6OC(C)C(O)C(O)C6O)CCC5(C)C4CCC3(C)C1C2C` | `C[C@@H]1CC[C@@]2([C@H]([C@H]3[C@@H](O2)C[C@@H]4[C@@]3(CC[C@H]5[C@H]4CC=C6[C@@]5(CC[C@@H](C6)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O[C@H]8[C@@H]([C@@H]([C@H]([C@@H](O8)C)O[C@H]9[C@@H]([C@@H]([C@H]([C@@H](O9)C)O)O)O)O)O)C)C)C)OC1` | 0.91 | [M+H]+,[M+NH4]+ | 1 twin |
| F37 | `ev-310ea49e40a7b5f5` | 30 | Kaempferide: `COc1ccc(-c2oc3cc(O)cc(O)c3c(=O)c2O)cc1` | Hispidulin: `COc1c(O)cc2oc(-c3ccc(O)cc3)cc(=O)c2c1O` | 0.41 | [M+H]+,[M-H]- | 4 points to the winner |
| F38 | `ev-5ecad5c0ef007346` | 35 | `CC12CCC(O)CC1(O)CCC1C2CCC2(C)C(C3=CC(=O)OC3)CCC12O` | `CC12CCC(O)CC1CCC1C2CCC2(C)C(C3=CC(=O)OC3)C(O)CC12O` | 0.51 | [M+H]+ | 3 evidence outweighed |
| F39 | `ev-083fcd23cc8c93a5` | 48 | emodin: `Cc1cc(O)c2c(c1)C(=O)C1=C(C2=O)C(O)=CC(=O)C1` | 1,3,7-Trihydroxy-6-methylanthraquinone: `Cc1cc2c(cc1O)C(=O)c1c(O)cc(O)cc1C2=O` | 0.37 | [M+H]+,[M-H]- | 5 non-standard structure |
| F40 | `ev-c6ebd07fd87f9eb2` | 30 | `CC(=O)OC1CC2(C)C(CC(O)C3C4(C)CCC(O)C(C)C4CCC32C)C1=C(CCC=C(C)C)C(=O)[O-]` | Phytolaccagenic acid: `COC(=O)C1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(CO)C5CCC43C)C2C1` | 0.22 | [M+CH2O2-H]-,[M+K]+,[M-H]- | 5 non-standard structure |

- **F29** (same skeleton, a group moved (13-methyl tetramethoxy-tetrahydroprotoberberine, mesocorydaline, vs a 9-ethoxy trimethoxy isomer without the 13-methyl); evidence in the spectrum: weak (no ethylene loss, which an ethoxy would give); pushed by ranker cosine +0.74, GLACIER +0.62, against prior -1.5; margin 0.02). The answer is (-)-mesocorydaline, a well-known Corydalis alkaloid; the winner is the same tetrahydroprotoberberine skeleton with the methyl moved from C-13 onto an oxygen, making an ethoxy group. The timsTOF [M+H]+ spectra show the retro-Diels-Alder isoquinoline ion (m/z 192.102) and ions of the other half that both give; the absence of an ethylene loss, which aryl ethyl ethers show, speaks weakly for the answer. The spectral terms lean to the winner, the prior to the answer, and the winner leads by 0.02.
- **F30** (same aglycone, same sugar, other attachment position (esculin, the 6-O-glucoside, vs cichoriin, the 7-O-glucoside); evidence in the spectrum: no; pushed by ranker cosine +0.27; margin 0.02). The answer is esculin and the winner cichoriin: the same esculetin with one glucose on the 6- or the 7-hydroxyl. Every spectrum shows the loss of the glucose to the aglycone ion (m/z 177.019 in negative mode, 179.035 in positive mode) and the aglycone's own small ions, the same for both. The terms are level and the winner leads by 0.02: a coin toss between isomers that these spectra cannot separate. Both have reference spectra: the query matches esculin's at 0.92 and cichoriin's at 0.87, too close to decide.
- **F31** (same class, other acyl groups (chebulagic acid vs a geraniin-type ellagitannin); evidence in the spectrum: cannot tell; pushed by GLACIER +2.2, fragment +0.7, against prior -1.4 and ranker -0.8; margin 0.42). Both are ellagitannins of the same formula with a galloyl and a hexahydroxydiphenoyl group on glucose: the answer, chebulagic acid, has a chebuloyl group; the winner, from Geranium thunbergii, has an opened dehydro-hexahydroxydiphenoyl group instead. The [M+NH4]+ spectrum shows the loss of gallic acid (m/z 785.082) and ellagic-acid-type ions (m/z 321.025, 303.014), the first of which only the winner explains; I cannot say whether a chebuloyl ion is missing. GLACIER and the fragment term favour the winner, the prior and the ranker the answer.
- **F32** (same skeleton, a methyl moved (asiatic acid, an ursane, vs arjunolic acid, an oleanane); evidence in the spectrum: no; pushed by GLACIER +1.1, against ranker -1.1; margin 0.002). The answer is asiatic acid and the winner arjunolic acid: the same trihydroxy-triterpene-12-en-28-oic acid on an ursane or an oleanane skeleton, which differ only in where one ring-E methyl sits. The timsTOF [M+NH4]+ spectra hold water losses and a dense series of hydrocarbon ions that both skeletons give and that bond cuts do not explain. The two spectral models split, and the winner leads by 0.002.
- **F33** (same skeleton, a group moved (diosmetin, 4'-methoxy, vs chrysoeriol, 3'-methoxy); evidence in the spectrum: no; pushed by analogue +0.30; margin 0.25). Diosmetin (the answer) and chrysoeriol (the winner) are the same flavone with the methoxy and the hydroxyl of the B ring swapped. The timsTOF spectra in both modes show the methyl-radical loss (m/z 286.048) and retro-Diels-Alder ions (m/z 153.018, 133.030) that both give; their relative intensities can differ between the two, but no ion separates them. The analogue term tips the balance by 0.25. Both have reference spectra, and the query matches them alike (0.86 against 0.84).
- **F34** (same skeleton, groups moved (honokiol vs a biphenyl neolignan with one allyl isomerised to a propenyl and the hydroxyls placed otherwise); evidence in the spectrum: cannot tell; pushed by fragment +0.96, GLACIER +0.80, against prior -1.2; margin 0.67). The answer is honokiol, a very common neolignan; the winner is a rarely recorded isomer with one allyl group turned into a propenyl and both hydroxyls ortho to the biaryl bond. In the [M-H]- spectra the losses of CH3 and CH4 (m/z 250.099, 249.092) are explained only by the winner's propenyl methyl, while the losses of propene and C5H8 (m/z 223.077, 197.061) suit both; a chemist would hesitate. The fragment term and GLACIER follow the methyl losses, against the prior.
- **F35** (same class, another ring link (silychristin, a dihydrobenzofuran flavonolignan, vs silybin, a benzodioxane flavonolignan); evidence in the spectrum: cannot tell; pushed by ranker cosine +1.5, analogue +0.3; margin 1.5). The answer is silychristin and the winner silybin (places 2 and 3 are its isomers): the same taxifolin and coniferyl-alcohol units joined through a dihydrobenzofuran or a benzodioxane ring. The timsTOF spectra show losses of water, CO and formaldehyde from the precursor and taxifolin-type ions (m/z 153, 151, 125) that all of them give; the ions m/z 355 and 325 in negative mode may mark the benzofuran link, but I cannot say so with confidence. The ranker's cosine and the analogue term, which know silybin well, decide. Both have reference spectra; the query matches silychristin's a little better (0.62 against 0.56).
- **F36** (same aglycone and sugars, another linkage (dioscin, a branched rhamnose-glucose-rhamnose chain, vs a PubChem-only linear rhamnose-rhamnose-glucose chain on diosgenin); evidence in the spectrum: weak, and it leans to the winner; pushed by ranker cosine +0.64, GLACIER +0.64, fragment +0.35, against prior -1.1; margin 0.53). Both are diosgenin 3-O-trisaccharides of one glucose and two rhamnoses: the answer, dioscin, carries the two rhamnoses on two positions of the glucose; the winner chains them. The timsTOF spectra show the diosgenin ions (m/z 415.32, 397.31, 271.21, 253.20) and deoxyhexose ions (m/z 147.066, 129.055); a two-rhamnose ion (m/z 293.123) suits the winner's chain, but sugars move in protonated glycosides, so it is not proof. The spectral terms follow it, and the prior, which favours dioscin, loses by 0.53.
- **F37** (same class, groups moved (kaempferide, a 4'-methoxy flavonol, vs hispidulin, a 6-methoxy flavone); evidence in the spectrum: the spectrum supports the winner (doubt about the label); pushed by GLACIER +4.4, analogue +1.1, ranker cosine +0.8). The answer is kaempferide (methoxy on the B ring, a 3-hydroxyl); the winner is hispidulin (methoxy at C-6 of the A ring, no 3-hydroxyl). The [M+H]+ spectrum shows the methyl loss (m/z 286.048) and then m/z 168.007, 140.011 and 112.016 (C7H4O5, then two CO losses), the A-ring ion of a 6-methoxylated A ring after the methyl loss; a 5,7-dihydroxy A ring like kaempferide's gives m/z 153 instead. GLACIER and the analogue term read the same; to my reading the spectrum is hispidulin's, so the label or the sample is doubtful. The reference spectra agree with this reading: the query matches hispidulin's at a library cosine of 0.88 and kaempferide's at 0.56.
- **F38** (same skeleton, a hydroxyl moved (periplogenin, 3,5,14-trihydroxy, vs gitoxigenin, 3,14,16-trihydroxy cardenolide); evidence in the spectrum: yes, through the reference spectra (I could not read it from the ions); pushed by GLACIER +4.5, ranker cosine +3.6). Both are cardenolide aglycones with three hydroxyls; the answer carries one at C-5, the winner at C-16 beside the butenolide. The timsTOF [M+H]+ spectrum shows the losses of two and three waters (m/z 355, 337) and a dense series of hydrocarbon ions; I cannot read the hydroxyl's place from them. The reference spectra can: the query matches periplogenin's at a library cosine of 0.43 and gitoxigenin's at 0.18. GLACIER (0.65 against 0.39) and the ranker's cosine both prefer gitoxigenin all the same.
- **F39** (same class, groups moved (emodin vs 1,3,7-trihydroxy-6-methylanthraquinone); the answer's candidate SMILES is a non-aromatic keto tautomer; evidence in the spectrum: no (precursor-only spectra); pushed by ranker cosine +3.6, GLACIER +1.2, analogue +0.6, against prior -1.4). The answer is emodin, but its candidate row holds emodin as a keto tautomer with a non-aromatic ring (the key is right because it is computed from the canonical tautomer); the winner is an anthraquinone with the hydroxyls placed otherwise. Both timsTOF spectra hold almost nothing but the precursor, so the spectra cannot decide. The structure-based terms read the odd tautomer badly (the analogue term -0.67, the ranker's cosine 0.48 against 0.60), and that, not the spectrum, buries the most common anthraquinone at place 48.
- **F40** (another class (fusidic acid vs phytolaccagenic acid); the answer's candidate SMILES is the carboxylate anion, so its formula differs by one H; evidence in the spectrum: yes (the acetate ion and the acetic-acid loss suit the answer); pushed by ranker cosine +5.4, GLACIER +1.3, analogue +0.8). The answer is fusidic acid, but its candidate row holds it as the carboxylate anion (C31H47O6-); the winner is phytolaccagenic acid, an oleanane with a methyl ester. The spectra show what fusidic acid's acetate gives: the acetate anion m/z 59.015 in negative mode and the loss of acetic acid (m/z 495.290) from [M+K]+; the winner's methyl ester would lose methanol instead. The scorers read the charged structure badly (GLACIER 0.008, the ranker's cosine 0.37 against 0.54), and a drug with 1,847 PubMed records ends at place 30. Both have reference spectra; the query matches fusidic acid's a little better (0.50 against 0.43).

### Successes (answer first, at least 20 isomers of its formula among the candidates)

| case | dataset | molecule | answer (place 1) | place 2 | Tanimoto | margin | adducts |
|---|---|---|---|---|---:|---:|---|
| S01 | CASMI 2022 transfer | `ev-2853e31983617bfb` | `C/C=C/C=C/CCCC/C=C/C1=CC(=C(C(=O)O1)C)O` | `CC1=CC(C(CC1)C(=C)C)C2=C(C=C(C=C2OC)O)O` | 0.13 | 2.76 | [M+H]+ |
| S02 | CASMI 2022 transfer | `ev-835da276aef272f8` | `C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)O[C@@H]2[C@H]([C@H](CO[C@@H]2O[C@H]3CC[C@]4([C@H](C3(C)C)CC[C@@]5([C@@H]4C=CC6=C7[C@]([C@@]8(CCC7(CC[C@]65C)C(=O)O8)C)(C)O)C)C)O)O)O)O)O` | `C[C@H]1CC[C@@]2(CC[C@@]3(C(=CCC4[C@]3(CCC5[C@@]4(CC[C@@H]([C@@]5(C)C=O)O[C@H]6C[C@H]([C@@H]([C@H](O6)C(=O)O)O)O[C@H]7[C@@H]([C@H]([C@@H](CO7)O)O)O)C)C)[C@@H]2C1)C)C(=O)C` | 0.30 | 4.14 | [M+CH2O2-H]- |
| S03 | CASMI 2022 transfer | `ev-b308fc9d7fe91d23` | `COc1cc(C2Oc3c(OC)cc(C=CC(=O)O)cc3C2CO)ccc1O` | `COc1ccc(C2Oc3c(O)cc(C=CC(=O)O)cc3C2CO)cc1OC` | 0.79 | 3.40 | [M-H]- |
| S04 | CASMI 2022 transfer | `ev-ef22e9c53460e52e` | `COc1cc(C(c2ccc(O)c(OC)c2)C(C)C(C)CO)ccc1O` | `CC1Cc2c(O)c3c(c(O)c2O1)C1(C)CCC(O)C(C)(C)C1CC3=O` | 0.06 | 1.07 | [M-H]- |
| S05 | CASMI 2017 | `ev-7b0adf606fb5943b` | Norsalsolinol: `Oc1cc2c(cc1O)CNCC2` | `C1C(C2=C(O1)C=C(C=C2)O)CN` | 0.14 | 6.54 | [M+H]+ |
| S06 | CASMI 2017 | `ev-e9372b4415dabe58` | `COC1=C(C=CC(=C1)C2C3=CC(=C(C=C3CCN2)O)O)O[C@H]4[C@H](C([C@@H](C(O4)CO)O)O)O` | `CC1=C(C=C(C=C1)[C@@H]2C(CC3=C(C=C(C=C3O2)N)O)O[C@H]4C([C@H]([C@@H](C(O4)CO)O)O)O)O` | 0.34 | 8.73 | [M+H]+ |
| S07 | CASMI 2017 | `ev-f13beab739a2d501` | HYDRANGENOSIDE D: `C=CC1C(OC2OC(CO)C(O)C(O)C2O)OC=C(C(=O)OC)C1CC1CC(=O)CC(CCc2ccc(O)cc2)O1` | `C=CC1C(OC2OC(CO)C(O)C(O)C2O)OC=C(C(=O)OC)C1CC=CC(=O)CC(O)CCc1ccc(O)cc1` | 0.62 | 0.50 | [M+H]+,[M-H]- |
| S08 | CASMI 2017 | `ev-762182bd74d08465` | 163086-00-8: `O=C(CC(O)CCc1ccccc1)c1ccccc1` | `O=C(c1ccccc1)C(O)CCCc1ccccc1` | 0.51 | 4.27 | [M+H]+ |
| S09 | Enveda | `ev-b261856a0ef0c738` | `COC(=O)C1(Cc2ccc(O)c(CC=C(C)C)c2)OC(=O)C(O)=C1c1ccc(O)cc1` | `COC1=C(c2ccc(O)cc2)C(Cc2ccc(O)c(CC=C(C)C)c2)(C(=O)O)OC1=O` | 0.71 | 1.46 | [M+H]+,[M+NH4]+,[M-H]- |
| S10 | Enveda | `ev-95a99864c8e50194` | latanoprost: `CC(C)OC(=O)CCCC=CCC1C(O)CC(O)C1CCC(O)CCc1ccccc1` | `CC(C)OC1CCC2(C(C1)CCC3C2CC(C4(C3(CCC4C5=CC(=O)OC5)O)C)O)C` | 0.13 | 2.75 | [M+K]+,[M+Na]+,[M-H2O+H]+ |
| S11 | Enveda | `ev-4ea8a1d6e030f161` | Dictamnine: `COc1c2ccccc2nc2occc12` | `COC1=NC2=CC=CC=C2C3=C1C=CO3` | 0.54 | 9.14 | [M+H]+ |
| S12 | Enveda | `ev-deddec338e5c4adb` | `COC1CC2CCC(C)C(O)(O2)C(=O)C(=O)N2CCCCC2C(=O)OC(C(C)CC2CCC(n3cnnn3)C(OC)C2)CC(=O)C(C)C=C(C)C(O)C(OC)C(=O)C(C)CC(C)C=CC=CC=C1C` | `COC1CC2CCC(C)C(O)(O2)C(=O)C(=O)N2CCCCC2C(=O)OC(C(C)CC2CCC(n3ncnn3)C(OC)C2)CC(=O)C(C)C=C(C)C(O)C(OC)C(=O)C(C)CC(C)C=CC=CC=C1C` | 0.86 | 0.75 | [M+CH2O2-H]- |

What the successes show: in 10 of the 12 the runner-up is another skeleton or another arrangement that the spectral
models score clearly lower (margins of 1.1 to 9.1 score units), and in 10 of 12 the ranker's cosine or GLACIER's term
alone puts the answer first among its isomers. Two successes are close calls of the same kind that kind 1 loses: S12,
a rapamycin analogue with a tetrazole, against its tetrazole N-2 isomer (the query matches the reference spectra of
both at 0.67; margin 0.75), and S07, hydrangenoside D, against its ring-opened isomer (margin 0.50).

## The hidden test: what the records say

What is known:

- The competition is Enveda's "CASMI 2026 – Molecule ID From Mass Spectra" on Kaggle. Its hidden test holds about
  1,500 spectra of about 400 molecules. The local `test.parquet` is a placeholder of 1,213 rows copied from
  "enveda-180"; Kaggle replaces it with the hidden test when it reruns a notebook to score it
  (`data/competition/SOURCE.md`). The public board scores MRR@25.
- The records call **Enveda natural products** the closest public set to the hidden test (`AGENTS.md`;
  `pipeline/docs/pubchem-only-share.md`): it is Enveda's own natural-product example spectra from the competition's
  train file, measured on timsTOF. That is a statement about where the set comes from; I found no measurement of how
  closely it resembles the hidden test.
- **CASMI 2022 transfer** is the one local set whose readings have followed the public board: of eight board moves,
  six followed about 0.57 of the gain on its row of annotated answers never seen by the ranker with no reference
  spectrum left, but the factor was fitted on three of them, two later moves followed 0.26 and 0.35, and on 18 November
  2026 the row failed in sign (+0.123 on the row, −0.039 on the board) (`pipeline/results/evaluation/board_moves/forecast.md`,
  `AGENTS.md`). The records also say that CASMI 2022 transfer is not the hidden test: other instruments, other
  documentation (`pipeline/docs/pubchem-only-share.md`).
- The records sort the hidden test's molecules into three classes: public reference spectra exist; in PubChem or
  COCONUT without spectra; in no database (`pipeline/docs/formula-to-isomers.md`). They state that the hidden
  molecules are new to the ranker and that a minority have public reference spectra
  (`pipeline/results/evaluation/submission_2026-11-12.md`).

What is not known:

- The shares of those three classes in the hidden test. I found no primary source in the repository for the statement
  that a minority have reference spectra; the records assert it.
- How many hidden answers are PubChem-only. Enveda natural products has 1 PubChem-only answer in 168, CASMI 2022
  transfer's never-seen stratum 201 in 373; the records leave the hidden share open (`pipeline/docs/pubchem-only-share.md`).
- The hidden test's instruments, adducts, collision energies and polarity mix, and how its labels were established.
- `legacy-pipeline/docs/evaluation/competition-lineage.md` describes the archive's split and lineage contracts; it says
  nothing about the hidden test's make-up.

What this part adds, as a condition and not a forecast: if the hidden test fails as Enveda natural products does, most
of its failures are twins that no spectral term can separate (kind 1); if it fails as CASMI 2022 transfer does, half
are cases where the spectrum shows only shared ions (kind 2), and on PubChem-only answers the prior's class share
decides (kind 3).

## What I could not measure

- **A second reader.** One agent read every spectrum. The readings of small ions (F20, F23, F28, F34, F35) are
  uncertain, and the kinds were assigned by the same reader. The library check confirmed two readings (F01, F37),
  corrected two (F28, F38: evidence for the answer that I had not seen in the ions) and could not be run where the
  library holds neither structure.
- **Population shares.** 40 failures give a guide to the kinds, not their frequency: the weighted shares rest on 8 to
  12 cases per stratum. No interval is given, because none would be meaningful at this size.
- **Whether a twin is separable at other energies.** The spectra here have one to three energies; a twin of kind 1
  might separate at another energy or in MSn, which these data do not hold.
- **The labels.** F19, F26 and F37 look mislabelled or contaminated to my reading; I could not check the source
  records of the measurements.

## Reproduce

From the worktree's root, about 10 minutes in all (the three captures take 80 to 150 s each on 3 processes):

```
OMP_NUM_THREADS=3 .venv/bin/python -I pipeline/results/failure_study/scripts/cases_capture.py casmi2022_transfer 3
OMP_NUM_THREADS=3 .venv/bin/python -I pipeline/results/failure_study/scripts/cases_capture.py casmi2017 3
OMP_NUM_THREADS=3 .venv/bin/python -I pipeline/results/failure_study/scripts/cases_capture.py enveda_natural_products 3
.venv/bin/python -I pipeline/results/failure_study/scripts/cases_sample.py      # checks the places, then draws
.venv/bin/python -I pipeline/results/failure_study/scripts/cases_dossier.py     # one record per case
.venv/bin/python -I pipeline/results/failure_study/scripts/cases_summary.py     # cases.csv and the tables
.venv/bin/python -I pipeline/results/failure_study/scripts/cases_library.py     # the library cosines
.venv/bin/python -I pipeline/results/failure_study/scripts/cases_summary.py     # again, with the library cosines
.venv/bin/python -I pipeline/results/failure_study/scripts/cases_entries.py     # the section "The cases"
```

- `cases_capture.py` re-runs the ranking stage of the set on main's code with the saved run's inputs (its
  `record.json`), reads GLACIER's stores and the saved run's cache as stores and appends to no cache, and keeps every
  candidate's raw terms, the prior's parts and its full place in `build/failure_study/cases/<dataset>/all.parquet`.
  It checks that its first 100 places equal the saved run's `ranked.parquet`: same keys in the same order and the same
  scores for all 46,102, 16,300 and 17,045 rows; the prior equals its parts within 4e-15.
- `cases_sample.py` checks every molecule's place within the first 100 against the saved runs' per-molecule tables
  (468, 164 and 171 molecules, all equal), then draws with the seed 20261119 before any case is read. CASMI 2022
  transfer's stratum counts 372 molecules here against 373 on the standard page: one molecule (`ev-08845653671037ac`)
  has no spectrum and no candidate.
- `cases_dossier.py` writes one record per case to `build/failure_study/cases/dossiers/<case>.txt`: SMILES, formulas,
  COCONUT's names and classes (ClassyFire, NPClassifier; read from `data/coconut/` with pandas), RDKit hints, Tanimoto
  similarity and maximum common substructure, the terms, and the strongest peaks of each query spectrum with the
  formula of their neutral loss and which structure explains them by a bond cut (`pipeline/isomer_rank/fragments.py`).
- `cases_reading.txt` holds the reading of each failure, written by hand from those records; `cases_summary.py` holds
  the kinds assigned after every case was read and writes `cases.csv` (one row per case, key `dataset`,
  `molecule_id`).
