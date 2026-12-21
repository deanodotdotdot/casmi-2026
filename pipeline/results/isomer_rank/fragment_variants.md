# Fragment-term variants inside the formula: read, none adopted (17 November 2026)

**The result.** None of the variants of the fragment term makes it separate the answer from its isomers better than the term as built, and none moves the default set's reading beyond the noise. On the development folds the best variant ('b: ring opening 0.5, two acyclic cuts 0.25') gains +0.0025 [-0.0001, +0.0055] under no reference, pooled, against the term as built refitted the same way, and the worst ("a: idf over the molecule's shortlist, intensity^0.5") -0.0022 [-0.0054, +0.0011]. Inside the answer's formula, by the term alone, the term as built places the answer at a median of 18.75 (Enveda natural products) and 16.5 (Public natural products, never seen) among about 100 shortlisted isomers, and the variants at 17 to 25 (chance: about 50). The external check, read once with the variant chosen on the development folds, moves CASMI 2022 transfer's key row by +0.0011 [-0.0003, +0.0034] (172 molecules) and its PubChem-only answers by -0.0021 [-0.0089, +0.0031]: a forecast of 0.4093 to 0.4096 against 0.409. Nothing is shipped; the default set and its output are unchanged.

**Why.** The answer explains no peak that its isomers do not: of the intensity of the query's peaks, 0.0% (Enveda natural products) and 0.14% (Public natural products) is explained by the answer alone among the shortlisted candidates of its formula. Against each isomer the default set places above the answer, the isomer explains as many peaks or more in 70% and 72% of the pairs, and exactly the same peaks in 28% and 24%. A fragment of the answer is a fragment of most of its isomers, so weighting the peaks (by rarity, intensity or a floor), costing the explanations (bonds, rings, hydrogen shifts), cutting one bond deeper or reading nested fragments re-weights the same shared evidence.

## The harness

`scripts/fragment_variants.py` reads the default set's library-off run of each dataset with every raw scorer value (`scripts/fragment_variants_extract.py`: the shortlist, the first 100 and the SMILES), explains each shortlisted candidate's peaks with `fragments.py` (which kind of fragment and which hydrogen shift explains each peak; `scripts/fragment_sets.py` adds each fragment's atoms, one cut deeper and the nested peak pairs), computes a variant of the term, refits f, l and an as `fit.py --fit fragments --glacier-runs` does (a softmax over the answer's formula and class among the shortlist, the offset the ranker's score plus GLACIER's term, the development molecules of folds 0 to 4 that neither the ranker nor GLACIER saw, L2 1e-4), re-orders and assembles the library conditions as `pipeline_readings.py` does. Checks: the term as built is recomputed to 1e-15 on every shortlisted candidate; its refit on every fold gives the shipped f 3.0212, l -0.1639, an 2.2037; with the run's own score every place of the reading in the branch `pubchem-only-share` up to 100 is reproduced (0 differ on the 1,029 development molecules, the 2,341 molecules of GNPS timsTOF stress read and the 632 of the external check). The development readings are cross-fitted (weights fitted without the molecule's fold) and paired with the term as built refitted the same way.

## The diagnosis (development folds)

| | Enveda natural products | TIMS Bench plant standards | Public natural products, never seen |
|---|---|---|---|
| molecules (answer shortlisted with an isomer) | 166 | 17 | 792 |
| pairs: answer against an isomer placed above it | 450 | 9 | 3982 |
| pairs with exactly the same explained peaks | 28.2% | 33.3% | 24.4% |
| pairs where the isomer above explains as many peaks or more | 70.2% | 55.6% | 71.6% |
| pairs: peaks explained, answer / isomer above (medians) | 5.5 / 7 | 8 / 7 | 5 / 5 |
| pairs: share of intensity explained, answer / isomer above | 0.213 / 0.239 | 0.287 / 0.249 | 0.205 / 0.236 |
| molecules whose isomers all explain the same peaks | 0.0% | 0.0% | 1.0% |
| molecules whose answer explains no peak | 3.0% | 11.8% | 3.3% |
| answer's explained intensity by its best explanation: one acyclic cut / ring opening / two acyclic cuts | 61% / 20% / 18% | 66% / 26% / 8% | 63% / 19% / 19% |
| answer's explained intensity: no hydrogen shift / one | 46% / 54% | 62% / 38% | 50% / 50% |
| intensity no isomer of the formula explains | 32.4% | 33.2% | 41.5% |
| the same, one cut deeper | 20.4% | 26.8% | 33.4% |
| intensity the answer alone explains | 0.00% | 0.00% | 0.14% |

The term as built gives a peak no isomer explains 0 (its log ratio is log(0.2 / 0.2)), so those peaks already count for nothing.

## The variants (development folds)

Inside the formula: the answer's median place among the shortlisted candidates of its formula by the term alone (mid-rank for ties), Enveda natural products / Public natural products never seen; for a variant of the loss term, that term's. The readings: MRR@25, cross-fitted, paired with the term as built refitted the same way, 95 % bootstrap interval; (no ref.) hides every reference spectrum of the molecule, (board-like) hides the twins. TIMS Bench plant standards holds 17 molecules: its column counts the molecules that rise and fall.

| variant | inside the formula | f (all folds) | pooled, no ref. | pooled, board-like | Enveda, no ref. | Enveda, board-like | TIMS Bench, no ref.: rise / fall | Public NP never seen, no ref. |
|---|---|---:|---|---|---|---|---|---|
| base (the term as built) | 18.75 / 16.5 | 3.02 | +0.0004 [-0.0021, +0.0029] | +0.0007 [-0.0013, +0.0029] | +0.0034 [-0.0007, +0.0105] | +0.0027 [-0.0012, +0.0097] | 0 / 0 | -0.0002 [-0.0028, +0.0027] |
| a: idf over the formula, intensity^0 | 25.25 / 24 | 4.64 | +0.0013 [-0.0023, +0.0049] | -0.0001 [-0.0026, +0.0024] | -0.0028 [-0.0095, +0.0013] | +0.0003 [-0.0005, +0.0015] | 0 / 0 | +0.0022 [-0.0020, +0.0062] |
| a: idf over the formula, intensity^0.5 | 23 / 20 | 3.74 | -0.0007 [-0.0042, +0.0029] | -0.0013 [-0.0038, +0.0011] | +0.0004 [-0.0007, +0.0017] | +0.0003 [-0.0004, +0.0014] | 0 / 0 | -0.0009 [-0.0054, +0.0032] |
| a: idf over the formula, intensity^1 | 24.5 / 19.5 | 2.41 | -0.0010 [-0.0051, +0.0032] | -0.0001 [-0.0031, +0.0031] | +0.0021 [-0.0024, +0.0093] | +0.0030 [-0.0009, +0.0099] | 0 / 0 | -0.0016 [-0.0062, +0.0028] |
| a: idf over the molecule's shortlist, intensity^0.5 | 21.5 / 19.25 | 3.33 | -0.0022 [-0.0054, +0.0011] | -0.0016 [-0.0041, +0.0008] | +0.0007 [-0.0002, +0.0020] | +0.0003 [-0.0004, +0.0014] | 0 / 0 | -0.0028 [-0.0070, +0.0009] |
| a: log ratio weighted by idf | 24.75 / 21 | 2.00 | -0.0015 [-0.0044, +0.0015] | -0.0014 [-0.0036, +0.0004] | +0.0002 [-0.0011, +0.0016] | +0.0001 [-0.0010, +0.0014] | 0 / 0 | -0.0018 [-0.0057, +0.0017] |
| b: bonds broken (two-bond fragments 0.5) | 18 / 17.5 | 2.90 | +0.0014 [-0.0004, +0.0036] | +0.0004 [-0.0006, +0.0017] | -0.0013 [-0.0038, +0.0003] | -0.0005 [-0.0014, +0.0000] | 0 / 0 | +0.0019 [-0.0002, +0.0046] |
| b: ring opening 0.5, two acyclic cuts 0.25 (chosen) | 17.25 / 17 | 3.00 | +0.0025 [-0.0001, +0.0055] | +0.0013 [-0.0006, +0.0035] | -0.0002 [-0.0010, +0.0004] | -0.0004 [-0.0012, +0.0000] | 0 / 0 | +0.0031 [-0.0001, +0.0067] |
| b: hydrogen shift 0.5 | 18.5 / 18.25 | 3.31 | -0.0017 [-0.0046, +0.0010] | -0.0016 [-0.0042, +0.0008] | +0.0003 [-0.0008, +0.0015] | +0.0002 [-0.0010, +0.0015] | 0 / 0 | -0.0022 [-0.0057, +0.0010] |
| b: bonds and hydrogen shift (MetFrag-like counts) | 19 / 18.5 | 3.62 | +0.0003 [-0.0020, +0.0025] | -0.0006 [-0.0024, +0.0011] | -0.0003 [-0.0013, +0.0005] | -0.0005 [-0.0014, +0.0000] | 0 / 0 | +0.0004 [-0.0023, +0.0030] |
| b: two-bond fragments 1 (no cost) | 20.75 / 18.75 | 2.82 | -0.0009 [-0.0025, +0.0004] | -0.0007 [-0.0020, +0.0000] | -0.0013 [-0.0038, +0.0001] | -0.0005 [-0.0012, -0.0000] | 1 / 0 | -0.0011 [-0.0028, +0.0004] |
| d: share of intensity explained | 17 / 16.5 | 5.22 | -0.0001 [-0.0018, +0.0017] | +0.0003 [-0.0012, +0.0018] | +0.0009 [-0.0001, +0.0022] | +0.0007 [-0.0002, +0.0020] | 0 / 0 | -0.0003 [-0.0023, +0.0018] |
| d: intense peaks unexplained (penalty) | 21.5 / 20 | 5.31 | -0.0010 [-0.0033, +0.0014] | -0.0009 [-0.0026, +0.0003] | -0.0008 [-0.0028, +0.0010] | -0.0001 [-0.0012, +0.0012] | 0 / 0 | -0.0011 [-0.0042, +0.0018] |
| f: summed over spectra | 18.75 / 16.5 | 1.45 | -0.0002 [-0.0034, +0.0030] | -0.0019 [-0.0047, +0.0007] | +0.0013 [-0.0007, +0.0039] | +0.0014 [-0.0004, +0.0040] | 0 / 0 | -0.0005 [-0.0045, +0.0034] |
| g: peaks above 5 % of the base peak | 18.5 / 18.5 | 2.73 | -0.0008 [-0.0034, +0.0017] | -0.0015 [-0.0036, +0.0003] | +0.0001 [-0.0001, +0.0004] | +0.0001 [-0.0001, +0.0004] | 0 / 0 | -0.0009 [-0.0040, +0.0020] |
| g: peaks above 10 % of the base peak | 18.75 / 18.25 | 2.28 | -0.0013 [-0.0045, +0.0023] | -0.0014 [-0.0039, +0.0010] | -0.0005 [-0.0025, +0.0010] | +0.0003 [-0.0003, +0.0014] | 0 / 0 | -0.0015 [-0.0060, +0.0027] |
| eps 0.05 | 18.5 / 17 | 1.77 | +0.0001 [-0.0004, +0.0008] | -0.0002 [-0.0006, -0.0000] | -0.0002 [-0.0006, +0.0000] | -0.0002 [-0.0006, +0.0000] | 0 / 0 | +0.0002 [-0.0005, +0.0010] |
| eps 0.5 | 18.25 / 16.5 | 4.81 | +0.0001 [-0.0014, +0.0016] | +0.0001 [-0.0013, +0.0016] | +0.0005 [-0.0002, +0.0017] | +0.0005 [-0.0002, +0.0017] | 0 / 0 | -0.0000 [-0.0017, +0.0018] |
| intensity^1 weights | 20.25 / 17 | 2.15 | -0.0008 [-0.0038, +0.0026] | -0.0011 [-0.0033, +0.0011] | -0.0007 [-0.0025, +0.0010] | -0.0001 [-0.0014, +0.0013] | 0 / 0 | -0.0008 [-0.0046, +0.0029] |
| intensity^0 weights | 18.75 / 19 | 3.72 | +0.0006 [-0.0019, +0.0028] | -0.0008 [-0.0026, +0.0006] | +0.0000 [-0.0008, +0.0007] | -0.0003 [-0.0009, +0.0000] | 1 / 0 | +0.0005 [-0.0025, +0.0032] |
| c: one cut deeper, weight 0.25 | 17.75 / 17 | 2.88 | +0.0013 [-0.0010, +0.0038] | +0.0004 [-0.0015, +0.0023] | -0.0008 [-0.0036, +0.0017] | +0.0000 [-0.0022, +0.0022] | 1 / 0 | +0.0015 [-0.0013, +0.0045] |
| c: one cut deeper, weight 0.5 | 18.25 / 17.25 | 2.43 | +0.0012 [-0.0016, +0.0044] | +0.0004 [-0.0016, +0.0024] | -0.0014 [-0.0041, +0.0009] | -0.0004 [-0.0024, +0.0014] | 1 / 0 | +0.0010 [-0.0024, +0.0043] |
| c: one cut deeper, weight 1 | 21.75 / 22 | 1.71 | +0.0020 [-0.0015, +0.0057] | +0.0010 [-0.0013, +0.0039] | -0.0017 [-0.0044, +0.0004] | -0.0008 [-0.0027, +0.0009] | 1 / 0 | +0.0020 [-0.0021, +0.0063] |
| e: loss term off | 18.75 / 16.5 | 2.99 | -0.0000 [-0.0013, +0.0011] | -0.0000 [-0.0012, +0.0010] | +0.0004 [-0.0003, +0.0015] | +0.0004 [-0.0003, +0.0015] | 0 / 0 | -0.0001 [-0.0016, +0.0012] |
| e: nested peak pairs in place of the loss term | 22 / 22 | 2.60 | -0.0007 [-0.0027, +0.0011] | -0.0004 [-0.0022, +0.0011] | -0.0050 [-0.0121, +0.0002] | -0.0040 [-0.0109, +0.0006] | 1 / 0 | -0.0001 [-0.0021, +0.0017] |
| e: nested peak share in place of the loss term | 22.25 / 22.5 | 2.94 | +0.0001 [-0.0019, +0.0021] | -0.0003 [-0.0021, +0.0016] | -0.0013 [-0.0041, +0.0008] | -0.0003 [-0.0018, +0.0011] | 1 / 0 | +0.0002 [-0.0021, +0.0024] |
| e: nested pairs (kinds 1 to 3) in place of the loss term | 20.5 / 20.5 | 1.85 | +0.0011 [-0.0020, +0.0042] | +0.0002 [-0.0020, +0.0023] | -0.0010 [-0.0038, +0.0011] | +0.0004 [-0.0004, +0.0016] | 1 / 0 | +0.0014 [-0.0027, +0.0050] |
| e: nested peak pairs added to the loss term | 18.75 / 16.5 | 2.64 | -0.0014 [-0.0038, +0.0008] | -0.0008 [-0.0030, +0.0011] | -0.0049 [-0.0120, +0.0003] | -0.0039 [-0.0109, +0.0006] | 0 / 0 | -0.0007 [-0.0032, +0.0016] |
| a+d: idf and explained share added | 18.75 / 16.5 | 2.04 | +0.0002 [-0.0015, +0.0021] | +0.0006 [-0.0004, +0.0019] | +0.0009 [-0.0000, +0.0022] | +0.0008 [-0.0000, +0.0021] | 0 / 0 | +0.0001 [-0.0020, +0.0022] |
| peak tolerance 2.5 mDa or 5 ppm | 19 / 16.75 | 3.21 | -0.0005 [-0.0020, +0.0012] | -0.0001 [-0.0015, +0.0014] | -0.0016 [-0.0043, +0.0001] | -0.0003 [-0.0011, +0.0004] | 0 / 0 | -0.0003 [-0.0021, +0.0017] |
| peak tolerance 2.5 mDa or 5 ppm, ring opening 0.5, two acyclic cuts 0.25 | 18.75 / 17.5 | 3.20 | +0.0017 [-0.0012, +0.0048] | +0.0007 [-0.0015, +0.0031] | -0.0015 [-0.0041, +0.0003] | -0.0004 [-0.0012, +0.0000] | 0 / 0 | +0.0023 [-0.0011, +0.0059] |
| b and c: ring opening 0.5, two acyclic cuts 0.25, one cut deeper 0.125 | 17 / 17.25 | 2.97 | +0.0021 [-0.0005, +0.0048] | +0.0006 [-0.0013, +0.0026] | -0.0015 [-0.0045, +0.0009] | -0.0002 [-0.0017, +0.0013] | 0 / 0 | +0.0028 [-0.0004, +0.0061] |
| f: without the [M+Na]+ and [M+K]+ spectra | 19.25 / 17 | 2.71 | +0.0007 [-0.0025, +0.0040] | +0.0009 [-0.0015, +0.0033] | +0.0030 [-0.0008, +0.0098] | +0.0028 [-0.0010, +0.0097] | 0 / 0 | +0.0003 [-0.0038, +0.0040] |
| f: [M+H]+ and [M-H]- spectra only | 21 / 18.5 | 2.88 | +0.0008 [-0.0026, +0.0044] | +0.0009 [-0.0014, +0.0033] | -0.0025 [-0.0092, +0.0013] | +0.0003 [-0.0005, +0.0015] | 0 / 0 | +0.0015 [-0.0031, +0.0057] |

The first row reads the term as built cross-fitted against the shipped default set (fitted on every fold).

The variants: (a) each explained peak weighted by log((n + 1) / (k + 0.5)), k of the formula's n shortlisted isomers explaining it, with intensity to the power 0, 0.5 or 1; (b) the explanation's weight by its cost: kinds 1, 2, 3 are one acyclic cut, a ring opening (two bonds of one ring) and two acyclic cuts (no aromatic bond is ever cut); (c) a kind-2 or kind-3 fragment cut once more at an acyclic bond (a ring opening and a cut, or three cuts), weighted 0.125 to 1; (d) the share of intensity explained, or a penalty for intense peaks (10 % of the base peak) left unexplained; (e) the loss term off, or in its place (or beside it) a credit for pairs of explained peaks whose fragments are nested (the lighter a proper substructure of the heavier: a neutral loss between two fragment ions; fragments of kinds 1 to 4, or of kinds 1 to 3), as the sum over such pairs of the square root of the product of the two peaks' weights, or as the share of the weight in peaks of such a pair; (f) the spectra summed, not averaged, or only some adducts' spectra; (g) peaks below 5 or 10 % of the base peak dropped; and the smoothing eps and a tighter peak tolerance (2.5 mDa or 5 ppm). The archive's frag3 and bond-dissociation-energy scorers were not repeated.

## The choice, the guard and the external check

Chosen: **b: ring opening 0.5, two acyclic cuts 0.25**. Why: the largest pooled no-reference gain on the development folds against the base term refitted the same way (+0.0025 [-0.0001, +0.0055]; board-like +0.0013); no variant gains beyond the noise, so it is chosen only to read the external check once, as the protocol asks. Its weights on every development fold: f 2.9956, l -0.1577, an 2.1882.

The guard (the protocol's section of 13:40), read before the external check: GNPS timsTOF stress, the molecules the ranker never saw, folds 0 to 4, paired with the default set:

| GNPS timsTOF stress, never seen | n | no reference | board-like |
|---|---:|---|---|
| every answer | 2341 | -0.0001 [-0.0016, +0.0013] | -0.0003 [-0.0013, +0.0007] |
| annotated answers | 1841 | -0.0001 [-0.0016, +0.0013] | -0.0004 [-0.0013, +0.0002] |
| PubChem-only answers | 500 | -0.0002 [-0.0044, +0.0043] | +0.0004 [-0.0029, +0.0040] |

The external check, read once, board-like (twins hidden), paired by molecule with the default set:

| | n | default set | the variant | difference | rise / fall |
|---|---:|---:|---:|---|---|
| CASMI 2022 transfer: key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3795 | +0.0011 [-0.0003, +0.0034] | 8 / 5 |
| CASMI 2022 transfer: PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2651 | -0.0021 [-0.0089, +0.0031] | 12 / 9 |
| CASMI 2022 transfer: the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3179 | -0.0006 [-0.0045, +0.0025] | 20 / 14 |
| CASMI 2022 transfer: whole dataset | 468 | 0.4132 | 0.4127 | -0.0004 [-0.0034, +0.0020] | 21 / 14 |
| CASMI 2017, whole dataset | 164 | 0.7082 | 0.7088 | +0.0006 [-0.0008, +0.0030] | 4 / 4 |

The forecast (the board has moved by 0.26 to 0.57 of the key row's gain): 0.4093 to 0.4096 against 0.409, well inside the board's noise of 0.03. No other variant was read on the external check.

## Cost

Nothing ships. Measured on this box (load about 35) per shortlisted candidate: the structures of `fragments.py` 1.2 to 1.7 ms and the explanations by kind and hydrogen shift 0.07 to 0.09 ms; the atom sets with one cut deeper 2.6 ms (half of it the check against `fragments.py`; 100 fragments of kinds 1 to 3 and 270 of kind 4 per structure on Enveda natural products) and their explanations with the nested pairs 0.9 ms. A variant of (a), (b), (d), (f) or (g) costs nothing beyond the term as built; (c) or (e) would add about 2 to 3 ms per candidate, about 25 s for the hidden test's 40,000 shortlisted candidates on 4 cores (estimated, not measured on Kaggle).

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants_extract.py DATASET [--subset IDS.txt]
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py explain DATASET ... [--sets]
    FRAGMENT_TOL=0.0025,5 .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py explain DATASET ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py diagnose
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py development
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py stress --variant "b: ring opening 0.5, two acyclic cuts 0.25"
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py external --variant "b: ring opening 0.5, two acyclic cuts 0.25"
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py page

The runs read: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share` (view `up_to_3_spectra`). The tables and explanations are cached in this checkout's `build/isomer_rank/fragment_variants/`. The record: [fragment_variants.json](fragment_variants.json).
