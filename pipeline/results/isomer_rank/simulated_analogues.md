# Relatives of the query among GLACIER's simulated spectra (17 November 2026)

Script: [`scripts/simulated_analogues.py`](scripts/simulated_analogues.py). Record:
[`simulated_analogues.json`](simulated_analogues.json). The second reference file's builder:
[`pipeline/isomer_rank/simulated_reference.py`](../../isomer_rank/simulated_reference.py).

**The result: no gain.** The box holds GLACIER's simulated [M+H]+ spectra of 831,357 annotated structures that have no
measured spectrum. Searched as a library of relatives, in the way the analogue term searches the measured library, they
give a term that is strong alone but adds nothing to the default set. The reason is that the term repeats GLACIER's
own term. Alone, inside the answer's formula, the term places the answer better than the existing analogue term does.
With the ranker's score as the only other evidence, its fitted weight is positive (+1.8). Once GLACIER's term is in the
score, the weight turns negative, for every one of the 26 variants read. With GLACIER's weight fitted again beside
it, the term's own part is −0.003 [−0.007, −0.000]. The variant chosen by the rule written in advance has a weight of
−0.13 and moves almost nothing. On CASMI 2022 transfer's key row it reads +0.003 [+0.000, +0.010] (2 molecules up, 0
down). No set of weights is proposed. The default set and its output are unchanged.

## What was built

- **The second reference file** (`simulated_reference.py reference`): one spectrum per simulated structure, in the
  reference file's format, so that `analogue.AnalogueIndex` runs on it unchanged. The precursor m/z is the
  structure's exact mass plus a proton. Only the peaks the search reads are kept (below the precursor m/z minus 17),
  the 50 strongest of them. Two files were built: 35 eV, and the sum of the 20, 35 and 60 eV simulations at equal m/z.
  Each file holds 831,357 spectra and 41.6 million peaks in **691 MiB** (m/z and intensities as float64, as the measured
  reference). The fingerprints of the structures (`simulated_reference.py structures`) are 69 MB. Each builds in under
  40 s on 6 processes.
- **The search**: `analogue.py`'s search with every constant unchanged (entropy similarity, at least 4 matched peaks,
  neutral masses within 200 Da, the 100 best relatives a molecule). A negative-mode spectrum is either skipped
  ("positive") or moved +2 protons and searched as [M+H]+ ("both"). Moving the query +2 protons is the same pairing of
  peaks as GLACIER's makeshift of moving the simulation −2 protons.
- **The term**, on each shortlisted candidate c (the default set's first 100 by the ranker's score, library off), beside
  the existing analogue term, which is unchanged: K(c) = max over relatives j of s_j³ T[c, j], and
  sim(c) = log((0.05 + K) / (0.05 + the mean of K over c's formula in the shortlist)), the equal centring.
  score(c) = the default score + s × sim(c).
- **The harness** reads the default set's runs on the branch `pubchem-only-share` and reproduces the reading's places
  for every molecule: 0 places differ over 1,029 development molecules, 300 of GNPS timsTOF stress, and 468 and 164 on
  the external check, under all three conditions. The shortlist mask equals the analogue-variants capture's on Enveda
  natural products, row for row.
- **The fit** of s follows `fit.py --fit fragments --glacier-runs`. Every other weight is held. The comparison sets are
  the shortlisted candidates of the answer's formula and class, with the default score as the offset. The molecules are
  those of folds 0 to 4 that GLACIER never saw (MassSpecGym, any split); in Public natural products also the
  ranker never saw them. The weight is cross-fitted by fold and read on every development molecule.

**The two problems the task named.** (a) *The answer in the simulated set*: no development answer is in it (0 of 954;
they are library molecules), while 191 of CASMI 2022 transfer's 468 answers are, every one of the 172 on the key row.
Only the "pure relatives" form, which excludes the candidate's own key (T = 0 for j of c's key), can be read fairly on
development. Every variant was fitted in that form. The form with the own key allowed was read once on the external
check at the same weight. A check of the opposite concern found no bias: inside the answer's formula and class, the
decoys that are in the simulated set (31,399 of 36,024) get no higher term than those that are not (mean −0.024 against
+0.018). (b) *Noisier relatives*: the variants below raise the similarity threshold, use similarity to the first power,
average the best 3 or 5 relatives, and add the substructure credit of the analogue-variants branch.

## The development folds (pure relatives)

Paired against the default set. Weights are cross-fitted, with 95 % bootstrap intervals. "Pooled" is Enveda natural
products (168), TIMS Bench plant standards (17) and the never-seen molecules of Public natural products (844).
"Alone" is the term alone inside the answer's formula on Enveda natural products: the answer's median place and the
share placed first. The existing analogue term alone reads 2.5 and 0.31 there, and GLACIER's cosine 3 and 0.30. ρ is
the median per-molecule rank correlation over the shortlist, first with the existing analogue term and then with
GLACIER's cosine.

| reference | variant, negative spectra | s | mean of four | Enveda, no reference | Enveda, board-like | pooled, no reference | pooled, board-like | alone | ρ |
|---|---|---:|---:|---|---|---|---|---|---|
| 35 eV | best relative, skipped | −2.38 | −0.0100 | −0.0187 [−0.0338, −0.0062] | −0.0050 [−0.0126, +0.0012] | −0.0119 [−0.0179, −0.0067] | −0.0046 [−0.0086, −0.0011] | 2, 0.35 | 0.71 / 0.31 |
| 35 eV | best relative, moved | −2.21 | −0.0118 | −0.0202 [−0.0354, −0.0077] | −0.0096 [−0.0200, −0.0017] | −0.0134 [−0.0193, −0.0077] | −0.0042 [−0.0079, −0.0004] | 3, 0.33 | 0.68 / 0.31 |
| 35 eV | threshold 0.5, skipped | −2.37 | −0.0099 | −0.0194 [−0.0346, −0.0070] | −0.0057 [−0.0135, −0.0001] | −0.0104 [−0.0157, −0.0055] | −0.0041 [−0.0077, −0.0009] | 2, 0.35 | 0.71 / 0.31 |
| 35 eV | threshold 0.7, skipped | −2.97 | −0.0084 | −0.0171 [−0.0336, −0.0020] | −0.0003 [−0.0097, +0.0091] | −0.0111 [−0.0160, −0.0066] | −0.0051 [−0.0085, −0.0020] | 2, 0.39 | 0.73 / 0.35 |
| 35 eV | mean of best 3, skipped | −2.23 | −0.0086 | −0.0130 [−0.0257, −0.0024] | −0.0055 [−0.0134, +0.0000] | −0.0107 [−0.0156, −0.0061] | −0.0053 [−0.0088, −0.0022] | 2, 0.49 | 0.76 / 0.32 |
| 35 eV | mean of best 5, skipped | −2.14 | −0.0066 | −0.0128 [−0.0236, −0.0040] | −0.0024 [−0.0052, −0.0004] | −0.0081 [−0.0122, −0.0043] | −0.0030 [−0.0055, −0.0006] | 1, 0.51 | 0.77 / 0.31 |
| 35 eV | similarity to the first power, skipped | −0.71 | −0.0015 | −0.0012 [−0.0035, +0.0003] | −0.0005 [−0.0012, +0.0000] | −0.0028 [−0.0059, +0.0002] | −0.0017 [−0.0042, +0.0007] | 2.75, 0.32 | 0.68 / 0.33 |
| 35 eV | substructure credit on 5 best, mean of best 3, skipped | −2.49 | −0.0161 | −0.0333 [−0.0528, −0.0168] | −0.0065 [−0.0147, −0.0005] | −0.0172 [−0.0233, −0.0113] | −0.0074 [−0.0113, −0.0038] | 2, 0.47 | 0.74 / 0.31 |
| 20+35+60 eV | best relative, skipped | −1.38 | −0.0059 | −0.0129 [−0.0247, −0.0026] | −0.0022 [−0.0098, +0.0032] | −0.0071 [−0.0112, −0.0033] | −0.0012 [−0.0039, +0.0013] | 2, 0.38 | 0.70 / 0.31 |
| 20+35+60 eV | mean of best 5, skipped | −1.35 | −0.0027 | −0.0066 [−0.0179, +0.0042] | +0.0005 [−0.0086, +0.0091] | −0.0039 [−0.0072, −0.0010] | −0.0010 [−0.0033, +0.0010] | 1, 0.55 | 0.77 / 0.33 |
| 20+35+60 eV | **threshold 0.5, moved (chosen by the rule)** | −0.13 | +0.0035 | +0.0056 [−0.0004, +0.0137] | +0.0055 [+0.0002, +0.0133] | +0.0010 [−0.0015, +0.0037] | +0.0018 [−0.0002, +0.0041] | 2, 0.37 | 0.70 / 0.32 |

The record holds all 26 variants (8 forms × 2 modes on 35 eV, 5 × 2 on the merged file). Every fitted weight is
negative. The merged file loses less than 35 eV in every form. On 35 eV, moving the negative spectra loses more than
skipping them in 7 of the 8 forms.

**Why the weight is negative** (35 eV, best relative, skipped; fitted on every development molecule that GLACIER never
saw):

| offset of the fit | s |
|---|---:|
| none (the term alone) | +4.57 |
| the prior and the formula fit | +4.52 |
| the ranker's score (prior, formula, ranker cosine) | +1.79 |
| the ranker's score and GLACIER's term | −0.86 |
| the default score (also the fragment, loss and analogue terms) | −2.38 |
| the default score without the analogue term, an and s fitted together | an 2.32, s −2.44 |

The term carries evidence that the ranker does not (its rank correlation with the ranker's cosine is 0.21). That
evidence is GLACIER's: a candidate whose own simulation matches the query has neighbours whose simulations match it
too. With GLACIER's weight c fitted again beside s (cross-fitted; c falls from 17.8 to 4.1 on these molecules), s stays
negative (−0.80; −0.32 for the mean of the best 5), and the term's own part against c alone is −0.0033 [−0.0067,
−0.0001] no reference and −0.0016 [−0.0043, +0.0008] board-like (mean of the best 5: −0.0018 and +0.0000). Changing c
is the annotated/PubChem-only trade of other experiments. It is not this term, and it is not proposed here.

**The rule of choice**, written in the script before any variant was read: among the pure-relatives variants, the
largest mean of four cross-fitted gains (Enveda natural products no reference and board-like; the three datasets
pooled, no reference and board-like); within 0.0005 the simpler variant. The rule chose "20+35+60 eV, threshold 0.5,
negative spectra moved": +0.0035, the only variant above +0.001. Its weight is −0.13 overall and runs from −0.86 to
+0.69 by fold. On the 193 development molecules GLACIER never saw, it reads −0.0027 [−0.0087, +0.0007] no reference.
It is the best of 26 readings, and its gain is what selection among 26 gives, not evidence for the term.

**The guard** (GNPS timsTOF stress, never seen by the ranker, folds 0 to 4, 150 PubChem-only and 150 annotated
answers, seed 0; read, never fitted on): every row reads 0.0000 board-like and no reference (2 molecules down by one
place). No warning.

## The external check (read once, s = −0.1292)

Board-like (twins hidden), paired against the default set. "Own key allowed" is the same variant and weight with the
candidate's own simulation counted (T = 1). It was read once beside the chosen form, as the task asked. It gives the
same differences on every row below (CASMI 2017's interval differs in the fourth decimal).

| CASMI 2022 transfer | n | default set | with the term | difference | up / down |
|---|---:|---:|---:|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3818 | +0.0034 [+0.0000, +0.0097] | 2 / 0 |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2667 | −0.0005 [−0.0013, +0.0000] | 0 / 2 |
| the whole stratum | 373 | 0.3184 | 0.3198 | +0.0013 [−0.0005, +0.0047] | 2 / 2 |
| the whole dataset | 468 | 0.4132 | 0.4142 | +0.0010 [−0.0004, +0.0034] | 2 / 2 |
| key row, answer in the simulated set | 172 | 0.3784 | 0.3818 | +0.0034 [+0.0000, +0.0097] | 2 / 0 |
| key row, answer not in the simulated set | 0 | | | | |
| key row, positive-mode spectra only | 90 | 0.3846 | 0.3855 | +0.0009 [+0.0000, +0.0028] | 1 / 0 |
| key row, negative-mode spectra only | 81 | 0.3721 | 0.3783 | +0.0062 [+0.0000, +0.0185] | 1 / 0 |
| PubChem-only of the stratum, positive only | 121 | 0.2877 | 0.2869 | −0.0008 [−0.0023, +0.0000] | 0 / 2 |
| PubChem-only of the stratum, negative only | 80 | 0.2360 | 0.2360 | +0.0000 | 0 / 0 |
| CASMI 2017, the whole dataset | 164 | 0.7082 | 0.7113 | +0.0032 [+0.0000, +0.0093] | 3 / 0 |
| CASMI 2017, answer in the simulated set | 16 | 0.3985 | 0.4297 | +0.0312 [+0.0000, +0.0938] | 1 / 0 |

The forecast by the protocol's rule (the board has moved by 0.26 to 0.57 of the key row's gain): 0.410 to 0.411
against 0.409. The manager's regression over the ten scored pipelines, which is not the repository's rule
(0.44 × key-row change + 0.63 × PubChem-only change): +0.001. Both are far under the board's noise of 0.03.

## Cost on Kaggle (not built; estimated from this box)

The index over the 831,357 simulated spectra builds in 3 to 6 s and holds 0.53 GiB of its own arrays. The peaks are
memory-mapped. The search took 3.2 to 5.4 ms a spectrum on 8 threads here (about 30 to 40 ms on one thread, by
scaling; not measured on one thread). For about 1,500 spectra on Kaggle's 4 cores that is about 15 s, plus the index
and the term: about 25 s in all, not measured there. It would ship the 691 MiB reference file (about half with float32
peaks; not built) and the 69 MB of fingerprints.

## Reproduce

    .venv/bin/python -I pipeline/isomer_rank/simulated_reference.py reference --energies 35 --peaks 50
    .venv/bin/python -I pipeline/isomer_rank/simulated_reference.py reference --energies 20 35 60 --peaks 50
    .venv/bin/python -I pipeline/isomer_rank/simulated_reference.py structures
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py search --datasets timsbench_plant_standards \
        enveda_natural_products public_natural_products gnps_timstof_stress casmi2022_transfer casmi2017   # and --reference MH_20_35_60eV_top50
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py development             # and --reference MH_20_35_60eV_top50
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py diagnose
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py own-part
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py choose --reference MH_20_35_60eV_top50 --variant "threshold 0.5 | both" --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py guard
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py external                # once

The builds write this checkout's `build/isomer_rank/simulated_reference/` and the searches write
`build/isomer_rank/simulated_analogues/`. The runs read are the branch `pubchem-only-share`'s
`build/evaluation_runs/branches/pubchem-only-share/<dataset>/up_to_3_spectra/` and the main checkout's spectra files
and simulation stores.
