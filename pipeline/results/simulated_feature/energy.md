# GLACIER's term at the query's collision energy (17 November 2026)

**Status: no variant gains beyond noise; the term stays at 35 eV and no set of weights is proposed.** With every
weight held, the best rule (the sum of the 20, 35 and 60 eV simulations for a stepped spectrum, the nearest energy for a
single one) moves MRR@25 on the 488 development molecules, no reference spectrum, by +0.004 [−0.004, +0.013]; on Enveda
natural products, the closest set to the hidden test, by +0.005 [−0.009, +0.020]. Read once on the external check,
it leaves CASMI 2022 transfer unchanged by construction (its spectra state no energy) and moves CASMI 2017 by +0.019
[+0.002, +0.037] with no reference spectrum and −0.002 [−0.010, +0.003] board-like. On Kaggle it would add about
1.5 hours of simulation.

The default set of weights, `ranker-glacier-fragments-analogues`, adds c = 17.767 times the matched-peak cosine between
each query spectrum and GLACIER's simulated [M+H]+ spectrum of a candidate, for each molecule's first 100 candidates.
The simulation is always made at 35 eV. This experiment asked whether a simulation chosen from the query spectrum's
own collision energy ranks the answer higher. Branch `exp-glacier-energy`; code:
[`scripts/energy.py`](scripts/energy.py); records: [`energy.json`](energy.json).

## The collision energies of the datasets

| dataset | instrument | the cleaned `collision_energy_ev` |
|---|---|---|
| hidden test | timsTOF | 20, 40 or 60 eV, or stepped 20, 40 and 60 eV (1,213 spectra: 190, 362, 363, 298) |
| Enveda natural products | timsTOF | in eV: 20 and 50 stepped (108 of 432 spectra), 40, 60, 35, 20 to 80 stepped, 80, 20, 20 to 60 stepped |
| TIMS Bench plant standards | timsTOF | none stated (44 of 44) |
| Public natural products | Orbitrap and QTOF | in eV; the cleaning converts a normalised energy as eV = NCE × precursor m/z / 500 (`clean/energy.py`); 1,755 of 8,488 spectra state none |
| CASMI 2022 transfer | Orbitrap | none stated (1,384 of 1,384) |
| CASMI 2017 | QTOF | in eV, mostly ramps (10 to 30, 15 to 35 eV) |

CASMI 2022 transfer's energy is treated as unknown, as the cleaned table holds it: no conversion was guessed.

## The variants

Each query spectrum is compared with one simulation; a candidate's cosine is the mean over its molecule's comparable
spectra, as now. Every other weight is held; c is held at 17.767 and, separately, refitted alone per variant.

| name | the simulation a spectrum is compared with |
|---|---|
| `e35` (the baseline) | 35 eV for every spectrum |
| `nearest` (a) | the nearest of 20, 35 and 60 eV to the spectrum's energy (the mean of a stepped one; a tie goes to the lower); 35 eV when none is stated |
| `best` (b) | the highest of the three cosines, per spectrum and candidate |
| `merged` (c) | the sum of the 20, 35 and 60 eV simulations (their peaks together, equal m/z summed) for every spectrum |
| `merged_stepped` (d) | merged for a stepped spectrum, nearest for a single energy, 35 eV when none is stated |
| `e20`, `e60` | 20 eV or 60 eV for every spectrum (for the record) |

Interpolation between energies was out of scope.

## The harness

`energy.py rows` runs the ranking stage with the default set, the library off, as the readings run it, but keeps every
candidate (the shortlist's rows can fall below rank 1,000 once the fragment and analogue terms are added), and keeps
each molecule's shortlisted rows and its first 200. A variant's score is the default set's score minus its GLACIER
term plus c times the variant's cosine; the order uses the stage's tie rules (score, then the formula's rank, then the
candidates' order), and the readings' assembly sets formula-only's promoted candidates first under "twins hidden" and
"no reference". **With the 35 eV term recomputed by the harness, every answer's place within 25 is the default set's
reading, on every dataset and condition read (0 differences).** The first 100 of each run equal the baseline run's,
in order.

Simulations: the 20 and 60 eV spectra of the shortlisted candidates come from the two training stores
(`build/glacier/simulations`, `build/glacier/isomers/simulations`), and 34,000 more structures were simulated at each of the two energies (68,000 simulations, none raised; 68 minutes on 2 × 4 threads on a loaded box) for this
experiment (`bulk.simulate_list`, one structure at a time on 4 torch threads, the stores' layout) into this worktree's
`build/simulated_feature/energy/simulations/`.

## The decision rule (written after Enveda natural products and TIMS Bench were read with c held, before Public natural products and before any refit)

A variant gains, and is made a real option, only if (1) its paired difference in MRR@25 against the 35 eV term is
positive on Enveda natural products and on the never-seen sample of Public natural products, both with no reference
spectrum, and (2) the paired difference over the development molecules pooled (Enveda natural products, TIMS Bench
plant standards and the sample, no reference) has a 95 % bootstrap interval above zero. With none passing, no variant
is proposed, and CASMI 2022 transfer and CASMI 2017 are read once with the variant of the largest pooled difference,
for the record.

## Readings on folds 0 to 4

Paired by molecule against the 35 eV term, MRR@25, 95 % bootstrap interval over molecules (2,000 draws). Public natural
products: a seeded sample of 300 of the 827 molecules of folds 0 to 4 that the ranker never saw and that have the term
(844 never seen, 17 without a comparable spectrum); the simulations at 20 and 60 eV were limited to those. Enveda natural products and TIMS Bench plant standards: every molecule.

No reference spectrum (the condition closest to the hidden test), c held at 17.767:

| variant | Enveda natural products (171) | TIMS Bench plant standards (17) | Public natural products, never seen (300) | pooled (488) |
|---|---:|---:|---:|---:|
| `e35` (MRR@25) | 0.663 | 0.654 | 0.541 | 0.588 |
| `nearest` (a) | −0.003 [−0.017, +0.011] | 0.000 | +0.004 [−0.007, +0.015] | +0.001 [−0.007, +0.009] |
| `best` (b) | −0.004 [−0.022, +0.011] | +0.039 [0.000, +0.118] | +0.002 [−0.010, +0.014] | +0.001 [−0.009, +0.011] |
| `merged` (c) | +0.003 [−0.011, +0.019] | +0.029 [−0.029, +0.118] | +0.002 [−0.010, +0.013] | +0.003 [−0.006, +0.012] |
| `merged_stepped` (d) | +0.005 [−0.009, +0.020] | 0.000 | +0.004 [−0.007, +0.015] | **+0.004 [−0.004, +0.013]** |
| `e20` | −0.003 [−0.024, +0.017] | −0.020 [−0.054, 0.000] | +0.006 [−0.008, +0.021] | +0.002 [−0.010, +0.014] |
| `e60` | −0.036 [−0.061, −0.012] | +0.059 [−0.020, +0.157] | −0.014 [−0.034, +0.006] | −0.019 [−0.035, −0.005] |

Twins hidden, board-like (an unreachable molecule scores 0), c held:

| variant | Enveda natural products | TIMS Bench plant standards | Public natural products, never seen | pooled |
|---|---:|---:|---:|---:|
| `e35` (MRR@25) | 0.830 | 0.882 | 0.687 | 0.744 |
| `nearest` (a) | +0.002 [−0.004, +0.010] | 0.000 | +0.005 [−0.002, +0.012] | +0.004 [−0.001, +0.009] |
| `best` (b) | −0.002 [−0.015, +0.011] | 0.000 | +0.001 [−0.006, +0.009] | −0.000 [−0.006, +0.006] |
| `merged` (c) | +0.002 [−0.010, +0.014] | 0.000 | −0.006 [−0.011, −0.002] | −0.003 [−0.009, +0.002] |
| `merged_stepped` (d) | +0.006 [−0.003, +0.017] | 0.000 | +0.004 [−0.002, +0.012] | +0.005 [−0.000, +0.011] |
| `e20` | +0.008 [−0.005, +0.024] | 0.000 | +0.005 [−0.004, +0.016] | +0.006 [−0.002, +0.015] |
| `e60` | −0.007 [−0.022, +0.007] | +0.029 [0.000, +0.088] | −0.011 [−0.026, +0.004] | −0.008 [−0.018, +0.003] |

**No variant passes the rule.** `merged_stepped` (d) is positive on both Enveda natural products and Public natural
products, but its pooled interval reaches below zero (+0.004 [−0.004, +0.013]); the others are smaller. Only 60 eV for
every spectrum is clearly worse. TIMS Bench plant standards states no energy, so `nearest` and `merged_stepped` read
35 eV there by their rule.

**c refitted alone per variant** (`fit`; every other weight held; the likelihood the shipped c was fitted with, a
softmax over each molecule's shortlist of the default set's score without GLACIER's term plus c times the variant's
cosine; the 75 development molecules of folds 0 to 4 that neither the ranker nor GLACIER saw, with the answer
shortlisted: 14 of Enveda natural products, 1 of TIMS Bench plant standards, 60 of the Public natural products sample).
Every variant's c comes out at 3.8 to 5.1, against the 35 eV term's own 4.3 on the same molecules. Read at its own c
against the 35 eV term at its own c, each of (a) to (d) and `e20` moves pooled MRR@25 (no reference) by −0.002 to
+0.004, every interval across zero (`merged_stepped` +0.001 [−0.005, +0.006]); `e60` −0.011 [−0.020, −0.001]. The refitted c reads worse than the held one: the 35 eV term at
c 4.3 against c 17.767 is −0.021 [−0.043, −0.001] on Enveda natural products and −0.017 [−0.035, +0.001] on the
sample, no reference. The held c stays; a refit of f, l and an with c (`fit.py`) was not run.

**Why the matched energy does not carry into the ranking** (`diagnose`). GLACIER does respond to the energy: the
answer's cosine per spectrum is highest at the simulation nearest to the spectrum's energy (Enveda natural products,
spectra above 47.5 eV: 0.38 at 35 eV, 0.45 at 60 eV; at 27.5 eV or below: 0.53 at 35 eV, 0.59 at 20 eV; Public natural
products: 0.22 against 0.34, and 0.38 against 0.41). Ranked by GLACIER's cosine alone among each molecule's
shortlist, the answer's MRR rises from 0.432 to 0.455 on Enveda natural products and from 0.348 to 0.363 on the sample
with `merged_stepped`. But the rivals' cosines rise with the answer's (Enveda: answer +0.015, the others +0.020), and
in the full score, where the ranker's cosine and the fragment and analogue terms already order the shortlist, the
change is +0.004 at most. The earlier record's 0.17 to 0.20 (`results/glacier/energy_response.json`) compared spectra
with their precursor peak; the term cuts every peak above the precursor minus 1.5 Da, and most of the energy's effect
on a spectrum is the precursor's share (0.35 at low energy against 0.003 at high in that record).

## The external check (read once, with `merged_stepped`)

`merged_stepped` had the largest pooled difference on the development folds, so it was read on CASMI 2022 transfer and
CASMI 2017, once, c held at 17.767; no other variant was read on them. Paired by molecule against the default set,
95 % bootstrap interval. Board-like: twins hidden, an unreachable molecule scored 0.

| CASMI 2022 transfer | molecules | default set, board-like | `merged_stepped` minus the default set, board-like |
|---|---:|---:|---:|
| never seen, no reference spectrum left, annotated answer (the key row) | 172 | 0.378 | 0.000 [0.000, 0.000] |
| the same stratum, PubChem-only answers | 201 | 0.267 | 0.000 [0.000, 0.000] |
| the whole stratum | 373 | 0.318 | 0.000 [0.000, 0.000] |
| the whole dataset | 468 | 0.413 | 0.000 [0.000, 0.000] |

**CASMI 2022 transfer cannot test the rule**: none of its 1,384 spectra states a collision energy, so every spectrum
reads 35 eV under `merged_stepped`, and every place is the default set's. The forecast from the key row (the board has
moved by 0.26 to 0.57 of its gain) is therefore no move from 0.409, and it carries no information: the hidden test
states an energy for every spectrum.

| CASMI 2017 (164 molecules) | default set | `merged_stepped` minus the default set |
|---|---:|---:|
| no reference spectrum | 0.439 | +0.019 [+0.002, +0.037] |
| twins hidden, board-like | 0.708 | −0.002 [−0.010, +0.003] |
| library off | 0.530 | +0.020 [−0.004, +0.043] |

CASMI 2017 states energies (QTOF, mostly ramps of 10 to 30 and 15 to 35 eV, which read as stepped). It is the one
external set that tests the rule, and it agrees in sign with the development folds in the no-reference condition. One
molecule of each dataset has no candidates and keeps its place. The 20 and 60 eV simulations of CASMI 2022 transfer's
candidates were not made: the variant chosen does not read them there.

## The cost on Kaggle

Not measured on Kaggle; estimated from the records. The scored Kaggle run simulated 39,238 structures at 35 eV in
3,388 s on its 4 cores ([glacier/README.md](../../glacier/README.md)). The hidden test's 1,213 spectra of 400 molecules
state 20, 40 or 60 eV or a stepped 20, 40 and 60 eV. Counting, per test molecule, the energies its spectra would need:

| variant | simulations per candidate (mean over the 400 molecules) | added time for the 400 molecules |
|---|---:|---:|
| `e35` (now) | 1 | 0 |
| `nearest` (a) | 2.16 | about +3,900 s |
| `merged_stepped` (d) | 2.62 (295 molecules need all three energies) | about +5,500 s |
| `merged` (c), `best` (b) | 3 | about +6,800 s |

No new file would be shipped: GLACIER's checkpoint is already in the notebook, and only the energy given to it
changes. The cosines themselves take seconds.

## Run it

```
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py rows --keep 1000
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py rows --keep 10000000 --datasets enveda_natural_products casmi2022_transfer public_natural_products
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py structures --public-sample 300
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py simulate --energy 20 & \
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py simulate --energy 60
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py cosines
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py fit
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py diagnose
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py read --refit
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py read --external --variants merged_stepped
.venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py record
```

The Public natural products sample's rows came from a stage run that kept every candidate (`rows --keep 10000000`;
its whole table needs about 9 GB to read, so the run was stopped once it had written `full/ranked.parquet`, and
`rows --patch-sample` read the sample's 300 molecules from it after `structures`): two of them had shortlisted rows
below rank 1,000. Enveda natural products and CASMI 2022 transfer were run keeping every candidate; TIMS Bench plant
standards and CASMI 2017 hold their whole shortlists within 1,000.

## Not done

- f, l and an were not refitted with c (`fit.py`): the readings hold them.
- Public natural products was read on a seeded sample of 300 of its 827 never-seen molecules of folds 0 to 4 with the term.
- Interpolation between energies, and a term that keeps the precursor region, were not tried.
