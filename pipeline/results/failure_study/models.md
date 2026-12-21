# The failure study, part `models`: why do the two spectral models prefer a wrong isomer? (19 November 2026)

This page is one part of a diagnostic study. It measures causes and tries no fix. The frame is the study's: the default
set of weights `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (public board 0.420),
library off, the view `up_to_3_spectra`, on CASMI 2022 transfer (468 molecules), CASMI 2017 (164) and Enveda natural
products (171). The two spectral models are:

- **the ranker**: a contrastive model that embeds the spectrum and the structure and scores their cosine. The set uses
  the mean of three checkpoints: `sim67` and `sim50` (trained on measured spectra and on GLACIER's simulated spectra of
  815,000 annotated structures) and `final30` (measured spectra only).
- **GLACIER's term**: the cosine between the query and GLACIER's simulated [M+H]+ spectrum at 35 eV of each of the
  first 100 candidates (the shortlist).

"Percentile" below is the answer's place among its same-formula isomers by one model: 0 means best, 0.5 means a random
place. Unless a table says otherwise, the isomers are the shortlisted candidates of the answer's formula, with the answer
added when it is not shortlisted, so that both models are read on the same isomers. "Beaten" means the answer is a
candidate but not first (421 molecules: 295, 87 and 39). In 97 to 100 % of the beaten molecules the winner has the
answer's formula.

## The answers

1. **Is the simulator the limit? Yes, for most failures of GLACIER's term, and the query is the second limit.**
   GLACIER cannot separate the answer from its many isomers even when it gets a clean spectrum. Against 6,096
   high-resolution reference [M+H]+ spectra of 961 molecules, the answer's simulation matches the real spectrum with a
   median cosine of 0.453 (entropy similarity 0.406). Two real spectra of the same molecule match at 0.569 (0.524).
   The best of about 100 isomers' simulations matches at 0.506 (0.453): better than the answer's own. With a clean
   reference spectrum as the query, the answer's simulation is first among its isomers for only 31 % of molecules
   (mean percentile 0.169 [0.158, 0.181]). The datasets' own queries do as well or slightly better on the same molecules (0.136).
   For the 119 beaten molecules that have a reference spectrum, the query and the reference place the answer equally
   badly (difference +0.018 [−0.030, +0.065]). Among the beaten answers, the winner's simulation matches the query at
   least as well as the answer's in 71 to 75 % (winner minus answer +0.064 [+0.052, +0.077] in cosine, 382 molecules).
   This is not because the winners are near-twins. The median Tanimoto similarity of winner and answer is 0.41, and
   when it is below 0.30 (145 molecules) the winner's simulation still matches at least as well in 76 % [69 %, 83 %].
   GLACIER's signal is real: with a reference spectrum, the answer's simulation beats 83 % of its isomers' on average.
   But it is not sharp enough to pick one structure out of about 100. The answer's own simulation is poor (below 0.30
   on [M+H]+ query spectra) for only 15 to 30 % of the beaten answers. The query is not comparable for a large part of
   CASMI 2022: 55 molecules have only [M+Na]+ spectra and get no term, and 181 have only negative-mode spectra,
   compared with a shifted [M+H]+ simulation. For those 181, the answer's median cosine is 0.120, against 0.494 in
   [M+H]+, and the percentile is 0.312 against 0.174. GLACIER also depends on the energy: reference spectra above 70
   eV match its 35 eV simulation at 0.142 (percentile 0.291), against 0.50 to 0.53 between 15 and 45 eV.
2. **Novelty matters to both models, but almost no answer is unlike everything in training.** Only 6 of 792 answers
   have a nearest training neighbour (measured or simulated) below Tanimoto 0.40. Every annotated CASMI 2022 answer
   that no ranker saw with a measured spectrum is itself on the simulated list. Within one population (CASMI 2022, the 373 molecules no ranker saw with a measured
   spectrum), the distance to the measured training molecules predicts failure. Below 0.40 (54 molecules): MRR@25 0.157,
   ranker percentile 0.557 (no better than random), GLACIER 0.394. At 0.70 and over (139): MRR 0.485, ranker 0.236,
   GLACIER 0.204. The trend holds within annotated and within PubChem-only answers. GLACIER follows the same trend. Its
   own training set, MassSpecGym, comes from the same public libraries, so the distance measures what both models have
   seen. The cause is chemistry far from the public libraries, which is hard for both models, not only the ranker's
   training list.
3. **Training exposure does not explain the winners.** Winners are more often training positives than the answers they
   beat (79 % against 49 %; difference +0.297 [+0.235, +0.359], 421 molecules). This is built into the lists. 97 % of
   such CASMI 2022 pairs have a PubChem-only answer, and a PubChem-only structure cannot be on either list. Enveda's
   answers are in the competition's train file and are held out of both lists by construction. The cosine does not
   prefer a structure because it was a positive. Over all same-formula candidates, every checkpoint ranks the simulated
   positives above the other candidates, and `final30` does so most, although it never saw a simulated spectrum
   (`sim67` minus `final30`: −0.050 [−0.057, −0.042] percentile points, 755 molecules). For the answers themselves, a
   simulated spectrum in training gives no gain: `final30` minus `sim67` is +0.006 for answers on the list and +0.012
   for the others (difference −0.006 [−0.034, +0.025], 609 molecules). When the winner is a simulated positive and the
   answer is not, `sim67` prefers the winner as often as `final30` does (+0.034 [−0.067, +0.143], 119 molecules).
4. **The checkpoints fail together. The ranker and GLACIER fail together less often.** The checkpoints' percentiles
   correlate at 0.85 (`sim67` with `sim50`) and at 0.61 to 0.65 (with `final30`). None of the three puts the answer in
   its best 10 % for 187 of 457 CASMI 2022 molecules, against 91 if they failed independently. The ranker and GLACIER
   correlate at 0.46. Neither puts the answer in the best 10 % for 205 of 735 molecules (MRR 0.17, 0.16 and 0.50 on the
   three datasets), against 148 if the two failed independently. In those 205 molecules the answer's formula has more
   isomers (median 893 against 483). The answer is more sp3-rich (fraction 0.67 against 0.50), has no aromatic ring
   (median 0 against 1) and is more natural-product-like (NP-likeness 2.24 against 1.62). It is more often PubChem-only
   (35 % against 23 %). The query is more often negative-only (47 % against 23 %). The answer is less often in
   MassSpecGym (24 % against 51 %). It is slightly lighter (337 against 386 Da, difference −49 [−70, −3]). Sugar rings
   do not differ (27 % against 25 %).
5. **The total misses are crowded small molecules.** 117 answers (94, 13 and 10) are beyond place 100 by the ranker's
   cosine among all candidates: median place 414 in CASMI 2022, 502 in CASMI 2017 and 164 in Enveda. Inside their own
   formula the cosine places them at a median percentile of 0.165, which is not random. But 74 % of their formulas have
   over 1,000 same-formula candidates (median 2,688, against 386 for the other answers). They are smaller (276 against
   402 Da, 20 against 28 heavy atoms), less often annotated (57 % against 80 %) and seldom glycosides (9 % against 29 %
   with a sugar ring). More of them have only [M+Na]+ spectra (21 % against 5 %), and GLACIER also places them badly
   (percentile 0.38). In CASMI 2022, 50 of them are also outside the shortlist. The formula is not the cause: 72 % have
   the right formula ranked first.

### The causes of the beaten answers

Each beaten answer is tested against every cause. A molecule counts under every cause that holds for it, so the
columns overlap. "None of these" counts the molecules under no cause. The definitions follow from questions 1 to 3, and
two were changed after a first count. A negative-mode query counts as not comparable and not as a poor simulation,
because 1b shows that its low cosine measures the shifted comparison, not the simulation (the first count, which read
every cosine below 0.30 as poor, gave 46 % poor). The exposure cause also asks that the ranker's cosine prefer the
winner. The definitions:

- **the answer's simulation is poor**: GLACIER's cosine of the answer is below 0.30 on the query's [M+H]+-family spectra,
  or, without such spectra, on its high-resolution reference [M+H]+ spectra. 0.30 is between the 25th (0.16) and the
  50th (0.58) percentile of the cosine between two real spectra of the same molecule.
- **an isomer's simulation matches as well**: GLACIER's term exists, the answer's simulation is not poor, and the
  winner's cosine is at least the answer's.
- **the query is not comparable with the simulation**: no GLACIER term (only [M+Na]+ or another adduct that is not
  compared), or only negative-mode spectra, or the query places the answer at least 0.25 lower among its isomers than a
  reference [M+H]+ spectrum of the answer does.
- **the answer is unlike anything in training**: Tanimoto similarity to the nearest measured or simulated training
  structure below 0.40.
- **the winner was a training positive and the answer was not**, and the ranker's cosine prefers the winner.

| dataset | beaten | simulation poor | an isomer as well | query not comparable | unlike training | winner a positive, answer not | none of these |
|---|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | 295 | 44 (15 %) | 148 (50 %) | 169 (57 %) | 6 (2 %) | 96 (33 %) | 18 (6 %) |
| CASMI 2017 | 87 | 17 (20 %) | 51 (59 %) | 20 (23 %) | 0 | 12 (14 %) | 17 (20 %) |
| Enveda natural products | 39 | 8 (21 %) | 24 (62 %) | 8 (21 %) | 0 | 27 (69 %) | 1 (3 %) |
| the three | 421 | 69 (16 %) | 223 (53 %) | 197 (47 %) | 6 (1 %) | 135 (32 %) | 36 (9 %) |

Read this table with question 3 in mind. The last cause is common because of how the lists were built, not because
exposure moves the cosine. In 25 % of the beaten molecules GLACIER prefers the answer to the winner; there, the ranker
and the prior beat the answer. Of the "query not comparable" count, 39 molecules have no term, 146 have only
negative-mode spectra, and 21 fail the reference test (`models_tables.md`). By stratum: in CASMI 2022, the 113 beaten
annotated answers that no ranker saw split 13 / 68 / 67 / 0 / 0 / 7 across the columns, and the 158 PubChem-only ones
split 21 / 73 / 89 / 6 / 92 / 8.

**What kind of fix each cause points to** (one line each, as the protocol allows): isomers that simulate alike point
to an evidence that is not a simulated spectrum. Negative-mode and [M+Na]+ queries point to simulations for those
adducts. The crowded small formulas point to a better shortlist for them, not a better order inside it.

## The tables

The key tables are below. Every table, with all its columns and intervals, is in
[models_tables.md](models_tables.md), written by `scripts/analyse_models.py`. The per-molecule table is
[models_per_molecule.csv](models_per_molecule.csv) (key `dataset`, `molecule_id`; 803 rows: the 468 + 164 + 171
molecules), and the figures quoted above are in [models_numbers.json](models_numbers.json).

**The frame's outcomes** (reproduced from the saved runs; MRR@25 library off):

| dataset | stratum | first | 2-5 | 6-25 | 26-100 | beyond 100 | not a candidate | molecules | MRR@25 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | never seen, no reference, annotated answer | 55 | 57 | 33 | 14 | 9 | 4 | 172 | 0.460 |
| CASMI 2022 transfer | never seen, no reference, PubChem-only answer | 43 | 46 | 44 | 31 | 37 | 0 | 201 | 0.322 |
| CASMI 2022 transfer | the other molecules | 67 | 14 | 4 | 3 | 3 | 4 | 95 | 0.770 |
| CASMI 2017 | the ranker never saw | 16 | 18 | 9 | 4 | 2 | 0 | 49 | 0.497 |
| CASMI 2017 | the ranker trained on | 60 | 30 | 16 | 6 | 2 | 1 | 115 | 0.639 |
| Enveda natural products | all | 130 | 30 | 4 | 5 | 0 | 2 | 171 | 0.840 |

**GLACIER by itself** (high-resolution reference [M+H]+ spectra, at most 8 per molecule; medians over molecules):

| dataset | molecules | real vs the answer's simulation (cosine / entropy) | real vs real, same molecule | real vs the best isomer's simulation | answer's percentile among isomers | answer first |
|---|---:|---|---|---|---|---:|
| CASMI 2022 transfer | 74 | 0.477 / 0.423 | 0.681 / 0.631 | 0.517 / 0.458 | 0.162 [0.122, 0.203] | 0.31 |
| CASMI 2017 | 129 | 0.458 / 0.412 | 0.632 / 0.601 | 0.509 / 0.468 | 0.209 [0.174, 0.247] | 0.27 |
| Enveda natural products | 163 | 0.545 / 0.496 | 0.508 / 0.453 | 0.596 / 0.546 | 0.171 [0.146, 0.198] | 0.29 |
| Public natural products (600 drawn) | 595 | 0.418 / 0.377 | 0.554 / 0.511 | 0.466 / 0.419 | 0.161 [0.146, 0.176] | 0.32 |
| all four | 961 | 0.453 / 0.406 | 0.569 / 0.524 | 0.506 / 0.453 | 0.169 [0.158, 0.181] | 0.31 |

By the reference spectrum's energy, the median cosine with the answer's simulation is 0.467 (0 to 15 eV), 0.533 (15 to
25), 0.501 (25 to 45), 0.356 (45 to 70) and 0.142 (over 70 eV). QQQ and ion-trap reference spectra match at 0 (their
nominal masses fail the 0.01 Da match) and are left out above.

**Beaten answers by the winner's similarity to the answer** (same-formula winners, GLACIER's term present):

| winner-answer Tanimoto | beaten | winner's GLACIER cosine >= answer's | winner − answer cosine | the ranker prefers the winner |
|---|---:|---|---|---:|
| under 0.30 | 145 | 0.759 [0.690, 0.828] | +0.086 [+0.064, +0.111] | 0.88 |
| 0.30-0.50 | 88 | 0.659 [0.557, 0.750] | +0.061 [+0.037, +0.087] | 0.80 |
| 0.50-0.70 | 78 | 0.705 [0.603, 0.808] | +0.050 [+0.028, +0.075] | 0.76 |
| 0.70 and over | 66 | 0.758 [0.652, 0.864] | +0.039 [+0.024, +0.057] | 0.67 |

**GLACIER with the queries, by the query's adduct family** (molecules with the answer a candidate):

| dataset | query spectra | n | answer's cosine, median | GLACIER percentile | ranker percentile | MRR@25 |
|---|---|---:|---:|---|---|---:|
| CASMI 2022 transfer | [M+H]+ family only | 224 | 0.494 | 0.174 [0.145, 0.205] | 0.213 [0.175, 0.251] | 0.555 |
| CASMI 2022 transfer | negative family only | 181 | 0.120 | 0.312 [0.270, 0.354] | 0.323 [0.275, 0.370] | 0.400 |
| CASMI 2022 transfer | [M+Na]+ only (no term) | 55 | | | 0.417 [0.325, 0.515] | 0.367 |
| CASMI 2017 | [M+H]+ family only | 70 | 0.515 | 0.151 [0.100, 0.209] | 0.229 [0.162, 0.304] | 0.525 |
| CASMI 2017 | both families | 72 | 0.342 | 0.134 [0.097, 0.176] | 0.109 [0.069, 0.158] | 0.692 |
| CASMI 2017 | negative family only | 21 | 0.231 | 0.244 [0.129, 0.370] | 0.199 [0.105, 0.313] | 0.534 |
| Enveda natural products | [M+H]+ family only | 70 | 0.706 | 0.058 [0.033, 0.091] | 0.114 [0.073, 0.163] | 0.872 |
| Enveda natural products | both families | 81 | 0.469 | 0.111 [0.078, 0.149] | 0.083 [0.055, 0.117] | 0.841 |
| Enveda natural products | negative family only | 18 | 0.188 | 0.348 [0.213, 0.487] | 0.195 [0.088, 0.335] | 0.806 |

Whether GLACIER trained on the answer (MassSpecGym's training split) separates its percentile by +0.092
[+0.057, +0.127] (278 against 459 molecules). The ranker shows the same split (+0.137), and within each dataset
GLACIER's difference is small (+0.082 [−0.002, +0.159], −0.003 and +0.034). The split marks easier chemistry; it does
not show that GLACIER has learned those molecules.

**Novelty, within CASMI 2022's 373 molecules no ranker saw with a measured spectrum** (nearest Tanimoto to the measured
training molecules):

| nearest similarity | n | annotated / PubChem-only | MRR@25 | ranker percentile | final30 percentile | GLACIER percentile | beyond place 100 |
|---|---:|---|---|---|---|---|---:|
| under 0.40 | 54 | 12 / 42 | 0.157 [0.083, 0.246] | 0.557 [0.455, 0.661] | 0.626 [0.535, 0.722] | 0.394 [0.311, 0.474] | 0.41 |
| 0.40-0.50 | 43 | 18 / 25 | 0.354 [0.237, 0.476] | 0.367 [0.269, 0.476] | 0.411 [0.318, 0.509] | 0.284 [0.190, 0.376] | 0.19 |
| 0.50-0.60 | 67 | 22 / 45 | 0.329 [0.245, 0.415] | 0.314 [0.233, 0.402] | 0.334 [0.262, 0.406] | 0.245 [0.182, 0.312] | 0.09 |
| 0.60-0.70 | 66 | 33 / 33 | 0.464 [0.370, 0.561] | 0.224 [0.162, 0.295] | 0.295 [0.224, 0.368] | 0.243 [0.176, 0.319] | 0.03 |
| 0.70 and over | 139 | 83 / 56 | 0.485 [0.415, 0.551] | 0.236 [0.189, 0.281] | 0.225 [0.181, 0.269] | 0.204 [0.159, 0.251] | 0.06 |

Over the three datasets pooled, the bins mix datasets of different difficulty, and the rank correlations are weak
(the answer's place against novelty: −0.132 [−0.199, −0.055], 792 molecules); `models_tables.md` has the pooled curves
and the split by class.

**Training exposure, over every same-formula candidate** (the mean percentile of the other candidates minus that of the
positives; positive means the cosine favours the positives):

| positives | molecules | mean of three | sim67 | sim50 | final30 | sim67 − final30 |
|---|---:|---|---|---|---|---|
| simulated | 755 | 0.096 [0.084, 0.107] | 0.071 [0.059, 0.083] | 0.086 [0.074, 0.098] | 0.121 [0.109, 0.133] | −0.050 [−0.057, −0.042] |
| measured | 643 | 0.188 [0.172, 0.204] | 0.170 [0.153, 0.187] | 0.164 [0.147, 0.180] | 0.201 [0.184, 0.217] | −0.031 [−0.041, −0.020] |

**Agreement** (the answer in the model's best 10 % of its isomers):

| dataset | sim67 ~ sim50 | sim67 ~ final30 | ranker ~ GLACIER | none of the three checkpoints (observed / if independent) | neither the ranker nor GLACIER (observed / if independent) |
|---|---:|---:|---:|---|---|
| CASMI 2022 transfer | 0.85 | 0.62 | 0.46 | 187 / 91 of 457 | 142 / 110 of 403 |
| CASMI 2017 | 0.87 | 0.62 | 0.42 | 52 / 17 of 163 | 36 / 24 of 163 |
| Enveda natural products | 0.81 | 0.51 | 0.35 | 32 / 7 of 169 | 27 / 14 of 169 |

A molecule whose answer has no other isomer in the shortlist has no percentile and is left out of these counts.

## Limits and what was not measured

- **The simulated training list** is GLACIER's list of 831,511 structures (`build/glacier/structures.parquet`) without
  the 15,874 with a net charge: 815,631 structures. The trainer's own list (`simulated_v1_molecules.parquet`, 815,245
  molecules) is not on this box. The two differ by a few hundred structures that the trainer left out as library keys
  or aliases.
- **The measured training list** is the cleaned table's 274,785 molecules without the 5,806 keys of the legacy tiers:
  268,979. The 3,000 validation molecules cannot be told apart and count as trained.
- **GLACIER's percentile** is read over the shortlisted isomers only. The term does not exist for the others. Over every
  isomer of a formula (median 574 per answer, against 99 in the shortlist; up to several thousand) GLACIER was not measured.
- **The test "at equal rank by GLACIER's term"** of question 3 was run inside the shortlist and dropped. The shortlist is
  chosen by the cosine and by the prior, which favours annotated candidates. A PubChem-only candidate gets into the
  shortlist only with a high cosine, so inside the shortlist every checkpoint seems to favour the non-positives. The test
  over every same-formula candidate, with `final30` as the control, replaces it.
- **Energies**: CASMI 2022 records no collision energy, so the energy of its queries was not measured. GLACIER was read
  at 35 eV only, the term's energy. Stores at 20 and 60 eV exist only for the training structures, not for the
  candidates.
- **Reference spectra in test 1d** can be the query itself or its twin (Enveda's spectra are in the cleaned table).
  That makes the reference side of 1d easier, not harder, so it does not weaken the finding that the reference places
  beaten answers as badly as the query.
- The adduct is used as a marker only. The query spectra are another part of the study.

## How to reproduce

From the worktree, on the CPU (each step a few minutes; the capture reads the saved runs' cosine caches and GLACIER's
stores read-only and simulates 76 structures into this checkout's GLACIER cache):

```
for d in casmi2017 casmi2022_transfer enveda_natural_products; do
  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/capture.py $d 4   # re-runs the stage; stops unless every place equals the saved run's
done
.venv/bin/python -I pipeline/results/failure_study/scripts/fingerprints.py 5                     # the two training lists' fingerprints
OMP_NUM_THREADS=4 .venv/bin/python -I pipeline/results/failure_study/scripts/molecules.py        # one row per molecule; checks the places again
.venv/bin/python -I pipeline/results/failure_study/scripts/novelty.py                            # nearest training neighbours
OMP_NUM_THREADS=4 .venv/bin/python -I pipeline/results/failure_study/scripts/simulator.py 600    # GLACIER against reference spectra
.venv/bin/python -I pipeline/results/failure_study/scripts/analyse_models.py                     # models_tables.md, models_per_molecule.csv, models_numbers.json
```

The intermediate tables are in `build/failure_study/models/` of the worktree (719 MB). The re-run of the ranking
stage reproduced the saved runs exactly: the same 100 keys at the same places for every molecule of the three
datasets, with a maximum score difference of 0.
