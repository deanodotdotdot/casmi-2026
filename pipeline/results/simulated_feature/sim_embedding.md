# The ranker's spectrum tower on GLACIER's simulated spectra: read, not adopted (17 November 2026)

**The result.** A new term compared each query spectrum with each shortlisted candidate's GLACIER simulation through
the ranker's spectrum tower (a learned similarity instead of GLACIER's matched-peak cosine). It does not gain, and it
is not made a scorer of the stage. Every variant's fitted weight is negative. The term adds nothing to what a refit of
the ranker's and GLACIER's weights (b and c) gives without it. Inside the answer's formula, alone, it places the
answer lower than each of the three terms the default set already has. On the external check (CASMI 2022 transfer, read
once) the chosen fit moves the key row by +0.030 [+0.010, +0.051] and the PubChem-only answers by −0.053
[−0.076, −0.032]; both moves come from the lower b and c, and the term's own part is −0.002 [−0.012, +0.010] on the key
row.

Branch `exp-sim-embedding`. Code: [`scripts/sim_embedding.py`](scripts/sim_embedding.py) (the inputs and the
embeddings) and [`scripts/sim_embedding_read.py`](scripts/sim_embedding_read.py) (the reading). Record:
[sim_embedding.json](sim_embedding.json).

## The term

For each of a molecule's first 100 candidates by the ranker's score (the shortlist that GLACIER's term reads), GLACIER's
simulated [M+H]+ spectrum at 35 eV is embedded with the ranker's spectrum tower (`sim67`, the default set's
checkpoint). The term is the cosine between that embedding and each query spectrum's embedding by the same tower,
pooled over the molecule's spectra with the ranker's adduct weights:

    term(i) = sum over spectra s of w_s * cos(q_s, e(sim_i)) / sum over s of w_s

It reads the candidate through its simulated spectrum, as GLACIER's term does, but compares the two spectra with the
tower's learned similarity instead of matched peaks. A candidate outside the shortlist has no term.

**How the simulated spectrum is presented to the tower.** As `sim67`'s training presented GLACIER's simulations
([training_table.py](../simulated_finetune/scripts/training_table.py)): the stores' 35 eV simulation is cleaned with
`clean.peaks.clean_peaks` against the precursor `precursor_mz(mass, "[M+H]+")` (RDKit's exact mass of the candidate's
SMILES) and cut to its 100 most intense peaks. Then the stage's featuriser (`featurise.query_batch`) scales the
intensities to the base peak and puts the precursor pseudo-peak of intensity 1.1 at row 0, with zero padding to 101
rows. The adduct token is [M+H]+ and the energy token is the 35 eV bin. The instrument is not an input of `sim67`. The
tower ran under bfloat16 autocast: on 256 of these inputs the cosine between the bfloat16 and float32 embeddings is
0.99999 on average and 0.99998 at least. The query vectors are the cosine caches' (float32, the same tower).

**The variants.** The energy token: 35 eV, or `unknown` (read on the development folds only, after the external
check); the query's own energy was planned but not embedded (the time went to the molecule sets). A negative-mode query spectrum: compared with the simulation as it is, or with the
simulation moved by −2 protons with the adduct token [M−H]− (GLACIER's term's makeshift). The pooling: as the ranker's
cosine (the spectra with peaks), over the spectra GLACIER's term compares only, or the cosine with the weighted mean of
the query embeddings.

**The fits.** The conditional log-likelihood of `fit.py`'s evidence fit: a softmax over the answer's comparison set
(the shortlisted candidates of the answer's formula and class), with the default set's score as the offset. It is fitted
on the molecules of folds 0 to 4 that neither the ranker nor GLACIER saw (`trained_on` false, not in MassSpecGym): 193
molecules (Enveda natural products 14, TIMS Bench plant standards 1, Public natural products 178), of which 166 have a
comparison set (12, 1 and 153; the others' answer is not shortlisted or is alone in its set). It is cross-fitted by fold and read on every development molecule. The fits: b, c and w together
(the rest held); w alone (b and c held); the controls b and c without the term, b, c and w with f, l and an free, and
b, c, f, l, an without the term.

**The molecules embedded** (each molecule's shortlist, 100 candidates or fewer):

| dataset | molecules | candidates | of them with a negative-mode spectrum |
|---|---:|---:|---:|
| Enveda natural products | 171 (all) | 17,045 | 100 |
| TIMS Bench plant standards | 17 (all) | 1,700 | 3 |
| Public natural products | 337: 200 of the 844 never-seen molecules of folds 0 to 4 at random, and all 178 of them that GLACIER never saw either | 33,372 | 267 |
| CASMI 2022 transfer | 373: never seen by the ranker, no reference spectrum left | 36,945 | 161 |
| GNPS timsTOF stress (the guard) | 300: 150 PubChem-only and 150 annotated answers, never seen, folds 0 to 4, at random | 27,501 | 0 |

The whole of CASMI 2022 transfer (468) and CASMI 2017 were not embedded, so their rows are not measured. Every
simulation came from the stores; none was missing or empty.

**The harness** reads the default set's every-candidate capture of each dataset (the default set's library-off run
again, keeping every candidate's scorer values; it gives the run's ranked.parquet row for row). It adds the weighted
terms to the shortlisted rows and orders every candidate (ties by the default order). Then it assembles the library
conditions as `pipeline_readings.py` does (formula-only's promoted candidates first). With every weight 0 it gives
the reading's places in the branch `pubchem-only-share`: 0 of 1,575 places differ on the development datasets, 0 on
CASMI 2022 transfer's stratum and 0 on the guard set. The guard set has no capture: there it reads the default set's
first 100 rows of each molecule, and the shortlisted rows among them are those with GLACIER's value.

## The term alone, inside the answer's formula

The answer's place among the shortlisted candidates of its formula by each term alone (MRR / share first; the median
set holds 98 to 100 candidates, because the shortlist is mostly of one formula), and the median per-molecule rank
correlation of the new term with the ranker's and GLACIER's cosines:

| molecules | n | the new term | the ranker's cosine | GLACIER's cosine | the analogue term | a random order | Spearman with the ranker's cosine / GLACIER's |
|---|---:|---|---|---|---|---|---|
| Enveda natural products, every molecule | 169 | 0.282 / 11 % | 0.371 / 22 % | 0.437 / 28 % | 0.498 / 33 % | 0.072 / 2 % | 0.65 / 0.61 |
| … positive mode only | 70 | 0.303 / 11 % | 0.362 / 21 % | 0.568 / 41 % | 0.492 / 29 % | 0.065 / 1 % | 0.59 / 0.60 |
| … with a negative-mode spectrum | 99 | 0.267 / 10 % | 0.378 / 22 % | 0.345 / 18 % | 0.503 / 35 % | 0.078 / 2 % | 0.67 / 0.61 |
| … the same, the simulation moved by −2 protons | 99 | 0.248 / 10 % | | | | | 0.62 / 0.63 |
| … GLACIER never saw | 14 | 0.197 / 7 % | 0.380 / 29 % | 0.245 / 7 % | 0.386 / 21 % | 0.074 / 2 % | 0.64 / 0.50 |
| TIMS Bench plant standards | 17 | 0.245 / 12 % | 0.284 / 18 % | 0.337 / 12 % | 0.450 / 29 % | 0.058 / 1 % | 0.60 / 0.51 |
| Public natural products (337) | 310 | 0.186 / 7 % | 0.280 / 13 % | 0.263 / 15 % | 0.386 / 24 % | 0.083 / 2 % | 0.58 / 0.38 |
| … positive mode only | 62 | 0.201 / 5 % | 0.302 / 13 % | 0.437 / 32 % | 0.511 / 40 % | 0.083 / 2 % | 0.62 / 0.57 |
| … GLACIER never saw | 158 | 0.175 / 8 % | 0.271 / 13 % | 0.200 / 11 % | 0.345 / 19 % | 0.084 / 2 % | 0.50 / 0.30 |

The term carries signal (three to four times a random order), but less than each term the default set has, in every
group, and its correlation with them is moderate (0.3 to 0.67; no group above 0.9). GLACIER saw 154 of Enveda's 168
development molecules, so the GLACIER-based terms there are inflated; the rows "GLACIER never saw" are the fair ones.

Where the default set fails (the answer shortlisted but not first), the new term scores the answer above the default
set's first candidate in 45 % of Enveda's 55 such molecules and 37 % of Public natural products' 184, the ranker's
cosine in 18 % and 14 %, GLACIER's cosine in 29 % and 30 %. It disagrees with the default set's mistakes more often
than the existing terms do, but in fewer than half of them, and it also disagrees where the default set is right.

## The development folds

Cross-fitted, paired by molecule against the default set, with a 95 % bootstrap interval; "no reference" hides every
reference spectrum of the molecule, "board-like" hides its twins. The variant `35 eV, as is, ranker pooling`:

| fit | weights (all folds; changes of b and c) | Enveda, no reference | Enveda, board-like | Public NP, no reference | pooled, no reference | pooled, board-like | pooled, GLACIER never saw, no reference |
|---|---|---|---|---|---|---|---|
| b, c and w | b −9.76, c −11.41, w −1.63 | +0.004 [−0.017, +0.025] | +0.008 [−0.007, +0.024] | +0.025 [+0.012, +0.040] | +0.018 [+0.007, +0.030] | +0.010 [+0.001, +0.019] | +0.015 [−0.003, +0.033] |
| w alone (b, c held) | w −6.86 | −0.010 [−0.024, +0.005] | −0.003 [−0.014, +0.010] | +0.008 [−0.005, +0.022] | +0.002 [−0.008, +0.013] | −0.001 [−0.009, +0.007] | +0.005 [−0.016, +0.028] |
| control: b and c, without the term | b −10.63, c −11.71 | +0.005 [−0.014, +0.024] | +0.008 [−0.006, +0.023] | +0.027 [+0.013, +0.041] | +0.019 [+0.009, +0.030] | +0.012 [+0.003, +0.021] | +0.016 [−0.003, +0.034] |
| control: b, c, w, f, l, an | b −10.47, c −11.84, w −1.40, f +0.17, l +0.44, an +0.47 | +0.006 [−0.016, +0.029] | +0.011 [−0.006, +0.027] | +0.025 [+0.010, +0.041] | +0.018 [+0.005, +0.031] | +0.008 [−0.002, +0.018] | +0.012 [−0.008, +0.032] |
| control: b, c, f, l, an, without the term | b −11.27, c −12.11, f +0.13, l +0.45, an +0.51 | +0.009 [−0.012, +0.030] | +0.010 [−0.006, +0.027] | +0.029 [+0.014, +0.046] | +0.021 [+0.009, +0.035] | +0.010 [−0.000, +0.021] | +0.020 [−0.003, +0.041] |

Pooled: the three development datasets' 522 molecules of folds 0 to 4 (Enveda 168, TIMS Bench 17, Public natural
products 337). Every gain in this table comes from lowering b and c; the term's own part is the difference between a
fit and its control without the term, and it is zero or negative.

The other variants, each with the same fits (the record holds every group):

| variant | w alone: weight | w alone: Enveda, no reference | w alone: pooled, no reference | w alone: pooled, board-like | b, c and w: w | b, c and w: pooled, no reference |
|---|---|---|---|---|---|---|
| 35 eV, as is, ranker pooling (chosen) | −6.86 | −0.010 [−0.024, +0.005] | +0.002 [−0.008, +0.013] | −0.001 [−0.009, +0.007] | −1.63 | +0.018 [+0.007, +0.030] |
| 35 eV, negative moved, ranker pooling | −8.24 | −0.010 [−0.027, +0.007] | −0.000 [−0.010, +0.010] | −0.000 [−0.008, +0.008] | −2.05 | +0.017 [+0.006, +0.029] |
| 35 eV, as is, GLACIER's spectra | −6.80 | −0.013 [−0.029, +0.003] | +0.001 [−0.009, +0.013] | −0.002 [−0.010, +0.006] | −1.80 | +0.018 [+0.007, +0.029] |
| 35 eV, negative moved, GLACIER's spectra | −8.09 | −0.012 [−0.028, +0.006] | −0.000 [−0.009, +0.011] | +0.000 [−0.008, +0.008] | −2.20 | +0.017 [+0.006, +0.028] |
| 35 eV, as is, mean query | −6.47 | −0.012 [−0.028, +0.003] | +0.001 [−0.009, +0.012] | −0.002 [−0.010, +0.006] | −1.53 | +0.019 [+0.008, +0.030] |
| 35 eV, negative moved, mean query | −7.77 | −0.007 [−0.026, +0.015] | −0.001 [−0.010, +0.011] | +0.000 [−0.009, +0.009] | −1.94 | +0.018 [+0.006, +0.029] |
| `unknown` energy, as is, ranker pooling (read after the external check) | −6.77 | −0.012 [−0.024, −0.000] | +0.002 [−0.008, +0.013] | −0.001 [−0.008, +0.006] | −1.56 | +0.019 [+0.008, +0.031] |
| `unknown` energy, negative moved, ranker pooling (the same) | −8.17 | −0.013 [−0.029, +0.005] | −0.001 [−0.010, +0.010] | −0.000 [−0.009, +0.008] | −2.00 | +0.018 [+0.006, +0.029] |

The two variants with the energy token `unknown` were embedded and read on the development folds after the external
check, while the machine was free; they choose nothing and read as the 35 eV token does (inside the answer's formula,
alone: Enveda 0.287, Public natural products 0.189, against 0.282 and 0.186).

**By mode** (no reference, Enveda): with b, c and w, the molecules with a negative-mode spectrum read −0.014
[−0.044, +0.015] (98) and those in positive mode only +0.029 [+0.005, +0.056] (70); the control without the term reads
−0.006 and +0.020 there, and w alone −0.016 and −0.001. Moving the simulation by −2 protons does not help the
negative-mode molecules (w alone −0.024 [−0.050, +0.001] there).

**The chosen variant**: `35 eV, as is, ranker pooling`, fit b, c and w: the presentation `sim67` was trained on, and
the best of the variants by w alone, pooled. It was read on the external check to report it, not to adopt it.

## The guard: GNPS timsTOF stress, read before the external check

The chosen variant and its weights (b −9.76, c −11.41, w −1.63) on 300 never-seen molecules of folds 0 to 4 (150
PubChem-only and 150 annotated answers at random), read and not fitted on. The set has no capture of every candidate,
so the reading orders the default set's first 100 rows of each molecule (approximate):

| GNPS timsTOF stress, never seen | n | board-like | no reference | the term's own part, board-like (against b and c without it) |
|---|---:|---|---|---|
| PubChem-only answers | 150 | +0.007 [−0.011, +0.025] | −0.008 [−0.037, +0.022] | −0.001 [−0.002, +0.001] |
| annotated answers | 150 | +0.000 [−0.000, +0.002] | −0.007 [−0.017, +0.000] | −0.004 [−0.012, +0.000] |

No warning there; but the PubChem-only answers of this set are mostly first already (board-like 0.79), so it could
not show the loss that CASMI 2022 transfer shows below.

## The external check (read once)

CASMI 2022 transfer, the 373 molecules the ranker never saw with no reference spectrum left, the chosen variant and its
weights against the default set, paired by molecule. On this stratum board-like (twins hidden) and no reference are the
same reading, since no reference spectrum is left. The whole dataset (468) was not embedded: **not measured**.

| CASMI 2022 transfer, board-like | n | default set | with the term | difference | rise / fall | hit@25 |
|---|---:|---:|---:|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.378 | 0.408 | **+0.030 [+0.010, +0.051]** | 41 / 20 | 0.802 → 0.831, +0.029 [+0.006, +0.058] |
| PubChem-only answers of the same stratum | 201 | 0.267 | 0.215 | **−0.053 [−0.076, −0.032]** | 8 / 63 | 0.577 → 0.507, −0.070 [−0.110, −0.035] |
| the whole stratum | 373 | 0.318 | 0.304 | −0.015 [−0.031, +0.001] | 49 / 83 | 0.681 → 0.657, −0.024 [−0.046, −0.003] |
| the whole dataset | 468 | | | not measured | | |
| by mode: with a negative-mode spectrum | 161 | 0.307 | 0.302 | −0.004 [−0.028, +0.017] | 23 / 37 | |
| by mode: positive mode only | 212 | 0.328 | 0.305 | −0.023 [−0.046, +0.000] | 26 / 46 | |

**A second reading, said so**: the control fit, b and c without the term (b −10.63, c −11.71), so that the term's
own part could be read. It was decided before the first reading, because on the development folds the refit of b and c
alone gained as much as the fit with the term.

| CASMI 2022 transfer, board-like | n | b and c without the term, against the default set | the term's own part (with it, against the control) |
|---|---:|---|---|
| key row | 172 | +0.031 [+0.008, +0.056] | −0.002 [−0.012, +0.010] |
| PubChem-only answers | 201 | −0.048 [−0.073, −0.026] | −0.004 [−0.013, +0.004] |
| the whole stratum | 373 | −0.012 [−0.029, +0.005] | −0.003 [−0.010, +0.004] |

**The forecast.** By the protocol's rule (the board has moved by 0.26 to 0.57 of the key row's gain) the key row's
+0.030 gives 0.417 to 0.426 against 0.409. Beside it, the manager's regression over the ten scored pipelines (not the
repository's rule), 0.44 × the key row's change + 0.63 × the PubChem-only row's change, gives −0.020, about 0.389. Both
gains and losses come from lowering b and c, not from the term: the term's own part is zero within ±0.012 on every row.
Lowering the ranker's and GLACIER's weights hands the order to the class term, which favours annotated candidates; the
annotated answers rise and the PubChem-only answers fall, as in the earlier experiments of this session.

The first attempt at the external reading (17:02) stopped with an error in the count by mode before it wrote or printed
any number; the same variant and weights were read again at once (the record says so).

## Why it does not add, and what next

`sim67` was trained to bring a spectrum, measured or simulated, close to its structure's embedding. So the embedding of
a candidate's simulation is close to the candidate's structure embedding, and the new term is roughly the ranker's
cosine read again through GLACIER's errors: a weaker copy of a term the default set already weighs (rank correlation 0.5
to 0.67 with it inside the formula). The fit gives the copy a small negative weight. What could make a learned
spectrum-to-spectrum similarity useful, not tried here:

- a head or a fine-tune of the tower trained on pairs of a measured spectrum and the simulation of its own structure,
  against the simulations of its isomers (a GPU run, outside this session's limits);
- GLACIER's simulations at the query's own energy (the stores hold 35 eV only; the energy token alone moved nothing:
  on Enveda the term inside the formula reads 0.287 with the token `unknown`, 0.282 with 35 eV).

The refit of b and c that moved CASMI 2022 transfer is not a candidate either: it trades the PubChem-only answers for
the annotated ones.

## Cost on Kaggle (not proposed, so nothing ships)

The notebook already simulates every shortlisted structure (about 39,000 for 400 molecules), so the term's extra cost
is embedding those spectra with the tower, once more for the negative-mode molecules if the moved form were used.
Measured here, one process with one torch thread: 5.0 to 5.6 spectra a second under bfloat16 autocast, 2.2 a second in
float32 (the box was shared, about 30 busy cores of 32). For 39,000 spectra on Kaggle's 4 cores that is about 30
minutes under bfloat16, if Kaggle's processor runs bfloat16 as fast as this one (not measured), and about 75 minutes in
float32 (estimated from this box's rate, not measured on Kaggle). No new file would ship: the ranker's checkpoint and the
simulations are already there.

## Reproduce

    export SIM_EMBEDDING_CAPTURES=<the default set's every-candidate captures (loss decomposition's capture.py)>
    .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding.py plan
    .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding.py embed --worker I --workers 7   # I = 0 .. 6
    .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding_read.py development
    .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding_read.py choose --variant "35 eV, as is, ranker pooling" --fit "b, c and w" --why ...
    .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding_read.py guard
    .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding_read.py external --control

The baseline is the default set's reading in the branch `pubchem-only-share`
(`/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share`, view `up_to_3_spectra`).
The captures of Enveda natural products, Public natural products and CASMI 2022 transfer are the loss
decomposition's; those of TIMS Bench plant standards and CASMI 2017 were made with a copy of its `capture.py`. The
embeddings are in this checkout's `build/simulated_feature/sim_embedding/` (float16, unit rows).
