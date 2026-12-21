# FIORA's simulated spectra beside GLACIER's (17 November 2026)

**The result.** For negative query spectra, FIORA's simulated [M-H]- spectrum is a better forward model than GLACIER's
[M+H]+ simulation moved by -2 protons, the makeshift of the default set. One variant gains on the development folds:
FIORA's cosine on the negative spectra in place of GLACIER's shifted one, GLACIER's term on the positive spectra unchanged
(c held at 17.767), FIORA's weight fn = 9.17 fitted. Pooled over the development molecules, no reference: +0.017
[+0.003, +0.031]; board-like: +0.015 [+0.003, +0.028]; on the molecules no model saw: +0.045 [+0.011, +0.076]. On
CASMI 2022 transfer, read once, board-like, the key row moves by +0.016 [-0.010, +0.044] (172 molecules) and the
PubChem-only answers of the same stratum by +0.000 [-0.010, +0.008] (201). The forecast for the public board is 0.413
to 0.418 against 0.409, inside the board's noise of 0.03.

The gain is in the molecules with negative spectra only. A molecule with positive spectra only keeps its place by
construction, and the molecules with both modes do not move on average (+0.001 [-0.015, +0.017] board-like on the
development folds). CASMI 2022 transfer's key row has 81 of 172 molecules with negative spectra only; the hidden test's
placeholder has 7 %. At the test's mix of modes the expected gain is about +0.003 on the key row's scale (estimated
below), so the board would move by about +0.001.

**Why the molecules with both modes gain nothing** (the follow-up below). The pooling is not the cause. On those
molecules FIORA's cosine over the negative spectra is weak. Inside the answer's formula it puts the answer at median
place 10 (first in 5 %). GLACIER's cosine over the positive spectra puts it at median 4 (first in 25 %). Two separate
terms, one per mode (variant e), read the same as the pooled term (+0.001 board-like on both-mode molecules). FIORA's
strong reading comes mostly from one library. On the 40 negative-only molecules of CEMBIO it puts the answer at median
place 2 (first in 40 %). On the negative spectra of MoNA and of Enveda natural products (the closest set to the test),
it puts the answer at median 7 to 12 (first in 4 to 13 %). No energy setting changes that. The rule written
beforehand keeps variant c and the recorded set. A second reading of the external check, with FIORA on the first 100
candidates, gives the same rows as the first.

A new named set holds the variant, `ranker-glacier-fiora-fragments-analogues`. The default set and its output are
unchanged. The stage runs the new set end to end from a store of FIORA's simulations made beforehand. The Kaggle
deployment does not ship FIORA yet.

## What was built

- **The harness**, [`scripts/fiora_term.py`](scripts/fiora_term.py). It reads the default set's library-off runs of the
  evaluation datasets (branch `pubchem-only-share`, view `up_to_3_spectra`) and computes, for each candidate and each
  comparable query spectrum, GLACIER's cosine and FIORA's cosine with the same matched-peak cosine
  (`simulated.comparable` and `simulated.cosine`). It then changes only GLACIER's term and re-orders each molecule's
  candidates; the library conditions are assembled as `pipeline_readings.py` does. With the default term it gives every
  place of the default set's reading: 0 places differ over the 407 development molecules, the 300 molecules of the
  stress set and the 632 molecules of the external check, and GLACIER's term is reproduced to 0.0 per candidate.
- **The store builder**, [`scripts/fiora_store.py`](scripts/fiora_store.py). It runs FIORA OS v1.0.0 in FIORA's own
  environment (`build/fiora/venv` of the main checkout, read-only) as `fiora_check.py` ran it on 11 November, and writes
  parquet shards of (smiles, adduct, energy, m/z, intensity, error). That environment's interpreter link names
  `/usr/bin/python3.12`, which the box no longer has; the builder runs on uv's CPython 3.12.3 and adds the environment's
  site-packages itself.
- **The scorer of the stage**, [`pipeline/isomer_rank/fiora_term.py`](../../isomer_rank/fiora_term.py) with
  `scorers.fiora_cosine`, and GLACIER's option `glacier_negative: "fiora"` (a negative spectrum counts 0 in GLACIER's
  mean). The stage reads FIORA's stores (`--fiora-store`) and does not import FIORA. When a store lacks a simulation
  the run needs, the stage writes the list (`fiora_tasks.parquet` in its output directory) and stops.
- **The set** `ranker-glacier-fiora-fragments-analogues`, written from the record by `fiora_term.py weight-set`, and
  **the tests**, [`pipeline/tests/test_fiora_term.py`](../../tests/test_fiora_term.py).

**FIORA's energy.** FIORA's energy input is the normalised collision energy that its training library records
([energy_scale.json](energy_scale.json): the NCE fits FIORA's training spectra slightly better than the eV). A stated
energy is turned into it as NCE = eV x 500 / precursor m/z, rounded to 5, within 10 to 80. Each step of a stepped energy
is simulated and the steps are merged. A spectrum that states no energy (CASMI 2022 transfer, TIMS Bench plant
standards, GNPS timsTOF stress) gets FIORA's simulations at 20, 35 and 60 merged. The policy was fixed before any
reading.

**What was simulated.** FIORA simulated each molecule's first 40 candidates by the default set's score (the time of the
day did not allow 100), in the modes its comparable spectra need: 143,070 simulations of 46,585 structures in about 26
minutes on 6 processes (one torch thread each), none failed. In the harness, a candidate past the first 40 keeps GLACIER's cosine in place of
FIORA's, and the weights are fitted on the first 40 only. The stage itself scores every shortlisted candidate; its
end-to-end run (below) agrees with the harness.

**Exposure.** A molecule is "seen by FIORA" when its answer's key has an MSnLib row in the cleaned table
(`ingest_lib` `pluskal_ms2`: MSnLib v8 there, v7 in FIORA's training, so the flag is cautious). "Never seen" means seen
by none of the ranker (`trained_on`), GLACIER (`in_massspecgym_any_split`) and FIORA.

| molecules read | n | never seen | FIORA saw |
|---|---:|---:|---:|
| Enveda natural products, folds 0 to 4 | 168 | 4 | 151 |
| TIMS Bench plant standards | 17 | 1 | 13 |
| Public natural products, folds 0 to 4, never seen by the ranker: every molecule no model saw and 100 others (seed 0) | 222 | 122 | 71 |
| GNPS timsTOF stress, folds 0 to 4, never seen by the ranker: 150 PubChem-only and 150 annotated answers (seed 0) | 300 | 222 | 65 |
| CASMI 2022 transfer | 468 | 374 | 69 |
| CASMI 2017 | 164 | 22 | 118 |

FIORA was trained on 90 % of Enveda natural products. The weights are fitted on the 127 development molecules no model
saw (24 to 30 per fold).

## Each forward model alone

Inside the answer's formula, among the candidates FIORA simulated, the never-seen development molecules (the answer's
median place by each cosine, and the share where it is first):

| molecules | n | GLACIER (as the default) | FIORA (stated energy, else 20 + 35 + 60) | the ranker's cosine |
|---|---:|---|---|---|
| negative spectra only | 56 | median 14, first 5 % | median 2.5, first 32 % | median 3.5, first 14 % |
| positive spectra only | 12 | median 4.5, first 8 % | median 6.5, first 8 % | median 5.5, first 17 % |
| both modes | 36 | median 6.5, first 25 % (positive spectra only: median 8, 17 %) | median 7.5, first 14 % | median 5, first 25 % |

On the molecules FIORA did not see (positive spectra only, 33), GLACIER is far ahead (median 3 against 12). FIORA's
cosine is weakly rank-correlated with GLACIER's (median Spearman 0.27 among same-formula candidates) and hardly with the
ranker's (0.13). So FIORA is the better model for negative spectra and the worse one for positive spectra, as the check
of 11 November found.

## The variants on the development folds

Each variant changes only GLACIER's term; every other weight of the default set is held, except in the two controls.
The weights are fitted by the conditional log-likelihood of the answer within its formula (among the candidates FIORA
simulated, the rest of the score as the offset, L2 1e-4), on the never-seen molecules, cross-fitted by fold (fitted on
four folds, read on the fifth). Gains are paired by molecule against the default set, with a 95 % bootstrap interval.
"At the test's mode mix" weighs the board-like gains of the molecules with positive spectra only, both modes and
negative spectra only by 69 %, 24 % and 7 %.

| variant | weights (all folds) | pooled, no reference | pooled, board-like | never seen, no reference | FIORA did not see, no reference | FIORA saw, no reference | at the test's mode mix, board-like |
|---|---|---|---|---|---|---|---:|
| a: separate FIORA term | c 5.892, w 6.9776 | -0.001 [-0.018, +0.015] | +0.006 [-0.007, +0.019] | +0.029 [-0.001, +0.058] | +0.017 [-0.006, +0.041] | -0.015 [-0.038, +0.008] | -0.0070 |
| b: FIORA averaged with GLACIER | c 12.7927 | -0.000 [-0.016, +0.017] | +0.007 [-0.006, +0.020] | +0.031 [+0.002, +0.060] | +0.021 [-0.002, +0.045] | -0.015 [-0.037, +0.006] | -0.0057 |
| c: FIORA for negative spectra | c 6.1032, w 9.1531 | +0.010 [-0.006, +0.028] | +0.011 [-0.003, +0.025] | +0.040 [+0.004, +0.074] | +0.026 [-0.001, +0.054] | -0.002 [-0.022, +0.018] | -0.0041 |
| d: c plus FIORA averaged in for positive | c 2.9669, w 9.1236 | +0.004 [-0.014, +0.024] | +0.010 [-0.004, +0.024] | +0.043 [+0.009, +0.078] | +0.026 [-0.001, +0.053] | -0.011 [-0.035, +0.014] | -0.0034 |
| a, c held at 17.767 | c 17.767, w 6.2643 | +0.010 [-0.004, +0.023] | +0.010 [+0.000, +0.020] | +0.033 [+0.008, +0.058] | +0.026 [+0.006, +0.048] | -0.002 [-0.018, +0.016] | -0.0001 |
| **c, c held at 17.767 (chosen)** | c 17.767, fn 9.1725 | **+0.017 [+0.003, +0.031]** | **+0.015 [+0.003, +0.028]** | **+0.045 [+0.011, +0.076]** | +0.034 [+0.008, +0.061] | +0.004 [-0.010, +0.019] | +0.0044 |
| d, c held at 17.767 | c 17.767, w 8.8843 | -0.003 [-0.022, +0.016] | +0.009 [-0.004, +0.023] | +0.039 [+0.003, +0.073] | +0.024 [-0.004, +0.053] | -0.022 [-0.046, +0.001] | -0.0060 |
| control: a, f, l and an free | c 6.0371, w 6.6606, fragment x 1.1008, analogue x 1.4712 | +0.006 [-0.011, +0.023] | +0.008 [-0.006, +0.022] | +0.027 [-0.004, +0.058] | +0.022 [-0.004, +0.048] | -0.006 [-0.029, +0.017] | -0.0024 |
| control: c, f, l and an free | c 5.7725, w 8.9198, fragment x 1.0826, analogue x 1.4501 | +0.013 [-0.006, +0.031] | +0.012 [-0.003, +0.027] | +0.034 [-0.004, +0.071] | +0.032 [+0.001, +0.062] | -0.001 [-0.022, +0.020] | -0.0010 |

In variants c and d, w (named fn in the set) weighs FIORA's cosine on the negative spectra and c GLACIER's on the
positive ones. When c is fitted with FIORA's weight, the fit lowers c to 3 to 6 and the molecules with positive spectra
only lose; that is why the variants with c held do better. In the controls, f and l are freed as one multiplier of the
fragment term (the run holds f * frag + l * loss as one column).

**The chosen variant**: c, with c held at 17.767 and fn = 9.1725 (fn by fold: 10.66, 8.82, 8.57, 8.71, 9.45). Why: the
highest cross-fitted gain pooled under no reference and board-like, and on the molecules no model saw; it gains on the
molecules FIORA did not see and not on those it saw, so the gain is not FIORA's exposure (unlike MIST's of the same
day); and a molecule with positive spectra only, 69 % of the hidden test, keeps its place.

| development molecules | n | no reference | board-like | rise / fall (board-like) |
|---|---:|---|---|---|
| Enveda natural products | 168 | +0.002 [-0.013, +0.018] | +0.006 [-0.007, +0.021] | 4 / 4 |
| Enveda natural products, negative spectra only | 18 | +0.028 [-0.076, +0.157] | +0.053 [-0.006, +0.160] | 2 / 1 |
| TIMS Bench plant standards | 17 | +0.000 | +0.000 | 0 / 0 |
| Public natural products (the sample) | 222 | +0.029 [+0.007, +0.054] | +0.023 [+0.004, +0.043] | 30 / 16 |
| Public natural products, negative spectra only | 80 | +0.085 [+0.034, +0.138] | +0.061 [+0.021, +0.107] | 17 / 6 |
| pooled | 407 | +0.017 [+0.003, +0.031] | +0.015 [+0.003, +0.028] | 34 / 20 |
| pooled, never seen | 127 | +0.045 [+0.011, +0.076] | +0.033 [+0.005, +0.059] | 21 / 8 |
| pooled, FIORA saw | 235 | +0.004 [-0.010, +0.019] | +0.005 [-0.007, +0.019] | 10 / 9 |
| pooled, FIORA did not see | 172 | +0.034 [+0.008, +0.061] | +0.029 [+0.006, +0.051] | 24 / 11 |
| pooled, positive spectra only | 132 | +0.000 | +0.000 | 0 / 0 |
| pooled, negative spectra only | 98 | +0.074 [+0.030, +0.122] | +0.059 [+0.022, +0.102] | 19 / 7 |
| pooled, both modes | 174 | -0.003 [-0.021, +0.015] | +0.001 [-0.015, +0.017] | 15 / 13 |

**The guard on GNPS timsTOF stress** (300 molecules, read and not fitted): +0.000 for the 150 PubChem-only and the 150
annotated answers, under both conditions. The stress set has positive spectra only, so the chosen variant cannot move
it, and the guard says nothing about PubChem-only answers in negative mode. No development set holds them: Public
natural products has one PubChem-only answer.

## The external check (read once)

The chosen variant at fn = 9.1725, board-like (twins hidden), paired by molecule against the default set. No other
variant was read on the external check.

| CASMI 2022 transfer | n | default set | with FIORA | difference | rise / fall | hit@25, difference |
|---|---:|---:|---:|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3945 | +0.016 [-0.010, +0.044] | 28 / 15 | +0.006 [-0.012, +0.029] |
| of which negative spectra only | 81 | 0.3762 | 0.4105 | +0.034 [-0.026, +0.092] | 28 / 15 | |
| of which positive spectra only | 70 | 0.4207 | 0.4207 | +0.000 | 0 / 0 | |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2672 | +0.000 [-0.010, +0.008] | 14 / 14 | +0.005 [-0.015, +0.025] |
| of which negative spectra only | 80 | 0.2360 | 0.2363 | +0.000 [-0.024, +0.022] | 14 / 14 | |
| the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3259 | +0.008 [-0.006, +0.022] | 42 / 29 | +0.005 [-0.008, +0.021] |
| the whole dataset | 468 | 0.4132 | 0.4204 | +0.007 [-0.004, +0.018] | 45 / 29 | +0.009 [-0.004, +0.021] |
| the whole dataset, FIORA saw | 69 | 0.8231 | 0.8304 | +0.007 [+0.000, +0.022] | 1 / 0 | |
| the whole dataset, FIORA did not see | 399 | 0.3423 | 0.3495 | +0.007 [-0.005, +0.020] | 44 / 29 | |
| **CASMI 2017**, the whole dataset | 164 | 0.7082 | 0.7156 | +0.007 [-0.008, +0.025] | 6 / 5 | -0.006 [-0.018, +0.000] |
| CASMI 2017, negative spectra only | 21 | 0.7974 | 0.8243 | +0.027 [-0.003, +0.079] | 2 / 1 | |
| CASMI 2017, both modes | 72 | 0.8264 | 0.8355 | +0.009 [-0.024, +0.044] | 4 / 4 | |

The key row's molecules are all unseen by FIORA. CASMI 2022 transfer has no molecule with spectra of both modes.

**The forecast.** The board has moved by 0.26 to 0.57 of the key row's gain: 0.413 to 0.418 against 0.409. The
manager's regression over the ten scored pipelines (0.44 x the key row's change + 0.63 x the PubChem-only row's change;
not the repository's rule) gives 0.416. Both assume the board's mix of modes is the key row's, where 47 % of the
molecules have negative spectra only. At the hidden test's placeholder mix (69 % positive only, 24 % both, 7 % negative
only), with the key row's gain on negative-only molecules (+0.034) and the development folds' on both-mode molecules
(+0.001), the key row's gain would be about 0.07 x 0.034 + 0.24 x 0.001 = +0.003, and the board 0.410 to 0.411
(estimated, not measured). Every forecast is inside the board's noise of 0.03.

## Follow-up: the molecules with both modes (17 November 2026, 16:40 to 17:00)

The manager asked why the both-mode molecules gain nothing. In variant c, a negative spectrum's FIORA cosine shares one
mean with the positive spectra's GLACIER cosines. Commands: `fiora_term.py bymode`, `bymode-choose` and `external2`.
They write the record's keys `by_mode`, `by_mode_rule`, `by_mode_choice` and `external_second`.

**The diagnosis.** The development molecules with both modes (174) have 1.25 positive and 1.21 negative spectra on
average. The table reads 164 of them: those whose answer is among the candidates FIORA simulated, with a rival of its
formula. Inside the answer's formula, among the candidates FIORA simulated, it gives the answer's median place and the
share where it is first:

| scored by | both modes, first 40 (164) | both modes, never seen (36) | both modes, first 100 on the negative spectra (169) |
|---|---|---|---|
| (i) GLACIER's mean cosine over the positive spectra | 4, 25 % | 8, 17 % | 5, 24 % |
| (ii) FIORA's mean cosine over the negative spectra | 10, 5 % | 8, 8 % | 16, 5 % |
| (iii) variant c's pooled term (c 17.767, fn 9.1725) | 4, 22 % | 5, 17 % | 4, 21 % |
| (iv) the sum of the two means | 5, 18 % | 5, 19 % | 5, 17 % |
| (v) two terms, c 17.767 and fn 9.1725 | 4, 23 % | 5, 17 % | 4, 22 % |
| the ranker's cosine | 4, 19 % | 5, 25 % | 4, 18 % |

On these molecules FIORA's negative-mode evidence is weaker than GLACIER's positive-mode evidence and weaker than the
ranker's. So the way it is pooled hardly matters. Row (ii) by group, on the first 40:

| molecules with a negative spectrum | n | FIORA over the negative spectra | the ranker's cosine |
|---|---:|---|---|
| Public natural products, negative only, CEMBIO | 40 | median 2, first 40 % | median 3.75, first 10 % |
| Public natural products, negative only, MoNA | 23 | median 7, first 13 % | median 11, first 9 % |
| Public natural products, both modes, MoNA | 65 | median 12, first 5 % | median 5, first 14 % |
| Enveda natural products, both modes | 78 | median 11, first 4 % | not read |
| Enveda natural products, negative only | 17 | median 10, first 6 % | not read |

CEMBIO gives most of the development gain on negative-only molecules: under no reference its 40 molecules gain +0.11
each on average, MoNA's 34 gain +0.04. Mass does not explain it: the CEMBIO molecules have a median of 324 Da, MoNA's both-mode ones 373 Da.
Every group has 40 candidates of the answer's formula in reach.

**The energies.** Enveda natural products has 136 negative spectra. Their stated energies are 20;50 eV (34), 40 (22),
60 (18), 35 (13), 20;40;60;80 (13), 20;40;60 (10), 80 (9), 50 (9), 20 (7) and 0;20;40;60;80 (1). The precursors are at
301 to 514 m/z (the quartiles). FIORA was given one NCE per step (eV x 500 / m/z, rounded to 5, within 10 to 80). That
is one step for 78 spectra, two for 34, three for 13 and four for 11. The most frequent values are NCE 80 (21 spectra),
45 (11) and 30 (8). FIORA was also run at 20, 35 and 60 on these spectra (25,257 more simulations). On Enveda's
both-mode molecules the answer's median place is 11 with the stated energy, 9.5 with the three merged, 9 at 20 and 11
at 60. On Public natural products' negative-only molecules it is 3 under every setting. The energy is not the cause.

**The variants.** They were fitted as before, on the never-seen molecules, cross-fitted by fold, with FIORA on the
negative spectra of the first 100 shortlisted candidates (21,588 more structures).

- **e:** c x GLACIER's mean cosine over the positive spectra + fn x FIORA's mean cosine over the negative spectra. Each
  term is present only when the molecule has spectra of that mode. c is held.
- **f:** the same with c free.
- **g** (the ranker's cosine split by mode) was not read: the runs hold the ranker's cosine already pooled over the
  spectra.

| variant (first 100) | weights | both modes (174), board-like | negative only (98), board-like | positive only (132) | both and negative together (272), board-like | at the test's mode mix, board-like |
|---|---|---|---|---|---|---|
| c, c held (the recorded set's form) | c 17.767, fn 9.1358 | +0.001 [-0.015, +0.017] | +0.062 [+0.024, +0.104] | 0 | +0.023 [+0.006, +0.042] | +0.0046 [-0.0004, +0.0093] |
| e: two terms by mode, c held | c 17.767, fn 7.5496 | +0.001 [-0.019, +0.021] | +0.057 [+0.021, +0.097] | 0 | +0.021 [+0.002, +0.041] | +0.0042 [-0.0012, +0.0094] |
| f: two terms by mode, c free | c 4.4212, fn 7.4542 | -0.005 [-0.024, +0.013] | +0.056 [+0.020, +0.096] | -0.013 [-0.031, -0.001] | +0.017 [-0.001, +0.036] | -0.0064 [-0.0201, +0.0036] |

On the first 40 the same three read +0.022, +0.023 and +0.016 on both modes and negative only together. A negative-only
molecule reads the same under c and e at the same weights (0 of 98 places differ); e's fitted fn is lower. Extending
FIORA from the first 40 to the first 100 candidates moves c's readings by at most 0.002. e's both-mode gain falls from
+0.005 to +0.001.

**The choice** follows the rule written before the first-100 reading (the record's `by_mode_rule`). A variant that
moves a positive-only molecule is out: that removes f. Of the rest, e would replace c only if it beat c by more than
0.003 board-like on the both-mode and negative-only molecules together. It does not (+0.021 against +0.023). So c and
the recorded set stay, and no second set is written.

**The second reading of the external check** (disclosed as such: the first reading counts). It uses the recorded set's
weights, with FIORA on the negative spectra of the first 100 shortlisted candidates, as the stage runs it:

| | n | difference, board-like | rise / fall | hit@25 |
|---|---:|---|---|---|
| CASMI 2022 transfer, key row | 172 | +0.016 [-0.010, +0.044] | 28 / 16 | +0.006 [-0.012, +0.029] |
| of which negative only / positive only | 81 / 70 | +0.034 [-0.026, +0.092] / 0 | | |
| PubChem-only answers of the same stratum | 201 | +0.001 [-0.009, +0.009] | 16 / 14 | +0.020 [+0.000, +0.045] |
| the whole stratum | 373 | +0.008 [-0.005, +0.022] | 44 / 30 | +0.013 [+0.000, +0.030] |
| the whole dataset | 468 | +0.008 [-0.003, +0.018] | 47 / 30 | +0.015 [+0.002, +0.030] |
| CASMI 2017 | 164 | +0.007 [-0.008, +0.025] | 6 / 5 | -0.006 [-0.018, +0.000] |
| CASMI 2017, both modes / negative only | 72 / 21 | +0.009 [-0.024, +0.044] / +0.027 [-0.003, +0.079] | | |

CASMI 2022 transfer has no molecule with spectra of both modes: 226 have positive spectra only, 183 negative only, and
59 no comparable spectrum. So the evidence on both-mode molecules comes from development (174 molecules) and CASMI
2017 (72).

**At the hidden test's mode mix** (69 % positive only, 24 % both, 7 % negative only). Each 95 % interval comes from
resampling each mode's molecules:

- **Development** (cross-fitted, first 100): +0.0046 [-0.0004, +0.0093] board-like.
- **The key row:** 0.69 x 0 + 0.24 x development's both-mode gain (+0.001) + 0.07 x the key row's negative-only gain
  (+0.034) = +0.0026 [-0.0029, +0.0081]. That puts the board at 0.4097 to 0.4105.
- **For comparison:** the repository's forecast from the key row as it is gives 0.413 to 0.418, and the manager's
  regression gives 0.417.

## The stage, end to end

On Enveda natural products (library off; the default set's inputs of the branch `pubchem-only-share`):

- the default set with this branch's code writes the same `ranked.parquet` as the baseline run, frame for frame;
- the new set's first run stopped and listed 10,231 simulations of 5,020 structures that the store lacked (the
  shortlisted candidates past the first 40); the builder made them in 102 s on 6 processes; the second run scored all
  17,045 shortlisted candidates (FIORA's step: 0.9 s; the run: 52 s on 2 processes);
- its library-off MRR@25 on folds 0 to 4 moves from 0.7696 to 0.7627 (8 molecules rise, 10 fall); the harness gives
  0.7696 to 0.7625 for the same (cross-fitted fn, first 40 only), and the answer's place agrees for 95 % of the
  molecules.

## Cost on Kaggle

- **What would ship**: FIORA's inference code (`fiora/GNN`, `fiora/MOL`, `fiora/MS`: 232 KB of Python, MIT), its state
  file `fiora_OS_v1.0.0_state.pt` (52 MB) and its parameters (1.3 KB), and three packages that the notebook lacks:
  torch_geometric 2.6.1 (pure Python; 11 MB installed), dill 0.3.9 (0.7 MB installed) and treelib 1.7.1 (0.16 MB
  installed). The wheel sizes were not measured. FIORA's modules also import IPython, matplotlib and networkx at the
  top; the project's environment has them, and whether the Kaggle image has them was not checked.
- **The project's environment**: `.venv` has no torch_geometric, dill or treelib; nothing was installed into it. With
  copies of those three packages put on `sys.path` (FIORA's own versions), FIORA runs in `.venv` (torch 2.14.1, RDKit
  2026.03.3) and gives the same peaks as in its own environment (torch 2.6.0, RDKit 2024.09.6) for 426 simulations of
  60 structures: identical m/z lists, intensities within 1.6e-6.
- **Time**: on this box, 0.12 core-seconds per structure for Enveda-like negative spectra (2.0 simulations per
  structure). The hidden test has about 400 molecules, 31 % of them with a negative spectrum, so about 12,400
  shortlisted structures: about 1,500 core-seconds, **about 6 minutes on 4 cores** (estimated from this box's rate, not
  measured on Kaggle). The cosines take about a second.
- The order on Kaggle would be: the stage's shortlist, then FIORA on the shortlisted structures of the molecules with
  negative spectra, then the stage. The stage's stop-and-list step does that in two runs; the notebook would need one
  step between them. That step is not written.

## Limits

- The harness simulated the first 40 candidates of each molecule (by the default set's score), not GLACIER's 100.
- Public natural products was read on a sample of 222 of its 844 never-seen molecules of folds 0 to 4 (all 122 that no
  model saw, and 100 others).
- The energy policy was fixed, not compared: the sum of 20, 35 and 60 was not simulated for spectra with a stated
  energy, so it cannot be read beside the stated energy there.
- No development set holds PubChem-only answers in negative mode; the protocol's guard on GNPS timsTOF stress cannot
  move with this variant.

## Reproduce

    .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py tasks
    ~/.local/share/uv/python/cpython-3.12.3-linux-x86_64-gnu/bin/python3.12 -I pipeline/results/fiora/scripts/fiora_store.py \
        --tasks build/fiora_term/tasks.parquet --store build/fiora_term/store --processes 6
    .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py cosines --datasets enveda_natural_products timsbench_plant_standards \
        public_natural_products gnps_timstof_stress casmi2022_transfer casmi2017
    .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py development
    .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py choose --variant "c: FIORA for negative spectra, c held at 17.767" --why ...
    .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py guard
    .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py external
    .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py weight-set

The follow-up on the both-mode molecules:

    .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py tasks --top-negative 100 --out build/fiora_term/tasks_negative100.parquet
    (the builder on that task list, as above)
    FIORA_TERM_COS=cosines100 .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py cosines --top-negative 100 --datasets ...
    FIORA_TERM_COS=cosines .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py bymode
    FIORA_TERM_COS=cosines100 .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py bymode
    FIORA_TERM_COS=cosines100 .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py bymode-choose
    FIORA_TERM_COS=cosines100 .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py external2

The stage with the new set: `stage.py ... --weights ranker-glacier-fiora-fragments-analogues --fiora-store DIR`. The
record: [fiora_term.json](fiora_term.json).
