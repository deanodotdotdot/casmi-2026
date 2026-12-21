# A structural-consensus term: read, not adopted (17 November 2026)

**The result.** A term that raises a candidate whose structural relatives the spectra also favour gains on the development folds (no reference, pooled, cross-fitted: +0.0116 [+0.0031, +0.0199]; board-like +0.0073 [+0.0013, +0.0132]), but not on the external check. On CASMI 2022 transfer's key row (never seen, no reference spectrum left, annotated answer; 172 molecules) board-like MRR@25 moves by +0.0014 [-0.0135, +0.0161], and on the PubChem-only answers of the same stratum (201) by -0.0202 [-0.0359, -0.0056]. The term is not made a scorer of the stage. The development datasets hold 1 PubChem-only answer among 1029 molecules, so they could not show the loss on PubChem-only answers; GNPS timsTOF stress, read afterwards as a diagnosis, shows the same direction.

## The term

For each molecule's first 100 candidates by the default set's score (`ranker-glacier-fragments-analogues`, library off):

    consensus(i) = sum over j != i of p_j * sim(i, j)^k
    new score(i) = score(i) + w * consensus(i)

p is a softmax of s / T over the 100, s the full score (variant a) or the score without the prior, that is without the class term and the literature counts (variant b). sim is the Tanimoto of Morgan count fingerprints (2,048 bits; radius 2, or radius 1). The other variants: the maximum over j in place of the sum (c), only the candidates of i's formula (d), the kernel k = 3 (e), and j = i included. w is chosen by a one-dimensional search of MRR@25 under the "no reference" condition (every reference spectrum of the molecule hidden), pooled over the development molecules: folds 0 to 4 of Enveda natural products (168), TIMS Bench plant standards (17) and the molecules of Public natural products the ranker never saw (844). The cross-fitted reading chooses w on four folds and reads the fifth. Every other weight of the default set is held.

The harness (`scripts/consensus_term.py`) re-orders the default set's library-off run (its `ranked.parquet`, each molecule's best 100 with every term) and assembles the library conditions as `pipeline_readings.py` does. At w = 0 it gives every place of the reading in the branch `pubchem-only-share`: 0 places differ over the 1,029 development molecules, and 0 on the external check and the stress set.

## The development folds

Each variant changes one thing from variant a (T = 1, the sum, every formula, k = 1, Morgan radius 2, j != i). Gains are paired by molecule against the default set, cross-fitted, with a 95 % bootstrap interval.

| variant | w (each fold) | pooled, no reference | pooled, board-like | Enveda, no reference | Enveda, board-like | Public NP never seen, no reference |
|---|---|---|---|---|---|---|
| a: p from the full score (base) | 1.5, 2 | +0.0022 [-0.0001, +0.0049] | +0.0018 [+0.0002, +0.0038] | +0.0010 [-0.0085, +0.0100] | +0.0009 [-0.0019, +0.0045] | +0.0025 [+0.0002, +0.0051] |
| a, T 3 | 6, 8 | +0.0031 [-0.0022, +0.0083] | +0.0028 [-0.0008, +0.0066] | -0.0005 [-0.0155, +0.0126] | +0.0040 [-0.0012, +0.0113] | +0.0036 [-0.0024, +0.0096] |
| a, T 10 | 12 | +0.0069 [+0.0014, +0.0121] | +0.0040 [-0.0001, +0.0081] | +0.0124 [+0.0019, +0.0244] | +0.0079 [+0.0002, +0.0176] | +0.0052 [-0.0014, +0.0114] |
| a, T 30 | 8, 12 | +0.0046 [-0.0005, +0.0097] | +0.0025 [-0.0012, +0.0064] | +0.0083 [-0.0003, +0.0182] | +0.0039 [-0.0013, +0.0111] | +0.0031 [-0.0029, +0.0089] |
| a, T infinite (p uniform) | 8, 16 | +0.0029 [-0.0026, +0.0086] | +0.0020 [-0.0023, +0.0065] | +0.0094 [-0.0017, +0.0227] | +0.0097 [-0.0002, +0.0226] | +0.0009 [-0.0057, +0.0074] |
| b: p from the evidence only | 3 | +0.0093 [+0.0032, +0.0153] | +0.0045 [+0.0002, +0.0088] | +0.0095 [+0.0017, +0.0188] | +0.0039 [-0.0013, +0.0113] | +0.0080 [+0.0011, +0.0150] |
| b, T 3 (chosen) | 12 | +0.0116 [+0.0031, +0.0199] | +0.0073 [+0.0013, +0.0132] | +0.0169 [+0.0012, +0.0336] | +0.0132 [+0.0014, +0.0281] | +0.0094 [-0.0005, +0.0190] |
| b, T 10 | 12 | +0.0075 [+0.0019, +0.0130] | +0.0037 [-0.0003, +0.0081] | +0.0124 [+0.0011, +0.0253] | +0.0079 [-0.0006, +0.0197] | +0.0056 [-0.0008, +0.0119] |
| b, T 30 | 12, 16 | +0.0044 [-0.0010, +0.0101] | +0.0020 [-0.0021, +0.0065] | +0.0106 [-0.0003, +0.0240] | +0.0068 [-0.0012, +0.0182] | +0.0022 [-0.0044, +0.0086] |
| c: the maximum | 1, 2 | +0.0003 [-0.0008, +0.0014] | +0.0001 [-0.0006, +0.0009] | +0.0003 [-0.0019, +0.0031] | +0.0000 [-0.0020, +0.0030] | +0.0003 [-0.0010, +0.0016] |
| d: same formula only | 1.5, 2 | +0.0024 [+0.0001, +0.0051] | +0.0020 [+0.0003, +0.0040] | +0.0010 [-0.0085, +0.0100] | +0.0009 [-0.0019, +0.0045] | +0.0028 [+0.0005, +0.0054] |
| e: kernel k 3 | 1.5 | +0.0025 [+0.0005, +0.0050] | +0.0017 [+0.0002, +0.0037] | +0.0044 [-0.0009, +0.0116] | +0.0005 [-0.0014, +0.0030] | +0.0022 [+0.0000, +0.0048] |
| Morgan radius 1 | 1, 1.5, 2 | +0.0006 [-0.0015, +0.0029] | +0.0007 [-0.0012, +0.0028] | -0.0022 [-0.0051, -0.0000] | -0.0016 [-0.0035, -0.0000] | +0.0012 [-0.0014, +0.0039] |
| with the candidate itself (j = i) | 16, 24 | +0.0039 [-0.0009, +0.0088] | +0.0028 [-0.0009, +0.0066] | +0.0035 [-0.0088, +0.0153] | +0.0035 [-0.0024, +0.0113] | +0.0044 [-0.0012, +0.0101] |

The full grid (161 variants, `--grid`) has no variant better by more than the noise: its best, `p=evidence|T=3.0|agg=sum|scope=same|k=1|fp=morgan2|self=False`, reads +0.0118 [+0.0032, +0.0201]. A flatter p (T 3 to 10) beats the sharp one, and p from the evidence beats p from the full score.

**The chosen variant**: b, T 3, w = 12. Why: the best cross-fitted pooled gain under the no-reference condition among the one-at-a-time variants (+0.0116 [+0.0031, +0.0199]; within 0.0002 of the best of the full grid of 161 variants), w 12 chosen on the other folds in each of the five folds, every fold gains at w 8 to 13, and it gains on Enveda natural products both under no reference (+0.017) and board-like (+0.013). The choice was made and recorded before the external check was read.

| molecules | n | no reference | rise / fall | board-like | rise / fall |
|---|---:|---|---|---|---|
| Enveda natural products | 168 | +0.0169 [+0.0023, +0.0342] | 11.3% / 7.1% | +0.0132 [+0.0016, +0.0278] | 4.2% / 3.6% |
| TIMS Bench plant standards | 17 | +0.0686 [-0.0098, +0.1667] | 17.6% / 5.9% | +0.0294 [+0.0000, +0.0882] | 5.9% / 0.0% |
| Public natural products, never seen | 844 | +0.0094 [-0.0005, +0.0186] | 15.5% / 10.5% | +0.0057 [-0.0009, +0.0122] | 8.2% / 5.6% |
| the three, pooled | 1029 | +0.0116 [+0.0034, +0.0202] | 14.9% / 9.9% | +0.0073 [+0.0015, +0.0136] | 7.5% / 5.1% |

Every fold gains under no reference (fold 0: +0.0097, fold 1: +0.0171, fold 2: +0.0062, fold 3: +0.0111, fold 4: +0.0143). Library off, the answer is first for 495 molecules before and 519 after (56 gained, 32 lost); of the 485 answers at places 2 to 100, 192 rise and 97 fall. The risk named before the reading is real: a consensus term favours the centre of a family, and about one molecule in ten falls.

## The external check (read once)

The chosen variant at w = 12, board-like (twins hidden), paired by molecule against the default set:

| CASMI 2022 transfer | n | default set | with the term | difference | rise / fall |
|---|---:|---:|---:|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3798 | +0.0014 [-0.0135, +0.0161] | 31 / 27 |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2469 | -0.0202 [-0.0359, -0.0056] | 24 / 27 |
| the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3082 | -0.0102 [-0.0219, +0.0008] | 55 / 54 |
| whole dataset | 468 | 0.4132 | 0.4064 | -0.0068 [-0.0162, +0.0017] | 59 / 54 |
| CASMI 2017, whole dataset | 164 | 0.7082 | 0.7078 | -0.0004 [-0.0110, +0.0085] | 15 / 10 |

The forecast: the board has moved by 0.26 to 0.57 of the key row's gain, so 0.409 to 0.410 against 0.409, inside the board's noise of 0.03; and the PubChem-only answers, which the key row leaves out, lose. The first count left out CASMI 2022 transfer's molecule without a candidate; the record keeps that count, and the table counts it at 0 in both (the same variant and w; no other variant was read on the external check).

## The diagnosis: the answer's class

The development datasets are natural products with annotated answers. GNPS timsTOF stress (never-seen molecules of folds 0 to 4), read after the external check and choosing nothing, holds PubChem-only answers:

| GNPS timsTOF stress, never seen | n | no reference | board-like |
|---|---:|---|---|
| every answer | 2341 | +0.0014 [-0.0022, +0.0048] | -0.0007 [-0.0024, +0.0010] |
| annotated answers | 1841 | +0.0037 [+0.0006, +0.0066] | +0.0004 [-0.0009, +0.0017] |
| PubChem-only answers | 500 | -0.0072 [-0.0186, +0.0033] | -0.0046 [-0.0112, +0.0015] |

The term gains on annotated answers and loses on PubChem-only ones there too, as on CASMI 2022 transfer. It did not gain on CASMI 2022 transfer's annotated answers, the key row, either.

## Cost

Not a scorer, so nothing ships. Measured here: the fingerprints and the 100 x 100 similarities of 232,376 candidates took 31 s on 5 processes; for the hidden test's about 400 molecules (40,000 candidates) that is about 6 s on 4 cores (estimated from that rate, not measured on Kaggle). It needs RDKit, which the notebook already ships.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py sims
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py development --grid
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py choose --variant "b, T 3" --w 12 --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py external
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py sims --datasets gnps_timstof_stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py page

The runs read: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share` (view `up_to_3_spectra`), the default set's library-off runs and formula-only's library runs; the similarities are cached in this checkout's `build/isomer_rank/consensus/`. The record: [consensus_term.json](consensus_term.json).
