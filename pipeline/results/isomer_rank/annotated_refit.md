# The vendor set's weights refitted on the development folds (18 November 2026)

Branch `exp-annotated-refit` (from `ship-obtainable`). Script: [`scripts/annotated_refit.py`](scripts/annotated_refit.py).
Record: [annotated_refit.json](annotated_refit.json) (the development reading, the rule's choice and the guard, committed
before the external check), with the external check added after it.

**The result.** The rule, written before any reading, chose step C for the vendor set (λ, b and c freed with the rest):
out of fold it gains +0.0266 [+0.0178, +0.0357] board-like over step B, and +0.0303 [+0.0202, +0.0400] over the vendor
set as written, on 1,029 development molecules. Read once on CASMI 2022 transfer, the new set
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c` gains **+0.123 [+0.076,
+0.171]** on the key row against the default and **+0.051 [+0.018, +0.085]** against the vendor set. Its PubChem-only
answers stay level with the default (+0.000 [−0.035, +0.033]) and **lose 0.051 [−0.079, −0.027]** against the vendor
set; the whole stratum does not move against the vendor set (−0.004). CASMI 2017 gains +0.062 [+0.027, +0.101] against
the default. The guard (GNPS timsTOF stress) warns: its PubChem-only answers lose 0.044 [−0.070, −0.022] against the
vendor set. The repository's forecast is 0.441 to 0.479 (board now 0.409), with the cautions below. The sibling without
the natural-product share, refitted the same way, reads the same on the key row and loses 0.108 on the PubChem-only
answers against the default. Nothing that ships changes: the default is unchanged, and the new sets run through the
existing stage and Kaggle path with the vendor set's files.

**The question.** The vendor set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` was
written in the last half hour of 17 November. Its f, l and an were fitted before npobt was added, and npflag (log 30)
and npobt (log 3) were set by a base-rate argument and never fitted. Three nested steps refit it with the stage's own
fit, and each step is judged out of fold.

| step | weights fitted (every other weight held) |
|---|---|
| A | f, l, an, with npobt in the prior |
| B | A and npflag, npobt, each bounded to [0, log 100] |
| C | B and λ, b, c (a is a constant inside one formula, so this fit cannot see it: held at 2.0887) |

## How

- **The fit** is the stage's own (`fit.py --fit fragments`, as `combined.py` uses it): the answer's conditional
  log-likelihood among the shortlisted candidates of its formula and class, every molecule weighing the same, L-BFGS-B,
  L2 1e-4. Inside one class of one molecule, npflag and npobt add a constant times a 0/1 column to the log prior (the
  class's share is divided in proportion to exp(npflag) and exp(npobt)), λ multiplies the literature column, b the
  ranker's cosine and c GLACIER's cosine, so each step is one log-linear fit. The fit uses the 168 molecules of folds 0
  to 4 that neither the ranker nor GLACIER saw.
- **The reading** is out of fold: the weights fitted on four folds read the fifth, and the five readings are pooled over
  the 1,029 development molecules (Enveda natural products 168, TIMS Bench plant standards 17, Public natural products
  never seen 844). Board-like MRR@25 (twins hidden) and with no reference left, paired by molecule, 95 % bootstrap
  intervals (2,000 resamples, seed 0). The pseudo-PubChem-only view (each answer re-classed PubChem-only) is shown as
  information only.
- **The inputs** are the captures of branch `exp-combined` (round 2's base `e11`, read only): every shortlisted row's
  raw scorer values, and every candidate's prior, formula fit and cosine. Steps A and B do not move the shortlist
  (npflag and npobt act after it). Step C's λ and b do: the shortlist is drawn again from every candidate. Step C was
  first read with a candidate new to the shortlist given no GLACIER, fragment or analogue term (27 such candidates per
  molecule; 20 answers), then read again with the terms of the step-C set's own stage run on the development datasets
  (1.75 such candidates per molecule, 1 answer; none with the weights fitted on every fold). The second reading is the
  one in the table; the first gave +0.0274 [+0.0186, +0.0366] over B.
- **Checks.** With the set's own weights the harness gives every development molecule's captured place under both
  conditions (1,029 of 1,029, for the vendor set and for its sibling). It reproduces the recorded development reading of
  round 5 (npobt minus no npobt, every other weight as written): the vendor set +0.0188 [+0.0136, +0.0247] board-like,
  +0.0382 with no reference left, −0.0025 in the pseudo view; the sibling +0.0198, +0.0363, +0.0008; equal to
  combined.md on every number. The external reading of the vendor set and of its sibling, recomputed from
  exp-combined's stage runs, equals the recorded one on every row. A second run of the whole development reading gives
  the same fits and readings.
  The step-C set run through the stage on the development datasets places every molecule as the harness does with the
  weights fitted on every fold (1,029 of 1,029, both conditions; `annotated_refit.py stage-check`).

## The rule, written before any fit or reading (committed in `d3c10831`)

Each step is read out of fold and paired by molecule against the step before it (A against the set as written). The
criterion is the pooled board-like difference. A step gains when its 95 % interval lies wholly above zero. The rule
takes the furthest step (C before B before A) that gains over the step before it. When none does, nothing is proposed
and the external check is not read. The chosen step's weights are those fitted on every development fold.

## The development reading (the vendor set)

| reading | board-like, pooled (1,029) | no reference left, pooled | Enveda natural products, board-like (168) | pseudo view (information) |
|---|---|---|---|---|
| the default set | 0.694 | 0.536 | 0.830 | |
| the vendor set as written, vs the default | +0.0309 [+0.0224, +0.0402] | +0.0584 [+0.0463, +0.0702] | | |
| **A** vs the set as written | −0.0033 [−0.0065, −0.0002] | −0.0038 [−0.0077, −0.0001] | −0.003 [−0.009, 0.000] | −0.0027 [−0.0043, −0.0013] |
| **B** vs A | +0.0069 [+0.0016, +0.0123] | +0.0142 [+0.0080, +0.0210] | +0.011 [−0.002, +0.027] | −0.0002 [−0.0030, +0.0026] |
| **C** vs B | **+0.0266 [+0.0178, +0.0357]** | +0.0415 [+0.0307, +0.0529] | +0.012 [−0.003, +0.030] | −0.039 [−0.047, −0.031] |
| C vs the set as written | +0.0303 [+0.0202, +0.0400] | +0.0520 [+0.0397, +0.0654] | +0.020 [+0.002, +0.040] | −0.042 [−0.051, −0.034] |
| C vs the default (level 0.755, no reference 0.646) | +0.0612 [+0.0493, +0.0743] | +0.1104 [+0.0949, +0.1264] | | |

The vendor set's gain over the default on these molecules is partly in sample: npobt was chosen partly on development
answers without a PubMed record (combined.md, round 5).

**The weights** (fitted on every fold; the range over the five held-out fits in brackets):

| step | f | l | an | npflag | npobt | λ | b | c |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| as written | 2.69 | −0.16 | 1.86 | 3.40 (log 30) | 1.10 (log 3) | 0.0143 | 30.40 | 17.77 |
| A | 3.04 (2.29 to 3.89) | −0.31 | 1.34 (0.73 to 1.96) | held | held | held | held | held |
| B | 3.53 | −0.45 | 1.10 | **4.61 (the bound, log 100)** | 2.20 | held | held | held |
| C | 3.61 | 0.16 | 2.49 | 4.40 | 1.49 | 0.094 (0.072 to 0.116) | 10.58 (9.07 to 11.53) | 4.35 (2.99 to 6.02) |

**The rule chooses C**: it gains over B with an interval above zero, so it is the furthest step that does. B also
gains over A; A loses a little against the set as written (refitting f, l and an alone is worse out of fold than the
weights written before npobt). In step B npflag rests on its upper bound: the fit would raise it further.

Step C moves the weights the way the joint fit of 17 November did (branch `exp-joint-fit`): b and c fall by a factor
of 3 to 4, and λ rises by a factor of 6.6 (the joint fit: 19). The prior and the literature counts gain weight against
the spectra. The pseudo-PubChem-only view loses 0.039: on the development folds, too, step C helps annotated answers and
hurts answers that would have no literature.

## The guard (read before the external check, never fitted on)

GNPS timsTOF stress, the molecules the ranker never saw (the ensemble experiment's sample of 150 PubChem-only and 147
annotated answers with candidates, folds 0 to 4). Each set run through the stage on those molecules
(`capture.py`, combined.capture with the set itself), board-like.

| answers | condition | the vendor set vs the default | step C vs the default | step C vs the vendor set |
|---|---|---|---|---|
| PubChem-only (150) | board-like | −0.0021 [−0.0297, +0.0226] | −0.0462 [−0.0791, −0.0187] | **−0.0441 [−0.0704, −0.0222]** (3 up, 19 down) |
| annotated (147) | board-like | +0.0251 [+0.0059, +0.0463] | +0.0074 [−0.0296, +0.0434] | −0.0177 [−0.0569, +0.0197] |
| PubChem-only (150) | no reference left | −0.0164 [−0.0543, +0.0235] | −0.1462 [−0.2002, −0.0957] | −0.1298 [−0.1805, −0.0828] |
| annotated (147) | no reference left | +0.0366 [+0.0130, +0.0628] | +0.0190 [−0.0213, +0.0570] | −0.0176 [−0.0591, +0.0205] |

**The guard warns**: step C loses on the PubChem-only answers beyond its interval, and does not gain on the annotated
answers of this stress set.

## The external check (read once, with the set the rule chose)

The set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c`, written by
`annotated_refit.py write` from the development record (no number typed), run through the ranking stage end to end by
`pipeline_readings.py --treatment-set` (library off, the reading's inputs, the three checkpoints' cosine caches,
GLACIER simulating what no store held), board-like, paired by molecule. The default's places in this branch's tree
equal exp-combined's on every molecule (468 and 164); the vendor set's places are exp-combined's stage run.

| dataset | row | n | default | vendor set | step C | step C vs the default | step C vs the vendor set |
|---|---|---:|---:|---:|---:|---|---|
| CASMI 2022 transfer | **key row**: never seen, no reference spectrum left, annotated answer | 172 | 0.378 | 0.450 | 0.501 | **+0.1230 [+0.0757, +0.1706]** (77 up, 32 down) | **+0.0514 [+0.0179, +0.0850]** (55 up, 30 down) |
| CASMI 2022 transfer | **PubChem-only answers** of the same stratum | 201 | 0.267 | 0.319 | 0.268 | +0.0003 [−0.0348, +0.0330] (64 up, 40 down) | **−0.0513 [−0.0788, −0.0271]** (28 up, 59 down) |
| CASMI 2022 transfer | the whole stratum | 373 | 0.318 | 0.379 | 0.375 | +0.0569 [+0.0277, +0.0868] | −0.0039 [−0.0256, +0.0163] |
| CASMI 2022 transfer | whole dataset | 468 | 0.413 | 0.464 | 0.462 | +0.0488 [+0.0253, +0.0736] | −0.0023 [−0.0196, +0.0154] |
| CASMI 2017 | whole dataset | 164 | 0.708 | 0.723 | 0.770 | +0.0616 [+0.0269, +0.1006] | +0.0464 [+0.0213, +0.0760] |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.399 | 0.468 | 0.592 | +0.1930 [+0.0688, +0.3494] | +0.1240 [+0.0082, +0.2697] |

**The forecast** by the repository's rule (the board has moved by 0.26 to 0.57 of the key row's gain, from 0.409):
+0.032 to +0.070, a board of **0.441 to 0.479**. Two cautions. The key row's gain is larger than any the rule was
measured on. And the vendor set's npobt column was chosen partly from this key row's composition (combined.md, round
5), so the part of the gain the vendor set already holds (+0.072) is not independent; step C's own part over the vendor
set (+0.051) was fitted on the development folds only.

**The trade.** Step C moves the vendor set's PubChem-only gain into the key row: against the vendor set, the key row
gains +0.051 and the PubChem-only answers lose 0.051, and the whole stratum does not move. Against the default, the
PubChem-only answers end where they started. This is the joint fit's trade of 17 November (key row +0.035, PubChem-only
−0.060 against the default) on top of the vendor set. The first set's submission (0.418) showed that a PubChem-only gain
of +0.058 bought nothing visible on the board; whether a PubChem-only loss of the same size costs nothing is not
measured. The guard (GNPS timsTOF stress) points the same way as the PubChem-only row.

## On Kaggle

The set ships exactly what the vendor set ships (`test_the_refit_set_ships_what_the_vendor_set_ships_and_differs_in_its_weights_only`):
the same datasets attached, the same notebook inputs (npobt's table), the same three checkpoints. It runs the same
scorers on a shortlist of the same size, so it should take the vendor set's time (about 7,900 to 8,000 s estimated in
combined.md); the seconds it adds were not measured, and no dry run of `submission.py` with this set was made. Only the
shortlist's members change (drawn by λ 0.094 and b 10.58), and on Kaggle GLACIER simulates every shortlisted structure
anyway. A submission needs only this branch's code (the set file) and `kaggle_upload.py notebook --weights <the set>`.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_refit.py dev --set vendor          # the steps, the rule: build/annotated_refit/dev_vendor.json
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_refit.py write --set vendor
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_refit_capture.py <the set> 6 enveda_natural_products timsbench_plant_standards public_natural_products
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_refit.py dev-exact --set vendor
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_refit_capture.py <set> 6 gnps_timstof_stress                        # for the vendor set and the new set
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_refit.py guard --sets <vendor set> <the set>
    pipeline/results/isomer_rank/scripts/annotated_refit_external.sh <the set>                                                             # pipeline_readings.py --treatment-set
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_refit.py external --set <the set>

`annotated_refit_capture.py` runs `combined.capture` with a written set into `build/annotated_refit/captures/S_<set>/`, with
exp-combined's GLACIER cache added to the stores; `annotated_refit_external.sh` is combined.md's round-5 command for one set.

## The vendor sibling (no natural-product share), read after the vendor set

The same steps on `ranker-mean-of-three-glacier-fragments-substructure-npflag-obtainable` (round 2's base `e10`), the
same rule, read after the vendor set's external check. Development, out of fold, 1,029 molecules:

| reading | board-like, pooled | no reference left, pooled | Enveda natural products, board-like | pseudo view (information) |
|---|---|---|---|---|
| the sibling as written, vs the default | +0.0354 [+0.0274, +0.0441] | +0.0650 [+0.0537, +0.0763] | | |
| **A** vs the set as written | −0.0015 [−0.0039, +0.0009] | −0.0028 [−0.0058, +0.0001] | +0.003 [0.000, +0.009] | −0.0023 [−0.0042, −0.0005] |
| **B** vs A | +0.0062 [+0.0016, +0.0110] | +0.0144 [+0.0082, +0.0209] | +0.005 [−0.006, +0.018] | +0.0001 [−0.0014, +0.0014] |
| **C** vs B (its own shortlist's terms) | **+0.0198 [+0.0117, +0.0284]** | +0.0338 [+0.0236, +0.0449] | +0.008 [+0.001, +0.018] | −0.039 [−0.047, −0.032] |
| C vs the set as written | +0.0245 [+0.0162, +0.0334] | +0.0454 [+0.0346, +0.0576] | | |

The first reading of C (new shortlist entrants without terms) gave +0.0195 [+0.0117, +0.0280] over B, its pseudo view
−0.040. The rule chooses C again. Its weights: f 3.50, l 0.06, an 2.50, npflag 4.53, npobt 1.54, λ 0.082, b 11.09,
c 4.22 (step B's npflag again rests on the bound, 4.61). Written as
`ranker-mean-of-three-glacier-fragments-substructure-npflag-obtainable-refit-c`.

**Its guard** (as the vendor set's, each set run through the stage on the 297 molecules): step C against the sibling as
written, PubChem-only answers **−0.0704 [−0.1059, −0.0401]** board-like (1 up, 22 down), −0.1443 with no reference
left; annotated answers +0.0083 [−0.0225, +0.0401]. The sibling as written against the default: PubChem-only −0.0046,
annotated +0.0063. The guard warns, more than for the vendor set's refit.

**Its external check, read once** (a second set on the external check, read after the vendor set's refit, because the
task asked for the sibling too; the vendor set's reading above is the one that counts for the rule):

| CASMI 2022 transfer row | n | sibling as written | sibling's step C | vs the default | vs the sibling as written | vs the vendor set's step C |
|---|---:|---:|---:|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.451 | 0.501 | +0.1227 [+0.0776, +0.1682] | +0.0504 [+0.0165, +0.0851] | −0.0003 [−0.0175, +0.0153] |
| PubChem-only answers of the same stratum | 201 | 0.257 | 0.159 | **−0.1084 [−0.1456, −0.0747]** | −0.0985 [−0.1301, −0.0702] | **−0.1088 [−0.1415, −0.0801]** |
| the whole stratum | 373 | 0.347 | 0.317 | −0.0018 [−0.0322, +0.0301] | −0.0299 [−0.0539, −0.0050] | −0.0588 [−0.0783, −0.0404] |
| whole dataset | 468 | 0.439 | 0.417 | +0.0034 [−0.0219, +0.0279] | −0.0219 [−0.0413, −0.0019] | −0.0455 [−0.0620, −0.0302] |
| CASMI 2017, whole dataset | 164 | 0.722 | 0.757 | +0.0493 [+0.0167, +0.0855] | +0.0352 [+0.0089, +0.0657] | −0.0124 [−0.0307, +0.0048] |

The two refits read the same on the key row (they differ by −0.0003). Without the natural-product share the refit
loses 0.108 on the PubChem-only answers against the default; with it, nothing. So the vendor set's NP share is what
holds the PubChem-only answers level once λ rises and b and c fall. Forecast by the repository's rule: 0.441 to 0.479,
as for the vendor set's refit; the rule reads the key row only and cannot tell the two apart. **Of the two, the
vendor set's refit is the one to consider**: the same key row, and 0.109 more on the PubChem-only answers.

# Follow-up (the manager's request, 18 November 2026, 12:00): the Kaggle path of the refit, and two development questions

No set was written and CASMI was not read again.

## Which part of step C does the work (development, out of fold)

Step C with λ held at 0.0143 (b and c free), step C with b and c held (λ free), and step C with c held at the vendor
set's 17.767 (λ and b free), every other weight fitted as in C, cross-fitted by fold (`annotated_refit.py parts` and
`parts2`). They move the shortlist, so each is read as step C's first reading was (the vendor set's captured terms; a
candidate new to the shortlist has none) and set beside C read the same way. C read with its own stage run's terms
differs from that by at most 0.0009 on any row (on the timsTOF standards by 0.0000 board-like).

| variant | molecules | board-like vs B | board-like vs C | no reference vs B | no reference vs C | pseudo vs B | pseudo vs C |
|---|---|---|---|---|---|---|---|
| C (λ 0.094, b 10.58, c 4.35) | pooled (1,029) | +0.0274 [+0.0186, +0.0366] | 0 | +0.0418 [+0.0311, +0.0530] | 0 | -0.0390 [-0.0472, -0.0310] | 0 |
| C (λ 0.094, b 10.58, c 4.35) | timsTOF standards (185) | +0.0108 [-0.0037, +0.0279] | 0 | +0.0234 [+0.0062, +0.0438] | 0 | -0.0376 [-0.0570, -0.0206] | 0 |
| C (λ 0.094, b 10.58, c 4.35) | Public NP never seen (844) | +0.0310 [+0.0202, +0.0423] | 0 | +0.0458 [+0.0332, +0.0587] | 0 | -0.0393 [-0.0486, -0.0304] | 0 |
| λ held at 0.0143 (b 10.62, c 4.41) | pooled (1,029) | +0.0165 [+0.0083, +0.0250] | -0.0109 [-0.0171, -0.0047] | +0.0213 [+0.0112, +0.0320] | -0.0205 [-0.0279, -0.0130] | -0.0307 [-0.0385, -0.0227] | +0.0083 [+0.0056, +0.0115] |
| λ held at 0.0143 (b 10.62, c 4.41) | timsTOF standards (185) | +0.0083 [-0.0083, +0.0245] | -0.0025 [-0.0104, +0.0056] | +0.0086 [-0.0100, +0.0268] | -0.0148 [-0.0276, -0.0026] | -0.0293 [-0.0457, -0.0147] | +0.0083 [+0.0020, +0.0179] |
| λ held at 0.0143 (b 10.62, c 4.41) | Public NP never seen (844) | +0.0183 [+0.0085, +0.0279] | -0.0128 [-0.0207, -0.0054] | +0.0241 [+0.0121, +0.0363] | -0.0217 [-0.0309, -0.0129] | -0.0310 [-0.0402, -0.0220] | +0.0083 [+0.0054, +0.0117] |
| b and c held at 30.40, 17.77 (λ 0.111) | pooled (1,029) | +0.0094 [+0.0049, +0.0142] | -0.0179 [-0.0258, -0.0100] | +0.0165 [+0.0108, +0.0224] | -0.0253 [-0.0354, -0.0158] | -0.0085 [-0.0116, -0.0059] | +0.0304 [+0.0230, +0.0384] |
| b and c held at 30.40, 17.77 (λ 0.111) | timsTOF standards (185) | +0.0062 [-0.0041, +0.0173] | -0.0046 [-0.0191, +0.0082] | +0.0153 [+0.0029, +0.0296] | -0.0081 [-0.0229, +0.0061] | -0.0092 [-0.0170, -0.0035] | +0.0284 [+0.0126, +0.0462] |
| b and c held at 30.40, 17.77 (λ 0.111) | Public NP never seen (844) | +0.0102 [+0.0050, +0.0157] | -0.0209 [-0.0309, -0.0114] | +0.0168 [+0.0105, +0.0236] | -0.0291 [-0.0413, -0.0170] | -0.0084 [-0.0116, -0.0054] | +0.0309 [+0.0222, +0.0395] |
| c held at 17.767 (λ 0.099, b 10.34) | pooled (1,029) | +0.0190 [+0.0111, +0.0267] | -0.0084 [-0.0163, -0.0010] | +0.0296 [+0.0203, +0.0385] | -0.0122 [-0.0213, -0.0034] | -0.0257 [-0.0333, -0.0188] | +0.0133 [+0.0070, +0.0199] |
| c held at 17.767 (λ 0.099, b 10.34) | timsTOF standards (185) | +0.0001 [-0.0136, +0.0128] | -0.0107 [-0.0241, +0.0017] | +0.0120 [-0.0041, +0.0301] | -0.0114 [-0.0250, +0.0009] | -0.0192 [-0.0321, -0.0062] | +0.0184 [+0.0050, +0.0353] |
| c held at 17.767 (λ 0.099, b 10.34) | Public NP never seen (844) | +0.0231 [+0.0149, +0.0327] | -0.0079 [-0.0170, +0.0012] | +0.0335 [+0.0235, +0.0445] | -0.0123 [-0.0229, -0.0018] | -0.0271 [-0.0358, -0.0188] | +0.0122 [+0.0053, +0.0190] |

- **Both parts gain, and they add**: λ held gains +0.017 pooled, b and c held +0.009, both +0.027. Lowering b and c
  does more of the gain and most of the pseudo view's loss (−0.031 of −0.039).
- **On the timsTOF standards alone no variant's gain over B is beyond its interval on the board-like reading** (C
  +0.011 [−0.004, +0.028]); with no reference left, C gains +0.023 [+0.006, +0.044]. The gain of C is mostly Public
  natural products'.
- **Holding c at 17.767** keeps +0.019 pooled (+0.023 on Public NP) but **nothing on the timsTOF standards** (+0.000
  [−0.014, +0.013]); it loses less on the pseudo view (−0.026). Against C it reads −0.008 pooled and −0.011 [−0.024,
  +0.002] on the timsTOF standards.

**The value of c the timsTOF standards prefer** (in sample: every other weight at C's every-fold fit, which saw these
molecules; read on C's own stage run, where c does not move the shortlist). Every one of the 185 timsTOF development
molecules has GLACIER's term (a comparable spectrum, the shortlist simulated); 177 have a comparison set (the answer
shortlisted with another candidate of its formula and class), and only 13 of those were never seen by GLACIER or the
ranker (the fit's population).

| c | MRR@25 board-like | MRR@25 no reference | mean log-likelihood, 177 sets | the same, 13 sets never seen by GLACIER or the ranker |
|---:|---:|---:|---:|---:|
| 2.00 | 0.8921 | 0.7727 | -0.5448 | -1.1496 |
| 3.00 | 0.8917 | 0.7732 | -0.5356 | -1.1456 |
| 4.00 | 0.8917 | 0.7743 | -0.5290 | -1.1435 |
| 4.35 | 0.8916 | 0.7743 | -0.5273 | -1.1432 |
| 5.00 | 0.8915 | 0.7741 | -0.5246 | -1.1430 |
| 6.00 | 0.8914 | 0.7743 | -0.5220 | -1.1436 |
| 8.00 | 0.8910 | 0.7739 | -0.5211 | -1.1479 |
| 10.00 | 0.8863 | 0.7692 | -0.5245 | -1.1555 |
| 12.00 | 0.8807 | 0.7636 | -0.5312 | -1.1661 |
| 14.00 | 0.8806 | 0.7630 | -0.5406 | -1.1794 |
| 17.77 | 0.8789 | 0.7587 | -0.5639 | -1.2109 |
| 20.00 | 0.8762 | 0.7532 | -0.5806 | -1.2335 |

MRR@25 is flat from c 2 to 8 (0.892 to 0.891) and falls to 0.879 at 17.767; the likelihood peaks near c 8 over the
177 sets (most of which GLACIER saw in training, which favours a larger c) and near c 5 over the 13 never seen. So the
timsTOF standards do not prefer the vendor set's c of 17.77 once λ and b are at C's values; they cannot tell c from 2 to
8 apart, and 13 molecules are too few to fix it.

## The guard again: C with c held, and a larger sample of PubChem-only answers

**C with c held** (the c-held fit above, every development fold: λ 0.099, b 10.34, c 17.767, f 3.14, l −0.13, an 2.48,
npflag 4.61, npobt 1.64), installed in memory only (no set written) and run through the stage on the first guard sample
(`scripts/annotated_refit_cheld_capture.py`), board-like, against the vendor set:

| answers (first sample) | n | C vs the vendor set | C with c held vs the vendor set |
|---|---:|---|---|
| annotated | 147 | −0.0177 [−0.0569, +0.0197] (15 up, 23 down) | −0.0158 [−0.0542, +0.0205] (16 up, 16 down) |
| PubChem-only | 150 | −0.0441 [−0.0704, −0.0222] (3 up, 19 down) | −0.0153 [−0.0295, −0.0039] (5 up, 10 down) |
| annotated, no reference left | 147 | −0.0176 [−0.0591, +0.0205] | −0.0117 [−0.0505, +0.0250] |
| PubChem-only, no reference left | 150 | −0.1298 [−0.1805, −0.0828] | −0.0470 [−0.0860, −0.0111] |

Neither gains on the annotated answers of this stress set; holding c removes two thirds of C's PubChem-only loss here.

**A larger sample of PubChem-only answers.** All the never-seen answers of folds 0 to 4 are 500 PubChem-only and 1,841
annotated. Reading them all needs the two further checkpoints' cosines of every candidate, which no cache holds: by the
first sample's caches (about 520 s per checkpoint for 300 molecules), about an hour per checkpoint for all of them, more
than the 40 minutes allowed. So a second sample was read: 150 more PubChem-only answers (seed 1, outside the first
sample; `scripts/annotated_refit_guard2.py`: the subset, the three checkpoints' cosine caches built here, each set run
through the stage end to end). No more annotated answers were added. Board-like unless named:

| PubChem-only answers | n | the vendor set vs the default | C vs the default | C vs the vendor set |
|---|---:|---|---|---|
| second sample | 150 | −0.0297 [−0.0531, −0.0116] | −0.0299 [−0.0614, −0.0023] | −0.0002 [−0.0182, +0.0182] (9 up, 11 down) |
| second sample, no reference left | 150 | −0.0357 [−0.0713, −0.0025] | −0.0717 [−0.1184, −0.0255] | −0.0360 [−0.0693, −0.0040] |
| both samples | 300 | −0.0159 [−0.0331, +0.0001] | −0.0380 [−0.0601, −0.0167] | **−0.0221 [−0.0383, −0.0074]** (12 up, 30 down) |
| both samples, no reference left | 300 | −0.0261 [−0.0516, −0.0009] | −0.1090 [−0.1432, −0.0744] | −0.0829 [−0.1116, −0.0530] |

On the second sample C does not lose against the vendor set board-like; over the 300 answers it loses 0.022, half the
first sample's 0.044. The vendor set itself loses 0.030 against the default on the second sample.

## The dry run, as the notebook would run it from code.zip (local; nothing uploaded)

`kaggle_upload.py prepare --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c`
builds the three local folders without uploading: `build/kaggle/code/` (code.zip of commit `1c91ceda`, which holds the
set's file), `build/kaggle/ranker/` (sim67.pt, sim50.pt, final30.pt, glacier_msg.ckpt, the RDKit wheels) and
`build/kaggle/obtainable/` (the table, SHA-256 2b647d45…, the same as `ship-obtainable`'s). The dry run
(`scripts/dry_run_notebook.py <set> --input-dir <a directory in the session's scratch space> --cpus 0,1,2,3`: the
notebook's own source with its WEIGHTS line, code.zip extracted by its main, 4 pinned CPUs, no GLACIER store or cache,
npobt's table outside every `build/`) ran from 11:59 to 12:55
([dry_run_notebook_ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c.json](dry_run_notebook_ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c.json)):
**3,376 s** wall, exit 0; the three checkpoints' cosines 1,570 s, NP-likeness 456 s, GLACIER 1,262 s simulating all
37,773 shortlisted structures (none from a store), fragments and analogues 67 s. `submission.csv`: 400 molecules, none
with the fallback guess; it passes the submission's own check with every guess parsed in RDKit (SHA-256 f0560658…). The
stage recorded npflag 4.4002 and npobt 1.4897 and 1,393 annotated candidates in the table, read from the stand-in
directory. The vendor set's dry run took 2,449 s for the same scorers (cosines 983 s, GLACIER 960 s for 39,213
structures) on a less loaded box: the same work, so on Kaggle the refit should take what the vendor set takes (about
7,900 to 8,000 s, estimated from the round-1 set's 7,910 s there; not measured).

## What a submission of the refit set needs on Kaggle (commands written down, not run)

The set ships what the vendor set ships ([refit_ship_check.json](refit_ship_check.json), `scripts/refit_ship_check.py`):
the datasets attached (index, reference, code, ranker, analogue, obtainable), the kernel metadata, the further
checkpoints (sim50.pt, final30.pt), the notebook's inputs and the keyword arguments the notebook's main hands to
`submission.run` are equal, but for the set's name (`weights`); the notebook's source differs in its WEIGHTS line only.
Under `--variant refit-c` the notebook attaches `USER/mass-spec-pipeline-code-refit-c` and `USER/mass-spec-ranker-refit-c`
and keeps the shared `USER/mass-spec-coconut-obtainable`; the table built here has the SHA-256 of the one
`ship-obtainable` built (2b647d45…), so version 1 of that dataset serves as it is and is not uploaded again. Each step
needs the Kaggle CLI logged in; the last is the user's call.

    cd /home/dean/mass-spec-exp-annotated-refit     # a clean commit of this branch; code.zip records it
    # 1. creates USER/mass-spec-pipeline-code-refit-c (this commit's code.zip, which holds the refit set's file)
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant refit-c
    # 2. creates USER/mass-spec-ranker-refit-c: sim67.pt, sim50.pt, final30.pt, glacier_msg.ckpt, the RDKit wheels (1.4 GB)
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py ranker --variant refit-c --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c
    # 3. creates the notebook USER/mass-spec-pipeline-submit-refit-c (version 1), runs it on the public test file, downloads its output
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --variant refit-c --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c --wait-minutes 240
    # 4. the submission, after its output is checked (build/kaggle/notebook/output/)
    kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k USER/mass-spec-pipeline-submit-refit-c -v 1 -f submission.csv -m "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c, code <commit>"

`kaggle_upload.py obtainable` is not in the list: the shared dataset exists and holds the same table.

