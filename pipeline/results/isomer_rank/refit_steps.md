# Further steps of the refit, after step C: read, none taken (18 November 2026)

Branch `exp-refit-steps` (from `exp-annotated-refit`). Script: [`scripts/refit_steps.py`](scripts/refit_steps.py).
Record: [refit_steps.json](refit_steps.json).

**The result.** No further step of the kind that worked gains. Step C of [annotated_refit.md](annotated_refit.md)
freed λ, b and c, and b and c fell to a third. Four more forms of the two cosines were each fitted the same way and read
out of fold on the 1,029 development molecules. They are the three checkpoints apart (D1), one bend in each cosine
(D2), GLACIER's weight by ion mode (D3) and each cosine's weight scaled by the molecule's best match (D4). None gains
over the step before it: the largest pooled board-like difference is +0.0005 [−0.0023, +0.0036]. The rule, written
before the fits, chooses none. Nothing is proposed. CASMI 2022 transfer, CASMI 2017 and the guard were not read for
these steps.

The extra freedom improves the fit's own likelihood (the mean log-probability of the answer in its set, −1.824 for C,
−1.778 for D3). It does not move the answers' places, out of fold or in sample. So the linear form is not what holds b
and c down. A third of their old weights is what 168 never-seen answers support against the higher λ.

## The steps (each fixed before any fit or reading)

| step | what it adds to the step before | new numbers |
|---|---|---:|
| D1 | the ranker's cosine as its three checkpoints, b67 · sim67 + b50 · sim50 + bf30 · final30, in place of b · their mean | 2 |
| D2 | D1 and one bend in each cosine: br · max(0, cos − the molecule's 10th highest cos), in the shortlist's score too; cg · max(0, g − the median g of the molecule's shortlist) | 2 |
| D3 | D2 and GLACIER's c by the ion modes of the molecule's comparable spectra: cH all [M+H]+ family, cN all negative (the simulation moved by −2 protons), cB both | 2 |
| D4 | C (not D3), with b + bt · top_r and c + ct · top_g: top_r the molecule's highest ranker cosine, top_g its highest GLACIER cosine in the shortlist. Written after D1 to D3 were read (13:40), before D4's fit | 2 |

**The rule** (committed at 13:31 in `1810e66d`, before any fit; D4's at 13:40 in `e4a7b1b5`). Each step is
cross-fitted by fold and read out of fold, paired by molecule against the step before. A step gains when the 95 %
interval of its pooled board-like difference lies above zero and its board-like difference on the timsTOF standards
alone (Enveda natural products and TIMS Bench plant standards, 185 molecules) is not below zero. The rule takes the
furthest step that gains. When none gains, nothing is proposed and nothing outside is read.

## The development reading (out of fold, 1,029 molecules)

Board-like MRR@25 (twins hidden) and with no reference left, paired by molecule, 95 % bootstrap intervals (2,000
resamples, seed 0). Step C as read here: board-like 0.755, no reference 0.646, timsTOF standards 0.885.

| step | against | board-like, pooled | no reference, pooled | board-like, timsTOF standards (185) | no reference, timsTOF standards | pseudo view, pooled (information) |
|---|---|---|---|---|---|---|
| D1 | C | −0.0025 [−0.0060, +0.0007] | −0.0029 [−0.0076, +0.0014] | −0.0013 [−0.0082, +0.0041] | −0.0042 [−0.0138, +0.0027] | +0.0008 [−0.0029, +0.0042] |
| D2 | D1 | +0.0000 [−0.0027, +0.0027] | −0.0018 [−0.0053, +0.0014] | +0.0019 [−0.0025, +0.0082] | +0.0022 [−0.0021, +0.0087] | +0.0041 [+0.0012, +0.0074] |
| D3 | D2 | +0.0005 [−0.0023, +0.0036] | +0.0012 [−0.0022, +0.0049] | +0.0022 [−0.0019, +0.0087] | +0.0020 [−0.0021, +0.0087] | +0.0008 [−0.0018, +0.0035] |
| D3 | C | −0.0020 [−0.0057, +0.0018] | −0.0035 [−0.0082, +0.0013] | +0.0029 [−0.0005, +0.0091] | +0.0000 [−0.0083, +0.0081] | +0.0057 [+0.0016, +0.0103] |
| D4 | C | −0.0013 [−0.0040, +0.0010] | −0.0022 [−0.0052, +0.0006] | −0.0003 [−0.0014, +0.0002] | −0.0012 [−0.0035, +0.0002] | +0.0007 [−0.0013, +0.0025] |

**In sample** (information, read after the rule): each step with its weights fitted on every fold, against C read
the same way, board-like pooled: D1 −0.0036, D2 −0.0008, D3 −0.0003, D4 −0.0009. None of the intervals lies above zero.

**The weights** (fitted on every fold; the range over the five held-out fits in brackets):

| step | λ | ranker | GLACIER | mean log-probability |
|---|---:|---|---|---:|
| C | 0.094 | b 10.58 | c 4.35 | −1.824 |
| D1 | 0.095 | b67 6.66 (5.2 to 8.2), b50 4.68 (1.8 to 7.2), **bf30 0.00** (0 to 0.13) | c 3.62 | −1.793 |
| D2 | 0.095 | b67 5.96, b50 4.14, bf30 0, br +5.35 (3.4 to 8.8) | c 1.00 (0 to 3.5), cg +3.74 (2.4 to 5.3) | −1.784 |
| D3 | 0.096 | b67 6.11, b50 3.98, bf30 0, br +5.36 | **cH 0.00 in every fold**, cN 1.88, cB 4.16, cg +2.85 | −1.778 |
| D4 | 0.093 | b 8.10, bt +4.80 (4.1 to 5.4) | c 7.43, ct −6.63 (−7.3 to −5.8) | −1.813 |

What the fits say, though none of it carries to the places:
- The final30 checkpoint gets no weight once sim67 and sim50 are free.
- The bends are positive. The ranker gets extra slope among the molecule's first ten by its cosine. GLACIER's cosine
  counts mostly above the shortlist's median (c 1.0 below, 4.7 above).
- GLACIER's weight is 0 for molecules with only [M+H]+-family spectra, in all five folds. Only 28 of the 168 fitted
  answers are such molecules, and Enveda natural products has 70 of them. The ion-mode groups of the fit's answers are
  80 negative only, 59 both, 28 positive only and 1 with no comparable spectrum.
- D4 makes GLACIER's weight fall as its best match rises (c 5.7 at the lower quartile of top_g, 3.4 at the upper). The
  ranker's weight barely moves (10.7 to 11.3 over the quartiles of top_r).

## How

- **The fit** is annotated_refit.py's. It maximises the conditional log-likelihood of the answer among the shortlisted
  candidates of its formula and class (L-BFGS-B, L2 1e-4) on the 168 comparison sets of folds 0 to 4 that neither the
  ranker nor GLACIER saw, from the vendor set's capture of exp-combined. Every weight of C is free with the step's own.
  b, c and the checkpoint and ion-mode weights are bounded at 0 and the bend and scale weights are free in sign.
- **The reading** uses the terms of step C's own stage run on the development datasets (annotated_refit.py's
  `dev-exact` capture, copied into this checkout). D1 to D4 move the shortlist a little. A candidate new to it has no
  GLACIER, fragment or analogue term: 8.0, 6.9, 7.0 and 2.3 such candidates per molecule for D1 to D4. Among them is
  one answer, for D2 and D3 only.
- **Reproduction.** The step-C fits here equal the recorded ones to the fourth decimal, every fold and by fold. Step C
  read with its own terms gives every molecule's recorded place (1,029 of 1,029, board-like, no reference and pseudo
  view): +0.0266 [+0.0178, +0.0357] over B, as recorded. annotated_refit.py `dev` run again here gives steps A, B and C as
  recorded (C's first reading +0.0274 [+0.0186, +0.0366]). Step C's external reading, recomputed from
  exp-annotated-refit's stage runs, equals the recorded one on every row: the key row +0.1230 [+0.0757, +0.1706] against
  the default and +0.0514 [+0.0179, +0.0850] against the vendor set; CASMI 2017 +0.0616 [+0.0269, +0.1006].
- Not repeated: exp-spectrum-pooling's normalisations, rank scores and per-spectrum mode terms, and exp-hubness's hub
  corrections. Their variants change how spectra are pooled or how the cosine is corrected. These steps change only the
  form of the weights.

## Step E: step C's weights fitted on a larger population (the manager's follow-up)

**Which molecules C's fit used.** `annotated_refit.Dev` fits on the comparison sets of the rows marked `fitted`. Those
are the development molecules of folds 0 to 4 that the ranker never saw and that GLACIER never saw (not in
MassSpecGym, any split). Each must have its answer shortlisted with at least one other shortlisted candidate of its
formula and class (`comparison_sets`). That gives 168 of the 1,029. GLACIER saw 789 of the 1,029, and they were left
out because its cosine is optimistic on structures it trained on (fit.py's convention). Every development molecule has
a comparison set in 957 cases.

- **E1**: C's weights fitted on all 957 sets, with c held at C's value. The fit without fold k holds c at C's fit
  without fold k, so that no held-out answer reaches c.
- **E2**: as E1, with c free on the molecules GLACIER never saw. GLACIER's term on the molecules it saw gets a
  nuisance weight c_seen, used in the fit only.

**The rule** (committed at 13:50 in `84712a08`, before any fit): write a set only if E1 or E2 beats C pooled
board-like with an interval above zero and does not lose on the timsTOF standards. Of the two, take E1 unless E2 beats
E1 with an interval above zero. If neither qualifies, read nothing outside.

| step | against | board-like, pooled | no reference, pooled | board-like, timsTOF standards | no reference, timsTOF standards | pseudo view, pooled |
|---|---|---|---|---|---|---|
| E1 | C | +0.0036 [−0.0010, +0.0085] | +0.0066 [+0.0009, +0.0128] | +0.0094 [+0.0004, +0.0235] (5 up, 0 down) | +0.0065 [−0.0044, +0.0215] | −0.0047 [−0.0076, −0.0021] |
| E2 | C | +0.0052 [−0.0002, +0.0112] | +0.0075 [+0.0011, +0.0145] | +0.0126 [+0.0027, +0.0278] (7 up, 0 down) | +0.0097 [−0.0021, +0.0255] | −0.0086 [−0.0121, −0.0057] |
| E2 | E1 | +0.0016 [−0.0010, +0.0045] | +0.0009 [−0.0021, +0.0041] | +0.0032 [+0.0001, +0.0090] | +0.0032 [+0.0001, +0.0091] | −0.0040 [−0.0056, −0.0026] |

**Neither qualifies**: both pooled board-like intervals reach below zero. Nothing is proposed, and CASMI and the guard
were not read. A candidate new to the shortlist has no term: 1.9 per molecule for E1 and 3.4 for E2, each with one
answer among them.

**The weights across the five fits without one fold** (the value on every fold, then the range and the standard
deviation):

| weight | C (168 sets) | E1 (957 sets) | E2 (957 sets) |
|---|---|---|---|
| λ | 0.094 (0.072 to 0.116, sd 0.019) | **0.175** (0.173 to 0.180, sd 0.003) | 0.176 (0.174 to 0.180, sd 0.003) |
| b | 10.58 (9.07 to 11.53, sd 0.99) | 10.37 (9.86 to 10.93, sd 0.45) | 9.37 (8.43 to 9.78, sd 0.56) |
| c | 4.35 (2.99 to 6.02, sd 1.13) | held | 3.72 (2.50 to 4.91, sd 0.88); c_seen 8.84 (sd 0.36) |
| f | 3.61 (sd 0.31) | 3.10 (sd 0.17) | 2.92 (sd 0.16) |
| l | 0.16 (sd 0.32) | 0.41 (sd 0.21) | 0.38 (sd 0.20) |
| an | 2.49 (sd 0.39) | 2.60 (sd 0.24) | 2.45 (sd 0.19) |
| npflag | 4.40 (sd 0.07) | 4.41 (sd 0.34) | 4.59 (sd 0.37) |
| npobt | 1.49 (sd 0.14) | 1.65 (sd 0.05) | 1.65 (sd 0.05) |

The larger population steadies the weights: λ's spread falls by a factor of seven and b's by half. It raises λ to
0.175, nearly twice C's value. The pseudo-PubChem-only view loses (−0.005 and −0.009), as C's rise of λ did, so the
PubChem-only risk would grow. GLACIER's weight on the molecules it saw (8.8) is 2.4 times its weight on those it never
saw (3.7), which supports leaving them out of c's fit.

## Not read, and what ships

No step met its rule (D1 to D4, E1, E2), so CASMI 2022 transfer, CASMI 2017 and the GNPS timsTOF stress guard were
not read for any of them. No set was written and no stage option was added. Nothing changes on Kaggle: no seconds added, no file shipped,
no change to the notebook path.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/refit_steps.py dev        # D1 to D3, the rule: build/refit_steps/dev.json
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/refit_steps.py dev4       # D4 against C
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/refit_steps.py insample   # information only
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/refit_steps.py dev-e      # E1 and E2 against C, the weights' spread over the folds
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/refit_steps.py record     # refit_steps.json

Inputs, copied read-only into this checkout's `build/`: exp-annotated-refit's `build/annotated_refit/captures/`,
`library_flags.parquet` and the record `dev_vendor*.{json,parquet}` (in `build/annotated_refit/base_record/`), and the
vendor table `build/isomer_rank/coconut_obtainable.parquet`. Each command takes about 4 minutes on 5 processes.
