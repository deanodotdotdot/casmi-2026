# Fine-tuning GLACIER's intensity stage on measured spectra (21 November 2026)

Branch `exp-glacier-finetune`, not merged. The pipeline's output does not change. Closed on the user's decision of
21 November 2026: no gain in the ranking.

Scripts: [`scripts/`](scripts/). Records: [`records/`](records/) (the training table's and the check's counts, each
run's settings and log, every reading). A literature search on glycosides, made the same day by a researcher subagent:
[`glycoside_literature_search.md`](glycoside_literature_search.md).

**The result.** GLACIER's intensity stage (the part that sets the height of each fragment's peak) can be trained on
this box's CPU with the vendored code, and training it on our measured spectra makes its simulations closer to
measured timsTOF spectra of molecules it never saw: the cosine of the answer's simulation with the query rises from
0.461 to 0.510 on 243 unseen timsTOF molecules, and from 0.371 to 0.425 for the answers with only C, H and O. **The
ranking does not improve.** With the new value in place of the old one in the saved score, MRR@25 moves by −0.012 to
+0.006 on every set read, all inside the noise, and the answer beats a candidate of its formula as often as before.
The rivals' simulations get closer to the query by as much as the answer's. A loss that asks the closest rival of the
same formula to score lower did not change this. Nothing was submitted.

## Why it was tried

The failure study (the study dataset "Answers at places 2 to 25" and the chemistry study on it) found that molecules
with only C, H and O hold about 80 % of the lost score, and that GLACIER's simulation of such an answer matches the query worse than for molecules with nitrogen. Two probes
on 21 November ([`scripts/probes/`](scripts/probes/)):

- **Gradients reach the intensity stage through the vendored code** (`glacier_grad_probe.py`): about 5 million of the
  13.5 million weights, 0.5 s for a step of 16 spectra on 8 threads.
- **GLACIER cannot place water-loss peaks** (`glacier_coverage.py`, `loss_coverage.py`,
  [`records/loss_coverage.txt`](records/loss_coverage.txt); 832 [M+H]+ spectra of never-seen development answers).
  The mean share of measured fragment intensity at a mass GLACIER proposes at all is 0.66 for C, H, O-only molecules
  and 0.86 with nitrogen. Adding each proposed fragment less one or two waters raises it to 0.81 and 0.94; a control
  with meaningless shifts adds nothing. Other losses (CO, CO2, CH2O and others) add about 0.07 more together, and each
  alone reads about +0.1, because the same missing peaks can be reached from different fragments.

## What was built

| script | what |
|---|---|
| [`table.py`](scripts/table.py) | the training table: 1,428,705 spectra of 231,683 molecules of the cleaned table (an adduct GLACIER has a slot for, a collision energy, a molecule GLACIER can read), each spectrum's peaks as GLACIER's term compares them. Left out: the 5,806 keys the ranker's training left out and their 683 aliases, which hold every never-seen molecule of the evaluation datasets ([`records/table.json`](records/table.json)) |
| [`model.py`](scripts/model.py) | `TrainableGLACIER`, a subclass of the vendored model (which stays byte for byte): gradients through the intensity stage; optional extra positions per fragment for the ion less a neutral loss (water by default: 26 more outputs per fragment); optionally an encoder of its own for the intensity stage. Without the options it returns the vendored model's output exactly (`parity`: largest difference 0). The fragment stage is never trained: its choice of fragments passes no gradient |
| [`train.py`](scripts/train.py) | the training loop. The loss is one minus a smooth form of the term's cosine. A spectrum measured at several energies is compared with the sum of the simulations at those energies. Draws: C, H, O-only molecules 4 times as often, the timsTOF library (`enveda-180`) at a set share |
| [`rivals.py`](scripts/rivals.py) | 594,121 structures in 27,624 formulas for the rival loss: the training molecules and the annotated structures without a library spectrum, without any never-seen answer of an evaluation dataset ([`records/rivals.json`](records/rivals.json)) |
| [`evaluate.py`](scripts/evaluate.py) | the check: a checkpoint's simulations of the saved candidate lists of the default pipeline (the capture of the study dataset "Answers at places 2 to 25", the set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`, library off), compared with the query by the stage's own function. With the public checkpoint it gives the saved values (MRR@25 0.7552 saved, 0.7550 recomputed on 436 molecules) |
| [`diagnose.py`](scripts/diagnose.py) | the term's exact cosine on training-table spectra, at each spectrum's own energy and instrument and at the stage's QTOF 35 eV |

## The runs

All on [M+H]+ spectra of molecules of at most 70 heavy atoms, from the release checkpoint, 8 to 10 torch threads.

| run | what | steps | time |
|---|---|---:|---:|
| A (`a_intensity`) | the intensity stage alone (5,164,570 weights), 16 spectra a step, learning rate 1e-4 | 4,000 | 112 min |
| B (`b_water`) | A with the water positions (H2O, 2 H2O) | 4,000 | 113 min |
| C (`c_rivals`) | B's final checkpoint, continued with one rival per spectrum (of the 3 structures of its formula most like it), margin 0.2, 8 spectra a step, learning rate 5e-5, the timsTOF library at 0.2 of the draws | 3,000 | 59 min |

The smooth training loss fell from about 0.42 to 0.30 in runs A and B (C, H, O-only spectra: 0.60 to 0.53). Run C's
rival loss stayed flat (0.060, 0.057, 0.058, 0.061 over the run).

## The readings

Each reading sets the checkpoint's value in place of the saved one in the saved score, every other term and weight
held (score + 17.767 × (new − old)). "Quick" readings take the answer and its 15 strongest rivals by the saved score,
so MRR@25 is the answer's place among those 16. Intervals are bootstrap intervals of the paired difference.

**243 molecules of GNPS timsTOF stress that neither the ranker nor the release GLACIER has seen** (not in
MassSpecGym; a seeded sample of 300, those with the answer among the candidates; quick; 35 eV, these spectra carry no
energy):

| | release | A, step 4,000 | B, step 4,000 | C, step 3,000 |
|---|---:|---:|---:|---:|
| the answer's cosine with the query | 0.461 | 0.496 | 0.510 | 0.508 |
| the same, C, H, O-only answers (109) | 0.371 | 0.397 | 0.425 | 0.420 |
| the answer above a candidate of its formula | 0.784 | 0.780 | 0.781 | 0.781 |
| MRR@25 | 0.679 | 0.668 | 0.674 | 0.677 |
| paired difference | | −0.012 [−0.032, +0.007] | −0.005 [−0.024, +0.013] | −0.002 [−0.019, +0.015] |

**Enveda natural products, 169 molecules, quick, each query spectrum against the simulation at its own energies.**
The release GLACIER saw 92 % of these molecules in MassSpecGym; the fine-tunes did not train on them.

| | release at 35 eV (saved) | release | A, step 4,000 | B, step 4,000 | C, step 3,000 |
|---|---:|---:|---:|---:|---:|
| the answer's cosine with the query | 0.521 | 0.524 | 0.549 | 0.552 | 0.552 |
| the answer above a candidate of its formula | 0.734 | 0.745 | 0.747 | 0.749 | 0.756 |
| MRR@25 | 0.852 | 0.865 | 0.857 | 0.859 | 0.857 |
| paired difference from the saved score | | +0.012 [−0.005, +0.032] | +0.005 [−0.015, +0.025] | +0.006 [−0.015, +0.026] | +0.005 [−0.015, +0.025] |

**436 never-seen molecules of the three development datasets** (Enveda natural products 169, TIMS Bench plant
standards 17, Public natural products 250; quick; 35 eV): MRR@25 0.755 for the release checkpoint, and 0.754
(−0.001 [−0.014, +0.011]), 0.758 (+0.002 [−0.009, +0.014]) and 0.753 (−0.002 [−0.014, +0.011]) for runs A, B and C at
their last step. The readings at every 1,000 steps are level too ([`records/runs/`](records/runs/)).

**199 development molecules that MassSpecGym does not hold** (all 100 candidates; 35 eV; step 1,000 only): MRR@25
0.550 for the release checkpoint, 0.524 for run A (−0.026 [−0.046, −0.007]) and 0.528 for run B
(−0.021 [−0.043, −0.003]). 184 of the 199 are molecules of Public natural products, measured mostly on an Orbitrap
and simulated here as QTOF at 35 eV, as the stage does.

The external check (CASMI 2022 transfer, CASMI 2017) was not read: there was no finished change to read on it.

## What else the work showed

- **The release GLACIER's development readings are flattered by memory.** MassSpecGym, which it trained on, holds
  92 % of the molecules of Enveda natural products, 86 % of TIMS Bench plant standards and about 65 % of Public
  natural products. On the 199 development molecules it has not seen, the answer's cosine is 0.21, against 0.43 on
  the 436.
- **The water positions help the simulation**, though not the ranking: on the unseen timsTOF molecules with only C, H
  and O the gain in the answer's cosine is +0.054 with them and +0.027 without.
- **On training-table spectra** (run A, step 1,000; 150 spectra a group; `diagnose.py`), the term's exact cosine at the
  spectrum's own energy and instrument rose from 0.641 to 0.720 for the timsTOF library (none of the 150 spectra and 8
  of their molecules had been drawn by then), from 0.498 to 0.543 for C, H, O-only molecules of the other libraries
  (22 of the spectra and 81 of the molecules had been drawn) and from 0.657 to 0.715 for the other molecules of those
  libraries. Simulated as QTOF at 35 eV the three read 0.594 to 0.656, 0.454 to 0.455 and 0.601 to 0.639.
- **Simulating at the query's own energy** moves the release checkpoint by +0.012 [−0.005, +0.032] on Enveda natural
  products: no clear gain, as the earlier experiment with the query's energy found (branch `exp-glacier-energy`).
- **Glycoside spectra we hold** (`probes/glycoside_data.py`, `glycoside_data2.py`): 6,762 molecules with a sugar ring
  among 274,785 (155,826 spectra); 815 are left out of training; of the 5,947 others, 2,908 have Orbitrap spectra,
  3,451 QTOF and 594 timsTOF (561 of them in the library of synthetic compounds). 3,518 are in the training table
  (71,176 spectra). Of the 250 Enveda natural-product example molecules 43 are glycosides, and only 27 of those have
  an [M+H]+ spectrum. The ranker's 831,511 simulated training structures hold 71,688 glycosides.

## Limits of these readings

- The check replaces one term in a saved score. It is the stage's order among the saved first 100 candidates (16 in
  the quick readings), not a run of the stage. The saved lists are those of the default of 18 November 2026.
- The quick readings are small: an interval of ±0.02 in MRR@25 is typical.
- Each run was made once, with one set of settings. The learning rate, the batch size and the draws were not tuned.
- The rival loss had few hard cases: in a trial of three batches only about one rival in six lay within 0.1 of the
  molecule's own cosine, because our structure lists rarely hold a close isomer of a library molecule.

## What was not tried

- **New training spectra for the ranker.** The fine-tuned simulator is closer to measured timsTOF spectra, and the
  ranker's fine-tune on GLACIER's simulations moved the public board from 0.264 to 0.348. Simulating the ranker's
  training structures again with the fine-tuned checkpoint (with water losses, at the timsTOF library's energies) and
  training the ranker on them is the one use of this work that depends on closeness and not on separation. It needs
  about 4 hours of simulation on this box and a ranker training run.
- Training the encoder for the intensity stage (`--own-encoder`; the code path runs, no run was made).
- Other adducts than [M+H]+ (the table holds them), and the fragment stage, which needs GLACIER's own training code
  and a GPU.
- Rivals from the isomer index (all PubChem structures of the formula) in place of our structure lists.

## To run it again

```
.venv/bin/python -I pipeline/results/glacier_finetune/scripts/table.py            # build/glacier_finetune/table/, 1 min
.venv/bin/python -I pipeline/results/glacier_finetune/scripts/rivals.py           # .../table/rivals.parquet, 2 min
.venv/bin/python -I pipeline/results/glacier_finetune/scripts/evaluate.py build   # .../evalset/
.venv/bin/python -I pipeline/results/glacier_finetune/scripts/model.py            # parity with the vendored model
.venv/bin/python -I pipeline/results/glacier_finetune/scripts/train.py --name b_water --losses H2O 2H2O --steps 4000 --threads 8 --workers 2
.venv/bin/python -I pipeline/results/glacier_finetune/scripts/evaluate.py read build/glacier_finetune/runs/b_water/step_4000.pt \
    --name b_water_4000 --quick --datasets gnps_timstof_stress --unseen-by-release --sample 300
```

The checkpoints (54 MB each), the training table and the check's tables were in this worktree's `build/glacier_finetune/`,
not tracked, and were deleted on 21 November 2026 on the user's decision (1.3 GB); the commands above make them again
(a run takes about 2 hours). `evaluate.py`
reads the capture in the worktree `mass-spec-dataset-answer-places-2-to-25` (`CAPTURE`). The scripts in
`scripts/probes/` are the session's read-only probes as they were run; they name absolute paths of this box.
