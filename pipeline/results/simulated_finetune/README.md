# The ranker trained with simulated spectra (12 November 2026)

**In short.** The contrastive ranker was retrained with GLACIER's simulated [M+H]+ spectra of 815,245 annotated structures
that have no measured spectrum, mixed into half of each epoch. On CASMI 2022 transfer it reads +0.035 [+0.015, +0.056]
over a control trained twice as long on real spectra alone, and +0.041 [+0.017, +0.067] on the 374 molecules no ranker
saw with no reference spectrum left, the reading the board followed on 12 November 2026. **Submitted as notebook version
7, it scored 0.347 on the public board, against 0.264 for the same pipeline with the old ranker** (predicted 0.292,
range 0.274 to 0.311). A second run with twice the simulated exposure scored 0.348: level, as the evaluation datasets
forecast. The shipped tier-1 weights name that second checkpoint, `sim67.pt`, the one the Kaggle datasets hold.

## The question

The archived ranker (`final30`) reads 0.2 to 0.35 higher on molecules whose measured spectra it trained on
([pipeline_readings.md](../evaluation/pipeline_readings.md)). A test molecule without a public spectrum has none. Does a
simulated spectrum of such a structure, seen in training, make the ranker better?

## What was built

| step | what | where |
|---|---|---|
| the simulator | GLACIER, copied from the archive; 200 of 200 sampled simulations bit-identical to the archive's store on this box | [`pipeline/glacier/`](../../glacier/README.md), [results/glacier](../glacier/) |
| the structures | 831,511 annotated structures (the ranking stage's flags) without a library spectrum, 157 to 1,159 Da | [results/glacier/structures.json](../glacier/structures.json) |
| the simulations | [M+H]+ at 20, 35 and 60 eV, QTOF; 831,357 per energy (154 hold an element GLACIER does not know); 7 hours on the box | `build/glacier/simulations/` |
| the training table | per structure the three energies and their sum, cleaned with `clean/peaks.py` as every spectrum is, cut to the 100 peaks the model reads; 15,855 structures with a net charge left out; 815,502 structures, 3,262,008 spectra | [`scripts/training_table.py`](scripts/training_table.py), [training_table.json](training_table.json) |
| the trainer | the archive's trainer (commit `2879d1e`, the last that ran on Modal) with an optional second source of training molecules: simulated molecules are training-only, never a library molecule, a benchmark key or alias; **batches hold one kind only** (in a mixed batch the simulated structures would be negatives of every measured spectrum and never its answer); a simulated positive's hard negatives come from its window's non-library molecules | [trainer_change.patch](trainer_change.patch) (on a copy at `2879d1e`; the archive is not edited) |
| the cost guard | each run with a hard time limit, a refusal to launch over the limit, and a watchdog that stops every app at 18.50 dollars | [`scripts/modal_guard.py`](scripts/modal_guard.py) |
| the comparison | each checkpoint's tier 1 (library off, twins hidden, board-like) and the ranker's cosine alone on the evaluation datasets, paired by molecule | [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py), [comparison.md](comparison.md) |

The control path of the changed trainer was checked against the unchanged one: a three-epoch run gives the same
losses, schedule and validation numbers to every digit. An independent review ran the treatment's data stage at full
size (3.5 minutes, 12 GB) and found no leak; it found two asymmetries between the runs, fixed before launch: the frozen
warm-up is two epochs in the control (the same 976 steps as one treatment epoch), and early stopping is off in both.

## The runs (Modal, one A100 each)

| run | what it trains on | epochs | steps | hours | billed |
|---|---|---:|---:|---:|---:|
| `real60` (control) | real spectra only, twice as long as `final30` | 60 | 29,280 | 1.66 | $4.61 |
| `sim50` | real spectra plus simulated, half of each epoch's molecules (124,760 of 815,245 each epoch) | 30 | 29,280 | 1.50 | $4.13 |
| `sim67` | the same, two thirds of each epoch's molecules (249,520 each epoch) | 30 | 43,920 | 2.37 | $6.49 |

Records: [real60.json](real60.json), [sim50.json](sim50.json), [sim67.json](sim67.json). On the trainer's own
validation molecules (3,000 library molecules, none simulated) the last epochs read 0.711 (real60), 0.717 (sim50) and
0.720 (sim67) on the non-screening-library group; that set cannot show a gain from simulated structures. The final checkpoints are read (`last.pt`), as decided
before the runs; the best-by-validation ones are read beside them in [comparison.md](comparison.md).

## The readings

**CASMI 2022 transfer, board-like tier 1** (the final30 weights for every checkpoint; [comparison.md](comparison.md)):
final30 0.302, real60 0.292, sim50 0.327; sim50 − real60 +0.035 [+0.015, +0.056]. More steps on real spectra alone did
not help (real60 − final30 −0.009 [−0.023, +0.005]).

- **The gain is general, not coverage.** Answers with a simulated spectrum in training (191): +0.050 [+0.009, +0.091];
  answers without one (277): +0.024 [+0.005, +0.046].
- **PubChem-only answers** (218): 0.176 → 0.208. **Negative-mode molecules** (182), a control group since every
  simulated spectrum is [M+H]+: +0.033 [−0.004, +0.070], no loss.
- **The ranker's cosine alone**: sim50 − real60 +0.025 [−0.004, +0.056].

**The configuration submitted** (main at `c7fecec`, the cut by share, tier 1 with sim50 and its refitted weights)
against the submitted pipeline's committed reading ([board_prediction_sim50.json](board_prediction_sim50.json); tier 0
identical for every molecule):

| evaluation dataset | submitted pipeline | with sim50 | paired difference |
|---|---:|---:|---|
| CASMI 2022 transfer (468) | 0.314 | 0.348 | +0.034 [+0.012, +0.056] |
| … never seen, no reference spectrum left (374) | 0.200 | 0.241 | +0.041 [+0.017, +0.067] |
| CASMI 2017 (164) | 0.645 | 0.674 | +0.028 [−0.001, +0.059] |
| Enveda natural products (171) | 0.796 | 0.814 | +0.018 [−0.006, +0.044] |
| TIMS Bench plant standards (17) | 0.824 | 0.863 | +0.039 [+0.000, +0.118] |
| Public natural products (3,332) | 0.677 | 0.670 | −0.007 [−0.015, +0.001] |
| … never seen by the ranker (867) | | | +0.010 [−0.004, +0.025] |
| GNPS timsTOF stress (8,033) | 0.645 | 0.648 | +0.003 [+0.001, +0.005] |
| … never seen by the ranker (2,347) | | | +0.009 [+0.004, +0.014] |
| … never seen, no reference spectrum left (1,160) | | | +0.001 [−0.004, +0.005] |

On the two large sets most molecules are ones every ranker here trained on (the same cleaned table), where final30 is
already close to its ceiling; the gain is on the molecules it never saw. The readings are in
`build/simulated_finetune/readings_sim50/` (pipeline_readings.py `--reuse build/evaluation_runs`).

**The weights refitted on sim50's dev cosines** (`pipeline/isomer_rank/fit.py --tier 1 --cache-name sim50`, on the cut
by share's lists): a 2.2023, λ 0.015, b 25.8814, against final30's a 2.4293, λ 0.018, b 24.4764. The fit gives the
new ranker more weight.

**The second dose** (`sim67`, twice the simulated exposure of sim50, the same real data): level with sim50.

- With the same weights for all four checkpoints ([comparison_four.md](comparison_four.md), the weights fitted for sim67),
  CASMI 2022 transfer board-like tier 1: sim67 − sim50 −0.001 [−0.017, +0.013]; the ranker's cosine alone −0.001
  [−0.022, +0.021]; final30 − sim50 −0.026 [−0.048, −0.006].
- Each with its own refitted weights (a 2.0887, λ 0.0143, b 24.8251 for sim67), on the configuration submitted
  ([board_prediction_sim67.json](board_prediction_sim67.json)): CASMI 2022 transfer 0.348 (sim50) → 0.343,
  −0.005 [−0.020, +0.009]; never seen with no reference spectrum left −0.009 [−0.026, +0.008]; CASMI 2017 −0.017
  [−0.041, +0.003]; Enveda natural products −0.011 [−0.034, +0.009].

The gain came with the first dose; doubling it did not add to it.

## The board

| notebook version | ranker | predicted | public score |
|---|---|---|---:|
| 6 | final30 | | 0.264 |
| **7** | **sim50** | 0.292 [0.274, 0.311] | **0.347** |
| 8 | sim67 | 0.342 [0.327, 0.356] | **0.348** |

The board moved three times as far as the forecast. The forecast scaled CASMI 2022's gain; a likely reason for the
difference, not checked: the hidden test's class-2 molecules (in PubChem or COCONUT without public spectra) are the
population the simulated structures were chosen from, and CASMI 2022 holds a smaller share of them.

## Cost

$15.32 billed in all (Modal's report, reconciled per app): the two trials $0.09, real60 $4.61, sim50 $4.13, sim67
$6.49. The limit set for the experiment was $20. Kaggle's notebook runs and the simulations on the box cost nothing.

## Caveats

- One seed per run: the intervals cover the choice of molecules, not the luck of a training run.
- CASMI 2022 is Orbitrap data; the board is timsTOF.
- The simulated spectra are all [M+H]+; GLACIER was trained on MassSpecGym, whose molecules have library spectra and
  are therefore not in the simulated list.
