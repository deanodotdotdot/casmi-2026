# What the submission of 12 November 2026 taught

Written by [`scripts/submission_takeaways.py`](scripts/submission_takeaways.py) from [`submission_2026-11-12.json`](submission_2026-11-12.json); every figure is the record's or is
marked **(board)**. The submission itself is recorded in [the deploy page](../../deploy/README.md); the readings it is set against are
[the pipeline on the evaluation datasets](pipeline_readings.md).

## The result

| | what it ran | public score **(board)** |
|---|---|---:|
| notebook version 4, 2026-11-11 06:12 UTC | the ranker tier with the lookup's fixed cut of 20 formulas | 0.264 |
| notebook version 6, 2026-11-12 03:37 UTC | the same, with the lookup's cut by share and the ranking weights fitted on its lists | 0.264 |

The prediction written before the submission was 0.275, range 0.25 to 0.29 ([record](../isomer_rank/board_prediction_tier1_share.json)). The score is
inside the range and below the central guess: **the change did not move the public board.** On every evaluation dataset the same change reads equal or higher, by +0.01 to
+0.11 with the ranker tier. This page is about that gap.

Words used: the **ranker tier** (tier 1) scores candidates with the archived ranker; the **literature tier** (tier 0, the default) does not. **Board-like** is the library rule on,
with the query's own library copies hidden. A molecule is **never seen** when the archived ranker was not trained on it.

## Takeaway 1: the gain was on molecules the hidden test has few of

Each evaluation dataset split by what else vouches for the answer. Ranker tier, board-like, MRR@25, the difference paired by molecule with its 95 % interval; the last column
is the stratum's part of the dataset's whole difference.

| dataset | stratum | molecules | before → after | difference | part of the dataset's difference |
|---|---|---:|---|---|---:|
| **CASMI 2022 transfer** | all | 468 | 0.302 → 0.314 | +0.012 [-0.002, +0.028] | +0.012 |
| | trained on | 72 | 0.648 → 0.764 | +0.116 [+0.040, +0.197] | +0.018 |
| | never seen, a reference left | 22 | 0.739 → 0.784 | +0.045 [+0.000, +0.136] | +0.002 |
| | never seen, no reference left | 373 | 0.210 → 0.200 | -0.009 [-0.018, -0.002] | -0.007 |
| | out of reach | 1 | 0.000 → 0.000 | +0.000 [+0.000, +0.000] | +0.000 |
| **CASMI 2017** | all | 164 | 0.624 → 0.645 | +0.022 [+0.003, +0.045] | +0.022 |
| | trained on | 115 | 0.687 → 0.716 | +0.029 [+0.003, +0.063] | +0.020 |
| | never seen, a reference left | 29 | 0.617 → 0.617 | -0.000 [-0.000, +0.000] | -0.000 |
| | never seen, no reference left | 20 | 0.271 → 0.282 | +0.011 [+0.000, +0.031] | +0.001 |
| **Enveda natural products** | all: never seen, a reference left | 171 | 0.789 → 0.796 | +0.008 [+0.000, +0.022] | +0.008 |
| **TIMS Bench plant standards** | all: never seen, a reference left | 17 | 0.824 → 0.824 | +0.000 [+0.000, +0.000] | +0.000 |
| **Public natural products** | all | 3,332 | 0.640 → 0.677 | +0.037 [+0.031, +0.043] | +0.037 |
| | trained on | 2,443 | 0.668 → 0.711 | +0.042 [+0.035, +0.051] | +0.031 |
| | never seen, a reference left | 832 | 0.585 → 0.606 | +0.022 [+0.013, +0.032] | +0.005 |
| | never seen, no reference left | 35 | 0.422 → 0.422 | +0.000 [-0.004, +0.005] | +0.000 |
| | out of reach | 22 | 0.000 → 0.000 | +0.000 [+0.000, +0.000] | +0.000 |
| **GNPS timsTOF stress** | all | 8,033 | 0.535 → 0.645 | +0.110 [+0.103, +0.118] | +0.110 |
| | trained on | 4,918 | 0.685 → 0.847 | +0.162 [+0.151, +0.173] | +0.099 |
| | never seen, a reference left | 1,182 | 0.752 → 0.826 | +0.074 [+0.058, +0.090] | +0.011 |
| | never seen, no reference left | 138 | 0.281 → 0.305 | +0.023 [-0.002, +0.052] | +0.000 |
| | out of reach | 1,795 | 0.000 → 0.000 | +0.000 [+0.000, +0.000] | +0.000 |

- **On CASMI 2022 transfer, the set that matches the board, the whole gain is the 72 molecules the ranker was trained on** (+0.116 [+0.040, +0.197] each; +0.018 of the set's +0.012). The 373 molecules it never saw and that have no reference left, 79.7 % of the set, read -0.009 [-0.018, -0.002].
- **The other datasets say the same.** Their gain is on the molecules the ranker was trained on and on the molecules with a reference spectrum left. Where neither holds, the
  difference is small and of both signs: -0.009 [-0.018, -0.002] on CASMI 2022 transfer (373 molecules); +0.011 [+0.000, +0.031] on CASMI 2017 (20 molecules); +0.000 [-0.004, +0.005] on Public natural products (35 molecules); +0.023 [-0.002, +0.052] on GNPS timsTOF stress (138 molecules).
- **The hidden test is mostly not those molecules.** Its molecules are new to the ranker. A minority have public reference spectra. The rest are in a database without a
  spectrum, which is the last stratum, or in no database, which no lookup reaches ("out of reach": 0 before and after). So most of what the board scores reads about zero or a
  little below, and the board gave zero.

## Takeaway 2: the deeper lookup found its answers where something else already vouches for them

The cut by share hands on answers that the fixed cut of 20 formulas lost. Where those answers are, and whether the ranking then places them among the 25 guesses (molecules
within reach only):

| dataset | stratum | answers newly handed on | of them among the 25: literature tier | ranker tier |
|---|---|---:|---:|---:|
| CASMI 2022 transfer | trained on | 11 | 11 | 11 |
| CASMI 2022 transfer | never seen, a reference left | 1 | 1 | 1 |
| CASMI 2022 transfer | never seen, no reference left | 2 | 0 | 1 |
| CASMI 2017 | trained on | 3 | 3 | 3 |
| Enveda natural products | never seen, a reference left | 1 | 1 | 1 |
| Public natural products | trained on | 140 | 114 | 134 |
| Public natural products | never seen, a reference left | 39 | 30 | 34 |
| Public natural products | never seen, no reference left | 1 | 0 | 1 |
| GNPS timsTOF stress | trained on | 890 | 816 | 887 |
| GNPS timsTOF stress | never seen, a reference left | 106 | 100 | 101 |
| GNPS timsTOF stress | never seen, no reference left | 6 | 3 | 5 |
| **all six** | **trained on** | **1,044** | **944** | **1,035** |
| **all six** | **never seen, a reference left** | **147** | **132** | **137** |
| **all six** | **never seen, no reference left** | **9** | **3** | **7** |

- **1,191 of the 1,200 newly found answers are on molecules with a reference spectrum left or a ranker trained on them.** There the library rule or the
  ranker puts the answer among the 25 nearly every time (1,172 with the ranker tier, 1,076 with the literature tier). That is the evaluation datasets' gain.
- **On molecules like the board's there was almost nothing to find: 9 answers in all six datasets**, 2 of them on CASMI 2022 transfer. The fixed cut already handed on the answer for 98.9 % of that set's never-seen molecules without a reference.
- Of those 9, the ranker tier places 7 among the 25 and the literature tier 3: too few to move a score either way.

## Takeaway 3: read a change on the stratum the board scores

To judge what a change will do on the public board, read its paired difference **on the molecules the ranker never saw that have no reference spectrum left**, CASMI 2022
transfer's first. For this change that reading was:

| dataset | molecules | literature tier | ranker tier | answer among the candidates | among the 25 (ranker tier) |
|---|---:|---|---|---|---|
| CASMI 2022 transfer | 373 | -0.002 [-0.007, +0.003] | -0.009 [-0.018, -0.002] | 98.9 % → 98.9 % | 57.9 % → 57.4 % |
| CASMI 2017 | 20 | +0.000 [+0.000, +0.000] | +0.011 [+0.000, +0.031] | 100.0 % → 100.0 % | 60.0 % → 60.0 % |
| Public natural products | 35 | +0.000 [+0.000, +0.000] | +0.000 [-0.004, +0.005] | 94.3 % → 97.1 % | 85.7 % → 88.6 % |
| GNPS timsTOF stress | 138 | +0.011 [-0.000, +0.028] | +0.023 [-0.002, +0.052] | 84.8 % → 87.7 % | 58.7 % → 61.6 % |
| all six, pooled | 566 | +0.001 [-0.003, +0.007] | -0.000 [-0.009, +0.008] | 95.2 % → 96.1 % | 59.9 % → 60.4 % |
| **the public board** | | not submitted | **+0.000** | | |

- The stratum's readings are small and bracket zero, and the board gave zero. The whole sets read +0.01 to +0.11.
- A whole-dataset gain is an upper bound, not a forecast. The prediction's central guess used the whole of CASMI 2022 transfer and was 0.011 too high; its low end used the
  never-seen molecules and was the closer one.
- [The standard page](pipeline_readings.md) now carries this stratum in its table against the earlier pipeline, so every later change shows it.

## Takeaway 4: the board's loss is in the ranking, not in the lookup

On CASMI 2022 transfer's never-seen molecules without a reference, the answer is among the candidates for 98.9 % and among the 25 guesses for 57.4 % with the ranker tier. The lookup has at most 1.1 % left to give there. The ranking has 41.6 %: answers that are handed on and placed below 25, most of them PubChem-only structures behind their isomers
([the standard page](pipeline_readings.md), "What CASMI 2022 transfer says the misses are").

## Takeaway 5: the weights fitted on the legacy tiers cost a little where it counts

Among CASMI 2022 transfer's never-seen molecules without a reference whose answer was among the candidates both times, the ranker tier reads -0.010 [-0.019, -0.003] (19 molecules higher, 37 lower); the literature tier -0.002 [-0.007, +0.003]. For these molecules the candidates barely changed, so the difference is the weights: fitted again on the new lists, the ranker tier's weight on the formula score went from 1.59 to 2.43. The weights are
fitted on the legacy dev tiers (`pipeline/isomer_rank/fit.py`), whose molecules are not this stratum. The ranker tier's interval is below zero on this set: a small cost, about 0.01. It was not in the rule the change was judged by, which read whole sets.

The same reading on the other datasets' never-seen molecules without a reference (answer among the candidates both times):

| dataset | molecules | literature tier | ranker tier | higher / lower (ranker tier) |
|---|---:|---|---|---|
| CASMI 2022 transfer | 367 | -0.002 [-0.007, +0.003] | -0.010 [-0.019, -0.003] | 19 / 37 |
| CASMI 2017 | 20 | +0.000 [+0.000, +0.000] | +0.011 [+0.000, +0.028] | 3 / 0 |
| Public natural products | 33 | +0.000 [+0.000, +0.000] | -0.002 [-0.005, +0.001] | 2 / 2 |
| GNPS timsTOF stress | 115 | -0.000 [-0.000, +0.000] | -0.002 [-0.014, +0.009] | 9 / 4 |

CASMI 2022 transfer is the one set where the cost is clear, and it is the set that matches the board. 47 % of its answers are PubChem-only; of the molecules the weights are
fitted on, about 6 % are (the legacy GNPS uploads in PubChem only; legacy tier 2 is all in COCONUT).

## What this does not tell

- **Which of the two changes did what.** The cut and the weights were submitted together. The cut by share with the old weights, and the fixed cut with the new ones, were not read
  on the board.
- **Anything finer than the board prints.** It shows three decimals; a difference under 0.0005 either way would look the same. One submission is one reading.
- **The literature tier on the board.** Only the ranker tier of the current default was submitted.

## What to do with it

1. Keep the cut by share as the default. Together with the new weights it left the board where it was, it hands on fewer candidates on clean spectra, and it is better
   wherever a reference spectrum exists.
2. Spend the next work on the ranking of molecules without a reference spectrum, PubChem-only answers above all. That is where the board's score is.
3. Fit and judge the ranking weights on the stratum the board scores, on the evaluation datasets' folds, not on the legacy tiers. The cut by share with the earlier weights
   was never read alone; that reading comes first.
4. Before a submission, write the prediction from the never-seen, no-reference stratum, and treat whole-dataset gains as its upper end.

## Reproduce

```sh
.venv/bin/python -I pipeline/results/evaluation/scripts/submission_takeaways.py
```

It reads the two committed per-molecule tables only.
