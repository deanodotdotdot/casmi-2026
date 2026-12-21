# The shuffle probe: how often the answer is among our 25 guesses on the hidden test

11 November 2026. Record: [`shuffle_probe.json`](shuffle_probe.json), written before the submission and completed
after it. Submission 58242614, notebook version 5.

**The result.** A submission of tier 1's 25 guesses per molecule in a random order scored **0.083** on the public
board. That reads a **hit@25 of 0.54** on the hidden test: for about 54 % of the scored molecules the right structure
is somewhere among the 25 guesses that scored 0.264 in their proper order. The standard error is 0.055 if the board
scores 400 molecules and 0.078 if it scores 200.

## Why it was run

Kaggle returns one number per submission. MRR@25 mixes two things: how often the answer is in the list, and where
in the list it sits. The question was how many of the hidden test's molecules are in no database, which the pipeline
cannot find because its candidates are known structures only. A direct count is not possible; the share of molecules
whose answer is among the 25 is the nearest thing that one submission can measure.

## How it works

- The 25 guesses of each molecule are the ones of the tier-1 submission (notebook version 4, public score 0.264),
  permuted by a seeded random order (`pipeline/submission.py --shuffle-seed 0`; the seed and the molecule's id fix
  the order). On the public test file all 400 molecules carry the same 25 guesses as version 4, none in the same
  order.
- A correct guess then sits at a uniformly random place k of 25 and scores 1/k. Its expected score is the mean of
  1/k over the 25 places, 0.1526. So the expected MRR@25 is hit@25 × 0.1526, and **hit@25 = score ÷ 0.1526**.
- The seed was fixed before any shuffled reading.

**Checked where the answers are known.** On the public test file (400 molecules of a training library, structures
known) tier 1 has the answer among the 25 for 96.0 %. The probe with seed 0 estimates 97.3 %; over 100 other seeds
the estimate has mean 96.7 % and standard deviation 6.7 points.

**The noise.** The estimate's error is the placement's: one molecule's hit can land on place 1 (worth 1) or place 25
(worth 0.04). At a hit rate of 0.54 the standard error is 0.055 for 400 scored molecules and 0.078 for 200; how many
the public board scores is not known. The board prints three decimals, which is 0.0066 of hit@25. A second probe with
another seed would cut the error by about a third.

## What it was expected to read

Written before the submission: a score of 0.060 (0.050 to 0.075), a hit@25 of 0.39 (0.33 to 0.49). Three estimates
stood behind it: the local hit@25 by class at the class shares assumed so far (0.489), at the shares the two earlier
board scores imply (0.377), and tier 1's board score divided by the local ratio of MRR to hit@25 (0.392). **The result
is above the range**: more of the hidden test's answers are within reach than the earlier arithmetic said.

## What follows from it

| reading | value | how |
|---|---:|---|
| answer among the 25, hidden test | about 0.54 | 0.083 ÷ 0.1526 (0.540 to 0.547 from the three decimals) |
| mean reciprocal rank when it is among them | 0.49 | 0.264 ÷ 0.544: the answer sits around second or third place |
| what a perfect order of the same 25 would score | about 0.54 | every hit first; tier 1 scores 0.264 |
| share of the test in a database | at least 0.54; about 0.60 to 0.72 | the hit@25 itself is a floor; locally 75 to 90 % of in-database answers reach the 25 (tier 1: 74.8 % of the GNPS uploads in a database, 84.7 % of tier 2, 94.2 % of the test-like slice without a public spectrum, 90.5 % with) |
| share in no database, or cut before the ranking | about 0.28 to 0.40 | the rest; at most about 0.46 by the central estimate alone |

- **Fewer molecules are out of reach than assumed.** The archived pipeline's inference was about 40 % in no
  database, and the two board scores read against the local readings gave 42 to 60 %
  ([`board_prediction_tier1.json`](board_prediction_tier1.json) uses 38 %). The probe puts it nearer 30 to 40 %.
- **Most of the missing score is ordering, not reach.** Up to about +0.28 is available from re-ordering the 25
  guesses already submitted, without finding a molecule the pipeline does not find today. Nothing here says how
  much of that a better ranker would take.
- **What the probe cannot separate**: an answer in a database that the pipeline lost (its formula outside the 20,
  or the structure below place 25) from an answer in no database. Both read as a miss.

**Qualified the same day by CASMI 2022** ([the submitted pipeline on the evaluation datasets](../evaluation/pipeline_readings/submitted_2026-11-11/pipeline_readings.md):
the figures below are that pipeline's, the one the probe submitted).
The division above takes 75 to 90 % as the share of in-database answers that reach the 25. On CASMI 2022, the one
local set whose three readings match the board's at one factor (0.88), 96 % of the answers are among the candidates
and only 64 % of those reach the 25: the misses are PubChem-only answers ranked below their isomers. Read against that
set, about 12 % of the test is out of reach, not 28 to 40 %. The probe's own number (a hit@25 of about 0.54) stands;
what it implies for the share in no database depends on which local set stands in for the test.

Each figure in the table carries the placement's standard error (0.055 to 0.078 on the hit@25), so the shares are
good to about ±0.1.

## Reproduce

```sh
.venv/bin/python -I pipeline/submission.py --spectra data/competition/test.parquet --out <dir> --tier 1 --shuffle-seed 0
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --tier 1 --shuffle-seed 0   # then submit that notebook version
```

A probe is not a submission meant to score; `--shuffle-seed` is off by default everywhere.
