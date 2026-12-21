# Enumerate and score on Kaggle: the notebook, its dry runs and the forecast

On the user's instruction of 16 November 2026 ("ok try it and submit it to kaggle please"), a submission with the
enumerate-and-score stage on is prepared as a **probe of the public board**. It is not made on the decision rule of the
design's section 10.3, whose bar [the pilot](pilot.md) does not meet. It was submitted on 17 November 2026, on the user's
instruction of that day ("add the closing note and still submit").

## What the notebook runs

`ranker-glacier` (the pipeline whose board score is 0.392) with the stage added: the search at **depth 1** (the
registration of 16 November 2026 in [the design](../../docs/enumerate-and-score.md): the deepest setting whose projected
notebook time, 4,949 s plus Step 1's extra 9,766 s = 14,715 s, stays under 7.5 hours), then the ranking adapter in
production's form: no ledger, GLACIER simulated only for the admitted structures that reach the shortlist, 4 workers.
`pipeline/deploy/notebook.py` with `ENUMERATE = True`; with it off, every path is unchanged.

**The wall-clock guard.** No molecule's search starts later than `SEARCH_STOP` = 32,400 − 2,700 − 5,600 = **24,100 s**
after the notebook started: Kaggle's 9 hours, less a margin of 45 minutes, less 5,600 s for what follows the search (the
`ranker-glacier` notebook's whole measured run, 4,949 s, plus about 600 s for the adapter's own work, rounded up). One molecule's search
stops after **1,800 s** (2.4 times Step 1's slowest molecule at depth 1 projected to Kaggle, about 750 s). Molecules go in
`molecule_id` order; a molecule not searched, or stopped, is ranked on its known candidates only, as the baseline ranks
it. The search's record counts both cases (`counts.guard`).

## Kaggle build

| What | Kaggle name (private) | Local payload |
|---|---|---|
| the pipeline's code | `mass-spec-pipeline-code-enumerate` | `build/kaggle/code/code.zip` (commit `3d6424bb`) |
| the ranker, GLACIER's checkpoint, the RDKit wheels | `mass-spec-ranker-enumerate` | `build/kaggle/ranker/` |
| MIST's checkpoint (MIT; `other_data.md` permits it) | `mass-spec-mist-enumerate` | `build/kaggle/mist/` (SHA-256 `9f251d77...`, 289 MB) |
| the isomer index, the reference spectra | the shared `mass-spec-isomer-index`, `mass-spec-reference-spectra` | (already on Kaggle) |
| the notebook | `mass-spec-pipeline-submit-enumerate` | written to `build/kaggle/notebook/` by the push |

**Uploaded and run on Kaggle on 16 to 17 November 2026**, after the user approved the upload ("go ahead with the
upload"); the session's permission system had refused it to the implementing agent. The three datasets and the notebook
are version 1, all private. The commands, from the worktree:

```sh
.venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant enumerate
.venv/bin/python -I pipeline/deploy/kaggle_upload.py ranker --variant enumerate
.venv/bin/python -I pipeline/deploy/kaggle_upload.py mist --variant enumerate
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --enumerate --variant enumerate --weights ranker-glacier --wait-minutes 560
```

## The notebook's run on Kaggle (version 1, the public test file)

The run finished in **10,636 s** (2.95 hours) of Kaggle's 9 hours; the projection below was about 13,300 s. Its output
is in `build/kaggle/notebook/output/` of the worktree.

| Step | Time | What the log and the records say |
|---|---:|---|
| the search | 4,988 s | MIST 136 s; 371 molecules searched, 29 with no [M+H]+ or [M+Na]+ spectrum, **none skipped or stopped by the guard**; 31,170 proposals; the slowest molecule 188 s (limit 1,800 s) |
| the ranking | 5,492 s | 7,420 of 31,170 proposals admitted in 371 molecules; 2,041 qualified for GLACIER's term; 39,238 + 2,041 structures simulated at 10.6 per second |
| the whole pipeline | 10,506 s | `submission.csv`: 400 molecules, none on the fallback guess |

**Checks before the submission.**

- The counts equal the local dry run's: 371 searched, 29 not searchable, 31,170 proposals, 7,420 admitted, 2,041
  qualified.
- `submission.check` passes on the downloaded file against the public test file (400 molecules, 25 guesses each, every
  guess parsed in RDKit).
- Against the local dry run with the stage on: the first guess is the same in all 400 molecules, the 25 guesses are the
  same set in 372 and the same order in 195. That is the usual difference between Kaggle's image and the box (other
  versions of torch and numpy): the earlier `ranker-glacier` notebook's output from Kaggle differs from the local run
  with the stage off by as much (same set in 373, same order in 193).
- Against the earlier `ranker-glacier` notebook's output from Kaggle: the first guess is the same in all 400 molecules,
  and the 25 guesses are the same in 224, the number the local dry runs gave.

**Submitted** on 17 November 2026, 03:03 UTC: notebook version 1, submission reference 58453692, message
"enumerate-and-score probe: ranker-glacier + depth-1 search". The hidden test's size is not known; the guard holds the
search to 24,100 s whatever it is.

```sh
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k deanodotdotdot/mass-spec-pipeline-submit-enumerate -v 1 -f submission.csv -m "enumerate-and-score probe: ranker-glacier + depth-1 search"
```

**The public score: 0.395**, against `ranker-glacier`'s 0.392 (returned on 17 November 2026; the run on the hidden test
finished inside Kaggle's limit). The forecast was 0.395, range 0.392 to 0.401. The move of +0.003 is under the board's
noise of 0.03, so the score is not evidence for or against the stage, as the forecast said beforehand. It agrees with
the pilot's reading that the stage's effect on the board is under 0.01, and it shows no loss. The experiment stays
stopped ([the design's closing note](../../docs/enumerate-and-score.md#16-closing-note-17-november-2026-the-experiment-is-stopped)).

## The local dry runs (16 November 2026)

The notebook's path from the extracted `code.zip`, on the public test file (400 molecules), pinned to 4 CPUs of the
remote box with `taskset`, GLACIER reading the box's stores for 2,524 of its structures. The box ran the pilot at the
same time (load 11 to 28), so the times are upper bounds.

| Run | Wall time | What it shows |
|---|---:|---|
| the stage off | 2,954 s | the baseline, 400 molecules, none on the fallback guess |
| the stage on, depth 1 | 5,659 s | the search 2,497 s (MIST 639 s on 4 threads; 371 molecules searched, 29 with no [M+H]+ or [M+Na]+ spectrum, none skipped or stopped by the guard); the ranking 3,156 s (7,420 of 31,170 proposals admitted in 371 molecules, 2,041 qualified for GLACIER's term and simulated, none raised); the submission's check passed |
| the stage on, cap 0 | 3,375 s | no proposal admitted, and `submission.csv` equal to the stage-off run's byte for byte |

**Agreement with the stage off** (no answers read): the first guess is the same in all 400 molecules; the 25 guesses are
the same in 224; 1,187 generated structures enter the first 25 in the other 176, the best at place 2. So on this file the
stage can gain only at places 2 to 25, and lose only by pushing an answer down within them.

**Projected to Kaggle:** the search's 2,497 s times the measured slowdown of 3.1 is about 7,800 s, plus the
`ranker-glacier` notebook's 4,949 s and the adapter's extra (the proposals' cosines and 2,041 simulations, about 600 s):
about 13,300 s (3.7 hours), under the registration's 14,715 s and well under the guard.

## Predicted before the submission ([forecast.json](forecast.json))

The expected change of the board is p G − (1 − p) H (the design's section 10.3), with G and H from the pilot at depth 1
and p, the share of the hidden test's answers in no database, over the archive's range 0.1 to 0.37. The base is
`ranker-glacier`'s 0.392.

| Population of the pilot | Molecules | G | H | Board at p = 0.1 | at p = 0.2 | at p = 0.37 |
|---|---:|---:|---:|---:|---:|---:|
| all | 256 | 0.0153 (0.0085 to 0.0234) | 0 (0 to 0) | 0.394 | 0.395 | 0.398 (0.395 to 0.401) |
| unseen by MIST | 73 | 0 | 0 | 0.392 | 0.392 | 0.392 |
| unseen by all three models | 9 | 0 | 0 | 0.392 | 0.392 | 0.392 |

**Forecast: 0.395, range 0.392 to 0.401.** That is a move under 0.01, below the board's noise of 0.03: a score from
0.362 to 0.422 is not evidence for or against the stage. Only a score outside that band would say something: above
0.422, the stage does much more on the hidden test than on the pilot; below 0.362, it loses answers the pilot did not
show it losing.

Why the forecast is weak:

- **Small and exposed.** 256 molecules, 187 of them searched; MIST saw 183 of them. On the 73 MIST never saw, the gain is
  0. The hidden test's exposure to MIST is unknown.
- **H may be larger on the test.** The pilot's H is 0 because no generated structure passed an answer the baseline put
  in the first 25, and 150 of the pilot's 256 answers are first. The test's answers rank lower (board 0.392), so more of
  them sit at places 2 to 25, where 176 molecules of the public test file get new structures.
- **p is not known.** The archive's range is a reading of other pipelines, and the pilot's G is the gain on answers in
  no database only.
- **Not timsTOF.** Public natural products are measured on other instruments.
- **The board's record.** The two moves that brought GLACIER's simulations in moved the board more than their forecasts
  ([board_moves.md](../evaluation/board_moves/board_moves.md); main's `board_moves/forecast.md` sets out the evidence). No CASMI outcome is read here, so the key row the repository
  uses to forecast the board is not available for this stage.
