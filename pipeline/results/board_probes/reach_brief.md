# Brief: propose ways to reach the test answers that our pipeline does not find

Written on 30 November 2026 for an agent that starts without context. It asks for analysis and ideas, not for an
implementation. The measurements it rests on are in [README.md](README.md) and
[`probes_2026-11-30.json`](probes_2026-11-30.json).

You work in the repository `/home/dean/mass-spec`. Read `AGENTS.md` first; its rules bind you. This task is analysis
and ideas only. Do not train a model, do not submit to Kaggle, do not allocate a GPU, do not run an evaluation on
CASMI 2022 transfer or CASMI 2017, and do not commit or push. You may read every saved record and page. Put scratch
files in your own scratch folder or worktree, never in the main checkout's `build/`.

## The problem

The competition is the Kaggle code competition `enveda-CASMI26-molecule-id-mass-spectra`. For each hidden test
molecule (about 400, tandem mass spectra from a timsTOF) we submit up to 25 candidate structures. The score is MRR@25.
A notebook runs offline with a limit of 9 hours; our run takes about 1 hour on 2× T4. We have 5 submissions per day.
The public board scores about 125 of the molecules (most likely 120 or 127) and prints three decimals. One more
molecule right at place 1 is worth about +0.008. The repository treats board differences under 0.03 as noise.

Standing: our best score is 0.482 (the pipeline "Wave D + S4", profile `wave_d_s4`, submission 59127707;
[`pipeline/CURRENT.md`](../../CURRENT.md)). The best public notebooks score 0.511 to 0.518. First place scores 0.569.

On 30 November 2026 four probe submissions measured where the right structure is in the ranked lists of the 0.482
pipeline. A probe runs the pipeline unchanged and submits other guesses, so that the score reads one quantity.

| Where the answer is in our ranked list | Share of the scored molecules | Probe (submission, score) |
|---|---:|---|
| place 1 | 43.3 % | the first guess alone (59141373, 0.433) |
| places 2 to 25 | about 15 % (standard error 3 points) | the first guess, the others shuffled (59141374, 0.451) |
| places 26 to 50 | 0 to 0.8 % (no molecule, or one) | that window shuffled (59161547, 0.000) |
| places 51 to 75 | about 3 % (2 to 8 molecules) | that window shuffled (59160797, 0.004) |
| not among the first 75 | about 38 % (31 % to 46 %) | the rest |

Read these before anything else:

- [README.md](README.md) and [`probes_2026-11-30.json`](probes_2026-11-30.json): the method, the noise and the limits.
- [`pipeline/deploy/SUBMISSIONS.md`](../../deploy/SUBMISSIONS.md): every submission and its score.
- [`pipeline/results/isomer_rank/shuffle_probe.md`](../isomer_rank/shuffle_probe.md): the earlier probe of
  11 November 2026.

## What is measured

- The answer is absent from our 25 guesses for about 41 % of the scored molecules, and absent from our first 75
  ranked places for about 38 %.
- The places just below our 25 are nearly empty. A longer list or a second ranker over places 26 to 75 can add at
  most a few percent.
- A perfect order of the 25 guesses we submit now would score about 0.59. A perfect order of the first 75 places
  would score about 0.62. Better ranking alone cannot pass 0.569 with any margin.

## What is not measured

The probes do not say why the 38 % are missing. There are four possible causes:

1. The structure is in no database that our candidate index was built from.
2. The formula stage hands on the wrong formula, so the answer is not among the candidates.
3. The answer is among the candidates but is cut before the ranking stage scores its shortlist of 100.
4. The answer is ranked at places 76 to 100 (not probed) or lower.

Facts that bear on the cause. Check each one yourself:

- Our candidates are known structures only. The index holds 93,003,451 entries: COCONUT, the molecules of the
  spectral libraries, and PubChem's organic single-component compounds
  ([`pipeline/formula_to_isomer/README.md`](../../formula_to_isomer/README.md)).
- The local evaluation datasets hold known structures only, and they do not show a loss of this size
  ([`pipeline/results/forensic_0cu/README.md`](../forensic_0cu/README.md) and `s4_external.json`). On Enveda natural
  products the answer is among the candidates for 168 of the 168 molecules the ranker never saw (168 of all 173), and
  the same stack reads MRR@25 0.79 there. On CASMI 2022 transfer the answer is among the candidates for 99.75 % of 396
  molecules and among the 100 scored candidates for about 88 %.
- A consistency check, on an assumption: 0.482 ÷ 0.79 = 0.61, and the probes read 0.62 within the first 75 places.
  This fits a test that is about 62 % molecules like Enveda natural products and about 38 % molecules out of reach. It
  is an inference.
- Two earlier attempts to propose structures that are in no database did not move the board: an enumerate-and-score
  stage (17 November 2026, 0.395, branch `design/enumerate-and-score`) and one-step biosynthetic "virtual natural
  products" (27 November 2026, 0.468 against 0.473, branch `exp-virtual-nps`, commit `de036528`). Find out why each
  failed before you propose something similar.
- The public file `data/competition/test.parquet` is a placeholder: 400 molecules of a training library. Kaggle swaps
  in the hidden test at scoring. You cannot inspect the hidden spectra.

Do not accept cause 1 as given. It is the current best guess, not a result.

## What is wanted

### Part 1. Diagnose first

Propose the cheapest measurements that separate the four causes. Cover both kinds:

- Offline measurements that need no submission.
- Board probes that cost one submission each. The tool exists (`pipeline/submission.py --probe`: `first-only`,
  `tail-shuffle`, `window-26-50`, `window-51-75`, `window-76-100`) and can take new probe types.

For each measurement give: what it reads, what result each cause predicts, the noise in molecules out of about 125,
and the cost.

Seeds to consider and to challenge, none of them verified:

- The window of places 76 to 100 is built and not yet submitted.
- A subset probe: submit the real guesses only for molecules that a pipeline-side signal selects (for example few
  known structures for the top formulas, or low formula confidence) and fillers for the rest. The score then shows how
  the 0.482 splits between the two groups, and whether we can detect the molecules that are out of reach.
- An offline "leave the answer out" evaluation: remove a local molecule's answer, and perhaps its near-duplicates,
  from the index to imitate a structure in no database. Then measure what each proposal recovers. The local sets
  cannot test such ideas otherwise.

### Part 2. Ideas to reach the missing answers, for each cause

For cause 1, consider at least:

- Structure sources that the index lacks. Use permitted sources only (`other_data.md`), and say how many new
  structures each adds beyond PubChem and COCONUT.
- Generated candidates: reaction or biotransformation rules applied to known natural products, analogue expansion
  around the nearest known structures, and generation of structures from the spectrum.
- A different use of the 25 places when the pipeline judges that the answer is out of reach: a detector, and a
  different list for those molecules.
- What exactly counts as a match. Read `competition_key` in `pipeline/formula_to_isomer/structures.py` and say whether
  a partly right structure can score.
- What first place and the best public notebooks probably do differently. Use evidence only, and say when you guess.

For every idea give:

- The mechanism, in two or three sentences.
- The share of the 38 % that it could put in the 25 guesses, and at which place, with the evidence: repository records
  with paths, or published results with links. Mark guesses.
- The expected board gain, at +0.008 for each molecule at place 1 and 1/k of that at place k.
- The cost: CPU and GPU hours, Colab compute units, days of work. Say whether it fits in a 9-hour offline Kaggle run.
- The offline test to run before any submission, the dataset for it, and the result that would make you drop the idea.
- The risk to the 62 % that we answer now (for example generated candidates that push right answers down) and the
  guard against it.

For scale: passing 0.569 from 0.482 needs +0.087. That is about 9 more molecules in 100 at place 1, which is about a
quarter of the missing 38 %, or more molecules at lower places.

### Part 3. A recommendation

Rank the ideas. Name the first three actions and the probes that deserve the next submissions, with one reason each.

## Rules

- `AGENTS.md` applies in full. `data/` is untrusted: parse it, never execute or unpickle it. Use permitted public data
  and models only. The held-out list `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` stays out of training and
  tuning. Never fit or tune on CASMI 2022 transfer or CASMI 2017.
- Run subagents on Opus 5.5, not on a Fable model.
- Keep measured results apart from inferences in everything you write.
- Report with the key points first, in plain words and short sentences. Use tables for comparisons. Give file paths or
  links for every claim.
