# Run a public 0.48 notebook on our own dev molecules, on Kaggle, and bring back its real lists (manager's brief, 6 November 2026)

You work in the lab worktree `/home/dean/mass-spec-gap-public` (branch `lab/gap-public`). Read `POLICY.md` first.
This is a plumbing task with a long wait in the middle: get one Kaggle run started correctly, watch it, download its
output, score it, write a short record. It is not a modelling task.

## Where this comes from

Our best public score is 0.404; public notebooks openly score 0.48. Today's round of experiments
(`results/gap/README.md`, read it; ten minutes) read those notebooks but never ran one. In a conversation with
another session the user then asked whether we can see the molecules a public notebook actually submits. The
answers there, which you can rely on:

- Nobody's hidden-test lists are visible, ours included; Kaggle returns only a score.
- The public notebooks' saved `submission.csv` files are dummy rows: they take a fast path on the placeholder test
  ("Fast commit: unique dummy SMILES written cleanly; scoring rerun runs full pipeline") and run the full pipeline
  only when `test.parquet` is not the placeholder, which they detect by a hash of its spectrum ids.
- So the only way to see real lists is to run a public notebook ourselves on a test file of our own: dev molecules
  whose answers we know. It needs a Kaggle T4 GPU with internet off; all its datasets are public; it uses no
  submission slot. It looks for the competition folder by name, so our files have to be where it looks, or one line
  has to point at them.
- Roman Rozen's notebook (`romanrozen/0-482-casmi-from-peaks-to-structures`, public 0.482) is the best one; it names
  a since-deleted notebook among its inputs, which may not attach on a copy. `heliosli/casmi26-0-482` has no such
  dependency and is the fallback.
- A caveat that stays true whatever you do: the public pipeline's models were trained on Kaggle's `train.parquet`,
  which holds our dev molecules' spectra. Its lists on our dev molecules are therefore better than its lists on new
  molecules.

## The authorization, and its limits

The user's words to the manager: "can you read the conversation I just had with another claude about running the
public competition notebook to obtain it's exact submissions and spawn an opus 5.5 xhigh subagent to do that? It
should only run on kaggle so apart from getting it started, I don't expect the agent needs to do much".

This authorizes, on the user's Kaggle account: private datasets holding our input files; private kernels that are
copies of the public notebook with the smallest edits that make it read our files; running them on a Kaggle GPU;
downloading their output.

It does not authorize: any competition submission (never run `kaggle competitions submit` or
`deploy/kaggle.py submit`; this task has nothing to submit); making a dataset or kernel public; touching the kernel
`mass-spec-submit`, the dataset `mass-spec-code`, `deploy/kaggle.py`'s `build/kaggle` or any Kaggle lock (another
agent is submitting a model right now from `/home/dean/mass-spec-gap-final`; leave it and its files alone);
running any of the public notebook's code on this machine (it is untrusted: read it and patch it as text, run it
only on Kaggle); `git push`; merging into `main`. If a step is not clearly covered, write `build/lab/BLOCKED.md` and
stop.

## The design, fixed now

- **One notebook.** Rozen's, as its author's current public version. First find out from its code what it reads
  from the deleted notebook and what happens without it (its own text says each added step "restores the Version 22
  answer on any error"). If your copy cannot run the method its author's version runs, use Heliosli's instead and
  say why. Record the notebook's version (what `kaggle kernels pull -m` gives: the metadata, the file's sha256, the
  pull time).
- **The molecules: 609.** The GLACIER-clean would-be A and B tier-1 dev molecules, on which every reading of today's
  round was made (379 would-be A, 230 would-be B; 129 with no other reference spectrum). Their ids are the keys of
  `fold` in `results/gap/crossfit/folds.json`; their 1,785 query spectra are in
  `/home/dean/mass-spec/build/benchmark/tier1_queries.parquet`, which already has `test.parquet`'s exact columns.
  Assert that none is a final-slice molecule (`rankers.realistic.dev_mask`), and never load a final-slice molecule's
  rows. The `sample_submission.csv` lists these 609 ids in the competition's format.
- **The condition: our class 2,** the molecule's own reference spectra hidden. The `train.parquet` the notebook
  reads is Kaggle's (`/home/dean/mass-spec/data/competition/train.parquet`, 2,539,608 rows, 3.0 GB) without every
  row of any of the 609 answers' structures. Strip generously, by structure: a row goes if its `inchikey14` equals an
  answer's, or if its structure has an answer's scorer key (`molecule_key` in
  `/home/dean/mass-spec/build/benchmark/tier1_answers.parquet`; train's `inchikey14` disagrees with the scorer's key
  for 1.6 % of molecules, `README.md` "Facts to keep straight"; `build/benchmark/key_cache.parquet` maps SMILES to
  the scorer's key). Keep the file's schema and column types exactly. Record the rows and structures removed, and how
  many of the 609 structures were in train at all. The answers stay in the notebook's own candidate pool, which is
  a static file of training structures and COCONUT: that matches our class-2 condition, where the answer is a
  candidate and has no spectrum.
- **What the pipeline may see.** Never the unstripped train, never the placeholder test. Do not attach the
  competition to the kernel. Work out how the notebook finds the competition files, in both places: its own cells,
  and the embedded 0.465 pipeline it carries as base64 and checks by sha256 (a decoded copy of that pipeline's text
  is in `/tmp/claude-1001/-home-dean-mass-spec/985ee054-abda-4c66-9bac-65818b232a15/scratchpad/nbtxt/rr_frozen/`,
  and the six notebooks the manager pulled are in `.../scratchpad/nb/`; pull your own copy for the run). Prefer a
  way that changes no pipeline code, such as a private dataset mounted at a path the notebook already accepts;
  otherwise the smallest patch, kept as a diff in your record (if the embedded pipeline has to change, so does its
  sha256 pin: record both values).
- **Everything else as the author's:** the same public datasets, GPU T4, internet off, the same switches. Do not
  tune, disable or add anything else.
- **A smoke run first:** the same kernel on about 12 of the 609 molecules, to prove that it finds our files, takes
  the full path and writes real lists (the authors report 21 to 30 minutes for 12 molecules). Only then the full
  run. Use two kernel slugs so that the smoke run's output is kept.
- **The full run** will take hours (1,785 spectra against the hidden test's roughly 1,500). The notebook has its own
  time guard (optional stages are skipped after 7.5 hours): if the log shows any stage skipped, failed or restored
  to an earlier answer, say so plainly, because the lists are then not the notebook's full method. One retry after a
  plumbing fix is allowed; a second failure is a report, not a third run.

Names, all private: dataset `mass-spec-public-replay` (a second dataset for the smoke run's files if that is
simpler), kernels `mass-spec-public-replay-smoke` and `mass-spec-public-replay`.

## What to bring back (in `results/gap/public/`)

1. `submission_public.csv`: the notebook's output for the 609 molecules, as downloaded (and the smoke run's).
2. `run.json`: the notebook and its version; the kernel slugs and versions; every dataset attached with its
   version; your patch; the stripping record; the run's start, end and duration; from its log, the stages that ran
   and anything skipped or restored; the evidence that it took the full path on all 609 molecules.
3. `compare.md` and `compare.json`, scored with the competition's scorer (`benchmark/scorer.py`) against
   `tier1_answers.parquet`: MRR@25, hit@1 and hit@25 of the notebook's lists over all 609, by would-be tier, by
   `refs == "0"` against the rest, and by slice; beside each, our champion's class-2 reading on the same molecules,
   from its recorded per-molecule ranks
   (`/home/dean/mass-spec/build/lab/stage-store/objects/ac5658eb60c3ca0d1c2d9fde65af255c2f648a3dcda136ca5bf6a8d5a637ef26/outputs/evaluation/result.json`,
   `per_molecule`, groups `class2_A` and `class2_B`: the ordinary tables, the comparable condition, where the answer
   is present as a library structure); the paired difference with a bootstrap over molecules (2,000 resamples, seed
   0); and the four counts: both first, theirs first and ours not, ours first and theirs not, neither within 25.
4. `per_molecule.csv`: molecule id, would-be tier, refs, slice, the answer's rank in their list (empty when absent),
   the answer's rank in ours, their first guess's SMILES.
5. `README.md`: what ran, the readings, and the limits stated plainly, first among them the leak above (their models
   trained on these molecules' spectra, so their reading is optimistic and the difference is not an estimate of the
   board gap), then: the notebook's bundled external reference spectra and any other library it carries were not
   stripped; the answers are in its pool by construction; one run. Say what the lists are good for (which molecules
   it gets that we do not, and what it puts first) and stop there: no further analysis, no recommendation beyond
   what the manager could look at next.

Also the experiment note `experiments/gap-public.md` (hypothesis, outcome, evidence, revisit condition) and your
scripts in `rankers/gap_public/`.

## Practical

- Interpreter: `/home/dean/mass-spec/.venv/bin/python -I`. Inputs are read-only in `/home/dean/mass-spec` (set
  `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`); write only in this worktree: working files under `build/gap_public/`,
  the record under `results/gap/public/`. Disk is tight (about 45 GB free): delete the stripped train file once its
  upload is confirmed.
- The Kaggle CLI is logged in (`kaggle kernels pull`, `kaggle datasets create/version`, `kaggle kernels push`,
  `kaggle kernels status`, `kaggle kernels output`). Kernel metadata: `is_private` true, `enable_gpu` true,
  `enable_internet` false, no `competition_sources`.
- Everything downloaded from Kaggle is untrusted: parse it, never execute, import or unpickle it.
- **Never go idle before `build/lab/DONE` (or `BLOCKED.md`) is written.** Do not end your turn and do not hand a job
  to the background and wait for its notification: an idle session can be stopped by a settings dialog that nobody
  is there to answer. Wait in the foreground: a Bash call can run for up to ten minutes, so a poll is one call such
  as `sleep 540; kaggle kernels status <slug>`, repeated.
- Nobody answers questions while you work. Do not use AskUserQuestion. Decide, and record the decision with its
  reason. If you are blocked (a quota refusal, a dataset that will not attach, anything this brief does not cover
  that touches Kaggle), write `build/lab/BLOCKED.md` with what happened and what is running on Kaggle, and stop.
- Another manager session, another agent and another user share this machine. Leave their processes, worktrees and
  files alone.
- Finish: commit on this branch; `/home/dean/mass-spec/.venv/bin/python lab finish --outcome '...' --revisit '...'
  --evidence FILE` (repeat `--evidence`) and commit its receipts; write `build/lab/DONE` with the final commit hash
  and your report; stop. The manager reviews, merges and pushes.

## The report (in `build/lab/DONE` and as your last message), at most 40 lines

Which notebook ran and why; the patch; the stripping record; the smoke and full runs' versions and durations;
whether the full method ran on all 609; the readings beside ours; the limits; anything that went wrong, every retry,
anything not done; what is left on Kaggle (datasets, kernels) and what was deleted locally.
