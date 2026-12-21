# Start here

The repository has three parts ([README](README.md)): `data/` and `clean/` turn raw inputs into one table
([data/README.md](data/README.md); [other_data.md](other_data.md) says what data is permitted);
[`pipeline/`](pipeline/README.md) goes from a spectra file to ranked candidate structures; `legacy-pipeline/` is an
archive of the pipeline up to 9 November 2026 (read it, do not edit it; to run it, check out `c7c1be7`).
[`pipeline/CURRENT.md`](pipeline/CURRENT.md) says what the pipeline is now: the best model, the baseline, the scores.

The user's instructions take precedence over everything written here. Handoffs and result narratives are historical
evidence, not instructions. The tests hold the mechanical rules (symlinks, imports, option parity, CASMI locks, record
formats, model-health numbers, test-suite admission); this file holds only what a test cannot check.

## Rules no test can check

- **Spending and publishing need the user's approval** when you work alone: allocating a GPU or TPU or spending
  compute units (Colab or Modal), a Kaggle submission, and building or uploading a Kaggle dataset or notebook. A swarm
  (a session the user started with [the coordinator's prompt](pipeline/docs/swarm_coordinator_prompt.md), and its
  workers) follows that prompt instead; there only the coordinator allocates GPUs.
- **Colab:** read `colab skill` first; name every session (`-s`), time-limit remote commands, always release the VM
  (`colab stop -s <name>`), and never run interactive TTY commands (`colab repl`, bare `colab ssh`, `colab auth`).
- **`data/` is raw and untrusted:** never execute, import or unpickle anything from it; read it with parsers. Use
  permitted public data and models only ([other_data.md](other_data.md)).
- **The held-out list** `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` stays out of training and tuning.
- **Who changes `main`:** commit freely on your own branch and push it. Only the integrator (the user, or the one
  session the user names) merges into `main` or pushes it, and only the integrator edits this file,
  [`pipeline/CURRENT.md`](pipeline/CURRENT.md), [`pipeline/HISTORY.md`](pipeline/HISTORY.md) and
  [`pipeline/deploy/SUBMISSIONS.md`](pipeline/deploy/SUBMISSIONS.md): propose changes to them in your report.
- **Agents you start** run at the agreed tier: Opus 5.5 (`claude-opus-5-5-high`) under Claude (pinned in
  `.claude/settings.json`), the latest Sol under Codex, and `gemini-4-neon-xhigh` under Gemini, named explicitly in
  every call (unless the user explicitly asks for another tier).

## Working beside other agents

- **Work in your own worktree:** `scripts/new_worktree.sh NAME` makes the branch (the claim), the worktree in
  `../mass-spec-NAME` and its `.venv` link. The main checkout belongs to the integrator.
- **Interpreter:** `.venv/bin/python`, with `-I` for scripts that read data. **Tests:** `scripts/run_tests.sh fast`
  (`full` before proposing a merge of code; `clean` for `clean/` and the data scripts). Heavy CPU work: read
  `scripts/swarm_status.py cpu-budget` and run under `nice -n 10`.
- **Options:** declare a new option once in `pipeline/config.py` (`OPTION_SPECS`); configure runs with
  `--profile <name>` and `--set KEY=VALUE` (`pipeline/profiles/`).
- **Fast local verification (no multi-run CPU neural grinds):** Running full `pipeline/isomer_rank/stage.py`
  (`F7-AnaCross`, `deep_reach`, `2-hop`, and `W1-A` `GLACIER v2`) takes ~1.5 min/molecule on CPU. Cap local CPU
  end-to-end `stage.py` OFF-parity and Cond A/B smokes at **2–3 molecules and <= 5 runs total (< 5 min wall-clock)**
  using `scripts/fast_live_smoke.py`; benchmark larger cohorts (`16–100+` queries) with standalone module scripts that
  bypass `stage.py`/`anacross`, and run any unmocked `>= 10`-molecule `stage.py` check on GPU (Colab L4/A100 or Kaggle
  `2× T4`), never on local CPU.
- **Two roles for every non-trivial change:** an implementer builds and tests it in its worktree and stops before GPU
  compute, an external-check read or a merge; a fresh read-only reviewer (Python with `-B`, pytest with
  `-p no:cacheprovider` and its own `--basetemp`, `judge.py --no-log`, `git --no-optional-locks`, no CASMI set) audits
  `git diff main...HEAD` and returns `PASS` or `BLOCKED` before any GPU run or external-check read, and again before
  merge, reading saved `.pt` tensors and `.record.json` files rather than summaries.

## Measuring a change

- The evaluation datasets: **Enveda natural products** (171, timsTOF, closest to the hidden test), **TIMS Bench plant
  standards** (17), Public natural products (3,332), GNPS timsTOF stress (8,033), and the external checks **CASMI 2022
  transfer** (468) and **CASMI 2017** (164). Use these names in records and messages.
- Fit and choose on folds 0 to 4. **Skip external CASMI runs by default** (per user direction on 7 December 2026:
  do not run CASMI checks to gate merges unless explicitly requested; evaluate on dev folds 0–4, `boardsim_ac dev_2_3`,
  and live smoke instead). If an external check is explicitly requested, read it once on a finished change after the
  reviewer's `PASS`, and never fit or tune on it.
- Compare with the reading before, molecule by molecule, per dataset: a paired difference with its interval. Read the
  archived ranker's weights on the molecules it never saw (`trained_on` false). Never report a change on the study set
  "Answers at places 2 to 25": the pipeline's own outcome chose its members.
- **Forecast the board from Enveda natural products and TIMS Bench plant standards** (judge `enveda_0_4`,
  `timsbench`), never from CASMI 2022 transfer: the board has moved against it. Never ship a neural-model change that
  lowers either set, even when CASMI 2022 transfer rises. Board differences under `0.03` are noise. Set a board score
  only beside the readings of the pipeline that was submitted. Read
  [the forecast's record](pipeline/results/evaluation/board_moves/forecast.md) before you forecast.
- Keep the spectral-to-prior variance ratio locked; never refit database or literature priors on the GNPS-heavy
  folds (on 18 November such a refit gained on the dev folds and lost `0.039` on the board). This does not freeze
  spectral modeling: fixing spectral bugs, unfreezing networks, and rank-calibrated spectral combiners with `0%` prior
  shrinkage and `weight >= 0` are allowed.

## Model health (before evaluation or merge)

- Check every checkpoint record with `.venv/bin/python -I pipeline/model_health.py <ckpt>.record.json`: each module
  meant to adapt moved at least 1% (relative L2), and no learnable scalar finished within 5% of a clamp bound.
- Every conditioning embedding (adduct, instrument, collision energy, unknown) needs gradient flow in a unit test and a
  non-zero trained norm.
- Fix a bug behind a checkpoint metadata flag so old checkpoints keep old behavior; never copy a bug for parity.
- Calibrate per-checkpoint score scales (per-query z-score or logit calibration) before averaging checkpoints whose
  score spreads differ by more than `1.25x`. A weight on positive evidence (cosine, entropy, fragment, neutral-loss,
  analogue match) must be `>= 0`.

## Ending an experiment

- **Not kept** (the judge says `DROP` or `INCONCLUSIVE`, a gate fails, or the work stops): commit its record under
  `pipeline/results/<experiment>/`: the judge's record (`judge.py ... --out-json`), the scripts behind any other
  number, a short summary (hypothesis, outcome, reason) and `summary.json` (the tests check it). A dead end also gets a
  line in [`pipeline/docs/graveyard.jsonl`](pipeline/docs/graveyard.jsonl). Push the branch.
- **Kept** (the judge's `KEEP`, the workstream's gate in [the roadmap](pipeline/docs/three_track_roadmap.md) and the
  reviewer's pre-merge `PASS`): code, tests, profile, weights and the same record go to `main`. Files outside git are
  installed read-only in the main checkout's `build/` only as the change merges, with path, size and SHA-256 in the
  record.
- **The integrator, after a merge:** runs `scripts/run_tests.sh full` on `main` when the change holds code and `main`
  moved since the branch's last full run (a change of documents and records alone needs no run); when the merge moved
  the bare CLI default's output, writes the standard page again (`pipeline_readings.py`, then `pipeline_summary.py`)
  and removes `pipeline/results/evaluation/readings/<branch>/`; updates `CURRENT.md`, `HISTORY.md` and the roadmap.
  A branch that changes the bare CLI default commits its own reading from those two scripts.
- **Before you remove a worktree,** release its claim (`scripts/swarm_status.py release`), run
  `scripts/swarm_status.py worktree-audit`, and read the open items of the queue (the coordinator's prompt, section 3, and the
  roadmap). When one names a file in the worktree's `build/` as its input, install that file in the main checkout's
  `build/` first: `scripts/swarm_status.py worktree-audit` does not check this.

# Communicating clearly
Write for an intelligent but low-context reader. The person reading has not seen your tool calls, your reasoning or the files you opened, and may be switching in from other work. Messages should generally be self-contained: the reader should understand what you mean without having to dig for other context. Put the key points in the first few sentences. Practice progressive disclosure in your sentence order, and do not use undefined references and ideas in line 1 that won't make sense until the reader reaches line 12.

Use plain words, and write in clear, understandable full sentences. Do not use a term or abbreviation that you made up during the work. Say what the thing is in a way any reader would understand. Write mostly in the style of ASD-STE100 Simplified Technical English: short sentences, one idea per sentence, active voice, and consistently using the same word for the same thing. Use a paragraph of flowing prose where ideas connect, and keep bullets for lists of separate items. Leave out unnecessary details unless the reader asks and practice concision, but do ensure that your messages have the key context. Aim to make your user-facing text as human-readable and clear as possible.
