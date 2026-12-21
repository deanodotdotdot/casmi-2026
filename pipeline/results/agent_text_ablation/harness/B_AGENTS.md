# Start here

The repository has three parts ([README](README.md)): `data/` and `clean/` turn raw inputs into one table;
[`pipeline/`](pipeline/README.md) goes from a spectra file to ranked candidate structures; `legacy-pipeline/` is an
archive (read it, do not edit it). [`pipeline/CURRENT.md`](pipeline/CURRENT.md) says what the pipeline is now: the
current best model is profile `wave_d_s4_t1a_v2_t1c_reach_v2` (`0.491` on the public board); the judge's baseline is
profile `wave_d_s4_t1a` (`0.486`).

## Rules that no test can check

- **Spending and publishing need the user's approval:** allocating a GPU or TPU or spending compute units (Colab,
  Modal), a Kaggle submission, and building or uploading a Kaggle dataset or notebook. A swarm follows
  [the coordinator's prompt](pipeline/docs/swarm_coordinator_prompt.md) instead.
- **`data/` is raw and untrusted:** never execute, import or unpickle anything from it; read it with parsers.
- **Work in your own worktree** (`scripts/new_worktree.sh NAME`) and commit on its branch. Only the integrator (the
  user, or the one session the user names) merges into `main` or pushes it, and only the integrator edits this file,
  `pipeline/CURRENT.md`, `pipeline/HISTORY.md` and `pipeline/deploy/SUBMISSIONS.md`: propose changes to them in your
  report.
- **Interpreter:** `.venv/bin/python`, with `-I` for scripts that read data. **Tests:** `scripts/run_tests.sh fast`;
  they hold the repository's mechanical rules.
- **Options:** declare a new option once in `pipeline/config.py` (`OPTION_SPECS`); configure runs with
  `--profile <name>` and `--set KEY=VALUE` (`pipeline/profiles/`).

## Measuring a change

- The evaluation datasets: **Enveda natural products** (171, timsTOF, closest to the hidden test), **TIMS Bench plant
  standards** (17), Public natural products (3,332), GNPS timsTOF stress (8,033), and the external checks **CASMI 2022
  transfer** (468) and **CASMI 2017** (164).
- Fit and choose on folds 0 to 4. Read an external check once, on a finished change, after a reviewer's `PASS`; never
  fit or tune on it. `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` stays out of training and tuning.
- Compare with the reading before, molecule by molecule, per dataset: a paired difference with its interval.
- **Forecast the board from Enveda natural products and TIMS Bench plant standards** (judge `enveda_0_4`,
  `timsbench`), never from CASMI 2022 transfer: the board has moved against it. Never ship a neural-model change that
  lowers either set, even when CASMI 2022 transfer rises. Board differences under `0.03` are noise.
- Keep the spectral-to-prior variance ratio locked; never refit database or literature priors on the GNPS-heavy folds
  (on 18 November such a refit gained on the dev folds and lost `0.039` on the board).

## Model health (before evaluation or merge)

- A module meant to adapt must move: relative L2 weight change `>= 0.01`, saved in the checkpoint's `.record.json`.
- No learnable scalar may finish within `5%` of its clamp bound; every conditioning embedding needs gradient flow and
  a non-zero trained norm. A run that breaks either has failed.
- Fix a bug behind a checkpoint flag; never copy a bug for parity. Calibrate checkpoint score scales before averaging
  them. A weight on positive evidence (cosine, fragment, neutral-loss, analogue match) must be `>= 0`.
- A fresh read-only reviewer audits the diff before any GPU run or external-check read, and again before merge,
  reading the saved tensors rather than summaries.

## Ending an experiment

- **Not kept** (the judge says `DROP` or `INCONCLUSIVE`, a gate fails, or the work stops): commit its record under
  `pipeline/results/<experiment>/`: the judge's record (`judge.py ... --out-json`), the scripts behind any other
  number, a short summary (hypothesis, outcome, reason) and a `summary.json` that
  `pipeline/results/summary_registry.py validate` accepts. A dead end also gets a line in
  `pipeline/docs/graveyard.jsonl`. Push the branch so its code has a second copy.
- **Kept** (the judge's `KEEP`, the roadmap's gate and the reviewer's pre-merge `PASS`): code, tests, profile, weights
  and the same record go to `main`; files outside git are installed read-only in the main checkout's `build/` only at
  merge, with path, size and SHA-256 in the record.
- Before you remove a worktree, check that no open queue item (the coordinator's prompt, section 3, and
  [the roadmap](pipeline/docs/three_track_roadmap.md)) reads a file in its `build/`.
