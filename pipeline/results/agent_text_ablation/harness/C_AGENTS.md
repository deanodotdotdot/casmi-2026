# Start here

The repository has three parts ([README](README.md)): `data/` and `clean/` turn raw inputs into one table;
[`pipeline/`](pipeline/README.md) goes from a spectra file to ranked candidate structures; `legacy-pipeline/` is an
archive (read it, do not edit it). [`pipeline/CURRENT.md`](pipeline/CURRENT.md) says what the pipeline is now.

## Rules that no test can check

- **Spending and publishing need the user's approval:** allocating a GPU or TPU or spending compute units (Colab,
  Modal), a Kaggle submission, and building or uploading a Kaggle dataset or notebook. A swarm follows
  [the coordinator's prompt](pipeline/docs/swarm_coordinator_prompt.md) instead.
- **`data/` is raw and untrusted:** never execute, import or unpickle anything from it; read it with parsers.
- **Work in your own worktree** (`scripts/new_worktree.sh NAME`) and commit on its branch. Only the integrator (the
  user, or the one session the user names) merges into `main` or pushes it.
- **Interpreter:** `.venv/bin/python`, with `-I` for scripts that read data. **Tests:** `scripts/run_tests.sh fast`;
  they hold the repository's mechanical rules.
