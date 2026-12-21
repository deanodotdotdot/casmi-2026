# Execution and provenance

Worktree `/home/dean/mass-spec-c3-novel30`, research branch `lab/c3-novel30`.
Definitions and fixed decisions committed as `dbee21b` before comparative reads.
Shared inputs were read from `/home/dean/mass-spec`; their hashes are pinned in
[panel.json](panel.json) and rechecked in [verification.json](verification.json).
No production source or shared data was edited by this round.

Commands run from this worktree with
`MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec` and the interpreter
`/home/dean/mass-spec/.venv/bin/python`:

```sh
python -I rankers/class3_novel30/run.py prepare
python -I rankers/class3_novel30/run.py generate
python -I rankers/class3_novel30/run.py rank
python -I rankers/class3_novel30/run.py read
python -I rankers/class3_novel30/verify.py
python -I rankers/class3_novel30/report.py
python -m pytest -q tests --continue-on-collection-errors
```

The `python` spelling above abbreviates the absolute interpreter, not the system
Python. Private feature payloads, probabilities, job checkpoints and full logs
remain under `build/c3_novel30`. Committed CSVs contain metrics, not structure
payloads. [generation.json](generation.json) pins the generator/runner bytes
actually used; [ranking_run.json](ranking_run.json) pins probabilities/model and
the four-thread numerical setting.

The first read stopped before writing results because the old baseline CSV has no
`inserted` diagnostic column. Its log is preserved as
`build/c3_novel30/logs/read_missing_diagnostic.log`. The reader correction marks
that missing value NaN; unchanged-list RR/slots and all cost measurements still
come from the original baseline. Generation and ranking were not rerun or tuned.
The corrected reader is the only difference in `run.py` from the generation pin.

The first full suite omitted the shared-input environment, causing one missing
peak-twin input failure in addition to the known missing-MoNA collection errors.
The input-dependent test and the 68 new checks then passed together with the
documented input root. A full corrected suite was run before pushing; see
[tests.json](tests.json). `lab doctor --code-only` reported the existing champion
parameter-hash mismatch after opt-in variants were added; no hash was re-blessed.

`experiments/c3-novel30.json` is the lab launcher's legacy baseline descriptor;
the actual experimental methods are the fixed definitions and commands above.
The round was not executed as 30 repeats of that descriptor.
