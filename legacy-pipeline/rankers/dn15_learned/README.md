# Learned structural completion (DN15)

Three independent, preregistered proposal mechanisms share a clean COCONUT corpus: matched-pair transitions, attachment-context masked completion, and scaffold-conditioned two-site composition. This package is an experiment harness; it changes no serving interfaces. Settings and fallback conditions are frozen in [DECISIONS.md](../../results/dn15/learned/DECISIONS.md).

`chemistry.py` extracts mass-conserving masked fragments and reconstructs graphs. `model.py` fits sparse conditional counts. `generate.py` receives only mass, visible `Relative` records and those counts. `run.py prepare` strips evaluation-only fields from the historical jobs; generation files contain no answer labels. `run.py coverage`, `score.py`, `report.py` and `verify.py` own evaluation, including exact competition-key **and composition** labels.

The learned corpus excludes all frozen keys/aliases and every measured-library identity, using recomputed metric keys and plain keys. The visible-parent masks come unchanged from the pinned round10 tables. The historical encoder is used only for conditional frozen ranking, with its inherited alias-negative exposure caveat and a fixed conservative reporting subset.

Use `/home/dean/mass-spec/.venv/bin/python`, `-I` for data scripts, and `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`. The launcher affinity supplies the worker count; do not add smaller worker/thread overrides. Torch ranking pins four threads for numerical parity. No local GPU, external checkpoint or new source is used.

On a fresh private worktree, the main stages are:

```sh
export MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec
/home/dean/mass-spec/.venv/bin/python -I rankers/dn15_learned/run.py prepare
/home/dean/mass-spec/.venv/bin/python -I rankers/dn15_learned/train.py
/home/dean/mass-spec/.venv/bin/python -I rankers/dn15_learned/run.py generate --arm mass_feasible
/home/dean/mass-spec/.venv/bin/python -I rankers/dn15_learned/run.py coverage --arm mass_feasible
```

For each arm, read the manager update first, then run `run.py generate --arm NAME` and `run.py coverage --arm NAME`. If raw or capped exact/radius reach increases, run `score.py features`, `score.py rank`, and `score.py select`, each with `--arm mass_feasible` once for control parity, then the same stages with `--arm NAME`. If neither reach measure increases, scoring/cost stay explicitly unmeasured. Finish the arm with `report.py --arm NAME`. After all three, run `verify.py` and `report.py` without an arm, and the required test suite. Every entry script has a main guard; workers receive narrow jobs and load larger fitted artifacts only in their initializer.

Generation checkpoints and fitted JSON are private under `build/dn15_learned`; concise evidence lives under `results/dn15/learned`. Completed evidence is never overwritten. Source/input pins prevent silently resuming changed producers. The two pre-read plumbing/representation failures are preserved separately; the supported generic-scaffold backoff was tested on the actual iron complex, and the entire corpus extraction restarted under corrected pins. `train.py --fallback` is reserved for the predeclared smaller-corpus runtime fallback, not a null result.

During the first arm, the external round10 worktree disappeared. `recovered.py` provides a read-only path resolver for copies in this worktree's `build/dn15_learned/recovered_round10`; every redirected file must match its **original** `panel.json` hash before its first read in each process. It leaves the generation and scoring source bytes and logical paths unchanged, and rejects unpinned reads and all writes to historical paths. Use `python -I rankers/dn15_learned/recovered.py run ...` (or `score`, `report`, `verify`) for the same stages after recovery. Recovery manifests and the failed coverage log are preserved in the results directory. This is path recovery, not a changed baseline or a new experimental arm.

At closure, run `python -I rankers/dn15_learned/audit_sources.py` after `verify.py`. It checks each original stage source manifest against immutable Git blobs and unchanged current learned-producer bytes, identifies the separately pinned recovery launcher, and records the control's unused pre-correction learned modules explicitly. It never amends an old stage manifest.

Run `audit_budgets.py` before final verification to disclose the existing raw-stop bookkeeping: it sums accumulated and provisional per-parent SMILES counts before merging their overlap. The distinct-raw upper bound remains 4,800, but search can stop below it. The audit reports early raw stops, distinct counts, and new-key cap underfill without changing proposals or retuning the search. The pre-L2-read disclosure is `results/dn15/learned/raw_budget_accounting_note.json`.
