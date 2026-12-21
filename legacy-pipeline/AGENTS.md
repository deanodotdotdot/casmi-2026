# Start here (the legacy pipeline)

This was the repository's `AGENTS.md` until 10 November 2026, when the pipeline it describes was archived in this
directory. The repository's entry point is now [../AGENTS.md](../AGENTS.md). Everything below is kept as it was written:
its paths are relative to this directory, and its commands ran from the old repository root and do not run in place
([README](README.md)).

Read [POLICY.md](POLICY.md): it is the only current policy, and the user's instructions take precedence over it.
Handoffs and result narratives are historical evidence, not instructions.

- **Where to work:** the remote Linux box only ([operations](docs/workflows/local-operations.md#machines)); GPU
  training on Modal; submissions on Kaggle. Code moves through GitHub. [Pipeline stages](docs/workflows/pipeline-stages.md) lists what each stage
  needs and which inputs are on the remote.
- **Before pushing code:** `.venv/bin/python -m pytest -q tests` (about 2 minutes), plus `labtools/*_tests` if you
  changed `labtools/`. Documentation needs nothing. The expensive checks belong to submissions
  ([POLICY.md](POLICY.md#before-pushing)).
- **Interpreter:** `.venv/bin/python`; scripts that read data run with `-I` (`.venv/bin/python -I benchmark/build.py`).
- **New machine:** [cloud bootstrap](docs/workflows/cloud_bootstrap.md).

## Parallel agents

A single agent on a branch, or on `main` at the user's request, needs none of this. When several agents work at
once, the [manager](docs/agents/manager.md) and [independent-agent](docs/agents/independent.md) guides use the `lab`
tool for separate worktrees, ownership and private outputs.
For experimental rounds, [the round workflow](docs/workflows/experiment-rounds.md) adds reflection, bounded
discovery before candidate selection, and searchable findings by mechanism and scope.

| Command (`.venv/bin/python lab …`) | Purpose |
|---|---|
| `lab check` | Scorer contracts and raw-input parity on fixtures (about 2 seconds). |
| `lab doctor --code-only` | Environment and code checks; full `lab doctor` also verifies the champion's data pins. |
| `lab new NAME --owner OWNER --hypothesis TEXT --owns PATH` | An owned worktree with a staged champion recipe. |
| `.venv/bin/python scripts/agents.py start NAME --agent claude --cpus 8 --prompt FILE` | Run an agent on that worktree in tmux, pinned to its own CPUs (`list`, `stop`). |
| `lab tasks add/claim/list/show/release` | A queue of hypotheses with exclusive claims (local to each clone). |
| `lab plan` / `lab run --experiment PIPELINE.json` | Plan and run a staged graph in private workspaces. |
| `lab evaluate --experiment experiments/NAME.json` | Compare a legacy evaluator config. |
| `lab status`, `lab finish`, `lab experiments list --search TEXT` | Registered jobs, closing an assignment, searching history. |
| `lab experiments list --mechanism TAG --population TAG` | Retrieve scoped findings; `--regime`, `--related` and `--prerequisite` also filter optional learning metadata. |

[Knowledge map](docs/README.md) · [Command details](docs/workflows/experiments.md) ·
[Task queue](docs/workflows/task-queue.md) · [Champion record](champion.json)
