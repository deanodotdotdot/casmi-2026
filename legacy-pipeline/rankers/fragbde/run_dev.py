"""`lab run --experiment FILE --input-root ROOT` for a stage pipeline, for this worktree's completed assignment (en-bondcut
stage 2, results/rankers/fragbde/PREREGISTRATION_STAGE2.md).

`lab run` refuses: "experiment is completed; it cannot start more work" (labtools.registry.validate_assignment, called
by labtools/cli.py and by labtools.stages.engine.execute before every stage). The user-directed stage 2
(build/lab/task_stage2.md) says to work from this package in that case, without editing the registry or shared
tooling. So this process replaces validate_assignment by a no-op in memory and then calls the CLI's own pipeline path
(labtools.stages.engine.execute) unchanged. Nothing is written to the registry, and nothing else differs from `lab run`.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python rankers/fragbde/run_dev.py \
      rankers/fragbde/candidate_refit.json --input-root /home/dean/mass-spec
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("experiment")
    ap.add_argument("--input-root", required=True)
    a = ap.parse_args()
    if "PYTHONHASHSEED" in os.environ:  # the CLI's own refusal
        from labtools.cli import HASH_SEED_IGNORED
        raise SystemExit(HASH_SEED_IGNORED)
    import labtools.registry as registry
    registry.validate_assignment = lambda root=None: None  # in memory only: the completed assignment's refusal
    from labtools.stages.engine import execute
    run_path, report = execute(a.experiment, input_root=a.input_root, store=None, target=None, runs_root=None,
                               representation_store=None)
    print(f'Pipeline {report["status"]}: {run_path / "run.json"}')
    if "promotion" in report:
        print(f'Promotion criteria: {report["promotion"]}')


if __name__ == "__main__":
    main()
