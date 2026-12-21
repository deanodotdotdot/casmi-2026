#!/usr/bin/env bash
# gap-bag: four reseeded quick fits of the champion recipe (seeds 1 to 4; the shared base arm is seed 0),
# one after another, at the base arm's 720 rounds and 8 threads. Run from the worktree root.
set -euo pipefail
export MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec
PY="/home/dean/mass-spec/.venv/bin/python -I"
for s in 1 2 3 4; do
  $PY rankers/quickscreen.py fit --out build/quickscreen/seed$s --seed $s
done
