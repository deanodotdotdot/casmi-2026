#!/usr/bin/env bash
# gap-bag: the five-seed bag (base = seed 0, plus seeds 1 to 4), then the five reads against the shared base arm:
# four "seed s minus seed 0" screens and the bag's. The reads run side by side: they only score tables and
# bootstrap (TreeModel.raw is a single-threaded compiled walk, its bits do not depend on the load).
# Run from the worktree root after run_fits.sh. Do not edit .py or .json sources while it runs: the evaluator
# hashes the working source before and after each read.
set -euo pipefail
export MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec
PY="/home/dean/mass-spec/.venv/bin/python -I"
Q=build/quickscreen
$PY rankers/quickscreen.py bag --out $Q/bag5 --models /home/dean/mass-spec/build/quickscreen/base $Q/seed1 $Q/seed2 $Q/seed3 $Q/seed4
pids=()
for d in seed1 seed2 seed3 seed4 bag5; do
  $PY rankers/quickscreen.py read --out $Q/$d > $Q/$d.read.log 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
