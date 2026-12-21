#!/usr/bin/env bash
# The external check of the class-weight set, once, through the stage end to end (pipeline_readings.py --treatment-set),
# as annotated_refit_external.sh, in this checkout
cd "$(dirname "$0")/../../../.."
export OMP_NUM_THREADS=1
S="$(cat /home/dean/mass-spec-exp-combined/build/combined/stores.txt) /home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV /home/dean/mass-spec-exp-annotated-refit/build/glacier/cache/MH_35eV"
F=/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble/cosines_full
SET=$1
.venv/bin/python -I -u pipeline/results/evaluation/scripts/pipeline_readings.py --reuse /home/dean/mass-spec/build/evaluation_runs \
  --datasets casmi2022_transfer casmi2017 --processes 6 \
  --cosines /home/dean/mass-spec/build/evaluation_cosines/sim67 --treatment-set $SET \
  --treatment-cosines /home/dean/mass-spec/build/evaluation_cosines/sim67 $F/sim50 $F/final30 --simulations $S
echo "treatment $SET done $(date +%H:%M:%S)"
