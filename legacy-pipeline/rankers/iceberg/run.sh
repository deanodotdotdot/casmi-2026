#!/bin/sh
# ICEBERG's score tables at the submitted scope (S4's first 300 keys, GLACIER's G 100 for the agreement column, ICEBERG's
# own G) and the stacked runs of results/rankers/iceberg/README.md, one job at a time, each stage's log and time under
# build/rankers/iceberg/logs/. Run a copy (sh reads a script as it goes): cp rankers/iceberg/run.sh build/rankers/iceberg/run.sh
#   sh build/rankers/iceberg/run.sh <G> <stage...>      (from the worktree's root; stages: tables stack control)
set -eu
G=${1:?G}; shift
PY=".venv/bin/python -I"
P=6
export PYTHON_CPU_COUNT=$P ICEBERG_MAX_WORKERS=$P
LOG=build/rankers/iceberg/logs
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
mkdir -p $LOG
run() {  # name, command...
  name=$1; shift
  echo "[$(date '+%H:%M:%S')] start $name: $*" >> $LOG/run.log
  s=$(date +%s)
  "$@" > $LOG/${name}.log 2>&1
  echo "[$(date '+%H:%M:%S')] end $name ($(( $(date +%s) - s )) s)" >> $LOG/run.log
}
for stage in "$@"; do
  case $stage in
    tables)
      run iceberg_t1r $PY rankers/score.py --scorer iceberg --tier 1 --retier --top 300 --glacier-top 100 --iceberg-top $G --processes $P
      run iceberg_t1rs $PY rankers/score.py --scorer iceberg --tier 1 --retier --variant resample --top 300 --glacier-top 100 --iceberg-top $G --processes $P
      run iceberg_t2r $PY rankers/score.py --scorer iceberg --tier 2 --retier --variant resample --top 300 --glacier-top 100 --iceberg-top $G --molecules $CLEAN --processes $P
      run iceberg_t2 $PY rankers/score.py --scorer iceberg --tier 2 --top 300 --glacier-top 100 --iceberg-top $G --molecules $CLEAN --processes $P
      run iceberg_t1 $PY rankers/score.py --scorer iceberg --tier 1 --top 300 --glacier-top 100 --iceberg-top $G --processes $P ;;
    stack)
      run stack_iceberg $PY rankers/stack.py --scorers frag2 glacier analogue iceberg --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $P \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_iceberg --export --oof-dir build/rankers/iceberg ;;
    control)
      run stack_control $PY rankers/stack.py --scorers frag2 glacier analogue --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $P \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_t6 --export --oof-dir build/rankers/iceberg ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
