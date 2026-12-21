#!/bin/sh
# glacier2's score tables and stacked runs at the submitted scope (results/rankers/glacier2/README.md), one job at a time,
# each stage's log and time under build/rankers/glacier2/logs/. Run a copy (sh reads a script as it goes):
#   cp rankers/glacier2/run.sh build/rankers/glacier2/run.sh && sh build/rankers/glacier2/run.sh <stage...>   (from the worktree's root)
# Stages: scores stack
set -eu
PY=".venv/bin/python -I"
export PYTHON_CPU_COUNT=6
unset GLACIER_SIM_CACHE  # GLACIER's default cache, which glacier2 shares with glacier
LOG=build/rankers/glacier2/logs
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
COMMON="--keep-ids $CLEAN --top 300 --max-rounds 800 --retier-train resample --retier-weight-share 0.20 --threads 6 --oof-dir build/rankers/glacier2 --export"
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
    scores)
      run score_t1r $PY rankers/score.py --scorer glacier2 --tier 1 --retier --top 300 --glacier-top 100 --processes 4
      run score_t1rs $PY rankers/score.py --scorer glacier2 --tier 1 --retier --variant resample --top 300 --glacier-top 100 --processes 4
      run score_t2r $PY rankers/score.py --scorer glacier2 --tier 2 --retier --variant resample --top 300 --glacier-top 100 --molecules $CLEAN --processes 4
      run score_t2 $PY rankers/score.py --scorer glacier2 --tier 2 --top 300 --glacier-top 100 --molecules $CLEAN --processes 4
      run score_t1 $PY rankers/score.py --scorer glacier2 --tier 1 --top 300 --glacier-top 100 --processes 4 ;;
    stack)
      run stack_i $PY rankers/stack.py --scorers frag2 glacier analogue glacier2 $COMMON --label combined3_regroup_top300_glacier2
      run stack_ii $PY rankers/stack.py --scorers frag2 glacier2 analogue $COMMON --label combined3_regroup_top300_glacier2r
      run stack_control $PY rankers/stack.py --scorers frag2 glacier analogue $COMMON --label combined3_regroup_top300_t6 ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
