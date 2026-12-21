#!/bin/sh
# Phase 2 of results/rankers/scope/README.md: the tables, the score tables and the stacked runs at scope N (S4's first N)
# with GLACIER's scope G, one job at a time, each stage's log and time under build/rankers/scope/logs/.
#   sh rankers/scope_phase2.sh <N> <G> <stage...>      (run from the worktree's root)
# Edit this file only while no copy of it runs: sh reads a script as it goes.
# Stages: tables t1resample metrickeys frag2 frag2folds analogue t1resample_scores presimulate glacier stack
set -eu
N=${1:?N}; G=${2:?G}; shift 2
PY=".venv/bin/python -I"
P=12
export PYTHON_CPU_COUNT=$P GLACIER_SIM_CACHE=build/rankers/scope/sim_cache  # GLACIER on its 4 threads: 12 are slower (measure.json)
LOG=build/rankers/scope/logs
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
mkdir -p $LOG
run() {  # name, command...
  name=$1; shift
  echo "[$(date '+%H:%M:%S')] start $name: $*" >> $LOG/phase2_N${N}.log
  s=$(date +%s)
  "$@" > $LOG/${name}_N${N}.log 2>&1
  echo "[$(date '+%H:%M:%S')] end $name ($(( $(date +%s) - s )) s)" >> $LOG/phase2_N${N}.log
}
for stage in "$@"; do
  case $stage in
    tables)
      run tables_t1 $PY benchmark/rerank_features.py --tiers 1 --top $N --processes $P
      run tables_t2 $PY benchmark/rerank_features.py --tiers 2 --top $N --processes $P
      run tables_t2_resample $PY benchmark/rerank_features.py --tiers 2 --top $N --retier-all resample --processes $P ;;
    t1resample)
      run tables_t1_resample $PY benchmark/rerank_features.py --tiers 1 --top $N --t1-resample --processes $P ;;
    metrickeys)
      run metric_keys $PY rankers/scope.py metric-keys --top $N --processes $P ;;
    frag2)
      run frag2_t1 $PY rankers/score.py --scorer frag2 --tier 1 --top $N --processes $P
      run frag2_t1r $PY rankers/score.py --scorer frag2 --tier 1 --retier --top $N --processes $P
      run frag2_t2 $PY rankers/score.py --scorer frag2 --tier 2 --top $N --processes $P
      run frag2_t2r $PY rankers/score.py --scorer frag2 --tier 2 --retier --variant resample --top $N --processes $P ;;
    t1resample_scores)
      run frag2_t1rs $PY rankers/score.py --scorer frag2 --tier 1 --retier --variant resample --top $N --processes $P
      run analogue_t1rs $PY rankers/score.py --scorer analogue --tier 1 --retier --variant resample --top $N --processes $P ;;
    presimulate)
      run presimulate $PY rankers/scope.py presimulate --top $N --glacier-top $G --tables t1_retier t1_retier_resample t2_retier_resample t2 t1 \
          --molecules $CLEAN --processes 3 --threads 4 ;;
    frag2folds)
      for k in 0 1 2 3 4; do
        run frag2_t2_fold$k $PY rankers/score.py --scorer frag2 --tier 2 --top $N --fold $k --processes $P
        run frag2_t2r_fold$k $PY rankers/score.py --scorer frag2 --tier 2 --retier --variant resample --top $N --fold $k --processes $P
      done ;;
    analogue)
      run analogue_t1 $PY rankers/score.py --scorer analogue --tier 1 --top $N --processes $P
      run analogue_t1r $PY rankers/score.py --scorer analogue --tier 1 --retier --top $N --processes $P
      run analogue_t2 $PY rankers/score.py --scorer analogue --tier 2 --top $N --processes $P
      run analogue_t2r $PY rankers/score.py --scorer analogue --tier 2 --retier --variant resample --top $N --processes $P ;;
    glacier)
      run glacier_t1r $PY rankers/score.py --scorer glacier --tier 1 --retier --top $N --glacier-top $G --processes 4
      run glacier_t2r $PY rankers/score.py --scorer glacier --tier 2 --retier --variant resample --top $N --glacier-top $G --molecules $CLEAN --processes 4
      run glacier_t2 $PY rankers/score.py --scorer glacier --tier 2 --top $N --glacier-top $G --molecules $CLEAN --processes 4
      run glacier_t1rs $PY rankers/score.py --scorer glacier --tier 1 --retier --variant resample --top $N --glacier-top $G --processes 4
      run glacier_t1 $PY rankers/score.py --scorer glacier --tier 1 --top $N --glacier-top $G --processes 4 ;;
    stack)
      run stack_plain $PY rankers/stack.py --scorers frag2 glacier analogue --keep-ids $CLEAN --top $N --max-rounds 800 --threads $P \
          --retier-eval resample --label combined3_top$N --export
      run stack_regroup $PY rankers/stack.py --scorers frag2 glacier analogue --keep-ids $CLEAN --top $N --max-rounds 800 --threads $P \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top$N --export ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
