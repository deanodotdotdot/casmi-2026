#!/bin/sh
# frag3's builds (results/rankers/frag3/README.md), one job at a time, each stage's log and time under build/rankers/frag3/logs/.
#   sh build/rankers/frag3/run.sh <stage...>      (a copy of rankers/frag3/run.sh; run from the worktree's root)
# Edit rankers/frag3/run.sh only while no copy of it runs (sh reads a script as it goes); run the copy.
# Stages: losses cost t1 t1r t1rs t2 t2r folds foldcheck report stack control; the second iteration: tables_ar stack_r stack_a control2
set -eu
PY=".venv/bin/python -I"
P=6
export GLACIER_SIM_CACHE=build/rankers/frag3/sim_cache  # (PYTHON_CPU_COUNT is ignored by this venv's Python 3.12: every worker count is an argument)
LOG=build/rankers/frag3/logs
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
DEV=build/rankers/regroup/dev_all.txt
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
    losses) run losses $PY rankers/frag3/losses.py --tier 2 --fit --all-folds --processes $P ;;
    cost) run cost $PY rankers/frag3/cost.py --processes 4 --out results/rankers/frag3/cost.json ;;
    t1) run frag3_t1 $PY rankers/score.py --scorer frag3 --tier 1 --top 300 --processes $P ;;
    t1r) run frag3_t1r $PY rankers/score.py --scorer frag3 --tier 1 --retier --top 300 --processes $P ;;
    t1rs) run frag3_t1rs $PY rankers/score.py --scorer frag3 --tier 1 --retier --variant resample --top 300 --processes $P ;;
    t2) run frag3_t2 $PY rankers/score.py --scorer frag3 --tier 2 --top 300 --processes $P ;;
    t2r) run frag3_t2r $PY rankers/score.py --scorer frag3 --tier 2 --retier --variant resample --top 300 --processes $P ;;
    folds)
      for k in 0 1 2 3 4; do
        run frag3_t2_fold$k $PY rankers/score.py --scorer frag3 --tier 2 --top 300 --fold $k --processes $P
        run frag3_t2r_fold$k $PY rankers/score.py --scorer frag3 --tier 2 --retier --variant resample --top 300 --fold $k --processes $P
      done ;;
    foldcheck) run foldcheck $PY rankers/folds.py check --scorer frag3 --top 300 ;;
    report) run report $PY rankers/report.py --scorer frag3 --primary frag3_weighted --keep-ids $DEV --top 300 --label top300_dev ;;
    stack) run stack $PY rankers/stack.py --scorers frag2 glacier analogue frag3 --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $P \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_frag3 --export --oof-dir build/rankers/frag3 ;;
    control) run control $PY rankers/stack.py --scorers frag2 glacier analogue --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $P \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_t6 --export --oof-dir build/rankers/frag3 ;;
    # the second iteration (results/rankers/frag3/README.md): the frag3a and frag3r score tables and the two candidates
    tables_ar)  # (the loop variable is not `s`: run() uses `s` for its clock)
      for sc in frag3a frag3r; do
        B=build/rankers/$sc
        [ -e $B/scores_t1_top300.parquet ] || run ${sc}_t1 $PY rankers/score.py --scorer $sc --tier 1 --top 300 --processes $P
        [ -e $B/scores_t1_retier_top300.parquet ] || run ${sc}_t1r $PY rankers/score.py --scorer $sc --tier 1 --retier --top 300 --processes $P
        [ -e $B/scores_t1_retier_resample_top300.parquet ] || run ${sc}_t1rs $PY rankers/score.py --scorer $sc --tier 1 --retier --variant resample --top 300 --processes $P
        [ -e $B/scores_t2_top300.parquet ] || run ${sc}_t2 $PY rankers/score.py --scorer $sc --tier 2 --top 300 --processes $P
        [ -e $B/scores_t2_retier_resample_top300.parquet ] || run ${sc}_t2r $PY rankers/score.py --scorer $sc --tier 2 --retier --variant resample --top 300 --processes $P
        for k in 0 1 2 3 4; do
          [ -e $B/scores_t2_top300_fold$k.parquet ] || run ${sc}_t2_fold$k $PY rankers/score.py --scorer $sc --tier 2 --top 300 --fold $k --processes $P
          [ -e $B/scores_t2_retier_resample_top300_fold$k.parquet ] || run ${sc}_t2r_fold$k $PY rankers/score.py --scorer $sc --tier 2 --retier --variant resample --top 300 --fold $k --processes $P
        done
        run ${sc}_foldcheck $PY rankers/folds.py check --scorer $sc --top 300
      done ;;
    stack_r) run stack_r $PY rankers/stack.py --scorers glacier analogue frag3r --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $P \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_frag3r --export --oof-dir build/rankers/frag3 ;;
    stack_a) run stack_a $PY rankers/stack.py --scorers frag2 glacier analogue frag3a --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $P \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_frag3a --export --oof-dir build/rankers/frag3 ;;
    control2) run control2 $PY rankers/stack.py --scorers frag2 glacier analogue --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $P \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_t6_i2 --export --oof-dir build/rankers/frag3 ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
