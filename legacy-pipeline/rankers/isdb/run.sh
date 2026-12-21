#!/bin/sh
# isdb's jobs (results/rankers/isdb/README.md), each with the memory watchdog in log-only mode (5 s samples, limits set
# out of reach: the user lifted the process caps, the one-heavy-job rule and the kills on 4 November 2026); each job's
# log, pid and memory trace under build/rankers/isdb/logs/, start and end times in build/rankers/isdb/logs/run.log.
#   sh build/rankers/isdb/run.sh <stage...>      (a copy of rankers/isdb/run.sh; run from the worktree's root)
# Edit rankers/isdb/run.sh only while no copy of it runs (sh reads a script as it goes); run the copy.
# Stages: smoke coverage t1 t1r t1rs t2 t2r casmi coverage_scores report stack compare verdict casmi_read.
set -eu
PY=".venv/bin/python -I"
D=build/rankers/isdb
LOG=$D/logs
MODELS=$D/models
T=12  # XGBoost threads in the stacked run: S1's and P's 12, so that the recipe is P's exactly
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
DEV=build/rankers/regroup/dev_all.txt
OUT=results/rankers/isdb
P=combined3_regroup_top300_poolstruct      # the current recipe (frag2 glacier analogue poolstruct), registered
C=${P}_isdb                                 # the candidate: P's recipe with isdb's columns appended
mkdir -p $LOG $MODELS
job() {  # name, command...: in the background under the watchdog; fails if the command or the watchdog does
  name=$1; shift
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] start $name: $*" >> $LOG/run.log
  s=$(date +%s)
  rm -f $LOG/$name.pid
  "$@" > $LOG/$name.log 2>&1 &
  pid=$!
  echo $pid > $LOG/$name.pid
  $PY rankers/poolprior/memory_watchdog.py --pid-file $LOG/$name.pid --log $LOG/memory_$name.log --limit-gb 100000 --max-python 100000 --interval 5 &
  wpid=$!
  rc=0; wait $pid || rc=$?
  wrc=0; wait $wpid || wrc=$?
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] end $name ($(( $(date +%s) - s )) s) rc=$rc watchdog=$wrc" >> $LOG/run.log
  [ $rc -eq 0 ] && [ $wrc -eq 0 ]
}
for stage in "$@"; do
  case $stage in
    smoke) job smoke $PY rankers/score.py --scorer isdb --tier 1 --top 300 --limit 50 --processes 1 ;;
    coverage) job coverage $PY rankers/isdb/coverage.py ;;
    coverage_scores) job coverage_scores $PY rankers/isdb/coverage.py --scores ;;
    t1) job t1 $PY rankers/score.py --scorer isdb --tier 1 --top 300 --processes 1 ;;
    t1r) job t1r $PY rankers/score.py --scorer isdb --tier 1 --retier --top 300 --processes 1 ;;
    t1rs) job t1rs $PY rankers/score.py --scorer isdb --tier 1 --retier --variant resample --top 300 --processes 1 ;;
    t2) job t2 $PY rankers/score.py --scorer isdb --tier 2 --top 300 --processes 1 ;;
    t2r) job t2r $PY rankers/score.py --scorer isdb --tier 2 --retier --variant resample --top 300 --processes 1 ;;
    casmi) job casmi $PY rankers/score.py --scorer isdb --external casmi --processes 1 ;;
    report) job report $PY rankers/report.py --scorer isdb --primary isdb_cos --keep-ids $DEV --top 300 --label top300_dev ;;
    stack)
      job stack $PY rankers/stack.py --scorers frag2 glacier analogue poolstruct isdb --keep-ids $CLEAN --top 300 --max-rounds 800 \
          --threads $T --retier-train resample --retier-weight-share 0.20 --label $C --export --oof-dir $D
      mv predict/rerank_model_$C.json predict/rerank_model_$C.xgb.json $MODELS/ ;;
    compare) job compare $PY rankers/scope.py compare --pair $C 300 $P 300 --model $C=$MODELS/rerank_model_$C.json \
        --oof $C=$D/oof_$C.parquet --oof $P=build/rankers/poolprior/oof_$P.parquet --no-rule --name compare_p --out-dir $OUT ;;
    verdict) job verdict $PY rankers/frag3/verdict.py --compare $OUT/compare_p.json --pair "$C@top300 - $P@top300" --out $OUT/verdict.json ;;
    casmi_read) job casmi_read $PY rankers/casmidiag/read_casmi.py --models $C --model $C=$MODELS/rerank_model_$C.json --name isdb_read \
        --log "isdb (rankers-isdb): P (combined3_regroup_top300_poolstruct) + isdb, stacked on P's recipe, read against P's and S1's served reads; the rule: results/rankers/isdb/README.md" ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
