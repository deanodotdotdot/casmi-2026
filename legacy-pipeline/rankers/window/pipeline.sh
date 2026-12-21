#!/bin/sh
# results/rankers/window/README.md: one window arm's tables and score tables (table tag TAG) over the 609 GLACIER-clean
# would-be A and B dev molecules, tier 1, classes 1 and 2 of the plain table only (the regrouped tables need
# build/merge/windows_t1_AB.parquet, which the remote does not hold), one job at a time, each stage's log and time under
# build/rankers/TAG/logs/. The windows come from WIN (benchmark/rerank_features.py --window-ppm, --window-ppm-a,
# --fill-ppm, --window-shift-ppm); everything else is the champion's: the ranker final30, S4's order, the scope 300.
#   TAG=wasym WIN="--window-ppm 12.5 --window-ppm-a 12.5 --fill-ppm 12.5 --window-shift-ppm -7.5" \
#       sh rankers/window/pipeline.sh seed tables metrickeys frag2 analogue poolstruct presimulate glacier
# WINDOW_PROCESSES and WINDOW_GLACIER_PROCESSES override the process counts (24 and 6). GLACIER reads and appends the
# remote cache (build/rankers/glacier/sim_cache_remote, the champion's remote tables' cache) on its 4 threads.
set -eu
PY=".venv/bin/python -I"
P=${WINDOW_PROCESSES:-24}
GP=${WINDOW_GLACIER_PROCESSES:-6}
TAG=${TAG:?the table tag}
WIN=${WIN:?the window flags}
IDS=build/rankers/window/molecules.txt
export GLACIER_SIM_CACHE=build/rankers/glacier/sim_cache_remote
LOG=build/rankers/$TAG/logs
mkdir -p $LOG
run() {  # name, command...
  name=$1; shift
  echo "[$(date '+%H:%M:%S')] start $name: $*" >> $LOG/pipeline.log
  s=$(date +%s)
  "$@" > $LOG/${name}.log 2>&1
  echo "[$(date '+%H:%M:%S')] end $name ($(( $(date +%s) - s )) s)" >> $LOG/pipeline.log
}
SC="--top 300 --tag $TAG --processes $P"
score3() {  # scorer, extra flags...: the plain table
  s=$1; shift
  run ${s}_t1 $PY rankers/score.py --scorer $s --tier 1 $SC "$@"
}
for stage in "$@"; do
  case $stage in
    seed)
      run seed $PY rankers/scope.py seed --tag $TAG ;;
    tables)
      run tables_t1 $PY benchmark/rerank_features.py --tiers 1 --top 300 --tag $TAG --molecules $IDS --conditions class1 class2 --no-retier $WIN --processes $P ;;
    metrickeys)
      run metric_keys $PY rankers/scope.py metric-keys --top 300 --tag $TAG --processes $P ;;
    frag2) score3 frag2 ;;
    analogue) score3 analogue ;;
    poolstruct) score3 poolstruct ;;
    presimulate)
      run presimulate $PY rankers/scope.py presimulate --top 300 --glacier-top 100 --tables t1 \
          --molecules $IDS --processes $GP --threads 4 --tag $TAG --sim-cache $GLACIER_SIM_CACHE ;;
    glacier)
      G="--top 300 --tag $TAG --glacier-top 100 --processes 4"
      run glacier_t1 $PY rankers/score.py --scorer glacier --tier 1 $G ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
