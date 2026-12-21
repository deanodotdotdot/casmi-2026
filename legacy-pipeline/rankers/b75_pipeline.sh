#!/bin/sh
# results/rankers/b75/README.md: S1's tables, score tables and stacked runs rebuilt on the ranker final30B75 (table tag
# b75), one job at a time, each stage's log and time under build/rankers/b75/logs/.
#   sh rankers/b75_pipeline.sh <stage...>      (run a copy from the worktree's root; sh reads a script as it goes)
# Stages: tables metrickeys frag2 frag2folds analogue (or analogue_rest: without tier 1's plain table) presimulate glacier stack compare
# The stacked runs' exports (unregistered) are moved from predict/ to build/rankers/b75/models/ so that they do not ship in
# code.zip; the compare stage reads them from there (rankers/scope.py compare --model LABEL=PATH).
# B75_PROCESSES and B75_GLACIER_PROCESSES override the process counts (12 and 3).
# GLACIER reads and appends its default cache (build/rankers/glacier/sim_cache/; GLACIER_SIM_CACHE unset) on its 4 threads.
set -eu
PY=".venv/bin/python -I"
P=${B75_PROCESSES:-12}  # the processes of the builds and scorers (16 from 16:23 on 3 November: the user lifted the cap to 16)
GP=${B75_GLACIER_PROCESSES:-3}  # GLACIER's presimulation workers, 4 threads each (at most 4 workers)
T=12  # XGBoost's threads in the stacked runs: S1's 12, kept so that the recipe is S1's exactly
unset GLACIER_SIM_CACHE
TAG=b75
RANKER="--checkpoint build/ranker/checkpoints/final30B75/best.pt --pool-embeddings build/ranker/pool_A_embeddings_final30B75 --tag $TAG"
LOG=build/rankers/b75/logs
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
MODELS=build/rankers/b75/models
export_out() {  # label: the stacked run's export (and its .xgb.json) moved out of predict/
  mkdir -p $MODELS
  mv predict/rerank_model_$1.json predict/rerank_model_$1.xgb.json $MODELS/
}
mkdir -p $LOG
run() {  # name, command...
  name=$1; shift
  echo "[$(date '+%H:%M:%S')] start $name: $*" >> $LOG/pipeline.log
  s=$(date +%s)
  "$@" > $LOG/${name}.log 2>&1
  echo "[$(date '+%H:%M:%S')] end $name ($(( $(date +%s) - s )) s)" >> $LOG/pipeline.log
}
SC="--top 300 --tag $TAG --processes $P"
analogue_rest() {
  run analogue_t1r $PY rankers/score.py --scorer analogue --tier 1 --retier $SC
  run analogue_t1rs $PY rankers/score.py --scorer analogue --tier 1 --retier --variant resample $SC
  run analogue_t2 $PY rankers/score.py --scorer analogue --tier 2 $SC
  run analogue_t2r $PY rankers/score.py --scorer analogue --tier 2 --retier --variant resample $SC
}
for stage in "$@"; do
  case $stage in
    tables)
      run tables_t1 $PY benchmark/rerank_features.py --tiers 1 --top 300 $RANKER --processes $P
      run tables_t1_resample $PY benchmark/rerank_features.py --tiers 1 --top 300 --t1-resample $RANKER --processes $P
      run tables_t2 $PY benchmark/rerank_features.py --tiers 2 --top 300 $RANKER --processes $P
      run tables_t2_resample $PY benchmark/rerank_features.py --tiers 2 --top 300 --retier-all resample $RANKER --processes $P ;;
    metrickeys)
      run metric_keys $PY rankers/scope.py metric-keys --top 300 --tag $TAG --processes $P ;;
    frag2)
      run frag2_t1 $PY rankers/score.py --scorer frag2 --tier 1 $SC
      run frag2_t1r $PY rankers/score.py --scorer frag2 --tier 1 --retier $SC
      run frag2_t1rs $PY rankers/score.py --scorer frag2 --tier 1 --retier --variant resample $SC
      run frag2_t2 $PY rankers/score.py --scorer frag2 --tier 2 $SC
      run frag2_t2r $PY rankers/score.py --scorer frag2 --tier 2 --retier --variant resample $SC ;;
    frag2folds)
      for k in 0 1 2 3 4; do
        run frag2_t2_fold$k $PY rankers/score.py --scorer frag2 --tier 2 --fold $k $SC
        run frag2_t2r_fold$k $PY rankers/score.py --scorer frag2 --tier 2 --retier --variant resample --fold $k $SC
      done
      run frag2_fold_check $PY rankers/folds.py check --top 300 --tag $TAG --out results/rankers/b75/fold_tables_check.json ;;
    analogue)
      run analogue_t1 $PY rankers/score.py --scorer analogue --tier 1 $SC
      analogue_rest ;;
    analogue_rest)  # analogue without tier 1's plain table
      analogue_rest ;;
    presimulate)
      run presimulate $PY rankers/scope.py presimulate --top 300 --glacier-top 100 --tables t1_retier t1_retier_resample t2_retier_resample t2 t1 \
          --molecules $CLEAN --processes $GP --threads 4 --tag $TAG ;;
    glacier)
      G="--top 300 --tag $TAG --glacier-top 100 --processes 4"
      run glacier_t1r $PY rankers/score.py --scorer glacier --tier 1 --retier $G
      run glacier_t1rs $PY rankers/score.py --scorer glacier --tier 1 --retier --variant resample $G
      run glacier_t2r $PY rankers/score.py --scorer glacier --tier 2 --retier --variant resample --molecules $CLEAN $G
      run glacier_t2 $PY rankers/score.py --scorer glacier --tier 2 --molecules $CLEAN $G
      run glacier_t1 $PY rankers/score.py --scorer glacier --tier 1 $G ;;
    stack)
      run stack_regroup $PY rankers/stack.py --scorers frag2 glacier analogue --keep-ids $CLEAN --top 300 --tag $TAG --max-rounds 800 --threads $T \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top300_$TAG --export
      run stack_plain $PY rankers/stack.py --scorers frag2 glacier analogue --keep-ids $CLEAN --top 300 --tag $TAG --max-rounds 800 --threads $T \
          --retier-eval resample --label combined3_top300_$TAG --export
      export_out combined3_regroup_top300_$TAG
      export_out combined3_top300_$TAG ;;
    compare)  # the read of results/rankers/b75/README.md (step 4), then the rule
      run compare $PY rankers/scope.py compare --pair combined3_regroup_top300_$TAG 300:$TAG combined3_regroup_top300 300 \
          --pair combined3_top300_$TAG 300:$TAG combined3_top300 300 --pair combined3_regroup_top300_$TAG 300:$TAG combined3 100 \
          --oof combined3_regroup_top300_$TAG=build/rankers/b75/oof_combined3_regroup_top300_$TAG.parquet \
          --oof combined3_regroup_top300=build/rankers/scope/oof_combined3_regroup_top300.parquet \
          --oof combined3_top300_$TAG=build/rankers/b75/oof_combined3_top300_$TAG.parquet \
          --oof combined3_top300=build/rankers/scope/oof_combined3_top300.parquet \
          --model combined3_regroup_top300_$TAG=$MODELS/rerank_model_combined3_regroup_top300_$TAG.json \
          --model combined3_top300_$TAG=$MODELS/rerank_model_combined3_top300_$TAG.json \
          --no-rule --name compare_b75_vs_s1 --out-dir results/rankers/b75
      run decide $PY rankers/b75.py decide ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
