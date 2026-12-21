#!/bin/sh
# results/rankers/scope500/rule.md: the tables, score tables, stacked runs, read and checks at scope N = 500 (GLACIER's
# G = 100), one job at a time, every job under the memory watchdog (rankers/scope500/memory_watchdog.py: 5 s samples,
# the tree killed above 36 GB of python resident set), each stage's log and memory trace under build/rankers/scope500/.
#   sh rankers/scope500_pipeline.sh <stage...>      (run a copy from the worktree's root; sh reads a script as it goes)
# Stages: tables t1resample metrickeys prefix frag2 frag2folds foldscheck analogue glacier poolstruct stack (B only; stack_A on request) compare
#         casmi_seed casmi_<variant> e2e_<variant> skew_<variant> unchanged
# SCOPE500_PROCESSES overrides the process count (default: every CPU).
set -u
cd "${SCOPE500_ROOT:-$(git rev-parse --show-toplevel)}"  # the checkout to run in (default: the current one)
PY=".venv/bin/python -I"
P=${SCOPE500_PROCESSES:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
T=12  # XGBoost's threads in the stacked runs: S1's 12, kept so that the recipe is S1's exactly
N=500; G=100
unset GLACIER_SIM_CACHE  # GLACIER's default cache, which holds the scope's simulations since be8f73e
export PYTHON_CPU_COUNT=$P OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8
D=build/rankers/scope500
LOG=$D/logs
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
MODELS=$D/models
mkdir -p $LOG $MODELS
stamp() { echo "[$(date '+%H:%M:%S')] $*" >> $LOG/pipeline.log; }
run() {  # name, command...: the command in the background under the watchdog; a failure stops the pipeline
  name=$1; shift
  stamp "start $name: $*"
  s=$(date +%s)
  rm -f $LOG/$name.pid
  "$@" > $LOG/$name.log 2>&1 &
  pid=$!
  echo $pid > $LOG/$name.pid
  $PY rankers/scope500/memory_watchdog.py --pid-file $LOG/$name.pid --log $D/memory_$name.log --limit-gb 36 --max-python 64 --interval 5 &
  wpid=$!
  wait $pid; rc=$?
  wait $wpid; wrc=$?
  stamp "end $name ($(( $(date +%s) - s )) s) rc=$rc watchdog=$wrc"
  if [ $rc -ne 0 ] || [ $wrc -ne 0 ]; then stamp "STOP: $name failed (rc=$rc, watchdog=$wrc)"; exit 1; fi
}
export_out() {  # label: the stacked run's export (and its .xgb.json) moved out of predict/
  mv predict/rerank_model_$1.json predict/rerank_model_$1.xgb.json $MODELS/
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
    prefix)
      run prefix_check $PY rankers/scope.py prefix-check --top $N --tables t1 t1_retier t2 ;;
    frag2)
      run frag2_smoke $PY rankers/score.py --scorer frag2 --tier 1 --top $N --limit 50 --processes $P
      run frag2_t1 $PY rankers/score.py --scorer frag2 --tier 1 --top $N --processes $P
      run frag2_t1r $PY rankers/score.py --scorer frag2 --tier 1 --retier --top $N --processes $P
      run frag2_t1rs $PY rankers/score.py --scorer frag2 --tier 1 --retier --variant resample --top $N --processes $P
      run frag2_t2 $PY rankers/score.py --scorer frag2 --tier 2 --top $N --processes $P
      run frag2_t2r $PY rankers/score.py --scorer frag2 --tier 2 --retier --variant resample --top $N --processes $P ;;
    frag2folds)
      for k in 0 1 2 3 4; do
        run frag2_t2_fold$k $PY rankers/score.py --scorer frag2 --tier 2 --top $N --fold $k --processes $P
        run frag2_t2r_fold$k $PY rankers/score.py --scorer frag2 --tier 2 --retier --variant resample --top $N --fold $k --processes $P
      done ;;
    foldscheck)
      run folds_check $PY rankers/folds.py check --top $N --out results/rankers/scope500/fold_tables_check_top500.json ;;
    analogue)
      run analogue_t1 $PY rankers/score.py --scorer analogue --tier 1 --top $N --processes $P
      run analogue_t1r $PY rankers/score.py --scorer analogue --tier 1 --retier --top $N --processes $P
      run analogue_t1rs $PY rankers/score.py --scorer analogue --tier 1 --retier --variant resample --top $N --processes $P
      run analogue_t2 $PY rankers/score.py --scorer analogue --tier 2 --top $N --processes $P
      run analogue_t2r $PY rankers/score.py --scorer analogue --tier 2 --retier --variant resample --top $N --processes $P ;;
    glacier)
      GL="--top $N --glacier-top $G --processes 4"
      run glacier_t1r $PY rankers/score.py --scorer glacier --tier 1 --retier $GL
      run glacier_t1rs $PY rankers/score.py --scorer glacier --tier 1 --retier --variant resample $GL
      run glacier_t2r $PY rankers/score.py --scorer glacier --tier 2 --retier --variant resample --molecules $CLEAN $GL
      run glacier_t2 $PY rankers/score.py --scorer glacier --tier 2 --molecules $CLEAN $GL
      run glacier_t1 $PY rankers/score.py --scorer glacier --tier 1 $GL ;;
    poolstruct)
      run poolstruct_t1 $PY rankers/score.py --scorer poolstruct --tier 1 --top $N --processes $P
      run poolstruct_t1r $PY rankers/score.py --scorer poolstruct --tier 1 --retier --top $N --processes $P
      run poolstruct_t1rs $PY rankers/score.py --scorer poolstruct --tier 1 --retier --variant resample --top $N --processes $P
      run poolstruct_t2 $PY rankers/score.py --scorer poolstruct --tier 2 --top $N --processes $P
      run poolstruct_t2r $PY rankers/score.py --scorer poolstruct --tier 2 --retier --variant resample --top $N --processes $P ;;
    stack)  # the amendment of results/rankers/scope500/rule.md: candidate B only (stack_A only when the coordinator asks)
      run stack_B $PY rankers/stack.py --scorers frag2 glacier analogue poolstruct --keep-ids $CLEAN --top $N --max-rounds 800 --threads $T \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top${N}_poolstruct --export --save-oof ;;
    stack_A)
      run stack_A $PY rankers/stack.py --scorers frag2 glacier analogue --keep-ids $CLEAN --top $N --max-rounds 800 --threads $T \
          --retier-train resample --retier-weight-share 0.20 --label combined3_regroup_top$N --export --save-oof ;;
    compare)  # B against its counterpart (the rule's pair) and against S1 (information)
      run compare $PY rankers/scope.py compare --pair combined3_regroup_top${N}_poolstruct $N combined3_regroup_top300_poolstruct 300 \
          --pair combined3_regroup_top${N}_poolstruct $N combined3_regroup_top300 300 \
          --oof combined3_regroup_top${N}_poolstruct=build/rankers/scope/oof_combined3_regroup_top${N}_poolstruct.parquet \
          --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet \
          --oof combined3_regroup_top300=build/rankers/scope/oof_combined3_regroup_top300.parquet \
          --name compare_top500 --out-dir results/rankers/scope500 ;;
    casmi_seed)
      mkdir -p $D/casmi/fragments $D/casmi/submissions $D/casmi/logs
      cp -al build/rankers/poolprior/casmi/fragments/. $D/casmi/fragments/ 2>/dev/null || cp -a build/rankers/poolprior/casmi/fragments/. $D/casmi/fragments/
      stamp "casmi fragment cache seeded: $(ls $D/casmi/fragments | wc -l) entries" ;;
    casmi_*)
      m=${stage#casmi_}
      run casmi_$m $PY predict/run.py --method $m --spectra build/rankers/casmi2022/queries.parquet --library build/clean/combined.parquet \
          --pool build/pool/pool.parquet --processes $P --threads 4 --pool-counts build/kaggle/code_dataset/pool_counts.parquet \
          --fragment-cache $D/casmi/fragments --out $D/casmi/submissions/${m}_served.csv --timing-json $D/casmi/submissions/${m}_served.json ;;
    e2e_*)
      m=${stage#e2e_}
      run e2e_$m $PY benchmark/baselines.py --methods $m --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB_s5 --tiers 1 --processes $P ;;
    skew_*)
      m=${stage#skew_}
      run skew_$m $PY rankers/skew.py --method $m --suffix @poolAB_s5 ;;
    unchanged)
      run unchanged_s1 $PY rankers/scope.py check-unchanged --method merge_rerank_combined3_regroup_top300 --n 30 --processes 4 \
          --out results/rankers/scope500/unchanged_s1.json
      run unchanged_ps $PY rankers/scope.py check-unchanged --method merge_rerank_combined3_regroup_top300_poolstruct --n 30 --processes 4 \
          --out results/rankers/scope500/unchanged_poolstruct.json ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
stamp "done: $*"
