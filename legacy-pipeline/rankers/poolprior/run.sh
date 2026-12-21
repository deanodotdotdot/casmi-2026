#!/bin/sh
# poolprior's builds (results/rankers/poolprior/README.md), one job at a time, each stage's log and time under
# build/rankers/poolprior/logs/.
#   sh build/rankers/poolprior/run.sh <stage...>      (a copy of rankers/poolprior/run.sh; run from the worktree's root)
# Edit rankers/poolprior/run.sh only while no copy of it runs (sh reads a script as it goes); run the copy.
# Stages: table smoke t1 t1r t1rs t2 t2r derive report stack_both stack_evid stack_struct compare verdict
set -eu
PY=".venv/bin/python -I"
P=8   # the compute cap of this brief (another agent shares the laptop)
T=12  # XGBoost's threads in the stacked runs: S1's 12, kept so that the recipe is S1's exactly
LOG=build/rankers/poolprior/logs
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
DEV=build/rankers/regroup/dev_all.txt
MODELS=build/rankers/poolprior/models
OUT=results/rankers/poolprior
S1=combined3_regroup_top300
mkdir -p $LOG $MODELS
run() {  # name, command...
  name=$1; shift
  echo "[$(date '+%H:%M:%S')] start $name: $*" >> $LOG/run.log
  s=$(date +%s)
  "$@" > $LOG/${name}.log 2>&1
  echo "[$(date '+%H:%M:%S')] end $name ($(( $(date +%s) - s )) s)" >> $LOG/run.log
}
export_out() {  # label: the stacked run's export (and its .xgb.json) moved out of predict/ so that it does not ship in code.zip
  mv predict/rerank_model_$1.json predict/rerank_model_$1.xgb.json $MODELS/
}
stack() {  # label, scorers...
  label=$1; shift
  run stack_$label $PY rankers/stack.py --scorers "$@" --keep-ids $CLEAN --top 300 --max-rounds 800 --threads $T \
      --retier-train resample --retier-weight-share 0.20 --label ${S1}_$label --export --oof-dir build/rankers/poolprior
  export_out ${S1}_$label
}
for stage in "$@"; do
  case $stage in
    table) run table $PY rankers/poolprior/build_table.py ;;
    smoke) run smoke $PY rankers/score.py --scorer poolprior --tier 1 --top 300 --limit 50 --processes $P ;;
    t1) run t1 $PY rankers/score.py --scorer poolprior --tier 1 --top 300 --processes $P ;;
    t1r) run t1r $PY rankers/score.py --scorer poolprior --tier 1 --retier --top 300 --processes $P ;;
    t1rs) run t1rs $PY rankers/score.py --scorer poolprior --tier 1 --retier --variant resample --top 300 --processes $P ;;
    t2) run t2 $PY rankers/score.py --scorer poolprior --tier 2 --top 300 --processes $P ;;
    t2r) run t2r $PY rankers/score.py --scorer poolprior --tier 2 --retier --variant resample --top 300 --processes $P ;;
    derive) run derive $PY rankers/poolprior/derive.py --top 300 ;;
    report) run report $PY rankers/report.py --scorer poolprior --primary poolprior_np --keep-ids $DEV --top 300 --label top300_dev ;;
    stack_both) stack poolprior frag2 glacier analogue poolprior ;;
    stack_evid) stack poolevid frag2 glacier analogue poolevid ;;
    stack_struct) stack poolstruct frag2 glacier analogue poolstruct ;;
    compare) run compare $PY rankers/scope.py compare \
        --pair ${S1}_poolprior 300 $S1 300 --pair ${S1}_poolevid 300 $S1 300 --pair ${S1}_poolstruct 300 $S1 300 \
        --model ${S1}_poolprior=$MODELS/rerank_model_${S1}_poolprior.json --model ${S1}_poolevid=$MODELS/rerank_model_${S1}_poolevid.json \
        --model ${S1}_poolstruct=$MODELS/rerank_model_${S1}_poolstruct.json \
        --oof ${S1}_poolprior=build/rankers/poolprior/oof_${S1}_poolprior.parquet --oof ${S1}_poolevid=build/rankers/poolprior/oof_${S1}_poolevid.parquet \
        --oof ${S1}_poolstruct=build/rankers/poolprior/oof_${S1}_poolstruct.parquet \
        --no-rule --name compare_s1 --out-dir $OUT ;;
    verdict) run verdict $PY rankers/frag3/verdict.py --compare $OUT/compare_s1.json \
        --pair "${S1}_poolprior@top300 - ${S1}@top300" --pair "${S1}_poolevid@top300 - ${S1}@top300" --pair "${S1}_poolstruct@top300 - ${S1}@top300" \
        --out $OUT/verdict.json ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
