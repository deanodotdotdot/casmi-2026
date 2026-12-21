#!/bin/sh
# The follow-up of results/rankers/formula/README.md ("The formula columns as tree features"): one candidate F, P's
# recipe plus the scorer formula, each heavy job alone under rankers/formula/run.sh (the watchdog). Run a copy:
#   cp rankers/formula/followup.sh build/rankers/formula/ && sh build/rankers/formula/followup.sh <stage...>
# Stages: score (the five _top300 tables and CASMI's), stack (F's stacked run; its export moved to build/rankers/formula/models/),
#         compare (F against P on the GLACIER-clean dev set), verdict (the rule), casmi (the logged CASMI read)
set -u
PY=".venv/bin/python -I"
RUN="sh build/rankers/formula/run.sh"
P=combined3_regroup_top300_poolstruct
F=${P}_formula
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
MODELS=build/rankers/formula/models
OUT=results/rankers/formula
SC="--scorer formula --top 300 --processes 8"
mkdir -p $MODELS
for stage in "$@"; do
  case $stage in
    score)
      $RUN f_t1 $PY rankers/score.py $SC --tier 1 || exit 1
      $RUN f_t1r $PY rankers/score.py $SC --tier 1 --retier || exit 1
      $RUN f_t1rs $PY rankers/score.py $SC --tier 1 --retier --variant resample || exit 1
      $RUN f_t2 $PY rankers/score.py $SC --tier 2 || exit 1
      $RUN f_t2r $PY rankers/score.py $SC --tier 2 --retier --variant resample || exit 1
      $RUN f_casmi $PY rankers/score.py --scorer formula --external casmi --processes 8 || exit 1 ;;
    stack)
      $RUN f_stack $PY rankers/stack.py --scorers frag2 glacier analogue poolstruct formula --keep-ids $CLEAN --top 300 --max-rounds 800 --threads 12 \
          --retier-train resample --retier-weight-share 0.20 --label $F --export --oof-dir build/rankers/formula || exit 1
      mv predict/rerank_model_$F.json predict/rerank_model_$F.xgb.json $MODELS/ ;;
    compare)
      $RUN f_compare $PY rankers/scope.py compare --pair $F 300 $P 300 --model $F=$MODELS/rerank_model_$F.json \
          --oof $F=build/rankers/formula/oof_$F.parquet --oof $P=build/rankers/poolprior/oof_$P.parquet \
          --no-rule --name compare_p --out-dir $OUT || exit 1 ;;
    verdict)
      $RUN f_verdict $PY rankers/frag3/verdict.py --compare $OUT/compare_p.json --pair "$F@top300 - $P@top300" --out $OUT/verdict_p.json || exit 1 ;;
    casmi)
      $RUN f_casmi_read $PY rankers/casmidiag/read_casmi.py --models $F --model $F=$MODELS/rerank_model_$F.json --name formula_read \
          --log "the formula columns as tree features (F = P's recipe + formula, results/rankers/formula/README.md, the follow-up's rule at 6def78b) read on the CASMI feature table against S1's and P's served reads" || exit 1 ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
