#!/bin/sh
# stack3 (results/rankers/stack3/README.md, the rule results/rankers/stack3/rule.md): poolstruct's and glacier2's score
# tables on the b75-tagged tables and the b75 CASMI table, the one stacked run, the dev read and the CASMI read; every job
# through rankers/stack3/run.sh (log-only memory trace, build/rankers/stack3/logs/).
#   sh rankers/stack3/pipeline.sh <stage...>     (run a copy from the worktree's root; sh reads a script as it goes)
# Stages: presimulate glacier2 glacier2_casmi poolstruct poolstruct_casmi stack compare casmi_read
# GLACIER and glacier2 read and append GLACIER's default cache (GLACIER_SIM_CACHE unset), on 4 threads per process.
set -eu
PY=".venv/bin/python -I"
R="sh rankers/stack3/run.sh"
unset GLACIER_SIM_CACHE
TAG=b75
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
B=build/rankers/stack3
LABEL=combined3_regroup_top300_${TAG}_poolstruct_glacier2
MODELS=$B/models
P=${STACK3_PROCESSES:-16}
for stage in "$@"; do
  case $stage in
    presimulate)  # glacier2's new pairs on the b75 tables at G 100 (tier 2: the GLACIER-clean molecules), 4 workers of 4 threads
      $R presimulate $PY rankers/glacier2/presimulate.py --tag $TAG --top 300 --glacier-top 100 \
          --tables t1_retier t1_retier_resample t2_retier_resample t2 t1 --molecules $CLEAN --processes 4 --threads 4 --out $B/presimulate.json ;;
    glacier2)
      G="--top 300 --tag $TAG --glacier-top 100 --processes 4"
      $R glacier2_t1r $PY rankers/score.py --scorer glacier2 --tier 1 --retier $G
      $R glacier2_t1rs $PY rankers/score.py --scorer glacier2 --tier 1 --retier --variant resample $G
      $R glacier2_t2r $PY rankers/score.py --scorer glacier2 --tier 2 --retier --variant resample --molecules $CLEAN $G
      $R glacier2_t2 $PY rankers/score.py --scorer glacier2 --tier 2 --molecules $CLEAN $G
      $R glacier2_t1 $PY rankers/score.py --scorer glacier2 --tier 1 $G ;;
    glacier2_casmi)
      $R glacier2_casmi $PY rankers/score.py --scorer glacier2 --external casmi_$TAG --glacier-top 100 --processes 4 ;;
    poolstruct)
      S="--top 300 --tag $TAG --processes $P"
      $R poolstruct_t1r $PY rankers/score.py --scorer poolstruct --tier 1 --retier $S
      $R poolstruct_t1rs $PY rankers/score.py --scorer poolstruct --tier 1 --retier --variant resample $S
      $R poolstruct_t2r $PY rankers/score.py --scorer poolstruct --tier 2 --retier --variant resample $S
      $R poolstruct_t2 $PY rankers/score.py --scorer poolstruct --tier 2 $S
      $R poolstruct_t1 $PY rankers/score.py --scorer poolstruct --tier 1 $S ;;
    poolstruct_casmi)
      $R poolstruct_casmi $PY rankers/score.py --scorer poolstruct --external casmi_$TAG --processes $P ;;
    stack)  # the rule's one stacked run; the export moved out of predict/ until it is registered
      $R stack $PY rankers/stack.py --scorers frag2 glacier glacier2 analogue poolstruct --keep-ids $CLEAN --top 300 --tag $TAG \
          --max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 --label $LABEL --oof-dir $B --export
      mkdir -p $MODELS
      mv predict/rerank_model_$LABEL.json predict/rerank_model_$LABEL.xgb.json $MODELS/ ;;
    compare)  # the rule's pair first; S1 and the plain b75 recipe for the record
      $R compare $PY rankers/scope.py compare --pair $LABEL 300:$TAG combined3_regroup_top300_poolstruct 300 \
          --pair $LABEL 300:$TAG combined3_regroup_top300 300 --pair $LABEL 300:$TAG combined3_regroup_top300_$TAG 300:$TAG \
          --oof $LABEL=$B/oof_$LABEL.parquet \
          --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet \
          --oof combined3_regroup_top300=build/rankers/scope/oof_combined3_regroup_top300.parquet \
          --oof combined3_regroup_top300_$TAG=build/rankers/b75/oof_combined3_regroup_top300_$TAG.parquet \
          --model $LABEL=$MODELS/rerank_model_$LABEL.json \
          --model combined3_regroup_top300_$TAG=build/rankers/b75/models/rerank_model_combined3_regroup_top300_$TAG.json \
          --name compare --out-dir results/rankers/stack3 ;;
    casmi_read)  # once (rule.md): against S1's and P's served reads; the b75 recipe's and glacier2's recorded table reads paired, not re-read
      M=${STACK3_MODEL:-$MODELS/rerank_model_$LABEL.json}
      C=results/benchmark/casmi2022
      $R casmi_read $PY rankers/casmidiag/read_casmi.py --external casmi_$TAG --models $LABEL --model $LABEL=$M --name stack3_read \
          --recorded combined3_regroup_top300_$TAG=$C/b75_read_combined3_regroup_top300_$TAG.rr.csv \
                     merge_rerank_combined3_regroup_top300_glacier2=$C/glacier2_read_merge_rerank_combined3_regroup_top300_glacier2.rr.csv \
          --log "stack3 (results/rankers/stack3/rule.md): S1's recipe on the final30B75 tables with glacier2 and poolstruct appended ($LABEL) read on the CASMI feature table built with that checkpoint, against S1's and P's served reads; the b75 recipe's and glacier2's recorded table reads paired, not re-read" ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
