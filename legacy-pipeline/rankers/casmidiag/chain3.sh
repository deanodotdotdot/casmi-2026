#!/bin/sh
# The b75 ranker on CASMI (results/rankers/casmidiag/b75_rule.md): the CASMI features table built with the final30B75
# checkpoint (tag b75), its score tables, and the b75 stacked model read on it; one heavy job at a time under the watchdog.
# Usage: sh rankers/casmidiag/chain3.sh <stage...>   Stages: table scores read
set -u
PY=".venv/bin/python -I"
B75=build/rankers/b75/models/rerank_model_combined3_regroup_top300_b75.json
for stage in "$@"; do
  case $stage in
    table)
      sh rankers/casmidiag/run.sh table_b75 $PY rankers/casmidiag/tables.py features --processes 8 --threads 4 \
          --checkpoint build/ranker/checkpoints/final30B75/best.pt --pool-embeddings build/ranker/pool_A_embeddings_final30B75 --tag b75 || exit 1 ;;
    scores)
      sh rankers/casmidiag/run.sh frag2_b75 $PY rankers/score.py --scorer frag2 --external casmi_b75 --processes 8 || exit 1
      sh rankers/casmidiag/run.sh glacier_b75 $PY rankers/score.py --scorer glacier --external casmi_b75 --glacier-top 100 --processes 4 || exit 1
      sh rankers/casmidiag/run.sh analogue_b75 $PY rankers/score.py --scorer analogue --external casmi_b75 --processes 8 || exit 1 ;;
    read)
      sh rankers/casmidiag/run.sh read_b75 $PY rankers/casmidiag/read_casmi.py --external casmi_b75 --models combined3_regroup_top300_b75 --model combined3_regroup_top300_b75=$B75 \
          --name b75_read --log "the b75 ranker's recipe (final30B75 tables, S1's trees refit on them; results/rankers/b75/README.md) read on the CASMI feature tables built with that checkpoint, against S1's and poolstruct's served reads (results/rankers/casmidiag/b75_rule.md)" || exit 1 ;;
  esac
done
