#!/bin/sh
# The second chain: glacier2's score table on the CASMI table, the tree grid on the structure-prior recipe
# (results/rankers/casmidiag/grid_rule.md), its compare against poolstruct at 300, and the CASMI reads; one heavy job at
# a time under the watchdog. Usage: sh rankers/casmidiag/chain2.sh <stage...>   Stages: glacier2 grid compare read_glacier2
set -u
PY=".venv/bin/python -I"
CLEAN=build/rankers/regroup/dev_glacier_clean.txt
D=build/rankers/casmidiag
GRID=combined3_regroup_top300_poolstruct_grid
for stage in "$@"; do
  case $stage in
    glacier2)
      sh rankers/casmidiag/run.sh glacier2 $PY rankers/score.py --scorer glacier2 --external casmi --glacier-top 100 --processes 4 || exit 1 ;;
    grid)
      sh rankers/casmidiag/run.sh grid $PY rankers/stack.py --grid --scorers frag2 glacier analogue poolstruct --top 300 --max-rounds 800 --threads 12 \
          --retier-train resample --retier-weight-share 0.20 --keep-ids $CLEAN --label $GRID --export --save-oof --oof-dir $D || exit 1 ;;
    compare)
      sh rankers/casmidiag/run.sh compare $PY rankers/scope.py compare --pair $GRID 300 combined3_regroup_top300_poolstruct 300 \
          --oof $GRID=$D/oof_$GRID.parquet --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet \
          --name compare_grid --out-dir results/rankers/casmidiag || exit 1 ;;
    read_glacier2)
      sh rankers/casmidiag/run.sh read_glacier2 $PY rankers/casmidiag/read_casmi.py --models merge_rerank_combined3_regroup_top300_glacier2 --name glacier2_read \
          --log "glacier2 (merge_rerank_combined3_regroup_top300_glacier2) read on the CASMI feature tables against S1's and poolstruct's served reads (results/rankers/casmidiag/glacier2_rule.md)" || exit 1 ;;
  esac
done
