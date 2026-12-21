#!/bin/sh
# The score tables of the CASMI new molecules' features table and the controls' table reads, one job at a time under
# the memory watchdog (rankers/casmidiag/run.sh). Usage (from the worktree's root): sh rankers/casmidiag/chain.sh <stage...>
# Stages: scores (frag2 poolstruct glacier analogue) controls (S1 and poolstruct read on the tables: the serving-equality check)
set -u
PY=".venv/bin/python -I"
P=8
for stage in "$@"; do
  case $stage in
    scores)
      sh rankers/casmidiag/run.sh frag2_smoke $PY rankers/score.py --scorer frag2 --external casmi --limit 20 --processes $P || exit 1
      sh rankers/casmidiag/run.sh frag2 $PY rankers/score.py --scorer frag2 --external casmi --processes $P || exit 1
      sh rankers/casmidiag/run.sh poolstruct $PY rankers/score.py --scorer poolstruct --external casmi --processes $P || exit 1
      sh rankers/casmidiag/run.sh glacier $PY rankers/score.py --scorer glacier --external casmi --glacier-top 100 --processes 4 || exit 1
      sh rankers/casmidiag/run.sh analogue $PY rankers/score.py --scorer analogue --external casmi --processes $P || exit 1 ;;
    controls)
      sh rankers/casmidiag/run.sh controls $PY rankers/casmidiag/read_casmi.py --models merge_rerank_combined3_regroup_top300 merge_rerank_combined3_regroup_top300_poolstruct \
          --name tables_check --log "the serving-equality check of the CASMI feature tables: S1 and poolstruct read on the tables against their recorded served reads (rankers/casmidiag/read_casmi.py)" || exit 1 ;;
  esac
done
