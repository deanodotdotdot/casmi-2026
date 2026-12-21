#!/bin/sh
# Phase 1's positions tables (results/rankers/formula/README.md, "Phase 1: the rule"), one heavy job at a time, each
# under rankers/formula/run.sh (the watchdog). S4's whole class-2 lists at formula weight 0 (S4's order, the formula
# evidence recorded) into build/rankers/formula/measure/. Run a copy from the worktree's root:
#   cp rankers/formula/phase1_tables.sh build/rankers/formula/ && sh build/rankers/formula/phase1_tables.sh <stage...>
# Stages: t2 t2r t1 t1rs casmi
set -u
PY=".venv/bin/python -I"
RUN="sh build/rankers/formula/run.sh"
OUT=build/rankers/formula/measure
F="--top 0 --positions-only --formula-weight 0 --formula-score llr --tag formula --out-dir $OUT --processes 8"
T2="--molecules build/rankers/regroup/dev_glacier_clean.txt"
T1="--molecules build/rankers/scope/measure/dev_AB.txt"
mkdir -p $OUT
for stage in "$@"; do
  case $stage in
    t2) $RUN p1_t2 $PY benchmark/rerank_features.py --tiers 2 --conditions class2 $T2 $F || exit 1 ;;
    t2r) $RUN p1_t2r $PY benchmark/rerank_features.py --tiers 2 --retier-all resample $T2 $F || exit 1 ;;
    t1) $RUN p1_t1 $PY benchmark/rerank_features.py --tiers 1 --conditions class2 $T1 $F || exit 1 ;;
    t1rs) $RUN p1_t1rs $PY benchmark/rerank_features.py --tiers 1 --t1-resample $T1 $F || exit 1 ;;
    casmi) $RUN p1_casmi $PY rankers/casmidiag/tables.py positions --formula-weight 0 --formula-score llr --out-dir $OUT/casmi --processes 8 --threads 4 || exit 1 ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
