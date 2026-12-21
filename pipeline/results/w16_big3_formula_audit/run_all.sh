#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
R=pipeline/results/w16_big3_formula_audit
SPECTRAL="$R/artifacts/retrieval_full/parent_topk.parquet"
PY=.venv/bin/python
# Four worker processes; the parent only schedules and writes completed rows.
nice -n 10 "$PY" -I "$R/audit.py" --workers 4 --feature-cap 30 --check-enumeration --resume > "$R/audit.log" 2>&1
nice -n 10 "$PY" -I "$R/shared_adduct.py" > "$R/shared_adduct.log" 2>&1
# Three independent single-process jobs. Each reads only verified dev identities.
nice -n 10 "$PY" -I "$R/analyze.py" > "$R/analyze.log" 2>&1 &
P1=$!
nice -n 10 "$PY" -I "$R/parent_formula.py" --tag h1 > "$R/parent_h1.log" 2>&1 &
P2=$!
nice -n 10 "$PY" -I "$R/adduct_consensus.py" > "$R/adduct_consensus.log" 2>&1 &
P4=$!
wait "$P1"
wait "$P2"
wait "$P4"
nice -n 10 "$PY" -I "$R/retrieval_full.py" > "$R/retrieval_full.log" 2>&1
nice -n 10 "$PY" -I "$R/parent_formula.py" --tag spectral --parents "$SPECTRAL" > "$R/parent_spectral.log" 2>&1
nice -n 10 "$PY" -I "$R/parent_analyze.py" --tag h1 > "$R/parent_h1_oof.log" 2>&1 &
P1=$!
nice -n 10 "$PY" -I "$R/parent_analyze.py" --tag spectral > "$R/parent_spectral_oof.log" 2>&1 &
P2=$!
wait "$P1"
wait "$P2"
nice -n 10 "$PY" -I "$R/t21_unlocks.py" > "$R/t21_unlocks.log" 2>&1
nice -n 10 "$PY" -I "$R/downstream.py" > "$R/downstream.log" 2>&1
nice -n 10 "$PY" -I "$R/verify.py" > "$R/verify.log" 2>&1
nice -n 10 "$PY" -I "$R/report.py"
