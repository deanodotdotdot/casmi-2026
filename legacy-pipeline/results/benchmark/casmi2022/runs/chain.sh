#!/bin/sh
# The CASMI 2022 reads, one heavy job at a time (results/benchmark/casmi2022/rule.md): the served condition through
# predict/run.py, the hidden condition and the checks through benchmark/casmi2022.py, then the scoring.
set -u
cd "$(git rev-parse --show-toplevel)"
unset GLACIER_SIM_CACHE
PY=".venv/bin/python -I"
D=build/rankers/casmi2022
L=$D/logs
COMMON="--spectra $D/queries.parquet --library build/clean/combined.parquet --pool build/pool/pool.parquet --processes 8 --threads 4 --pool-counts build/kaggle/code_dataset/pool_counts.parquet --fragment-cache $D/fragments"
stamp() { echo "[$(date '+%H:%M:%S')] $*" >> $L/chain.log; }
for m in merge_rerank_combined3_regroup_top300 merge_rerank_combined3 merge_prior; do
  stamp "start served $m"
  $PY predict/run.py --method $m $COMMON --out $D/submissions/${m}_served.csv --timing-json $D/submissions/${m}_served.json > $L/served_$m.log 2>&1
  stamp "end served $m exit $?"
done
stamp "start served cosine_padded"
$PY predict/run.py --method cosine_padded --spectra $D/queries.parquet --library build/clean/combined.parquet --pool build/pool/pool.parquet --pool-tiers A \
    --out $D/submissions/cosine_padded_served.csv --timing-json $D/submissions/cosine_padded_served.json > $L/served_cosine_padded.log 2>&1
stamp "end served cosine_padded exit $?"
for m in merge_rerank_combined3_regroup_top300 merge_rerank_combined3 merge_prior cosine_padded; do
  stamp "start hidden $m"
  $PY benchmark/casmi2022.py run --method $m --condition hidden --processes 8 --threads 4 > $L/hidden_$m.log 2>&1
  stamp "end hidden $m exit $?"
done
for m in merge_rerank_combined3_regroup_top300 merge_rerank_combined3; do
  stamp "start check $m"
  $PY benchmark/casmi2022.py check --method $m --processes 8 --threads 4 > $L/check_$m.log 2>&1
  stamp "end check $m exit $?"
done
stamp "start score"
$PY benchmark/casmi2022.py score --processes 8 > $L/score.log 2>&1
stamp "end score exit $?"
