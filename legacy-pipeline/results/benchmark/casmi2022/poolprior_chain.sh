#!/bin/sh
# The CASMI 2022 reads of the poolprior candidates (results/benchmark/casmi2022/poolprior_rule.md), one at a time: the
# served condition through predict/run.py as results/benchmark/casmi2022/runs/chain.sh ran it, 12 processes, torch and
# GLACIER on 4 threads, GLACIER's default cache, this branch's fragment cache.
set -u
cd "$(git rev-parse --show-toplevel)"
unset GLACIER_SIM_CACHE
PY=".venv/bin/python -I"
D=build/rankers/poolprior/casmi
L=$D/logs
COMMON="--spectra build/rankers/casmi2022/queries.parquet --library build/clean/combined.parquet --pool build/pool/pool.parquet --processes 12 --threads 4 --pool-counts build/kaggle/code_dataset/pool_counts.parquet --fragment-cache $D/fragments"
stamp() { echo "[$(date '+%H:%M:%S')] $*" >> $L/chain.log; }
for m in merge_rerank_combined3_regroup_top300_poolstruct merge_rerank_combined3_regroup_top300_poolevid merge_rerank_combined3_regroup_top300_poolprior; do
  stamp "start served $m"
  $PY predict/run.py --method $m $COMMON --out $D/submissions/${m}_served.csv --timing-json $D/submissions/${m}_served.json > $L/served_$m.log 2>&1
  stamp "end served $m exit $?"
done
stamp "chain done"
