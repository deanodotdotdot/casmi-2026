#!/bin/sh
# P's tier-1 end-to-end run and skew check on this branch's code, with private copies of the shared caches
# (results/rankers/perf/README.md). Usage: sh rankers/perf/e2e_skew.sh <label-suffix> [<cache dir>]   (e.g. @poolAB_perf)
set -eu
SUFFIX=${1:?label suffix}
E=${2:-build/rankers/perf/e2e}  # the private caches (sim_cache/, fragments/, the key cache and the tier-B fingerprints)
M=merge_rerank_combined3_regroup_top300_poolstruct
t0=$(date +%s)
GLACIER_SIM_CACHE=$E/sim_cache .venv/bin/python -I benchmark/baselines.py --methods $M --pool build/pool/pool.parquet --pool-tiers AB \
  --label-suffix "$SUFFIX" --tiers 1 --conditions class1 class1_k1 class1_k3 class1_k10 class2 --processes 8 \
  --fragment-cache $E/fragments --key-cache $E/benchmark_key_cache.parquet --tier-b-fingerprints "$E/pool_B_t{tier}.parquet"
t1=$(date +%s)
.venv/bin/python -I rankers/skew.py --method $M --tier 1 --suffix "$SUFFIX" || true
t2=$(date +%s)
echo "end_to_end_s $((t1 - t0)) skew_s $((t2 - t1))"
