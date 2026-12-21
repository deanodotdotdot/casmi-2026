#!/bin/sh
# Historical (4 November 2026; marked at the integration of 5 November 2026): a legacy command of the experiment's record.
# It writes the shared build/rankers/tierc/ and names the unregistered tier-C variant; rerun it only in a private
# worktree under the current policy (POLICY.md: private build/lab/ writes, no process caps or memory-triggered kills).
# P + C end to end over the dev set (results/rankers/tierc/README.md, "The checks": the skew check), with its memory
# logged: benchmark/baselines.py with the registered variant, classes 3, 1 and 2, the benchmark's tier-C table for
# class 3, this branch's fragment cache (build/rankers/tierc/fragments/, seeded from the scope's) and key cache (a copy of
# the shared one), GLACIER on its 4 threads and default cache; the submissions under build/rankers/tierc/e2e/, the score
# files and the run record under results/rankers/tierc/e2e/. Then rankers/tierc/skew.py.
set -u
cd "$(dirname "$0")/../.."
unset GLACIER_SIM_CACHE
PY=".venv/bin/python -I"
[ -e build/rankers/tierc/benchmark_key_cache.parquet ] || cp build/benchmark/key_cache.parquet build/rankers/tierc/benchmark_key_cache.parquet
mkdir -p build/rankers/tierc/e2e results/rankers/tierc/e2e
sh rankers/tierc/run.sh e2e $PY benchmark/baselines.py --methods merge_rerank_combined3_regroup_top300_poolstruct_tierc --pool build/pool/pool.parquet \
  --pool-tiers AB --label-suffix @poolAB_tierc --tiers 1 --processes 6 --conditions class3 class1 class2 --molecules build/rankers/tierc/dev_ids.txt \
  --tier-c-table build/rankers/tierc/tierc_benchmark.parquet --fragment-cache build/rankers/tierc/fragments \
  --key-cache build/rankers/tierc/benchmark_key_cache.parquet --out-dir build/rankers/tierc/e2e --results-dir results/rankers/tierc/e2e || exit 1
sh rankers/tierc/run.sh skew $PY rankers/tierc/skew.py --suffix @poolAB_tierc
