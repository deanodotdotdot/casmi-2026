#!/bin/sh
# Historical (4 November 2026; marked at the integration of 5 November 2026): a legacy command of the experiment's record.
# It writes the shared build/rankers/tierc/ and names the unregistered tier-C variant; rerun it only in a private
# worktree under the current policy (POLICY.md: private build/lab/ writes, no process caps or memory-triggered kills).
# CASMI 2022's served run of P + C (results/rankers/tierc/README.md, "The rule"): predict/run.py on the 496 molecules of
# build/rankers/casmi2022/queries.parquet as the poolprior read ran P (build/rankers/poolprior/casmi/chain.sh): 12
# processes, torch and GLACIER on 4 threads, GLACIER's default cache, the code dataset's pool counts, this branch's own
# fragment cache (seeded by hard links from the CASMI served runs' cache, build/rankers/casmi2022/fragments/). Then
# rankers/tierc/casmi_read.py scores it, pairs it with P's recorded served read and logs the read.
set -u
cd "$(dirname "$0")/../.."
unset GLACIER_SIM_CACHE
PY=".venv/bin/python -I"
D=build/rankers/tierc/casmi
mkdir -p $D/submissions $D/fragments
for p in build/rankers/casmi2022/fragments/part-*.parquet; do [ -e "$D/fragments/$(basename $p)" ] || ln "$p" "$D/fragments/$(basename $p)"; done
M=merge_rerank_combined3_regroup_top300_poolstruct_tierc
sh rankers/tierc/run.sh casmi_served $PY predict/run.py --method $M --spectra build/rankers/casmi2022/queries.parquet --library build/clean/combined.parquet \
  --pool build/pool/pool.parquet --processes 12 --threads 4 --pool-counts build/kaggle/code_dataset/pool_counts.parquet --fragment-cache $D/fragments \
  --out $D/submissions/${M}_served.csv --timing-json $D/submissions/${M}_served.json
