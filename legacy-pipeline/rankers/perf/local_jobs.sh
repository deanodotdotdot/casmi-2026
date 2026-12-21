#!/bin/sh
# The local jobs whose wall time results/rankers/perf/README.md records, run the same way before (a worktree of main) and
# after (this branch). Usage: sh rankers/perf/local_jobs.sh table|casmi <label>
#   table  benchmark/rerank_features.py: tier 1's plain table at scope 300 (rerank_t1_top300, five conditions), into
#          build/rankers/scope/perf_<label>/ (the script's guard: --top with --out-dir writes under build/rankers/scope/)
#   casmi  P's CASMI 2022 served read through predict/run.py (results/benchmark/casmi2022/poolprior_rule.md's command), with
#          an empty GLACIER cache of its own (every simulation made, as for a new variant) and no fragment cache
# GLACIER_WORKERS in the environment selects the local layout (predict/scorers/glacier/_scorer.py).
set -eu
JOB=${1:?table or casmi}
LABEL=${2:?label}
M=merge_rerank_combined3_regroup_top300_poolstruct
t0=$(date +%s)
case $JOB in
  table)
    O=build/rankers/scope/perf_$LABEL
    mkdir -p $O
    .venv/bin/python -I benchmark/rerank_features.py --tiers 1 --top 300 --no-retier --out-dir $O --record $O/tables.json --processes 12 ;;
  casmi)
    O=build/rankers/perf/casmi_$LABEL
    rm -rf $O && mkdir -p $O
    GLACIER_SIM_CACHE=$O/sim_cache .venv/bin/python -I predict/run.py --method $M --spectra build/rankers/casmi2022/queries.parquet \
      --library build/clean/combined.parquet --pool build/pool/pool.parquet --processes 12 --threads 4 \
      --pool-counts build/rankers/perf/data/pool_counts.parquet --out $O/served.csv --timing-json $O/served.json ;;
  *) echo "table or casmi" >&2; exit 2 ;;
esac
echo "$JOB $LABEL wall_s $(( $(date +%s) - t0 ))"
