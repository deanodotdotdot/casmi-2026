#!/bin/sh
# The kernel's time on this laptop at 4 CPUs (the Kaggle dry run's setting, rankers/scope_kernel_probe.sh's pattern):
# predict.run on the placeholder test file with empty GLACIER and ICEBERG caches of its own (every simulation computed, as
# on Kaggle) and no fragment cache; outputs only under build/rankers/iceberg/kernel_probe/. No deploy/ command.
#   sh rankers/iceberg/kernel_probe.sh merge_rerank_combined3_regroup_top300_iceberg      (from the worktree's root)
set -eu
OUT=build/rankers/iceberg/kernel_probe
for m in "$@"; do
  for c in glacier iceberg; do
    mkdir -p $OUT/${c}_cache_$m
    [ -z "$(ls -A $OUT/${c}_cache_$m)" ] || { echo "$OUT/${c}_cache_$m is not empty" >&2; exit 1; }
  done
  s=$(date +%s)
  PYTHON_CPU_COUNT=4 GLACIER_SIM_CACHE=$OUT/glacier_cache_$m ICEBERG_SIM_CACHE=$OUT/iceberg_cache_$m .venv/bin/python -I predict/run.py \
    --spectra data/competition/test.parquet --method $m --out $OUT/$m.csv --timing-json $OUT/${m}_timing.json --processes 4 --threads 4 \
    > $OUT/$m.log 2>&1
  echo "$m $(( $(date +%s) - s )) s" >> $OUT/probe.log
done
