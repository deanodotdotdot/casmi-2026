#!/bin/sh
# The kernel's time on this machine at 4 CPUs (the Kaggle dry run's setting): predict.run on the placeholder test file,
# each method with an empty GLACIER cache of its own (every simulation computed, as on Kaggle) and no fragment cache.
set -eu
cd "$(git rev-parse --show-toplevel)"
OUT=build/rankers/scope/kernel_probe
for m in "$@"; do
  mkdir -p $OUT/sim_cache_$m
  [ -z "$(ls -A $OUT/sim_cache_$m)" ] || { echo "$OUT/sim_cache_$m is not empty" >&2; exit 1; }
  s=$(date +%s)
  PYTHON_CPU_COUNT=4 GLACIER_SIM_CACHE=$OUT/sim_cache_$m .venv/bin/python -I predict/run.py --spectra data/competition/test.parquet \
    --method $m --out $OUT/$m.csv --timing-json $OUT/${m}_timing.json --processes 4 --threads 4 > $OUT/$m.log 2>&1
  echo "$m $(( $(date +%s) - s )) s" >> $OUT/probe.log
done
