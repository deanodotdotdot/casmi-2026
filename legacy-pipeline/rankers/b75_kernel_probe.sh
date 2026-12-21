#!/bin/sh
# The kernel's time on this laptop at 4 CPUs (as rankers/scope_kernel_probe.sh): predict.run on the placeholder test file,
# each method with an empty GLACIER cache of its own (every simulation computed, as on Kaggle) and no fragment cache; the
# b75 variant reads its ranker from its dataset's local directory (build/rankers/b75/kaggle_dataset/, its ranker block).
#   sh rankers/b75_kernel_probe.sh <method...>      (run from the worktree's root)
set -eu
OUT=build/rankers/b75/kernel_probe
for m in "$@"; do
  mkdir -p $OUT/sim_cache_$m
  [ -z "$(ls -A $OUT/sim_cache_$m)" ] || { echo "$OUT/sim_cache_$m is not empty" >&2; exit 1; }
  s=$(date +%s)
  PYTHON_CPU_COUNT=4 GLACIER_SIM_CACHE=$OUT/sim_cache_$m .venv/bin/python -I predict/run.py --spectra data/competition/test.parquet \
    --method $m --out $OUT/$m.csv --timing-json $OUT/${m}_timing.json --processes 4 --threads 4 > $OUT/$m.log 2>&1
  echo "$m $(( $(date +%s) - s )) s" >> $OUT/probe.log
done
