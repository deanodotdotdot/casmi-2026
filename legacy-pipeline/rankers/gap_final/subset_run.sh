#!/bin/sh
# One placeholder-subset run of a variant from this checkout (predict/run.py on build/gap_final/subset_40.parquet: 40 of
# the placeholder's 400 molecules, numpy seed 0 as rankers/perf/serve.py's subset), with the local settings of
# rankers/class3_ab/subset_run.sh so that the champion's file can be compared with that record's: --processes 24,
# torch --threads 4, GLACIER_WORKERS=6x4 and an empty GLACIER simulation cache of its own, as on Kaggle.
# Usage: sh rankers/gap_final/subset_run.sh <method> <label>
set -eu
METHOD=$1; LABEL=$2
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=${MASS_SPEC_INPUT_ROOT:?set MASS_SPEC_INPUT_ROOT}
OUT=$HERE/build/gap_final/runs/$LABEL
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$HERE"
t0=$(date +%s)
GLACIER_WORKERS=6x4 GLACIER_SIM_CACHE="$OUT/sim_cache" /home/dean/mass-spec/.venv/bin/python -I predict/run.py \
  --spectra "$HERE/build/gap_final/subset_40.parquet" --library "$R/build/clean/combined.parquet" --pool "$R/build/pool/pool.parquet" \
  --method "$METHOD" --out "$OUT/submission.csv" --timing-json "$OUT/timing.json" --processes 24 --threads 4 \
  --checkpoint "$R/build/ranker/checkpoints/final/best.pt" --pool-embeddings "$R/build/ranker/pool_A_embeddings" --pool-cache-dir "$R/build/ranker" \
  > "$OUT/log.txt" 2>&1
t1=$(date +%s)
echo "{\"method\": \"$METHOD\", \"commit\": \"$(git -C "$HERE" rev-parse --short HEAD)\", \"wall_s\": $((t1 - t0))}" > "$OUT/wall.json"
cat "$OUT/wall.json"
