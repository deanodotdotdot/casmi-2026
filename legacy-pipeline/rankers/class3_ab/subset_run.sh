#!/bin/sh
# One placeholder-subset run of a variant (predict/run.py on build/rankers/class3_ab/subset_40.parquet: 40 of the
# placeholder's 400 molecules, numpy seed 0 as rankers/perf/serve.py's subset) from a checkout, with the local settings
# pinned for every run: --processes 24, torch --threads 4, GLACIER_WORKERS=6x4 (6 processes of 4 torch threads, each the
# kernel's 4-thread run) and an empty GLACIER simulation cache of its own, as on Kaggle; no fragment cache.
# Usage: sh rankers/class3_ab/subset_run.sh <checkout> <method> <label>
set -eu
CHECKOUT=$1; METHOD=$2; LABEL=$3
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=${MASS_SPEC_INPUT_ROOT:?set MASS_SPEC_INPUT_ROOT}
OUT=$HERE/build/rankers/class3_ab/runs/$LABEL
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$CHECKOUT"
t0=$(date +%s)
GLACIER_WORKERS=6x4 GLACIER_SIM_CACHE="$OUT/sim_cache" /home/dean/mass-spec/.venv/bin/python -I predict/run.py \
  --spectra "$HERE/build/rankers/class3_ab/subset_40.parquet" --library "$R/build/clean/combined.parquet" --pool "$R/build/pool/pool.parquet" \
  --method "$METHOD" --out "$OUT/submission.csv" --timing-json "$OUT/timing.json" --processes 24 --threads 4 \
  --checkpoint "$R/build/ranker/checkpoints/final/best.pt" --pool-embeddings "$R/build/ranker/pool_A_embeddings" --pool-cache-dir "$R/build/ranker" \
  > "$OUT/log.txt" 2>&1
t1=$(date +%s)
echo "{\"checkout\": \"$CHECKOUT\", \"commit\": \"$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null)\", \"method\": \"$METHOD\", \"wall_s\": $((t1 - t0))}" > "$OUT/wall.json"
cat "$OUT/wall.json"
