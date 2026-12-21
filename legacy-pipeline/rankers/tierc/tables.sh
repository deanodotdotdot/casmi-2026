#!/bin/sh
# Historical (4 November 2026; marked at the integration of 5 November 2026): a legacy command of the experiment's record.
# It writes the shared build/rankers/tierc/ and names the unregistered tier-C variant; rerun it only in a private
# worktree under the current policy (POLICY.md: private build/lab/ writes, no process caps or memory-triggered kills).
# P + C's benchmark tables (results/rankers/tierc/README.md, "The rule"), one job at a time (the one-heavy-job rule of the
# time, since lifted by the user: POLICY.md, "Compute") with its memory logged
# (rankers/tierc/run.sh): the tier-1 tables over the dev set with the benchmark's tier-C table (class 1, 2 and 3; the
# re-tiered would-be B, counts kept, then resampled), the candidates' metric keys, GLACIER's simulations (3 workers of 4
# threads into its default cache), then P's four score tables on each table.
set -u
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I"
R="sh rankers/tierc/run.sh"
TC="--top 300 --tag tierc"
$R tables $PY benchmark/rerank_features.py --tiers 1 $TC --tier-c build/rankers/tierc/tierc_benchmark.parquet --molecules build/rankers/tierc/dev_ids.txt --conditions class1 class2 class3 --processes 12 || exit 1
$R tables_resample $PY benchmark/rerank_features.py --tiers 1 $TC --tier-c build/rankers/tierc/tierc_benchmark.parquet --molecules build/rankers/tierc/dev_ids.txt --t1-resample --processes 12 || exit 1
$R metric_keys $PY rankers/scope.py metric-keys $TC --processes 12 || exit 1
$R presimulate $PY rankers/scope.py presimulate $TC --glacier-top 100 --tables t1 t1_retier t1_retier_resample --processes 3 --threads 4 || exit 1
for s in poolstruct frag2 analogue glacier; do
  P=12; X=""
  if [ $s = glacier ]; then P=4; X="--glacier-top 100"; fi
  $R score_${s} $PY rankers/score.py --scorer $s --tier 1 $TC --processes $P $X || exit 1
  $R score_${s}_retier $PY rankers/score.py --scorer $s --tier 1 --retier $TC --processes $P $X || exit 1
  $R score_${s}_resample $PY rankers/score.py --scorer $s --tier 1 --retier --variant resample $TC --processes $P $X || exit 1
done
echo "tables done"
