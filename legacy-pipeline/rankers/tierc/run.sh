#!/bin/sh
# Historical (4 November 2026; marked at the integration of 5 November 2026): a legacy command of the experiment's record.
# It writes the shared build/rankers/tierc/ and names the unregistered tier-C variant; rerun it only in a private
# worktree under the current policy (POLICY.md: private build/lab/ writes, no process caps or memory-triggered kills).
# One job with its memory logged (then AGENTS.md "Memory on the laptop", now docs/workflows/local-operations.md#memory:
# log it if it is cheap, never kill a run for it): the
# command in the background, the resident set of its process tree sampled every 5 s by rankers/casmidiag/memory_watchdog.py
# with limits no job reaches (log only); the job's output in build/rankers/tierc/logs/<name>.log, the memory trace in
# build/rankers/tierc/logs/memory_<name>.log, start and end in build/rankers/tierc/logs/pipeline.log.
# Usage (from the worktree's root): sh rankers/tierc/run.sh <name> <command...>
set -u
NAME=$1; shift
LOG=build/rankers/tierc/logs
mkdir -p $LOG
PY=".venv/bin/python -I"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG/pipeline.log; }
stamp "start $NAME: $*"
s=$(date +%s)
"$@" > $LOG/$NAME.log 2>&1 &
pid=$!
echo $pid > $LOG/$NAME.pid
$PY rankers/casmidiag/memory_watchdog.py --pid-file $LOG/$NAME.pid --log $LOG/memory_$NAME.log --limit-gb 1000 --max-python 10000 --interval 5 &
wpid=$!
wait $pid; rc=$?
wait $wpid; wrc=$?
stamp "end $NAME ($(( $(date +%s) - s )) s) rc=$rc watchdog=$wrc"
exit $(( rc != 0 || wrc != 0 ))
