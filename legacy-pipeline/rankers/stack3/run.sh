#!/bin/sh
# One job with the memory logger in log-only mode (AGENTS.md "Memory on the laptop": peaks recorded, never a kill): the
# command in the background, its tree and every python process on the machine sampled every 5 s; the job's log, its
# memory trace and a start/end line with the seconds and exit codes under build/rankers/stack3/logs/.
#   sh rankers/stack3/run.sh <name> <command...>      (from the worktree's root)
set -u
NAME=$1; shift
LOG=build/rankers/stack3/logs
mkdir -p $LOG
PY=".venv/bin/python -I"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG/pipeline.log; }
stamp "start $NAME: $*"
s=$(date +%s)
rm -f $LOG/$NAME.pid
"$@" > $LOG/$NAME.log 2>&1 &
pid=$!
echo $pid > $LOG/$NAME.pid
$PY rankers/poolprior/memory_watchdog.py --pid-file $LOG/$NAME.pid --log $LOG/memory_$NAME.log --limit-gb 100000 --max-python 100000 --interval 5 &
wpid=$!
wait $pid; rc=$?
wait $wpid; wrc=$?
stamp "end $NAME ($(( $(date +%s) - s )) s) rc=$rc watchdog=$wrc"
exit $(( rc != 0 || wrc != 0 ))
