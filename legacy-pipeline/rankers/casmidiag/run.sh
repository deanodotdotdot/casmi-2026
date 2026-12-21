#!/bin/sh
# One heavy job under the memory watchdog (AGENTS.md "Memory on the laptop"): the command in the background, its pid
# watched every 5 s, the tree killed above 36 GB of python resident set; the log and the memory trace under
# build/rankers/casmidiag/. Usage (from the worktree's root): sh rankers/casmidiag/run.sh <name> <command...>
set -u
NAME=$1; shift
D=build/rankers/casmidiag
LOG=$D/logs
mkdir -p $LOG
PY=".venv/bin/python -I"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG/pipeline.log; }
stamp "start $NAME: $*"
s=$(date +%s)
"$@" > $LOG/$NAME.log 2>&1 &
pid=$!
echo $pid > $LOG/$NAME.pid
$PY rankers/casmidiag/memory_watchdog.py --pid-file $LOG/$NAME.pid --log $D/memory_$NAME.log --limit-gb 36 --max-python 64 --interval 5 &
wpid=$!
wait $pid; rc=$?
wait $wpid; wrc=$?
stamp "end $NAME ($(( $(date +%s) - s )) s) rc=$rc watchdog=$wrc"
exit $(( rc != 0 || wrc != 0 ))
