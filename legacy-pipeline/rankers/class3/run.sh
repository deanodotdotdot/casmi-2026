#!/bin/sh
# One job of the class-3 branch under the memory watchdog (AGENTS.md "Memory on the laptop"): the command in the
# background, its tree and every python process sampled every 5 s by rankers/poolprior/memory_watchdog.py, the tree killed
# above 36 GB of python resident set or 8 python processes; the job's log, its memory trace and the stamps of
# pipeline.log under build/rankers/class3/logs/. Usage (from the worktree's root): sh rankers/class3/run.sh <name> <command...>
set -u
NAME=$1; shift
D=build/rankers/class3/logs
mkdir -p $D
PY=".venv/bin/python -I"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $D/pipeline.log; }
stamp "start $NAME: $*"
s=$(date +%s)
"$@" > $D/$NAME.log 2>&1 &
pid=$!
echo $pid > $D/$NAME.pid
$PY rankers/poolprior/memory_watchdog.py --pid-file $D/$NAME.pid --log $D/memory_$NAME.log --limit-gb 36 --max-python 8 --interval 5 &
wpid=$!
wait $pid; rc=$?
wait $wpid; wrc=$?
stamp "end $NAME ($(( $(date +%s) - s )) s) rc=$rc watchdog=$wrc"
exit $(( rc != 0 || wrc != 0 ))
