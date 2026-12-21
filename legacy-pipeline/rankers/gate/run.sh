#!/bin/sh
# One job of branch rankers-gate under the memory watchdog (AGENTS.md "Memory on the laptop"): the command in the
# background, its tree watched every 5 s and killed above 36 GB of python resident set machine-wide, or above
# TREE_GB of its own (default 8: the limit of a job meant to be light; set TREE_GB=36 for a heavy one, which runs only
# when nothing else heavy runs); the log and the memory trace under build/rankers/gate/.
#   sh rankers/gate/run.sh <name> <command...>          (from the worktree's root)
set -u
NAME=$1; shift
D=build/rankers/gate
LOG=$D/logs
mkdir -p $LOG
PY=".venv/bin/python -I"
TREE_GB=${TREE_GB:-8}
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG/pipeline.log; }
stamp "start $NAME (tree limit $TREE_GB GB): $*"
s=$(date +%s)
"$@" > $LOG/$NAME.log 2>&1 &
pid=$!
echo $pid > $LOG/$NAME.pid
$PY rankers/gate/memory_watchdog.py --pid-file $LOG/$NAME.pid --log $D/memory_$NAME.log --limit-gb 36 --tree-limit-gb $TREE_GB --max-python 64 --interval 5 &
wpid=$!
wait $pid; rc=$?
wait $wpid; wrc=$?
stamp "end $NAME ($(( $(date +%s) - s )) s) rc=$rc watchdog=$wrc"
exit $(( rc != 0 || wrc != 0 ))
