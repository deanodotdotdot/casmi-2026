#!/bin/sh
# One heavy job under the memory watchdog (AGENTS.md, "Memory on the laptop"; results/rankers/formula/README.md): first a
# check that no other heavy python job runs (any python process above 8 GB of resident set stops it), then the command in
# the background, its pid watched every 5 s by rankers/poolprior/memory_watchdog.py with explicit flags (36 GB of python
# resident set, at most 24 python processes in the tree), the tree killed above them. The job's log, its memory trace
# and a start/end line with its seconds go under build/rankers/formula/.
#   sh rankers/formula/run.sh <name> <command...>      (from the worktree's root; run a copy, sh reads a script as it goes)
set -u
NAME=$1; shift
D=build/rankers/formula
LOG=$D/logs
mkdir -p $LOG
PY=".venv/bin/python -I"
stamp() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG/pipeline.log; }
big=$(ps -axo rss=,command= | awk '$1 > 8388608 && tolower($0) ~ /python/ {print}' | head -3)
if [ -n "$big" ]; then
  stamp "refused $NAME: another heavy python job runs: $big"
  echo "another heavy python job runs:" >&2; echo "$big" >&2
  exit 3
fi
stamp "start $NAME: $*"
s=$(date +%s)
"$@" > $LOG/$NAME.log 2>&1 &
pid=$!
echo $pid > $LOG/$NAME.pid
$PY rankers/poolprior/memory_watchdog.py --pid-file $LOG/$NAME.pid --log $D/memory_$NAME.log --limit-gb 36 --max-python 24 --interval 5 &
wpid=$!
wait $pid; rc=$?
wait $wpid; wrc=$?
stamp "end $NAME ($(( $(date +%s) - s )) s) rc=$rc watchdog=$wrc"
exit $(( rc != 0 || wrc != 0 ))
