#!/bin/bash
# gap2-npfit: run the fits named as arguments, as many at once as the box's memory allows (at most MAX), each detached.
# The first launch (four at once) lost four fits to the kernel's OOM killer, so this queue starts a fit only when
# MemAvailable is above NEED_GB and the previous start is at least GAP seconds old, and restarts a fit that was killed.
# State is read from the file system, so the script can be re-entered: ARM/fit.json = done.
#   MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec bash rankers/gap2_npfit/run_fits.sh G N0 N1 N2 N4 G_recipe
cd "$(dirname "$0")/../.." || exit 1
PY=/home/dean/mass-spec/.venv/bin/python
OUT=build/gap2_npfit
MAX=${MAX:-4}; NEED_GB=${NEED_GB:-18}; GAP=${GAP:-40}; LIMIT=${LIMIT:-570}
export OMP_WAIT_POLICY=passive
start=$(date +%s); last=0
running() { pgrep -u "$USER" -f "npfit.py fit $1\$" > /dev/null; }
while true; do
  pending=0; active=0
  for arm in G N0 N1 N2 N3 N4 G_recipe; do running "$arm" && active=$((active + 1)); done
  for arm in "$@"; do
    [ -f "$OUT/$arm/fit.json" ] && continue
    pending=$((pending + 1))
    running "$arm" && continue
    now=$(date +%s); avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    if [ "$active" -lt "$MAX" ] && [ "$avail" -ge "$NEED_GB" ] && [ $((now - last)) -ge "$GAP" ]; then
      if [ -d "$OUT/$arm" ]; then  # a killed fit's directory: it holds no fit.json
        mkdir -p "$OUT/logs/killed"; mv "$OUT/logs/$arm.log" "$OUT/logs/killed/$arm.$now.log" 2>/dev/null; rm -rf "${OUT:?}/$arm"
      fi
      setsid nohup "$PY" -I rankers/gap2_npfit/npfit.py fit "$arm" > "$OUT/logs/$arm.log" 2>&1 &
      echo "$(date +%T) started $arm (available ${avail} GB, ${active} running)"
      last=$now; active=$((active + 1))
    fi
  done
  [ "$pending" -eq 0 ] && { echo "$(date +%T) all fitted"; exit 0; }
  [ $(( $(date +%s) - start )) -ge "$LIMIT" ] && { echo "$(date +%T) time limit of this call; $pending pending"; exit 2; }
  sleep 5
done
