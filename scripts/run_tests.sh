#!/usr/bin/env bash
# Fast parallel pytest wrapper for shared multi-agent boxes:
#   - Auto-sizes pytest-xdist workers from `scripts/swarm_status.py cpu-budget --json`
#     (capped by both per-worker CPU budget and live available RAM, max 8; override via PIPELINE_TEST_WORKERS=N).
#   - Launches under `nice -n 10` (disable with PIPELINE_TEST_NICE=0).
#   - Exports BLAS/OpenMP/PyTorch/Numba thread caps (`=1` by default) so child subprocesses
#     spawned inside tests cannot oversubscribe the host.
# Usage:
#   scripts/run_tests.sh fast   # skip @pytest.mark.slow checkpoint/integration tests (~10-20s)
#   scripts/run_tests.sh full   # full pipeline/tests in parallel (~45-100s)
#   scripts/run_tests.sh clean  # full tests/ (clean & data scripts) in parallel
set -euo pipefail

mode="${1:-fast}"
shift || true
case "$mode" in
  fast|full|clean) ;;
  *)
    echo "usage: scripts/run_tests.sh [fast|full|clean] [extra pytest args...]" >&2
    exit 2
    ;;
esac

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

py_bin="$root/.venv/bin/python"
[[ -x "$py_bin" ]] || py_bin="python3"

# Resolve worker count: explicit PIPELINE_TEST_WORKERS wins; otherwise query live swarm CPU+RAM budget.
if [[ -n "${PIPELINE_TEST_WORKERS:-}" ]]; then
  workers="$PIPELINE_TEST_WORKERS"
else
  workers=""
  if [[ -f "$root/scripts/swarm_status.py" ]]; then
    workers="$("$py_bin" -B "$root/scripts/swarm_status.py" cpu-budget --json 2>/dev/null \
      | "$py_bin" -c 'import json,sys; d=json.load(sys.stdin); print(int(d.get("recommended_test_workers", 4)))' 2>/dev/null || true)"
  fi
  if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    ncpu="$(nproc 2>/dev/null || echo 8)"
    workers=$(( ncpu / 4 ))
    (( workers < 1 )) && workers=1
    (( workers > 8 )) && workers=8
  fi
fi
if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: PIPELINE_TEST_WORKERS must be a positive integer, got '$workers'" >&2
  exit 2
fi

threads="${PIPELINE_TEST_THREADS:-1}"
if [[ ! "$threads" =~ ^[1-9][0-9]*$ ]]; then
  threads=1
fi
export OMP_NUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS="$threads"
export MKL_NUM_THREADS="$threads"
export BLIS_NUM_THREADS="$threads"
export NUMEXPR_NUM_THREADS="$threads"
export VECLIB_MAXIMUM_THREADS="$threads"
export TORCH_NUM_THREADS="$threads"
export TORCH_NUM_INTEROP_THREADS="$threads"
export NUMBA_NUM_THREADS="$threads"
export TOKENIZERS_PARALLELISM=false

nice_val="${PIPELINE_TEST_NICE:-10}"
if [[ ! "$nice_val" =~ ^[0-9]+$ ]]; then
  nice_val=10
fi

if [[ "${PIPELINE_TEST_DRY_RUN:-0}" == "1" ]]; then
  printf 'mode=%s workers=%s threads=%s nice=%s OMP_NUM_THREADS=%s TORCH_NUM_THREADS=%s NUMBA_NUM_THREADS=%s\n' \
    "$mode" "$workers" "$threads" "$nice_val" "$OMP_NUM_THREADS" "$TORCH_NUM_THREADS" "$NUMBA_NUM_THREADS"
  exit 0
fi

# Host-wide admission: at most PIPELINE_TEST_SLOTS suites run at once for this user, and a suite starts only while
# MemAvailable >= PIPELINE_TEST_MIN_FREE_GB. Worker sizing above reads free RAM once at start, so suites launched
# together each see plenty and together exhaust it (4 December 2026: 18 concurrent suites drove the box into the
# kernel OOM killer, which killed other agents). The slot is a flock held until this script exits.
slots="${PIPELINE_TEST_SLOTS:-3}"
[[ "$slots" =~ ^[1-9][0-9]*$ ]] || slots=3
min_free_gb="${PIPELINE_TEST_MIN_FREE_GB:-16}"
[[ "$min_free_gb" =~ ^[0-9]+$ ]] || min_free_gb=16
wait_s="${PIPELINE_TEST_MAX_WAIT_S:-1800}"
[[ "$wait_s" =~ ^[0-9]+$ ]] || wait_s=1800
slot_dir="${PIPELINE_TEST_SLOT_DIR:-${XDG_RUNTIME_DIR:-/tmp}/mass-spec-test-slots-${USER:-user}}"
mkdir -p "$slot_dir"
mem_avail_gb() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null || echo 999; }
waited=0; slot=""; announced=0
while :; do
  for (( i = 0; i < slots; i++ )); do
    exec {slot_fd}>"$slot_dir/slot$i"
    if flock -n "$slot_fd"; then slot="$i"; break; fi
    exec {slot_fd}>&-
  done
  if [[ -n "$slot" ]]; then
    if (( $(mem_avail_gb) >= min_free_gb )); then break; fi
    flock -u "$slot_fd"; exec {slot_fd}>&-; slot=""
    reason="MemAvailable $(mem_avail_gb) GB < ${min_free_gb} GB"
  else
    reason="all $slots test slots busy ($slot_dir)"
  fi
  if (( waited >= wait_s )); then
    echo "error: no test slot after ${wait_s}s: $reason (PIPELINE_TEST_SLOTS / PIPELINE_TEST_MIN_FREE_GB)" >&2
    exit 75
  fi
  (( announced )) || { echo "waiting: $reason" >&2; announced=1; }
  sleep 5; waited=$(( waited + 5 ))
done
if [[ "${PIPELINE_TEST_ADMIT_ONLY:-0}" == "1" ]]; then
  echo "admitted slot=$slot"
  exit 0
fi


# Per-invocation isolated basetemp prevents concurrent agents' pytest runs from
# deleting each other's rotating /tmp/pytest-of-<user>/pytest-N directories.
basetemp="$(mktemp -d "${TMPDIR:-/tmp}/mass-spec-pytest-${USER:-user}-XXXXXX")"
trap 'chmod -R u+w "$basetemp" 2>/dev/null || true; rm -rf "$basetemp"' EXIT

run_cmd=("$py_bin" -m pytest --basetemp="$basetemp" -n "$workers" --dist=worksteal)
if [[ "$nice_val" -gt 0 ]] && command -v nice >/dev/null 2>&1; then
  run_cmd=(nice -n "$nice_val" "${run_cmd[@]}")
fi

case "$mode" in
  fast)
    "${run_cmd[@]}" -m "not slow" -q pipeline/tests "$@"
    ;;
  full)
    "${run_cmd[@]}" -q pipeline/tests "$@"
    ;;
  clean)
    if [[ ! -d "$root/data/mona_natural_products" ]]; then
      echo "NOTE: raw data/ lives only in the main checkout; run 'scripts/run_tests.sh clean' from main if clean/sources tests require raw files." >&2
    fi
    "${run_cmd[@]}" -q tests "$@"
    ;;
esac
