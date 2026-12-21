#!/usr/bin/env bash
# A worktree for one piece of work, beside the main checkout (AGENTS.md, "Working beside other agents"):
#   scripts/new_worktree.sh NAME [BASE] [--track TRACK] [--hypothesis TEXT] [--owns PATHS]
#                                       [--min-free-gb N] [--allow-low-disk]
#                                       [--min-free-ram-gb N] [--allow-low-ram] [--no-claim]
# makes the branch NAME from BASE (default main) in ../mass-spec-NAME ("/" in NAME becomes "-"), links its .venv to the
# main checkout's (the one link the repository allows), checks free disk space (>= 25 GB by default) and available RAM
# (>= 8 GB by default), registers a live claim in ../mass-spec-swarm/claims/ (outside main/build/), and prints where the
# code reads inputs and writes outputs plus the live CPU/RAM/test-worker budget.
# Making the branch is the claim on the work: it fails when another agent already made a branch of that name.
set -euo pipefail

track="other"
hypothesis=""
owns=""
min_free_gb="${MASS_SPEC_MIN_FREE_GB:-25}"
allow_low_disk=0
min_free_ram_gb="${MASS_SPEC_MIN_FREE_RAM_GB:-8}"
allow_low_ram=0
do_claim=1
pos=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --track) track="${2:?--track needs a value}"; shift 2 ;;
    --hypothesis) hypothesis="${2?--hypothesis needs a value}"; shift 2 ;;
    --owns) owns="${2?--owns needs a value}"; shift 2 ;;
    --min-free-gb) min_free_gb="${2:?--min-free-gb needs a value}"; shift 2 ;;
    --allow-low-disk) allow_low_disk=1; shift ;;
    --min-free-ram-gb) min_free_ram_gb="${2:?--min-free-ram-gb needs a value}"; shift 2 ;;
    --allow-low-ram) allow_low_ram=1; shift ;;
    --no-claim) do_claim=0; shift ;;
    -h|--help)
      echo "usage: scripts/new_worktree.sh NAME [BASE] [--track track1|track2|track3|infra|research|other] [--hypothesis TEXT] [--owns a,b] [--min-free-gb 25] [--allow-low-disk] [--min-free-ram-gb 8] [--allow-low-ram] [--no-claim]"
      exit 0
      ;;
    --) shift; while [[ $# -gt 0 ]]; do pos+=("$1"); shift; done ;;
    -*) echo "error: unknown flag $1" >&2; exit 2 ;;
    *) pos+=("$1"); shift ;;
  esac
done

if [[ "${#pos[@]}" -lt 1 || "${#pos[@]}" -gt 2 ]]; then
  echo "usage: scripts/new_worktree.sh NAME [BASE] [options]" >&2
  exit 2
fi

case "$track" in
  track1|track2|track3|infra|research|other) ;;
  *) echo "error: invalid --track '$track' (expected track1|track2|track3|infra|research|other)" >&2; exit 2 ;;
esac

if [[ ! "$min_free_gb" =~ ^[0-9]+$ ]]; then
  echo "error: --min-free-gb must be a non-negative integer, got '$min_free_gb'" >&2
  exit 2
fi
if [[ ! "$min_free_ram_gb" =~ ^[0-9]+$ ]]; then
  echo "error: --min-free-ram-gb must be a non-negative integer, got '$min_free_ram_gb'" >&2
  exit 2
fi

name="${pos[0]}"
base="${pos[1]:-main}"

common=$(git -C "$(dirname "$0")/.." rev-parse --path-format=absolute --git-common-dir)  # this script's repository, from anywhere
main=${common%/.git}
parent_dir="$(dirname "$main")"
dir="$parent_dir/$(basename "$main")-${name//\//-}"

# Hard free-disk guard to prevent ENOSPC across concurrent agents
if [[ "$allow_low_disk" -eq 0 ]]; then
  avail_kb=$(df -Pk "$parent_dir" | awk 'NR==2 {print $4}')
  min_kb=$(( 10#$min_free_gb * 1024 * 1024 ))
  if [[ -n "$avail_kb" && "$avail_kb" -lt "$min_kb" ]]; then
    avail_gb=$(awk -v kb="$avail_kb" 'BEGIN {printf "%.1f", kb / (1024*1024)}')
    echo "ERROR: only ${avail_gb} GB free on ${parent_dir} (threshold: ${min_free_gb} GB)." >&2
    echo "Run '.venv/bin/python scripts/swarm_status.py worktree-audit' to inspect reclaimable worktrees, or pass --allow-low-disk." >&2
    exit 1
  fi
fi

# Hard available-RAM guard to prevent OOM storms across concurrent agents
if [[ "$allow_low_ram" -eq 0 && -r /proc/meminfo ]]; then
  avail_ram_kb=$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo)
  min_ram_kb=$(( 10#$min_free_ram_gb * 1024 * 1024 ))
  if [[ -n "$avail_ram_kb" && "$avail_ram_kb" -lt "$min_ram_kb" ]]; then
    avail_ram_gb=$(awk -v kb="$avail_ram_kb" 'BEGIN {printf "%.1f", kb / (1024*1024)}')
    echo "ERROR: only ${avail_ram_gb} GB RAM available (threshold: ${min_free_ram_gb} GB)." >&2
    echo "Wait for active workers to finish or check '.venv/bin/python scripts/swarm_status.py show', or pass --allow-low-ram." >&2
    exit 1
  fi
fi

git -C "$main" worktree add -b "$name" "$dir" "$base"
ln -s "$main/.venv" "$dir/.venv"
cd "$dir"
if [[ -x "$dir/.venv/bin/python" && -f "$dir/pipeline/paths.py" ]]; then
  .venv/bin/python -I pipeline/paths.py
fi

if [[ "$do_claim" -eq 1 && -f "$dir/scripts/swarm_status.py" ]]; then
  py_bin="$dir/.venv/bin/python"
  [[ -x "$py_bin" ]] || py_bin="python3"
  "$py_bin" "$dir/scripts/swarm_status.py" claim \
    "--branch=$name" \
    "--track=$track" \
    "--hypothesis=$hypothesis" \
    "--owns=$owns" \
    "--worktree=$dir" \
    --force || echo "WARNING: could not register swarm claim for $name" >&2
fi

if [[ -f "$dir/scripts/swarm_status.py" ]]; then
  py_bin="$dir/.venv/bin/python"
  [[ -x "$py_bin" ]] || py_bin="python3"
  "$py_bin" "$dir/scripts/swarm_status.py" cpu-budget || true
fi

echo "work in $dir; fast tests: scripts/run_tests.sh fast; full tests: scripts/run_tests.sh full"
