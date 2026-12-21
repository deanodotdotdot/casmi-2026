#!/usr/bin/env bash
# W16-1A AnaCross GPU scoring under a hard shell watchdog: an outer `timeout` around the launcher, and an EXIT trap
# that stops the Colab session with its own isolated config (the launcher itself also always stops it).
# Per-GPU timeouts and the cumulative 3.0 CU cap are computed inside colab_score_anacross.py from the shared ledger.
# WALL (default 9000 s) bounds the whole launch: at most one T4 session (<= 2.5 CU = 7500 s) plus allocation rounds.
# Usage (only after the coordinator's approval and the reviewer's pre-GPU PASS):
#   pipeline/results/w16_reach_ana_ma1a/launch_colab.sh [--tag main] [--resume-tar <tar>] [--dry-run]
set -u
cd "$(dirname "$0")/../../.."
S="${S:-w16-ana}"
OUTD="${OUTD:-build/w16_reach_ana_ma1a/colab_run}"
STOP="$(.venv/bin/python -I -c "
import shlex, sys
from pathlib import Path
sys.path.insert(0, '.')
from pipeline.colab_client import build_stop_cmd, session_config_path
print(shlex.join(build_stop_cmd('$S', session_config_path('$S', Path('$OUTD') / 'colab_meta'))))
")"
trap "echo 'watchdog: $STOP'; $STOP || true" EXIT
timeout --signal=TERM --kill-after=120 "${WALL:-9000}" \
  .venv/bin/python -u -I pipeline/results/w16_reach_ana_ma1a/colab_score_anacross.py -s "$S" --out-dir "$OUTD" "$@"
