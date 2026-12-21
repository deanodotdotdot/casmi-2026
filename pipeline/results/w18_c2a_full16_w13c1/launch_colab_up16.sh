#!/usr/bin/env bash
set -euo pipefail

# Hard shell watchdog for Wave 18 Class 2A Exp 4 Colab L4 up_to_16 per-scan scoring.
# ALWAYS stops session w18-c2a-full16 on exit, error, or timeout.
SESSION="${1:-w18-c2a-full16}"
shift || true

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
META_DIR="${ROOT}/build/w18_c2a_full16_w13c1/up16_scored/colab_meta"

cleanup() {
    local cfg="${META_DIR}/colab/sessions_${SESSION}.json"
    if [[ -f "${cfg}" ]]; then
        timeout 30 colab --config "${cfg}" stop -s "${SESSION}" >/dev/null 2>&1 || true
    fi
    timeout 30 colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

cd "${ROOT}"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  timeout --signal=TERM 12600 \
  .venv/bin/python -I -u pipeline/results/w18_c2a_full16_w13c1/colab_score_up16.py \
  -s "${SESSION}" --gpu L4 --fallback-t4 --alloc-rounds 30 --round-pause-s 90 --max-cu-budget 5.5 --timeout-seconds 10800 "$@"
