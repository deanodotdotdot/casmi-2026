#!/usr/bin/env bash
set -euo pipefail

# Hard shell watchdog for Wave 16 Exp 4A Colab GPU scoring (budget <= 2.5 CU).
# Always stops the named Colab session on exit or timeout.
SESSION="${1:-w16-anacross-audit}"
shift || true

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
META_DIR="${ROOT}/build/w16_anacross_audit/scored/colab_meta"

cleanup() {
    local cfg="${META_DIR}/colab/sessions_${SESSION}.json"
    if [[ -f "${cfg}" ]]; then
        timeout 30 colab --config "${cfg}" stop -s "${SESSION}" >/dev/null 2>&1 || true
    else
        timeout 30 colab stop -s "${SESSION}" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT INT TERM

cd "${ROOT}"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  timeout --signal=TERM 3600 \
  .venv/bin/python -I -u pipeline/results/w16_anacross_audit/colab_score_bundles.py \
  -s "${SESSION}" --max-cu-budget 2.5 --timeout-seconds 3000 "$@"
