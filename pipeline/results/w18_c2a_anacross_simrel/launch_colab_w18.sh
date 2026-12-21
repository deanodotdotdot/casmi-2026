#!/usr/bin/env bash
set -euo pipefail

# Hard shell watchdog for Wave 18 Class 2A Exp 3 Colab GPU run (budget <= 6.0 CU).
# Always stops the named Colab session on exit, interrupt, or timeout.
SESSION="${1:-w18-c2a-anacross-simrel}"
shift || true

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

cleanup() {
    for sub in scored scored_p2; do
        local cfg="${ROOT}/build/w18_c2a_anacross_simrel/${sub}/colab_meta/colab/sessions_${SESSION}.json"
        if [[ -f "${cfg}" ]]; then
            timeout 30 colab --config "${cfg}" stop -s "${SESSION}" >/dev/null 2>&1 || true
        fi
    done
    timeout 30 colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

cd "${ROOT}"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  timeout --signal=TERM 11400 \
  .venv/bin/python -I -u pipeline/results/w18_c2a_anacross_simrel/colab_run_w18.py \
  -s "${SESSION}" --max-cu-budget 6.0 --timeout-seconds 10800 "$@"
