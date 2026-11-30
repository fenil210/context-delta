#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
PY=python3
if [[ -x venv/bin/python ]]; then
  PY=venv/bin/python
fi
exec "$PY" -u -m hybridmem.eval.run_stage0 "$@"
