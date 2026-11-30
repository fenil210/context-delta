#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=python3
if [[ -x venv/bin/python ]]; then
  PY=venv/bin/python
fi
exec "$PY" -u -m hybridmem.eval.verdict "$@"
