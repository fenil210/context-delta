#!/usr/bin/env bash
# CPU environment. There is no GPU on the Stage-0 machine, and the default
# PyPI torch wheel pulls CUDA libraries.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv venv
./venv/bin/pip install -U pip
./venv/bin/pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install -r requirements.txt
./venv/bin/pip install -e . --no-deps
