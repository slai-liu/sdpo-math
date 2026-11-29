#!/usr/bin/env bash
set -euo pipefail
python_exe="${PYTHON:-python}"
"$python_exe" -m pip install vllm==0.20.1 --extra-index-url https://download.pytorch.org/whl/cu129
"$python_exe" -m pip check
