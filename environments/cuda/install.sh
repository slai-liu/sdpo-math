#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
python_exe="${PYTHON:-python}"
"$python_exe" -m pip install "setuptools>=69" wheel
"$python_exe" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
"$python_exe" -m pip install -r "$root/environments/requirements-training.txt"
PYTHON="$python_exe" "$root/scripts/install_upstream.sh"
"$python_exe" -m pip install --no-build-isolation --no-deps -e "$root"
"$python_exe" -m pip check
