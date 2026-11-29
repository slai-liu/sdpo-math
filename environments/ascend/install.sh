#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
python_exe="${PYTHON:-python}"
"$python_exe" - <<'PY'
import importlib.metadata as m
for name, wanted in {"torch": "2.10.0", "torch-npu": "2.10.0.post4", "torchvision": "0.25.0"}.items():
    got = m.version(name)
    if got.split("+", 1)[0] != wanted:
        raise SystemExit(f"Install the matching Ascend {name} {wanted} wheel. Found {got}.")
PY
"$python_exe" -m pip install "setuptools>=69" wheel
"$python_exe" -m pip install -r "$root/environments/requirements-training.txt"
PYTHON="$python_exe" "$root/scripts/install_upstream.sh"
"$python_exe" -m pip install --no-build-isolation --no-deps -e "$root"
"$python_exe" -m pip check
