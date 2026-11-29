#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
target="${1:-$root/.upstream/SDPO}"
source="${SDPO_UPSTREAM_SOURCE:-https://github.com/lasgroup/SDPO.git}"
pin="$(cat "$root/upstream/sdpo-revision.txt")"
python_exe="${PYTHON:-python}"
if [[ ! -d "$target/.git" ]]; then
    git init -q "$target"
fi
if ! git -C "$target" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$target" fetch --no-tags --depth=1 "$source" "$pin"
    git -C "$target" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$target" rev-parse HEAD)" = "$pin"
patch="$root/upstream/token-details.patch"
if ! git -C "$target" apply --reverse --check "$patch" >/dev/null 2>&1; then
    git -C "$target" apply --check "$patch"
    git -C "$target" apply "$patch"
fi
(
    cd "$target"
    sha256sum --check "$root/upstream/source-sha256.txt"
)
"$python_exe" -m pip install --no-deps --no-build-isolation -e "$target"
