"""Download immutable public source files into a user-selected data directory.

No data is distributed in this repository. Review the linked source terms in
docs/DATA_AND_EVALUATION.md before retrieving or redistributing source content.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import urllib.request

from .common import catalog, pinned


def download(output, groups):
    for name, record in catalog()["files"].items():
        if name.split("/", 1)[0] not in groups:
            continue
        path = output / name
        if path.exists():
            pinned(path, record)
            print(f"verified {name}")
            continue
        request = urllib.request.Request(record["url"], headers={"User-Agent": "sdpo-math-pinned-reproduction"})
        with urllib.request.urlopen(request, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError(f"Download checksum mismatch: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
        print(f"downloaded {name} sha256={record['sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=("math", "math500", "amc23", "olympiadbench"),
                        default=["math", "math500", "amc23", "olympiadbench"])
    args = parser.parse_args()
    download(args.output.resolve(), set(args.groups))


if __name__ == "__main__":
    main()
