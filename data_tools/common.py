"""CPU-only helpers shared by historical data preparation tools."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_rows(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in data:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return {"path": str(path), "rows": len(data), "sha256": sha(path),
            "subjects": dict(Counter(r.get("subject", "unknown") for r in data)),
            "levels": dict(Counter(r.get("level", "unknown") for r in data))}


def normalize(problem):
    text = unicodedata.normalize("NFKC", problem).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return re.sub(r"\s+", "", text)


def stable_order(salt, key):
    return hashlib.sha256(f"{salt}:{key}".encode()).digest()


def catalog():
    return read(Path(__file__).with_name("sources.json"))


def pinned(path, record):
    if sha(path) != record["sha256"]:
        raise ValueError(f"Pinned source checksum changed: {path}")


def fingerprints():
    return read(Path(__file__).with_name("fingerprints.json"))
