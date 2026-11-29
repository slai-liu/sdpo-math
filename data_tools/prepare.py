"""Rebuild the historical MATH train/development/probe split on CPU.

Adapted from src/sdpo_math_study/prepare.py; hash sampling, deduplication and
near-neighbor quarantine preserve the historical implementation.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from scipy.sparse import csr_matrix

from .common import catalog, fingerprints, normalize, pinned, read, rows, sha, stable_order, write, write_rows
from evaluation.mathverify_compat import final_box

REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
DEV_SIZE = 500
PROBE_SIZE = 64
SPLIT_SEED = "math-study-v1"

def gram_matrix(strings):
    vocabulary = {}
    columns, offsets = [], [0]
    for text in strings:
        grams = {text[k:k + 4] for k in range(max(1, len(text) - 3))}
        columns.extend(sorted(vocabulary.setdefault(k, len(vocabulary)) for k in sorted(grams)))
        offsets.append(len(columns))
    return csr_matrix((np.ones(len(columns), dtype=np.int32), np.asarray(columns), np.asarray(offsets)),
                      shape=(len(strings), len(vocabulary)))


def close_pairs(left, right, same_collection=False):
    """Find exact candidates at 4-gram Jaccard >= 0.90 using sparse intersections."""
    lengths_left = np.diff(left.indptr)
    lengths_right = np.diff(right.indptr)
    transpose = right.T.tocsr()
    for start in range(0, left.shape[0], 96):
        hit = (left[start:start + 96] @ transpose).tocoo()
        a, b = hit.row + start, hit.col
        union = lengths_left[a] + lengths_right[b] - hit.data
        selected = (10 * hit.data >= 9 * union) & (a > b if same_collection else True)
        for i, j, score in zip(a[selected], b[selected], hit.data[selected] / union[selected], strict=True):
            yield int(i), int(j), float(score)


def load_training(raw_dir):
    import pyarrow.parquet as pq
    data, invalid = [], []
    for name, source in catalog()["files"].items():
        if not name.startswith("math/"):
            continue
        path = raw_dir / name
        pinned(path, source)
        original = pq.read_table(path).to_pylist()
        if len(original) != source["rows"]:
            raise ValueError(f"Unexpected MATH shard size: {name}")
        subject = Path(name).name.removesuffix("_train.parquet")
        for offset, row in enumerate(original):
            uid = f"math-train:{subject}:{offset}"
            answer = final_box(row["solution"])
            level = re.fullmatch(r"Level ([1-5])", row["level"] or "")
            if not answer or not answer.strip() or not level:
                invalid.append({"unique_id": uid, "reason": "missing_final_box" if not answer else "invalid_level_or_empty_label"})
                continue
            data.append({"unique_id": uid, "problem": row["problem"], "answer": answer,
                         "subject": row["type"], "level": int(level[1]),
                         "source": {"repo_id": "EleutherAI/hendrycks_math", "revision": REVISION, "split": "train",
                                    "config": subject, "row_index": offset, "parquet_sha256": source["sha256"]}})
    if len(data) + len(invalid) != 7500:
        raise ValueError("Expected all 7,500 original MATH train rows")
    return data, invalid


def representative_order(groups, data):
    buckets = defaultdict(list)
    for indices in groups.values():
        first = min(indices, key=lambda i: stable_order(SPLIT_SEED + "-representative", data[i]["unique_id"]))
        row = data[first]
        buckets[(row["subject"], row["level"])].append((first, indices))
    order = []
    for key, items in sorted(buckets.items()):
        items.sort(key=lambda item: stable_order(SPLIT_SEED, data[item[0]]["unique_id"]))
        for rank, (index, cluster) in enumerate(items):
            order.append(((rank + 0.5) / len(items), key, index, cluster))
    return sorted(order)


def prepare(output, raw_dir, benchmarks):
    if output.exists():
        raise FileExistsError(output)
    heldout = []
    for name in ("math500", "amc23", "olympiadbench"):
        path = benchmarks / f"{name}.jsonl"
        expected = fingerprints()[name]
        pinned(path, expected)
        examples = rows(path)
        if len(examples) != expected["rows"]:
            raise ValueError(f"Holdout denominator changed: {name}")
        heldout.extend((name, row) for row in examples)

    candidates, invalid = load_training(raw_dir)
    normalized = [normalize(row["problem"]) for row in candidates]
    held_normalized = [normalize(row["problem"]) for _, row in heldout]
    matrix = gram_matrix(normalized + held_normalized)
    n = len(candidates)
    held_matches = defaultdict(dict)
    exact_test = defaultdict(list)
    for j, text in enumerate(held_normalized):
        exact_test[text].append(j)
    for i, text in enumerate(normalized):
        if text in exact_test:
            held_matches[i].update((j, 1.0) for j in exact_test[text])
    for i, j, score in close_pairs(matrix[:n], matrix[n:]):
        held_matches[i][j] = max(score, held_matches[i].get(j, 0.0))
    quarantine = []
    for i, matches in sorted(held_matches.items()):
        quarantine.append({"unique_id": candidates[i]["unique_id"], "matches": [
            {"dataset": heldout[j][0], "unique_id": heldout[j][1]["unique_id"], "jaccard": score,
             "exact": normalized[i] == held_normalized[j]} for j, score in sorted(matches.items())]})

    retained, seen, duplicate = [], {}, []
    for i, text in enumerate(normalized):
        if i in held_matches:
            continue
        if text in seen:
            duplicate.append({"unique_id": candidates[i]["unique_id"], "canonical": candidates[seen[text]]["unique_id"]})
            continue
        seen[text] = i
        retained.append(i)
    corpus = [candidates[i] for i in retained]
    parent = list(range(len(corpus)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    train_matrix = matrix[retained]
    for i, j, _ in close_pairs(train_matrix, train_matrix, same_collection=True):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i in range(len(corpus)):
        groups[find(i)].append(i)
    ranked = representative_order(groups, corpus)
    sample = ranked[:DEV_SIZE + PROBE_SIZE]
    # Within the held-out clusters, distribute probe slots across the same ordered strata.
    probe_positions = {int(i * len(sample) / PROBE_SIZE) for i in range(PROBE_SIZE)}
    reserved = set()
    dev, probe, siblings = [], [], []
    for position, (_, _, representative, cluster) in enumerate(sample):
        (probe if position in probe_positions else dev).append(corpus[representative])
        reserved.update(cluster)
        siblings.extend({"unique_id": corpus[i]["unique_id"], "held_out_representative": corpus[representative]["unique_id"]}
                        for i in cluster if i != representative)
    train = [row for i, row in enumerate(corpus) if i not in reserved]
    if len(train) + len(dev) + len(probe) + len(siblings) + len(quarantine) + len(duplicate) + len(invalid) != 7500:
        raise AssertionError("Every original row must have exactly one disposition")
    if len(dev) != DEV_SIZE or len(probe) != PROBE_SIZE:
        raise AssertionError("Unexpected study split sizes")
    output.mkdir(parents=True)
    splits = {label: write_rows(output / f"{label}.jsonl", items) for label, items in
              (("train", train), ("development", dev), ("probe", probe))}
    audit = {"invalid": invalid, "test_neighbors": quarantine, "duplicate_train": duplicate,
             "other_members_of_held_out_train_clusters": siblings,
             "non_singleton_component_count": sum(len(g) > 1 for g in groups.values())}
    write(output / "overlap_audit.json", audit)
    receipt = {"source": {"repo_id": "EleutherAI/hendrycks_math", "revision": REVISION, "split": "train"},
               "source_rows": 7500, "raw_dir": str(raw_dir), "benchmarks_dir": str(benchmarks),
               "source_catalog_sha256": sha(Path(__file__).with_name("sources.json")),
               "split_seed": SPLIT_SEED,
               "normalization": "NFKC, TeX display fraction aliases, whitespace ignored, case preserved",
               "near_threshold_character_4gram_jaccard": 0.90,
               "gold_extraction": "last balanced boxed/fbox label from original train solution",
               "splits": splits, "exclusions": {k: len(v) for k, v in audit.items() if isinstance(v, list)},
               "model_output_used_for_selection": False,
               "semantic_duplicate_audit": "lexical character 4-gram neighbors only; semantic equivalence not certified"}
    for label, info in splits.items():
        expected = fingerprints()[label]
        if info["sha256"] != expected["sha256"] or info["rows"] != expected["rows"]:
            raise ValueError(f"Historical split fingerprint mismatch: {label}")
    write(output / "manifest.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Root produced by data_tools.download")
    parser.add_argument("--benchmarks", type=Path, required=True, help="Root produced by data_tools.benchmarks")
    parser.add_argument("--output", type=Path, required=True, help="New directory; never overwrite a frozen split")
    args = parser.parse_args()
    result = prepare(args.output.resolve(), args.raw_dir.resolve(), args.benchmarks.resolve())
    import json
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
