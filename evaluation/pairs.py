"""Matched four-cell statistics and the historical paired question bootstrap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from .common import jsonl, read, sha, write_new


def interval(values):
    if not values:
        raise ValueError('Paired comparison needs at least one question')
    rng = random.Random(42)
    n = len(values)
    estimates = sorted(100 * sum(rng.choices(values, k=n)) / n for _ in range(4000))
    return [estimates[100], estimates[3899]]


def paired_statistics(candidate, reference, *, allow_errors=False):
    if not candidate or len(candidate) != len(reference):
        raise ValueError('Paired evaluation denominators differ or are empty')
    a = {r['unique_id']: r for r in candidate}
    b = {r['unique_id']: r for r in reference}
    if len(a) != len(candidate) or len(b) != len(reference) or a.keys() != b.keys():
        raise ValueError('Paired evaluation question IDs differ or are duplicated')
    cells = {'both_correct': 0, 'gain': 0, 'loss': 0, 'both_incorrect': 0}
    changes = []
    for uid, x in a.items():
        y = b[uid]
        for field in ('problem', 'answer', 'prompt', 'prompt_tokens'):
            if field not in x or field not in y or x[field] != y[field]:
                raise ValueError(f'Paired evaluation {field} differs for {uid}')
        if not allow_errors and any(r.get(k) for r in (x, y) for k in ('generation_error', 'grading_error')):
            raise ValueError(f'Paired evaluation contains an error for {uid}; inspect errors or explicitly allow them')
        if type(x.get('correct')) is not bool or type(y.get('correct')) is not bool:
            raise ValueError('Paired correctness must be explicit bool values')
        cells['both_correct' if x['correct'] and y['correct'] else 'gain' if x['correct'] else 'loss' if y['correct'] else 'both_incorrect'] += 1
        changes.append(int(x['correct']) - int(y['correct']))
    total = len(candidate)
    return {'questions': total, 'four_cells': cells,
            'candidate_accuracy': sum(r['correct'] for r in candidate) / total,
            'reference_accuracy': sum(r['correct'] for r in reference) / total,
            'delta_pp': 100 * sum(changes) / total, 'gains': cells['gain'], 'losses': cells['loss'],
            'paired_95_pp': interval(changes),
            'bootstrap': {'seed': 42, 'replicates': 4000, 'sorted_indices': [100, 3899]},
            'errors_explicitly_allowed': allow_errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True, help='Candidate evaluation directory')
    parser.add_argument('--reference', type=Path, required=True, help='Reference evaluation directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-errors', action='store_true')
    args = parser.parse_args()
    left, right = [read(p / 'contract.json') for p in (args.candidate, args.reference)]
    ignored = {'model', 'model_label', 'model_metadata_sha256', 'model_revision'}
    changed = {k for k in left.keys() | right.keys() if k not in ignored and left.get(k) != right.get(k)}
    if changed:
        raise ValueError(f'Paired inference contracts differ: {sorted(changed)}')
    left_summary, right_summary = [read(p / 'summary.json') for p in (args.candidate, args.reference)]
    if left_summary['grader_contract'] != right_summary['grader_contract'] or left_summary['grader_sha256'] != right_summary['grader_sha256']:
        raise ValueError('Paired grader contracts differ')
    candidate, reference = [p / 'graded.jsonl' for p in (args.candidate, args.reference)]
    result = paired_statistics(jsonl(candidate), jsonl(reference), allow_errors=args.allow_errors)
    result.update(candidate_sha256=sha(candidate), reference_sha256=sha(reference))
    write_new(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
