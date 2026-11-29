"""Generate deterministic, distinct-question historical training schedules."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .common import catalog, fingerprints, pinned, read, rows, sha, stable_order, write, write_rows

LEVEL_WEIGHTS = {'qwen15b': {1: 8, 2: 20, 3: 24, 4: 24, 5: 24},
                 'qwen7b': {1: 6, 2: 16, 3: 23, 4: 25, 5: 30}}


def selection_metadata():
    return read(Path(__file__).with_name('historical_selection.json'))


def eligible(roster):
    metadata = selection_metadata()
    excluded = set(metadata['excluded_unparsed_training_labels']) | set(metadata['excluded_overlong_training_prompts'])
    return [r for r in roster if r['unique_id'] not in excluded]


def classic_schedule(roster, seed, count):
    return sorted(roster, key=lambda r: stable_order(f'math-sdpo-study:{seed}', r['unique_id']))[:count]


def difficulty_schedule(roster, seed, count, coverage):
    total = sum(d['groups'] for d in coverage.values())
    if total <= 0:
        raise ValueError('Training-only probe coverage must contain positive group counts')
    mean_mixed = sum(d['mixed'] for d in coverage.values()) / total
    rates = {int(level): (d['mixed'] + 10 * mean_mixed) / (d['groups'] + 10)
             for level, d in coverage.items()}
    focus = set(sorted(rates, key=lambda level: (-rates[level], level))[:2])
    ordered = sorted(roster, key=lambda r: stable_order(f'difficulty-screen:{seed}', r['unique_id']))
    broad_count = round(0.35 * count)
    selected = ordered[:broad_count]
    selected += [r for r in ordered[broad_count:] if r['level'] in focus][:count - broad_count]
    selected.sort(key=lambda r: stable_order(f'difficulty-interleave:{seed}', r['unique_id']))
    return selected, {'selected_levels': sorted(focus), 'smoothed_mixed_rates': rates,
                      'unconditional_selection_share': .35,
                      'coverage_source': 'training-only probe; no formal evaluation outcomes'}


def long_schedule(roster, label, seed, steps, questions):
    """Historical study-v2 weighted fair scheduling by level and subject."""
    strata = defaultdict(list)
    for question in roster:
        strata[(question['level'], question['subject'])].append(question)
    for group in strata.values():
        group.sort(key=lambda q: stable_order(f'long-sdpo:{seed}', q['unique_id']), reverse=True)
    per_level = Counter(q['level'] for q in roster)
    weights = {group: LEVEL_WEIGHTS[label][group[0]] / 100
               * (0.5 * len(examples) / per_level[group[0]] + 0.5 / sum(k[0] == group[0] for k in strata))
               for group, examples in strata.items()}
    taken, result = Counter(), []
    for step in range(steps):
        block = []
        for _ in range(questions):
            available = [key for key, bank in strata.items() if bank]
            if not available:
                raise ValueError('Schedule exceeds eligible distinct training questions')
            group = min(available, key=lambda k: ((taken[k] + 0.5) / weights[k], k))
            block.append(strata[group].pop())
            taken[group] += 1
        result.extend(sorted(block, key=lambda q: stable_order(f'long-interleave:{seed}:{step}', q['unique_id'])))
    return result


def add_references(data, raw_dir, mode):
    """Join source-author solutions only after pinned train identity checks.

    These references are privileged train annotations, never student successes.
    Prefix mode uses the historical last-box substring boundary, preserving
    earlier appearances of the answer in the derivation.
    """
    import pyarrow.parquet as pq
    from evaluation.mathverify_compat import final_box
    shards = {}
    for row in data:
        source = row['source']
        if source.get('split') != 'train' or source.get('repo_id') != 'EleutherAI/hendrycks_math' or source.get('revision') != catalog()['math_revision']:
            raise ValueError('Only pinned MATH train solutions may enter teacher reference context')
        name = f"math/{source['config']}_train.parquet"
        record = catalog()['files'][name]
        if source['parquet_sha256'] != record['sha256']:
            raise ValueError('Training reference source fingerprint changed')
        if name not in shards:
            pinned(raw_dir / name, record)
            shards[name] = pq.read_table(raw_dir / name, columns=['problem', 'solution']).to_pylist()
        original = shards[name][source['row_index']]
        if original['problem'] != row['problem'] or final_box(original['solution']) != row['answer']:
            raise ValueError('Training reference problem/gold identity changed')
        reference = original['solution']
        if mode == 'prefix':
            end = max(reference.rfind('\\boxed'), reference.rfind('\\fbox'))
            if end < 0 or len(reference[:end].strip()) < 24:
                raise ValueError('Historical prefix requires a nontrivial derivation before final answer box')
            reference = reference[:end]
        yield dict(row, train_reference=reference, train_reference_kind=mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New JSONL file in execution order')
    parser.add_argument('--seed', type=int, choices=(42, 1729), required=True)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--questions-per-batch', type=int, default=32)
    parser.add_argument('--strategy', choices=('classic', 'difficulty', 'long'), default='classic')
    parser.add_argument('--model-label', choices=('qwen15b', 'qwen7b'), default='qwen15b')
    parser.add_argument('--coverage', type=Path, help='Optional training-only by_level_at_8 coverage JSON')
    parser.add_argument('--reference', choices=('none', 'complete', 'prefix'), default='none')
    parser.add_argument('--raw-dir', type=Path, help='Required when --reference is complete or prefix')
    args = parser.parse_args()
    if args.steps <= 0 or args.questions_per_batch <= 0:
        parser.error('Steps and questions per batch must be positive')
    if args.reference != 'none' and args.raw_dir is None:
        parser.error('--reference requires --raw-dir')
    pinned(args.train, fingerprints()['train'])
    roster = eligible(rows(args.train))
    if len(roster) != selection_metadata()['eligible_training_questions']:
        raise ValueError('Historical eligible training roster changed')
    count = args.steps * args.questions_per_batch
    details = {}
    if args.strategy == 'classic':
        selected = classic_schedule(roster, args.seed, count)
    elif args.strategy == 'difficulty':
        coverage = read(args.coverage) if args.coverage else selection_metadata()['difficulty_coverage'][args.model_label]['by_level_at_8']
        selected, details = difficulty_schedule(roster, args.seed, count, coverage)
        details['probe_seed'] = 'user supplied' if args.coverage else 42
        details['status'] = 'historical reproduction' if args.seed == 42 and not args.coverage else 'deterministic extension; not a historical trained result'
    else:
        selected = long_schedule(roster, args.model_label, args.seed, args.steps, args.questions_per_batch)
    if len(selected) != len({r['unique_id'] for r in selected}) or len(selected) != count:
        raise ValueError('Not enough distinct questions for requested schedule')
    if args.reference != 'none':
        selected = list(add_references(selected, args.raw_dir.resolve(), args.reference))
    metadata = write_rows(args.output, selected)
    key = f'classic_seed{args.seed}' if args.strategy == 'classic' else f'difficulty_seed{args.seed}_{args.model_label}'
    expected = fingerprints().get(key)
    if expected and args.steps == 20 and args.questions_per_batch == 32 and args.reference == 'none' and not args.coverage:
        pinned(args.output, expected)
    receipt = dict(metadata, seed=args.seed, strategy=args.strategy, steps=args.steps,
                   questions_per_batch=args.questions_per_batch, train_sha256=sha(args.train),
                   reference=args.reference, reference_origin='source-author train solution; privileged teacher context' if args.reference != 'none' else None,
                   distinct_without_replacement=True, details=details)
    write(args.output.with_suffix('.manifest.json'), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
