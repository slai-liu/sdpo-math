"""Normalize the exact historical MATH-500, AMC23 and OlympiadBench subsets."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil

from .common import catalog, fingerprints, pinned, sha, write


def normalize_amc(original):
    normalized = []
    for index, row in enumerate(original):
        match = re.fullmatch(r'https://artofproblemsolving.com/wiki/index.php/(2023_AMC_12[AB])_Problems/Problem_(\d+)', row['url'])
        if not match or not math.isfinite(row['answer']) or row['answer'] != int(row['answer']):
            raise ValueError('Unexpected AMC question URL or non-integral scalar answer')
        exam, number = match.group(1), int(match.group(2))
        answer = str(int(row['answer']))
        import hashlib
        normalized.append({
            'unique_id': f'amc23:{exam}:Problem_{number}', 'problem': row['question'], 'answer': answer,
            'grading': {'kind': 'scalar', 'answers': [answer], 'answer_mode': 'single', 'precision': None},
            'dataset': 'amc23', 'source_id': row['id'], 'source_url': row['url'],
            'source_repository': 'math-ai/amc23', 'source_revision': '80815d37005feb82cd7f8fbc6901d5d3eff43057',
            'source_split': 'test', 'source_row_index': index,
            'origin_exam': exam, 'origin_problem_number': number,
            'origin_question_type': 'multiple_choice', 'benchmark_question_type': 'free_response',
            'benchmark_options_present': False,
            'problem_sha256': hashlib.sha256(row['question'].encode()).hexdigest(),
        })
    return normalized


def normalize_olympiad(original, source_dir):
    source = source_dir / 'inference/code/evaluators/evaluator.py'
    record = catalog()['files']['olympiadbench/official_source/inference/code/evaluators/evaluator.py']
    pinned(source, record)
    spec = importlib.util.spec_from_file_location('_official_olympiad_evaluator', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluator = module.Evaluator('metadata_only_prompt_render')
    evaluator.is_chinese, evaluator.is_math, evaluator.is_theorem_proving = False, True, False
    normalized = []
    for row in original:
        if (row['subject'], row['language'], row['modality'], row['question_type'], row['context']) != (
                'Math', 'English', 'Text-only', 'Open-ended', None):
            raise ValueError('Unexpected OlympiadBench subset row')
        if any(row.get('image_' + str(i)) is not None for i in range(1, 10)) or re.search(r'<(?:image|img)_\d+>', row['question']):
            raise ValueError('Image row in text-only OlympiadBench subset')
        if len(row['final_answer']) != 1 or not row['final_answer'][0].strip():
            raise ValueError('Expected one complete OlympiadBench answer string')
        metadata = {k: row[k] for k in ('answer_type', 'is_multiple_answer', 'unit')}
        prompt = evaluator.make_input(evaluator.make_prompt(metadata), row['question'])
        normalized.append({
            'unique_id': f'olympiadbench:OE_TO_maths_en_COMP:{row["id"]}',
            'problem': row['question'], 'user_prompt': prompt, 'answer': row['final_answer'][0],
            'grading': {'kind': 'olympiad_official', 'answers': row['final_answer'], 'answer_mode': 'all_components',
                        'precision': row['error'], 'answer_type': row['answer_type'],
                        'is_multiple_answer': row['is_multiple_answer'], 'unit': row['unit']},
            'subject': row['subject'], 'subfield': row['subfield'], 'source_id': row['id'],
            'subset': 'OE_TO_maths_en_COMP', 'split': 'train', 'source': 'Hothan/OlympiadBench',
            'source_revision': '91184b52131e7fc9455fef848035173aea8cc01a',
        })
    return normalized


def prepare(raw_dir, output):
    import pyarrow.parquet as pq
    if output.exists():
        raise FileExistsError(output)
    for name, record in catalog()['files'].items():
        if not name.startswith('math/'):
            pinned(raw_dir / name, record)
    output.mkdir(parents=True)
    shutil.copyfile(raw_dir / 'math500/test.jsonl', output / 'math500.jsonl')
    amc = normalize_amc(pq.read_table(raw_dir / 'amc23/test.parquet').to_pylist())
    olympiad = normalize_olympiad(pq.read_table(raw_dir / 'olympiadbench/OE_TO_maths_en_COMP.parquet').to_pylist(),
                                  raw_dir / 'olympiadbench/official_source')
    # Preserve original serializers as well as row contents: AMC compact, Olympiad default.
    for name, data in [('amc23', amc), ('olympiadbench', olympiad)]:
        options = {'ensure_ascii': False}
        if name == 'amc23':
            options['separators'] = (',', ':')
        (output / f'{name}.jsonl').write_text(''.join(json.dumps(r, **options) + '\n' for r in data), encoding='utf-8')
    receipt = {}
    for name in ('math500', 'amc23', 'olympiadbench'):
        path = output / f'{name}.jsonl'
        expected = fingerprints()[name]
        pinned(path, expected)
        if len(path.read_text(encoding='utf-8').splitlines()) != expected['rows']:
            raise ValueError(f'Unexpected benchmark denominator: {name}')
        receipt[name] = {'file': str(path), 'count': expected['rows'], 'sha256': sha(path)}
    write(output / 'manifest.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw_dir.resolve(), args.output.resolve()), indent=2))


if __name__ == '__main__':
    main()
