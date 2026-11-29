#!/usr/bin/env python3
"""CPU-only pinned scalar/official-Olympiad grading with complete denominator."""
from __future__ import annotations
import argparse
import atexit
from collections import defaultdict
import importlib.util
import json
import multiprocessing
from pathlib import Path
import time

from .common import atomic, dataset, jsonl, require, sha
from .mathverify_compat import final_box, initialize as initialize_mathverify, score_one


class GradingDeadline(RuntimeError):
    """Parent-enforced hard deadline; official code cannot catch this error."""


def official_child_main(adapter_path, grader_deps, connection):
    """One CPU-only process owns the official mutable MathJudger instance."""
    try:
        spec = importlib.util.spec_from_file_location('pinned_olympiad_adapter', adapter_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        require(callable(getattr(module, 'score_olympiad', None)), 'Adapter must implement score_olympiad(row, completion)')
        extra = module.initialize(Path(grader_deps)) if callable(getattr(module, 'initialize', None)) else {}
        connection.send({'ready': True, 'environment': extra})
        while True:
            request = connection.recv()
            if request is None:
                return
            row, completion = request
            try:
                result = module.score_olympiad(row, completion)
                connection.send({'result': result})
            except Exception as error:
                connection.send({'error': f'{type(error).__name__}: {error}'})
    except EOFError:
        return
    except BaseException as error:
        try:
            connection.send({'fatal': f'{type(error).__name__}: {error}'})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class OfficialProcessGrader:
    """Persistent spawned CPU child; a killed timed-out row is never retried."""
    def __init__(self, adapter, deps, timeout_seconds=30):
        self.adapter, self.deps = str(adapter), str(deps)
        # Production always uses 30. A shorter value is only a CPU-test seam.
        self.timeout_seconds = timeout_seconds
        self.context = multiprocessing.get_context('spawn')
        self.process = None
        self.connection = None
        self.environment = None
        self.start()
        atexit.register(self.close)

    def start(self):
        parent, child = self.context.Pipe()
        process = self.context.Process(target=official_child_main,
            args=(self.adapter, self.deps, child), daemon=True)
        process.start()
        child.close()
        self.process, self.connection = process, parent
        try:
            require(parent.poll(30), 'Official grader child initialization exceeded 30 seconds')
            ready = parent.recv()
            require(ready.get('ready'), f'Official grader initialization failed: {ready}')
            if self.environment is None:
                self.environment = ready['environment']
            else:
                require(ready['environment'] == self.environment, 'Official grader environment changed after child restart')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            if self.process.is_alive():
                self.process.kill()
            self.process.join(timeout=5)
            require(not self.process.is_alive(), 'CPU grader child did not exit after SIGKILL')
            self.process.close()
            self.process = None

    def __call__(self, row, completion):
        if self.process is None:
            self.start()
        try:
            self.connection.send((row, completion))
            if not self.connection.poll(self.timeout_seconds):
                self.close()
                raise GradingDeadline(f'Official Olympiad CPU child exceeded {self.timeout_seconds}-second wall deadline; killed without retrying question')
            message = self.connection.recv()
        except (EOFError, BrokenPipeError, OSError) as error:
            self.close()
            raise RuntimeError(f'Official grader child failed: {type(error).__name__}: {error}') from error
        if 'result' in message:
            return message['result']
        if 'fatal' in message:
            self.close()
        raise RuntimeError(message.get('error') or message.get('fatal') or 'Invalid CPU grader child result')


def grader(args):
    if args.grader_kind == 'mathverify':
        packages = initialize_mathverify(args.grader_deps)
        def score(row, completion):
            require(isinstance(row['answer'], str), 'Scalar Math-Verify gold must be a string; do not flatten Olympiad multi-answer lists')
            return score_one(row['answer'], completion)
        return score, {'kind': 'mathverify', 'packages': packages,
                       'compatibility_sha256': sha(Path(__file__).parent / 'mathverify_compat.py')}
    require(args.olympiad_adapter and args.olympiad_adapter.is_file(), 'Pinned official Olympiad adapter is required')
    score = OfficialProcessGrader(args.olympiad_adapter.resolve(), args.grader_deps.resolve())
    return score, {'kind': 'olympiad_official', 'adapter': str(args.olympiad_adapter.resolve()),
                                 'adapter_sha256': sha(args.olympiad_adapter), 'adapter_environment': score.environment,
                                 'per_question_wall_deadline_seconds': 30,
                                 'timeout_policy': 'parent hard-kills persistent CPU child; incorrect with explicit grading_error; next question gets new child; no question retry or denominator exclusion',
                                 'execution': 'persistent spawned CPU subprocess; one sequential mutable official judge; parent-enforced Pipe deadline'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path)
    p.add_argument('--label')
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--dataset-sha256', required=True)
    p.add_argument('--dataset-name', required=True)
    p.add_argument('--expected-count', type=int, required=True)
    p.add_argument('--grader-deps', type=Path, required=True)
    p.add_argument('--grader-kind', choices=['mathverify', 'olympiad'], default='mathverify')
    p.add_argument('--olympiad-adapter', type=Path, default=Path(__file__).with_name('olympiad_adapter.py'))
    p.add_argument('--official-source', type=Path, help='Pinned downloaded OlympiadBench source directory')
    p.add_argument('--self-check-only', action='store_true')
    args = p.parse_args()
    if args.official_source:
        import os
        os.environ['SDPO_OLYMPIAD_SOURCE'] = str(args.official_source.resolve())
    reference = dataset(args.dataset, args.dataset_sha256, args.expected_count, args.dataset_name)
    score, grader_contract = grader(args)
    if args.self_check_only:
        require(args.grader_kind == 'mathverify', 'Olympiad self-check must use official multi-answer extraction; run adapter self-check, do not stringify lists')
        unparsed = []
        for row in reference:
            result = score(row, r'\boxed{' + row['answer'] + '}')
            require(result['correct'], f'Gold self-check failed: {row["unique_id"]}')
            if not result['gold_parse_success']:
                unparsed.append(row['unique_id'])
        print(json.dumps({'status': 'pass', 'gold_self_matches': len(reference), 'unparsed_gold_ids': unparsed,
                          'grader_contract': grader_contract}, ensure_ascii=False))
        return
    require(args.results and args.label, 'Results/model label required')
    predictions, input_errors = {}, []
    for path in sorted(args.results.glob('shard_[0-9][0-9].jsonl')):
        for index, line in enumerate(path.read_text().splitlines(), 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                input_errors.append({'file': str(path), 'line': index, 'error': str(error)})
                continue
            uid = row['unique_id']
            require(uid not in predictions, 'Duplicate canonical prediction')
            predictions[uid] = row
    wanted = {r['unique_id'] for r in reference}
    require(set(predictions).issubset(wanted), 'Unexpected canonical question IDs')
    graded = []
    for index, gold in enumerate(reference):
        raw = predictions.get(gold['unique_id'])
        if raw is None:
            raw = dict(gold, completion='', completion_tokens=0, finish_reason='error', truncated=False,
                       generation_error='Missing canonical outcome; full denominator retained', error_kind='missing_prediction',
                       model_label=args.label, dataset_index=index)
        require(raw['problem'] == gold['problem'] and raw['answer'] == gold['answer']
                and raw['dataset_index'] == index and raw['model_label'] == args.label, 'Prediction identity/gold changed')
        score_start = time.monotonic()
        try:
            result = score(gold, raw.get('completion', ''))
            require(isinstance(result, dict) and type(result.get('correct')) is bool,
                    'Adapter must return an explicit bool correct')
            # The pinned official adapter reports caught judge failures as
            # grade_error. Preserve that evidence and expose one common count.
            result = dict(result)
            result['grading_error'] = result.get('grading_error') or result.get('grade_error')
            if result['grading_error']:
                result['correct'] = False
        except Exception as error:
            result = {'correct': False, 'grading_error': f'{type(error).__name__}: {error}',
                      'predicted_answer': final_box(raw.get('completion', '')),
                      'missing_box': final_box(raw.get('completion', '')) is None}
        result['grading_wall_seconds'] = time.monotonic() - score_start
        if raw.get('generation_error'):
            result['correct'] = False
        graded.append(dict(raw, **result))
    if isinstance(score, OfficialProcessGrader):
        score.close()
    require(len(graded) == args.expected_count, 'Do not drop missing/error questions')
    def groups(field):
        values = defaultdict(list)
        for row in graded:
            values[str(row.get(field, 'unknown'))].append(bool(row['correct']))
        return {k: {'total': len(v), 'correct': sum(v), 'accuracy': sum(v) / len(v)} for k, v in values.items()}
    correct = sum(bool(r['correct']) for r in graded)
    summary = {'model_label': args.label, 'dataset': args.dataset_name, 'dataset_sha256': args.dataset_sha256,
               'total': args.expected_count, 'correct': correct, 'accuracy': correct / args.expected_count,
               'accuracy_percent': 100 * correct / args.expected_count,
               'successful_generations': sum(not r.get('generation_error') for r in graded),
               'generation_errors': sum(bool(r.get('generation_error')) for r in graded),
               'grading_errors': sum(bool(r.get('grading_error')) for r in graded),
               'grading_deadlines': sum(str(r.get('grading_error') or '').startswith('GradingDeadline:') for r in graded),
               'truncated': sum(r.get('finish_reason') == 'length' for r in graded),
               'missing_boxes': sum(bool(r.get('missing_box')) for r in graded),
               'completion_tokens': sum(r.get('completion_tokens', 0) for r in graded),
               'input_read_errors': input_errors, 'grader_contract': grader_contract,
               'grader_sha256': sha(__file__), 'full_denominator_includes_errors': True,
               'per_subject': groups('subject'), 'per_level': groups('level'),
               'error_scope': 'Final canonical outcomes; immutable attempt history separately retains infrastructure failures and retries'}
    args.results.mkdir(parents=True, exist_ok=True)
    atomic(args.results / 'graded.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in graded))
    atomic(args.results / 'summary.json', json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    atomic(args.results / 'errors.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in graded if r.get('generation_error') or r.get('grading_error')))
    atomic(args.results / 'truncated_cases.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in graded if r.get('finish_reason') == 'length'))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
