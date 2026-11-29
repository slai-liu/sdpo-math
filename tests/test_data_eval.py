"""Portable CPU tests; synthetic examples contain no redistributed benchmark data."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from data_tools.common import normalize, sha, stable_order
from data_tools.schedule import classic_schedule, difficulty_schedule, eligible, long_schedule
from evaluation.common import USER, dataset, user_content
from evaluation.generate import messages, sampling_options
from evaluation.mathverify_compat import final_box
from evaluation.pairs import paired_statistics


class DataEvaluationTests(unittest.TestCase):
    def test_cpu_imports_do_not_load_inference_backend(self):
        result = subprocess.run([sys.executable, '-B', '-c',
            "import data_tools.download, data_tools.benchmarks, data_tools.schedule; "
            "import evaluation.generate, evaluation.grade_benchmark, evaluation.olympiad_adapter; "
            "import sys; assert 'vllm' not in sys.modules; assert 'torch_npu' not in sys.modules"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_balanced_final_box_and_escaped_braces(self):
        self.assertEqual(final_box(r'first \boxed{0}; then \fbox{\frac{1}{2}}'), r'\frac{1}{2}')
        self.assertEqual(final_box(r'\boxed{\{a\}}'), r'\{a\}')
        self.assertIsNone(final_box(r'\boxed{unfinished'))
        self.assertIsNone(final_box('no final answer'))

    def test_normalization_preserves_case_and_fraction_semantics(self):
        self.assertEqual(normalize('Ａ  \\dfrac{1}{2}\n'), 'A\\frac{1}{2}')
        self.assertNotEqual(normalize('A'), normalize('a'))

    def test_classic_seeds_are_distinct_deterministic_without_replacement(self):
        roster = [dict(unique_id=f'question:{i}', level=i % 5 + 1, subject='Algebra') for i in range(100)]
        for seed in (42, 1729):
            first = classic_schedule(roster, seed, 40)
            self.assertEqual(first, classic_schedule(list(reversed(roster)), seed, 40))
            self.assertEqual(len({r['unique_id'] for r in first}), 40)
            self.assertEqual([r['unique_id'] for r in first],
                             [r['unique_id'] for r in sorted(roster, key=lambda r: stable_order(f'math-sdpo-study:{seed}', r['unique_id']))[:40]])
        self.assertNotEqual(classic_schedule(roster, 42, 40), classic_schedule(roster, 1729, 40))

    def test_historical_unparsed_train_labels_are_excluded(self):
        rows = [{'unique_id': 'math-train:algebra:1556'}, {'unique_id': 'synthetic:valid'}]
        self.assertEqual(eligible(rows), [rows[1]])

    def test_difficulty_uses_smoothed_training_only_mixed_success(self):
        roster = [dict(unique_id=f'q:{i}', level=i % 5 + 1, subject='Algebra') for i in range(300)]
        coverage = {str(i): {'groups': 10, 'mixed': n} for i, n in enumerate([0, 4, 9, 6, 1], start=1)}
        selected, metadata = difficulty_schedule(roster, 42, 100, coverage)
        self.assertEqual(metadata['selected_levels'], [3, 4])
        self.assertEqual(len(selected), 100)
        self.assertEqual(len({r['unique_id'] for r in selected}), 100)
        self.assertGreaterEqual(sum(r['level'] in {3, 4} for r in selected), 65)
        self.assertEqual(selected, difficulty_schedule(roster, 42, 100, coverage)[0])

    def test_long_schedule_supports_both_seeds_and_budget(self):
        roster = [dict(unique_id=f'q:{i}', level=i % 5 + 1, subject='Algebra' if i % 2 else 'Geometry') for i in range(300)]
        for seed in (42, 1729):
            result = long_schedule(roster, 'qwen7b', seed, 5, 16)
            self.assertEqual(len(result), 80)
            self.assertEqual(len({r['unique_id'] for r in result}), 80)
            self.assertGreater(sum(r['level'] == 5 for r in result), sum(r['level'] == 1 for r in result))

    def test_near_duplicate_jaccard_and_components(self):
        try:
            from data_tools.prepare import close_pairs, gram_matrix
        except ModuleNotFoundError:
            self.skipTest('data preparation requires numpy and scipy')
        matrix = gram_matrix(['abcdefghij', 'abcdefghij', 'ZYXWVUTSRQ'])
        self.assertEqual(list(close_pairs(matrix, matrix, same_collection=True)), [(1, 0, 1.0)])

    def test_chat_template_and_greedy_16k_contract(self):
        row = dict(problem='Compute 1+1.')
        self.assertEqual(messages(row, 'math500')[1]['content'], USER.replace('{problem}', row['problem']))
        self.assertEqual(sampling_options()['max_tokens'], 16384)
        self.assertEqual(sampling_options()['stop_token_ids'], [151645, 151643])
        self.assertEqual(sampling_options()['temperature'], 0)
        with self.assertRaises(RuntimeError):
            user_content(dict(row, user_prompt='altered prompt'), 'math500')
        self.assertEqual(user_content(dict(row, user_prompt='official instruction'), 'olympiadbench'), 'official instruction')

    def test_dataset_checksum_and_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.jsonl'
            path.write_text(json.dumps(dict(unique_id='q', problem='1+1', answer='2')) + '\n')
            self.assertEqual(dataset(path, sha(path), 1, 'synthetic')[0]['dataset_index'], 0)
            with self.assertRaises(RuntimeError):
                dataset(path, sha(path), 2, 'synthetic')
            with self.assertRaises(RuntimeError):
                dataset(path, '0' * 64, 1, 'synthetic')

    def test_generation_dry_run_does_not_load_model_or_write_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.jsonl'
            output = Path(directory) / 'must-not-be-created'
            path.write_text(json.dumps(dict(unique_id='q', problem='1+1', answer='2')) + '\n')
            result = subprocess.run([sys.executable, '-B', '-m', 'evaluation.generate',
                '--model', 'synthetic/model-does-not-exist', '--label', 'synthetic',
                '--dataset', str(path), '--dataset-sha256', sha(path), '--dataset-name', 'synthetic',
                '--expected-count', '1', '--output', str(output), '--dry-run'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            value = json.loads(result.stdout)
            self.assertEqual(value['contract']['max_new_tokens'], 16384)
            self.assertEqual(value['contract']['dtype'], 'bfloat16')
            self.assertEqual(value['selected_count'], 1)
            self.assertFalse(output.exists())

    def test_paired_four_cells_accuracy_and_pp(self):
        reference, candidate = [], []
        for i, (a, b) in enumerate([(True, True), (False, True), (True, False), (False, False), (False, True)]):
            base = dict(unique_id=f'q:{i}', problem=f'{i}+1', answer=str(i + 1), prompt=f'prompt:{i}', prompt_tokens=5,
                        generation_error=None, grading_error=None)
            reference.append(dict(base, correct=a))
            candidate.append(dict(base, correct=b))
        result = paired_statistics(candidate, reference)
        self.assertEqual(result['four_cells'], dict(both_correct=1, gain=2, loss=1, both_incorrect=1))
        self.assertEqual(result['delta_pp'], 20)
        self.assertEqual(result['candidate_accuracy'], .6)
        self.assertEqual(result, paired_statistics(candidate, reference))
        candidate[0]['prompt'] = 'different'
        with self.assertRaises(ValueError):
            paired_statistics(candidate, reference)

    def test_pair_rejects_duplicates_and_errors(self):
        row = dict(unique_id='q', problem='1+1', answer='2', prompt='p', prompt_tokens=1, correct=False,
                   generation_error='failed')
        with self.assertRaises(ValueError):
            paired_statistics([row], [row])
        self.assertEqual(paired_statistics([row], [row], allow_errors=True)['questions'], 1)
        with self.assertRaises(ValueError):
            paired_statistics([row, row], [row, row], allow_errors=True)


if __name__ == '__main__':
    unittest.main()
