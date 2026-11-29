"""Optional real CPU grader integration tests in their separate dependency stacks."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation.common import sha


class GraderIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SDPO_MATHVERIFY_DEPS'), 'Set SDPO_MATHVERIFY_DEPS to isolated pinned CPU dependencies')
    def test_scalar_equivalence_and_full_denominator(self):
        deps = Path(os.environ['SDPO_MATHVERIFY_DEPS']).resolve()
        script = r'''
from pathlib import Path
import json, sys
from evaluation.mathverify_compat import initialize, score_one
initialize(Path(sys.argv[1]))
cases = [(r'\frac{1}{2}',r'\boxed{0.5}',True), ('2',r'\boxed{3}',False),
         ('2k+2',r'\boxed{2+2k}',True),('2','',False),('27',r'\boxed{E}',False),
         ('27',r'\boxed{2700}',False),('42','The answer is 42.',True)]
for gold, text, expected in cases:
    assert score_one(gold, text)['correct'] == expected
assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules
print(json.dumps({'cases': len(cases)}))
'''
        result = subprocess.run([sys.executable, '-B', '-c', script, str(deps)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            dataset = directory / 'synthetic.jsonl'
            rows = [dict(unique_id=f'synthetic:{i}', problem=f'{i}+1', answer=str(i + 1)) for i in range(3)]
            dataset.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            raw = [dict(rows[0], dataset_index=0, model_label='synthetic', completion=r'\boxed{1}',
                        completion_tokens=5, finish_reason='stop', generation_error=None),
                   dict(rows[1], dataset_index=1, model_label='synthetic', completion='unresolved',
                        completion_tokens=16, finish_reason='length', generation_error=None)]
            (directory / 'shard_00.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in raw))
            result = subprocess.run([sys.executable, '-B', '-m', 'evaluation.grade_benchmark',
                '--dataset', str(dataset), '--dataset-sha256', sha(dataset), '--dataset-name', 'synthetic',
                '--expected-count', '3', '--grader-deps', str(deps), '--results', str(directory), '--label', 'synthetic'],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((directory / 'summary.json').read_text())
            self.assertEqual(summary['total'], 3)
            self.assertEqual(summary['correct'], 1)
            self.assertEqual(summary['generation_errors'], 1)
            self.assertEqual(summary['truncated'], 1)
            self.assertEqual(summary['missing_boxes'], 2)
            self.assertEqual(len((directory / 'graded.jsonl').read_text().splitlines()), 3)

    @unittest.skipUnless(os.environ.get('SDPO_OLYMPIAD_DEPS') and os.environ.get('SDPO_OLYMPIAD_SOURCE'),
                         'Set SDPO_OLYMPIAD_DEPS and SDPO_OLYMPIAD_SOURCE to isolated pinned CPU inputs')
    def test_official_olympiad_scalar_multi_tuple_and_precision(self):
        script = r'''
from pathlib import Path
import sys
from evaluation import olympiad_adapter as adapter
adapter.initialize(Path(sys.argv[1]))
cases = [('42',r'\boxed{42}',True,'Numerical',None,False),
         ('42',r'\boxed{43}',False,'Numerical',None,False),
         (r'\frac{1}{2}',r'\boxed{0.5}',True,'Numerical',None,False),
         ('1,3,5',r'\boxed{1}',False,'Numerical',None,True),
         ('1,3,5',r'\boxed{5,1,3}',True,'Numerical',None,True),
         ('(1,2)',r'\boxed{(2,1)}',False,'Tuple',None,False),
         ('4.2',r'\boxed{4.25}',True,'Numerical','1e-1',False),
         ('4.2',r'\boxed{4.4}',False,'Numerical','1e-1',False),
         ('42',r'\boxed{0.42}',True,'Numerical',None,False),
         ('42','So the final answer is 42.',True,'Numerical',None,False),
         ('42','',False,'Numerical',None,False)]
for gold, text, expected, kind, precision, multi in cases:
    row = {'grading': {'answers': [gold], 'answer_type': kind, 'precision': precision, 'is_multiple_answer': multi}}
    assert adapter.score_olympiad(row, text)['correct'] == expected
assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules
'''
        result = subprocess.run([sys.executable, '-B', '-c', script, os.environ['SDPO_OLYMPIAD_DEPS']],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
