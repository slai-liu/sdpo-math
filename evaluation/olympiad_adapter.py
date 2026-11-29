"""Pinned official OlympiadBench inference grader adapter (CPU only).

Use in a fresh process with initialize(PATH_TO_ISOLATED_DEPS). Neither MathVerify
nor its ANTLR 4.13 runtime belongs in this grader process. The external official
sources selected by SDPO_OLYMPIAD_SOURCE are unmodified. The official inference judge's
argument order, final_answer[0] whole-answer semantics, and tolerances are kept.
"""
from __future__ import annotations
import ast
import os
import hashlib
import importlib.metadata
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get('SDPO_OLYMPIAD_SOURCE', '__set_SDPO_OLYMPIAD_SOURCE_or_use_official_source__')).resolve()
COMMIT = 'ba5b26a7e2849940b598a9159c1190daa2b9175f'
HF_REVISION = '91184b52131e7fc9455fef848035173aea8cc01a'
SOURCE_HASHES = {
    'inference/code/math_judger.py': 'd19fee0db997aeccf0768eca8de7061207ea68cd060bbc678e1ba8d8912d7888',
    'inference/judge.py': '7fd8566d5706ecf565708128d6d66b9c875fcba117d740744df712f5aa082a64',
    'inference/code/evaluators/evaluator.py': '1db73b7a8379a79c9163beb7f13aa02077e90c3f946554daabdc677d6468817f',
}
_JUDGER = None
_EXTRACT = None
_INITIALIZED = None


def initialize(grader_deps=None):
    global _JUDGER, _EXTRACT, _INITIALIZED
    if _INITIALIZED is not None:
        return dict(_INITIALIZED)
    if grader_deps:
        deps = str(Path(grader_deps).resolve())
        if not Path(deps).is_dir():
            raise FileNotFoundError(deps)
        if deps not in sys.path:
            sys.path.insert(0, deps)
    versions = {name: importlib.metadata.version(name) for name in
                ('sympy', 'antlr4-python3-runtime', 'mpmath')}
    if versions['sympy'] != '1.12' or versions['antlr4-python3-runtime'] != '4.11.0':
        raise RuntimeError('Official OlympiadBench grader requires isolated sympy==1.12 '
                           'and antlr4-python3-runtime==4.11.0; got ' + repr(versions))
    import sympy
    if sympy.__version__ != versions['sympy']:
        raise RuntimeError('A different SymPy was already imported; use a fresh grader process')
    for name, expected in SOURCE_HASHES.items():
        path = ROOT / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Official source hash mismatch: {path}')
    spec = importlib.util.spec_from_file_location('_pinned_olympiad_math_judger',
             ROOT / 'inference/code/math_judger.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _JUDGER = module.MathJudger()
    # Execute exactly the official function AST, avoiding judge.py's cwd-relative
    # sys.path.append('code') and unrelated filesystem evaluation driver.
    source = ROOT / 'inference/judge.py'
    parsed = ast.parse(source.read_text())
    function = next(n for n in parsed.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'extract_answer')
    namespace = {'re': re}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    _EXTRACT = namespace['extract_answer']
    _INITIALIZED = {
        'kind': 'olympiad_official_inference_math_judger',
        'official_repository': 'https://github.com/OpenBMB/OlympiadBench',
        'official_commit': COMMIT,
        'official_linked_hf_revision': HF_REVISION,
        'official_source_sha256': dict(SOURCE_HASHES),
        'versions': versions,
        'grading_argument_order': ['extracted_model_answer', 'final_answer[0]'],
        'multi_answer_semantics': 'all_components_in_single_gold_string',
        'unit_policy': 'metadata retained; no unit concatenated to comparison gold',
        'denominator_policy': 'all scheduled rows; generation/grading errors count incorrect',
    }
    return dict(_INITIALIZED)


def _precision(grading):
    # Keep official inference/judge.py's Tuple branch and per-row error logic.
    if 'Tuple' in str(grading.get('answer_type', '')):
        return 1e-8
    error = grading.get('precision')
    if error is None or error == '':
        return 1e-8
    if isinstance(error, list):
        return [float(x) if x not in (None, '') else 1e-8 for x in error]
    if isinstance(error, str) and ',' in error:
        return [float(x) if x else 1e-8 for x in error.split(',')]
    return float(error)


def score_olympiad(row, completion):
    if _JUDGER is None:
        initialize()
    grading = row.get('grading', {})
    answers = grading.get('answers', row.get('final_answer'))
    if not isinstance(answers, list) or len(answers) != 1 or not isinstance(answers[0], str):
        raise ValueError('Pinned OE_TO_maths_en_COMP must contain one complete gold string; '
                         'the list is not a set of alternate acceptable answers')
    model_output = '' if completion is None else str(completion)
    extracted = _EXTRACT(False, model_output, False)
    result = {
        'correct': False,
        'predicted_answer': extracted,
        'missing_box': not bool(re.search(r'\\boxed\s*\{', model_output)),
        'grader_kind': 'olympiad_official_inference',
        'answer_type': grading.get('answer_type'),
        'is_multiple_answer': grading.get('is_multiple_answer', False),
        'precision': _precision(grading),
    }
    if not model_output.strip():
        result['grade_error'] = 'empty_completion'
        return result
    try:
        result['correct'] = bool(_JUDGER.judge(extracted, answers[0], result['precision']))
    except Exception as error:
        # Do not silently remove a scheduled example from the denominator.
        result['grade_error'] = f'{type(error).__name__}: {error}'
    return result
