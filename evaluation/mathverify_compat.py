"""Exact legacy scalar Math-Verify functions; CPU-only isolated deps."""
import re
import sys
from pathlib import Path
import importlib.metadata as metadata

def final_box(text):
    matches=list(re.finditer(r'\\(?:boxed|fbox)\s*\{',text))
    if not matches:return None
    start=matches[-1].end();depth=1
    for index in range(start,len(text)):
        char=text[index]
        if char not in '{}':continue
        slashes=0;previous=index-1
        while previous>=0 and text[previous]=='\\':slashes+=1;previous-=1
        if slashes%2:continue
        depth+=1 if char=='{' else -1
        if depth==0:return text[start:index]
    return None

def score_one(gold,completion):
    from math_verify import LatexExtractionConfig,parse,verify
    answer=final_box(completion)
    exact=answer is not None and re.sub(r'\s+','',answer)==re.sub(r'\s+','',gold)
    def latex(text):return parse('$'+text+'$',extraction_config=[LatexExtractionConfig()],fallback_mode='no_fallback')
    parsed_gold=latex(gold)
    parsed_prediction=latex(answer) if answer is not None else parse(completion,fallback_mode='no_fallback')
    return {'predicted_answer':answer,'correct':bool(exact or (parsed_gold and parsed_prediction and verify(parsed_gold,parsed_prediction))),
            'missing_box':answer is None,'exact_after_whitespace_cleanup':bool(exact),
            'gold_parse_success':bool(parsed_gold),'prediction_parse_success':bool(parsed_prediction),
            'parsed_gold':[str(x) for x in parsed_gold],'parsed_prediction':[str(x) for x in parsed_prediction]}

def initialize(deps):
    # In a fresh CPU subprocess, prepend a complete frozen stack. Never change
    # the training environment's Hydra-required ANTLR4.9.3 installation.
    sys.path.insert(0,str(deps))
    import antlr4,latex2sympy2_extended,math_verify,sympy
    modules=[antlr4,latex2sympy2_extended,math_verify,sympy]
    assert all(Path(x.__file__).resolve().is_relative_to(deps.resolve()) for x in modules)
    expected={'math-verify':'0.9.0','latex2sympy2-extended':'1.11.0',
              'antlr4-python3-runtime':'4.13.2','sympy':'1.14.0'}
    actual={name:metadata.version(name) for name in expected};assert actual==expected,actual
    for gold,text,want in [(r'\frac{1}{2}',r'\boxed{0.5}',True),('2',r'\boxed{3}',False),
                            ('2k+2',r'\boxed{2+2k}',True),('2','',False)]:
        assert score_one(gold,text)['correct']==want,(gold,text)
    return actual
