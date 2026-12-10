#!/usr/bin/env python3
"""CPU fixture/contract audit only. Labels are isolated here, never runtime repair."""
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from privacy_gateway.core import read_jsonl,local_gold,sha256,write_json
from privacy_gateway.architecture_b_lite.adapter import resolve_raw
from privacy_gateway.architecture_b_lite.contract import compact_schema,system_prompt
from architecture_b_smoke_analysis import to_lite
from architecture_b_cpu import fixture_prediction


def main():
    protected=json.loads((ROOT/'results/architecture-b-smoke/failure-analysis-v1/analysis-evidence.json').read_text())['provenance']['protected_sha256']
    before={p:sha256(ROOT/p) for p in protected}
    counts={};groups=Counter()
    for split,path in [('train',ROOT/'Data/train.jsonl'),('validation',ROOT/'Data/validation.jsonl'),('historical_smoke',ROOT/'Data/smoke-cases.jsonl')]:
        count=0
        for case in read_jsonl(path):
            gold=local_gold(case)
            lite=to_lite(case['model_input'],fixture_prediction(case['model_input'],gold))
            raw=json.dumps(lite,ensure_ascii=False,separators=(',',':'))
            assert resolve_raw(case['model_input'],raw)==gold
            count+=1
            if split!='historical_smoke':groups.update(f['group'] for f in gold['facts'])
        counts[split]=count
    assert before=={p:sha256(ROOT/p) for p in protected}
    output=ROOT/'results/architecture-b-lite-smoke'
    write_json(output/'cpu-fixtures.json',{'version':'b-lite-cpu-fixtures-v1','fixture_roundtrips':counts,'six_groups':dict(groups),
        'protected_sha256':before,'protected_unchanged':True,'gold_usage':'Only constructing test inputs/expected output; no raw prediction repair',
        'new_inference_run':False,'runtime_schema':compact_schema()})
    (output/'reviewed-system-prompt.txt').write_text(system_prompt()+'\n')
    print(json.dumps({'roundtrips':counts,'protected_unchanged':True}))


if __name__=='__main__':main()
