"""Offline analysis/codec tests. These are fixtures, never repaired predictions."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import pytest
from privacy_gateway.core import ROOT, local_gold, read_jsonl
from privacy_gateway.architecture_b.resolver import resolve

sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('smoke_analysis',ROOT/'scripts/architecture_b_smoke_analysis.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def test_scanner_preserves_duplicate_key_evidence_and_does_not_repair():
    raw='{"facts":[{"operation":"SUM","operation":"SUM","operation":"SUM"}'
    report,objects,keys=audit.inspect_json(raw)
    assert report['unclosed_delimiters']=='{['
    assert report['duplicate_key_excess']==2
    assert report['max_adjacent_same_key_value_run_in_one_object']==3
    assert len(objects)==1 and objects[0]['field']=='facts'
    with pytest.raises(ValueError):json.loads(raw)


def test_braces_inside_strings_not_delimiters_or_duplicate_keys():
    report,objects,keys=audit.inspect_json('{"x":"a } \\" {", "mentions":[{"mention_text":"x"},{"mention_text":"x"}]}')
    assert not report['unclosed_delimiters']
    assert report['duplicate_key_excess']==0
    assert report['object_counts']['mentions']['exact_repeated_objects_excess']==1


@pytest.fixture
def fixture():
    case=next(read_jsonl(ROOT/'Data/smoke-cases.jsonl'))
    gold=local_gold(case)
    b=audit.fixture_prediction(case['model_input'],gold)
    return case,gold,b,audit.to_lite(case['model_input'],b)


def test_codec_official_lossless_with_interned_evidence_and_no_mutation(fixture):
    case,gold,b,lite=fixture
    original=deepcopy(lite)
    assert len(lite['quotes'])<sum(len(f['evidence']) for f in b['facts'])
    assert resolve(case['model_input'],audit.from_lite(lite))==gold
    assert lite==original
    assert set(lite)=={'documents','entities','quotes','measures','facts','issues'}


@pytest.mark.parametrize('defect',['missing_quote','duplicate_quote','duplicate_quote_value','extra_quote','duplicate_document','unknown_document','selector_type','selector_arity','unknown_field'])
def test_codec_abstains_without_fallback(fixture,defect):
    case,gold,b,lite=fixture
    if defect=='missing_quote':lite['facts'][0]['evidence']=['absent']
    if defect=='duplicate_quote':lite['quotes'].append(deepcopy(lite['quotes'][0]))
    if defect=='duplicate_quote_value':lite['quotes'].append(['alias',*lite['quotes'][0][1:]])
    if defect=='extra_quote':lite['quotes'].append(['unused','d1','x',1])
    if defect=='duplicate_document':lite['documents'].append(lite['documents'][0])
    if defect=='unknown_document':lite['entities'][0]['document_id']='unknown'
    if defect=='selector_type':lite['entities'][0]['mentions'][0][1]=True
    if defect=='selector_arity':lite['entities'][0]['mentions'][0].append('context')
    if defect=='unknown_field':lite['entities'][0]['additional']='unexpected'
    with pytest.raises(ValueError):audit.from_lite(lite)


@pytest.mark.parametrize('defect',['missing_text','invalid_occurrence','token_collision','entity_reference','measure_reference'])
def test_unchanged_resolver_remains_authority(fixture,defect):
    case,gold,b,lite=fixture
    if defect=='missing_text':lite['entities'][0]['mentions'][0][0]='HALLUCINATED'
    if defect=='invalid_occurrence':lite['entities'][0]['mentions'][0][1]=999
    if defect=='token_collision':lite['entities'][1]['entity_type']=lite['entities'][0]['entity_type'];lite['entities'][1]['token']=lite['entities'][0]['token']
    if defect=='entity_reference':lite['facts'][0]['subject']['entity_id']='absent'
    if defect=='measure_reference':
        fact=next(f for f in lite['facts'] if 'measures' in f);fact['measures'][0]='absent'
    with pytest.raises(ValueError):resolve(case['model_input'],audit.from_lite(lite))
