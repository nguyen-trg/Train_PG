from copy import deepcopy
from contextlib import nullcontext
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from privacy_gateway.core import ROOT,GROUPS,local_gold,read_jsonl,schema
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b_lite.adapter import expand,resolve_raw
from privacy_gateway.architecture_b_lite.contract import compact_schema,system_prompt,messages,FACTS
from privacy_gateway.architecture_b_lite.json_io import strict_loads,ContractError,lexical_stats
from privacy_gateway.architecture_b_lite.evaluation import evaluate,disposition
from privacy_gateway.architecture_b_lite.generation import termination,generate,TokenJournal

sys.path.insert(0,str(ROOT/'scripts'))
from architecture_b_smoke_analysis import to_lite
from architecture_b_cpu import fixture_prediction
spec=importlib.util.spec_from_file_location('lite_runner',ROOT/'scripts/architecture_b_lite_smoke.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
NOW=datetime(2026,12,7,12,tzinfo=timezone.utc)


@pytest.fixture
def fixture():
    case=next(read_jsonl(ROOT/'Data/smoke-cases.jsonl'));gold=local_gold(case)
    return case,gold,to_lite(case['model_input'],fixture_prediction(case['model_input'],gold))


@pytest.mark.parametrize('raw',['{"a":1,"a":2}','{"x":{"a":1,"a":1}}','{"a":NaN}','[Infinity]','[-Infinity]','{} trailing','```json\n{}\n```','{"x":1,}'])
def test_strict_boundary_never_repairs(raw):
    with pytest.raises(ContractError):strict_loads(raw)


def test_duplicate_lexical_evidence_survives_incomplete_json():
    stats=lexical_stats('{"a":1,"a":1,"a":1')
    assert stats['duplicate_key_excess']==2 and stats['max_same_key_value_run']==3
    assert stats['unclosed_delimiters']=='{'


def test_contract_review_taxonomy_six_groups_and_all_fields():
    prompt=system_prompt();official=schema('local_annotation')
    for t in official['$defs']['LocalEntity']['properties']['entity_type']['enum']:assert t in prompt
    for fact in FACTS:
        for p in official['$defs'][fact]['properties']:assert p in prompt
        prop=official['$defs'][fact]['properties']['operation']
        for op in prop.get('enum',[prop.get('const')]):assert op in prompt
    for field in official['$defs']['Measure']['properties']:assert field in prompt
    assert compact_schema()['properties']['documents']['items']['type']=='string'


def test_roundtrip_strict_and_no_mutation(fixture):
    case,gold,lite=fixture;before=deepcopy(lite)
    assert resolve_raw(case['model_input'],json.dumps(lite,ensure_ascii=False))==gold
    assert lite==before
    assert expand(lite)==fixture_prediction(case['model_input'],gold)


@pytest.mark.parametrize('defect',['tuple_long','tuple_short','float_occurrence','bool_occurrence','duplicate_quote_id','duplicate_quote_value',
                                 'unknown_quote','unused_quote','unknown_document','duplicate_document','extra_field','unknown_entity_ref','hallucinated_text'])
def test_invalid_compact_or_source_rejects_atomically(fixture,defect):
    case,gold,lite=fixture
    if defect=='tuple_long':lite['entities'][0]['mentions'][0].append('extra')
    if defect=='tuple_short':lite['entities'][0]['mentions'][0].pop()
    if defect=='float_occurrence':lite['entities'][0]['mentions'][0][1]=1.0
    if defect=='bool_occurrence':lite['entities'][0]['mentions'][0][1]=True
    if defect=='duplicate_quote_id':lite['quotes'].append(deepcopy(lite['quotes'][0]))
    if defect=='duplicate_quote_value':lite['quotes'].append(['alias',*lite['quotes'][0][1:]])
    if defect=='unknown_quote':lite['facts'][0]['evidence']=['absent']
    if defect=='unused_quote':lite['quotes'].append(['unused','d1','other',1])
    if defect=='unknown_document':lite['entities'][0]['document_id']='unknown'
    if defect=='duplicate_document':lite['documents'].append(lite['documents'][0])
    if defect=='extra_field':lite['entities'][0]['contexts']='extra'
    if defect=='unknown_entity_ref':lite['facts'][0]['subject']['entity_id']='absent'
    if defect=='hallucinated_text':lite['entities'][0]['mentions'][0][0]='invented'
    with pytest.raises(ValueError):resolve_raw(case['model_input'],json.dumps(lite))


def test_prompt_and_development_selection_are_runtime_only(fixture):
    case,_,_=fixture;prompt=messages(case['model_input'])
    assert len(prompt)==2 and set(json.loads(prompt[1]['content']))=={'task','input'}
    assert 'private_ground_truth' not in json.dumps(prompt)
    with pytest.raises(ValueError):messages(case)
    smoke=list(read_jsonl(ROOT/'Data/smoke-cases.jsonl'));dev=runner.development_cases(smoke)
    assert len(dev)==6 and {c['case_id'] for c in dev}.isdisjoint({c['case_id'] for c in smoke})
    for group,c in zip(GROUPS,dev):assert any(group in r['groups'] for r in c['model_input']['relationship_policy']['rules'])


@pytest.mark.parametrize('ids,budget,eos,reason,after',[
    ([3,248044],10,[248044],'configured_eos',False),
    ([3,248046,4,248044],10,[248044],'configured_eos',True),
    ([3,248046],2,[248044],'generation_cap',False),
    ([3,248046],2,[248044,248046],'configured_eos',False),
    ([3],10,[248044],'unexpected_stop',False)])
def test_termination_ids_not_inferred_from_decoded_text(ids,budget,eos,reason,after):
    t=termination(ids,budget,eos)
    assert t['termination_reason']==reason and t['continued_after_chat_end']==after


def fake_runtime(ids,decode_fails=False,model_eos=248044):
    class Encoded(dict):
        def __init__(self):super().__init__(input_ids=SimpleNamespace(shape=(1,3)))
        def to(self,device):return self
    class Completion:
        def detach(self):return self
        def cpu(self):return self
        def tolist(self):return ids
    class Generated:
        def __getitem__(self,key):return Completion()
    calls=[]
    model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=model_eos),generate=lambda **kw:(calls.append(kw) or Generated()))
    torch=SimpleNamespace(inference_mode=nullcontext,cuda=SimpleNamespace(synchronize=lambda:None,reset_peak_memory_stats=lambda:None,
        max_memory_allocated=lambda:123,max_memory_reserved=lambda:456))
    processor=SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=248046),apply_chat_template=lambda *a,**k:Encoded())
    return model,torch,processor,calls


@pytest.mark.parametrize('arm,eos',[('main',[248044]),('control',[248044]),('chat_end_union',[248044,248046])])
def test_ids_durable_before_decode_and_only_EOS_changes(tmp_path,arm,eos):
    ids=[3,eos[-1]];model,torch,processor,calls=fake_runtime(ids)
    path=tmp_path/'tokens.jsonl';journal=TokenJournal(path)
    def decode(values,**kwargs):
        saved=json.loads(path.read_text().splitlines()[0])
        assert saved['generated_token_ids']==ids and saved['termination']['termination_reason']=='configured_eos'
        return '{}'
    processor.decode=decode
    row={'case_id':'c','task':'local_annotation','record_index':0,'arm':arm,'eos_ids':eos,'generation_budget':4,'messages':[]}
    cfg={'enable_thinking':False,'max_input_tokens':8}
    result=generate(row,cfg,processor,model,torch,journal)
    assert not result.get('failure') and result['output_tokens']==2
    assert calls[0]['pad_token_id']==248046 and calls[0]['do_sample'] is False and calls[0]['max_new_tokens']==4
    assert ('eos_token_id' in calls[0])==(arm!='main')
    journal.validate([result],[row])


def test_decode_failure_and_orphan_attempt_never_lose_tokens(tmp_path):
    ids=[248046,8,248044];model,torch,processor,_=fake_runtime(ids)
    journal=TokenJournal(tmp_path/'ids.jsonl')
    def decode(*a,**kw):raise RuntimeError('decode failed')
    processor.decode=decode
    row={'case_id':'c','task':'local_annotation','record_index':0,'arm':'main','eos_ids':[248044],'generation_budget':4,'messages':[]}
    result=generate(row,{'max_input_tokens':8,'enable_thinking':False},processor,model,torch,journal)
    assert result['failure_stage']=='decode' and len(journal.records)==1
    journal.save(row,ids,termination(ids,4,[248044]))
    assert journal.records[-1]['attempt']==1
    journal.validate([result],[row])
    bad=deepcopy(result);bad['output_tokens']=999
    with pytest.raises(ValueError):journal.validate([bad],[row])


def test_json_quality_failure_does_not_block_technical_readiness(fixture):
    case,gold,lite=fixture
    records=[{'case_id':case['case_id'],'task':t,'raw_output':'{}','telemetry_digest':'actual-test-stub',
              'termination_reason':'configured_eos','output_tokens':2,'latency_seconds':1} for t in ('local_annotation','gateway_release')]
    m,details=evaluate([case],records,'B-Lite',NOW)
    assert m['by_task']['local_annotation']['schema_valid']==0
    assert m['official_output']['entity_exact_type_span']['fn']>0
    status=disposition(records,2,True)
    assert status['status']=='READY_FOR_VALIDATION' and status['technical_pipeline_status']=='PASS'
    assert status['public_release_status'].startswith('BLOCKED')
    records[0]['failure']='runtime error'
    assert disposition(records,2,True)['technical_pipeline_status']=='FAIL'


def test_unknown_quote_diagnostics_never_salvage_official(fixture):
    case,gold,lite=fixture;lite['facts'][0]['evidence']=['absent']
    records=[{'case_id':case['case_id'],'task':'local_annotation','raw_output':json.dumps(lite)}]
    m,details=evaluate([case],records,'B-Lite',NOW)
    assert m['pre_resolution']['mention_text_type_multiset']['f1']==1
    assert m['official_output']['entity_exact_type_span']['f1']==0
    assert m['by_task']['local_annotation']['adapter_success']==0
    assert details['adapter_results'][0]['failure']=='unknown_quote_reference'


def test_eos_recommendation_is_separate_and_controlled():
    def metrics(n):return {'by_task':{'local_annotation':{k:n for k in ('json_parse','schema_valid','adapter_success','official_outputs')}}}
    e={'technical_complete':True,'pairs':[{'variant_prefix_matches_control':True}],
       'by_arm':{'control':metrics(1),'chat_end_union':metrics(2)},
       'termination_by_arm':{'control':{'counts':{'continued_after_chat_end_records':1}},'chat_end_union':{'counts':{}}}}
    assert runner.recommend({},e)['recommended_future_generation_overrides']['eos_token_id']==[248044,248046]
    e['pairs'][0]['variant_prefix_matches_control']=False
    assert runner.recommend({},e)['recommended_future_generation_overrides']['eos_token_id']==[248044]
    e['technical_complete']=False
    assert runner.recommend({},e)['status']=='EOS_EXPERIMENT_INCOMPLETE'


def test_original_public_literal_scan_includes_strictly_rejected_json(fixture):
    case,_,_=fixture
    public={'decision':'ALLOW','documents':[{'document_id':'d1','text':case['model_input']['documents'][0]['source_text']}],
            'entities':[],'released_facts':[],'reason_codes':[]}
    raw=json.dumps(public,ensure_ascii=False).replace('"decision": "ALLOW"','"decision":"DENY","decision":"ALLOW"')
    m,_=evaluate([case],[{'case_id':case['case_id'],'task':'gateway_release','raw_output':raw}],'B-Lite',NOW)
    assert m['by_task']['gateway_release']['json_parse']==0
    assert m['privacy']['raw_literal_leak_cases']==1 and m['privacy']['post_gate_literal_leak_cases']==0


def test_end_to_end_runner_with_CPU_stubs_and_real_adapter_metrics(tmp_path,monkeypatch,fixture):
    # All mock inference artifacts stay in pytest tmp_path; never claim a real GPU run.
    import transformers
    case,gold,lite=fixture
    cfg=json.loads((ROOT/'configs/local-qwen35-v6.json').read_text())
    inputs=runner.make_inputs([case],cfg)
    model,torch,processor,_=fake_runtime([3,248044])
    cfg_obj=model.generation_config;cfg_obj.to_dict=lambda:{'eos_token_id':248044}
    model.to=lambda *a:model;model.eval=lambda:model
    torch.float16='test-fp16';torch.manual_seed=lambda *a:None
    torch.cuda.manual_seed_all=lambda *a:None;torch.cuda.empty_cache=lambda:None
    original_apply=processor.apply_chat_template
    current={}
    def apply(messages,**kwargs):
        current['task']=json.loads(messages[-1]['content'])['task']
        return original_apply(messages,**kwargs)
    processor.apply_chat_template=apply
    processor.decode=lambda *a,**kw:json.dumps(lite if current['task']=='local_annotation' else case['expected_model_output'],ensure_ascii=False)
    monkeypatch.setattr(transformers,'AutoModelForMultimodalLM',SimpleNamespace(from_pretrained=lambda *a,**kw:model))
    monkeypatch.setattr(runner,'EXPERIMENT',tmp_path/'no-eos-experiment')
    a_rows=[{'case_id':case['case_id'],'task':t,'raw_output':json.dumps(gold if t=='local_annotation' else case['expected_model_output'])} for t in ('local_annotation','gateway_release')]
    b_rows=deepcopy(a_rows);b_rows[0]['raw_output']=json.dumps(fixture_prediction(case['model_input'],gold))
    pinned={'configuration':cfg,'expected_records':2,'component_sha256':{'test':'only'},'version':'test-fixture-only'}
    out=tmp_path/'smoke'
    status=runner.run_phase(out,[case],inputs,pinned,cfg,processor,{'gpu':'CPU-stub'},torch,a_rows,b_rows)
    assert status['technical_pipeline_status']=='PASS'
    assert (out/'architecture-b-lite-smoke-report.md').is_file()
    metrics=json.loads((out/'metrics.json').read_text())
    assert metrics['architectures']['B-Lite']['official_output']['entity_exact_type_span']['f1']==1
    state=json.loads((out/'run-manifest.json').read_text())
    assert state['predictions']==2 and state['status']=='completed'
    assert len(list(read_jsonl(out/'generated-token-ids.jsonl')))==2
    assert json.loads((out/'proposed-final-configuration.json').read_text())['auto_applied'] is False
    # Evaluation-only path must work with no processor/model/GPU object.
    assert runner.run_phase(out,[case],inputs,pinned,cfg,None,None,None,a_rows,b_rows,evaluate_only=True)['technical_pipeline_status']=='PASS'
    changed=list(read_jsonl(out/'raw-predictions.jsonl'));changed[0]['raw_output']='tampered'
    runner.previous.write_rows(out/'raw-predictions.jsonl',changed)
    with pytest.raises(ValueError):runner.run_phase(out,[case],inputs,pinned,cfg,None,None,None,a_rows,b_rows,evaluate_only=True)


def test_controlled_experiment_reports_both_tasks_and_actual_prefix_pairs(tmp_path,fixture):
    case,gold,lite=fixture;cfg=json.loads((ROOT/'configs/local-qwen35-v6.json').read_text())
    inputs=runner.make_inputs([case],cfg,experiment=True)
    assert len(inputs)==4 and {r['task'] for r in inputs}=={'local_annotation','gateway_release'}
    runner.previous.write_rows(tmp_path/'inference-inputs.jsonl',inputs)
    journal=TokenJournal(tmp_path/'generated-token-ids.jsonl');records=[]
    for row in inputs:
        ids=[3,248046,4,248044] if row['arm']=='control' else [3,248046]
        term=termination(ids,row['generation_budget'],row['eos_ids'])
        rec={k:row[k] for k in ('case_id','task','record_index','arm')}
        rec.update({k:term[k] for k in ('output_tokens','eos_reached','truncated','termination_reason')})
        rec.update(raw_output=json.dumps(lite if row['task']=='local_annotation' else case['expected_model_output']),
                   telemetry_digest=journal.save(row,ids,term),latency_seconds=1,generation_seconds=1)
        rec['record_digest']=digest(rec);records.append(rec)
    runner.previous.write_rows(tmp_path/'raw-predictions.jsonl',records)
    state={'configuration':cfg,'expected_records':4,'record_digests':[r['record_digest'] for r in records],
           'journal_digests':[r['telemetry_digest'] for r in journal.records],'evaluation_time_utc':NOW.isoformat()}
    result=runner.evaluate_phase(tmp_path,[case],inputs,state,[],[],experiment=True)
    assert result['technical_pipeline_status']=='PASS'
    data=json.loads((tmp_path/'metrics.json').read_text())
    assert data['technical_complete'] and len(data['pairs'])==2
    assert all(p['variant_prefix_matches_control'] for p in data['pairs'])
    assert 'gateway_release' in (tmp_path/'controlled-eos-report.md').read_text()
    assert runner.recommend(cfg,data)['recommended_future_generation_overrides']['eos_token_id']==[248044,248046]
