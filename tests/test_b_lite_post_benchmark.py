"""CPU tests; fixture gold outputs are never represented as GPU benchmark results."""
from copy import deepcopy
from datetime import datetime,timezone
import importlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import pytest
from privacy_gateway.core import ROOT,TASKS,GROUPS,read_jsonl,local_gold
sys.path.insert(0,str(ROOT/'scripts'))
import b_lite_post_benchmark as post
import b_lite_post_comparison as comparison


def test_import_does_not_replace_frozen_runner_hooks():
    assert post.base.assert_frozen is post.BASE_ASSERT
    assert post.base.VERSION=='architecture-b-lite-full-baseline-v1'


def test_delta_zero_and_missing_are_NA_and_signed_changes_are_explicit():
    assert comparison.delta(.2,.3)['absolute_delta']==pytest.approx(.1)
    assert comparison.delta(.2,.3)['relative_change_percent']==pytest.approx(50)
    assert comparison.delta(0,.3)['relative_change_percent'] is None
    assert comparison.delta(None,.3)['absolute_delta'] is None
    assert comparison.delta(10,5)['relative_change_percent']==-50


def test_reused_case_sharding_has_no_duplicates_or_missing_and_keeps_pairs():
    inputs=[{'record_index':i,'case_id':str(i//2),'task':TASKS[i%2]} for i in range(1234)]
    shards=[post.base.shard_rows(inputs,i,16) for i in range(16)]
    assert sorted(r['record_index'] for s in shards for r in s)==list(range(1234))
    for s in shards:
        assert all(s[i]['case_id']==s[i+1]['case_id'] for i in range(0,len(s),2))


def test_raw_decision_denominator_counts_invalid_as_wrong():
    cases=list(read_jsonl(ROOT/'Data/validation.jsonl'))[:3]
    rows=[{'case_id':c['case_id'],'task':'gateway_release','raw_output':json.dumps(c['expected_model_output'])} for c in cases]
    assert comparison.release_decisions(cases,rows)['accuracy']==1
    rows[0]['raw_output']='{"decision":"DENY","decision":"ALLOW"}'
    result=comparison.release_decisions(cases,rows)
    assert result['cases']==3 and result['correct']==2 and result['invalid']==1


def test_public_fact_micro_uses_all_six_groups_without_case_filtering():
    metrics={'public_exact_fact_by_group':{'raw_schema_valid':{g:{'tp':1,'fp':2,'fn':3} for g in GROUPS}}}
    result=comparison.public_micro(metrics,'raw_schema_valid')
    assert result['tp']==6 and result['fp']==12 and result['fn']==18
    assert result['precision']==pytest.approx(1/3) and result['recall']==.25


def test_entity_type_micro_matches_frozen_overall_on_explicit_fixture():
    from architecture_b_cpu import fixture_prediction
    from architecture_b_smoke_analysis import to_lite
    from privacy_gateway.architecture_b_lite.evaluation import evaluate
    cases=list(read_jsonl(ROOT/'Data/validation.jsonl'))[:2]
    rows=[]
    for c in cases:
        compact=to_lite(c['model_input'],fixture_prediction(c['model_input'],local_gold(c)))
        rows.extend({'case_id':c['case_id'],'task':t,'raw_output':json.dumps(v)} for t,v in
                    [('local_annotation',compact),('gateway_release',c['expected_model_output'])])
    m,details=evaluate(cases,rows,'B-Lite',datetime(2026,12,8,tzinfo=timezone.utc))
    types=comparison.per_type(cases,rows,details)
    for kind,expected in [('mention_text',m['pre_resolution']['mention_text_type_multiset']),
                          ('official_entity',m['official_output']['entity_exact_type_span'])]:
        assert {k:sum(v[k] for v in types[kind].values()) for k in ('tp','fp','fn')}=={k:expected[k] for k in ('tp','fp','fn')}


def test_runtime_adapter_activation_proves_nonzero_loaded_tensors_and_rejects_disabled(monkeypatch,tmp_path):
    import torch
    from peft import LoraConfig,get_peft_model,get_peft_model_state_dict
    class Tiny(torch.nn.Module):
        def __init__(self):super().__init__();self.proj=torch.nn.Linear(2,2,bias=False)
        def forward(self,x):return self.proj(x)
    model=get_peft_model(Tiny().half(),LoraConfig(r=1,lora_alpha=2,target_modules=['proj']))
    with torch.no_grad():
        for n,p in model.named_parameters():
            if 'lora_B' in n:p.fill_(.125)
    model.half().eval()
    for p in model.parameters():p.requires_grad_(False)
    (tmp_path/'adapter_model.safetensors').write_bytes(b'fixture tensor identity artifact')
    (tmp_path/'manifest.json').write_text('{}')
    monkeypatch.setattr(post,'FINAL',tmp_path)
    saved={k:v.detach().cpu().clone().float() for k,v in get_peft_model_state_dict(model).items()}
    proof=post.activation_proof(model,saved,torch)
    assert proof['LoRA_layers']==1 and proof['exact_tensor_equality_after_FP16_cast']
    with model.disable_adapter():
        with pytest.raises(ValueError,match='not_active'):post.activation_proof(model,saved,torch)
    first=next(iter(saved));saved[first].add_(1)
    with pytest.raises(ValueError,match='not_equal'):post.activation_proof(model,saved,torch)


def test_durable_json_keeps_existing_manifest_intact_and_persists_replacement(tmp_path):
    path=tmp_path/'state.json'
    post.durable_json(path,{'step':1})
    post.durable_json(path,{'step':2})
    assert json.loads(path.read_text())=={'step':2}
    assert not path.with_name('state.json.tmp').exists()


def test_adapter_proof_tamper_fails_closed(tmp_path):
    with pytest.raises(ValueError,match='missing_runtime'):post.verify_proof(tmp_path,{})


def test_standalone_comparison_chart_is_parseable_and_has_both_models(tmp_path):
    path=tmp_path/'chart.svg'
    comparison.svg_chart(path,[('Entity & type',0,.5),('Other',None,.2)],'Paired <fixture>')
    root=ET.parse(path).getroot()
    assert root.tag.endswith('svg')
    assert 'Base' in path.read_text() and 'Fine-tuned' in path.read_text()


def frozen_fixture(tmp_path,monkeypatch):
    from importlib.metadata import version
    baseline=tmp_path/'baseline';run=tmp_path/'run'
    baseline.mkdir();run.mkdir()
    for name in ('inference-inputs.jsonl','input-token-audit.json'):
        (baseline/name).write_text('{}\n');(run/name).write_text('{}\n')
    cfg={'eos_token_id':[248044,248046]}
    original={'benchmark_sha256':'b','benchmark_manifest_sha256':'m','cases':617,'case_tasks':1234,'documents':644,
              'chat_template_digest':'c','task_order':list(TASKS),'policy_evaluation_time_utc':'2026-12-07T18:38:06.341192+00:00'}
    freeze=dict(original,configuration=cfg,shard_count=1,shard_assignments={'0':[]},
        input_sha256=post.sha256(run/'inference-inputs.jsonl'),token_audit_sha256=post.sha256(run/'input-token-audit.json'))
    contract={'files_sha256':{},'configuration':cfg,'policy_evaluation_time_utc':original['policy_evaluation_time_utc'],
              'shard_count':1,'peft_version':version('peft')}
    monkeypatch.setattr(post,'BASELINE',baseline)
    monkeypatch.setattr(post,'baseline_assets',lambda:(original,cfg,[],[],[]))
    def save():
        post.durable_json(run/'contract-manifest.json',contract)
        freeze['contract_sha256']=post.sha256(run/'contract-manifest.json')
        post.durable_json(run/'freeze-manifest.json',freeze)
        post.durable_json(run/'freeze-seal.json',{'freeze_sha256':post.sha256(run/'freeze-manifest.json'),'contract_sha256':post.sha256(run/'contract-manifest.json')})
    save()
    return run,freeze,contract,save


def test_policy_clock_cannot_change_even_with_resealed_post_metadata(tmp_path,monkeypatch):
    run,freeze,contract,save=frozen_fixture(tmp_path,monkeypatch)
    post.assert_frozen(run)
    freeze['policy_evaluation_time_utc']='2099-01-01T00:00:00+00:00'
    contract['policy_evaluation_time_utc']=freeze['policy_evaluation_time_utc']
    save()
    with pytest.raises(ValueError,match='policy_clock_changed'):post.assert_frozen(run)


def test_runtime_input_change_cannot_be_hidden_by_post_seal(tmp_path,monkeypatch):
    run,freeze,contract,save=frozen_fixture(tmp_path,monkeypatch)
    (run/'inference-inputs.jsonl').write_text('changed\n')
    freeze['input_sha256']=post.sha256(run/'inference-inputs.jsonl');save()
    with pytest.raises(ValueError,match='runtime_input_changed'):post.assert_frozen(run)


def test_interrupted_derived_analysis_is_preserved_without_changing_raw(tmp_path):
    raw=tmp_path/'raw-predictions.jsonl';raw.write_bytes(b'original bytes\n')
    stage=tmp_path/'evaluation.pending';stage.mkdir();(stage/'partial.json').write_text('{incomplete')
    post.preserve_pending(tmp_path,'evaluation.pending')
    assert not stage.exists() and raw.read_bytes()==b'original bytes\n'
    recovered=list((tmp_path/'recovery').iterdir())
    assert len(recovered)==1 and (recovered[0]/'partial.json').read_text()=='{incomplete'
    with pytest.raises(ValueError,match='only_derived'):post.preserve_pending(tmp_path,'shards')
