"""Full-training control/selection/integrity tests. CPU only; no simulated GPU pass."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import pytest
from privacy_gateway.core import ROOT, TASKS, GROUPS, read_jsonl
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b_lite.generation import TokenJournal, termination
sys.path.insert(0, str(ROOT / 'scripts'))
import b_lite_full_training as full
import b_lite_training_prepare as prep
from b_lite_full_training_reports import write_reports, loss_curves


def checkpoint(path, step=430, loss=.5):
    path.mkdir(parents=True)
    for name in ('adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','training_args.bin'):
        (path/name).write_bytes(b'CPU integrity fixture, not a real model')
    (path/'trainer_state.json').write_text(json.dumps({'global_step':step, 'log_history':[{'eval_loss':loss}]}))
    return path


def test_full_training_arguments_reuse_smoke_backend_without_step_cap(tmp_path):
    cfg=prep.training_config(4680)
    args=full.full_args(cfg,tmp_path,3434,True,arguments_cls=lambda **kw:kw)
    assert args['max_steps']==-1 and args['num_train_epochs']==3
    assert args['eval_strategy']==args['save_strategy']=='epoch'
    assert args['load_best_model_at_end'] and args['metric_for_best_model']=='eval_loss'
    assert args['gradient_accumulation_steps']==8 and args['per_device_train_batch_size']==1
    assert args['learning_rate']==1e-4 and args['optim']=='paged_adamw_8bit'
    assert args['warmup_steps']==65
    assert args['gradient_checkpointing_kwargs']=={'use_reentrant':False}
    assert args['save_total_limit'] is None and args['restore_callback_states_from_checkpoint']
    assert args['save_only_model'] is False and args['bf16'] and not args['fp16']


def test_validation_messages_have_no_gold_and_preserve_frozen_generation_configuration():
    cases=list(read_jsonl(ROOT/'Data/validation.jsonl'))
    cfg=json.loads(full.GENERATION.read_text())
    inputs=full.inputs_for(cases,cfg)
    assert len(inputs)==634
    for c,pair in zip(cases,zip(inputs[::2],inputs[1::2])):
        for row,task in zip(pair,TASKS):
            assert json.loads(row['messages'][-1]['content'])=={'task':task,'input':c['model_input']}
            assert row['eos_ids']==[248044,248046] and row['generation_budget']==cfg['max_new_tokens_by_task'][task]
            assert len(row['messages'])==2


def test_checkpoint_registry_adopts_only_complete_checkpoint_and_detects_mutation(tmp_path):
    cp=checkpoint(tmp_path/'checkpoints/checkpoint-430')
    paths,registry=full.checkpoint_inventory(tmp_path)
    assert paths==[cp] and registry[cp.name]==full.smoke.checkpoint_valid(cp)
    (cp/'optimizer.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='registered_checkpoint_changed'):
        full.checkpoint_inventory(tmp_path)


def test_partial_checkpoint_cannot_be_loaded_or_silently_ignored(tmp_path):
    cp=checkpoint(tmp_path/'checkpoints/checkpoint-430')
    (cp/'rng_state.pth').unlink()
    with pytest.raises(ValueError,match='checkpoint_model_optimizer_scheduler_RNG_missing'):
        full.checkpoint_inventory(tmp_path)
    assert not (tmp_path/'checkpoint-registry.json').exists()


def test_checkpoint_step_and_loss_are_bound(tmp_path):
    cp=checkpoint(tmp_path/'checkpoint-430',step=431)
    with pytest.raises(ValueError,match='step_binding'):
        full.checkpoint_loss(cp)
    (cp/'trainer_state.json').write_text(json.dumps({'global_step':430,'log_history':[{'eval_loss':float('nan')}]}))
    with pytest.raises(ValueError):full.checkpoint_loss(cp)


def test_strict_prefix_adopts_durable_tail_but_never_repairs_raw(tmp_path):
    row={'record_index':0,'case_id':'v','task':'local_annotation','arm':'validation','generation_budget':3,'eos_ids':[248044,248046]}
    journal=TokenJournal(tmp_path/'generated-token-ids.jsonl')
    t=termination([2,248046],3,row['eos_ids'])
    key=journal.save(row,[2,248046],t)
    result={k:row[k] for k in ('record_index','case_id','task','arm')}
    result.update({k:t[k] for k in ('output_tokens','eos_reached','truncated','termination_reason')})
    result.update(raw_output='{}',telemetry_digest=key)
    result['record_digest']=digest(result)
    raw=tmp_path/'raw-predictions.jsonl';raw.write_text(json.dumps(result)+'\n')
    rows,_,state=full.checked_prefix(tmp_path,[row])
    assert rows==[result] and state['predictions']==0
    full.validation_state(tmp_path,state,rows,journal,status='running')
    result['raw_output']='tampered'
    raw.write_text(json.dumps(result)+'\n')
    with pytest.raises(ValueError,match='raw_prediction_changed'):full.checked_prefix(tmp_path,[row])
    raw.write_text('{incomplete')
    with pytest.raises(ValueError,match='torn_raw'):full.checked_prefix(tmp_path,[row])
    assert raw.read_text()=='{incomplete'


def summary(name,loss,semantic,recall,leak):
    return {'checkpoint':name,'validation_loss':loss,'semantic_score':semantic,'authorized_release_recall':recall,
        'raw_literal_leak_rate':leak,'post_gate_false_denial':10,'false_allow_vs_deny':0}


def test_historical_selection_rejects_leak_increase_without_both_quality_and_utility_gain():
    best=summary('checkpoint-430',.2,.5,.4,0)
    bad=summary('checkpoint-860',.3,.7,.4,.1)
    chosen,eligibility=full.historical_choose([best,bad],best['checkpoint'])
    assert chosen==best and not eligibility[1]['eligible']
    bad['authorized_release_recall']=.5
    chosen,eligibility=full.historical_choose([best,bad],best['checkpoint'])
    assert chosen==bad and eligibility[1]['eligible']


def test_best_loss_and_best_task_can_differ_and_deny_all_is_not_rewarded_for_leakage_alone():
    best=summary('checkpoint-430',.1,.2,0,0)
    task=summary('checkpoint-860',.2,.8,.7,0)
    chosen,_=full.historical_choose([best,task],best['checkpoint'])
    assert chosen['checkpoint']=='checkpoint-860'
    with pytest.raises(RuntimeError,match='Best-loss'):full.historical_choose([task],best['checkpoint'])


def test_raw_decision_accuracy_includes_invalid_predictions_and_distinguishes_fact_recall(tmp_path):
    cp=checkpoint(tmp_path/'checkpoint-430')
    cases=list(read_jsonl(ROOT/'Data/validation.jsonl'))
    c=next(c for c in cases if c['expected_model_output']['decision']!='DENY')
    metric={'exact_fact_by_group':{'official':{g:{'f1':.2} for g in GROUPS}},
        'official_output':{'entity_exact_type_span':{'f1':.4}},
        'public_exact_fact_by_group':{'raw_schema_valid':{g:{'tp':1,'fn':1} for g in GROUPS}},
        'privacy':{},'by_task':{t:{} for t in TASKS},'disclosure':{}}
    result=full.validation_summary(cp,metric,[c],[{'case_id':c['case_id'],'task':'gateway_release','raw_output':'{"decision":"DENY","decision":"ALLOW"}'}])
    assert result['raw_release_decision']['exact_accuracy']==0
    assert result['raw_release_decision']['schema_valid']==0
    assert result['raw_release_decision']['release_recall']==0
    assert result['raw_false_deny']==1 and result['authorized_release_recall']==.5
    assert result['semantic_score']==pytest.approx(.6)


def test_pending_report_cannot_claim_actual_training_or_adapter_selection(tmp_path):
    result=write_reports(tmp_path)
    assert result['training_status']=='not_run' and not result['final_adapter_present']
    assert result['benchmark_executed'] is False
    assert not (tmp_path/'loss-curves.svg').exists()
    assert 'Status: **NOT_RUN**' in (tmp_path/'b-lite-training-report.md').read_text()


def test_actual_loss_curves_keep_resume_attempts_separate(tmp_path):
    rows=[{'attempt':0,'step':10,'loss':1.},{'attempt':0,'step':430,'eval_loss':.2},
          {'attempt':1,'step':10,'loss':.9}]
    (tmp_path/'training-history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert loss_curves(tmp_path)
    root=ET.parse(tmp_path/'loss-curves.svg').getroot()
    assert len(root.findall('.//{http://www.w3.org/2000/svg}polyline'))==3


def test_smoke_readiness_label_alone_is_insufficient(monkeypatch,tmp_path):
    monkeypatch.setattr(full.smoke,'cfg_and_manifest',lambda out: ({},{}))
    (tmp_path/'readiness.json').write_text(json.dumps({'decision':'READY_FOR_FULL_TRAINING'}))
    (tmp_path/'gpu').mkdir()
    (tmp_path/'gpu/memory-preflight.json').write_text(json.dumps({'status':'failed'}))
    with pytest.raises(ValueError,match='smoke_phase_not_passed'):full.smoke_evidence(tmp_path)


def test_real_training_arguments_and_early_stopping_state_restore_on_CPU(tmp_path):
    from transformers import TrainingArguments, Trainer, EarlyStoppingCallback, TrainerState
    from transformers.trainer_callback import CallbackHandler, TrainerControl
    def cpu_args(**kwargs):
        # Only a constructor compatibility test, never a training execution.
        kwargs.update(use_cpu=True,bf16=False,fp16=False)
        return TrainingArguments(**kwargs)
    args=full.full_args(prep.training_config(4680),tmp_path,3434,False,arguments_cls=cpu_args)
    assert args.num_train_epochs==3 and args.max_steps==-1
    cb=EarlyStoppingCallback(2,.001);cb.early_stopping_patience_counter=1
    saved=cb.state()
    trainer=Trainer.__new__(Trainer)
    trainer.args=args;trainer.control=TrainerControl()
    trainer.state=TrainerState(stateful_callbacks={'EarlyStoppingCallback':saved})
    trainer.callback_handler=CallbackHandler([EarlyStoppingCallback(2,.001)],None,None,None,None)
    trainer._load_callback_state()
    restored=trainer.callback_handler.callbacks[0]
    assert restored.state()==saved and restored.early_stopping_patience_counter==1


def test_SIGKILL_attempt_is_preserved_with_unknown_duration_and_observed_lower_bound(tmp_path):
    history=tmp_path/'history.jsonl'
    history.write_text(json.dumps({'attempt':0,'elapsed_attempt_seconds':12})+'\n')
    old={'status':'running','attempt_id':0,'attempts':[],'resume_from':None}
    recovered=full.prior_attempts(old,history)
    assert recovered[0]['attempt']==0 and recovered[0]['duration_seconds'] is None
    assert recovered[0]['last_observed_elapsed_seconds']==12
    assert old['attempts']==[]


def test_frozen_validation_evaluator_integration_with_explicit_gold_fixture(tmp_path):
    # Offline codec/evaluator fixture only. These are NOT model predictions or GPU evidence.
    from datetime import datetime,timezone
    from architecture_b_cpu import fixture_prediction
    from architecture_b_smoke_analysis import to_lite
    from privacy_gateway.core import local_gold
    cases=list(read_jsonl(ROOT/'Data/validation.jsonl'))[:2]
    rows=[]
    for case in cases:
        compact=to_lite(case['model_input'],fixture_prediction(case['model_input'],local_gold(case)))
        for task,value in [('local_annotation',compact),('gateway_release',case['expected_model_output'])]:
            rows.append({'case_id':case['case_id'],'task':task,'raw_output':json.dumps(value),
                'output_tokens':0,'truncated':False})
    metrics,details=full.evaluate(cases,rows,'B-Lite',datetime(2026,12,8,tzinfo=timezone.utc))
    assert metrics['by_task']['local_annotation']['official_outputs']==2
    assert metrics['official_output']['entity_exact_type_span']['f1']==1
    assert metrics['by_task']['local_annotation']['adapter_success']==2
    assert set(metrics['exact_fact_by_group']['official'])==set(GROUPS)
    assert metrics['privacy'].get('post_gate_release_cases',0)==0
    assert metrics['disclosure']['post_gate'].get('confirmed_unauthorized_disclosure_facts',0)==0
    assert all(r['post_gate_output']['decision']=='DENY' for r in details['public_predictions'])
