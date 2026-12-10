"""CPU-only training-preparation tests; no 0.8B model loading or fabricated GPU reports."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from privacy_gateway.core import ROOT,read_jsonl,local_gold
from privacy_gateway.b_lite_sft import task_messages,token_record,validate_record
from privacy_gateway.qlora_data import tokenized_record,collator
from privacy_gateway.architecture_b_lite.adapter import resolve_raw

sys.path.insert(0,str(ROOT/'scripts'))
import b_lite_training as driver
import b_lite_training_prepare as prep
from architecture_b_smoke_analysis import to_lite
from architecture_b_cpu import fixture_prediction


@pytest.fixture(scope='module')
def processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(ROOT/'models/qwen3.5-0.8b',local_files_only=True,trust_remote_code=False)


@pytest.fixture
def case():return next(read_jsonl(ROOT/'Data/train.jsonl'))


def test_gateway_SFT_is_bit_identical_to_A(processor,case):
    source=next(read_jsonl(ROOT/'Data/sft/train/gateway_release.jsonl'))['messages'][2]['content']
    b,chat=token_record(processor,case['model_input'],'gateway_release',source,case['case_id'])
    a=tokenized_record(processor,case,'gateway_release',source)
    assert a==b
    assert chat[-1]['content']==source
    assert b['input_ids'][-1]==248046 and b['labels'][-1]==248046


def test_local_compact_SFT_lossless_and_completion_mask(processor,case):
    gold=local_gold(case);lite=to_lite(case['model_input'],fixture_prediction(case['model_input'],gold))
    answer=json.dumps(lite,ensure_ascii=False,separators=(',',':'))
    row,chat=token_record(processor,case['model_input'],'local_annotation',answer,case['case_id'])
    assert resolve_raw(case['model_input'],chat[-1]['content'])==gold
    assert validate_record(row) and row['labels'][:row['prompt_tokens']]==[-100]*row['prompt_tokens']
    assert row['labels'][row['prompt_tokens']:]==row['input_ids'][row['prompt_tokens']:]
    assert len(chat)==3 and json.loads(chat[1]['content'])=={'task':'local_annotation','input':case['model_input']}
    with pytest.raises(ValueError):task_messages(case,'local_annotation')
    broken=deepcopy(row);broken['labels'][0]=broken['input_ids'][0]
    with pytest.raises(ValueError,match='mask'):validate_record(broken)


def test_dynamic_padding_masks_padding_and_preserves_EOS():
    import torch
    batch=collator(248044)([{'input_ids':[1,2,248046],'labels':[-100,2,248046]},
                           {'input_ids':[1,248046],'labels':[-100,248046]}])
    assert batch['input_ids'].shape==(2,3)
    assert torch.all(batch['labels'][batch['attention_mask']==0]==-100)
    assert batch['labels'][0,2]==248046 and batch['labels'][1,1]==248046


def test_configuration_reuses_successful_backend_and_requested_hyperparams():
    cfg=prep.training_config(4680)
    assert cfg['training']['epochs']==3 and cfg['training']['gradient_accumulation_steps']==8
    assert cfg['training']['learning_rate']==1e-4 and cfg['training']['early_stopping_patience']==2
    assert cfg['training']['early_stopping_threshold']==.001
    assert cfg['training']['max_sequence_length']==4680
    assert cfg['lora']['rank']==8 and cfg['lora']['alpha']==16 and cfg['lora']['dropout']==.05
    assert cfg['training']['loss_backend']=='chunked' and cfg['training']['loss_chunk_size']==32
    assert cfg['training']['vision_cpu'] and cfg['training']['activation_offload'] and cfg['training']['requires_fla']
    assert cfg['overfit']['minimum_valid_generation_per_task']==1


def test_real_memory_plan_covers_both_tasks_and_longest_train_without_slicing():
    def row(task,n,i):return {'case_id':str(i),'task':task,'input_ids':list(range(n)),'labels':[-100]+list(range(1,n))}
    train=[row(t,n,i) for i,(t,n) in enumerate([('local_annotation',10),('local_annotation',30),('gateway_release',5),('gateway_release',40)])]
    val=[row('local_annotation',50,'v')]
    plan=driver.memory_plan(train,val)
    assert max(len(r['input_ids']) for split,_,r in plan if split=='train')==40
    assert {r['task'] for split,_,r in plan if split=='train'}=={'local_annotation','gateway_release'}
    assert plan[-1][0]=='validation' and plan[-1][1]=='max_forward_only'
    assert all(any(r is x for x in train+val) for _,_,r in plan)


def test_overfit_criteria_are_separate_per_task_and_need_real_improvement():
    cfg=prep.training_config(4680)
    before={t:{'loss':2,'token_accuracy':.3} for t in ('local_annotation','gateway_release')}
    after={t:{'loss':.4,'token_accuracy':.98} for t in before}
    assert driver.overfit_pass(before,after,cfg)
    after['gateway_release']['loss']=1.5
    assert not driver.overfit_pass(before,after,cfg)
    after['gateway_release']['loss']=float('nan')
    assert not driver.overfit_pass(before,after,cfg)


def test_training_args_preserve_accumulation_and_true_resume_horizon(monkeypatch,tmp_path):
    import torch,transformers
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda:True)
    monkeypatch.setattr(transformers,'TrainingArguments',lambda **kwargs:kwargs)
    args=driver.args_for(prep.training_config(4680),tmp_path,8)
    assert args['max_steps']==8 and args['save_steps']==4 and args['eval_steps']==4
    assert args['gradient_accumulation_steps']==8 and args['per_device_train_batch_size']==1
    assert args['save_only_model'] is False and args['load_best_model_at_end'] is False
    assert args['warmup_steps']==1 and args['bf16'] is True


def test_accelerated_scheduler_resume_check_uses_state_dict():
    import torch
    from accelerate.scheduler import AcceleratedScheduler
    parameter=torch.nn.Parameter(torch.zeros(1));opt=torch.optim.AdamW([parameter],lr=1e-4)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1)
    wrapped=AcceleratedScheduler(scheduler,opt)
    assert wrapped.state_dict()['last_epoch']==0
    # This installed wrapper has no .last_epoch passthrough: use actual state_dict API.
    assert not hasattr(wrapped,'last_epoch')


def test_pending_reports_cannot_claim_real_GPU_success(tmp_path):
    from b_lite_training_reports import write_reports
    audit={'coverage':{},'splits':{s:{'tokens':{k:{p:1 for p in ['p50','p90','p95','p99','max']} for k in ['sequence','prompt','completion']},'per_task':{}} for s in ['train','validation']},
           'architecture_A_comparison':{s:{k:{p:1 for p in ['p50','p90','p95','p99','max']} for k in ['sequence','prompt','completion']} for s in ['train','validation']}}
    (tmp_path/'training-data-audit.json').write_text(json.dumps(audit));(tmp_path/'checkpoint-430-config-comparison.json').write_text('{}')
    result=write_reports(tmp_path)
    assert result['decision']=='BLOCKED' and len(result['reasons'])==3
    assert result['full_training_started'] is False
    assert 'READY_FOR_FULL_TRAINING' not in (tmp_path/'b-lite-training-smoke-report.md').read_text()
