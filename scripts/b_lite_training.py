#!/usr/bin/env python3
"""B-Lite QLoRA preparation/preflight/smoke/tiny overfit ONLY. No full training command."""
from __future__ import annotations
import argparse
from collections import Counter
import contextlib
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

# Match the successful 4GB backend before importing torch/quantization libraries.
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from privacy_gateway.core import read_jsonl,sha256,write_json
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b_lite.json_io import require
from privacy_gateway.qlora_data import TokenDataset,collator
import b_lite_training_prepare as prep
from qlora_train import load_qlora,PINNED
from full_qwen35_baseline import atomic_json


def cfg_and_manifest(out):
    import yaml
    m=prep.verify_preparation(out);cfg=yaml.safe_load(prep.CONFIG.read_text())
    require(cfg['model_id']=='Qwen/Qwen3.5-0.8B' and cfg['revision']=='2fc06364715b967f1860aea9cf38778875588b17','model_identity_changed')
    require(cfg['lora']['rank']==8 and cfg['lora']['alpha']==16 and cfg['lora']['dropout']==0.05,'LoRA_config_changed')
    tr=cfg['training']
    require(tr['micro_batch_size']==1 and tr['gradient_accumulation_steps']==8 and tr['learning_rate']==1e-4 and tr['epochs']==3,'training_config_changed')
    require(tr['early_stopping_patience']==2 and tr['early_stopping_threshold']==0.001,'early_stopping_changed')
    require(tr['loss_backend']=='chunked' and tr['loss_chunk_size']==32 and tr['activation_offload'] and tr['vision_cpu'] and tr['requires_fla'],'successful_memory_backend_required')
    require(all(importlib.metadata.version(k)==v for k,v in PINNED.items()),'pinned_training_package_changed')
    from download_qwen35 import verify
    base=json.loads((ROOT/'configs/local-qwen35-v6.json').read_text())
    require(verify(ROOT/base['model_path'],base)['file_sha256']==m['model_file_sha256'],'base_model_files_changed')
    return cfg,m


def gpu_env(out,cfg):
    import torch
    require(torch.cuda.is_available(),'CUDA_unavailable_use_local_GPU_terminal')
    props=torch.cuda.get_device_properties(0);require(3*1024**3<=props.total_memory<=4.5*1024**3,'local_4GB_GPU_required')
    env={'gpu':props.name,'vram_bytes':props.total_memory,'cuda':torch.version.cuda,
         'packages':{k:importlib.metadata.version(k) for k in [*PINNED,'torch']},'bf16_supported':torch.cuda.is_bf16_supported(),
         'config_sha256':sha256(prep.CONFIG),'dataset_manifest_sha256':sha256(out/'dataset-manifest.json')}
    path=out/'gpu/environment.json'
    if path.exists():require(json.loads(path.read_text())==env,'GPU_or_training_environment_changed')
    else:atomic_json(path,env)
    return env


def tensor_batch(row,device='cuda'):
    import torch
    from privacy_gateway.b_lite_sft import validate_record
    validate_record(row)
    return {'input_ids':torch.tensor([row['input_ids']],device=device,dtype=torch.long),
            'labels':torch.tensor([row['labels']],device=device,dtype=torch.long),
            'attention_mask':torch.ones((1,len(row['input_ids'])),device=device,dtype=torch.long)}


def gradient_check(model):
    import torch
    grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    require(grads and all(torch.isfinite(g).all().item() for g in grads),'missing_or_nonfinite_adapter_gradient')
    require(any(torch.count_nonzero(g).item()>0 for g in grads),'all_adapter_gradients_zero')
    return len(grads)


def checked_model(cfg):
    import torch
    torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    stages={};model,dtype,targets,count=load_qlora(cfg,stages,vision_cpu=cfg['training']['vision_cpu'])
    old=json.loads(prep.OLD_MANIFEST.read_text())
    require(targets==old['targets'] and count==old['trainable_parameters'],'text_LoRA_target_set_differs_from_checkpoint_430')
    return model,dtype,{'memory_stages':stages,'compute_dtype':str(dtype),'trainable_parameters':count,'targets':targets}


def memory_plan(train,validation):
    selected=[];seen=set()
    for task in ('local_annotation','gateway_release'):
        group=sorted((r for r in train if r['task']==task),key=lambda r:len(r['input_ids']))
        for name,i in [('p50',math.ceil((len(group)-1)*.5)),('p95',math.ceil((len(group)-1)*.95)),('max',len(group)-1)]:
            row=group[i];key=(row['case_id'],row['task'])
            if key not in seen:selected.append(('train',name,row));seen.add(key)
    row=max(validation,key=lambda r:len(r['input_ids']));selected.append(('validation','max_forward_only',row))
    return selected


def preflight(out,cfg,m):
    import torch
    import bitsandbytes as bnb
    from privacy_gateway.qlora_loss import chunked_loss
    env=gpu_env(out,cfg);path=out/'gpu/memory-preflight.json'
    if path.exists() and json.loads(path.read_text()).get('status')=='passed':return
    train=list(read_jsonl(out/'derived/train.jsonl'));val=list(read_jsonl(out/'derived/validation.jsonl'))
    plan=memory_plan(train,val);result={'status':'running','environment':env,'probes':[],'validation_optimizer_steps':0,'model_reused_for_training':False}
    start=time.monotonic();model=None
    try:
        torch.cuda.reset_peak_memory_stats();model,dtype,meta=checked_model(cfg);result.update(meta)
        result['loading_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        for split,kind,row in plan:
            batch=tensor_batch(row);torch.cuda.reset_peak_memory_stats();began=time.monotonic()
            probe={'split':split,'kind':kind,'case_id':row['case_id'],'task':row['task'],'sequence_tokens':len(row['input_ids']),
                   'supervised_tokens':row['completion_tokens'],'optimizer_step':False,'status':'running'}
            if split=='train':
                model.train();optimizer=bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad],lr=cfg['training']['learning_rate'])
                with torch.autograd.graph.save_on_cpu(pin_memory=False),torch.autocast('cuda',dtype=dtype):
                    loss=chunked_loss(model,**batch,chunk_size=cfg['training']['loss_chunk_size'])
                require(torch.isfinite(loss).item(),'nonfinite_forward_loss');loss.backward()
                probe['gradient_tensors']=gradient_check(model)
                changed=next(p for p in model.parameters() if p.requires_grad and p.grad is not None and torch.count_nonzero(p.grad).item()>0)
                before=changed.detach().cpu().clone()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],cfg['training']['max_grad_norm'])
                optimizer.step();require(not torch.equal(before,changed.detach().cpu()),'optimizer_did_not_update_adapter')
                require(all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad),'nonfinite_adapter_after_optimizer_step')
                optimizer.zero_grad(set_to_none=True);probe['optimizer_step']=True;del optimizer
            else:
                model.eval()
                with torch.no_grad(),torch.autocast('cuda',dtype=dtype):loss=chunked_loss(model,**batch,chunk_size=cfg['training']['loss_chunk_size'])
                require(torch.isfinite(loss).item(),'nonfinite_validation_forward_loss')
            torch.cuda.synchronize();elapsed=time.monotonic()-began
            probe.update(status='passed',loss=float(loss.detach()),seconds=elapsed,tokens_per_second=len(row['input_ids'])/elapsed,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
            result['probes'].append(probe);atomic_json(path,result);del batch,loss;gc.collect();torch.cuda.empty_cache()
        require(max(p['sequence_tokens'] for p in result['probes'] if p['split']=='train')==max(len(r['input_ids']) for r in train),'longest_train_sample_not_tested')
        slow=min(p['tokens_per_second'] for p in result['probes'] if p['split']=='train')
        total=sum(len(r['input_ids']) for r in train)
        result.update(status='passed',duration_seconds=time.monotonic()-start,
            peak_allocated_bytes=max([result['loading_peak_allocated_bytes']]+[p['peak_allocated_bytes'] for p in result['probes']]),
            estimated_three_epoch_training_hours=3*total/slow/3600,
            duration_estimate_note='Conservative single-step throughput extrapolation, excludes validation/checkpoint/startup and is not measured full-training duration.')
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');atomic_json(path,result);raise
    finally:
        atomic_json(path,result)
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()


def task_evaluate(model,rows,dtype,chunk=32):
    import torch
    import torch.nn.functional as F
    was=model.training;model.eval();totals={t:{'sum_loss':0.,'correct':0,'tokens':0} for t in ('local_annotation','gateway_release')}
    try:
        with torch.no_grad(),torch.autocast('cuda',dtype=dtype):
            core=model.get_base_model()
            for row in rows:
                batch=tensor_batch(row);hidden=core.model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'])[0]
                targets=batch['labels'][:,1:].reshape(-1);h=hidden[:,:-1,:].reshape(-1,hidden.shape[-1]);keep=targets!=-100
                targets=targets[keep];h=h[keep];total=totals[row['task']]
                for offset in range(0,len(targets),chunk):
                    logits=F.linear(h[offset:offset+chunk],core.lm_head.weight).float();labels=targets[offset:offset+chunk]
                    total['sum_loss']+=float(F.cross_entropy(logits,labels,reduction='sum'))
                    total['correct']+=int((logits.argmax(-1)==labels).sum());total['tokens']+=len(labels)
                del batch,hidden,h,targets
        return {t:{'loss':v['sum_loss']/v['tokens'],'token_accuracy':v['correct']/v['tokens'],'supervised_tokens':v['tokens']} for t,v in totals.items() if v['tokens']}
    finally:model.train(was)


def overfit_pass(initial,final,cfg):
    return all(t in initial and t in final and math.isfinite(final[t]['loss']) and
        final[t]['loss']<=initial[t]['loss']*(1-cfg['overfit']['minimum_task_loss_reduction']) and
        final[t]['token_accuracy']>=cfg['overfit']['minimum_task_token_accuracy'] for t in ('local_annotation','gateway_release'))


def selected_overfit_rows(out):
    cases=list(read_jsonl(ROOT/'Data/train.jsonl'))
    release=next(c for c in cases if c['expected_model_output']['decision']!='DENY')
    denial=next(c for c in cases if c['expected_model_output']['decision']=='DENY' and c['case_id']!=release['case_id'])
    ids={release['case_id'],denial['case_id']}
    rows=[r for r in read_jsonl(out/'derived/train.jsonl') if r['case_id'] in ids]
    require(len(rows)==4 and all(r['split']=='train' for r in rows),'tiny_subset_not_exactly_two_train_pairs')
    return rows


def trainer_class():
    import torch
    from transformers import Trainer
    from privacy_gateway.qlora_loss import chunked_loss
    class MemoryTrainer(Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            with (torch.autograd.graph.save_on_cpu(pin_memory=False) if model.training else contextlib.nullcontext()):
                loss=chunked_loss(model,inputs['input_ids'],inputs['attention_mask'],inputs['labels'],32)
            return (loss,{'loss':loss}) if return_outputs else loss
    return MemoryTrainer


def args_for(cfg,folder,steps,overfit=False):
    import torch
    from transformers import TrainingArguments
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tr=cfg['training'];interval=20 if overfit else cfg['smoke']['save_steps']
    return TrainingArguments(output_dir=str(folder),max_steps=steps,num_train_epochs=tr['epochs'],
        per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=8,
        learning_rate=tr['learning_rate'],optim=tr['optimizer'],lr_scheduler_type=tr['scheduler'],warmup_steps=max(1,math.ceil(steps*tr['warmup_ratio'])),
        max_grad_norm=tr['max_grad_norm'],gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        eval_strategy='no' if overfit else 'steps',eval_steps=interval,save_strategy='steps',save_steps=interval,
        save_total_limit=None,load_best_model_at_end=False,bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,
        seed=cfg['seed'],data_seed=cfg['seed'],report_to='none',remove_unused_columns=False,label_names=['labels'],
        prediction_loss_only=True,logging_steps=1,save_only_model=False,restore_callback_states_from_checkpoint=True,
        dataloader_num_workers=0,torch_empty_cache_steps=1)


def checkpoint_valid(path):
    require(all((path/name).is_file() for name in ('adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','training_args.bin')),'checkpoint_model_optimizer_scheduler_RNG_missing')
    return {p.name:sha256(p) for p in path.iterdir() if p.is_file()}


def tiny_generation(out,cfg,model,processor,rows):
    from privacy_gateway.b_lite_sft import task_messages
    from privacy_gateway.architecture_b_lite.generation import generate,TokenJournal
    from privacy_gateway.architecture_b_lite.json_io import strict_loads
    from privacy_gateway.architecture_b_lite.adapter import resolve_raw
    from privacy_gateway.core import schema_error_details,local_gold
    import torch
    ids={r['case_id'] for r in rows}
    cases={c['case_id']:c for c in read_jsonl(ROOT/'Data/train.jsonl') if c['case_id'] in ids}
    inputs={k:c['model_input'] for k,c in cases.items()}
    model.eval();model.config.use_cache=True
    if hasattr(model.config,'text_config'):model.config.text_config.use_cache=True
    model.generation_config.use_cache=True
    journal=TokenJournal(out/'gpu/overfit-generated-token-ids.jsonl');valid=Counter();results=[]
    with (out/'gpu/overfit-raw-predictions.jsonl').open('a',encoding='utf-8') as dest:
        for i,r in enumerate(rows):
            row={'record_index':i,'case_id':r['case_id'],'task':r['task'],'arm':'tiny_overfit_generation',
                 'messages':task_messages(inputs[r['case_id']],r['task']),'eos_ids':cfg['generation']['eos_token_id'],
                 'generation_budget':cfg['generation']['max_new_tokens_by_task'][r['task']]}
            result=generate(row,{'enable_thinking':False,'max_input_tokens':6144},processor,model,torch,journal)
            result['record_digest']=digest(result)
            dest.write(json.dumps(result,ensure_ascii=False)+'\n');dest.flush();os.fsync(dest.fileno())
            record={'case_id':r['case_id'],'task':r['task'],'failure':result.get('failure'),'output_tokens':result.get('output_tokens'),
                    'eos_reached':result.get('eos_reached'),'truncated':result.get('truncated'),'valid':False}
            if not result.get('failure'):
                try:
                    if r['task']=='local_annotation':
                        resolved=resolve_raw(inputs[r['case_id']],result['raw_output'])
                        record['exact_official_gold_match']=resolved==local_gold(cases[r['case_id']])
                    else:
                        parsed=strict_loads(result['raw_output']);require(not schema_error_details(parsed,'gateway_release'),'gateway_schema_invalid')
                        record['exact_official_gold_match']=parsed==cases[r['case_id']]['expected_model_output']
                    record['valid']=True;valid[r['task']]+=1
                except ValueError as exc:record['quality_failure']=str(exc)[:160]
            results.append(record)
    return {'samples':results,'valid_generations_by_task':dict(valid),'runtime_failures':sum(bool(r['failure']) for r in results),
            'pass':all(valid[t]>=cfg['overfit']['minimum_valid_generation_per_task'] for t in ('local_annotation','gateway_release')) and not any(r['failure'] for r in results)}


def segment(out,cfg,folder,train,val,steps,stop_at=None,resume=None,overfit=False,initial=None):
    import torch
    from transformers import AutoProcessor,TrainerCallback,set_seed
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    set_seed(cfg['seed']);torch.cuda.reset_peak_memory_stats();model,dtype,meta=checked_model(cfg)
    processor=AutoProcessor.from_pretrained(ROOT/cfg['model_path'],local_files_only=True,trust_remote_code=False)
    log=out/'gpu'/('overfit-events.jsonl' if overfit else 'smoke-events.jsonl')
    stats={'resume_from':str(resume) if resume else None,'gradient_steps_checked':0,'resume_state_verified':False,**meta}
    before_checkpoint=checkpoint_valid(resume) if resume else None
    started=time.monotonic()
    class Checks(TrainerCallback):
        def on_train_begin(self,args,state,control,**kwargs):
            stats['start_global_step']=state.global_step
            if resume:
                saved=load_file(str(resume/'adapter_model.safetensors'));actual=get_peft_model_state_dict(kwargs['model'])
                require(set(saved)==set(actual) and all(torch.equal(saved[k].cpu(),actual[k].detach().cpu()) for k in saved),'adapter_reload_not_equal')
                expected=json.loads((resume/'trainer_state.json').read_text())['global_step']
                optimizer=kwargs['optimizer'];scheduler=kwargs['lr_scheduler']
                require(state.global_step==expected and bool(optimizer.state) and scheduler.state_dict().get('last_epoch')==expected,'optimizer_scheduler_or_step_not_restored')
                stats['resume_state_verified']=True
        def on_pre_optimizer_step(self,args,state,control,**kwargs):
            gradient_check(kwargs['model']);stats['gradient_steps_checked']+=1
        def on_step_end(self,args,state,control,**kwargs):
            if stop_at is not None and state.global_step==stop_at:
                control.should_training_stop=True;control.should_save=True
            if overfit and state.global_step%cfg['overfit']['eval_every_steps']==0:
                metrics=task_evaluate(kwargs['model'],train.rows,dtype)
                stats.setdefault('task_history',[]).append({'step':state.global_step,'tasks':metrics})
                if overfit_pass(initial,metrics,cfg):control.should_training_stop=True;control.should_save=True
        def on_log(self,args,state,control,logs=None,**kwargs):
            for k,v in (logs or {}).items():
                if k in ('loss','eval_loss','grad_norm') and isinstance(v,(float,int)):require(math.isfinite(v),'NaN_or_Inf_training_log')
            with log.open('a') as dest:
                dest.write(json.dumps({'step':state.global_step,'gradient_checked_steps':stats['gradient_steps_checked'],'peak_vram_bytes':torch.cuda.max_memory_allocated(),**(logs or {})})+'\n');dest.flush()
    trainer=trainer_class()(model=model,args=args_for(cfg,folder,steps,overfit),train_dataset=train,eval_dataset=val,
        data_collator=collator(processor.tokenizer.pad_token_id),callbacks=[Checks()],processing_class=processor.tokenizer)
    trainer.model_accepts_loss_kwargs=False
    result=trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    require(math.isfinite(result.training_loss) and stats['gradient_steps_checked']>0,'training_loss_or_gradient_check_failed')
    stats.update(final_global_step=trainer.state.global_step,training_loss=result.training_loss,
        duration_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        train_metrics=result.metrics,validation_logs=[x for x in trainer.state.log_history if 'eval_loss' in x])
    if resume:require(before_checkpoint==checkpoint_valid(resume),'resume_modified_source_checkpoint')
    checkpoints=sorted(folder.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    require(checkpoints,'no_checkpoint_saved');stats['checkpoints']={str(p.relative_to(out)):checkpoint_valid(p) for p in checkpoints}
    if overfit:
        stats['final_tasks']=task_evaluate(model,train.rows,dtype)
        stats['teacher_forced_overfit_pass']=overfit_pass(initial,stats['final_tasks'],cfg)
        stats['generation_check']=tiny_generation(out,cfg,model,processor,train.rows)
        stats['overfit_pass']=stats['teacher_forced_overfit_pass'] and stats['generation_check']['pass']
    del trainer,model;gc.collect();torch.cuda.empty_cache()
    return stats


def smoke(out,cfg,m,resume=False):
    gpu_env(out,cfg);path=out/'gpu/training-smoke.json'
    if path.exists() and json.loads(path.read_text()).get('status')=='passed':return
    pre=json.loads((out/'gpu/memory-preflight.json').read_text());require(pre['status']=='passed','memory_preflight_required')
    folder=out/'gpu/checkpoints/smoke';result={'status':'running','steps_planned':cfg['smoke']['max_steps']}
    if path.exists():result=json.loads(path.read_text());require(resume,'partial_smoke_requires_resume_or_new_run_id')
    train=TokenDataset(out/'derived/train.jsonl',cfg['smoke']['train_samples']);val=TokenDataset(out/'derived/validation.jsonl',cfg['smoke']['validation_samples'])
    cp=folder/f"checkpoint-{cfg['smoke']['split_step']}"
    try:
        if not cp.exists():
            require(not folder.exists() or not any(folder.iterdir()),'partial_checkpoint_before_split_use_new_run_id')
            result['first_segment']=segment(out,cfg,folder,train,val,cfg['smoke']['max_steps'],stop_at=cfg['smoke']['split_step'])
            atomic_json(path,result)
        checkpoint_valid(cp)
        result['resumed_segment']=segment(out,cfg,folder,train,val,cfg['smoke']['max_steps'],resume=cp)
        require(result['resumed_segment']['start_global_step']==cfg['smoke']['split_step'] and
                result['resumed_segment']['final_global_step']==cfg['smoke']['max_steps'] and result['resumed_segment']['resume_state_verified'],'smoke_resume_test_failed')
        require(result['resumed_segment']['validation_logs'],'no_validation_loss')
        result.update(status='passed',train_samples=len(train),validation_samples=len(val))
    except BaseException as exc:result.update(status='failed',error=f'{type(exc).__name__}: {exc}');atomic_json(path,result);raise
    atomic_json(path,result)


def overfit(out,cfg,m,resume=False):
    import torch
    gpu_env(out,cfg);require(json.loads((out/'gpu/training-smoke.json').read_text())['status']=='passed','training_smoke_required')
    path=out/'gpu/tiny-overfit.json'
    if path.exists() and json.loads(path.read_text()).get('status')=='passed':return
    rows=selected_overfit_rows(out)
    class Tiny:
        def __init__(self,rows):self.rows=rows
        def __len__(self):return len(self.rows)
        def __getitem__(self,i):return {k:self.rows[i][k] for k in ('input_ids','labels')}
    train=Tiny(rows);folder=out/'gpu/checkpoints/overfit';result={'status':'running','samples':[{'case_id':r['case_id'],'task':r['task']} for r in rows]}
    if path.exists():result=json.loads(path.read_text());require(resume,'partial_overfit_requires_resume_or_new_run_id')
    try:
        if 'initial_tasks' not in result:
            model,dtype,_=checked_model(cfg);result['initial_tasks']=task_evaluate(model,rows,dtype)
            del model;gc.collect();torch.cuda.empty_cache();atomic_json(path,result)
        checkpoints=sorted(folder.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1])) if folder.exists() else []
        latest=checkpoints[-1] if checkpoints and resume else None
        require(resume or not checkpoints,'overfit_checkpoint_exists')
        stats=segment(out,cfg,folder,train,None,cfg['overfit']['max_steps'],resume=latest,overfit=True,initial=result['initial_tasks'])
        result.update(stats);result['status']='passed' if stats['overfit_pass'] else 'failed'
        if not stats['overfit_pass']:result['error']='Both tasks require loss reduction >=50%, token accuracy >=95%, and at least one valid tiny generation per task without runtime errors.'
    except BaseException as exc:result.update(status='failed',error=f'{type(exc).__name__}: {exc}');atomic_json(path,result);raise
    atomic_json(path,result);require(result['status']=='passed','tiny_subset_did_not_meet_declared_overfit_criteria')


def reports(out):
    from b_lite_training_reports import write_reports
    return write_reports(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','preflight','smoke','overfit','all','report','status'))
    parser.add_argument('--run-id',default='preparation-v1');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();require(__import__('re').fullmatch(r'[A-Za-z0-9_-]+',args.run_id),'invalid_run_id')
    out=prep.BASE/args.run_id
    if args.command=='prepare':prep.prepare(out);reports(out);return
    if args.command=='all':
        if not (out/'dataset-manifest.json').exists():prep.prepare(out)
        cfg,m=cfg_and_manifest(out)
        for phase in ('preflight','smoke','overfit'):
            cmd=[sys.executable,str(Path(__file__).resolve()),phase,'--run-id',args.run_id]
            if args.resume:cmd+=['--resume']
            subprocess.run(cmd,check=True)
        print(json.dumps(reports(out)));return
    if args.command in ('report','status'):prep.verify_preparation(out);print(json.dumps(reports(out)));return
    cfg,m=cfg_and_manifest(out)
    try:{'preflight':preflight,'smoke':lambda o,c,m:smoke(o,c,m,args.resume),'overfit':lambda o,c,m:overfit(o,c,m,args.resume)}[args.command](out,cfg,m)
    finally:reports(out)
    print(json.dumps(reports(out)))


if __name__=='__main__':main()
