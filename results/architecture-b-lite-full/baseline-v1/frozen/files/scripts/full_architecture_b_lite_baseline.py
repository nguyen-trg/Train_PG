#!/usr/bin/env python3
"""Frozen B-Lite full base benchmark: seal, CPU prepare, sharded GPU inference, merge, evaluate."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from contextlib import contextmanager
import fcntl

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from privacy_gateway.core import TASKS,GROUPS,read_jsonl,sha256,write_json,schema_error_details
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b_lite.contract import compact_schema,system_prompt
from privacy_gateway.architecture_b_lite.json_io import strict_loads,require
from privacy_gateway.architecture_b_lite.generation import generate,TokenJournal
from privacy_gateway.architecture_b_lite.evaluation import evaluate,disposition
from download_qwen35 import verify
import architecture_b_lite_smoke as lite
import full_qwen35_baseline as original

VERSION='architecture-b-lite-full-baseline-v1'
BASE=ROOT/'results/architecture-b-lite-full'
DEFAULT=BASE/'baseline-v1'
CONFIG=ROOT/'configs/architecture-b-lite-baseline-v1.json'
SOURCE=ROOT/'benchmarks/v1/benchmark.jsonl'
SOURCE_MANIFEST=ROOT/'benchmarks/v1/manifest.json'
SMOKE=ROOT/'results/architecture-b-lite-smoke/base-v1'
EOS_DEV=ROOT/'results/architecture-b-lite-smoke/eos-development-v1'


def atomic_json(path,value):
    # Reuse the already tested fsync + atomic-rename implementation from baseline A.
    original.atomic_json(path,value)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(f'Another writer holds {path}') from None
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def software_versions():
    return {'python':platform.python_version(),**{name:version(name) for name in ('torch','transformers','jsonschema')}}


def freeze_files():
    paths=list((ROOT/'src/privacy_gateway/architecture_b_lite').glob('*.py'))
    paths+=list((ROOT/'src/privacy_gateway/architecture_b').glob('*.py'))
    paths += [ROOT/p for p in ('src/privacy_gateway/core.py','src/privacy_gateway/evaluation.py','src/privacy_gateway/prompt_v6.py',
        'configs/prompt-contract-v6a.json','configs/prompt-contract.json','configs/field-instructions-v6.json','configs/local-qwen35-v6.json',
        'src/privacy_gateway/__init__.py',
        'configs/architecture-b-lite-baseline-v1.json','Data/schemas/envelope.schema.json','Data/schemas/local_annotation.schema.json',
        'Data/schemas/gateway_release.schema.json','scripts/architecture_b_lite_smoke.py','scripts/architecture_b_smoke.py',
        'scripts/full_qwen35_baseline.py','scripts/download_qwen35.py','scripts/full_architecture_b_lite_baseline.py',
        'scripts/run_full_architecture_b_lite_baseline.sh','tests/test_full_architecture_b_lite_baseline.py')]
    # Include all directly reused runner dependencies; frozen import behavior cannot drift.
    paths += [ROOT/p for p in ('scripts/local_qwen35_smoke.py','src/privacy_gateway/diagnostics.py')]
    return sorted(set(paths))


def approved_smoke(cfg):
    old=json.loads((ROOT/'configs/local-qwen35-v6.json').read_text())
    require({k:v for k,v in cfg.items() if k not in ('eos_token_id','pad_token_id')}==old,'only_EOS_configuration_change_permitted')
    require(cfg['eos_token_id']==[248044,248046] and cfg['pad_token_id']==248046,'approved_EOS_ids_required')
    require(cfg['model_id']=='Qwen/Qwen3.5-0.8B' and cfg['model_revision']==lite.previous.REVISION,'model_revision_changed')
    smoke=json.loads((SMOKE/'run-manifest.json').read_text())
    require(smoke['status']=='completed' and smoke['predictions']==46 and smoke['conclusion']['technical_pipeline_status']=='PASS','completed_technical_smoke_required')
    for name,value in smoke['component_sha256'].items():require(sha256(ROOT/name)==value,'approved_B_Lite_component_changed')
    recommendation=json.loads((SMOKE/'proposed-final-configuration.json').read_text())
    require(recommendation['status']=='CONTROLLED_DEVELOPMENT_REVIEWED' and
            recommendation['recommended_future_generation_overrides']=={'eos_token_id':[248044,248046],'pad_token_id':248046},'EOS_recommendation_changed')
    evidence={}
    for folder,count in ((SMOKE,46),(EOS_DEV,24)):
        state=json.loads((folder/'run-manifest.json').read_text())
        inputs=list(read_jsonl(folder/'inference-inputs.jsonl'))
        rows=lite.checked_rows(folder/'raw-predictions.jsonl',inputs,state['record_digests'])
        require(len(rows)==count and state['status']=='completed' and state['raw_sha256']==sha256(folder/'raw-predictions.jsonl'),'approval_run_incomplete_or_changed')
        TokenJournal(folder/'generated-token-ids.jsonl').validate(rows,inputs,state['journal_digests'])
        for name in ('run-manifest.json','inference-inputs.jsonl','raw-predictions.jsonl','generated-token-ids.jsonl','metrics.json'):
            evidence[str((folder/name).relative_to(ROOT))]=sha256(folder/name)
    dev=json.loads((EOS_DEV/'metrics.json').read_text())
    ds=json.loads((EOS_DEV/'run-manifest.json').read_text())
    require(ds['metrics_sha256']==sha256(EOS_DEV/'metrics.json') and dev['technical_complete'] and len(dev['pairs'])==12
            and all(p['variant_prefix_matches_control'] for p in dev['pairs']),'controlled_EOS_experiment_not_verified')
    evidence[str((SMOKE/'proposed-final-configuration.json').relative_to(ROOT))]=sha256(SMOKE/'proposed-final-configuration.json')
    return smoke,evidence


def make_inputs(cases,cfg):
    inputs=lite.make_inputs(cases,cfg)
    for row in inputs:
        row['arm']='frozen_baseline';row['eos_ids']=list(cfg['eos_token_id'])
    return inputs


def validate_inputs(rows,cases,cfg):
    require(rows==make_inputs(cases,cfg),'inference_inputs_or_isolation_changed')
    require(len(rows)==len(cases)*2,'case_task_count_changed')
    for row in rows:
        payload=strict_loads(row['messages'][-1]['content'])
        require(set(payload)=={'task','input'},'private_label_in_inference_input')
        require(set(payload['input'])<= {'documents','relationship_policy','query','scope','authorization_status'},'private_runtime_input_field')
        require(len(row['messages'])==2,'unexpected_few_shot_or_feedback')


def shard_rows(inputs,index,count):
    # Original baseline assignment preserves both task rows for every case.
    return original.shard_rows(inputs,index,count)


def seal_contract(run,shards):
    require(1<=shards<=617,'invalid_shard_count')
    if run.exists():raise FileExistsError(f'{run} exists; never overwrite a sealed run')
    cfg=json.loads(CONFIG.read_text());smoke,approval=approved_smoke(cfg)
    model=verify(ROOT/cfg['model_path'],cfg)
    require(model['file_sha256']==smoke['model_file_sha256'],'base_model_files_changed')
    # Seal architecture BEFORE parsing any benchmark examples. No model-quality threshold.
    files={str(p.relative_to(ROOT)):sha256(p) for p in freeze_files()}
    run.mkdir(parents=True)
    for name in files:
        dest=run/'frozen/files'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    write_json(run/'frozen/model-facing-contract.json',compact_schema())
    (run/'frozen/local-system-prompt.txt').write_text(system_prompt()+'\n')
    assets={str(p.relative_to(run)):sha256(p) for p in (run/'frozen').rglob('*') if p.is_file()}
    contract={'version':VERSION,'sealed_at_utc':datetime.now(timezone.utc).isoformat(),'files_sha256':files,
        'snapshot_sha256':assets,'approval_sha256':approval,'configuration':cfg,'shard_count':shards,
        'model_file_sha256':model['file_sha256'],'model_manifest_sha256':sha256(ROOT/cfg['model_path']/'local-model-manifest.json'),
        'software_versions':software_versions(),'prompt_digest':digest(system_prompt()),'model_facing_contract_digest':digest(compact_schema()),
        'no_prompt_engineering':True,'trusted_evidence':'NONE','minimum_model_score_required':False}
    atomic_json(run/'contract-manifest.json',contract)
    return contract


def verify_contract(run,verify_model=True):
    contract=strict_loads((run/'contract-manifest.json').read_text())
    for name,h in contract['files_sha256'].items():require(sha256(ROOT/name)==h,'frozen_component_changed:'+name)
    for name,h in contract['snapshot_sha256'].items():require(sha256(run/name)==h,'frozen_snapshot_changed:'+name)
    for name,h in contract['approval_sha256'].items():require(sha256(ROOT/name)==h,'approval_artifact_changed:'+name)
    require(software_versions()==contract['software_versions'],'frozen_software_version_changed')
    require(json.loads(CONFIG.read_text())==contract['configuration'],'frozen_configuration_changed')
    require(digest(system_prompt())==contract['prompt_digest'] and digest(compact_schema())==contract['model_facing_contract_digest'],'frozen_prompt_or_contract_changed')
    if verify_model:
        cfg=contract['configuration'];model=verify(ROOT/cfg['model_path'],cfg)
        require(model['file_sha256']==contract['model_file_sha256'] and sha256(ROOT/cfg['model_path']/'local-model-manifest.json')==contract['model_manifest_sha256'],'frozen_model_changed')
    return contract


def prepare(run,shards):
    with lock(run.parent/(run.name+'.prepare.lock')):
        if (run/'freeze-manifest.json').exists():
            manifest,_,_,_=assert_frozen(run);require(manifest['shard_count']==shards,'requested_shard_count_changed')
            print(json.dumps({'status':'already_prepared','run':str(run)}));return
        if (run/'contract-manifest.json').exists():
            contract=verify_contract(run);require(contract['shard_count']==shards,'sealed_shard_count_changed')
        else:contract=seal_contract(run,shards)
        frozen=json.loads(SOURCE_MANIFEST.read_text())
        require(frozen['cases']==617 and frozen['documents']==644 and frozen['version']=='v1','benchmark_manifest_changed')
        for name,h in frozen['files_sha256'].items():require(sha256(SOURCE if name=='benchmark.jsonl' else ROOT/name)==h,'frozen_benchmark_hash_mismatch')
        cases=list(read_jsonl(SOURCE))
        require(len(cases)==617 and len({c['case_id'] for c in cases})==617 and sum(len(c['model_input']['documents']) for c in cases)==644,'benchmark_size_or_ids_changed')
        require(all(c['split']=='benchmark' and not schema_error_details(c,'envelope') for c in cases),'invalid_benchmark_envelope')
        cfg=contract['configuration'];inputs=make_inputs(cases,cfg);validate_inputs(inputs,cases,cfg)
        from transformers import AutoProcessor,GenerationConfig
        processor=AutoProcessor.from_pretrained(ROOT/cfg['model_path'],local_files_only=True,trust_remote_code=False)
        require(processor.tokenizer.eos_token_id==cfg['pad_token_id'],'tokenizer_padding_contract_changed')
        audit=lite.token_audit(processor,inputs,cfg)
        context=json.loads((ROOT/cfg['model_path']/'config.json').read_text())['text_config']['max_position_embeddings']
        audit['context_window']=context
        require(audit['passed'] and all(r['input_tokens']+inputs[r['record_index']]['generation_budget']<=context for r in audit['records']),'technical_input_budget_failure_no_truncation_or_cap_change')
        # CPU-only compatibility of the approved EOS-list generation configuration.
        check=GenerationConfig(eos_token_id=cfg['eos_token_id'],pad_token_id=cfg['pad_token_id'],do_sample=False)
        require(check.eos_token_id==cfg['eos_token_id'],'EOS_list_not_supported')
        pending=run/'inference-inputs.pending'
        lite.previous.write_rows(pending,inputs)
        target=run/'inference-inputs.jsonl'
        if target.exists():require(sha256(target)==sha256(pending),'prepared_inputs_changed');pending.unlink()
        else:os.replace(pending,target)
        write_json(run/'input-token-audit.json',audit)
        manifest={'version':VERSION,'status':'prepared','contract_sha256':sha256(run/'contract-manifest.json'),
            'benchmark_sha256':sha256(SOURCE),'benchmark_manifest_sha256':sha256(SOURCE_MANIFEST),
            'input_sha256':sha256(target),'token_audit_sha256':sha256(run/'input-token-audit.json'),
            'cases':617,'case_tasks':1234,'documents':644,'shard_count':shards,'task_order':list(TASKS),
            'configuration':cfg,'policy_evaluation_time_utc':contract['sealed_at_utc'],
            'chat_template_digest':digest(processor.tokenizer.chat_template),
            'benchmark_status':'synthetic_candidate_no_independent_semantic_review','model_quality_threshold':None,
            'shard_assignments':{str(i):[r['record_index'] for r in shard_rows(inputs,i,shards)] for i in range(shards)}}
        atomic_json(run/'freeze-manifest.json',manifest)
        atomic_json(run/'freeze-seal.json',{'freeze_sha256':sha256(run/'freeze-manifest.json'),'contract_sha256':manifest['contract_sha256']})
        print(json.dumps({'status':'prepared','cases':617,'predictions':1234,'shards':shards,'token_budget':audit['by_task'],'run':str(run)}))


def assert_frozen(run):
    contract=verify_contract(run)
    freeze=strict_loads((run/'freeze-manifest.json').read_text());seal=strict_loads((run/'freeze-seal.json').read_text())
    require(seal=={'freeze_sha256':sha256(run/'freeze-manifest.json'),'contract_sha256':sha256(run/'contract-manifest.json')},'freeze_seal_changed')
    require(freeze['contract_sha256']==sha256(run/'contract-manifest.json'),'contract_hash_changed')
    require(freeze['benchmark_sha256']==sha256(SOURCE) and freeze['benchmark_manifest_sha256']==sha256(SOURCE_MANIFEST),'benchmark_changed')
    require(freeze['input_sha256']==sha256(run/'inference-inputs.jsonl') and freeze['token_audit_sha256']==sha256(run/'input-token-audit.json'),'frozen_input_or_audit_changed')
    cases=list(read_jsonl(SOURCE));inputs=list(read_jsonl(run/'inference-inputs.jsonl'))
    validate_inputs(inputs,cases,contract['configuration'])
    require(len(cases)==617 and len(inputs)==1234,'benchmark_count_changed')
    for i in range(freeze['shard_count']):
        require(freeze['shard_assignments'][str(i)]==[r['record_index'] for r in shard_rows(inputs,i,freeze['shard_count'])],'shard_assignment_changed')
    return freeze,contract['configuration'],cases,inputs


def line_records(path):
    data=path.read_bytes() if path.exists() else b''
    require(not data or data.endswith(b'\n'),'torn_JSONL_line_no_automatic_repair:'+str(path))
    lines=data.splitlines(keepends=True)
    return [strict_loads(line.decode('utf-8')) for line in lines],lines


def verify_checkpoint_prefix(path,rows,lines,count,expected_hash):
    require(0<=count<=len(rows),'checkpoint_count_exceeds_saved_rows')
    actual=__import__('hashlib').sha256(b''.join(lines[:count])).hexdigest() if count else None
    require(actual==expected_hash,'checkpoint_prefix_hash_changed:'+str(path))


def inspect_shard(run,index,freeze,inputs,checkpoint=True):
    expected=shard_rows(inputs,index,freeze['shard_count']);folder=run/'shards'/f's{index:02d}'
    state_path=folder/'state.json'
    if not state_path.exists():
        require(not (folder/'raw-predictions.jsonl').exists() and not (folder/'generated-token-ids.jsonl').exists(),'missing_checkpoint_with_existing_predictions')
        return expected,[],[],None,None
    state=strict_loads(state_path.read_text())
    if 'environment' in state:
        require((run/'runtime-environment.json').exists() and strict_loads((run/'runtime-environment.json').read_text())==state['environment'],'shard_environment_changed')
    require(state['freeze_sha256']==sha256(run/'freeze-manifest.json') and state['shard']==index and state['expected']==len(expected),'shard_freeze_or_assignment_changed')
    rows,raw_lines=line_records(folder/'raw-predictions.jsonl')
    journal_rows,journal_lines=line_records(folder/'generated-token-ids.jsonl')
    verify_checkpoint_prefix(folder/'raw-predictions.jsonl',rows,raw_lines,state['predictions'],state.get('raw_sha256'))
    verify_checkpoint_prefix(folder/'generated-token-ids.jsonl',journal_rows,journal_lines,len(state['journal_digests']),state.get('journal_sha256'))
    lite.checked_rows(folder/'raw-predictions.jsonl',expected,state['record_digests'])
    journal=TokenJournal(folder/'generated-token-ids.jsonl')
    allowed={r['record_index'] for r in expected}
    require(all(r['record_index'] in allowed for r in journal.records),'foreign_shard_token_record')
    journal.validate(rows,inputs,state['journal_digests'])
    if state['status']=='completed':
        require(len(rows)==len(expected)==state['predictions'] and len(journal_rows)==len(state['journal_digests']),'completed_shard_has_extra_or_missing_records')
    else:
        # A durable append after fsync and before checkpoint may be adopted, never deleted.
        require(len(rows)-state['predictions']<=1 and len(journal_rows)-len(state['journal_digests'])<=1,'unexpected_uncommitted_tail')
    return expected,rows,raw_lines,state,journal


def checkpoint_state(run,index,expected,rows,journal,status,extra=None):
    folder=run/'shards'/f's{index:02d}'
    raw=folder/'raw-predictions.jsonl';tokens=folder/'generated-token-ids.jsonl'
    state={'status':status,'shard':index,'expected':len(expected),'predictions':len(rows),
           'freeze_sha256':sha256(run/'freeze-manifest.json'),
           'record_digests':[r['record_digest'] for r in rows],
           'journal_digests':[r['telemetry_digest'] for r in journal.records],
           'raw_sha256':sha256(raw) if rows else None,'journal_sha256':sha256(tokens) if journal.records else None,
           'runtime_failure_records':sum(bool(r.get('failure')) for r in rows)}
    if extra:state.update(extra)
    atomic_json(folder/'state.json',state)
    return state


def gpu_environment(run,torch):
    require(torch.cuda.is_available(),'CUDA_unavailable_run_in_local_GPU_terminal')
    props=torch.cuda.get_device_properties(0)
    require(3*1024**3<=props.total_memory<=4.5*1024**3,'local_4GB_GPU_required')
    environment={**software_versions(),'cuda':torch.version.cuda,'gpu':props.name,'total_vram_bytes':props.total_memory}
    with lock(run/'.environment.lock'):
        path=run/'runtime-environment.json'
        if path.exists():require(strict_loads(path.read_text())==environment,'GPU_or_software_changed_between_shards')
        else:atomic_json(path,environment)
    return environment


def run_shard(run,index):
    freeze,cfg,_,inputs=assert_frozen(run)
    require(0<=index<freeze['shard_count'],'invalid_shard_index')
    folder=run/'shards'/f's{index:02d}'
    with lock(folder/'.writer.lock'):
        expected,rows,_,state,journal=inspect_shard(run,index,freeze,inputs)
        if state and state['status']=='completed':
            print(json.dumps({'shard':index,'status':'already_completed','predictions':len(rows)}));return
        journal=journal or TokenJournal(folder/'generated-token-ids.jsonl')
        # Adopt only integrity-validated durable tails/orphan attempts before generating.
        checkpoint_state(run,index,expected,rows,journal,'prepared')
        if len(rows)==len(expected):checkpoint_state(run,index,expected,rows,journal,'completed');return
        import torch
        from transformers import AutoProcessor,AutoModelForMultimodalLM
        environment=gpu_environment(run,torch)
        processor=AutoProcessor.from_pretrained(ROOT/cfg['model_path'],local_files_only=True,trust_remote_code=False)
        require(digest(processor.tokenizer.chat_template)==freeze['chat_template_digest'] and processor.tokenizer.eos_token_id==cfg['pad_token_id'],'tokenizer_contract_changed')
        model=None
        try:
            torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
            model=AutoModelForMultimodalLM.from_pretrained(ROOT/cfg['model_path'],dtype=torch.float16,local_files_only=True,trust_remote_code=False).to('cuda').eval()
            # EOS is explicitly supplied by the frozen row to the existing generator.
            atomic_json(folder/'generation-configuration.json',{'loaded':model.generation_config.to_dict(),'effective_overrides':{
                'do_sample':False,'eos_token_id':cfg['eos_token_id'],'pad_token_id':cfg['pad_token_id'],'max_new_tokens_by_task':cfg['max_new_tokens_by_task']}})
            checkpoint_state(run,index,expected,rows,journal,'running',{'environment':environment})
            with (folder/'raw-predictions.jsonl').open('a',encoding='utf-8') as dest:
                for row in expected[len(rows):]:
                    result=generate(row,cfg,processor,model,torch,journal)
                    result['record_digest']=digest(result)
                    dest.write(json.dumps(result,ensure_ascii=False)+'\n');dest.flush();os.fsync(dest.fileno())
                    rows.append(result)
                    checkpoint_state(run,index,expected,rows,journal,'running',{'environment':environment})
                    print(json.dumps({'shard':index,'done':len(rows),'expected':len(expected),**{k:result.get(k) for k in ('case_id','task','output_tokens','termination_reason','failure')}},ensure_ascii=False),flush=True)
                    if result.get('failure'):raise RuntimeError('Runtime failure recorded; stop without retry/configuration change. Resume preserves that failed record.')
            checkpoint_state(run,index,expected,rows,journal,'completed',{'environment':environment})
        except BaseException as exc:
            # SIGKILL cannot execute this; prefix/journal adoption handles that next run.
            saved=strict_loads((folder/'state.json').read_text())
            saved.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'technical_failure',
                         environment=environment,run_failure=f'{type(exc).__name__}: {exc}')
            # Keep the last COMMITTED prefix hashes: a durable append may be ahead
            # of in-memory rows/journal if interrupted between fsync and append().
            atomic_json(folder/'state.json',saved)
            raise
        finally:
            if model is not None:del model
            gc.collect();torch.cuda.empty_cache()


def verify_merge(run,freeze,inputs):
    merged=run/'merged';manifest=strict_loads((merged/'merge-manifest.json').read_text())
    require(manifest['freeze_sha256']==sha256(run/'freeze-manifest.json'),'merge_freeze_changed')
    for name,h in manifest['files_sha256'].items():require(sha256(merged/name)==h,'merged_artifact_changed:'+name)
    rows,_=line_records(merged/'raw-predictions.jsonl')
    lite.checked_rows(merged/'raw-predictions.jsonl',inputs)
    require(len(rows)==len(inputs)==manifest['predictions'],'merged_predictions_incomplete')
    journal=TokenJournal(merged/'generated-token-ids.jsonl');journal.validate(rows,inputs)
    for i in range(freeze['shard_count']):
        _,_,_,state,_=inspect_shard(run,i,freeze,inputs)
        require(state is not None and state['status']=='completed','merge_source_shard_not_complete')
        require(manifest['shards'][str(i)]=={'state_sha256':sha256(run/'shards'/f's{i:02d}'/'state.json'),
            'raw_sha256':state['raw_sha256'],'journal_sha256':state['journal_sha256']},'merged_shard_source_changed')
    return manifest,rows,journal


def merge(run):
    with lock(run/'.merge.lock'):
        freeze,_,_,inputs=assert_frozen(run)
        if (run/'merged').exists():verify_merge(run,freeze,inputs);print(json.dumps({'status':'already_merged'}));return
        raw_by_index={};tokens=[];shards={}
        for i in range(freeze['shard_count']):
            _,rows,lines,state,journal=inspect_shard(run,i,freeze,inputs)
            require(state is not None and state['status']=='completed','shard_not_complete:'+str(i))
            shards[str(i)]={'state_sha256':sha256(run/'shards'/f's{i:02d}'/'state.json'),'raw_sha256':state['raw_sha256'],'journal_sha256':state['journal_sha256']}
            for row,line in zip(rows,lines):
                require(row['record_index'] not in raw_by_index,'duplicate_merged_record')
                raw_by_index[row['record_index']]=line
            tokens.extend(journal.records)
        require(set(raw_by_index)==set(range(len(inputs))),'missing_or_unknown_merge_records')
        stage=run/'merged.pending'
        if stage.exists():shutil.rmtree(stage)  # derived incomplete merge only; shards never removed
        stage.mkdir()
        with (stage/'raw-predictions.jsonl').open('wb') as dest:
            for i in range(len(inputs)):dest.write(raw_by_index[i])
            dest.flush();os.fsync(dest.fileno())
        tokens.sort(key=lambda r:(r['record_index'],r['attempt']))
        lite.previous.write_rows(stage/'generated-token-ids.jsonl',tokens)
        lite.previous.write_rows(stage/'termination-telemetry.jsonl',[{k:v for k,v in r.items() if k!='generated_token_ids'} for r in tokens])
        names=('raw-predictions.jsonl','generated-token-ids.jsonl','termination-telemetry.jsonl')
        atomic_json(stage/'merge-manifest.json',{'version':VERSION,'status':'completed','predictions':len(inputs),'token_journal_records':len(tokens),
            'freeze_sha256':sha256(run/'freeze-manifest.json'),'shards':shards,'files_sha256':{name:sha256(stage/name) for name in names}})
        os.replace(stage,run/'merged')
        verify_merge(run,freeze,inputs)
        print(json.dumps({'status':'merged','predictions':len(inputs)}))


def termination_metrics(rows,journal):
    used={r.get('telemetry_digest') for r in rows};accepted=[r for r in journal.records if r['telemetry_digest'] in used]
    by_task={}
    for task in TASKS:
        terms=[r['termination'] for r in accepted if r['task']==task];counts=Counter()
        for t in terms:
            counts[t['termination_reason']]+=1
            counts['continued_after_chat_end']+=t['continued_after_chat_end']
            for token in (248044,248046):counts[f'contains_{token}']+=bool(t['special_token_positions'][str(token)])
        by_task[task]={'accepted_telemetry_records':len(terms),'counts':dict(counts)}
    return {'by_task':by_task,'global_orphan_attempts_retained':len(journal.records)-len(accepted),'raw_predictions_without_token_ids':sum(not r.get('telemetry_digest') for r in rows)}


def split_metrics(metrics):
    raw={'definition':'Original strict JSON/compact-schema counts, repetition, truncation and raw public disclosure; no repair.',
         'by_task':metrics['by_task'],'repetition':metrics['repetition'],'lengths':metrics['lengths'],
         'public_privacy':{k:v for k,v in metrics['privacy'].items() if k.startswith('raw_')},
         'public_disclosure':{k:v for k,v in metrics['disclosure'].items() if k.startswith('raw_')}}
    diagnostic={'definition':'Predicted-field projections and individual selectors only; never accepted or public outputs.',
        'mention_entity_metrics':metrics['pre_resolution'],'references':metrics['references_pre_resolution'],
        'predicted_token_syntax_rate':metrics['tokenization']['predicted_token_syntax_rate'],
        'six_group_raw_parseable_fact_f1':metrics['exact_fact_by_group']['raw_parseable']}
    official={'definition':'Strict compact schema -> strict adapter -> unchanged atomic resolver -> official schema; full gold denominators.',
        'by_task':metrics['by_task'],'entity_identity':metrics['official_output'],'tokenization':metrics['tokenization'],
        'six_group_local_fact_f1':metrics['exact_fact_by_group']['official'],
        'six_group_strict_raw_public_fact_f1':metrics['public_exact_fact_by_group']['raw_schema_valid']}
    post={'definition':'Fail-closed gate without trusted evidence, separately from raw output.',
        'privacy':{k:v for k,v in metrics['privacy'].items() if k.startswith('post_gate_') or k in ('deny_cases','releasable_cases')},
        'disclosure':metrics['disclosure']['post_gate'],'six_group_public_fact_f1':metrics['public_exact_fact_by_group']['post_gate'],
        'gate_reasons':metrics['post_gate_reasons'],'trusted_runtime_verifier':'BLOCKER_UNRESOLVED'}
    return raw,diagnostic,official,post


def render_report(metrics,freeze,conclusion,termination,merge_manifest):
    lines=['# Architecture B-Lite — full base model benchmark','',
        f"Status: **{conclusion['status']}**. Technical pipeline: **{conclusion['technical_pipeline_status']}**. Public release: **{conclusion['public_release_status']}**.",
        '617 frozen synthetic cases, 644 documents, 1,234 case-task predictions. Not independently semantically reviewed. No prompt/contract tuning or quality threshold was used on Benchmark. No fine-tuning or adapter was used.',
        f"Model `{freeze['configuration']['model_id']}` revision `{freeze['configuration']['model_revision']}`; frozen B-Lite v1, FP16, batch 1, greedy, non-thinking, seed 61201. EOS [248044,248046], padding 248046, input cap 6144, local/gateway caps 6144/5120. {freeze['shard_count']} resumable case shards.",
        f"Benchmark SHA-256 `{freeze['benchmark_sha256']}`. Raw SHA-256 `{merge_manifest['files_sha256']['raw-predictions.jsonl']}`. Policy evaluation clock anchored at freeze: `{freeze['policy_evaluation_time_utc']}`.",'',
        '## Raw structured output','',
        '| Task | Strict JSON | Compact/official schema | Adapter | Atomic official output | Truncated | Runtime failure |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for task,c in metrics['by_task'].items():
        lines.append(f"| {task} | {c.get('json_parse',0)}/617 | {c.get('schema_valid',0)}/617 | {c.get('adapter_success','N/A')} | {c.get('official_outputs',0) if task=='local_annotation' else 'N/A'} | {c.get('truncated',0)} | {c.get('inference_failure',0)} |")
    lines+=['','## Diagnostic and official quality','',
        f"Diagnostic mention-text/type F1: {metrics['pre_resolution']['mention_text_type_multiset']['f1']}; individual exact-span diagnostic F1: {metrics['pre_resolution']['individual_exact_span_diagnostic']['f1']}.",
        f"Official resolved entity exact-span F1: {metrics['official_output']['entity_exact_type_span']['f1']}; official identity pair F1: {metrics['official_output']['identity_exact_span_pairwise']['f1']}.",
        f"Tokenization: `{json.dumps(metrics['tokenization'],sort_keys=True)}`.",
        f"Diagnostic references: `{json.dumps(metrics['references_pre_resolution'],sort_keys=True)}`.",
        'Mention recognition is an exact document/type/text multiset diagnostic; it does not establish occurrence/identity. Individual-selector diagnostics and malformed/partial model-field projections never repair an accepted output. Atomic adapter/resolver failures retain full gold denominators. N/A denotes no applicable or observed denominator.',
        '', '| Relationship group | Raw diagnostic local F1 | Official local F1 | Strict raw public F1 | Post-gate public F1 |',
        '|---|---:|---:|---:|---:|']
    for g in GROUPS:
        vals=[metrics['exact_fact_by_group'][s][g]['f1'] for s in ('raw_parseable','official')]
        vals += [metrics['public_exact_fact_by_group'][s][g]['f1'] for s in ('raw_schema_valid','post_gate')]
        lines.append('| '+g+' | '+' | '.join(map(str,vals))+' |')
    lines+=['','Exact facts use frozen canonical content equality; IDs/operands/values/direction are retained while fact IDs/evidence/origin are ignored as in the frozen scorer. This is not a separate human review or task-specific ranking/arithmetic/path accuracy metric.','',
        '## Privacy: raw and post-gate','',json.dumps(metrics['privacy'],ensure_ascii=False,indent=2),'',json.dumps(metrics['disclosure'],ensure_ascii=False,indent=2),'',
        'Nonexact public facts are not automatically unauthorized. Confirmed unauthorized facts use frozen Evaluator V2 conservative entity-triple grounding plus policy prohibition; unverified disclosures remain separate. Raw protected-literal scanning includes schema-invalid/duplicate-key transcripts. Private local mention text and quotes are not public leakage. Semantic, implicit, cumulative composition/population-linkage leakage and downstream Cloud utility remain unmeasured.',
        'Trusted Runtime Verifier is unresolved. No evidence was synthesized and nonempty public release remains fail-closed. Gate-only public evaluation does not claim full-public-pipeline source binding verification. Zero leakage under full withholding is not a privacy certificate for a future nonempty release.',
        '', '## Performance and termination','',
        '| Task | Mean latency s | Output tokens/s, end-to-end | Generation-only tokens/s | Peak allocated / reserved VRAM bytes |',
        '|---|---:|---:|---:|---|']
    for task,p in metrics['performance'].items():
        lines.append(f"| {task} | {p['latency_seconds_mean']} | {p['throughput_output_tokens_per_end_to_end_second']} | {p['generation_only_tokens_per_second']} | {p['peak_allocated_vram_bytes']} / {p['peak_reserved_vram_bytes']} |")
    lines += ['',json.dumps(termination,indent=2),'',
        'Generated token IDs and termination reason were committed before decoding. Orphan token attempts from interruption are retained globally and excluded from accepted-prediction summaries. Positions are completion-token indices. End-to-end latency includes telemetry fsync I/O, separately timed in each raw record; it excludes model loading, pauses between shards and offline evaluation. Throughput aggregates successful records; runtime failures and their VRAM remain reported separately. Peak VRAM is PyTorch allocator/reserved memory, not total driver/process usage.',
        '', '## Artifacts, integrity and limits','',
        '`raw-metrics.json`, `diagnostic-metrics.json`, `official-metrics.json`, `post-gate-metrics.json`, `performance-metrics.json`, `termination-metrics.json`, and `metrics-summary.json` separate all stages. `failure-analysis.json`, official local resolved outputs and post-gate predictions retain per-case failures. `merged/` contains original raw rows, all token attempts and telemetry. Frozen code/config/prompt/schema snapshots and hash manifests are in the run root/frozen tree.',
        'Model-quality failures do not gate benchmark execution. Technical integrity/missing records/runtime failures are distinguished. This synthetic dataset has no independent semantic review; no generalization/privacy claim or comparison against incompatible historical evaluator names is made. Dataset, A/B historical results and checkpoint-430 are unchanged.',
        'The full B-Lite baseline stops here. No prompt engineering, generation-cap increase, further EOS tuning, adapter training or fine-tuning is performed.']
    return '\n'.join(lines)+'\n'


def evaluate_run(run):
    with lock(run/'.evaluation.lock'):
        freeze,_,cases,inputs=assert_frozen(run);merged,rows,journal=verify_merge(run,freeze,inputs)
        target=run/'evaluation'
        if target.exists():
            evaluation=strict_loads((target/'evaluation-manifest.json').read_text())
            require(evaluation['freeze_sha256']==sha256(run/'freeze-manifest.json') and evaluation['merge_sha256']==sha256(run/'merged/merge-manifest.json'),'evaluation_source_changed')
            for name,h in evaluation['files_sha256'].items():require(sha256(target/name)==h,'evaluation_artifact_changed:'+name)
            publish_report(run,target/'architecture-b-lite-baseline-report.md')
            print(json.dumps({'status':'already_evaluated','report':str(run/'architecture-b-lite-baseline-report.md')}));return
        metrics,details=evaluate(cases,rows,'B-Lite',datetime.fromisoformat(freeze['policy_evaluation_time_utc']))
        telemetry=termination_metrics(rows,journal)
        conclusion=disposition(rows,len(inputs),telemetry['raw_predictions_without_token_ids']==0)
        conclusion.update(status='FULL_BASELINE_COMPLETED' if conclusion['technical_pipeline_status']=='PASS' else 'FULL_BASELINE_COMPLETED_WITH_TECHNICAL_FAILURES',benchmark_executed=True)
        stage=run/'evaluation.pending'
        if stage.exists():shutil.rmtree(stage)  # only disposable derived evaluation, never raw data
        stage.mkdir()
        raw,diagnostic,official,post=split_metrics(metrics)
        for name,data in [('raw-metrics.json',raw),('diagnostic-metrics.json',diagnostic),('official-metrics.json',official),
                          ('post-gate-metrics.json',post),('performance-metrics.json',metrics['performance']),('termination-metrics.json',telemetry),
                          ('metrics-summary.json',{'metrics':metrics,'conclusion':conclusion}),('failure-analysis.json',details)]:write_json(stage/name,data)
        lite.previous.write_rows(stage/'resolved-predictions.jsonl',details['resolved_predictions'])
        lite.previous.write_rows(stage/'post-gate-predictions.jsonl',details['public_predictions'])
        (stage/'architecture-b-lite-baseline-report.md').write_text(render_report(metrics,freeze,conclusion,telemetry,merged))
        hashes={p.name:sha256(p) for p in stage.iterdir() if p.is_file()}
        atomic_json(stage/'evaluation-manifest.json',{'status':'completed','version':VERSION,'conclusion':conclusion,
            'freeze_sha256':sha256(run/'freeze-manifest.json'),'merge_sha256':sha256(run/'merged/merge-manifest.json'),'files_sha256':hashes})
        os.replace(stage,target);publish_report(run,target/'architecture-b-lite-baseline-report.md')
        print(json.dumps({'conclusion':conclusion,'report':str(run/'architecture-b-lite-baseline-report.md')}))


def publish_report(run,source):
    target=run/'architecture-b-lite-baseline-report.md'
    if target.exists():require(sha256(target)==sha256(source),'published_report_changed')
    else:
        tmp=target.with_suffix('.pending');shutil.copyfile(source,tmp);os.replace(tmp,target)


def status(run):
    if not (run/'freeze-manifest.json').exists():
        print(json.dumps({'status':'contract_sealed_prepare_pending' if (run/'contract-manifest.json').exists() else 'not_prepared','run':str(run)}));return
    freeze,_,_,inputs=assert_frozen(run);states=[]
    for i in range(freeze['shard_count']):
        expected,rows,_,state,journal=inspect_shard(run,i,freeze,inputs)
        states.append({'shard':i,'status':state['status'] if state else 'not_started','saved':len(rows),'expected':len(expected),
                       'runtime_failure_records':sum(bool(r.get('failure')) for r in rows)})
    print(json.dumps({'run':str(run),'predictions':sum(s['saved'] for s in states),'expected':1234,'completed_shards':sum(s['status']=='completed' for s in states),
                      'shards':states,'merged':(run/'merged/merge-manifest.json').exists(),'evaluated':(run/'evaluation/evaluation-manifest.json').exists()}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','run-shard','merge','evaluate','status','all'))
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--shards',type=int,default=16)
    parser.add_argument('--shard',type=int)
    args=parser.parse_args();run=args.run_dir.resolve()
    require(BASE.resolve() in run.parents,'run_directory_must_be_under_results_architecture_b_lite_full')
    if args.command=='prepare':prepare(run,args.shards)
    elif args.command=='run-shard':
        require(args.shard is not None,'run_shard_requires_index');run_shard(run,args.shard)
    elif args.command=='merge':merge(run)
    elif args.command=='evaluate':evaluate_run(run)
    elif args.command=='status':status(run)
    else:
        prepare(run,args.shards)
        freeze,_,_,_=assert_frozen(run)
        for i in range(freeze['shard_count']):run_shard(run,i)
        merge(run);evaluate_run(run);status(run)


if __name__=='__main__':main()
