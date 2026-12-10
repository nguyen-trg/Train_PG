#!/usr/bin/env python3
"""Derive/audit Train and Validation only; no Benchmark examples/metrics are read."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from privacy_gateway.core import TASKS,local_gold,read_jsonl,schema_error_details,sha256,write_json
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b_lite.adapter import resolve_raw
from privacy_gateway.architecture_b_lite.json_io import require,strict_loads
from privacy_gateway.architecture_b_lite.contract import compact_schema,system_prompt
from privacy_gateway.b_lite_sft import token_record,text_digest,validate_record
from privacy_gateway.qlora_data import distribution
from architecture_b_cpu import fixture_prediction
from architecture_b_smoke_analysis import to_lite
from download_qwen35 import verify

BASE=ROOT/'results/b-lite-training'
DEFAULT=BASE/'preparation-v1'
BASELINE=ROOT/'results/architecture-b-lite-full/baseline-v1'
OLD_MANIFEST=ROOT/'results/training/training-manifest.json'
OLD_CONFIG=ROOT/'configs/qlora-training.yaml'
CONFIG=ROOT/'configs/b-lite-training-config.yaml'


def frozen_architecture():
    # Read frozen metadata/code hashes ONLY; never load Benchmark records or scores.
    contract=json.loads((BASELINE/'contract-manifest.json').read_text())
    evaluation=json.loads((BASELINE/'evaluation/evaluation-manifest.json').read_text())
    seal=json.loads((BASELINE/'freeze-seal.json').read_text())
    require(evaluation['status']=='completed' and evaluation['conclusion']['technical_pipeline_status']=='PASS','full_base_benchmark_not_technically_complete')
    require(seal['freeze_sha256']==sha256(BASELINE/'freeze-manifest.json') and seal['contract_sha256']==sha256(BASELINE/'contract-manifest.json'),'baseline_seal_changed')
    for name,h in contract['files_sha256'].items():require(sha256(ROOT/name)==h,'frozen_architecture_changed:'+name)
    require(contract['prompt_digest']==digest(system_prompt()) and contract['model_facing_contract_digest']==digest(compact_schema()),'B_Lite_prompt_or_contract_changed')
    return contract


def training_config(maximum):
    import yaml
    old=yaml.safe_load(OLD_CONFIG.read_text());cfg=deepcopy(old)
    cfg['prompt_version']='b-lite-v1'
    cfg['training']['max_sequence_length']=maximum
    cfg['smoke'].update(max_steps=8,split_step=4,save_steps=4,eval_steps=4)
    cfg['overfit']={'samples':4,'max_steps':80,'eval_every_steps':10,'minimum_task_loss_reduction':0.5,'minimum_task_token_accuracy':0.95,'minimum_valid_generation_per_task':1,
        'selection':'first Train case with a nonempty public release and first distinct DENY case; paired tasks'}
    cfg['generation']={'eos_token_id':[248044,248046],'pad_token_id':248046,'max_new_tokens_by_task':{'local_annotation':6144,'gateway_release':5120}}
    cfg['checkpoint_selection']['note']='Future full training requires a separate instruction; this preparation implements smoke only. No Benchmark selection.'
    return cfg


def source_integrity():
    files=[ROOT/f'Data/{s}.jsonl' for s in ('train','validation')]
    files += [ROOT/f'Data/sft/{s}/{t}.jsonl' for s in ('train','validation') for t in TASKS]
    files += list((ROOT/'Data/schemas').glob('*.json'))
    files += [OLD_CONFIG,OLD_MANIFEST,ROOT/'results/training/checkpoints/full/checkpoint-430/adapter_model.safetensors',
              ROOT/'results/training/checkpoints/full/checkpoint-430/adapter_config.json',ROOT/'results/training/checkpoints/full/checkpoint-430/optimizer.pt',
              BASELINE/'contract-manifest.json',BASELINE/'freeze-manifest.json',BASELINE/'freeze-seal.json',BASELINE/'evaluation/evaluation-manifest.json',
              BASELINE/'architecture-b-lite-baseline-report.md']
    # Full baseline code/config must remain byte-identical; no benchmark records are parsed.
    contract=json.loads((BASELINE/'contract-manifest.json').read_text())
    files += [ROOT/p for p in contract['files_sha256']]
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(set(files))}


def coverage(cases):
    entities=Counter();actions=Counter();groups=Counter();operations=Counter();dimensions=Counter()
    for case in cases:
        gold=local_gold(case)
        for doc in gold['documents']:
            for e in doc['entities']:entities[e['entity_type']]+=1;actions[e['action']]+=1
        for fact in gold['facts']:groups[fact['group']]+=1;operations[fact['group']+'/'+fact['operation']]+=1
        dimensions.update(m['dimension'] for m in gold['measures'])
    return {'entity_types':dict(entities),'actions':dict(actions),'six_groups':dict(groups),'operations':dict(operations),'measure_dimensions':dict(dimensions),
            'public_decisions':dict(Counter(c['expected_model_output']['decision'] for c in cases))}


def derive(processor,split,cases,dest):
    sources={t:list(read_jsonl(ROOT/f'Data/sft/{split}/{t}.jsonl')) for t in TASKS}
    require(all(len(sources[t])==len(cases) for t in TASKS),'source_sft_count_mismatch')
    lengths={k:[] for k in ('sequence','prompt','completion')};per_task={t:{k:[] for k in lengths} for t in TASKS}
    sources_sha={t:sha256(ROOT/f'Data/sft/{split}/{t}.jsonl') for t in TASKS}
    metadata=[]
    with (dest/f'{split}.jsonl').open('w',encoding='utf-8') as tokens,(dest/f'{split}-messages.jsonl').open('w',encoding='utf-8') as messages:
        for i,case in enumerate(cases):
            require(case['split']==split,'case_split_mismatch')
            for task in TASKS:
                source=sources[task][i]['messages']
                require([m['role'] for m in source]==['system','user','assistant'],'source_sft_roles')
                require(strict_loads(source[1]['content'])=={'task':task,'input':case['model_input']},'source_sft_input_mismatch')
                gold=local_gold(case) if task=='local_annotation' else case['expected_model_output']
                require(strict_loads(source[2]['content'])==gold and not schema_error_details(gold,task),'source_assistant_or_schema_mismatch')
                if task=='local_annotation':
                    compact=to_lite(case['model_input'],fixture_prediction(case['model_input'],gold))
                    answer=json.dumps(compact,ensure_ascii=False,separators=(',',':'))
                    require(resolve_raw(case['model_input'],answer)==gold,'lossless_official_roundtrip_failed')
                else:answer=source[2]['content']  # unchanged V6-A gateway assistant text
                row,chat=token_record(processor,case['model_input'],task,answer,case['case_id'])
                row['split']=split
                tokens.write(json.dumps(row,ensure_ascii=False)+'\n')
                messages.write(json.dumps({'case_id':case['case_id'],'task':task,'messages':chat},ensure_ascii=False)+'\n')
                values={'sequence':len(row['input_ids']),'prompt':row['prompt_tokens'],'completion':row['completion_tokens']}
                for name,value in values.items():lengths[name].append(value);per_task[task][name].append(value)
                metadata.append({'case_id':case['case_id'],'task':task,'split':split,**values})
    return {'cases':len(cases),'samples':len(cases)*2,'tasks':{t:len(cases) for t in TASKS},
        'tokens':{k:distribution(v) for k,v in lengths.items()},'total_tokens':sum(lengths['sequence']),
        'per_task':{t:{k:distribution(v) for k,v in d.items()} for t,d in per_task.items()},'source_sft_sha256':sources_sha},metadata


def legacy_lengths(split,expected_keys,manifest):
    path=ROOT/f'results/training/derived/{split}.jsonl'
    require(sha256(path)==manifest['derived_sha256'][split],'historical_A_derived_changed')
    values={k:[] for k in ('sequence','prompt','completion')};keys=[]
    for row in read_jsonl(path):
        validate_record(row);keys.append((row['case_id'],row['task']))
        for name,n in [('sequence',len(row['input_ids'])),('prompt',row['prompt_tokens']),('completion',row['completion_tokens'])]:values[name].append(n)
    require(keys==expected_keys,'historical_A_case_task_order_differs')
    return {k:distribution(v) for k,v in values.items()}


def component_paths():
    paths=[Path(__file__),ROOT/'scripts/b_lite_training.py',ROOT/'scripts/b_lite_training_reports.py',ROOT/'src/privacy_gateway/b_lite_sft.py',ROOT/'src/privacy_gateway/qlora_data.py',
        ROOT/'src/privacy_gateway/qlora_loss.py',ROOT/'scripts/qlora_train.py',ROOT/'scripts/architecture_b_cpu.py',ROOT/'scripts/architecture_b_smoke_analysis.py',
        ROOT/'scripts/download_qwen35.py',ROOT/'scripts/run_b_lite_training_smoke.sh']
    paths+=list((ROOT/'src/privacy_gateway/architecture_b_lite').glob('*.py'))
    paths+=list((ROOT/'src/privacy_gateway/architecture_b').glob('*.py'))
    return paths


def prepare(out):
    import yaml
    if (out/'dataset-manifest.json').exists():
        verify_preparation(out);print(json.dumps({'status':'already_prepared','path':str(out)}));return
    require(not out.exists(),'preparation_directory_exists_use_new_run_id')
    frozen=frozen_architecture();protected=source_integrity()
    old=json.loads(OLD_MANIFEST.read_text())
    require(old['status']=='completed' and sha256(OLD_CONFIG)==old['training_config_sha256'],'checkpoint_430_config_not_reproducible')
    cfg_base=json.loads((ROOT/'configs/local-qwen35-v6.json').read_text());model=verify(ROOT/cfg_base['model_path'],cfg_base)
    require(model['file_sha256']==old['model_file_sha256'] if 'model_file_sha256' in old else sha256(ROOT/cfg_base['model_path']/'local-model-manifest.json')==old['model_manifest_sha256'],'base_model_changed')
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(ROOT/cfg_base['model_path'],local_files_only=True,trust_remote_code=False)
    cases={s:list(read_jsonl(ROOT/f'Data/{s}.jsonl')) for s in ('train','validation')}
    require([len(cases[s]) for s in ('train','validation')]==[1717,317],'source_split_count_changed')
    ids={s:{c['case_id'] for c in cs} for s,cs in cases.items()}
    lineage={s:{x for c in cs for x in c['lineage_ids']} for s,cs in cases.items()}
    texts={s:{text_digest(d['source_text']) for c in cs for d in c['model_input']['documents']} for s,cs in cases.items()}
    for sets in (ids,lineage,texts):require(not sets['train']&sets['validation'],'Train_Validation_overlap')
    require(all(len(ids[s])==len(cs) for s,cs in cases.items()),'duplicate_case_id')
    out.mkdir(parents=True);dest=out/'derived';dest.mkdir()
    reports={};meta={};comparison={}
    for split in ('train','validation'):
        reports[split],meta[split]=derive(processor,split,cases[split],dest)
        comparison[split]=legacy_lengths(split,[(c['case_id'],t) for c in cases[split] for t in TASKS],old)
    maximum=max(r['tokens']['sequence']['max'] for r in reports.values())
    require(maximum<=json.loads((ROOT/cfg_base['model_path']/'config.json').read_text())['text_config']['max_position_embeddings'],'SFT_sequence_exceeds_model_context')
    cfg=training_config(maximum)
    config_text=yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True)
    if CONFIG.exists():require(CONFIG.read_text()==config_text,'existing_training_config_differs_use_reviewed_new_version')
    else:CONFIG.write_text(config_text)
    (out/'b-lite-training-config.yaml').write_text(config_text)
    write_json(out/'sample-metadata.json',meta)
    write_json(out/'training-data-audit.json',{'version':'b-lite-training-data-audit-v1','status':'DATA_AUDIT_PASSED','splits':reports,'architecture_A_comparison':comparison,
        'coverage':{s:coverage(cs) for s,cs in cases.items()},'isolation':{k:True for k in ('case_ids','lineage_ids','exact_source_texts')},
        'no_truncation':True,'discarded_samples':0,'benchmark_examples_or_scores_used':False,
        'loss_mask':'system/user/non-thinking generation prefix=-100; exact assistant JSON and one chat-end 248046 supervised; only template newline removed',
        'generation_EOS':[248044,248046],'training_terminal_token':248046,'training_pad_token':processor.tokenizer.pad_token_id,
        'model_manifest_sha256':sha256(ROOT/cfg_base['model_path']/'local-model-manifest.json'),
        'template_digest':digest(processor.tokenizer.chat_template),'frozen_architecture_digest':sha256(BASELINE/'contract-manifest.json')})
    expected_cfg=yaml.safe_load(OLD_CONFIG.read_text())
    diff={}
    def walk(a,b,path=''):
        for k in set(a)|set(b):
            p=path+'/'+k
            if isinstance(a.get(k),dict) and isinstance(b.get(k),dict):walk(a[k],b[k],p)
            elif a.get(k)!=b.get(k):diff[p]={'checkpoint_430':a.get(k),'b_lite':b.get(k)}
    walk(expected_cfg,cfg);write_json(out/'checkpoint-430-config-comparison.json',{'source_config_matches_training_manifest':True,'old_manifest_sha256':sha256(OLD_MANIFEST),'differences':diff,'old_compute_dtype':old['compute_dtype'],'old_targets':old['targets'],'old_trainable_parameters':old['trainable_parameters']})
    require(protected==source_integrity(),'source_or_protected_artifact_changed_during_derivation')
    files={str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file()}
    manifest={'version':'b-lite-sft-v1','samples':{'train':3434,'validation':634},'files_sha256':files,'config_sha256':sha256(CONFIG),
        'source_sha256':protected,'component_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in component_paths()},
        'model_file_sha256':model['file_sha256'],'max_sequence_length':maximum,'benchmark_examples_used':False}
    write_json(out/'dataset-manifest.json',manifest)
    print(json.dumps({'status':'DATA_AUDIT_PASSED','train':3434,'validation':634,'max_sequence':maximum,'path':str(out)}))


def verify_preparation(out):
    frozen_architecture()
    manifest=strict_loads((out/'dataset-manifest.json').read_text())
    require(sha256(CONFIG)==manifest['config_sha256'],'training_config_changed')
    for name,h in manifest['files_sha256'].items():require(sha256(out/name)==h,'derived_or_audit_changed:'+name)
    for name,h in manifest['source_sha256'].items():require(sha256(ROOT/name)==h,'protected_source_changed:'+name)
    for name,h in manifest['component_sha256'].items():require(sha256(ROOT/name)==h,'training_component_changed:'+name)
    return manifest


if __name__=='__main__':prepare(DEFAULT)
