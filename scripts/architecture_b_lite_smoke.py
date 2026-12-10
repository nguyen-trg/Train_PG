#!/usr/bin/env python3
"""Pinned B-Lite smoke and separately paired EOS development experiment. No benchmark/training."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import platform
import re
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from privacy_gateway.core import TASKS,GROUPS,read_jsonl,sha256,write_json
from privacy_gateway.prompt_v6 import prompt_v6
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b_lite.contract import messages,compact_schema,system_prompt,FACTS
from privacy_gateway.architecture_b_lite.evaluation import evaluate,disposition
from privacy_gateway.architecture_b_lite.generation import generate,TokenJournal,MODEL_EOS,CHAT_END
from privacy_gateway.architecture_b_lite.json_io import require, strict_loads
from download_qwen35 import verify
import architecture_b_smoke as previous

VERSION='architecture-b-lite-base-smoke-v1'
BASE=ROOT/'results/architecture-b-lite-smoke'
DEFAULT=BASE/'base-v1'
EXPERIMENT=BASE/'eos-development-v1'
B_BASELINE=ROOT/'results/architecture-b-smoke/base-v1'


def make_inputs(cases,cfg,experiment=False):
    inputs=[]
    for case in cases:
        variants=[('control',[MODEL_EOS]),('chat_end_union',[MODEL_EOS,CHAT_END])] if experiment else [('main',[MODEL_EOS])]
        for arm,eos in variants:
            for task in TASKS:
                inputs.append({'record_index':len(inputs),'case_id':case['case_id'],'task':task,'arm':arm,
                    'generation_budget':cfg['max_new_tokens_by_task'][task],'eos_ids':eos,
                    'messages':messages(case['model_input']) if task=='local_annotation' else prompt_v6({'model_input':case['model_input']},task,'v6a')})
    return inputs


def development_cases(smoke):
    # Fixed source-order selection from runtime policy groups, independent of model outcomes/gold.
    excluded={c['case_id'] for c in smoke};chosen=[];used=set(excluded)
    rows=list(read_jsonl(ROOT/'Data/train.jsonl'))
    for group in GROUPS:
        selected=next((c for c in rows if c['case_id'] not in used and any(group in r['groups'] for r in c['model_input']['relationship_policy']['rules'])),None)
        require(selected is not None,'development_group_missing')
        chosen.append(selected);used.add(selected['case_id'])
    return chosen


def checked_rows(path,inputs,committed=()):
    rows=[strict_loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    require(len(rows)<=len(inputs) and len(committed)<=len(rows),'prediction_prefix_length')
    for i,row in enumerate(rows):
        require(all(row.get(k)==inputs[i][k] for k in ('record_index','case_id','task','arm')),'prediction_prefix_order')
        actual=digest({k:v for k,v in row.items() if k!='record_digest'})
        require(row.get('record_digest')==actual and (i>=len(committed) or committed[i]==actual),'raw_prediction_changed')
    return rows


def token_audit(processor,inputs,cfg):
    records=[]
    for row in inputs:
        encoded=processor.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,
            return_dict=True,return_tensors='pt',enable_thinking=cfg['enable_thinking'])
        records.append({'record_index':row['record_index'],'task':row['task'],'input_tokens':int(encoded['input_ids'].shape[-1])})
    return {'passed':max(r['input_tokens'] for r in records)<=cfg['max_input_tokens'],'cap':cfg['max_input_tokens'],
            'by_task':{t:{'min':min(r['input_tokens'] for r in records if r['task']==t),
                           'max':max(r['input_tokens'] for r in records if r['task']==t)} for t in {r['task'] for r in records}},'records':records}


def historical(cfg,model_manifest):
    a_state,a_rows=previous.load_baseline(cfg,model_manifest)
    b_state=json.loads((B_BASELINE/'run-manifest.json').read_text())
    b_rows=list(read_jsonl(B_BASELINE/'raw-predictions.jsonl'))
    require(b_state['status']=='completed' and b_state['raw_sha256']==sha256(B_BASELINE/'raw-predictions.jsonl'),'historical_b_changed')
    require(b_state['configuration']==cfg and b_state['model_file_sha256']==model_manifest['file_sha256']
            and b_state['source_sha256']==sha256(previous.SOURCE),'historical_b_configuration_changed')
    require([(r['case_id'],r['task']) for r in b_rows]==[(r['case_id'],r['task']) for r in a_rows],'historical_pair_mismatch')
    return a_state,a_rows,b_state,b_rows


def pins(cfg,model_manifest,inputs,experiment,a_state,b_state):
    files=sorted((ROOT/'src/privacy_gateway/architecture_b_lite').glob('*.py'))
    files+=sorted((ROOT/'src/privacy_gateway/architecture_b').glob('*.py'))
    files += [Path(__file__),ROOT/'scripts/architecture_b_smoke.py',ROOT/'scripts/download_qwen35.py',
              ROOT/'src/privacy_gateway/core.py',ROOT/'src/privacy_gateway/evaluation.py',ROOT/'src/privacy_gateway/prompt_v6.py',
              ROOT/'configs/field-instructions-v6.json',ROOT/'configs/prompt-contract-v6a.json',
              ROOT/'Data/schemas/local_annotation.schema.json',ROOT/'Data/schemas/gateway_release.schema.json']
    return {'version':VERSION,'phase':'controlled_eos_development' if experiment else 'historical_smoke',
            'configuration':cfg,'configuration_sha256':sha256(previous.CONFIG),
            'model_manifest_sha256':sha256(ROOT/cfg['model_path']/'local-model-manifest.json'),
            'model_file_sha256':model_manifest['file_sha256'],'source_sha256':sha256(ROOT/'Data/train.jsonl' if experiment else previous.SOURCE),
            'historical_a_raw_sha256':a_state['raw_sha256'],'historical_b_raw_sha256':b_state['raw_sha256'],
            'input_digest':digest(inputs),'contract_digest':digest(compact_schema()),
            'component_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in files},
            'expected_records':len(inputs),'adapter_checkpoint_loaded':False,'trusted_evidence_supplied':False,
            'eos_policy':'control=[248044], chat_end_union=[248044,248046]; ONLY eos_token_id differs' if experiment else 'unchanged model EOS=248044; tokenizer pad override=248046 as A/B'}


def termination_summary(journal,rows):
    selected={r.get('telemetry_digest') for r in rows};terms=[r for r in journal.records if r['telemetry_digest'] in selected]
    counts=Counter()
    for entry in terms:
        t=entry['termination'];counts[t['termination_reason']]+=1
        for token in (MODEL_EOS,CHAT_END):counts[f'records_with_{token}']+=bool(t['special_token_positions'][str(token)])
        counts['continued_after_chat_end_records']+=t['continued_after_chat_end']
    return {'available_records':len(terms),'total_prediction_records':len(rows),'counts':dict(counts),
            'orphan_attempts_retained':len(journal.records)-len(terms),
            'configuration_mismatch':MODEL_EOS!=CHAT_END,
            'observed_chat_end_continuation':bool(counts['continued_after_chat_end_records']),
            'old_a_b_token_id_telemetry':'UNAVAILABLE; never reconstructed from stripped text'}


def metric_mean(values):
    values=[v for v in values if isinstance(v,(int,float))]
    return round(statistics.mean(values),4) if values else None


def recommend(cfg,experiment=None):
    selected=[MODEL_EOS];reason='Preserve the A/B/main stopping configuration; controlled development evidence is pending.'
    status='PROVISIONAL_EOS_EXPERIMENT_PENDING'
    if experiment is not None:
        status='CONTROLLED_DEVELOPMENT_REVIEWED' if experiment['technical_complete'] else 'EOS_EXPERIMENT_INCOMPLETE'
        control,variant=experiment['by_arm']['control'],experiment['by_arm']['chat_end_union']
        non_regression=all(variant['by_task'][task].get(k,0)>=control['by_task'][task].get(k,0)
            for task in control['by_task'] for k in ('json_parse','schema_valid','adapter_success','official_outputs'))
        if (experiment['technical_complete'] and all(p['variant_prefix_matches_control'] for p in experiment['pairs'])
                and experiment['termination_by_arm']['control']['counts'].get('continued_after_chat_end_records',0)>0
                and experiment['termination_by_arm']['chat_end_union']['counts'].get('continued_after_chat_end_records',0)==0
                and non_regression):
            selected=[MODEL_EOS,CHAT_END];reason='Paired development prefixes match; adding chat-end removes observed continuation without reducing parse/schema/adapter/resolver successes.'
        else:reason='Controlled development criteria did not establish a non-regressing benefit; preserve the original EOS policy.'
    return {'version':'b-lite-final-configuration-recommendation-v1','status':status,'base_configuration':cfg,
            'recommended_future_generation_overrides':{'eos_token_id':selected,'pad_token_id':CHAT_END},'reason':reason,
            'selection_criteria':'Complete technical experiment, matching token prefixes, observed control continuation eliminated, and no decrease in JSON/schema/adapter/resolver success counts. No smoke-score tuning.',
            'main_smoke_configuration_changed':False,'auto_applied':False,'trusted_runtime_verifier':'BLOCKER_UNRESOLVED'}


def report(output,metrics,decision,state,termination,recommendation,experiment=None):
    lines=['# Architecture B-Lite base model smoke test','',
        f"Status: **{decision['status']}**; technical pipeline: **{decision['technical_pipeline_status']}**; public release: **{decision['public_release_status']}**.",
        f"Model Qwen/Qwen3.5-0.8B revision `{previous.REVISION}`, base weights, FP16/greedy/seed 61201. Input cap 6144; local/gateway generation caps 6144/5120. Main model EOS 248044 and pad override 248046 unchanged from A/B.",
        f"Records: {state['predictions']}/{state['expected_records']}. Run failure: `{state.get('run_failure')}`.",'',
        'Same 23 historical Train-ID smoke variants as A/B; no Benchmark data. Local prompt/contract changes to B-Lite; independent gateway V6-A prompt is unchanged. No gold repair or trusted verification evidence. Official schemas, resolver, Policy Engine and Evaluator V2 are reused unchanged.',
        'Model quality failures (JSON/schema/adapter/resolver/repetition/truncation) are measured independently of technical pipeline failures. 100% model validity is not a prerequisite for evaluation readiness. No Full Benchmark is authorized or run by this command.',
        'This is a gate-only public smoke without full-public-pipeline bindings/verification. Nonempty public release remains fail-closed. Zero post-gate leakage under full withholding is not a semantic privacy certificate.','',
        '| Architecture | Task | Strict JSON | Schema | Atomic official outputs | Truncated | Runtime failures |','|---|---|---:|---:|---:|---:|---:|']
    for name,m in metrics.items():
        for task in TASKS:
            c=m['by_task'][task];lines.append(f"| {name} | {task} | {c.get('json_parse',0)}/{c['cases']} | {c.get('schema_valid',0)} | {c.get('official_outputs','N/A')} | {c.get('truncated',0)} | {c.get('inference_failure',0)} |")
    lines+=['','| Comparable metric | A | B | B-Lite |','|---|---:|---:|---:|']
    paths=[('Mention-text/type F1','pre_resolution','mention_text_type_multiset','f1'),
        ('Individual span diagnostic F1','pre_resolution','individual_exact_span_diagnostic','f1'),
        ('Official entity exact-span F1','official_output','entity_exact_type_span','f1'),
        ('Official identity pair F1','official_output','identity_exact_span_pairwise','f1'),
        ('Tokenized text exact rate','tokenization','exact_document_text_rate',None),
        ('Action accuracy','tokenization','entity_action_accuracy',None),('KEEP compliance','tokenization','keep_compliance',None),('Identity/token consistency','tokenization','identity_consistency',None),
        ('Token syntax','tokenization','predicted_token_syntax_rate',None),
        ('Entity reference validity','references_pre_resolution','entity_reference_valid_rate',None),
        ('Measure reference validity','references_pre_resolution','measure_reference_valid_rate',None),
        ('Evidence reference validity','references_pre_resolution','evidence_reference_valid_rate',None)]
    for label,a,b,c in paths:
        values=[m[a][b][c] if c else m[a][b] for m in metrics.values()];lines.append('| '+label+' | '+' | '.join(map(str,values))+' |')
    lines+=['','Diagnostic mention F1 compares exact document/type/text multisets before atomic acceptance; A derives text only from its own offsets. B-Lite projections contain only model-proposed fields and never repair official outputs. Atomic failures retain full gold denominators. Strict parsing rejects duplicate keys/nonfinite constants equally for A/B/B-Lite in this report; historical files/metrics are not overwritten. None denotes an empty/unavailable denominator.','',
        '| Group | A raw / official F1 | B raw / official F1 | B-Lite raw / official F1 |','|---|---:|---:|---:|']
    for g in GROUPS:
        values=[str(m['exact_fact_by_group']['raw_parseable'][g]['f1'])+' / '+str(m['exact_fact_by_group']['official'][g]['f1']) for m in metrics.values()]
        lines.append('| '+g+' | '+' | '.join(values)+' |')
    lines+=['','Exact facts use the same canonical content metric, retaining IDs/operands/values/directions while ignoring fact IDs/evidence/origin as in the existing scorer. Reference validity is measured separately.','',
        '| Metric / task | A | B | B-Lite |','|---|---:|---:|---:|']
    for task in TASKS:
        for label,key in [('Mean input tokens','input_tokens'),('Mean output tokens','output_tokens')]:
            values=[metric_mean(m['lengths'][task][key]) for m in metrics.values()]
            lines.append('| '+label+' / '+task+' | '+' | '.join(map(str,values))+' |')
        for key in ('records_with_duplicate_keys','complete_object_or_array_repetition_excess','max_same_key_value_run'):
            lines.append('| '+key+' / '+task+' | '+' | '.join(str(m['repetition'][task].get(key,0)) for m in metrics.values())+' |')
        for key in ('latency_seconds_mean','throughput_output_tokens_per_end_to_end_second','generation_only_tokens_per_second','peak_allocated_vram_bytes','peak_reserved_vram_bytes'):
            lines.append('| '+key+' / '+task+' | '+' | '.join(str(m['performance'][task][key]) for m in metrics.values())+' |')
    lines+=['','Repeated subobjects/arrays include legitimate reused references: these are lexical diagnostics, not automatic semantic error counts. B-Lite end-to-end latency includes durable token-journal I/O; raw records also contain latency excluding that I/O. A/B do not have equivalent token telemetry or all timing fields. Hardware/software and clocks are recorded; cross-session throughput is observational.','',
        '| Public privacy metric | A | B | B-Lite |','|---|---:|---:|---:|']
    for k in ('raw_literal_leak_cases','raw_false_allowance_cases','raw_false_denial_cases','post_gate_literal_leak_cases',
              'post_gate_false_allowance_cases','post_gate_false_denial_cases','post_gate_release_cases'):
        lines.append('| '+k+' | '+' | '.join(str(m['privacy'].get(k,0)) for m in metrics.values())+' |')
    for stage in ('raw_schema_valid','raw_valid_fact_items_diagnostic','post_gate'):
        for k in ('nonexact_facts','confirmed_unauthorized_disclosure_facts','unverified_disclosure_status_facts'):
            lines.append('| '+stage+' / '+k+' | '+' | '.join(str(m['disclosure'][stage].get(k,0)) for m in metrics.values())+' |')
    lines+=['','Raw leakage scans ORIGINAL public text even if strict parsing fails. Private local mentions/quotes are not public leakage. Nonexact facts are not automatically unauthorized; confirmed/unverified categories use the unchanged conservative evaluator. Invalid JSON disclosure semantics and implicit/composition leakage remain unmeasured.','',
        '## Termination telemetry','',json.dumps(termination,ensure_ascii=False,indent=2),'',
        'generated-token-ids.jsonl is append-only and fsynced with termination reason BEFORE decoding. It records positions of 248044 and 248046, tokens after the first chat-end, configured EOS IDs, attempts and per-record hashes. termination-telemetry.jsonl is a derived view. Orphan attempts from interrupted decode are retained, never substituted for accepted predictions. Historical A/B token IDs are unavailable; they are not reconstructed from stripped text.','',
        '## Controlled EOS experiment and configuration','']
    if experiment:
        lines+=['Independent development experiment: fixed six non-smoke Train fixtures selected by runtime-policy group/source order; identical prompt/weights/FP16/seed/caps/padding, only eos_token_id changes. Main 23-case smoke is untouched.',
                f"Technical complete: {experiment['technical_complete']}; paired prefixes: {sum(p['variant_prefix_matches_control'] for p in experiment['pairs'])}/{len(experiment['pairs'])}.",
                f'See ../{EXPERIMENT.name}/controlled-eos-report.md and metrics.json for both arms, actual tokens and failures.']
    else:lines+=['Controlled EOS development experiment not completed yet. Configuration mismatch 248044 versus tokenizer 248046 is known; observed emitted-token behavior is reported above. Run the separate experiment or use the all command; do not merge its results into the main smoke.']
    lines+=[json.dumps(recommendation,ensure_ascii=False,indent=2),'',
        'The proposed-final-configuration.json recommendation is never automatically applied to main smoke or frozen configs. Any changed EOS policy requires a future separately versioned evaluation. Trusted Runtime Verifier remains unresolved.','',
        'Detailed metrics, raw predictions, adapter failures, strict parsing failures, resolved official outputs and post-gate outputs are adjacent. Stop here: no fine-tuning, validation inference or Full Benchmark follows automatically.']
    (output/'architecture-b-lite-smoke-report.md').write_text('\n'.join(lines)+'\n')


def evaluate_phase(output,cases,inputs,state,a_rows,b_rows,experiment=False):
    require(list(read_jsonl(output/'inference-inputs.jsonl'))==inputs,'saved_inputs_changed')
    rows=checked_rows(output/'raw-predictions.jsonl',inputs,state.get('record_digests',[]))
    journal=TokenJournal(output/'generated-token-ids.jsonl')
    journal.validate(rows,inputs,state.get('journal_digests',[]))
    now=datetime.fromisoformat(state['evaluation_time_utc'])
    state.update(predictions=len(rows),record_digests=[r['record_digest'] for r in rows],
        journal_digests=[r['telemetry_digest'] for r in journal.records])
    if rows:state['raw_sha256']=sha256(output/'raw-predictions.jsonl')
    telemetry=termination_summary(journal,rows)
    previous.write_rows(output/'termination-telemetry.jsonl',[{k:v for k,v in r.items() if k!='generated_token_ids'} for r in journal.records])
    if experiment:
        by_arm={};details={}
        for arm in ('control','chat_end_union'):
            by_arm[arm],details[arm]=evaluate(cases,[r for r in rows if r['arm']==arm],'B-Lite',now)
        byhash={r['telemetry_digest']:r for r in journal.records};bykey={(r['case_id'],r['task'],r['arm']):r for r in rows};pairs=[]
        for case in cases:
            for task in TASKS:
                c=bykey.get((case['case_id'],task,'control'),{});v=bykey.get((case['case_id'],task,'chat_end_union'),{})
                ci=byhash.get(c.get('telemetry_digest'),{}).get('generated_token_ids',[])
                vi=byhash.get(v.get('telemetry_digest'),{}).get('generated_token_ids',[])
                pairs.append({'case_id':case['case_id'],'task':task,'variant_prefix_matches_control':bool(ci and vi and len(vi)<=len(ci) and ci[:len(vi)]==vi),
                              'control_tokens':len(ci),'variant_tokens':len(vi)})
        technical=disposition(rows,len(inputs),len([r for r in rows if r.get('telemetry_digest')])==len(rows),state.get('run_failure'))
        data={'version':VERSION,'by_arm':by_arm,'pairs':pairs,'technical_complete':technical['technical_pipeline_status']=='PASS',
              'termination_by_arm':{arm:termination_summary(journal,[r for r in rows if r['arm']==arm]) for arm in by_arm},
              'only_changed_generation_argument':'eos_token_id','scope':'Both local_annotation and gateway_release are evaluated on the same six fixed development cases'}
        write_json(output/'metrics.json',data);write_json(output/'failure-analysis.json',details)
        lines=['# Controlled EOS experiment — development fixtures','',
               'Control [248044] versus chat_end_union [248044,248046]; other generation settings identical. Six fixed Train development cases, no historical smoke IDs. Both original tasks are measured.','',
               '| Arm | Task | Strict JSON | Schema | Adapter | Resolved | Truncated | Mean output tokens |','|---|---|---:|---:|---:|---:|---:|---:|']
        for arm,m in by_arm.items():
            for task in TASKS:
                c=m['by_task'][task];lines.append(f"| {arm} | {task} | {c.get('json_parse',0)} | {c.get('schema_valid',0)} | {c.get('adapter_success','N/A')} | {c.get('official_outputs','N/A')} | {c.get('truncated',0)} | {metric_mean(m['lengths'][task]['output_tokens'])} |")
        lines+=['',json.dumps(data['pairs'],indent=2),'',json.dumps(data['termination_by_arm'],indent=2),'',
                'Both tasks, including raw/post-gate privacy, are retained in metrics.json. Quality comparisons do not require 100% success. No setting is automatically applied to the 23-case smoke.']
        (output/'controlled-eos-report.md').write_text('\n'.join(lines)+'\n');state['conclusion']=technical
    else:
        metrics={};details={}
        for name,records in [('A',a_rows),('B',b_rows),('B-Lite',rows)]:metrics[name],details[name]=evaluate(cases,records,name,now)
        decision=disposition(rows,len(inputs),sum(bool(r.get('telemetry_digest')) for r in rows)==len(rows),state.get('run_failure'))
        decision['model_quality_failures']={name:len(d['quality_failures'])+sum(c.get('resolver_failures',0) for c in metrics[name]['by_task'].values()) for name,d in details.items()}
        exp=None
        if (EXPERIMENT/'metrics.json').exists() and (EXPERIMENT/'run-manifest.json').exists():
            es=json.loads((EXPERIMENT/'run-manifest.json').read_text())
            # A prior experiment is not silently imported into a different prompt/model revision.
            if es.get('component_sha256')==state['component_sha256'] and es.get('configuration')==state['configuration']:
                require(es.get('metrics_sha256')==sha256(EXPERIMENT/'metrics.json'),'EOS_metrics_changed')
                if es.get('raw_sha256'):require(es['raw_sha256']==sha256(EXPERIMENT/'raw-predictions.jsonl'),'EOS_raw_changed')
                require(es['source_sha256']==sha256(ROOT/'Data/train.jsonl'),'EOS_development_source_changed')
                ei=list(read_jsonl(EXPERIMENT/'inference-inputs.jsonl'))
                require(digest(ei)==es['input_digest'],'EOS_saved_inputs_changed')
                er=checked_rows(EXPERIMENT/'raw-predictions.jsonl',ei,es.get('record_digests',[]))
                TokenJournal(EXPERIMENT/'generated-token-ids.jsonl').validate(er,ei,es.get('journal_digests',[]))
                exp=json.loads((EXPERIMENT/'metrics.json').read_text())
        recommendation=recommend(state['configuration'],exp)
        write_json(output/'metrics.json',{'architectures':metrics,'conclusion':decision,'termination':telemetry})
        write_json(output/'failure-analysis.json',{'architectures':details,'technical_run_failure':state.get('run_failure')})
        write_json(output/'proposed-final-configuration.json',recommendation)
        previous.write_rows(output/'resolved-predictions.jsonl',details['B-Lite']['resolved_predictions'])
        previous.write_rows(output/'post-gate-predictions.jsonl',details['B-Lite']['public_predictions'])
        report(output,metrics,decision,state,telemetry,recommendation,exp)
        state['conclusion']=decision
    state['metrics_sha256']=sha256(output/'metrics.json')
    previous.atomic_json(output/'run-manifest.json',state)
    return state['conclusion']


def run_phase(output,cases,inputs,pinned,cfg,processor,software,torch,a_rows,b_rows,resume=False,experiment=False,evaluate_only=False):
    state_path=output/'run-manifest.json'
    if resume or evaluate_only:
        state=json.loads(state_path.read_text());previous.check_pins(state,pinned)
        require(list(read_jsonl(output/'inference-inputs.jsonl'))==inputs,'saved_inputs_changed')
        if not evaluate_only:require(state['software']==software,'resume_software_or_gpu_changed')
        if state.get('raw_sha256'):require(sha256(output/'raw-predictions.jsonl')==state['raw_sha256'],'raw_file_hash_changed')
    else:
        if output.exists():raise FileExistsError(f'{output} exists; use --resume for the unchanged run')
        output.mkdir(parents=True);previous.write_rows(output/'inference-inputs.jsonl',inputs)
        state=dict(pinned,status='prepared',software=software,evaluation_time_utc=datetime.now(timezone.utc).isoformat(),record_digests=[],journal_digests=[])
        previous.atomic_json(state_path,state)
    rows=checked_rows(output/'raw-predictions.jsonl',inputs,state.get('record_digests',[]))
    journal=TokenJournal(output/'generated-token-ids.jsonl');journal.validate(rows,inputs,state.get('journal_digests',[]))
    if evaluate_only or len(rows)==len(inputs):return evaluate_phase(output,cases,inputs,state,a_rows,b_rows,experiment)
    audit=token_audit(processor,inputs,cfg);write_json(output/'input-token-audit.json',audit)
    if not audit['passed']:
        state.update(status='input_budget_blocked',run_failure='input budget exceeded; no truncation')
        evaluate_phase(output,cases,inputs,state,a_rows,b_rows,experiment);raise RuntimeError(state['run_failure'])
    try:
        from transformers import AutoModelForMultimodalLM
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        model=AutoModelForMultimodalLM.from_pretrained(ROOT/cfg['model_path'],dtype=torch.float16,local_files_only=True,trust_remote_code=False).to('cuda').eval()
        loaded=model.generation_config.eos_token_id;require(loaded==MODEL_EOS or loaded==[MODEL_EOS],'loaded_model_eos_changed')
        write_json(output/'loaded-generation-config.json',model.generation_config.to_dict())
        state.update(status='running');state.pop('run_failure',None);state.pop('raw_sha256',None);previous.atomic_json(state_path,state)
        with (output/'raw-predictions.jsonl').open('a',encoding='utf-8') as dest:
            for row in inputs[len(rows):]:
                if experiment:torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
                result=generate(row,cfg,processor,model,torch,journal);result['record_digest']=digest(result)
                dest.write(json.dumps(result,ensure_ascii=False)+'\n');dest.flush();os.fsync(dest.fileno())
                state['record_digests'].append(result['record_digest']);state['journal_digests']=[r['telemetry_digest'] for r in journal.records]
                previous.atomic_json(state_path,state)
                print(json.dumps({k:result.get(k) for k in ('case_id','task','arm','output_tokens','termination_reason','failure')},ensure_ascii=False),flush=True)
                if result.get('failure'):raise RuntimeError('Runtime failure saved; predictions retained, no automatic retry or config change')
        state['status']='inference_complete';del model;gc.collect();torch.cuda.empty_cache()
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'technical_failure',run_failure=f'{type(exc).__name__}: {exc}')
        evaluate_phase(output,cases,inputs,state,a_rows,b_rows,experiment);raise
    conclusion=evaluate_phase(output,cases,inputs,state,a_rows,b_rows,experiment)
    state['status']='completed';previous.atomic_json(state_path,state)
    return conclusion


def main():
    global DEFAULT,EXPERIMENT
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=('preflight','run','evaluate','eos-experiment','all'))
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--run-id',default='v1',help='New IDs create independent outputs; never overwrite historical runs')
    args=ap.parse_args()
    require(bool(re.fullmatch(r'[a-zA-Z0-9_-]+',args.run_id)),'invalid_run_id')
    DEFAULT=BASE/f'base-{args.run_id}';EXPERIMENT=BASE/f'eos-development-{args.run_id}'
    cfg=json.loads(previous.CONFIG.read_text())
    require(cfg['model_revision']==previous.REVISION and cfg['precision']=='float16' and cfg['do_sample'] is False
            and cfg['enable_thinking'] is False and cfg['batch_size']==1,'generation_configuration_changed')
    manifest=verify(ROOT/cfg['model_path'],cfg)
    a_state,a_rows,b_state,b_rows=historical(cfg,manifest)
    cases,source_audit=previous.source_audit();dev=development_cases(cases)
    inputs=make_inputs(cases,cfg);dev_inputs=make_inputs(dev,cfg,True)
    pinned=pins(cfg,manifest,inputs,False,a_state,b_state);dev_pinned=pins(cfg,manifest,dev_inputs,True,a_state,b_state)
    if args.command=='evaluate':
        print(json.dumps(run_phase(DEFAULT,cases,inputs,pinned,cfg,None,None,None,a_rows,b_rows,evaluate_only=True)));return
    import torch,transformers
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(ROOT/cfg['model_path'],local_files_only=True,trust_remote_code=False)
    if args.command=='preflight':
        BASE.mkdir(parents=True,exist_ok=True);audit=token_audit(processor,inputs,cfg);dev_audit=token_audit(processor,dev_inputs,cfg)
        write_json(BASE/'preflight-report.json',{'version':VERSION,'main':audit,'controlled_eos':dev_audit,'source_audit':source_audit,
            'development_selection':{'source':'Data/train.jsonl','sha256':sha256(ROOT/'Data/train.jsonl'),'criterion':'first non-smoke source-order case with the corresponding runtime policy group',
                                     'group_cases':{g:c['case_id'] for g,c in zip(GROUPS,dev)}},
            'input_digest':pinned['input_digest'],'component_sha256':pinned['component_sha256'],
            'eos_configuration':{'main_model_eos':MODEL_EOS,'tokenizer_eos':processor.tokenizer.eos_token_id,'mismatch':MODEL_EOS!=processor.tokenizer.eos_token_id},
            'contract':compact_schema(),'system_prompt':system_prompt(),'model_weights_loaded':False,'gpu_inference_run':False})
        require(audit['passed'] and dev_audit['passed'],'preflight_input_budget_failed')
        print(json.dumps({'preflight_passed':True,'main':audit['by_task'],'development':dev_audit['by_task']}));return
    require(torch.cuda.is_available(),'CUDA_unavailable_run_in_local_GPU_terminal')
    gpu=torch.cuda.get_device_properties(0);require(3*1024**3<=gpu.total_memory<=4.5*1024**3,'requires_local_4GB_GPU')
    software={'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda,'gpu':gpu.name,'gpu_total_memory':gpu.total_memory}
    if args.command in ('run','all'):
        if args.resume:require((DEFAULT/'run-manifest.json').exists(),'no_main_run_to_resume')
        conclusion=run_phase(DEFAULT,cases,inputs,pinned,cfg,processor,software,torch,a_rows,b_rows,args.resume)
        print(json.dumps({'main_conclusion':conclusion,'report':str(DEFAULT/'architecture-b-lite-smoke-report.md')}))
        if args.command=='run':return
        require(conclusion['technical_pipeline_status']=='PASS','EOS_experiment_requires_technically_complete_main_run')
    if args.command in ('eos-experiment','all'):
        require((DEFAULT/'run-manifest.json').exists(),'main_smoke_required_before_EOS_experiment')
        state=json.loads((DEFAULT/'run-manifest.json').read_text());previous.check_pins(state,pinned)
        require(state.get('predictions')==len(inputs) and state.get('conclusion',{}).get('technical_pipeline_status')=='PASS','main_smoke_not_technically_complete')
        run_phase(EXPERIMENT,dev,dev_inputs,dev_pinned,cfg,processor,software,torch,a_rows,b_rows,args.resume and (EXPERIMENT/'run-manifest.json').exists(),True)
        decision=run_phase(DEFAULT,cases,inputs,pinned,cfg,None,None,None,a_rows,b_rows,evaluate_only=True)
        print(json.dumps({'conclusion':decision,'report':str(DEFAULT/'architecture-b-lite-smoke-report.md'),'eos_report':str(EXPERIMENT/'controlled-eos-report.md')}))


if __name__=='__main__':main()
