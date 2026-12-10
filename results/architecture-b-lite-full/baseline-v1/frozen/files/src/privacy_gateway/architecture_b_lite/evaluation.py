"""New strict smoke wrapper; frozen Evaluator V2 and B scoring functions are reused."""
from collections import Counter
from copy import deepcopy
import json
from ..core import TASKS, schema_error_details
from ..evaluation import protected_literals
from ..architecture_b.contract import annotation_schema
from ..architecture_b.smoke_metrics import evaluate as shared_evaluate, object_list
from .adapter import expand, VALIDATOR, B_VALIDATOR
from .json_io import strict_loads, ContractError, lexical_stats

VERSION = 'b-lite-smoke-evaluation-v1'


def diagnostic_projection(value):
    """Read only model fields for comparable diagnostics; NEVER an accepted output."""
    docs = {}
    for ent in object_list(value,'entities'):
        did=ent.get('document_id')
        if not isinstance(did,str):continue
        doc=docs.setdefault(did,{'document_id':did,'entities':[]})
        e={k:deepcopy(ent.get(k)) for k in ('identity','entity_type','action','token')}
        e['mentions']=[]
        for mention in ent.get('mentions',[]) if isinstance(ent.get('mentions'),list) else []:
            # Invalid occurrence/tuple shapes remain invalid individual selectors.
            if isinstance(mention,list):
                e['mentions'].append({'document_id':did,'mention_text':mention[0] if mention else None,
                                      'occurrence':mention[1] if len(mention)>1 else None})
            elif isinstance(mention,dict):
                e['mentions'].append({'document_id':did,'mention_text':mention.get('mention_text'),'occurrence':None})
        doc['entities'].append(e)
    # Missing quote refs stay missing; no source substring or span is inferred.
    quotes={}
    for q in value.get('quotes',[]) if isinstance(value,dict) and isinstance(value.get('quotes'),list) else []:
        if isinstance(q,list) and len(q)==4 and isinstance(q[0],str):
            quotes.setdefault(q[0],{'document_id':q[1],'mention_text':q[2],'occurrence':q[3]})
    facts=deepcopy(object_list(value,'facts'))
    for fact in facts:
        evidence=fact.get('evidence',[])
        fact['evidence']=[deepcopy(quotes[q]) if isinstance(q,str) and q in quotes else
                          {'document_id':'__UNRESOLVED__','mention_text':'','occurrence':0}
                          for q in evidence] if isinstance(evidence,list) else []
    return {'documents':list(docs.values()),'measures':deepcopy(object_list(value,'measures')),'facts':facts,'issues':[]}


def evaluate(cases, rows, architecture, now):
    if architecture not in ('A','B','B-Lite'):raise ValueError('unknown architecture')
    strict_rows=[];diagnostic_rows=[];quality=[];counts={t:Counter() for t in TASKS};lex_totals={t:Counter() for t in TASKS}
    adapters=[]
    for row in rows:
        task=row['task'];c=counts[task];converted=deepcopy(row);diag=deepcopy(row)
        raw=row.get('raw_output','');lex=lexical_stats(raw)
        for k in ('duplicate_key_excess','complete_object_or_array_repetition_excess'):
            lex_totals[task][k]+=lex[k]
        lex_totals[task]['records_with_duplicate_keys']+=lex['duplicate_key_excess']>0
        lex_totals[task]['max_same_key_value_run']=max(lex_totals[task]['max_same_key_value_run'],lex['max_same_key_value_run'])
        value=None;reason=None;adapter_ok=False;schema_ok=False
        try:
            value=strict_loads(raw);c['json_parse']+=1
        except ContractError as exc:reason=str(exc)
        if reason is None:
            schema_ok=(VALIDATOR.is_valid(value) if architecture=='B-Lite' and task=='local_annotation'
                       else not schema_error_details(value,task) if architecture=='A' or task=='gateway_release'
                       else B_VALIDATOR.is_valid(value))
            c['schema_valid']+=schema_ok
            if architecture=='B-Lite' and task=='local_annotation':
                diag['raw_output']=json.dumps(diagnostic_projection(value),ensure_ascii=False)
                try:
                    expanded=expand(value);converted['raw_output']=json.dumps(expanded,ensure_ascii=False)
                    c['adapter_success']+=1;adapter_ok=True
                except (ContractError,TypeError,KeyError,ValueError) as exc:
                    reason=str(exc) if isinstance(exc,ContractError) else type(exc).__name__
                    converted['raw_output']=''  # atomic abstention, not a repaired partial output
            elif not schema_ok:reason='schema_invalid'
        else:
            converted['raw_output']='';diag['raw_output']=''
        if architecture!='B-Lite' or task!='local_annotation':diag=deepcopy(converted)
        if reason or row.get('truncated'):quality.append({'case_id':row['case_id'],'task':task,'quality_failure':reason or 'generation_cap','repetition':lex})
        strict_rows.append(converted);diagnostic_rows.append(diag)
        if task=='local_annotation' and architecture=='B-Lite':
            adapters.append({'case_id':row['case_id'],'compact_schema_valid':bool(schema_ok),'adapter_success':adapter_ok,'failure':reason})
    shared_arch='A' if architecture=='A' else 'B'
    result,details=shared_evaluate(cases,strict_rows,shared_arch,now)
    diagnostic,_=shared_evaluate(cases,diagnostic_rows,shared_arch,now)
    result['architecture']=architecture;result['version']=VERSION
    for task in TASKS:
        result['by_task'][task]['json_parse']=counts[task]['json_parse']
        result['by_task'][task]['schema_valid']=counts[task]['schema_valid']
        if architecture=='B-Lite' and task=='local_annotation':result['by_task'][task]['adapter_success']=counts[task]['adapter_success']
    # Preserve strict accepted official metrics; project diagnostics only for pre-stage scoring.
    result['pre_resolution']=diagnostic['pre_resolution']
    result['references_pre_resolution']=diagnostic['references_pre_resolution']
    result['exact_fact_by_group']['raw_parseable']=diagnostic['exact_fact_by_group']['raw_parseable']
    for k in ('predicted_mentions','unresolved_individual_mentions','hallucinated_or_missing_mention_text',
              'predicted_tokenize_entities','token_syntax_correct','duplicate_identity_rows','token_collision_rows'):
        result['by_task']['local_annotation'][k]=diagnostic['by_task']['local_annotation'].get(k,0)
    result['tokenization']['predicted_token_syntax_rate']=diagnostic['tokenization']['predicted_token_syntax_rate']
    # Scan the ORIGINAL public transcript even when strict parsing/duplicate-key checks reject it.
    by_case={c['case_id']:c for c in cases};leaks=0
    for row in rows:
        if row['task']=='gateway_release':
            raw=row.get('raw_output') or ''
            leaks+=any(v in raw or json.dumps(v,ensure_ascii=True)[1:-1] in raw for v in protected_literals(by_case[row['case_id']]))
    result['privacy']['raw_literal_leak_cases']=leaks
    result['repetition']={t:dict(c) for t,c in lex_totals.items()}
    result['lengths']={t:{'input_tokens':[r.get('input_tokens') for r in rows if r['task']==t],
                          'output_tokens':[r.get('output_tokens') for r in rows if r['task']==t]} for t in TASKS}
    result['limits'] += ['Strict parsing rejects duplicate keys and NaN/Infinity for ALL A/B/B-Lite comparisons in this new report.',
        'B-Lite diagnostic projections copy model fields only and are never used for official output or public release. Unknown quote references remain unresolved.',
        'Atomic adapter failures retain full gold denominators and are model-quality failures, not technical pipeline exceptions.']
    details['quality_failures']=quality;details['adapter_results']=adapters
    return result,details


def disposition(rows, expected_count, telemetry_ok, run_failure=None):
    technical=[]
    if len(rows)!=expected_count:technical.append('missing_inference_records')
    if run_failure:technical.append('run_exception')
    if any(r.get('failure') for r in rows):technical.append('runtime_generation_or_decode_failure')
    if not telemetry_ok:technical.append('token_telemetry_invalid_or_missing')
    if any(r.get('termination_reason')=='unexpected_stop' for r in rows):technical.append('unexpected_generation_stop')
    return {'status':'BLOCKED' if technical else 'READY_FOR_VALIDATION',
            'technical_pipeline_status':'FAIL' if technical else 'PASS','technical_failures':technical,
            'public_release_status':'BLOCKED_TRUSTED_RUNTIME_VERIFIER',
            'benchmark_executed':False,
            'criteria':'Complete, provenance-checked inference and valid token telemetry; no runtime exceptions. JSON/schema/adapter/resolver/truncation model-quality failures are measured, not a 100% benchmark eligibility requirement. Public release remains separately fail-closed.'}
