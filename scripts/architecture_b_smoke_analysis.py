#!/usr/bin/env python3
"""CPU-only read-only smoke audit and OFFLINE B-Lite codec feasibility prototype.

No model is instantiated. The proposal codec is not installed in the runtime.
Gold is read solely to manufacture expected serialization/round-trip test fixtures.
No actual raw prediction is decoded with the proposal codec or repaired.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from privacy_gateway.core import local_gold, read_jsonl, sha256, schema, write_json
from privacy_gateway.architecture_b.contract import annotation_schema
from privacy_gateway.architecture_b.resolver import resolve, resolve_selector
from jsonschema import Draft202012Validator
from architecture_b_cpu import fixture_prediction

A = ROOT / 'results/local-qwen35/v6a-smoke'
B = ROOT / 'results/architecture-b-smoke/base-v1'
OUT = ROOT / 'results/architecture-b-smoke/failure-analysis-v1'


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def to_lite(model_input, candidate):
    """Fixture encoder only; canonicalizes existing selectors, never raw outputs."""
    sources = {d['document_id']: d['source_text'] for d in model_input['documents']}
    def canonical(selector):
        text = sources[selector['document_id']]
        ev = resolve_selector(text, selector)
        mention = selector['mention_text']
        starts, pos = [], text.find(mention)
        while pos >= 0:
            starts.append(pos); pos = text.find(mention, pos + 1)
        return [mention, starts.index(ev['start']) + 1]
    result = {'documents': [d['document_id'] for d in candidate['documents']],
              'entities': [], 'quotes': [], 'measures': deepcopy(candidate['measures']),
              'facts': deepcopy(candidate['facts']), 'issues': deepcopy(candidate['issues'])}
    for doc in candidate['documents']:
        for ent in doc['entities']:
            result['entities'].append({
                'document_id': doc['document_id'], 'identity': ent['identity'],
                'entity_type': ent['entity_type'], 'action': ent['action'], 'token': ent['token'],
                'mentions': [canonical(m) for m in ent['mentions']]})
    quotes = {}
    for fact in result['facts']:
        ids = []
        for ev in fact['evidence']:
            text, occurrence = canonical(ev)
            key = (ev['document_id'], text, occurrence)
            if key not in quotes:
                qid = f'q{len(quotes) + 1}'
                quotes[key] = qid
                result['quotes'].append([qid, *key])
            ids.append(quotes[key])
        fact['evidence'] = ids
    return result


def from_lite(value):
    """Offline proposed adapter: no gold, no inference, no fallback or omission."""
    require(isinstance(value, dict) and set(value) == {'documents','entities','quotes','measures','facts','issues'}, 'root_fields')
    require(all(isinstance(value[k], list) for k in value), 'root_arrays')
    require(all(isinstance(d, str) for d in value['documents']), 'document_id_type')
    require(len(set(value['documents'])) == len(value['documents']), 'duplicate_document')
    docs = {did: {'document_id': did, 'entities': []} for did in value['documents']}
    def selector(did, mention):
        require(isinstance(mention, list) and len(mention) == 2, 'selector_arity')
        text, occurrence = mention
        require(isinstance(text, str) and bool(text) and type(occurrence) is int and occurrence >= 1, 'selector_types')
        require(did in docs, 'unknown_document')
        return {'document_id': did, 'mention_text': text, 'occurrence': occurrence}
    for ent in value['entities']:
        require(isinstance(ent, dict) and set(ent) == {'document_id','identity','entity_type','action','token','mentions'}, 'entity_fields')
        did = ent['document_id']
        require(isinstance(did, str) and did in docs and isinstance(ent['mentions'], list), 'entity_document')
        docs[did]['entities'].append({k: deepcopy(ent[k]) for k in ('identity','entity_type','action','token')})
        docs[did]['entities'][-1]['mentions'] = [selector(did, m) for m in ent['mentions']]
    quotes = {}; quote_values = set()
    for quote in value['quotes']:
        require(isinstance(quote, list) and len(quote) == 4, 'quote_arity')
        qid, did, text, occurrence = quote
        require(isinstance(qid, str) and qid and qid not in quotes, 'quote_id')
        require(isinstance(did, str), 'quote_document_type')
        quotes[qid] = selector(did, [text, occurrence])
        require((did,text,occurrence) not in quote_values,'duplicate_quote_value')
        quote_values.add((did,text,occurrence))
    facts = deepcopy(value['facts']); used = set()
    for fact in facts:
        require(isinstance(fact, dict) and isinstance(fact.get('evidence'), list), 'fact_evidence')
        expanded = []
        for qid in fact['evidence']:
            require(isinstance(qid, str) and qid in quotes, 'unknown_quote')
            used.add(qid); expanded.append(deepcopy(quotes[qid]))
        fact['evidence'] = expanded
    require(used == set(quotes), 'unused_quote')
    result = {'documents': list(docs.values()), 'measures': deepcopy(value['measures']), 'facts': facts, 'issues': deepcopy(value['issues'])}
    require(Draft202012Validator(annotation_schema()).is_valid(result), 'expanded_contract_invalid')
    return result


def inspect_json(raw):
    """Lexical scan of originals, including incomplete objects; never close or repair."""
    decoder = json.JSONDecoder()
    stack, objects, keys, mismatches = [], [], [], []
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == '"':
            try:
                value, end = decoder.raw_decode(raw, i)
            except ValueError:
                break
            j = end
            while j < len(raw) and raw[j].isspace(): j += 1
            if j < len(raw) and raw[j] == ':' and stack and stack[-1]['kind'] == '{':
                frame = stack[-1]; frame['last_key'] = value
                k = j + 1
                while k < len(raw) and raw[k].isspace(): k += 1
                try: next_value, _ = decoder.raw_decode(raw, k)
                except ValueError: next_value = None
                keys.append({'object_start': frame['start'], 'key': value, 'value': next_value, 'position': i})
            i = end; continue
        if c in '{[':
            parent = stack[-1] if stack else None
            field = parent.get('last_key') if parent and parent['kind'] == '{' else parent.get('field') if parent else None
            stack.append({'kind': c, 'start': i, 'field': field, 'last_key': None})
        elif c in '}]':
            if not stack or stack[-1]['kind'] != ('{' if c == '}' else '['):
                mismatches.append(i)
            else:
                frame = stack.pop()
                if c == '}':
                    try: obj = json.loads(raw[frame['start']:i + 1])
                    except ValueError: obj = None
                    if isinstance(obj, dict):
                        objects.append({'field': frame['field'], 'start': frame['start'], 'end': i + 1, 'value': obj})
        i += 1
    frequencies = Counter((k['object_start'], k['key']) for k in keys)
    duplicate_keys = {f'{pos}:{key}': n - 1 for (pos,key), n in frequencies.items() if n > 1}
    duplicate_by_key = Counter()
    for (_,key), n in frequencies.items(): duplicate_by_key[key] += max(n - 1, 0)
    duplicate_by_key += Counter()
    longest, run, previous = 0, 0, None
    for key in keys:
        signature = (key['object_start'], key['key'], compact(key['value']))
        run = run + 1 if signature == previous else 1
        longest = max(longest, run); previous = signature
    categories = {}
    for field in ('mentions','entities','measures','facts'):
        items = [x['value'] for x in objects if x['field'] == field]
        counts = Counter(compact(x) for x in items)
        categories[field] = {'complete_objects': len(items), 'exact_repeated_objects_excess': sum(n - 1 for n in counts.values())}
    return {'unclosed_delimiters': ''.join(f['kind'] for f in stack), 'closing_mismatch_positions': mismatches,
            'duplicate_key_excess': sum(duplicate_keys.values()), 'duplicate_key_excess_by_name': dict(duplicate_by_key),
            'max_adjacent_same_key_value_run_in_one_object': longest, 'object_counts': categories}, objects, keys


def summary(values):
    return {'min': min(values), 'median': statistics.median(values), 'mean': statistics.mean(values), 'max': max(values), 'sum': sum(values)}


def draft_lite_system():
    official = schema('local_annotation')
    signatures = []
    for name in ('EntityFact','OrderingFact','QuantitativeFact','TemporalFact','HierarchyFact','CrossReferenceFact'):
        props = official['$defs'][name]['properties']
        signatures.append(name + ': required ' + ','.join(official['$defs'][name]['required']) +
            '; group=' + str(props['group'].get('const')) + '; operations=' + ','.join(props['operation'].get('enum', [props['operation'].get('const','SAME_ENTITY')])))
    types = official['$defs']['LocalEntity']['properties']['entity_type']['enum']
    return (
        'PROPOSED B-Lite, not yet tested by inference. Return one JSON object only. '
        'Root fields exactly documents,entities,quotes,measures,facts,issues; all are arrays. '
        'documents lists every source document_id once, including documents without entities. '
        'entities is flat: each object has document_id,identity,entity_type,action,token,mentions. '
        'identity is a stable nonempty document-local ID, never a tenant ID or raw value. '
        'entity_type is one of ' + ','.join(types) + '. '
        'action follows entity privacy policy. KEEP requires token=null; TOKENIZE requires [TYPE_N], N>=1, one distinct token per identity. '
        'mentions is a nonempty list of [exact_mention_text,occurrence]; document_id comes from the entity. '
        'occurrence is an integer >=1 among ALL exact substring matches, including overlaps. '
        'No context fields, numeric offsets, source paraphrases, duplicate mentions/IDs or invented identities. '
        'Do not emit action, token or identity inside a mention. '
        'quotes contains [quote_id,document_id,exact_evidence_text,occurrence]; define each quote once and reference it by ID in facts[].evidence. '
        'Do not enumerate every possible occurrence. Emit each supported actual mention once. '
        'Measures retain measure_id,owner,value_entity,dimension and supported value/date/comparison_context; '
        'owner/value_entity are {document_id,entity_id}; entity_id refers to identity. '
        'Value is {numerator,denominator,unit}, denominator>0; units VND_PER_MONTH,DIMENSIONLESS,PERCENT,DAY,CALENDAR_DATE. '
        'Facts preserve all six typed groups, operands, direction, ties, paths, units and attributes. '
        'Every fact has fact_id,origin,evidence,group,operation; origin is stated,derived_from_values,derived_from_relationships,trusted_identity_link. '
        + ' '.join(signatures) + '. '
        'All entity refs are {document_id,entity_id}. measures/operands list measure IDs. ordered_groups is an array of arrays of entity refs. '
        'Preserve definition, result, tie_method, direct, hierarchy_id, path, scope_id, calendar and granularity when applicable. '
        'No unsupported fact; uncertainty belongs in issues [{code,group,detail}]. Empty collections are []. '
        'Keep each JSON key once; close the entire root object and stop. This local output is PRIVATE; no authorization or public release claim. '
        'Layout only: {"documents":["d1"],"entities":[],"quotes":[],"measures":[],"facts":[],"issues":[]}.'
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a_state = json.loads((A/'run-manifest.json').read_text())
    b_state = json.loads((B/'run-manifest.json').read_text())
    protected = set(ROOT/p for p in b_state['component_sha256'])
    protected.update(ROOT/p for p in json.loads((ROOT/'results/architecture-b/protected-artifacts.json').read_text())['sha256'])
    for folder in (A,B): protected.update(p for p in folder.rglob('*') if p.is_file())
    protected.update(ROOT/p for p in ('Data/smoke-cases.jsonl','Data/train.jsonl','Data/validation.jsonl','configs/local-qwen35-v6.json'))
    before = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(protected)}
    require(sha256(A/'raw-predictions.jsonl') == a_state['raw_sha256'], 'A raw hash')
    require(sha256(B/'raw-predictions.jsonl') == b_state['raw_sha256'], 'B raw hash')
    cases = list(read_jsonl(ROOT/'Data/smoke-cases.jsonl'))
    actual = {name: {r['case_id']: r for r in read_jsonl(folder/'raw-predictions.jsonl') if r['task']=='local_annotation'} for name,folder in (('A',A),('B',B))}
    inputs = {name: {r['case_id']:r for r in read_jsonl(folder/'inference-inputs.jsonl') if r['task']=='local_annotation'} for name,folder in (('A',A),('B',B))}
    require(all(set(rows) == {c['case_id'] for c in cases} and len(rows)==23 for rows in actual.values()), 'case identity')
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(ROOT/'models/qwen3.5-0.8b',local_files_only=True,trust_remote_code=False)
    tokenizer = processor.tokenizer
    def tokens(text): return len(tokenizer.encode(text, add_special_tokens=False))
    validator = Draft202012Validator(annotation_schema())
    rows, global_counts, valid_selectors, token_vectors = [], Counter(), Counter(), {}
    for case in cases:
        cid = case['case_id']; raw = actual['B'][cid]['raw_output']
        lex, objects, keys = inspect_json(raw)
        try:
            parsed=json.loads(raw); error=None
        except json.JSONDecodeError as exc:
            parsed=None; error={'message':exc.msg,'position':exc.pos,'line':exc.lineno,'column':exc.colno,'at_eof':exc.pos>=len(raw.rstrip())}
        errors = [{'path':'/'+ '/'.join(map(str,e.absolute_path)), 'keyword':e.validator,
                   'message': e.message} for e in validator.iter_errors(parsed)] if error is None else []
        sources={d['document_id']:d['source_text'] for d in case['model_input']['documents']}
        selectors=Counter()
        for obj in objects:
            v=obj['value']
            if obj['field']!='mentions' or 'mention_text' not in v: continue
            selectors['complete_mention_objects']+=1
            try:
                require(v.get('document_id') in sources, 'unknown_document')
                resolve_selector(sources[v['document_id']],v); selectors['selector_resolved_in_isolation']+=1
            except (ValueError,TypeError,KeyError) as exc:
                selectors[str(exc)]+=1
        for obj in objects:
            v=obj['value']
            if obj['field']!='mentions' or not isinstance(v.get('mention_text'),str) or v.get('document_id') not in sources: continue
            text=sources[v['document_id']]; mention=v['mention_text']
            starts=[]; pos=text.find(mention) if mention else -1
            while pos>=0:
                starts.append(pos);pos=text.find(mention,pos+1)
            if type(v.get('occurrence')) is int and 1<=v['occurrence']<=len(starts):
                selectors['valid_occurrence_without_context']+=1
                selectors['valid_occurrence_but_conflicting_context']+=int(
                    ('context_before' in v and not text[:starts[v['occurrence']-1]].endswith(v['context_before'])) or
                    ('context_after' in v and not text[starts[v['occurrence']-1]+len(mention):].startswith(v['context_after'])))
        valid_selectors.update(selectors)
        reference_a=local_gold(case); reference_b=fixture_prediction(case['model_input'],reference_a)
        lite=to_lite(case['model_input'],reference_b)
        require(resolve(case['model_input'],from_lite(lite))==reference_a,'smoke lossless codec')
        row={'case_id':cid,'b_json_error':error,'b_schema_errors':errors,'b_lexical':lex,'b_selector_diagnostic':dict(selectors),
             'b_eos_reached':actual['B'][cid]['eos_reached'],'b_truncated':actual['B'][cid]['truncated'],
             'b_output_tokens':actual['B'][cid]['output_tokens'],'a_output_tokens':actual['A'][cid]['output_tokens'],
             'b_tenant_value_used_as_identity':any(k['key']=='identity' and k['value']==case['model_input']['scope']['tenant_id'] for k in keys),
             'b_wrong_level_action_token_identity_mentions':sum(any(k in o['value'] for k in ('action','token','identity')) for o in objects if o['field']=='mentions'),
             'b_wrong_level_action_token_identity_documents':sum(any(k in o['value'] for k in ('action','token','identity')) for o in objects if o['field']=='documents'),
             'b_context_value_chars':sum(len(k['value']) for k in keys if k['key'] in ('context_before','context_after') and isinstance(k['value'],str)),
             'b_occurrence_max':max((k['value'] for k in keys if k['key']=='occurrence' and type(k['value']) is int),default=None),
             'b_context_field_count':sum(k['key'] in ('context_before','context_after') for k in keys),
             'b_starts_with_object':raw.lstrip().startswith('{'),'b_think_or_fence_markers':any(s in raw for s in ('<think>','</think>','```'))}
        row['a_reference_tokenized_text_tokens']=tokens(compact([d['tokenized_text'] for d in reference_a['documents']]))
        row['b_reference_evidence_tokens']=tokens(compact([f['evidence'] for f in reference_b['facts']]))
        row['lite_reference_quote_and_evidence_tokens']=tokens(compact({'quotes':lite['quotes'],'evidence':[f['evidence'] for f in lite['facts']]}))
        for name,ref in (('a',reference_a),('b',reference_b),('lite',lite)):
            row[name+'_reference_compact_tokens']=tokens(compact(ref))
            row[name+'_reference_spaced_tokens']=tokens(json.dumps(ref,ensure_ascii=False))
        for name in ('A','B'):
            r=inputs[name][cid]
            encoded=processor.apply_chat_template(r['messages'], tokenize=True, add_generation_prompt=True,return_dict=True,return_tensors='pt',enable_thinking=False)
            n=int(encoded['input_ids'].shape[-1])
            require(n==actual[name][cid]['input_tokens'],'saved prompt length mismatch')
            row[name.lower()+'_input_tokens']=n
        prompt=[{'role':'system','content':draft_lite_system()},inputs['B'][cid]['messages'][-1]]
        row['lite_draft_input_tokens']=int(processor.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')['input_ids'].shape[-1])
        row['b_reference_quote_count']=sum(len(f['evidence']) for f in reference_b['facts'])
        row['lite_unique_quotes']=len(lite['quotes'])
        rows.append(row)
        global_counts['json_valid']+=error is None
        global_counts['schema_valid']+=not error and not errors
        global_counts['truncated']+=row['b_truncated']
        global_counts['eos_reached']+=row['b_eos_reached']
        global_counts['json_invalid_eos_terminated']+=error is not None and row['b_eos_reached']
        global_counts['rows_with_duplicate_keys']+=bool(lex['duplicate_key_excess'])
        global_counts['rows_with_repeated_mention_objects']+=bool(lex['object_counts']['mentions']['exact_repeated_objects_excess'])
        global_counts['rows_with_repeated_fact_objects']+=bool(lex['object_counts']['facts']['exact_repeated_objects_excess'])
        global_counts['rows_with_context_fields']+=bool(row['b_context_field_count'])
    for key in ('a_input_tokens','b_input_tokens','lite_draft_input_tokens','a_output_tokens','b_output_tokens',
                'a_reference_compact_tokens','b_reference_compact_tokens','lite_reference_compact_tokens',
                'a_reference_spaced_tokens','b_reference_spaced_tokens','lite_reference_spaced_tokens',
                'a_reference_tokenized_text_tokens','b_reference_evidence_tokens','lite_reference_quote_and_evidence_tokens'):
        token_vectors[key]=summary([r[key] for r in rows])
    fixture_counts, fixture_groups=Counter(),Counter()
    for split in ('train','validation'):
        for case in read_jsonl(ROOT/f'Data/{split}.jsonl'):
            gold=local_gold(case); expected=fixture_prediction(case['model_input'],gold)
            require(resolve(case['model_input'],from_lite(to_lite(case['model_input'],expected)))==gold,'lossless codec fixture')
            fixture_counts[split]+=1;fixture_groups.update(f['group'] for f in gold['facts'])
    for name in ('A','B'):
        global_counts[name.lower()+'_starts_with_json_object']=sum(r['raw_output'].lstrip().startswith('{') for r in actual[name].values())
        global_counts[name.lower()+'_eos_reached']=sum(bool(r.get('eos_reached')) for r in actual[name].values())
        global_counts[name.lower()+'_thinking_or_fence_markers']=sum(any(t in r['raw_output'] for t in ('<think>','</think>','```')) for r in actual[name].values())
    global_counts['rows_using_tenant_as_identity']=sum(r['b_tenant_value_used_as_identity'] for r in rows)
    global_counts['rows_with_wrong_level_identity_action_token_in_mentions']=sum(bool(r['b_wrong_level_action_token_identity_mentions']) for r in rows)
    global_counts['rows_with_wrong_level_identity_action_token_in_documents']=sum(bool(r['b_wrong_level_action_token_identity_documents']) for r in rows)
    system_breakdown={}
    for name in ('A','B'):
        system=next(iter(inputs[name].values()))['messages'][0]['content']
        instructions,schema_text=system.rsplit('\n',1)
        obj=json.loads(schema_text)
        def strip(v):
            if isinstance(v,dict):return {k:strip(x) for k,x in v.items() if k not in ('title','default','description','discriminator')}
            if isinstance(v,list):return [strip(x) for x in v]
            return v
        system_breakdown[name]={'instructions_tokens_standalone':tokens(instructions),'schema_tokens_standalone':tokens(schema_text),
            'system_tokens_standalone':tokens(system),'schema_titles':schema_text.count('"title"'),
            'schema_minified_tokens':tokens(compact(obj)),'schema_without_generation_irrelevant_metadata_tokens':tokens(compact(strip(obj))),
            'official_schema_match':obj==schema('local_annotation') if name=='A' else obj==annotation_schema()}
    prompt_suffix=processor.apply_chat_template(next(iter(inputs['B'].values()))['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)[-70:]
    after={str(p.relative_to(ROOT)):sha256(p) for p in sorted(protected)}
    require(before==after,'protected inputs changed')
    evidence={'version':'architecture-b-smoke-failure-audit-v1','scope':'CPU analysis; no new inference, no gold repair, no Benchmark',
        'provenance':{'protected_sha256':before,'unchanged':True,'analysis_script_sha256':sha256(Path(__file__)),
            'tokenizer_files_match_b_run':all(sha256(ROOT/'models/qwen3.5-0.8b'/n)==b_state['model_file_sha256'][n] for n in ('tokenizer.json','tokenizer_config.json','chat_template.jinja'))},
        'counts':dict(global_counts),'selector_diagnostics_from_complete_original_subobjects':dict(valid_selectors),
        'length_summary':token_vectors,'prompt_breakdown':system_breakdown,
        'chat_template':{'current_matches_a_saved_template':tokenizer.chat_template==a_state.get('tokenizer_chat_template'),
            'rendered_non_thinking_suffix':prompt_suffix,'tokenizer_eos_token_id':tokenizer.eos_token_id,
            'tokenizer_eos_token':tokenizer.eos_token,
            'loaded_model_eos_token':tokenizer.convert_ids_to_tokens(json.loads((B/'effective-generation-config.json').read_text())['eos_token_id']),
            'max_position_embeddings':json.loads((ROOT/'models/qwen3.5-0.8b/config.json').read_text()).get('text_config',{}).get('max_position_embeddings'),
            'b_loaded_generation_config':json.loads((B/'effective-generation-config.json').read_text()),
            'b_configuration':b_state['configuration'],'b_software':b_state['software']},
        'codec_prototype':{'runtime_installed':False,'smoke_fixture_roundtrips':23,'fixture_roundtrips':dict(fixture_counts),'fact_groups':dict(fixture_groups),
            'domain':'Exact lossless official outputs for tested source-grounded, resolver-compatible fixtures. Not all schema-valid official outputs or all B context strings.'},
        'cases':rows}
    write_json(OUT/'analysis-evidence.json',evidence)
    (OUT/'b-lite-draft-system-prompt.txt').write_text(draft_lite_system()+'\n')
    print(json.dumps({k:evidence[k] for k in ('counts','length_summary','prompt_breakdown','codec_prototype')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
