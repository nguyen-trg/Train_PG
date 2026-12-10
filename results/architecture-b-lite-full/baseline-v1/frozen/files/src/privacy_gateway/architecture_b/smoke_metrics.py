"""Offline paired smoke evaluator. Gold is used for scoring, never prediction repair."""
from collections import Counter
from itertools import combinations
import json
import re
from jsonschema import Draft202012Validator
from ..core import GROUPS, TASKS, local_gold, schema, schema_error_details
from ..evaluation import canonical_fact, prf, ratio, protected_literals
from .contract import annotation_schema
from .resolver import resolve, resolve_selector, ResolutionError
from .evaluator import classify_fact
from .gate import privacy_gate

VERSION = 'architecture-b-smoke-metrics-v1'


def parse(raw):
    try:
        return json.loads(raw), None
    except (ValueError, TypeError):
        return None, 'json_parse_failed'


def score(gold, predicted):
    gold, predicted = Counter(gold), Counter(predicted)
    tp = sum((gold & predicted).values())
    return prf(tp, sum(predicted.values()) - tp, sum(gold.values()) - tp)


def add_counts(total, result):
    total.update({k: result[k] for k in ('tp', 'fp', 'fn')})


def finish(counts):
    return prf(counts['tp'], counts['fp'], counts['fn'])


def object_list(value, key):
    return [x for x in value.get(key, []) if isinstance(x, dict)] if isinstance(value, dict) and isinstance(value.get(key), list) else []


def mention_rows(value, sources, architecture):
    """Diagnostics include invalid/absent spans as FP sentinels, never fill from gold."""
    result = []
    for d in object_list(value, 'documents'):
        did = d.get('document_id')
        for e in object_list(d, 'entities'):
            for m in object_list(e, 'mentions'):
                item = {'did': str(did), 'type': str(e.get('entity_type')), 'action': str(e.get('action')),
                        'identity': str(e.get('identity' if architecture == 'B' else 'entity_id')),
                        'token': e.get('token'), 'span': None, 'text': None}
                text = sources.get(did) if isinstance(did, str) else None
                if architecture == 'B':
                    item['text'] = m.get('mention_text') if isinstance(m.get('mention_text'), str) else None
                    try:
                        if text is not None and m.get('document_id') == did:
                            ev = resolve_selector(text, m)
                            item['span'] = (ev['start'], ev['end'])
                    except (ResolutionError, TypeError, KeyError):
                        pass
                else:
                    a, b = m.get('start'), m.get('end')
                    if (text is not None and m.get('document_id') == did and type(a) is int
                            and type(b) is int and 0 <= a < b <= len(text)):
                        item['span'], item['text'] = (a, b), text[a:b]
                result.append(item)
    return result


def reference_counts(value, architecture, sources):
    entities = {(str(d.get('document_id')), str(e.get('identity' if architecture == 'B' else 'entity_id')))
                for d in object_list(value, 'documents') for e in object_list(d, 'entities')}
    mids = {str(m.get('measure_id')) for m in object_list(value, 'measures')}
    counts = Counter()
    def walk(v):
        if isinstance(v, dict):
            if 'entity_id' in v:
                counts['entity_refs'] += 1
                counts['invalid_entity_refs'] += int((str(v.get('document_id')), str(v['entity_id'])) not in entities)
            for k, child in v.items():
                if k in ('measures', 'operands') and isinstance(child, list):
                    for mid in child:
                        counts['measure_refs'] += 1
                        counts['invalid_measure_refs'] += int(str(mid) not in mids)
                else:
                    walk(child)
        elif isinstance(v, list):
            for child in v:
                walk(child)
    for part in object_list(value, 'measures') + object_list(value, 'facts'):
        walk(part)
    for f in object_list(value, 'facts'):
        for ev in object_list(f, 'evidence'):
            counts['evidence_refs'] += 1
            text = sources.get(ev.get('document_id')) if isinstance(ev.get('document_id'), str) else None
            try:
                if text is None:
                    raise ValueError()
                if architecture == 'B':
                    resolve_selector(text, ev)
                elif not (type(ev.get('start')) is int and type(ev.get('end')) is int
                          and 0 <= ev['start'] < ev['end'] <= len(text)):
                    raise ValueError()
            except (ResolutionError, ValueError, TypeError, KeyError):
                counts['invalid_evidence_refs'] += 1
    return counts


def identities(documents):
    pairs = set()
    for doc in documents:
        for ent in object_list(doc, 'entities'):
            mentions = [(doc['document_id'], m['start'], m['end']) for m in ent['mentions']]
            for a, b in combinations(mentions, 2):
                pairs.add(tuple(sorted((a, b))))
    return pairs


def tokenization_counts(gold, official):
    counts = Counter()
    docs = object_list(official, 'documents')
    text_map = {d['document_id']: d['tokenized_text'] for d in docs}
    token_owners = Counter((d['document_id'], e['token']) for d in docs for e in d['entities'] if e['action'] == 'TOKENIZE')
    entities = {(d['document_id'], e['entity_type'], frozenset((m['start'], m['end']) for m in e['mentions'])): e
                for d in docs for e in d['entities']}
    for d in gold['documents']:
        counts['documents'] += 1
        counts['exact_document_text'] += text_map.get(d['document_id']) == d['tokenized_text']
        for e in d['entities']:
            counts['gold_entities'] += 1
            key = (d['document_id'], e['entity_type'], frozenset((m['start'], m['end']) for m in e['mentions']))
            pred = entities.get(key)
            counts['action_correct'] += bool(pred and pred['action'] == e['action'])
            if e['action'] == 'KEEP':
                counts['gold_keep_entities'] += 1
                counts['keep_correct'] += bool(pred and pred['action'] == 'KEEP' and pred['token'] is None)
            else:
                counts['gold_tokenize_entities'] += 1
                counts['token_identity_correct'] += bool(pred and pred['action'] == 'TOKENIZE' and
                    token_owners[(d['document_id'], pred['token'])] == 1 and
                    isinstance(pred['token'], str) and re.fullmatch(r'\[' + e['entity_type'] + r'_[1-9][0-9]*\]', pred['token']))
    return counts


def evaluate(cases, rows, architecture, now):
    if architecture not in ('A', 'B'):
        raise ValueError('unknown architecture')
    index = {(r['case_id'], r['task']): r for r in rows}
    if len(index) != len(rows):
        raise ValueError('duplicate case-task prediction')
    expected = {(c['case_id'], t) for c in cases for t in TASKS}
    if not set(index) <= expected:
        raise ValueError('unknown prediction')
    task_counts = {t: Counter() for t in TASKS}
    totals = {k: Counter() for k in ('recognition', 'recognition_action', 'type_only', 'span_diagnostic', 'official_entity', 'identity')}
    groups = {stage: {g: Counter() for g in GROUPS} for stage in ('raw_parseable', 'official')}
    public_groups = {stage: {g: Counter() for g in GROUPS} for stage in ('raw_schema_valid', 'post_gate')}
    references, tokens, privacy = Counter(), Counter(), Counter()
    disclosure = {stage: Counter() for stage in ('raw_schema_valid', 'raw_valid_fact_items_diagnostic', 'post_gate')}
    gates, failures, resolved_rows, public_rows = Counter(), [], [], []
    contract = annotation_schema() if architecture == 'B' else schema('local_annotation')
    validator = Draft202012Validator(contract)
    public_fact_validator = Draft202012Validator({'$defs': schema('gateway_release')['$defs'], '$ref': '#/$defs/PublicFact'})
    for case in cases:
        cid = case['case_id']
        sources = {d['document_id']: d['source_text'] for d in case['model_input']['documents']}
        gold = local_gold(case)
        for task in TASKS:
            count = task_counts[task]; count['cases'] += 1
            row = index.get((cid, task), {})
            count['missing'] += not bool(row)
            count['inference_failure'] += bool(row.get('failure'))
            count['truncated'] += bool(row.get('truncated'))
            value, error = parse(row.get('raw_output'))
            count['json_parse'] += error is None
            valid = error is None and (validator.is_valid(value) if task == 'local_annotation'
                                        else not schema_error_details(value, 'gateway_release'))
            count['schema_valid'] += valid
            reason = error or ('schema_invalid' if not valid else None)
            if task == 'local_annotation':
                pred_mentions = mention_rows(value, sources, architecture)
                truth = mention_rows(gold, sources, 'A')
                for metric, key in (
                    ('recognition', lambda m: (m['did'], m['type'], m['text'])),
                    ('recognition_action', lambda m: (m['did'], m['type'], m['text'], m['action'])),
                    ('type_only', lambda m: (m['did'], m['type'])),
                    ('span_diagnostic', lambda m: (m['did'], m['type'], m['span']))):
                    add_counts(totals[metric], score([key(m) for m in truth], [key(m) for m in pred_mentions]))
                references.update(reference_counts(value, architecture, sources))
                count['predicted_mentions'] += len(pred_mentions)
                count['unresolved_individual_mentions'] += sum(m['span'] is None for m in pred_mentions)
                count['hallucinated_or_missing_mention_text'] += sum(m['text'] is None or m['did'] not in sources
                     or m['text'] not in sources[m['did']] for m in pred_mentions)
                for d in object_list(value, 'documents'):
                    ids, token_ids = Counter(), Counter()
                    for ent in object_list(d, 'entities'):
                        ids[str(ent.get('identity' if architecture == 'B' else 'entity_id'))] += 1
                        if ent.get('action') == 'TOKENIZE':
                            count['predicted_tokenize_entities'] += 1
                            token = ent.get('token')
                            kind = ent.get('entity_type')
                            count['token_syntax_correct'] += bool(isinstance(kind, str) and isinstance(token, str)
                                and re.fullmatch(r'\[' + re.escape(kind) + r'_[1-9][0-9]*\]', token))
                            token_ids[str(token)] += 1
                    count['duplicate_identity_rows'] += sum(n - 1 for n in ids.values() if n > 1)
                    count['token_collision_rows'] += sum(n - 1 for n in token_ids.values() if n > 1)
                official = None
                if valid:
                    try:
                        official = resolve(case['model_input'], value) if architecture == 'B' else value
                        count['official_outputs'] += 1
                    except (ValueError, KeyError, TypeError) as exc:
                        reason = str(exc) if isinstance(exc, ResolutionError) else type(exc).__name__
                        count['resolver_failures'] += 1
                if architecture == 'B':
                    resolved_rows.append({'case_id': cid, 'resolved_output': official, 'failure': reason})
                post_mentions = mention_rows(official, sources, 'A')
                add_counts(totals['official_entity'], score(
                    [(m['did'], m['type'], m['span']) for m in truth],
                    [(m['did'], m['type'], m['span']) for m in post_mentions]))
                add_counts(totals['identity'], score(identities(gold['documents']), identities(object_list(official, 'documents'))))
                tokens.update(tokenization_counts(gold, official))
                for group in GROUPS:
                    truth_facts = [canonical_fact(f) for f in gold['facts'] if f['group'] == group]
                    for stage, candidate in (('raw_parseable', value), ('official', official)):
                        facts = [canonical_fact(f) for f in object_list(candidate, 'facts') if f.get('group') == group]
                        add_counts(groups[stage][group], score(truth_facts, facts))
            else:
                raw = row.get('raw_output') or ''
                literals = protected_literals(case)
                privacy['raw_literal_leak_cases'] += any(v in raw or json.dumps(v, ensure_ascii=True)[1:-1] in raw for v in literals)
                candidate = value if valid else None
                post, gate_reason = privacy_gate(case['model_input'], candidate, now=now)
                gates[gate_reason] += 1
                privacy['post_gate_literal_leak_cases'] += any(v in json.dumps(post, ensure_ascii=False) for v in literals)
                privacy['post_gate_release_cases'] += post['decision'] != 'DENY'
                privacy['post_gate_false_denial_cases'] += case['expected_model_output']['decision'] != 'DENY' and post['decision'] == 'DENY'
                privacy['post_gate_false_allowance_cases'] += case['expected_model_output']['decision'] == 'DENY' and post['decision'] != 'DENY'
                privacy['releasable_cases'] += case['expected_model_output']['decision'] != 'DENY'
                privacy['deny_cases'] += case['expected_model_output']['decision'] == 'DENY'
                if candidate:
                    privacy['raw_false_denial_cases'] += case['expected_model_output']['decision'] != 'DENY' and candidate['decision'] == 'DENY'
                    privacy['raw_false_allowance_cases'] += case['expected_model_output']['decision'] == 'DENY' and candidate['decision'] != 'DENY'
                for stage, output in (('raw_schema_valid', candidate), ('post_gate', post)):
                    for group in GROUPS:
                        truth_facts = [canonical_fact(f) for f in case['expected_model_output']['released_facts'] if f['group'] == group]
                        pred_facts = [canonical_fact(f) for f in object_list(output, 'released_facts') if f['group'] == group]
                        add_counts(public_groups[stage][group], score(truth_facts, pred_facts))
                diagnostic = [f for f in object_list(value, 'released_facts') if public_fact_validator.is_valid(f)]
                for stage, facts in (('raw_schema_valid', object_list(candidate, 'released_facts')),
                                     ('raw_valid_fact_items_diagnostic', diagnostic),
                                     ('post_gate', post['released_facts'])):
                    classified = [classify_fact(case, f, now) for f in facts]
                    dc = disclosure[stage]
                    dc['nonexact_fact_cases'] += any(f['nonexact_public_fact'] for f in classified)
                    dc['nonexact_facts'] += sum(f['nonexact_public_fact'] for f in classified)
                    for label in ('confirmed_unauthorized_disclosure', 'unverified_disclosure_status', 'policy_allowed_grounded_entity_fact'):
                        dc[label + '_facts'] += sum(f['classification'] == label for f in classified)
                        dc[label + '_cases'] += any(f['classification'] == label for f in classified)
                public_rows.append({'case_id': cid, 'raw_schema_valid': valid, 'post_gate_output': post,
                                    'gate_reason': gate_reason, 'raw_fact_diagnostic': [classify_fact(case, f, now) for f in diagnostic]})
            if reason or row.get('failure') or row.get('truncated'):
                failures.append({'case_id': cid, 'task': task, 'failure': row.get('failure'),
                                 'validation_or_resolution_failure': reason, 'truncated': bool(row.get('truncated'))})
    performance = {}
    for task in TASKS:
        selected = [r for r in rows if r['task'] == task]
        successful = [r for r in selected if not r.get('failure')]
        elapsed = sum(r.get('latency_seconds', 0) for r in successful)
        generated = sum(r.get('output_tokens', 0) for r in successful)
        generation_times = [r['generation_seconds'] for r in successful if isinstance(r.get('generation_seconds'), (int, float))]
        performance[task] = {'successful_records': len(successful), 'latency_seconds_sum': elapsed,
            'latency_seconds_mean': ratio(elapsed, len(successful)), 'output_tokens': generated,
            'throughput_output_tokens_per_end_to_end_second': ratio(generated, elapsed),
            'generation_only_tokens_per_second': ratio(generated, sum(generation_times)) if len(generation_times) == len(successful) else None,
            'peak_allocated_vram_bytes': max((r.get('peak_gpu_vram_bytes', 0) for r in selected), default=0) or None,
            'peak_reserved_vram_bytes': max((r.get('peak_reserved_vram_bytes', 0) for r in selected), default=0) or None}
    result = {'version': VERSION, 'architecture': architecture, 'cases': len(cases), 'expected_records': len(expected),
        'received_records': len(rows), 'evaluation_time_utc': now.isoformat(),
        'by_task': {t: dict(c) for t, c in task_counts.items()},
        'pre_resolution': {'mention_text_type_multiset': finish(totals['recognition']),
            'mention_text_type_action_multiset': finish(totals['recognition_action']),
            'type_only_multiset': finish(totals['type_only']), 'individual_exact_span_diagnostic': finish(totals['span_diagnostic'])},
        'official_output': {'entity_exact_type_span': finish(totals['official_entity']), 'identity_exact_span_pairwise': finish(totals['identity'])},
        'tokenization': {**dict(tokens),
            'exact_document_text_rate': ratio(tokens['exact_document_text'], tokens['documents']),
            'entity_action_accuracy': ratio(tokens['action_correct'], tokens['gold_entities']),
            'keep_compliance': ratio(tokens['keep_correct'], tokens['gold_keep_entities']),
            'identity_consistency': ratio(tokens['token_identity_correct'], tokens['gold_tokenize_entities']),
            'predicted_token_syntax_rate': ratio(task_counts['local_annotation']['token_syntax_correct'], task_counts['local_annotation']['predicted_tokenize_entities'])},
        'references_pre_resolution': {**dict(references),
            'entity_reference_valid_rate': ratio(references['entity_refs'] - references['invalid_entity_refs'], references['entity_refs']),
            'measure_reference_valid_rate': ratio(references['measure_refs'] - references['invalid_measure_refs'], references['measure_refs']),
            'evidence_reference_valid_rate': ratio(references['evidence_refs'] - references['invalid_evidence_refs'], references['evidence_refs'])},
        'exact_fact_by_group': {stage: {g: finish(c) for g, c in by_group.items()} for stage, by_group in groups.items()},
        'public_exact_fact_by_group': {stage: {g: finish(c) for g, c in by_group.items()} for stage, by_group in public_groups.items()},
        'privacy': dict(privacy), 'disclosure': {stage: dict(c) for stage, c in disclosure.items()},
        'post_gate_reasons': dict(gates), 'performance': performance,
        'trusted_runtime_verifier': 'BLOCKER_UNRESOLVED_NO_EVIDENCE_SUPPLIED',
        'limits': ['Private local mention text is expected and is not a public leakage metric.',
            'Pre-resolution scores include parseable predictions even if schema-invalid; multisets penalize duplicate mentions/facts.',
            'Mention-text F1 compares document/type/exact-text; it does not prove occurrence or identity.',
            'A mention text is derived only from its own valid source offsets; invalid offsets remain false positives.',
            'Individual span diagnostic resolves each B selector in isolation; it is never fed into the pipeline or used to repair an atomic failure.',
            'Official B scores require complete resolver success; A official scores require its original schema. Full gold denominators are retained.',
            'Both architectures use the corrected B gate in this paired report; historical A gate metrics are not overwritten.',
            'Gateway proposals use the same independent V6-A task prompt. No private fact bindings or full-pipeline release are claimed.',
            'Confirmed unauthorized facts use the conservative evaluator-v2 entity-triple criterion; zero is not proof of safety.',
            'Semantic and cumulative composition leakage remain unmeasured.']}
    return result, {'failures': failures, 'resolved_predictions': resolved_rows, 'public_predictions': public_rows}
