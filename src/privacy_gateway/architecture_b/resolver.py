"""Exact Unicode-codepoint resolution. Failure is atomic and carries no source text."""
from copy import deepcopy
import re
from jsonschema import Draft202012Validator
from ..core import validate
from .contract import annotation_schema

VERSION = 'span-resolver-v1'


class ResolutionError(ValueError):
    pass


def require(value, code):
    if not value:
        raise ResolutionError(code)


def resolve_selector(text, selector):
    mention = selector.get('mention_text')
    require(isinstance(mention, str) and mention, 'missing_mention_text')
    starts = []
    pos = text.find(mention)
    while pos >= 0:
        starts.append(pos)
        pos = text.find(mention, pos + 1)
    require(starts, 'mention_not_found')
    candidates = starts
    if 'occurrence' in selector:
        n = selector['occurrence']
        require(type(n) is int and 1 <= n <= len(starts), 'invalid_occurrence')
        candidates = [starts[n - 1]]
    if 'context_before' in selector:
        candidates = [p for p in candidates if text[:p].endswith(selector['context_before'])]
    if 'context_after' in selector:
        candidates = [p for p in candidates if text[p + len(mention):].startswith(selector['context_after'])]
    require(len(candidates) == 1, 'ambiguous_or_conflicting_context')
    return {'document_id': selector['document_id'], 'start': candidates[0], 'end': candidates[0] + len(mention)}


def validate_references(output, sources):
    entities, measures, fact_ids = set(), set(), set()
    for doc in output['documents']:
        require(doc['document_id'] in sources, 'unknown_document')
        for ent in doc['entities']:
            key = (doc['document_id'], ent['entity_id'])
            require(key not in entities, 'duplicate_identity')
            entities.add(key)
    for measure in output['measures']:
        require(measure['measure_id'] not in measures, 'duplicate_measure')
        measures.add(measure['measure_id'])
    def walk(value):
        if isinstance(value, dict):
            if 'entity_id' in value:
                require((value.get('document_id'), value['entity_id']) in entities, 'unknown_entity_reference')
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    for value in output['measures'] + output['facts']:
        walk(value)
    for fact in output['facts']:
        require(fact['fact_id'] not in fact_ids, 'duplicate_fact')
        fact_ids.add(fact['fact_id'])
        for field in ('measures', 'operands'):
            require(all(x in measures for x in fact.get(field, [])), 'unknown_measure_reference')
        for ev in fact['evidence']:
            require(ev['document_id'] in sources, 'unknown_evidence_document')
            require(type(ev['start']) is int and type(ev['end']) is int and
                    0 <= ev['start'] < ev['end'] <= len(sources[ev['document_id']]), 'invalid_evidence_span')


def resolve(model_input, prediction):
    require(not list(Draft202012Validator(annotation_schema()).iter_errors(prediction)), 'contract_invalid')
    sources = {d['document_id']: d['source_text'] for d in model_input['documents']}
    require(len(sources) == len(model_input['documents']), 'duplicate_source_document')
    output = deepcopy(prediction)
    seen_docs = set()
    for doc in output['documents']:
        did = doc['document_id']
        require(did in sources and did not in seen_docs, 'unknown_or_duplicate_document')
        seen_docs.add(did)
        replacements, spans, ids, tokens = [], [], set(), set()
        for entity in doc['entities']:
            identity = entity.pop('identity')
            require(identity and identity not in ids, 'duplicate_or_empty_identity')
            ids.add(identity)
            entity['entity_id'] = identity
            token = entity['token']
            if entity['action'] == 'TOKENIZE':
                require(isinstance(token, str) and re.fullmatch(r'\[' + entity['entity_type'] + r'_[1-9][0-9]*\]', token), 'invalid_token')
                require(token not in tokens and token not in sources[did], 'token_collision')
                tokens.add(token)
            else:
                require(token is None, 'keep_with_token')
            resolved = []
            for mention in entity['mentions']:
                require(mention['document_id'] == did, 'cross_document_mention')
                ev = resolve_selector(sources[did], mention)
                a, b = ev['start'], ev['end']
                require(all(b <= c or a >= d for c, d in spans), 'overlapping_mentions')
                spans.append((a, b))
                resolved.append(ev)
                if token is not None:
                    replacements.append((a, b, token))
            entity['mentions'] = resolved
        text = sources[did]
        for a, b, token in sorted(replacements, reverse=True):
            text = text[:a] + token + text[b:]
        doc['tokenized_text'] = text
    require(seen_docs == set(sources), 'missing_document')
    for fact in output['facts']:
        fact['evidence'] = [resolve_selector(sources[e['document_id']], e)
                            if e['document_id'] in sources else (_ for _ in ()).throw(ResolutionError('unknown_evidence_document'))
                            for e in fact['evidence']]
    validate(output, 'local_annotation')
    validate_references(output, sources)
    return output
