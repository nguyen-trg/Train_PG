"""Derived model-facing schema and prompt. No case labels are consumed here."""
from copy import deepcopy
import json
from ..core import schema

VERSION = 'mention-text-v1'


def annotation_schema():
    result = deepcopy(schema('local_annotation'))
    result['title'] = 'ArchitectureBLocalAnnotationV1'
    result['$defs']['Evidence'] = {
        'type': 'object', 'additionalProperties': False,
        'properties': {'document_id': {'type': 'string'},
                       'mention_text': {'type': 'string', 'minLength': 1},
                       'occurrence': {'type': 'integer', 'minimum': 1},
                       'context_before': {'type': 'string'},
                       'context_after': {'type': 'string'}},
        'required': ['document_id', 'mention_text']}
    entity = result['$defs']['LocalEntity']
    entity['properties']['identity'] = entity['properties'].pop('entity_id')
    entity['required'] = ['identity' if x == 'entity_id' else x for x in entity['required']]
    entity['properties']['mentions']['minItems'] = 1
    # Text rendering belongs to the resolver, not to the language model.
    doc = result['$defs']['LocalDocument']
    del doc['properties']['tokenized_text']
    doc['required'].remove('tokenized_text')
    return result


def messages(model_input):
    allowed = {'documents', 'relationship_policy', 'query', 'scope', 'authorization_status'}
    if not isinstance(model_input, dict) or set(model_input) - allowed:
        raise ValueError('runtime_input_fields_invalid')
    return [{'role': 'system', 'content': (
        'Architecture B mention-text-v1. Return JSON only, matching the schema. '
        'Extract entities, actions, stable document-local identity and tokens, measures and all six '
        'relationship groups. References entity_id refer to identity. Never invent entities or facts. '
        'Copy mention_text exactly from source; occurrence is one-based among all exact matches '
        '(including overlapping matches). Supply occurrence or exact adjacent context for repeats. '
        'Use the same selector format for fact evidence. No numeric offsets or tokenized_text. '
        'Identity is model-assigned, not inferred from equal spelling. Leave uncertain extraction '
        'out and report an issue. This output is private and must never be sent to a public recipient.\n'
        + json.dumps(annotation_schema(), ensure_ascii=False))},
        {'role': 'user', 'content': json.dumps({'task': 'local_annotation', 'input': model_input}, ensure_ascii=False)}]
