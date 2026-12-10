"""Compact contract v1: all original fact/measure fields remain authoritative."""
from copy import deepcopy
import json
from ..core import ROOT, schema
from ..architecture_b.contract import annotation_schema

VERSION = 'b-lite-contract-v1'
FACTS = ('EntityFact','OrderingFact','QuantitativeFact','TemporalFact','HierarchyFact','CrossReferenceFact')


def compact_schema():
    result = deepcopy(annotation_schema())
    result['title'] = 'ArchitectureBLiteV1'
    result['$defs']['Evidence'] = {'type': 'string', 'minLength': 1}
    string = {'type': 'string', 'minLength': 1}
    occurrence = {'type': 'integer', 'minimum': 1}
    mention = {'type': 'array', 'prefixItems': [string, occurrence], 'items': False, 'minItems': 2, 'maxItems': 2}
    ent = deepcopy(result['$defs']['LocalEntity'])
    ent['properties']['document_id'] = string
    ent['properties']['identity'] = string
    ent['properties']['mentions'] = {'type': 'array', 'items': mention, 'minItems': 1}
    ent['required'] += ['document_id']
    result['properties']['documents'] = {'type': 'array', 'items': string, 'uniqueItems': True}
    result['properties']['entities'] = {'type': 'array', 'items': ent}
    result['properties']['quotes'] = {'type': 'array', 'items': {
        'type': 'array', 'prefixItems': [string, string, string, occurrence],
        'items': False, 'minItems': 4, 'maxItems': 4}}
    result['required'] = ['documents','entities','quotes','measures','facts','issues']
    return result


def system_prompt():
    spec = schema('local_annotation')
    rules = json.loads((ROOT/'configs/field-instructions-v6.json').read_text())
    signatures = []
    for name in FACTS:
        props = spec['$defs'][name]['properties']
        operations = props['operation'].get('enum', [props['operation'].get('const')])
        required = list(dict.fromkeys(['fact_id','group','operation'] + spec['$defs'][name]['required']))
        optional = [p for p in props if p not in required]
        signatures.append(f"{props['group']['const']}: ops={','.join(operations)}; required={','.join(required)}; optional={','.join(optional)}.")
    issues = spec['$defs']['Issue']['properties']['code']['enum']
    example = {'documents':['d1'],'entities':[
        {'document_id':'d1','identity':'PERSON_1','entity_type':'PERSON','action':'TOKENIZE','token':'[PERSON_1]','mentions':[['Lan',1]]},
        {'document_id':'d1','identity':'EMAIL_1','entity_type':'EMAIL','action':'TOKENIZE','token':'[EMAIL_1]','mentions':[['lan@example.invalid',1]]}],
        'quotes':[['q1','d1','Lan dùng email lan@example.invalid.',1]],'measures':[],
        'facts':[{'fact_id':'f1','origin':'stated','evidence':['q1'],'group':'entity','operation':'HAS_EMAIL',
                  'subject':{'document_id':'d1','entity_id':'PERSON_1'},'object':{'document_id':'d1','entity_id':'EMAIL_1'}}],'issues':[]}
    return ('Architecture B-Lite v1. Return exactly one JSON object; no prose, fences or extra keys. '
        'PRIVATE LOCAL annotation: extract source-supported facts even when relationship policy forbids PUBLIC release. Never claim authorization. '
        + '\n'.join(rules['common'][:3]) + '\n'
        'Root has exactly six arrays: documents,entities,quotes,measures,facts,issues. Empty means []. '
        'documents lists every input document_id once, including documents without entities. entities is FLAT at root, not inside documents. '
        'Every entity has exactly document_id,identity,entity_type,action,token,mentions. '
        'identity is a stable nonempty document-local ID; refs.entity_id refers to this identity. Do not copy tenant IDs as entity identity. '
        'Action follows entity_privacy_policy: KEEP requires token=null; TOKENIZE requires [TYPE_N], N>=1. '
        'All mentions of one identity share a token; distinct identities cannot reuse one token in a document. Namesakes are distinct unless source proves identity. '
        'mentions is a nonempty list of [exact_mention_text,occurrence] tuples of length TWO. '
        'occurrence is a one-based integer among all exact matches, including overlapping substring matches. '
        'No offsets or context strings. Emit only supported actual mentions once, not every possible occurrence. '
        'Keep action/token/identity at entity level, never inside a mention or document. Never invent, normalize or paraphrase mention text. '
        'quotes contains [quote_id,document_id,exact_evidence_text,occurrence] tuples of length FOUR. '
        'Declare each unique quote once, use every quote, and put its ID in facts[].evidence. No unknown quote IDs or duplicate quote values. '
        'All entity refs are {document_id,entity_id}; measure references are measure_id strings. '
        'Measures have measure_id,owner,value_entity,dimension; dimension=salary|birth_date. Optional fields: value,date,comparison_context. '
        'owner/value_entity are entity refs. value is null or {numerator,denominator,unit}; date is null or source-grounded calendar date. '
        'Value numerator is integer; denominator is positive integer (omitted denominator means schema default 1). '
        'Units: VND_PER_MONTH,DIMENSIONLESS,PERCENT,DAY,CALENDAR_DATE. No rounding or inferred unit. '
        'Fact origin is stated|derived_from_values|derived_from_relationships|trusted_identity_link. evidence is a nonempty list of quote IDs. '
        + ' '.join(signatures) + '\n'
        'subject/object, members/path and each ordered_groups member are entity refs. measures/operands contain measure IDs. '
        'direction is ASC|DESC|null. ordered_groups retains ties. tie_method=dense|competition. '
        'result uses Value; definition is a string; direct is boolean for hierarchy; hierarchy_id and scope_id are strings. '
        'calendar=proleptic_gregorian; granularity=day. Preserve all supported optional attributes rather than discard them. '
        'Compute a derived relation only with complete valid source operands; do not infer a relation from co-occurrence. '
        'Uncertain unsupported facts are omitted and explained in issues, each {code,group,detail}; group is one of the six groups. Codes: '
        + ','.join(issues) + '. '
        'Never repeat a key, entity, mention or fact ID. Close the entire root object and stop. '
        'Structural example for a FICTIONAL source "Lan dùng email lan@example.invalid." with TOKENIZE PERSON/EMAIL; do not copy this data into another source:\n'
        + json.dumps(example, ensure_ascii=False, separators=(',', ':')))


def messages(model_input):
    allowed = {'documents','relationship_policy','query','scope','authorization_status'}
    if not isinstance(model_input, dict) or set(model_input) - allowed:
        raise ValueError('runtime_input_fields_invalid')
    return [{'role':'system','content':system_prompt()},
            {'role':'user','content':json.dumps({'task':'local_annotation','input':model_input},ensure_ascii=False)}]
