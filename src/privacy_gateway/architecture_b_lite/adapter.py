"""Strict compact-to-B-v1 conversion; no gold, repair, defaults or new facts."""
from copy import deepcopy
from jsonschema import Draft202012Validator
from ..architecture_b.contract import annotation_schema
from ..architecture_b.resolver import resolve
from .contract import compact_schema
from .json_io import require, strict_loads

VERSION = 'b-lite-adapter-v1'
VALIDATOR = Draft202012Validator(compact_schema())
B_VALIDATOR = Draft202012Validator(annotation_schema())


def expand(value):
    require(VALIDATOR.is_valid(value), 'compact_schema_invalid')
    docs = {d:{'document_id':d,'entities':[]} for d in value['documents']}
    for entity in value['entities']:
        did = entity['document_id']
        require(did in docs, 'unknown_entity_document')
        ent = {k:deepcopy(v) for k,v in entity.items() if k not in ('document_id','mentions')}
        require(all(type(n) is int for _,n in entity['mentions']),'occurrence_must_be_integer')
        ent['mentions'] = [{'document_id':did,'mention_text':text,'occurrence':n} for text,n in entity['mentions']]
        docs[did]['entities'].append(ent)
    quotes = {}; seen = set()
    for qid,did,text,n in value['quotes']:
        require(type(n) is int,'occurrence_must_be_integer')
        require(qid not in quotes, 'duplicate_quote_id')
        require((did,text,n) not in seen, 'duplicate_quote_value')
        require(did in docs, 'unknown_quote_document')
        quotes[qid] = {'document_id':did,'mention_text':text,'occurrence':n}; seen.add((did,text,n))
    facts = deepcopy(value['facts']); used = set()
    for fact in facts:
        evidence = []
        for qid in fact['evidence']:
            require(qid in quotes, 'unknown_quote_reference')
            used.add(qid); evidence.append(deepcopy(quotes[qid]))
        fact['evidence'] = evidence
    require(used == set(quotes), 'unused_quote')
    result = {'documents':list(docs.values()),'measures':deepcopy(value['measures']),'facts':facts,'issues':deepcopy(value['issues'])}
    require(B_VALIDATOR.is_valid(result), 'expanded_b_schema_invalid')
    return result


def resolve_raw(model_input, raw):
    return resolve(model_input, expand(strict_loads(raw)))
