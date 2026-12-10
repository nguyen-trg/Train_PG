"""Check explicit model-proposed bindings. Never invent a fact, entity or link."""
from .resolver import require

VERSION = 'official-public-link-verifier-v1'


def verify_candidate_links(local, public, bindings):
    require(isinstance(public, dict), 'invalid_public_candidate')
    entities = {(d['document_id'], e['entity_id']): e for d in local['documents'] for e in d['entities']}
    measures = {m['measure_id']: m for m in local['measures']}
    facts = {f['fact_id']: f for f in local['facts']}
    public_ids = {f['public_fact_id'] for f in public.get('released_facts', [])}
    require(set(bindings) == public_ids, 'missing_or_extra_fact_binding')
    for ent in public.get('entities', []):
        require(any(e['action'] == 'TOKENIZE' and e['token'] == ent['public_ref'] and
                    e['entity_type'] == ent['entity_type'] for e in entities.values()), 'public_entity_not_proposed')
    def token(ref):
        ent = entities.get((ref['document_id'], ref['entity_id']))
        require(ent and ent['action'] == 'TOKENIZE' and ent['token'], 'unpublishable_entity_reference')
        return ent['token']
    for pf in public.get('released_facts', []):
        source = facts.get(bindings[pf['public_fact_id']])
        require(source is not None, 'unknown_bound_fact')
        require((pf['group'], pf['operation']) == (source['group'], source['operation']), 'fact_operation_mismatch')
        group = source['group']
        if group in ('entity', 'hierarchical'):
            refs = [source['subject'], source['object']]
        elif group == 'cross_reference':
            refs = source['members']
        else:
            refs = [measures[mid]['owner'] for mid in source.get('measures', source.get('operands', []))]
        expected_subjects = list(dict.fromkeys(token(ref) for ref in refs))
        require(pf['subjects'] == expected_subjects, 'fact_subject_mismatch')
        require(not pf.get('document_ids') or set(pf['document_ids']) == {r['document_id'] for r in refs}, 'fact_document_mismatch')
        for attr in ('result', 'direction', 'direct'):
            require(pf.get(attr) == source.get(attr), 'fact_attribute_mismatch')
        groups = [[token(ref) for ref in row] for row in source.get('ordered_groups', [])]
        require(pf.get('ordered_groups', []) == groups, 'ordered_group_mismatch')
