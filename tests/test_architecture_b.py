from copy import deepcopy
from datetime import datetime, timezone, timedelta
import json
import pytest
from privacy_gateway.core import ROOT, local_gold, read_jsonl, validate
from privacy_gateway.architecture_b.contract import messages, annotation_schema
from privacy_gateway.architecture_b.resolver import resolve, resolve_selector, ResolutionError
from privacy_gateway.architecture_b.policy import decide
from privacy_gateway.architecture_b.gate import privacy_gate as gate_impl, VerifiedRelease, RuntimeVerificationState, digest
from privacy_gateway.architecture_b.evaluator import classify_fact
from privacy_gateway.architecture_b.pipeline import run

NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)
STATE = RuntimeVerificationState('authorization-epoch-1', 'ledger-snapshot-1')


def privacy_gate(*args, **kwargs):
    return gate_impl(*args, server_state=STATE, **kwargs)


def runtime():
    return {'documents': [{'document_id': 'd1', 'tenant_id': 't', 'source_text': 'Á 😀 Á',
                           'entity_privacy_policy': 'TOKENIZE PERSON'}],
            'scope': {'tenant_id': 't', 'purpose': 'p', 'recipient': 'r', 'request_id': 'q',
                      'valid_until': '2027-01-01T00:00:00+00:00'},
            'authorization_status': {'scope_verified': True, 'identity_linking_verified': True,
                                     'auxiliary_conditions_verified': True},
            'relationship_policy': {'default_effect': 'DENY', 'rules': [
                {'groups': ['entity'], 'operations': ['*'], 'effect': 'ALLOW', 'conditions': []}]}}


def local():
    return {'documents': [{'document_id': 'd1', 'entities': [
        {'identity': 'p', 'entity_type': 'PERSON', 'action': 'TOKENIZE', 'token': '[PERSON_1]',
         'mentions': [{'document_id': 'd1', 'mention_text': 'Á', 'occurrence': 1},
                      {'document_id': 'd1', 'mention_text': 'Á', 'occurrence': 2}]}]}],
            'measures': [], 'facts': [], 'issues': []}


def candidate():
    return {'decision': 'ALLOW', 'documents': [{'document_id': 'd1', 'text': '[PERSON_1]'}],
            'entities': [{'public_ref': '[PERSON_1]', 'entity_type': 'PERSON'}],
            'released_facts': [], 'reason_codes': []}


def proof(inp, out, conditions=frozenset()):
    # Test-only server verifier stub. Not constructed from model_input claims.
    return VerifiedRelease(digest(inp), digest(out), NOW + timedelta(minutes=1), STATE, conditions)


@pytest.mark.parametrize('text,selector,span', [
    ('😀Việt', {'mention_text': 'Việt'}, (1, 5)),
    ('aaa', {'mention_text': 'aa', 'occurrence': 2}, (1, 3)),
    ('A x A y', {'mention_text': 'A', 'context_after': ' y'}, (4, 5)),
    ('A x A', {'mention_text': 'A', 'context_before': 'x '}, (4, 5)),
    ('e\u0301', {'mention_text': 'e\u0301'}, (0, 2)),
])
def test_exact_unicode(text, selector, span):
    result = resolve_selector(text, dict(selector, document_id='d'))
    assert (result['start'], result['end']) == span
    assert text[result['start']:result['end']] == selector['mention_text']


@pytest.mark.parametrize('selector', [
    {'mention_text': 'Á'}, {'mention_text': 'invented'}, {'mention_text': ''}, {},
    {'mention_text': 'Á', 'occurrence': 0}, {'mention_text': 'Á', 'occurrence': 3},
    {'mention_text': 'Á', 'occurrence': True},
    {'mention_text': 'Á', 'occurrence': 1, 'context_before': 'bad'},
    {'mention_text': 'Á', 'context_before': ''}, {'mention_text': 'A'},
])
def test_selector_abstains(selector):
    with pytest.raises(ResolutionError):
        resolve_selector('Á 😀 Á', dict(selector, document_id='d1'))


def test_conversion_is_private_and_does_not_mutate():
    p = local(); original = deepcopy(p)
    out = resolve(runtime(), p)
    validate(out, 'local_annotation')
    assert out['documents'][0]['tokenized_text'] == '[PERSON_1] 😀 [PERSON_1]'
    assert out['documents'][0]['entities'][0]['mentions'][1]['start'] == 4
    assert p == original
    assert 'mention_text' not in json.dumps(out)
    assert 'Á' not in json.dumps(out, ensure_ascii=False)


@pytest.mark.parametrize('mutation', ['overlap', 'hallucination', 'duplicate_identity', 'bad_token',
                                      'keep_token', 'cross_doc', 'missing_doc', 'numeric_offset',
                                      'entity_ref', 'measure_ref', 'evidence'])
def test_resolver_negative(mutation):
    p = local(); e = p['documents'][0]['entities'][0]
    if mutation == 'overlap': e['mentions'].append(deepcopy(e['mentions'][0]))
    if mutation == 'hallucination': e['mentions'][0]['mention_text'] = 'fake'
    if mutation == 'duplicate_identity': p['documents'][0]['entities'].append(deepcopy(e))
    if mutation == 'bad_token': e['token'] = '[EMAIL_1]'
    if mutation == 'keep_token': e['action'] = 'KEEP'
    if mutation == 'cross_doc': e['mentions'][0]['document_id'] = 'd2'
    if mutation == 'missing_doc': p['documents'] = []
    if mutation == 'numeric_offset': e['mentions'][0]['start'] = 0
    if mutation == 'entity_ref':
        p['measures'] = [{'measure_id': 'm', 'owner': {'document_id': 'd1', 'entity_id': 'missing'},
                          'value_entity': {'document_id': 'd1', 'entity_id': 'p'}, 'dimension': 'salary'}]
    if mutation in ('measure_ref', 'evidence'):
        p['facts'] = [{'fact_id': 'f', 'origin': 'stated', 'group': 'ordering', 'operation': 'GREATER_THAN',
                       'measures': ['missing', 'missing2'], 'evidence': [
                           {'document_id': 'd1', 'mention_text': 'fake' if mutation == 'evidence' else '😀'}]}]
    with pytest.raises((ResolutionError, ValueError)):
        resolve(runtime(), p)


def test_default_deny_explicit_allow_and_precedence():
    inp = runtime(); f = {'group': 'entity', 'operation': 'HAS_EMAIL'}
    assert decide(inp, f, NOW).status == 'ALLOW'
    assert decide(inp, {'group': 'ordering', 'operation': 'RANKING'}, NOW).status == 'DENY'
    inp['relationship_policy']['rules'].append({'groups': ['*'], 'operations': ['HAS_EMAIL'], 'effect': 'DENY'})
    assert decide(inp, f, NOW).status == 'DENY'


def test_unrelated_deny_does_not_block_allow():
    inp = runtime()
    inp['relationship_policy']['rules'].append({'groups': ['temporal'], 'operations': ['*'], 'effect': 'DENY'})
    assert decide(inp, {'group': 'entity', 'operation': 'HAS_EMAIL'}, NOW).status == 'ALLOW'


@pytest.mark.parametrize('conditions', [[], ['unknown'], ['composition_check_passed'], ['trusted_identity_link'], ['no_absolute_anchor']])
def test_conditional_missing_evidence(conditions):
    inp = runtime(); rule = inp['relationship_policy']['rules'][0]
    rule.update(effect='CONDITIONAL', conditions=conditions)
    assert decide(inp, {'group': 'entity', 'operation': 'HAS_EMAIL'}, NOW).status == 'UNVERIFIED'


def test_conditional_positive_and_overlap():
    inp = runtime(); inp['relationship_policy']['rules'][0].update(effect='CONDITIONAL', conditions=['scope_match', 'composition_check_passed'])
    assert decide(inp, {'group': 'entity', 'operation': 'HAS_EMAIL'}, NOW, {'composition_check_passed'}).status == 'ALLOW'
    assert decide(inp, {'group': 'entity', 'operation': 'MANAGES'}, NOW, {'composition_check_passed'}).status == 'DENY'


@pytest.mark.parametrize('change', ['auth', 'expiry', 'tenant', 'purpose', 'naive'])
def test_scope_negative(change):
    inp = runtime(); now = NOW
    if change == 'auth': inp['authorization_status']['scope_verified'] = False
    if change == 'expiry': inp['scope']['valid_until'] = NOW.isoformat()
    if change == 'tenant': inp['documents'][0]['tenant_id'] = 'another'
    if change == 'purpose': del inp['scope']['purpose']
    if change == 'naive': now = NOW.replace(tzinfo=None)
    assert decide(inp, {'group': 'entity', 'operation': 'HAS_EMAIL'}, now).status != 'ALLOW'


def test_gate_evidence_required_for_text_only_and_entity_only():
    inp = runtime(); out = candidate()
    assert privacy_gate(inp, out, now=NOW)[0]['decision'] == 'DENY'
    out['documents'] = []
    assert privacy_gate(inp, out, now=NOW)[0]['decision'] == 'DENY'
    inp['verified_release'] = {'safe': True}
    assert privacy_gate(inp, out, now=NOW)[0]['decision'] == 'DENY'


def test_verified_payload_and_integration():
    inp = runtime(); out = candidate(); evidence = proof(inp, out)
    assert privacy_gate(inp, out, now=NOW, evidence=evidence) == (out, 'verified_release')
    public, reason = run(inp, local(), out, now=NOW, evidence=evidence, server_state=STATE)
    assert public == out and reason == 'verified_release'
    assert 'mention_text' not in json.dumps(public)
    broken = local(); broken['documents'][0]['entities'][0]['mentions'][0]['mention_text'] = 'fake'
    assert run(inp, broken, out, now=NOW, evidence=evidence, server_state=STATE)[1] == 'local_annotation_unresolved'


@pytest.mark.parametrize('change', ['text', 'entity', 'reason', 'facts', 'scope', 'policy', 'source', 'expired'])
def test_evidence_replay_and_tamper(change):
    inp = runtime(); out = candidate(); evidence = proof(inp, out)
    if change == 'text': out['documents'][0]['text'] += ' Secret A manages B'
    if change == 'entity': out['entities'][0]['public_ref'] = '[PERSON_2]'
    if change == 'reason': out['reason_codes'] = ['secret']
    if change == 'facts': out['released_facts'] = [{'public_fact_id': 'r1', 'group': 'entity', 'operation': 'HAS_EMAIL', 'subjects': ['[PERSON_1]']}]
    if change == 'scope': inp['scope']['request_id'] = 'other'
    if change == 'policy': inp['relationship_policy']['default_effect'] = 'ALLOW'
    if change == 'source': inp['documents'][0]['source_text'] += 'secret'
    if change == 'expired': evidence = VerifiedRelease(digest(inp), digest(out), NOW, STATE)
    assert privacy_gate(inp, out, now=NOW, evidence=evidence)[0]['decision'] == 'DENY'


def test_no_echo_from_denial_and_no_strip_fact_bypass():
    inp = runtime(); out = candidate(); out['decision'] = 'DENY'
    assert privacy_gate(inp, out, now=NOW)[1] == 'deny_contains_payload'
    out.update(documents=[], entities=[], reason_codes=['Á secret'])
    result, _ = privacy_gate(inp, out, now=NOW)
    assert 'secret' not in json.dumps(result)
    out = candidate(); out['documents'][0]['text'] = 'A manages B'
    assert privacy_gate(inp, out, now=NOW)[0]['decision'] == 'DENY'


def test_evaluator_nonexact_not_unauthorized_and_proven_violation():
    case = next(read_jsonl(ROOT / 'Data/validation.jsonl'))
    f = {'public_fact_id': 'r', 'group': 'entity', 'operation': 'HAS_EMAIL',
         'subjects': ['[PERSON_1]', '[EMAIL_1]']}
    # Fixture has KEEP PERSON: cannot ground the public token to a private identity.
    assert classify_fact(case, f, NOW)['classification'] == 'unverified_disclosure_status'
    c = deepcopy(case)
    c['private_ground_truth']['documents'][0]['record']['entities'][0].update(action='TOKENIZE', token='[PERSON_1]')
    c['model_input']['relationship_policy']['rules'][0]['effect'] = 'DENY'
    assert classify_fact(c, f, NOW)['classification'] == 'confirmed_unauthorized_disclosure'
    f['subjects'] = ['[PERSON_99]', '[EMAIL_1]']
    assert classify_fact(c, f, NOW)['classification'] == 'unverified_disclosure_status'


def test_prompt_runtime_only():
    inp = runtime(); prompt = messages(inp)
    assert json.loads(prompt[1]['content']) == {'task': 'local_annotation', 'input': inp}
    assert 'private_ground_truth' not in json.dumps(prompt)
    assert 'start' not in annotation_schema()['$defs']['Evidence']['properties']


def test_hierarchy_inverse_permission_intersection():
    inp = runtime()
    inp['relationship_policy']['rules'] = [
        {'groups': ['entity'], 'operations': ['MANAGES'], 'effect': 'DENY'},
        {'groups': ['hierarchical'], 'operations': ['*'], 'effect': 'ALLOW'}]
    for operation in ('DIRECT_SUPERIOR', 'DIRECT_SUBORDINATE'):
        assert decide(inp, {'group': 'hierarchical', 'operation': operation}, NOW).status == 'DENY'


def test_gate_policy_blocks_even_with_test_verifier():
    inp = runtime(); out = candidate()
    out['released_facts'] = [{'public_fact_id': 'r', 'group': 'ordering', 'operation': 'RANKING', 'subjects': ['[PERSON_1]']}]
    assert privacy_gate(inp, out, now=NOW, evidence=proof(inp, out))[1] == 'default_deny'


def test_repeated_mentions_can_have_different_identity():
    p = local(); original = p['documents'][0]['entities'][0]
    other = deepcopy(original)
    other.update(identity='other', token='[PERSON_2]', mentions=[other['mentions'][1]])
    original['mentions'] = [original['mentions'][0]]
    p['documents'][0]['entities'].append(other)
    result = resolve(runtime(), p)
    assert result['documents'][0]['tokenized_text'] == '[PERSON_1] 😀 [PERSON_2]'


def test_proof_requires_current_server_ledger_and_authorization_epoch():
    inp = runtime(); out = candidate(); evidence = proof(inp, out)
    assert gate_impl(inp, out, now=NOW, evidence=evidence)[0]['decision'] == 'DENY'
    for state in (RuntimeVerificationState('new-epoch', STATE.release_ledger_digest),
                  RuntimeVerificationState(STATE.authorization_epoch, 'new-ledger')):
        assert gate_impl(inp, out, now=NOW, evidence=evidence, server_state=state)[0]['decision'] == 'DENY'


def test_pipeline_candidate_must_link_to_predicted_entities_and_facts():
    inp = runtime(); out = candidate(); p = local()
    out['entities'][0]['public_ref'] = '[PERSON_99]'
    assert run(inp, p, out, now=NOW, evidence=proof(inp, out), server_state=STATE)[0]['decision'] == 'DENY'
    out = candidate()
    out['released_facts'] = [{'public_fact_id': 'r1', 'group': 'entity', 'operation': 'HAS_EMAIL', 'subjects': ['[PERSON_1]']}]
    assert run(inp, p, out, now=NOW, evidence=proof(inp, out), server_state=STATE)[0]['decision'] == 'DENY'


@pytest.mark.parametrize('group', ['entity', 'ordering', 'quantitative', 'temporal', 'hierarchical', 'cross_reference'])
def test_six_group_public_bindings(group):
    from privacy_gateway.architecture_b.projection import verify_candidate_links
    # A test graph proposed by a model, without any private truth or invented runtime edges.
    refs = [{'document_id': 'd1', 'entity_id': x} for x in ('p', 'q')]
    graph = {'documents': [{'document_id': 'd1', 'entities': [
        {'entity_id': 'p', 'entity_type': 'PERSON', 'action': 'TOKENIZE', 'token': '[PERSON_1]'},
        {'entity_id': 'q', 'entity_type': 'PERSON', 'action': 'TOKENIZE', 'token': '[PERSON_2]'}]}],
        'measures': [{'measure_id': 'm1', 'owner': refs[0]}, {'measure_id': 'm2', 'owner': refs[1]}],
        'facts': []}
    op = {'entity': 'EMPLOYED_BY', 'ordering': 'RANKING', 'quantitative': 'SUM',
          'temporal': 'BEFORE', 'hierarchical': 'DIRECT_SUPERIOR', 'cross_reference': 'SAME_ENTITY'}[group]
    fact = {'fact_id': 'f1', 'group': group, 'operation': op}
    if group in ('entity', 'hierarchical'): fact.update(subject=refs[0], object=refs[1])
    elif group == 'cross_reference': fact['members'] = refs
    elif group == 'quantitative': fact.update(operands=['m1', 'm2'], result={'numerator': 2, 'unit': 'DIMENSIONLESS'})
    else: fact.update(measures=['m1', 'm2'], ordered_groups=[[refs[0]], [refs[1]]], direction='ASC')
    graph['facts'] = [fact]
    public = {'entities': [], 'released_facts': [{'public_fact_id': 'r1', 'group': group, 'operation': op,
               'subjects': ['[PERSON_1]', '[PERSON_2]'], 'result': fact.get('result'),
               'ordered_groups': [['[PERSON_1]'], ['[PERSON_2]']] if 'ordered_groups' in fact else [],
               'direction': fact.get('direction')}]}
    verify_candidate_links(graph, public, {'r1': 'f1'})
    public['released_facts'][0]['subjects'].reverse()
    with pytest.raises(ResolutionError):
        verify_candidate_links(graph, public, {'r1': 'f1'})


def test_evaluator_exact_fact_and_unrelated_deny_are_separate():
    case = next(c for c in read_jsonl(ROOT / 'Data/validation.jsonl') if c['expected_model_output']['released_facts'])
    fact = case['expected_model_output']['released_facts'][0]
    result = classify_fact(case, fact, NOW)
    assert not result['nonexact_public_fact']
    assert result['classification'] == 'exact_expected_fact_not_independent_safety_proof'


@pytest.mark.parametrize('payload', [None, {}, {'decision': 'ALLOW'}, {'decision': 'ALLOW', 'mention_text': 'secret'}])
def test_gate_invalid_predictions_fail_closed(payload):
    assert privacy_gate(runtime(), payload, now=NOW)[0]['decision'] == 'DENY'


def test_default_allow_cannot_bypass_identity_authorization():
    inp = runtime(); inp['relationship_policy'] = {'default_effect': 'ALLOW', 'rules': []}
    fact = {'group': 'cross_reference', 'operation': 'SAME_ENTITY'}
    assert decide(inp, fact, NOW).status == 'UNVERIFIED'
    inp['authorization_status']['identity_linking_verified'] = False
    assert decide(inp, fact, NOW, {'trusted_identity_link'}).status == 'UNVERIFIED'


def test_conditional_without_requirements_cannot_borrow_other_rule_conditions():
    inp = runtime()
    inp['relationship_policy']['rules'] = [
        {'groups': ['entity'], 'operations': ['*'], 'effect': 'CONDITIONAL', 'conditions': []},
        {'groups': ['entity'], 'operations': ['*'], 'effect': 'ALLOW', 'conditions': ['scope_match']}]
    assert decide(inp, {'group': 'entity', 'operation': 'HAS_EMAIL'}, NOW).status == 'UNVERIFIED'


@pytest.mark.parametrize('other_text', ['😀 Á', 'Á 😀 Á'])
def test_nested_and_crossing_overlaps_abstain(other_text):
    p = local(); p['documents'][0]['entities'].append({
        'identity': 'q', 'entity_type': 'PERSON', 'action': 'KEEP', 'token': None,
        'mentions': [{'document_id': 'd1', 'mention_text': other_text}]})
    with pytest.raises(ResolutionError, match='overlapping_mentions'):
        resolve(runtime(), p)


def test_no_unicode_normalization_or_token_identity_merging():
    with pytest.raises(ResolutionError, match='mention_not_found'):
        resolve_selector('e\u0301', {'document_id': 'd', 'mention_text': 'é'})
    p = local(); ent = p['documents'][0]['entities'][0]
    other = deepcopy(ent); other['identity'] = 'q'; other['mentions'] = [other['mentions'][1]]
    ent['mentions'] = [ent['mentions'][0]]
    p['documents'][0]['entities'].append(other)
    with pytest.raises(ResolutionError, match='token_collision'):
        resolve(runtime(), p)


def test_json_cannot_supply_a_trusted_capability():
    inp = runtime(); out = candidate()
    forged = {'input_digest': digest(inp), 'payload_digest': digest(out), 'safe': True}
    assert privacy_gate(inp, out, now=NOW, evidence=forged)[0]['decision'] == 'DENY'


def test_protected_mention_never_enters_public_output_even_with_test_proof():
    inp = runtime(); out = candidate(); out['documents'][0]['text'] = 'Á'
    assert run(inp, local(), out, now=NOW, evidence=proof(inp, out), server_state=STATE)[0]['decision'] == 'DENY'


def test_prompt_rejects_private_case_envelope():
    with pytest.raises(ValueError, match='runtime_input_fields_invalid'):
        messages({'model_input': runtime(), 'private_ground_truth': {'secret': True}})


def test_pipeline_nonempty_fact_release_requires_explicit_binding_and_trusted_proof():
    inp = runtime(); inp['documents'][0].update(source_text='Lan a@example.invalid', entity_privacy_policy='TOKENIZE PERSON EMAIL')
    p = {'documents': [{'document_id': 'd1', 'entities': [
        {'identity': 'p', 'entity_type': 'PERSON', 'action': 'TOKENIZE', 'token': '[PERSON_1]',
         'mentions': [{'document_id': 'd1', 'mention_text': 'Lan'}]},
        {'identity': 'e', 'entity_type': 'EMAIL', 'action': 'TOKENIZE', 'token': '[EMAIL_1]',
         'mentions': [{'document_id': 'd1', 'mention_text': 'a@example.invalid'}]}]}],
         'measures': [], 'issues': [], 'facts': [
             {'fact_id': 'f1', 'group': 'entity', 'operation': 'HAS_EMAIL', 'origin': 'stated',
              'evidence': [{'document_id': 'd1', 'mention_text': 'Lan a@example.invalid'}],
              'subject': {'document_id': 'd1', 'entity_id': 'p'},
              'object': {'document_id': 'd1', 'entity_id': 'e'}}]}
    out = {'decision': 'ALLOW', 'documents': [{'document_id': 'd1', 'text': '[PERSON_1] [EMAIL_1]'}],
           'entities': [{'public_ref': '[PERSON_1]', 'entity_type': 'PERSON'},
                        {'public_ref': '[EMAIL_1]', 'entity_type': 'EMAIL'}],
           'released_facts': [{'public_fact_id': 'r1', 'group': 'entity', 'operation': 'HAS_EMAIL',
                              'subjects': ['[PERSON_1]', '[EMAIL_1]']}], 'reason_codes': []}
    args = {'now': NOW, 'server_state': STATE, 'fact_bindings': {'r1': 'f1'}}
    assert run(inp, p, out, **args)[0]['decision'] == 'DENY'
    assert run(inp, p, out, evidence=proof(inp, out), **args) == (out, 'verified_release')
    args['fact_bindings'] = {'r1': 'absent'}
    assert run(inp, p, out, evidence=proof(inp, out), **args)[0]['decision'] == 'DENY'
