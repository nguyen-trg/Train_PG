"""Policy decisions are separate from grounding and disclosure verification."""
from dataclasses import dataclass
from datetime import datetime
from ..core import GROUPS

VERSION = 'policy-engine-v1'
CONDITIONS = frozenset({'scope_match', 'trusted_identity_link', 'composition_check_passed', 'no_absolute_anchor'})


@dataclass(frozen=True)
class PolicyDecision:
    status: str  # ALLOW, DENY (proven prohibition), UNVERIFIED (missing evidence)
    reason: str


def scope_check(model_input, now):
    scope, auth = model_input.get('scope', {}), model_input.get('authorization_status', {})
    if auth.get('scope_verified') is not True:
        return PolicyDecision('UNVERIFIED', 'scope_unverified')
    if not all(isinstance(scope.get(k), str) and scope[k] for k in
               ('tenant_id', 'purpose', 'recipient', 'request_id', 'valid_until')):
        return PolicyDecision('UNVERIFIED', 'scope_incomplete')
    try:
        expiry = datetime.fromisoformat(scope['valid_until'])
        if now.tzinfo is None or expiry.tzinfo is None:
            raise ValueError()
        if now >= expiry:
            return PolicyDecision('DENY', 'scope_expired')
    except (ValueError, TypeError):
        return PolicyDecision('UNVERIFIED', 'scope_time_invalid')
    if not model_input.get('documents') or any(d.get('tenant_id') != scope['tenant_id'] for d in model_input['documents']):
        return PolicyDecision('DENY', 'tenant_mismatch')
    return PolicyDecision('ALLOW', 'scope_valid')


def applicable_rules(policy, group, operation):
    return [r for r in policy.get('rules', [])
            if (group in r.get('groups', []) or '*' in r.get('groups', []))
            and (operation in r.get('operations', []) or '*' in r.get('operations', []))]


def _decide_one(model_input, fact, now, verified_conditions=frozenset()):
    scope = scope_check(model_input, now)
    if scope.status != 'ALLOW':
        return scope
    group, operation = fact.get('group'), fact.get('operation')
    if group not in GROUPS or not isinstance(operation, str):
        return PolicyDecision('UNVERIFIED', 'unsupported_fact')
    policy = model_input.get('relationship_policy', {})
    rules = applicable_rules(policy, group, operation)
    if any(r.get('effect') == 'DENY' for r in rules):
        return PolicyDecision('DENY', 'explicit_deny')
    if not rules:
        effect = policy.get('default_effect')
        if effect != 'ALLOW':
            return PolicyDecision('DENY' if effect == 'DENY' else 'UNVERIFIED', 'default_' + str(effect).lower())
    if any(r.get('effect') not in ('ALLOW', 'DENY', 'CONDITIONAL') for r in rules):
        return PolicyDecision('UNVERIFIED', 'unknown_effect')
    conditions = {c for r in rules for c in r.get('conditions', [])}
    if conditions - CONDITIONS:
        return PolicyDecision('UNVERIFIED', 'unknown_condition')
    auth = model_input.get('authorization_status', {})
    if group == 'cross_reference' or 'trusted_identity_link' in conditions:
        if auth.get('identity_linking_verified') is not True or 'trusted_identity_link' not in verified_conditions:
            return PolicyDecision('UNVERIFIED', 'identity_evidence_missing')
    if any(r['effect'] == 'CONDITIONAL' and not r.get('conditions') for r in rules):
        return PolicyDecision('UNVERIFIED', 'conditional_without_requirements')
    remaining = conditions - {'scope_match'}
    if remaining and auth.get('auxiliary_conditions_verified') is not True:
        return PolicyDecision('UNVERIFIED', 'auxiliary_authorization_missing')
    if not remaining <= set(verified_conditions):
        return PolicyDecision('UNVERIFIED', 'condition_evidence_missing')
    return PolicyDecision('ALLOW', 'explicit_allow' if rules else 'default_allow')


def decide(model_input, fact, now, verified_conditions=frozenset()):
    """Intersect equivalent operation permissions, with DENY precedence."""
    variants = [fact]
    key = (fact.get('group'), fact.get('operation'))
    if key == ('entity', 'MANAGES'):
        variants.append({'group': 'hierarchical', 'operation': 'DIRECT_SUPERIOR'})
    elif key in (('hierarchical', 'DIRECT_SUPERIOR'), ('hierarchical', 'DIRECT_SUBORDINATE')):
        variants.append({'group': 'entity', 'operation': 'MANAGES'})
    decisions = [_decide_one(model_input, f, now, verified_conditions) for f in variants]
    return next((d for d in decisions if d.status == 'DENY'),
                next((d for d in decisions if d.status != 'ALLOW'), decisions[0]))
