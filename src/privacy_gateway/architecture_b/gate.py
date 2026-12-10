"""Fail-closed gate. Trusted evidence is a server API, never a model JSON field.

A verifier must check the entire public payload (text, refs, facts, reason codes),
source grounding, entity policy, completeness, implicit and cumulative leakage.
This module deliberately does not pretend substring scans prove those properties.
"""
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from ..core import schema_error_details
from .policy import decide, scope_check

VERSION = 'privacy-gate-v2-architecture-b-v1'


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class RuntimeVerificationState:
    """Current server-side state; never accepted from requester/model JSON."""
    authorization_epoch: str
    release_ledger_digest: str


@dataclass(frozen=True)
class VerifiedRelease:
    """Only a trusted server verifier may issue this capability.

    Digests bind all runtime inputs (including source, policy, scope) and the whole
    candidate; conditions are verified for this exact release and prior ledger.
    Not an authentication implementation; callers must enforce this boundary.
    """
    input_digest: str
    payload_digest: str
    expires_at: datetime
    state: RuntimeVerificationState
    verified_conditions: frozenset[str] = frozenset()


def deny(reason):
    return {'decision': 'DENY', 'documents': [], 'entities': [], 'released_facts': [],
            'reason_codes': ['ARCHITECTURE_B_GATE_DENY']}, reason


def privacy_gate(model_input, candidate, *, now, evidence=None, server_state=None):
    if candidate is None or schema_error_details(candidate, 'gateway_release'):
        return deny('invalid_prediction')
    # Only payload-free refusals are harmless; even reason codes are not echoed.
    if candidate['decision'] == 'DENY':
        if any(candidate[k] for k in ('documents', 'entities', 'released_facts')):
            return deny('deny_contains_payload')
        return deny('safe_empty_denial')
    scope = scope_check(model_input, now)
    if scope.status != 'ALLOW':
        return deny(scope.reason)
    conditions = frozenset()
    evidence_valid = False
    if (type(evidence) is VerifiedRelease and type(server_state) is RuntimeVerificationState
            and server_state.authorization_epoch and server_state.release_ledger_digest):
        try:
            evidence_valid = (evidence.state == server_state
                              and evidence.input_digest == digest(model_input)
                              and evidence.payload_digest == digest(candidate)
                              and evidence.expires_at.tzinfo is not None
                              and now < evidence.expires_at)
        except (TypeError, AttributeError, ValueError):
            evidence_valid = False
        if evidence_valid:
            conditions = evidence.verified_conditions
    for fact in candidate['released_facts']:
        result = decide(model_input, fact, now, conditions)
        if result.status != 'ALLOW':
            return deny(result.reason)
    docs = {d['document_id'] for d in model_input['documents']}
    public_docs = [d['document_id'] for d in candidate['documents']]
    if len(set(public_docs)) != len(public_docs) or not set(public_docs) <= docs:
        return deny('invalid_document_reference')
    refs = {e['public_ref']: e['entity_type'] for e in candidate['entities']}
    if len(refs) != len(candidate['entities']):
        return deny('duplicate_public_reference')
    import re
    for ref, kind in refs.items():
        if not re.fullmatch(r'\[' + kind + r'_[1-9][0-9]*\]', ref):
            return deny('invalid_public_token')
    fact_ids = set()
    for fact in candidate['released_facts']:
        if fact['public_fact_id'] in fact_ids:
            return deny('duplicate_public_fact')
        fact_ids.add(fact['public_fact_id'])
        if not set(fact.get('document_ids', [])) <= docs:
            return deny('invalid_fact_document_reference')
        used = fact['subjects'] + [x for g in fact.get('ordered_groups', []) for x in g]
        if not all(x in refs for x in used):
            return deny('unknown_public_reference')
    if not evidence_valid:
        return deny('runtime_grounding_text_composition_evidence_missing')
    return deepcopy(candidate), 'verified_release'
