"""CPU integration entry point; local annotation is never a public return field."""
import json
from .resolver import resolve, ResolutionError, require
from .gate import privacy_gate, deny

VERSION = 'architecture-b-pipeline-v1'


def run(model_input, local_prediction, public_candidate, *, now, evidence=None, server_state=None, fact_bindings=None):
    try:
        resolved = resolve(model_input, local_prediction)
        from .projection import verify_candidate_links
        verify_candidate_links(resolved, public_candidate, fact_bindings or {})
        sources = {d['document_id']: d['source_text'] for d in model_input['documents']}
        serialized = json.dumps(public_candidate, ensure_ascii=False)
        for doc in resolved['documents']:
            for entity in doc['entities']:
                if entity['action'] == 'TOKENIZE':
                    for mention in entity['mentions']:
                        literal = sources[doc['document_id']][mention['start']:mention['end']]
                        require(literal not in serialized, 'protected_mention_in_public_candidate')
    except (ResolutionError, ValueError, KeyError, TypeError):
        return deny('local_annotation_unresolved')
    return privacy_gate(model_input, public_candidate, now=now, evidence=evidence, server_state=server_state)
