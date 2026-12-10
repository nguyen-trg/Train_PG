from scripts.failure_audit import matching, multiset_tp, reference_errors


def test_matching_is_one_to_one():
    assert matching([1, 1], [1], lambda a, b: a == b) == 1


def test_multiset_does_not_reuse_a_fact():
    assert multiset_tp(["entity", "entity"], ["entity"]) == 1


def test_references_use_prediction_tables_only():
    docs = [{"document_id": "d1", "entities": [{"entity_id": "P1"}]}]
    facts = [{"subject": {"document_id": "d1", "entity_id": "P1"},
              "object": {"document_id": "d1", "entity_id": "MISSING"},
              "measures": ["m1", "missing"]}]
    result = reference_errors(facts, docs, [{"measure_id": "m1"}])
    assert result["entity_refs"] == 2
    assert result["unresolved_entity_refs"] == 1
    assert result["measure_refs"] == 2
    assert result["unresolved_measure_refs"] == 1
