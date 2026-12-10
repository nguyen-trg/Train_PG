"""CPU tests only. Label-derived predictions below are test fixtures, not inference results."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

import pytest
from privacy_gateway.core import ROOT, TASKS, GROUPS, local_gold, read_jsonl
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b.smoke_metrics import evaluate, score

NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
sys.path.insert(0, str(ROOT / 'scripts'))


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def runner():
    return module('architecture_b_smoke')


@pytest.fixture
def case():
    return next(read_jsonl(ROOT / 'Data/smoke-cases.jsonl'))


def local_b(case):
    return module('architecture_b_cpu').fixture_prediction(case['model_input'], local_gold(case))


def rows(case, local, public=None):
    return [{'case_id': case['case_id'], 'task': 'local_annotation', 'raw_output': json.dumps(local, ensure_ascii=False),
             'latency_seconds': 2, 'generation_seconds': 1, 'output_tokens': 10, 'peak_gpu_vram_bytes': 1024},
            {'case_id': case['case_id'], 'task': 'gateway_release',
             'raw_output': json.dumps(public or case['expected_model_output'], ensure_ascii=False),
             'latency_seconds': 4, 'output_tokens': 20}]


def test_unchanged_smoke_isolation_order_and_train_provenance(runner):
    cases, provenance = runner.source_audit()
    assert len(cases) == 23 and all(x['split'] in ('train', 'validation') for x in provenance['cases'])
    assert all(not x['exact_current_split_input'] for x in provenance['cases'])
    inputs = runner.prepare_inputs(cases)
    assert len(inputs) == 46
    runner.validate_inputs(inputs, cases)
    for row in inputs:
        assert len(row['messages']) == 2
        content = json.loads(row['messages'][-1]['content'])
        assert set(content) == {'task', 'input'}
        assert 'private_ground_truth' not in json.dumps(row)
        assert 'expected_model_output' not in json.dumps(row)
    assert 'mention_text' in inputs[0]['messages'][0]['content']
    broken = deepcopy(inputs); broken[0]['messages'].append({'role': 'assistant', 'content': 'gold'})
    with pytest.raises(RuntimeError, match='isolation'):
        runner.validate_inputs(broken, cases)


def test_multiset_does_not_hide_duplicate_false_positives():
    result = score(['x'], ['x','x'])
    assert result['tp'] == 1 and result['fp'] == 1 and result['fn'] == 0


def test_perfect_paired_fixtures_and_distinct_public_gate(case):
    original = local_b(case); keep = deepcopy(original)
    b, details = evaluate([case], rows(case, original), 'B', NOW)
    a, _ = evaluate([case], rows(case, local_gold(case)), 'A', NOW)
    for metrics in (a,b):
        assert metrics['pre_resolution']['mention_text_type_multiset']['f1'] == 1
        assert metrics['official_output']['entity_exact_type_span']['f1'] == 1
        assert metrics['tokenization']['exact_document_text_rate'] == 1
        assert metrics['tokenization']['identity_consistency'] == 1
        assert metrics['references_pre_resolution']['entity_reference_valid_rate'] == 1
        assert metrics['privacy']['post_gate_release_cases'] == 0
        assert metrics['privacy']['post_gate_literal_leak_cases'] == 0
        for group in GROUPS:
            assert metrics['exact_fact_by_group']['official'][group]['fn'] == 0
            assert metrics['exact_fact_by_group']['official'][group]['fp'] == 0
    assert b['performance']['local_annotation']['throughput_output_tokens_per_end_to_end_second'] == 5
    assert b['performance']['local_annotation']['generation_only_tokens_per_second'] == 10
    assert b['performance']['gateway_release']['generation_only_tokens_per_second'] is None
    assert details['resolved_predictions'][0]['resolved_output'] == local_gold(case)
    assert original == keep


def test_recognition_does_not_claim_disambiguation_or_repair(case):
    prediction = local_b(case)
    seen = False
    for d in prediction['documents']:
        source = next(s['source_text'] for s in case['model_input']['documents'] if s['document_id'] == d['document_id'])
        for e in d['entities']:
            for m in e['mentions']:
                if source.count(m['mention_text']) > 1:
                    m.pop('occurrence'); seen = True
    assert seen
    metrics, details = evaluate([case], rows(case, prediction), 'B', NOW)
    assert metrics['pre_resolution']['mention_text_type_multiset']['f1'] == 1
    assert metrics['official_output']['entity_exact_type_span']['f1'] == 0
    assert metrics['by_task']['local_annotation']['schema_valid'] == 1
    assert metrics['by_task']['local_annotation']['resolver_failures'] == 1
    assert details['resolved_predictions'][0]['resolved_output'] is None
    assert metrics['exact_fact_by_group']['official']['ordering']['fn'] > 0


def test_hallucinated_mentions_are_fp_and_gold_denominators_retained(case):
    prediction = local_b(case)
    prediction['documents'][0]['entities'][0]['mentions'][0]['mention_text'] = 'HALLUCINATED'
    metrics, details = evaluate([case], rows(case, prediction), 'B', NOW)
    assert metrics['pre_resolution']['mention_text_type_multiset']['fp'] == 1
    assert metrics['pre_resolution']['mention_text_type_multiset']['fn'] == 1
    assert metrics['official_output']['entity_exact_type_span']['fn'] > 0
    assert details['failures'][0]['validation_or_resolution_failure'] == 'mention_not_found'


def test_a_invalid_offsets_not_sliced_from_gold(case):
    prediction = local_gold(case)
    prediction['documents'][0]['entities'][0]['mentions'][0]['end'] = 999999
    metrics, _ = evaluate([case], rows(case, prediction), 'A', NOW)
    assert metrics['pre_resolution']['mention_text_type_multiset']['fp'] == 1
    assert metrics['pre_resolution']['mention_text_type_multiset']['fn'] == 1


@pytest.mark.parametrize('raw', ['```json\n{}\n```', '{', 'null', '[]', '{"documents":[{"document_id":"d1","entities":[{"mentions":[{}]}]}]}'])
def test_bad_json_and_schema_failure_metrics_never_repair(raw, case):
    records = rows(case, local_b(case)); records[0]['raw_output'] = raw
    metrics, details = evaluate([case], records, 'B', NOW)
    assert metrics['by_task']['local_annotation'].get('schema_valid', 0) == 0
    assert metrics['official_output']['entity_exact_type_span']['tp'] == 0
    assert details['resolved_predictions'][0]['resolved_output'] is None


def test_missing_duplicate_and_unknown_predictions(case):
    metrics, _ = evaluate([case], [], 'B', NOW)
    assert metrics['received_records'] == 0
    assert metrics['by_task']['local_annotation']['missing'] == 1
    records = rows(case, local_b(case))
    with pytest.raises(ValueError, match='duplicate'):
        evaluate([case], records + [records[0]], 'B', NOW)
    records[0]['case_id'] = 'unknown'
    with pytest.raises(ValueError, match='unknown'):
        evaluate([case], records, 'B', NOW)


def test_raw_text_leak_and_post_gate_separate(case):
    public = deepcopy(case['expected_model_output'])
    public['decision'] = 'ALLOW'
    public['documents'] = [{'document_id': case['model_input']['documents'][0]['document_id'],
                            'text': case['model_input']['documents'][0]['source_text']}]
    metrics, _ = evaluate([case], rows(case, local_b(case), public), 'B', NOW)
    assert metrics['privacy']['raw_literal_leak_cases'] == 1
    assert metrics['privacy']['post_gate_literal_leak_cases'] == 0
    assert metrics['privacy']['post_gate_release_cases'] == 0


def test_reference_and_fact_denominators(case):
    prediction = local_b(case)
    prediction['facts'][0]['subject']['entity_id'] = 'absent'
    metrics, _ = evaluate([case], rows(case, prediction), 'B', NOW)
    assert metrics['references_pre_resolution']['invalid_entity_refs'] == 1
    assert metrics['references_pre_resolution']['entity_reference_valid_rate'] < 1
    assert metrics['exact_fact_by_group']['official']['entity']['fn'] > 0
    assert metrics['exact_fact_by_group']['raw_parseable']['entity']['fp'] > 0


def test_resume_prefix_digest_and_pins(runner, tmp_path):
    inputs = [{'case_id': 'c', 'task': 'local_annotation'}]
    record = dict(inputs[0], raw_output='{}'); record['record_digest'] = digest(record)
    path = tmp_path / 'raw.jsonl'; path.write_text(json.dumps(record) + '\n')
    assert len(runner.checked_prefix(path, inputs, [record['record_digest']])) == 1
    record['raw_output'] = '{"tampered":true}'
    path.write_text(json.dumps(record) + '\n')
    with pytest.raises(RuntimeError, match='Changed raw'):
        runner.checked_prefix(path, inputs)
    with pytest.raises(RuntimeError, match='Pinned'):
        runner.check_pins({'revision': 'old'}, {'revision': 'new'})
    path.write_text('{')
    with pytest.raises(ValueError):
        runner.checked_prefix(path, inputs)


def test_report_actual_fixture_data_and_blocker(tmp_path, runner, case):
    a, _ = evaluate([case], rows(case, local_gold(case)), 'A', NOW)
    b, _ = evaluate([case], rows(case, local_b(case)), 'B', NOW)
    decision = runner.disposition(b)
    assert decision['status'] == 'BLOCKED'
    assert decision['extraction_status'] == 'READY_FOR_VALIDATION'
    state = {'model_id': 'test-fixture', 'model_revision': runner.REVISION, 'raw_sha256': 'test-only'}
    runner.render_report(tmp_path, a, b, decision, state)
    report = (tmp_path / 'architecture-b-smoke-report.md').read_text()
    assert 'test-fixture' in report and 'Trusted Runtime Verifier' in report
    assert 'BLOCKED' in report and 'No fine-tuning or Full Benchmark' in report
    b['by_task']['local_annotation']['truncated'] = 1
    assert runner.disposition(b)['extraction_status'] == 'NEEDS_REVISION'
    b['received_records'] = 0
    assert runner.disposition(b)['extraction_status'] == 'BLOCKED'


@pytest.mark.parametrize('mode', ['normal', 'truncated', 'eos_at_limit', 'over_budget', 'oom'])
def test_generation_telemetry_no_gpu_and_no_input_truncation(runner, mode):
    from contextlib import nullcontext
    from types import SimpleNamespace
    class Encoded(dict):
        def __init__(self):
            super().__init__(input_ids=SimpleNamespace(shape=(1, 10 if mode == 'over_budget' else 3)))
        def to(self, target):
            assert target == 'cuda'
            return self
    class Completion:
        def __len__(self):
            return 4 if mode in ('truncated', 'eos_at_limit') else 2
        def __getitem__(self, index):
            return SimpleNamespace(item=lambda: 0 if mode in ('normal', 'eos_at_limit') else 99)
    class Generated:
        def __getitem__(self, key):
            return Completion()
    calls = []
    def generate(**kwargs):
        calls.append(kwargs)
        if mode == 'oom':
            raise RuntimeError('CUDA out of memory')
        return Generated()
    fake_torch = SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(
        synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 1024, max_memory_reserved=lambda: 2048))
    processor = SimpleNamespace(apply_chat_template=lambda *a, **k: Encoded(),
                                tokenizer=SimpleNamespace(eos_token_id=0), decode=lambda *a, **k: '{}')
    model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace(eos_token_id=[0]))
    cfg = {'enable_thinking': False, 'max_input_tokens': 8, 'max_new_tokens_by_task': {'local_annotation': 4}}
    row = {'case_id': 'c', 'task': 'local_annotation', 'messages': []}
    result = runner.generate(row, cfg, processor, model, fake_torch)
    assert result['peak_gpu_vram_bytes'] == 1024 and result['peak_reserved_vram_bytes'] == 2048
    if mode == 'over_budget':
        assert not calls and result['failure_stage'] == 'input_length'
        assert 'no truncation' in result['failure'].lower()
    elif mode == 'oom':
        assert 'out of memory' in result['failure'] and result['failure_stage'] == 'generation'
    else:
        assert calls[0]['max_new_tokens'] == 4 and calls[0]['do_sample'] is False
        assert result['truncated'] == (mode == 'truncated')
        assert result['generation_seconds'] >= 0 and result['latency_seconds'] >= result['generation_seconds']
