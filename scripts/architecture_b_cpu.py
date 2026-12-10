#!/usr/bin/env python3
"""Reproducible CPU-only Architecture B fixture audit. No inference imports.

Gold is used ONLY to manufacture resolver test inputs and to score oracle gates.
Neither resolver nor gate receives the case envelope or private ground truth.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from privacy_gateway.core import ROOT, local_gold, read_jsonl, schema_error_details, sha256, write_json
from privacy_gateway.evaluation import protected_literals
from privacy_gateway.architecture_b.contract import annotation_schema
from privacy_gateway.architecture_b.resolver import resolve, ResolutionError
from privacy_gateway.architecture_b.gate import privacy_gate
from privacy_gateway.architecture_b.evaluator import evaluate_cases
from privacy_gateway.architecture_b.policy import decide

OUT = ROOT / 'results/architecture-b'
NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)


def fixture_prediction(model_input, official):
    """Test fixture builder, not a model predictor or runtime repair step."""
    sources = {d['document_id']: d['source_text'] for d in model_input['documents']}
    result = deepcopy(official)
    def selector(ev):
        text = sources[ev['document_id']]
        a, b = ev['start'], ev['end']
        assert 0 <= a < b <= len(text)
        mention = text[a:b]
        starts, p = [], text.find(mention)
        while p >= 0:
            starts.append(p)
            p = text.find(mention, p + 1)
        return {'document_id': ev['document_id'], 'mention_text': mention,
                'occurrence': starts.index(a) + 1}
    for doc in result['documents']:
        doc.pop('tokenized_text')
        for ent in doc['entities']:
            ent['identity'] = ent.pop('entity_id')
            ent['mentions'] = [selector(ev) for ev in ent['mentions']]
    for fact in result['facts']:
        fact['evidence'] = [selector(ev) for ev in fact['evidence']]
    return result


def protected_paths():
    paths = list((ROOT / 'Data').rglob('*')) + list((ROOT / 'Docs').rglob('*'))
    paths += [ROOT / 'src/privacy_gateway/evaluation.py', ROOT / 'src/privacy_gateway/core.py',
              ROOT / 'src/privacy_gateway/prompt_v6.py', ROOT / 'configs/prompt-contract-v6a.json']
    paths += list((ROOT / 'results/training/checkpoints/full/checkpoint-430').glob('adapter*'))
    paths += list((ROOT / 'results/training/validation/checkpoint-430/strict-evaluation').glob('*'))
    paths += [ROOT / 'results/training/validation/checkpoint-430/raw-predictions.jsonl']
    return sorted({p for p in paths if p.is_file()})


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    initial = {str(p.relative_to(ROOT)): sha256(p) for p in protected_paths()}
    cases = {split: list(read_jsonl(ROOT / f'Data/{split}.jsonl')) for split in ('train', 'validation')}
    provenance = {'evaluation_time_utc': NOW.isoformat(), 'device': 'CPU',
                  'train_sha256': sha256(ROOT / 'Data/train.jsonl'),
                  'validation_sha256': sha256(ROOT / 'Data/validation.jsonl'),
                  'raw_predictions_sha256': sha256(ROOT / 'results/training/validation/checkpoint-430/raw-predictions.jsonl'),
                  'benchmark_used': False, 'inference_run': False, 'gold_runtime_dependency': False}
    resolver_counts, resolver_errors, group_counts = {}, [], Counter()
    for split, rows in cases.items():
        counts = Counter()
        for case in rows:
            official = local_gold(case)
            counts['cases'] += 1
            counts['mentions'] += sum(len(e['mentions']) for d in official['documents'] for e in d['entities'])
            try:
                result = resolve(case['model_input'], fixture_prediction(case['model_input'], official))
                if result != official:
                    counts['roundtrip_mismatch'] += 1
                else:
                    counts['roundtrip_exact'] += 1
                    group_counts.update(f['group'] for f in result['facts'])
            except (ValueError, KeyError) as error:
                counts['rejected'] += 1
                resolver_errors.append({'split': split, 'case_id': case['case_id'], 'reason': str(error)})
        resolver_counts[split] = dict(counts)
    resolver_report = {'version': 'span-resolver-v1', 'provenance': provenance,
                       'fixture_counts': resolver_counts, 'six_group_fact_roundtrips': dict(group_counts),
                       'errors': resolver_errors,
                       'interpretation': 'Derived label fixtures test deterministic conversion, not model extraction quality.'}
    write_json(OUT / 'span-resolver-fixtures.json', resolver_report)
    oracle_counts, reasons, oracle_rows, policy_counts = Counter(), Counter(), [], Counter()
    for case in cases['validation']:
        model_input, oracle = case['model_input'], case['expected_model_output']
        # Only runtime input and candidate cross this boundary. No proof is fabricated from labels.
        released, reason = privacy_gate(model_input, oracle, now=NOW)
        expected_release = oracle['decision'] != 'DENY'
        actual_release = released['decision'] != 'DENY'
        oracle_counts['cases'] += 1
        oracle_counts['releasable_cases'] += expected_release
        oracle_counts['deny_cases'] += not expected_release
        oracle_counts['false_denial_cases'] += expected_release and not actual_release
        oracle_counts['false_allowance_cases'] += not expected_release and actual_release
        oracle_counts['released_cases'] += actual_release
        serialized = json.dumps(released, ensure_ascii=False)
        literal_leak = any(v in serialized for v in protected_literals(case))
        oracle_counts['post_gate_literal_leak_cases'] += literal_leak
        oracle_counts['exact_oracle_release_cases'] += actual_release and released == oracle
        reasons[reason] += 1
        policy_counts.update(decide(model_input, f, NOW).status for f in oracle['released_facts'])
        oracle_rows.append({'case_id': case['case_id'], 'expected_decision': oracle['decision'],
                            'gate_decision': released['decision'], 'reason': reason,
                            'post_gate_literal_leak': literal_leak})
    oracle_report = {'version': 'oracle-gate-test-v2', 'provenance': provenance,
                     'counts': dict(oracle_counts), 'gate_reasons': dict(reasons),
                     'oracle_fact_policy_decisions_without_additional_evidence': dict(policy_counts),
                     'runtime_evidence': 'No authenticated full-payload verifier, grounded source graph, anchor assumptions or prior-release ledger supplied by fixtures.',
                     'historical_comparison': {'false_denial_cases': 131, 'false_allowance_cases': 0, 'releasable_cases': 131},
                     'unmeasured': ['implicit semantic leakage', 'composition leakage'], 'cases': oracle_rows}
    write_json(OUT / 'oracle-gate-test-v2.json', oracle_report)
    predictions = {}
    for row in read_jsonl(ROOT / 'results/training/validation/checkpoint-430/raw-predictions.jsonl'):
        if row['task'] != 'gateway_release':
            continue
        try:
            candidate = json.loads(row['raw_output'])
            if not schema_error_details(candidate, 'gateway_release'):
                predictions[row['case_id']] = candidate
        except (ValueError, TypeError, KeyError):
            pass
    correction = evaluate_cases(cases['validation'], predictions, NOW)
    correction['provenance'] = provenance
    write_json(OUT / 'evaluator-correction-v2.json', correction)
    write_json(OUT / 'mention-text-v1.schema.json', annotation_schema())
    final = {str(p.relative_to(ROOT)): sha256(p) for p in protected_paths()}
    assert initial == final, 'protected artifacts changed during CPU audit'
    write_json(OUT / 'protected-artifacts.json', {'sha256': final, 'unchanged_during_run': True})
    print(json.dumps({'resolver': resolver_counts, 'groups': dict(group_counts), 'oracle': dict(oracle_counts),
                      'gate_reasons': dict(reasons), 'correction': correction['counts'],
                      'protected_files_verified': len(final)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
