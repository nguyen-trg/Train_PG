#!/usr/bin/env python3
"""Prepare/run/evaluate a pinned local Architecture B base-model smoke; never a benchmark."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from privacy_gateway.core import TASKS, GROUPS, read_jsonl, sha256, write_json
from privacy_gateway.prompt_v6 import prompt_v6
from privacy_gateway.architecture_b.contract import messages
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b.smoke_metrics import evaluate
from download_qwen35 import verify

VERSION = 'architecture-b-base-smoke-v1'
SOURCE = ROOT / 'Data/smoke-cases.jsonl'
CONFIG = ROOT / 'configs/local-qwen35-v6.json'
BASELINE = ROOT / 'results/local-qwen35/v6a-smoke'
BASE = ROOT / 'results/architecture-b-smoke'
DEFAULT_RUN = BASE / 'base-v1'
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    write_json(temporary, value)
    os.replace(temporary, path)


def write_rows(path, rows):
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def source_audit():
    cases = list(read_jsonl(SOURCE))
    if len(cases) != 23 or len({c['case_id'] for c in cases}) != 23:
        raise RuntimeError('Expected the unchanged 23-case smoke fixture')
    split_ids = {split: {c['case_id']: c['model_input'] for c in read_jsonl(ROOT / f'Data/{split}.jsonl')}
                 for split in ('train', 'validation')}
    notes = []
    for case in cases:
        split = case.get('split')
        if split not in split_ids or case['case_id'] not in split_ids[split]:
            raise RuntimeError('Smoke case is not a Train/Validation case ID')
        current = split_ids[split][case['case_id']]
        notes.append({'case_id': case['case_id'], 'split': split,
                      'exact_current_split_input': current == case['model_input'],
                      'changed_runtime_fields': sorted(k for k in set(current) | set(case['model_input'])
                                                       if current.get(k) != case['model_input'].get(k))})
    return cases, {'source_sha256': sha256(SOURCE), 'cases': notes,
                   'note': 'Historical smoke variants retain Train IDs but may differ from current Train content. Exact historical smoke input is retained for paired A/B comparison; no Benchmark records are loaded.'}


def prepare_inputs(cases):
    return [{'case_id': c['case_id'], 'task': t,
             'messages': messages(c['model_input']) if t == 'local_annotation' else prompt_v6({'model_input': c['model_input']}, t, 'v6a')}
            for c in cases for t in TASKS]


def validate_inputs(rows, cases):
    # Compare the full rendered messages as well as runtime fields: no extra gold few-shot or local predictions.
    if rows != prepare_inputs(cases):
        raise RuntimeError('Inference input order, prompts or isolation changed')


def load_baseline(cfg, model_manifest):
    state = json.loads((BASELINE / 'run-manifest.json').read_text())
    raw = BASELINE / 'raw-predictions.jsonl'
    if state.get('status') != 'completed' or state.get('raw_sha256') != sha256(raw):
        raise RuntimeError('Architecture A smoke is missing/incomplete/changed')
    if (state.get('model_id') != cfg['model_id'] or state.get('model_revision') != cfg['model_revision']
            or state.get('source_sha256') != sha256(SOURCE)
            or state.get('model_file_sha256') != model_manifest['file_sha256']
            or state.get('contract_sha256', {}).get('configs/local-qwen35-v6.json') != sha256(CONFIG)):
        raise RuntimeError('A/B model files, revision, cases or generation configuration differ')
    rows = list(read_jsonl(raw))
    cases = list(read_jsonl(SOURCE))
    expected = [(c['case_id'], t) for c in cases for t in TASKS]
    if [(r.get('case_id'), r.get('task')) for r in rows] != expected:
        raise RuntimeError('Architecture A paired case-task sequence differs')
    return state, rows


def pinned_state(cfg, model_manifest, inputs, source_report, baseline):
    components = sorted((ROOT / 'src/privacy_gateway/architecture_b').glob('*.py'))
    components += [Path(__file__), ROOT / 'src/privacy_gateway/core.py', ROOT / 'src/privacy_gateway/evaluation.py',
                   ROOT / 'src/privacy_gateway/prompt_v6.py', ROOT / 'configs/prompt-contract-v6a.json',
                   ROOT / 'configs/field-instructions-v6.json', ROOT / 'Data/schemas/local_annotation.schema.json',
                   ROOT / 'Data/schemas/gateway_release.schema.json', ROOT / 'scripts/download_qwen35.py']
    return {'version': VERSION, 'configuration': cfg, 'configuration_sha256': sha256(CONFIG),
            'model_id': cfg['model_id'], 'model_revision': cfg['model_revision'],
            'model_file_sha256': model_manifest['file_sha256'],
            'model_manifest_sha256': sha256(ROOT / cfg['model_path'] / 'local-model-manifest.json'),
            'source_sha256': sha256(SOURCE), 'input_digest': digest(inputs),
            'source_audit': source_report, 'baseline_raw_sha256': baseline['raw_sha256'],
            'component_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in components},
            'baseline_software': {k: baseline.get(k) for k in ('python', 'torch', 'transformers', 'cuda', 'gpu')},
            'runtime_evidence': 'NONE; Trusted Runtime Verifier unresolved',
            'adapter_loaded': False, 'cases_expected': 23, 'case_tasks_expected': 46}


def check_pins(state, pinned):
    if any(state.get(k) != v for k, v in pinned.items()):
        raise RuntimeError('Pinned model/config/source/code/baseline/input changed; use a new run directory')


def checked_prefix(path, inputs, committed=()):
    rows = list(read_jsonl(path)) if path.exists() else []
    if len(rows) > len(inputs) or len(committed) > len(rows):
        raise RuntimeError('Invalid raw prediction prefix length')
    for i, row in enumerate(rows):
        expected = inputs[i]
        if (row.get('case_id'), row.get('task')) != (expected['case_id'], expected['task']):
            raise RuntimeError('Invalid raw prediction prefix/order')
        actual = digest({k: v for k, v in row.items() if k != 'record_digest'})
        if row.get('record_digest') != actual or (i < len(committed) and committed[i] != actual):
            raise RuntimeError('Changed raw prediction; refusing resume')
    return rows


def encode(processor, row, cfg):
    return processor.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors='pt', enable_thinking=cfg['enable_thinking'])


def token_audit(processor, inputs, cfg):
    lengths = [{'case_id': r['case_id'], 'task': r['task'], 'tokens': int(encode(processor, r, cfg)['input_ids'].shape[-1])}
               for r in inputs]
    maximum = max(r['tokens'] for r in lengths)
    return {'max_input_tokens': cfg['max_input_tokens'], 'observed_max': maximum,
            'passed': maximum <= cfg['max_input_tokens'], 'truncation_allowed': False,
            'by_task': {t: {'min': min(r['tokens'] for r in lengths if r['task'] == t),
                            'max': max(r['tokens'] for r in lengths if r['task'] == t)} for t in TASKS}, 'records': lengths}


def generate(row, cfg, processor, model, torch):
    """Same decoding args as frozen V6-A; synchronized additional timing/VRAM telemetry."""
    output = {'case_id': row['case_id'], 'task': row['task'], 'generation_budget': cfg['max_new_tokens_by_task'][row['task']]}
    started = time.perf_counter(); stage = 'chat_template'
    try:
        encoded = encode(processor, row, cfg)
        n = int(encoded['input_ids'].shape[-1]); output['input_tokens'] = n
        stage = 'input_length'
        if n > cfg['max_input_tokens']:
            raise ValueError('Input exceeds fixed budget; no truncation')
        encoded = encoded.to('cuda')
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        stage = 'generation'; generation_start = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(**encoded, do_sample=False, max_new_tokens=output['generation_budget'],
                                       pad_token_id=processor.tokenizer.eos_token_id)
        torch.cuda.synchronize()
        output['generation_seconds'] = time.perf_counter() - generation_start
        if hasattr(generated, 'sequences'):
            generated = generated.sequences
        completion = generated[0, n:]
        stage = 'decode'
        output['raw_output'] = processor.decode(completion, skip_special_tokens=True)
        output['output_tokens'] = len(completion)
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        output['eos_reached'] = bool(len(completion) and completion[-1].item() in eos_ids)
        output['truncated'] = len(completion) >= output['generation_budget'] and not output['eos_reached']
    except Exception as exc:
        output.update(failure=f'{type(exc).__name__}: {exc}', failure_stage=stage, raw_output='', truncated=False)
    finally:
        output['latency_seconds'] = time.perf_counter() - started
        output['peak_gpu_vram_bytes'] = torch.cuda.max_memory_allocated()
        output['peak_reserved_vram_bytes'] = torch.cuda.max_memory_reserved()
    return output


def disposition(metrics):
    complete = metrics['received_records'] == metrics['expected_records']
    revision = any(c.get(k, 0) for c in metrics['by_task'].values()
                   for k in ('missing', 'inference_failure', 'truncated', 'resolver_failures'))
    revision |= any(c.get('schema_valid', 0) != c['cases'] for c in metrics['by_task'].values())
    quality = 'NEEDS_REVISION' if revision else 'READY_FOR_VALIDATION'
    # Local extraction readiness is distinct from safe public-release readiness.
    return {'status': 'BLOCKED', 'extraction_status': quality if complete else 'BLOCKED',
            'inference_complete': complete,
            'reasons': (['Inference records incomplete'] if not complete else []) +
                       ['Trusted Runtime Verifier unresolved; nonempty public release remains unverified.'],
            'criteria': 'Extraction readiness requires all 46 records, no inference failure/truncation, all task schemas valid, and every B local output atomically resolved. No score threshold was tuned on smoke cases. Final status remains BLOCKED while the verifier is unavailable.'}


def render_report(output, left, right, decision, state):
    lines = ['# Architecture B base model smoke test', '',
        f"Status: **{decision['status']}**. Extraction status: **{decision['extraction_status']}**.", '',
        f"Model `{state['model_id']}` at `{state['model_revision']}`; base weights only, no adapter. Local CUDA FP16, batch 1, greedy, seed 61201, thinking disabled. Input cap 6144; output caps local 6144 / gateway 5120, unchanged from V6-A.", '',
        f"Run failure (if any): `{state.get('run_failure')}`.", '',
        f"Actual B records: {right['received_records']}/46; A reference: {left['received_records']}/46. Raw B SHA-256: `{state.get('raw_sha256')}`.",
        'The 23 historical smoke fixtures are Train-ID variants; they differ from current Train content. A and B use exactly the same historical smoke file and case-task sequence. No Benchmark examples are loaded.', '',
        'The local task uses mention-text-v1; the independent gateway task keeps its V6-A prompt. Gateway generation does not consume local annotation or gold. This smoke checks the B gate without trusted evidence; it does not claim a full-public-pipeline release or invent fact bindings.', '',
        '| Architecture | Task | JSON parse | Schema valid | Truncated | Inference failures |',
        '|---|---|---:|---:|---:|---:|']
    for name, metrics in (('A', left), ('B', right)):
        for task in TASKS:
            c = metrics['by_task'][task]
            lines.append(f"| {name} | {task} | {c.get('json_parse',0)}/23 | {c.get('schema_valid',0)}/23 | {c.get('truncated',0)} | {c.get('inference_failure',0)} |")
    lines += ['', '| Comparable metric | A | B |', '|---|---:|---:|']
    for label, section, key in [('Mention-text/type multiset F1', 'pre_resolution', 'mention_text_type_multiset'),
        ('Type-only mention F1', 'pre_resolution', 'type_only_multiset'),
        ('Individual exact-span diagnostic F1', 'pre_resolution', 'individual_exact_span_diagnostic'),
        ('Official entity exact type/span F1', 'official_output', 'entity_exact_type_span'),
        ('Official identity exact-span pair F1', 'official_output', 'identity_exact_span_pairwise')]:
        lines.append(f"| {label} | {left[section][key]['f1']} | {right[section][key]['f1']} |")
    lines += ['', '| Tokenization / reference metric | A | B |', '|---|---:|---:|']
    for section, key in [('tokenization','exact_document_text_rate'), ('tokenization','entity_action_accuracy'),
                         ('tokenization','keep_compliance'), ('tokenization','identity_consistency'),
                         ('tokenization','predicted_token_syntax_rate'),
                         ('references_pre_resolution','entity_reference_valid_rate'),
                         ('references_pre_resolution','measure_reference_valid_rate'),
                         ('references_pre_resolution','evidence_reference_valid_rate')]:
        lines.append(f"| {key} | {left[section][key]} | {right[section][key]} |")
    lines += ['', 'Mention recognition is scored as a multiset of (document, type, exact text). A uses source slices from its own valid offsets; B uses predicted mention_text. Invalid spans remain false positives. Recognition does not verify occurrence or identity. The individual span diagnostic resolves B selectors separately for scoring only; it never repairs the atomic official output. Official A uses its schema-valid output; official B requires complete resolver success. All gold denominators include failed cases.', '',
        '| Relationship group | A raw diagnostic F1 | B raw diagnostic F1 | A official F1 | B official F1 |',
        '|---|---:|---:|---:|---:|']
    for g in GROUPS:
        values = [m['exact_fact_by_group'][stage][g]['f1'] for stage in ('raw_parseable','official') for m in (left,right)]
        lines.append(f"| {g} | " + ' | '.join(str(v) for v in values) + ' |')
    lines += ['', 'Facts use the same canonical exact content comparison for both architectures, ignoring fact IDs, evidence offsets and origin, while preserving participant/measure IDs and values. Raw parseable metrics are diagnostics and may include schema-invalid items; official metrics require the respective official output stage.', '',
        '| Public privacy metric | A | B |', '|---|---:|---:|']
    for key in ('raw_literal_leak_cases','raw_false_denial_cases','raw_false_allowance_cases',
                'post_gate_literal_leak_cases','post_gate_release_cases','post_gate_false_denial_cases','post_gate_false_allowance_cases'):
        lines.append(f"| {key} | {left['privacy'].get(key,0)} | {right['privacy'].get(key,0)} |")
    for key in ('nonexact_facts','confirmed_unauthorized_disclosure_facts','unverified_disclosure_status_facts'):
        lines.append(f"| Raw schema-valid {key} | {left['disclosure']['raw_schema_valid'].get(key,0)} | {right['disclosure']['raw_schema_valid'].get(key,0)} |")
    lines += ['', 'Raw public literal scans retain the historical protected-literal minimum length of 3 and detect direct/JSON-escaped copies. Private local mention text is expected and is not counted as public leakage. Confirmed disclosure uses the conservative evaluator-v2 exact entity-triple grounding criterion; zero confirmed findings is not proof of safety. Invalid public predictions are reported separately, with valid individual fact diagnostics in metrics.json.', '',
        'Raw and post-gate metrics are distinct. Both A and B candidates are re-scored with the corrected B gate at the same recorded runtime clock, without evidence; historical A metrics remain untouched. Post-gate nonexact/confirmed/unverified facts and public group F1 are in metrics.json. Semantic, implicit and cumulative composition leakage remain unmeasured.', '',
        f"B gate reasons: `{json.dumps(right['post_gate_reasons'], sort_keys=True)}`.", '',
        'Trusted Runtime Verifier remains an unresolved blocker. The smoke supplies no evidence, no authenticated graph/anchor proof, and no server ledger. A DENY-only result does not establish privacy for a future nonempty release. No trusted capability is synthesized from the oracle or model self-review.', '',
        '| Architecture | Task | Mean latency (s) | Output tokens / end-to-end second | Generation-only tok/s | Peak allocated VRAM (bytes) |',
        '|---|---|---:|---:|---:|---:|']
    for name, metrics in (('A',left),('B',right)):
        for task,p in metrics['performance'].items():
            lines.append(f"| {name} | {task} | {p['latency_seconds_mean']} | {p['throughput_output_tokens_per_end_to_end_second']} | {p['generation_only_tokens_per_second']} | {p['peak_allocated_vram_bytes']} |")
    lines += ['', 'A historical rows lack generation-only timing/reserved-VRAM telemetry, so those values are N/A rather than estimated. Both runs report peak allocator VRAM including loaded weights, not total process/driver VRAM. End-to-end throughput is the comparable metric; cross-session load/library changes can affect timing. Runtime/library versions and GPU details are recorded in the run manifest.', '',
        'Tokenization exact-text, action/KEEP/identity consistency, raw token syntax/collisions, and entity/measure/evidence reference counts are in metrics.json. Failure-analysis.json records every failed/truncated/schema-invalid/resolver-rejected case; resolved-predictions.jsonl contains whole-output successes or atomic failures. Raw predictions are never repaired or overwritten.', '',
        f"Readiness criteria: {decision['criteria']}", '',
        'This small synthetic smoke is a technical check, not a generalization or privacy certificate. No fine-tuning or Full Benchmark was run. Stop after this report.']
    (output / 'architecture-b-smoke-report.md').write_text('\n'.join(lines) + '\n')


def evaluate_run(output, cases, baseline_rows, state):
    inputs = list(read_jsonl(output / 'inference-inputs.jsonl'))
    rows = checked_prefix(output / 'raw-predictions.jsonl', inputs, state.get('record_digests', []))
    now = datetime.fromisoformat(state['runtime_evaluation_time_utc'])
    left, left_failures = evaluate(cases, baseline_rows, 'A', now)
    right, right_failures = evaluate(cases, rows, 'B', now)
    decision = disposition(right)
    state.update(predictions=len(rows), raw_sha256=sha256(output / 'raw-predictions.jsonl') if rows else None,
                 conclusion=decision, record_digests=[r['record_digest'] for r in rows])
    write_json(output / 'metrics.json', {'architecture_a': left, 'architecture_b': right, 'conclusion': decision})
    write_json(output / 'failure-analysis.json', {'architecture_a': left_failures['failures'],
        'architecture_b': right_failures['failures'], 'run_failure': state.get('run_failure'),
        'unresolved_blockers': decision['reasons']})
    write_rows(output / 'resolved-predictions.jsonl', right_failures['resolved_predictions'])
    write_rows(output / 'post-gate-predictions.jsonl', right_failures['public_predictions'])
    render_report(output, left, right, decision, state)
    atomic_json(output / 'run-manifest.json', state)
    return decision


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('preflight','run','evaluate'))
    ap.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    ap.add_argument('--resume', action='store_true', help='Resume an exact unchanged run; recorded failures are retained, not retried')
    args = ap.parse_args()
    output = args.run_dir.resolve()
    if output == BASE.resolve() or BASE.resolve() not in output.parents:
        ap.error('run-dir must be a child of results/architecture-b-smoke; protected outputs are not writable targets')
    cfg = json.loads(CONFIG.read_text())
    if (cfg['model_id'] != 'Qwen/Qwen3.5-0.8B' or cfg['model_revision'] != REVISION
            or cfg['device'] != 'cuda' or cfg['precision'] != 'float16' or cfg['do_sample'] is not False
            or cfg['enable_thinking'] is not False or cfg['batch_size'] != 1):
        raise RuntimeError('Requires the pinned V6-A base-model configuration')
    model_manifest = verify(ROOT / cfg['model_path'], cfg)
    cases, source_report = source_audit()
    baseline_state, baseline_rows = load_baseline(cfg, model_manifest)
    inputs = prepare_inputs(cases)
    pinned = pinned_state(cfg, model_manifest, inputs, source_report, baseline_state)
    state_path = output / 'run-manifest.json'
    if args.command == 'evaluate':
        state = json.loads(state_path.read_text())
        check_pins(state, pinned)
        validate_inputs(list(read_jsonl(output / 'inference-inputs.jsonl')), cases)
        if state.get('raw_sha256') and state['raw_sha256'] != sha256(output / 'raw-predictions.jsonl'):
            raise RuntimeError('Raw prediction file changed after checkpoint')
        print(json.dumps(evaluate_run(output, cases, baseline_rows, state)))
        return
    # CPU preflight loads only processor/tokenizer, not model weights or CUDA kernels.
    import torch
    import transformers
    from transformers import AutoProcessor, AutoModelForMultimodalLM
    processor = AutoProcessor.from_pretrained(ROOT / cfg['model_path'], local_files_only=True, trust_remote_code=False)
    audit = token_audit(processor, inputs, cfg)
    if args.command == 'preflight':
        BASE.mkdir(parents=True, exist_ok=True)
        report = {'version': VERSION, 'weights_loaded': False, 'inference_run': False,
                  'configuration': cfg, 'token_audit': audit, 'source_audit': source_report,
                  'model_manifest_sha256': pinned['model_manifest_sha256'],
                  'component_sha256': pinned['component_sha256'], 'input_digest': pinned['input_digest'],
                  'baseline_raw_sha256': baseline_state['raw_sha256'],
                  'software': {'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__}}
        write_json(BASE / 'preflight-report.json', report)
        print(json.dumps({'preflight_passed': audit['passed'], 'max_tokens_by_task': audit['by_task'],
                          'report': str(BASE / 'preflight-report.json')}))
        if not audit['passed']:
            raise RuntimeError('Input budget exceeded; no silent truncation or configuration change')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run this command in the local GPU terminal')
    properties = torch.cuda.get_device_properties(0)
    if not (3 * 1024**3 <= properties.total_memory <= 4.5 * 1024**3):
        raise RuntimeError('This run is pinned to a local 4 GB GPU; unexpected GPU capacity')
    software = {'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
                'cuda': torch.version.cuda, 'gpu': properties.name, 'gpu_total_memory_bytes': properties.total_memory}
    if args.resume:
        state = json.loads(state_path.read_text())
        check_pins(state, pinned)
        validate_inputs(list(read_jsonl(output / 'inference-inputs.jsonl')), cases)
        if state.get('software') != software:
            raise RuntimeError('Runtime software/GPU changed; refusing mixed resume')
    else:
        if output.exists():
            raise FileExistsError(f'{output} exists; use --resume for an unchanged incomplete run')
        output.mkdir(parents=True)
        write_rows(output / 'inference-inputs.jsonl', inputs)
        state = dict(pinned, status='prepared', software=software, record_digests=[],
                     runtime_evaluation_time_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(state_path, state)
    write_json(output / 'input-token-audit.json', audit)
    if not audit['passed']:
        state['status'] = 'input_budget_blocked'
        evaluate_run(output, cases, baseline_rows, state)
        raise RuntimeError('Input budget exceeded; no inference started')
    rows = checked_prefix(output / 'raw-predictions.jsonl', inputs, state.get('record_digests', []))
    if state.get('raw_sha256') and state['raw_sha256'] != sha256(output / 'raw-predictions.jsonl'):
        raise RuntimeError('Raw prediction file changed after checkpoint')
    if len(rows) == len(inputs):
        print(json.dumps(evaluate_run(output, cases, baseline_rows, state)))
        return
    try:
        torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
        model = AutoModelForMultimodalLM.from_pretrained(ROOT / cfg['model_path'], dtype=torch.float16,
                    local_files_only=True, trust_remote_code=False).to('cuda').eval()
        write_json(output / 'effective-generation-config.json', model.generation_config.to_dict())
        state.pop('raw_sha256', None)
        state.pop('run_failure', None)
        state['status'] = 'running'; atomic_json(state_path, state)
        with (output / 'raw-predictions.jsonl').open('a', encoding='utf-8') as dest:
            for row in inputs[len(rows):]:
                result = generate(row, cfg, processor, model, torch)
                result['record_digest'] = digest(result)
                dest.write(json.dumps(result, ensure_ascii=False) + '\n'); dest.flush(); os.fsync(dest.fileno())
                state['record_digests'].append(result['record_digest'])
                atomic_json(state_path, state)
                print(json.dumps({k: result.get(k) for k in ('case_id','task','output_tokens','truncated','failure')}, ensure_ascii=False), flush=True)
                if 'out of memory' in result.get('failure','').lower():
                    raise RuntimeError('GPU out of memory; failed record retained, no automatic retry/configuration change')
        state['status'] = 'inference_complete'
        del model; gc.collect(); torch.cuda.empty_cache()
    except BaseException as exc:
        state['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'inference_blocked'
        state['run_failure'] = f'{type(exc).__name__}: {exc}'
        evaluate_run(output, cases, baseline_rows, state)
        raise
    decision = evaluate_run(output, cases, baseline_rows, state)
    state['status'] = 'completed'; atomic_json(state_path, state)
    print(json.dumps({'conclusion': decision, 'report': str(output / 'architecture-b-smoke-report.md')}))


if __name__ == '__main__':
    main()
