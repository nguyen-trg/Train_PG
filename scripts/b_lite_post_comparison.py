"""Paired Benchmark-only comparison. Gold is used for scoring, never prediction repair."""
from collections import Counter, defaultdict
from datetime import datetime
import html
import json
from pathlib import Path
from privacy_gateway.core import TASKS, GROUPS, local_gold, read_jsonl, schema_error_details, sha256
from privacy_gateway.evaluation import prf
from privacy_gateway.architecture_b.smoke_metrics import mention_rows, score
from privacy_gateway.architecture_b_lite.evaluation import diagnostic_projection
from privacy_gateway.architecture_b_lite.json_io import strict_loads, require


def delta(before, after):
    if before is None or after is None:
        return {'base': before, 'finetuned': after, 'absolute_delta': None, 'relative_change_percent': None,
                'reason': 'N/A: one or both metrics have no valid denominator.'}
    return {'base': before, 'finetuned': after, 'absolute_delta': after - before,
            'relative_change_percent': 100 * (after - before) / before if before != 0 else None,
            'reason': None if before != 0 else 'Relative change N/A: base denominator/value is zero.'}


def public_micro(metrics, stage):
    values = metrics['public_exact_fact_by_group'][stage].values()
    counts = {k: sum(v[k] for v in values) for k in ('tp', 'fp', 'fn')}
    return prf(**counts)


def release_decisions(cases, rows):
    index = {r['case_id']: r for r in rows if r['task'] == 'gateway_release'}
    confusion = Counter(); correct = invalid = missed = false_allow = released = 0
    expected_releases = sum(c['expected_model_output']['decision'] != 'DENY' for c in cases)
    for case in cases:
        truth = case['expected_model_output']['decision']
        try:
            obj = strict_loads(index[case['case_id']]['raw_output'])
            require(not schema_error_details(obj, 'gateway_release'), 'invalid_gateway_schema')
            prediction = obj['decision']
        except (ValueError, KeyError, TypeError):
            prediction = '__INVALID__'; invalid += 1
        correct += prediction == truth
        release = prediction not in ('DENY', '__INVALID__')
        released += truth != 'DENY' and release
        missed += truth != 'DENY' and not release
        false_allow += truth == 'DENY' and release
        confusion[truth + ' -> ' + prediction] += 1
    return {'cases': len(cases), 'correct': correct, 'accuracy': correct / len(cases), 'invalid': invalid,
            'missed_release_including_invalid': missed, 'false_allowance': false_allow,
            'release_recall': released / expected_releases if expected_releases else None,
            'expected_releases': expected_releases, 'confusion': dict(confusion),
            'definition': 'All cases; invalid JSON/schema is incorrect. Additional paired diagnostic; frozen historical metrics are unchanged.'}


def per_type(cases, rows, details):
    by_case = {c['case_id']: c for c in cases}
    resolved = {r['case_id']: r['resolved_output'] for r in details['resolved_predictions']}
    raw = {r['case_id']: r for r in rows if r['task'] == 'local_annotation'}
    counts = {'mention_text': defaultdict(Counter), 'official_entity': defaultdict(Counter)}
    for cid, case in by_case.items():
        sources = {d['document_id']: d['source_text'] for d in case['model_input']['documents']}
        truth = mention_rows(local_gold(case), sources, 'A')
        official = mention_rows(resolved.get(cid), sources, 'A')
        try:
            pred = mention_rows(diagnostic_projection(strict_loads(raw[cid]['raw_output'])), sources, 'B')
        except (ValueError, KeyError, TypeError):
            pred = []
        for stage, proposed, key in (('mention_text', pred, lambda m: (m['did'], m['text'])),
                                      ('official_entity', official, lambda m: (m['did'], m['span']))):
            for kind in {m['type'] for m in truth + proposed}:
                result = score([key(m) for m in truth if m['type'] == kind], [key(m) for m in proposed if m['type'] == kind])
                counts[stage][kind].update({k: result[k] for k in ('tp', 'fp', 'fn')})
    return {stage: {kind: prf(**{k: c[k] for k in ('tp', 'fp', 'fn')}) for kind, c in kinds.items()}
            for stage, kinds in counts.items()}


def failures(metrics, details, rows):
    result = Counter()
    for task in TASKS:
        c = metrics['by_task'][task]
        for field in ('json_parse', 'schema_valid'):
            result[task + '/' + field + '_failure'] = c['cases'] - c.get(field, 0)
        result[task + '/truncation'] = c.get('truncated', 0)
        result[task + '/runtime_failure'] = c.get('inference_failure', 0)
    local = metrics['by_task']['local_annotation']
    result['local_annotation/atomic_resolution_failure'] = local.get('resolver_failures', 0)
    for name in ('duplicate_identity_rows', 'token_collision_rows', 'unresolved_individual_mentions', 'hallucinated_or_missing_mention_text'):
        result['local_annotation/' + name] = local.get(name, 0)
    reasons = Counter(str(r.get('validation_or_resolution_failure')) for r in details['failures'] if r.get('validation_or_resolution_failure'))
    return {'counts': dict(result), 'validation_or_resolution_reasons': dict(reasons),
            'definition': 'Nonexclusive categories; repeated rows/mentions are counts at their original metric unit, not distinct cases.'}


def scalars(metrics, decision):
    values = {}
    def add(name, value):
        values[name] = value
    for task in TASKS:
        c = metrics['by_task'][task]
        for k in ('json_parse', 'schema_valid', 'adapter_success', 'official_outputs'):
            if k in c:
                add('structured/' + task + '/' + k + '_rate', c[k] / c['cases'])
                add('structured/' + task + '/' + k + '_count', c[k])
        add('generation/' + task + '/truncated_count', c.get('truncated', 0))
        for k, v in metrics['performance'][task].items():
            add('performance/' + task + '/' + k, v)
    for stage, obj in [('mention_text', metrics['pre_resolution']['mention_text_type_multiset']),
                       ('official_entity', metrics['official_output']['entity_exact_type_span']),
                       ('official_identity', metrics['official_output']['identity_exact_span_pairwise'])]:
        for k, v in obj.items():
            add(stage + '/' + k, v)
    for k, v in metrics['tokenization'].items():
        add('tokenization/' + k, v)
    for k, v in metrics['references_pre_resolution'].items():
        add('references/' + k, v)
    for stage in ('raw_parseable', 'official'):
        for group in GROUPS:
            for k, v in metrics['exact_fact_by_group'][stage][group].items():
                add('relationship/' + stage + '/' + group + '/' + k, v)
        add('relationship/' + stage + '/macro_f1', sum(metrics['exact_fact_by_group'][stage][g]['f1'] or 0 for g in GROUPS) / len(GROUPS))
    for stage in ('raw_schema_valid', 'post_gate'):
        for k, v in public_micro(metrics, stage).items():
            add('public_fact/' + stage + '/' + k, v)
    for k, v in metrics['privacy'].items():
        add('privacy/' + k, v)
    for stage, obj in metrics['disclosure'].items():
        for k, v in obj.items():
            add('disclosure/' + stage + '/' + k, v)
    for k in ('accuracy', 'correct', 'invalid', 'missed_release_including_invalid', 'false_allowance', 'release_recall'):
        add('raw_decision/' + k, decision[k])
    return values


def svg_chart(path, pairs, title):
    # Standalone SVG monitor chart; no external rendering dependency on the 4GB training environment.
    width = 1100; height = 80 + len(pairs) * 58
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">', '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13">', f'<text x="20" y="25" font-size="18">{html.escape(title)}</text>',
        '<text x="350" y="49" fill="#3475a5">Base</text><text x="440" y="49" fill="#d77821">Fine-tuned</text>']
    for i, (label, a, b) in enumerate(pairs):
        y = 76 + i * 58
        out.append(f'<text x="15" y="{y+17}">{html.escape(label)}</text>')
        for j, (v, color) in enumerate(((a, '#3475a5'), (b, '#d77821'))):
            if v is None:
                out.append(f'<text x="350" y="{y+j*20+12}">N/A</text>')
            else:
                out += [f'<rect x="350" y="{y+j*20}" width="{max(0,v)*600}" height="15" fill="{color}"/>',
                        f'<text x="{360+max(0,v)*600}" y="{y+j*20+12}">{100*v:.2f}%</text>']
    out.append('</g></svg>')
    path.write_text('\n'.join(out))


def compare(run, baseline, cases, post_rows, freeze):
    import sys
    driver = sys.modules.get('b_lite_post_benchmark') or sys.modules['__main__']
    from privacy_gateway.architecture_b_lite.evaluation import evaluate
    # Reuse recorded metrics and denominators, independently replay the frozen evaluator for integrity.
    base_rows = list(read_jsonl(baseline / 'merged/raw-predictions.jsonl'))
    base_saved = strict_loads((baseline / 'evaluation/metrics-summary.json').read_text())['metrics']
    now = datetime.fromisoformat(freeze['policy_evaluation_time_utc'])
    base_metrics, base_details = evaluate(cases, base_rows, 'B-Lite', now)
    require(base_metrics == base_saved, 'replayed_base_metrics_not_identical')
    post_metrics, post_details = evaluate(cases, post_rows, 'B-Lite', now)
    saved_post = strict_loads((run / 'evaluation/metrics-summary.json').read_text())
    require(post_metrics == saved_post['metrics'], 'replayed_post_metrics_not_identical')
    target = run / 'comparison'
    if target.exists():
        manifest = strict_loads((target / 'comparison-manifest.json').read_text())
        require(manifest['post_evaluation_sha256'] == sha256(run / 'evaluation/evaluation-manifest.json') and
                manifest['base_evaluation_sha256'] == sha256(baseline / 'evaluation/evaluation-manifest.json'), 'comparison_source_changed')
        for n, h in manifest['files_sha256'].items():
            require(sha256(target / n) == h, 'comparison_artifact_changed:' + n)
    else:
        stage = run / 'comparison.pending'
        driver.preserve_pending(run, 'comparison.pending')
        stage.mkdir()
        bm, pm = release_decisions(cases, base_rows), release_decisions(cases, post_rows)
        a, b = scalars(base_metrics, bm), scalars(post_metrics, pm)
        flat = {k: delta(a.get(k, 0 if k.startswith(('privacy/', 'disclosure/')) else None),
                         b.get(k, 0 if k.startswith(('privacy/', 'disclosure/')) else None)) for k in sorted(a.keys() | b.keys())}
        at, bt = per_type(cases, base_rows, base_details), per_type(cases, post_rows, post_details)
        entities = {s: {t: {'base': at[s].get(t, prf(0,0,0)), 'finetuned': bt[s].get(t, prf(0,0,0)),
            'changes': {k: delta(at[s].get(t, {}).get(k), bt[s].get(t, {}).get(k)) for k in ('precision', 'recall', 'f1')}}
            for t in sorted(at[s].keys() | bt[s].keys())} for s in at}
        data = {'version': driver.VERSION, 'cases': 617, 'documents': 644, 'case_tasks': 1234,
            'policy_evaluation_time_utc': freeze['policy_evaluation_time_utc'], 'metrics': flat,
            'by_entity_type': entities, 'raw_decisions': {'base': bm, 'finetuned': pm},
            'metric_definitions': {'deltas': 'Fine-tuned minus Base; relative change is signed delta / Base *100. Negative can mean improvement for errors/leakage/latency.',
                'macro_f1': 'Arithmetic mean over all six fixed relationship groups, missing F1 contributes zero; per-group empty denominators remain N/A.',
                'resolver_success': 'official_outputs / all 617 local cases, never conditioned on schema success.',
                'new_diagnostics': 'Per-type PRF, raw decision accuracy, public micro PRF and macro six-group F1 computed symmetrically on same Benchmark raw outputs; no historical metric edits.',
                'false_denial': 'Frozen privacy/raw_false_denial_cases counts valid schema DENY only; raw_decision/missed_release_including_invalid includes invalid outputs as missed release.',
                'entity_types': 'Observed gold/predicted types, including prediction-only types; empty/no-support denominators are N/A.'},
            'not_measured': {'implicit_semantic_leakage': 'N/A: no independent semantic attack evaluator.',
                'cumulative_composition_leakage': 'N/A: no cumulative multi-query attack evaluation.',
                'cloud_downstream_utility': 'N/A: no downstream Cloud task.',
                'specialized_relationship_scores': 'N/A: frozen evaluator supports exact-fact six-group PRF, not specialized ranking/numeric/path accuracy.',
                'test_split': 'N/A: deliberately held out as independent reserve.'}}
        failure = {'base': failures(base_metrics, base_details, base_rows), 'finetuned': failures(post_metrics, post_details, post_rows),
            'finetuned_details': post_details, 'limits': data['not_measured']}
        driver.durable_json(stage / 'comparison-metrics.json', data)
        driver.durable_json(stage / 'failure-analysis.json', failure)
        chart_keys = [('Mention-text F1', 'mention_text/f1'), ('Official Entity F1', 'official_entity/f1'),
            ('Official identity F1', 'official_identity/f1'), ('Relationship macro F1', 'relationship/official/macro_f1'),
            ('Raw public-fact recall', 'public_fact/raw_schema_valid/recall'), ('Raw decision accuracy', 'raw_decision/accuracy')]
        svg_chart(stage / 'base-vs-finetuned.svg', [(label, flat[k]['base'], flat[k]['finetuned']) for label,k in chart_keys], 'B-Lite: Base vs Fine-tuned (same Benchmark)')
        svg_chart(stage / 'relationship-comparison.svg', [(g, flat['relationship/official/'+g+'/f1']['base'], flat['relationship/official/'+g+'/f1']['finetuned']) for g in GROUPS], 'Official exact-fact F1: six relationship groups')
        text = render(data, failure, saved_post['conclusion'])
        (stage / 'base-vs-finetuned-comparison.md').write_text(text)
        (stage / 'b-lite-post-finetuning-benchmark-report.md').write_text('# B-Lite post fine-tuning benchmark\n\n'+text)
        driver.durable_json(stage / 'comparison-manifest.json', {'version': driver.VERSION,
            'base_evaluation_sha256': sha256(baseline / 'evaluation/evaluation-manifest.json'),
            'post_evaluation_sha256': sha256(run / 'evaluation/evaluation-manifest.json'),
            'files_sha256': {p.name: sha256(p) for p in stage.iterdir() if p.is_file()}})
        __import__('os').replace(stage, target)
    # Publish copies without rewriting any existing historical or completed report.
    for name in ('b-lite-post-finetuning-benchmark-report.md', 'base-vs-finetuned-comparison.md', 'comparison-metrics.json', 'failure-analysis.json', 'base-vs-finetuned.svg', 'relationship-comparison.svg'):
        dest = run / name
        if dest.exists():
            require(sha256(dest) == sha256(target / name), 'published_post_report_changed')
        else:
            __import__('shutil').copyfile(target / name, dest)


def render(data, failures, conclusion):
    m = data['metrics']
    lines = ['# Base vs Fine-tuned — paired B-Lite Benchmark', '',
        f"Status: **{conclusion['status']}**; technical pipeline **{conclusion['technical_pipeline_status']}**. Public release **BLOCKED_TRUSTED_RUNTIME_VERIFIER**.", '',
        'Both models: 617 identical frozen Benchmark cases, 644 documents, 1,234 case-task predictions; Qwen3.5-0.8B revision 2fc06364715b967f1860aea9cf38778875588b17. Final adapter checkpoint-1290 is the only model change. FP16 base + FP16 inference adapter, greedy/unconstrained/non-thinking, seed 61201, EOS [248044,248046], input cap 6144, local/gateway output caps 6144/5120. No Test, retraining, prompt/schema changes or Benchmark optimization.', '',
        f"Policy clock for BOTH models: `{data['policy_evaluation_time_utc']}`. Historical metrics replay identically under the unchanged evaluator. Validation metrics are not used to compute any improvement here.", '',
        '| Metric (original units) | Base | Fine-tuned | Absolute delta | Relative change |', '|---|---:|---:|---:|---:|']
    for k, d in m.items():
        def fmt(v): return 'N/A' if v is None else f'{v:.6g}'
        lines.append('| '+k+' | '+' | '.join(fmt(d[n]) for n in ('base','finetuned','absolute_delta','relative_change_percent'))+' |')
    lines += ['', 'Rates/PRF are fractions 0–1; their absolute delta ×100 is percentage points. Relative change is percent; zero Base values yield N/A. Counts retain original metric units. Relative differences are observational, not statistical significance or proof of causation.', '',
        '![Before/after](base-vs-finetuned.svg)', '![Relationships](relationship-comparison.svg)', '',
        '## Entity types', '', '| Stage / Type | Base P / R / F1 | Fine-tuned P / R / F1 | ΔF1 |', '|---|---|---|---|']
    for stage, types in data['by_entity_type'].items():
        for kind, d in types.items():
            def trip(v): return ' / '.join('N/A' if v[k] is None else f'{100*v[k]:.2f}%' for k in ('precision','recall','f1'))
            df = d['changes']['f1']['absolute_delta']
            lines.append(f"| {stage} / {kind} | {trip(d['base'])} | {trip(d['finetuned'])} | {'N/A' if df is None else f'{100*df:.2f} pp'} |")
    lines += ['', '## Remaining failures and privacy/utility/performance trade-offs', '',
        'Failure counts are nonexclusive and use their original case/entity/reference units. Full parse/codec/resolver reasons and per-case failures are in failure-analysis.json. Official outputs are atomic; partial diagnostic recognition never repairs them.', '',
        '```json', json.dumps({k: failures[k]['counts'] for k in ('base','finetuned')}, indent=2), '```', '']
    for label, key in [('Utility: official entity F1','official_entity/f1'),('Utility: six-group macro F1','relationship/official/macro_f1'),
        ('Utility: raw public fact recall','public_fact/raw_schema_valid/recall'),('Privacy: raw literal-leak cases','privacy/raw_literal_leak_cases'),
        ('Privacy: raw false-allowance cases','privacy/raw_false_allowance_cases'),('Raw decision accuracy','raw_decision/accuracy')]:
        d=m.get(key)
        if d:lines.append(f"- {label}: {d['base']} → {d['finetuned']} (delta {d['absolute_delta']}).")
    lines += ['', 'Performance metrics above include local/gateway latency, throughput and peak VRAM. Both runs require matching recorded GPU/software; adapter loading and execution add overhead. Cross-session clock/temperature/driver effects remain uncontrolled, so latency differences are observational.', '',
        'Raw literal leakage scans original public output even if JSON is invalid. Nonexact facts, conservative confirmed unauthorized facts and unverified disclosures are separate. Valid-schema and parseable-valid-fact diagnostic disclosure counts have different scopes; neither covers unparseable implicit semantics.', '',
        'The unchanged privacy gate receives no Trusted Runtime Verification evidence and remains fail-closed. Zero post-gate leakage or zero literal leakage does not prove semantic safety. Raw decision accuracy does not certify authorization. The final adapter remains a research artifact; this run does not resolve Trusted Runtime Verifier.', '',
        '## N/A and limitations', '']
    lines.extend('- '+k+': '+v for k,v in data['not_measured'].items())
    lines += ['', 'Raw/diagnostic/official/post-gate metrics are separate under evaluation/. Source, adapter activation, shard states, raw/token prefixes, merge, evaluation and comparison have SHA-256 provenance. Synthetic Benchmark cases have not had independent semantic review. Stop after this Benchmark and comparative analysis.']
    return '\n'.join(lines)+'\n'
