"""Read actual run artifacts to report progress/results; never invent GPU measurements."""
from __future__ import annotations
import html
import json
import math
from pathlib import Path


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def loss_curves(run):
    history = run / 'training-history.jsonl'
    if not history.exists():
        return False
    rows = [json.loads(line) for line in history.read_text().splitlines()]
    series = []
    for attempt in sorted({r['attempt'] for r in rows}):
        for key, color in (('loss', '#1763a6'), ('eval_loss', '#b94713')):
            points = [(r['step'], r[key]) for r in rows if r['attempt'] == attempt and
                      isinstance(r.get(key), (float, int)) and math.isfinite(r[key])]
            if points:
                series.append((f'{key}, attempt {attempt}', color, points))
    if not series:
        return False
    xmax = max(1, max(x for _, _, ps in series for x, _ in ps))
    ymax = max(0.01, max(y for _, _, ps in series for _, y in ps)) * 1.05
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="560" viewBox="0 0 960 560">',
        '<rect width="960" height="560" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#222">',
        '<text x="75" y="27" font-size="18">B-Lite training and Validation loss</text>',
        '<text x="380" y="520">Optimizer global step</text>',
        '<text transform="translate(20,290) rotate(-90)">Completion-only cross-entropy loss</text>']
    for i in range(6):
        x = 75 + i * 850 / 5
        y = 470 - i * 390 / 5
        svg += [f'<path d="M{x},80 V470 M75,{y} H925" stroke="#ddd" fill="none"/>',
                f'<text x="{x}" y="492" text-anchor="middle">{xmax*i/5:.0f}</text>',
                f'<text x="65" y="{y+4}" text-anchor="end">{ymax*i/5:.3f}</text>']
    for i, (name, color, points) in enumerate(series):
        coords = ' '.join(f'{75+850*x/xmax:.2f},{470-390*y/ymax:.2f}' for x, y in points)
        svg += [f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.7"/>']
        for x, y in points:
            svg += [f'<circle cx="{75+850*x/xmax:.2f}" cy="{470-390*y/ymax:.2f}" r="2.5" fill="{color}"/>']
        svg += [f'<text x="{80+(i%3)*280}" y="{48+(i//3)*16}" fill="{color}">{html.escape(name)}</text>']
    svg += ['</g></svg>']
    (run / 'loss-curves.svg').write_text('\n'.join(svg))
    return True


def write_reports(run):
    contract = read(run / 'run-contract.json', {})
    training = read(run / 'training-manifest.json', {'status': 'not_run'})
    comparison = read(run / 'checkpoint-comparison.json', {})
    final = read(run / 'adapters/final/manifest.json', {})
    curves = loss_curves(run)
    status = 'FINAL_ADAPTER_SELECTED' if final else 'VALIDATION_OR_SELECTION_PENDING' if training['status'] == 'completed' else training['status'].upper()
    progress = {'status': status, 'training_status': training['status'], 'final_adapter_present': bool(final),
        'benchmark_executed': False, 'public_release_status': 'BLOCKED_TRUSTED_RUNTIME_VERIFIER'}
    lines = ['# B-Lite full QLoRA training', '', f'Status: **{status}**. Public release: **BLOCKED_TRUSTED_RUNTIME_VERIFIER**.', '',
        'This report describes actual artifacts only. Before GPU execution, training duration, losses, throughput, VRAM, checkpoint metrics and selected adapter are unavailable.', '',
        'Full training uses all 3,434 Train and 634 Validation samples. Local frozen B-Lite v1, unchanged V6-A gateway, assistant completion-only labels including chat-end EOS. No truncation or packing. Frozen base revision `2fc06364715b967f1860aea9cf38778875588b17` initializes a fresh rank-8 adapter; neither smoke adapter nor checkpoint-430 initializes this run.', '',
        'The successful smoke backend is reused: NF4/double quantization, automatic BF16/FP16 compute on the same GPU, chunked LM-head loss (32), activation CPU offload, vision CPU, FLA, nonreentrant gradient checkpointing, dynamic padding, microbatch 1 / accumulation 8. Learning rate 1e-4, alpha 16, dropout 0.05, seed 61201, maximum 3 epochs. Epoch evaluation/save; early stopping patience 2 and threshold 0.001 on Validation loss. All epoch checkpoints are retained.', '',
        'Resume loads only a complete hashed checkpoint of this full run, including adapter/optimizer/scheduler/RNG/Trainer and EarlyStoppingCallback states. Previously completed epochs can be replayed after a crash before the next epoch save; attempts and their logs remain separate. No bitwise uninterrupted/resumed parity is claimed.', '',
        '## Actual training measurements', '']
    keys = ['status', 'compute_dtype', 'trainable_parameters', 'start_global_step', 'final_global_step', 'epochs_completed',
            'early_stopped', 'training_loss', 'best_validation_loss', 'best_loss_checkpoint', 'gradient_steps_checked',
            'resume_verified', 'duration_seconds_all_attempts', 'duration_measurements_complete',
            'duration_seconds_observed_lower_bound', 'peak_allocated_bytes', 'peak_reserved_bytes', 'train_metrics', 'attempts', 'error']
    lines += ['```json', json.dumps({k: training[k] for k in keys if k in training}, indent=2), '```', '',
        'training-history.jsonl records loss, eval_loss, gradient norm, learning rate, elapsed time and VRAM per attempt. Trainer train_metrics record measured runtime, samples/second and steps/second. Logs from repeated steps after resume are retained, not averaged or silently overwritten. ' + ('Loss curves: [loss-curves.svg](loss-curves.svg).' if curves else 'Loss curves will be generated after actual loss logs exist.'), '',
        '## Validation and checkpoint selection', '',
        'Every retained epoch checkpoint is evaluated on all 317 Validation cases / 634 case-task predictions, using runtime-only frozen prompts, FP16 base and adapter, greedy/non-thinking decoding, seed 61201, original input/output caps, and EOS [248044,248046]. Generation runs in separate processes after NF4 training ends. No fallback precision, cap increase, trusted evidence or gold-based output repair is used.', '',
        'Validation uses the unchanged B-Lite strict parser/codec, atomic Span Resolver, official schemas and Evaluator V2. JSON/schema/adapter/resolver/truncation failures are model-quality results with full denominators; runtime errors or invalid telemetry block final selection. Raw release decision accuracy counts invalid JSON/schema as incorrect. Decision release recall and public exact-fact recall are reported separately.', '',
        'Per checkpoint: metrics.json, raw-metrics.json, diagnostic-metrics.json, official-metrics.json, post-gate-metrics.json, failure-analysis.json, validation-metrics.json, raw-predictions.jsonl and generated-token-ids.jsonl. Token IDs and termination are fsynced before decode. Raw/schema metrics, diagnostic mention/reference metrics, atomic official entity/relationship/tokenization/identity metrics and post-gate privacy are separate. Confirmed unauthorized, nonexact and unverified disclosures remain distinct.', '',
        'Selection rule was sealed before these Validation outputs: reuse the existing qlora_validate.choose implementation unchanged. Semantic score now uses official resolved entity F1 + mean official six-group exact-fact F1. Authorized-release utility is raw schema-valid public exact-fact recall. A candidate with higher raw literal leakage than best-loss is rejected unless both semantic score and utility improve. Eligible candidates follow the existing semantic/utility/false-denial/false-allowance/leakage/loss ordering. No numeric privacy threshold or model-quality minimum was tuned. This research adapter selection cannot authorize release.', '',
        '| Checkpoint | Val loss | Official entity F1 | Mean relationship F1 | Public fact recall | Raw literal leak rate | Decision accuracy | Truncated |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for item in comparison.get('checkpoints', []):
        lines.append('| ' + ' | '.join(str(item.get(k)) for k in ('checkpoint', 'validation_loss', 'entity_f1', 'mean_relationship_f1',
            'authorized_release_recall', 'raw_literal_leak_rate')) + f" | {item['raw_release_decision']['exact_accuracy']} | {item['truncation']} |")
    if final:
        lines += ['', f"Best-loss checkpoint: `{comparison['best_loss_checkpoint']}`. Best-task checkpoint: `{comparison['best_task_checkpoint']}`.",
            'Final adapter: `adapters/final/`; manifest binds base revision, selected checkpoint, contract, training manifest, comparison and copied adapter hashes. Best-task may equal best-loss.', '',
            'Final selection manifest:', '```json', json.dumps(final, indent=2), '```']
    lines += ['', '## Provenance and limits', '',
        'run-contract.json + contract-seal.json bind the passed smoke evidence, derived data manifest, frozen generation configuration, new implementation and runtime-only Validation inputs. checkpoint-registry.json binds every complete checkpoint. Each Validation manifest binds raw/token/metrics artifacts and its source checkpoint. The final manifest binds the selected adapter.', '',
        'No Benchmark examples or scores enter training, early stopping, Validation or checkpoint selection. Baseline metadata is checked only for architecture provenance. No Post Fine-tuning Benchmark runs. Dataset source, frozen baseline, historical runs and checkpoint-430 remain unchanged.', '',
        'Trusted Runtime Verifier remains unresolved. No trusted evidence is fabricated and the frozen gate fails closed. Zero post-gate leakage under withholding does not prove safe semantic release. Implicit and composition leakage, Cloud downstream utility and specialized relationship metrics beyond frozen exact-fact F1 remain unmeasured. Synthetic data has no independent semantic review.', '',
        'Stop after Final Adapter Selection.']
    (run / 'b-lite-training-report.md').write_text('\n'.join(lines) + '\n')
    # This is a view, not a forged completed training manifest.
    return progress
