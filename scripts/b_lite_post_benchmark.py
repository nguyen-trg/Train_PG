#!/usr/bin/env python3
"""Adapter-only extension of frozen B-Lite benchmark infrastructure. No training/Test."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from privacy_gateway.core import read_jsonl, sha256
from privacy_gateway.architecture_b_lite.json_io import require, strict_loads
from privacy_gateway.architecture_b_lite.generation import generate, TokenJournal
from privacy_gateway.architecture_b_lite.evaluation import evaluate, disposition
from privacy_gateway.architecture_b.gate import digest
import full_architecture_b_lite_baseline as base
_allocator_before_training_import = os.environ.get('PYTORCH_CUDA_ALLOC_CONF')
import b_lite_full_training as training
# Training helpers are read-only provenance checks here; do not inherit their allocator override.
if _allocator_before_training_import is None:
    os.environ.pop('PYTORCH_CUDA_ALLOC_CONF', None)
else:
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = _allocator_before_training_import

VERSION = 'b-lite-post-finetuning-benchmark-v1'
BASE = ROOT / 'results/b-lite-post-finetuning'
BASELINE = ROOT / 'results/architecture-b-lite-full/baseline-v1'
TRAINING = ROOT / 'results/b-lite-full-training/full-v1'
FINAL = TRAINING / 'adapters/final'
BASE_ASSERT = base.assert_frozen  # Saved original validates only the historical baseline.


def durable_json(path, value):
    base.original.atomic_json(path, value)
    # Persist the rename as well as the file contents (crash recovery must keep binding manifests).
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def preserve_pending(run, name):
    require(name in ('evaluation.pending', 'comparison.pending'), 'only_derived_staging_can_be_restarted')
    stage = run / name
    if stage.exists():
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        dest = run / 'recovery' / (name + '-' + stamp)
        dest.parent.mkdir(parents=True, exist_ok=True)
        hashes = {str(p.relative_to(stage)): sha256(p) for p in stage.rglob('*') if p.is_file()}
        os.replace(stage, dest)
        durable_json(dest / 'recovery-manifest.json', {'reason': 'Preserved interrupted derived analysis before rebuilding from verified immutable raw artifacts.', 'files_sha256': hashes})


def baseline_assets():
    freeze, cfg, cases, inputs = BASE_ASSERT(BASELINE)
    merged, rows, journal = base.verify_merge(BASELINE, freeze, inputs)
    folder = BASELINE / 'evaluation'
    manifest = strict_loads((folder / 'evaluation-manifest.json').read_text())
    require(manifest['status'] == 'completed' and manifest['conclusion']['technical_pipeline_status'] == 'PASS', 'base_benchmark_not_complete')
    require(manifest['freeze_sha256'] == sha256(BASELINE / 'freeze-manifest.json') and
            manifest['merge_sha256'] == sha256(BASELINE / 'merged/merge-manifest.json'), 'baseline_evaluation_binding_changed')
    for name, h in manifest['files_sha256'].items():
        require(sha256(folder / name) == h, 'baseline_evaluation_changed:' + name)
    return freeze, cfg, cases, inputs, rows


def adapter_assets():
    contract, prep = training.verify_run(TRAINING)
    state, checkpoints = training.load_training(TRAINING)
    manifest = strict_loads((FINAL / 'manifest.json').read_text())
    seal = strict_loads((TRAINING / 'final-selection-seal.json').read_text())
    require(manifest['status'] == 'FINAL_ADAPTER_SELECTED' and manifest['selected_checkpoint'] == 'checkpoint-1290', 'wrong_final_adapter')
    require(manifest['model_revision'] == '2fc06364715b967f1860aea9cf38778875588b17', 'adapter_base_revision_changed')
    require(seal == {'final_manifest_sha256': sha256(FINAL / 'manifest.json'),
        'comparison_sha256': sha256(TRAINING / 'checkpoint-comparison.json'),
        'validation_summary_sha256': sha256(TRAINING / 'validation-metrics.json'),
        'training_history_sha256': sha256(TRAINING / 'training-history.jsonl')}, 'final_selection_seal_changed')
    require(manifest['comparison_sha256'] == seal['comparison_sha256'] and
            manifest['run_contract_sha256'] == sha256(TRAINING / 'run-contract.json') and
            manifest['training_manifest_sha256'] == sha256(TRAINING / 'training-manifest.json'), 'adapter_selection_provenance_changed')
    cp = TRAINING / 'checkpoints/checkpoint-1290'
    for name, h in manifest['files_sha256'].items():
        require(sha256(FINAL / name) == h == sha256(cp / name), 'final_adapter_changed:' + name)
    from importlib.metadata import version
    smoke_env = strict_loads((prep / 'gpu/environment.json').read_text())
    require(version('peft') == smoke_env['packages']['peft'], 'peft_differs_from_training_environment')
    return manifest, contract


def own_files():
    return [Path(__file__), ROOT / 'scripts/b_lite_post_comparison.py', ROOT / 'scripts/run_b_lite_post_benchmark.sh',
            ROOT / 'tests/test_b_lite_post_benchmark.py']


def prepare(run, shards=16):
    with base.lock(run.parent / (run.name + '.prepare.lock')):
        if (run / 'freeze-manifest.json').exists():
            freeze, _, _, _ = assert_frozen(run)
            require(freeze['shard_count'] == shards, 'shard_count_changed')
            return
        require(not run.exists(), 'partial_preparation_preserved_use_new_run_id')
        frozen, cfg, cases, inputs, _ = baseline_assets()
        adapter, tr = adapter_assets()
        require(1 <= shards <= 617, 'invalid_shard_count')
        require(cfg == tr['generation_configuration'], 'generation_not_identical_to_frozen_baseline')
        require(cfg['model_id'] == 'Qwen/Qwen3.5-0.8B' and cfg['model_revision'] == adapter['model_revision'], 'model_identity_changed')
        require((len(cases), sum(len(c['model_input']['documents']) for c in cases), len(inputs)) == (617, 644, 1234), 'benchmark_denominators_changed')
        # Seal everything before adapter inference; only the adapter is an experimental variable.
        artifacts = [BASELINE / n for n in ('freeze-manifest.json', 'contract-manifest.json', 'freeze-seal.json',
            'inference-inputs.jsonl', 'input-token-audit.json', 'merged/merge-manifest.json', 'evaluation/evaluation-manifest.json')]
        artifacts += [TRAINING / n for n in ('final-selection-seal.json', 'run-contract.json', 'contract-seal.json',
            'training-manifest.json', 'checkpoint-registry.json', 'checkpoint-comparison.json')]
        artifacts += [FINAL / n for n in ('manifest.json', 'adapter_model.safetensors', 'adapter_config.json')]
        files = {str(p.relative_to(ROOT)): sha256(p) for p in artifacts + own_files()}
        run.mkdir(parents=True)
        for name in ('inference-inputs.jsonl', 'input-token-audit.json'):
            shutil.copyfile(BASELINE / name, run / name)
        contract = {'version': VERSION, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'baseline_freeze_sha256': sha256(BASELINE / 'freeze-manifest.json'), 'files_sha256': files,
            'configuration': cfg, 'final_adapter': adapter, 'shard_count': shards,
            'policy_evaluation_time_utc': frozen['policy_evaluation_time_utc'],
            'peft_version': __import__('importlib.metadata', fromlist=['version']).version('peft'),
            'training_or_test_executed': False, 'trusted_evidence_supplied': False,
            'only_experimental_change': 'FP16 final adapter loaded and active on identical FP16 frozen base',
            'clock_source': 'historical base benchmark freeze; never replace with current time'}
        durable_json(run / 'contract-manifest.json', contract)
        freeze = dict(frozen, version=VERSION, contract_sha256=sha256(run / 'contract-manifest.json'), shard_count=shards,
            input_sha256=sha256(run / 'inference-inputs.jsonl'), token_audit_sha256=sha256(run / 'input-token-audit.json'),
            shard_assignments={str(i): [r['record_index'] for r in base.shard_rows(inputs, i, shards)] for i in range(shards)})
        durable_json(run / 'freeze-manifest.json', freeze)
        durable_json(run / 'freeze-seal.json', {'freeze_sha256': sha256(run / 'freeze-manifest.json'),
            'contract_sha256': sha256(run / 'contract-manifest.json')})
        (run / 'compatibility-report.md').write_text('# Post fine-tuning compatibility\n\nCPU preparation PASS; GPU inference has not run.\n\n'
            'All baseline data/code/schema/model/generation/metrics hashes and final adapter provenance pass. '
            'Identical 617 cases, 644 documents, 1234 inputs and input-token audit, frozen policy clock. '
            'Final checkpoint-1290 is copied unchanged; no training, prompt tuning or Test evaluation. '
            'GPU runtime additionally verifies active LoRA layers and exact loaded adapter tensors after FP16 conversion.\n')
        print(json.dumps({'status': 'prepared', 'cases': 617, 'predictions': 1234, 'shards': shards,
            'policy_clock': frozen['policy_evaluation_time_utc'], 'GPU_executed': False, 'run': str(run)}))


def assert_frozen(run):
    contract = strict_loads((run / 'contract-manifest.json').read_text())
    freeze = strict_loads((run / 'freeze-manifest.json').read_text())
    require(strict_loads((run / 'freeze-seal.json').read_text()) == {
        'freeze_sha256': sha256(run / 'freeze-manifest.json'), 'contract_sha256': sha256(run / 'contract-manifest.json')}, 'post_freeze_seal_changed')
    require(freeze['contract_sha256'] == sha256(run / 'contract-manifest.json'), 'post_contract_changed')
    for name, h in contract['files_sha256'].items():
        require(sha256(ROOT / name) == h, 'post_source_or_adapter_changed:' + name)
    from importlib.metadata import version
    require(version('peft') == contract['peft_version'], 'peft_version_changed')
    original, cfg, cases, inputs, _ = baseline_assets()
    require(contract['configuration'] == cfg == freeze['configuration'], 'post_generation_changed')
    require(freeze['policy_evaluation_time_utc'] == original['policy_evaluation_time_utc'] == contract['policy_evaluation_time_utc'], 'policy_clock_changed')
    for key in ('benchmark_sha256', 'benchmark_manifest_sha256', 'cases', 'case_tasks', 'documents', 'chat_template_digest', 'task_order'):
        require(freeze[key] == original[key], 'post_baseline_mismatch:' + key)
    for name, key in (('inference-inputs.jsonl', 'input_sha256'), ('input-token-audit.json', 'token_audit_sha256')):
        require(sha256(run / name) == freeze[key] == sha256(BASELINE / name), 'post_runtime_input_changed')
    require(freeze['shard_count'] == contract['shard_count'], 'post_shard_count_changed')
    for i in range(freeze['shard_count']):
        require(freeze['shard_assignments'][str(i)] == [r['record_index'] for r in base.shard_rows(inputs, i, freeze['shard_count'])], 'post_assignment_changed')
    return freeze, cfg, cases, inputs


def activation_proof(model, saved, torch):
    from peft import get_peft_model_state_dict
    from peft.tuners.lora import LoraLayer
    actual = get_peft_model_state_dict(model)
    require(set(actual) == set(saved), 'adapter_tensor_keys_not_equal')
    require(all(torch.equal(actual[k].detach().cpu(), saved[k].to(actual[k].dtype)) for k in saved), 'loaded_adapter_tensors_not_equal_after_FP16_cast')
    require(all(t.dtype == torch.float16 for t in actual.values()), 'adapter_not_FP16')
    layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
    require(layers and all(not m.disable_adapters and not m.merged and 'default' in m.active_adapters for m in layers), 'LoRA_layers_not_active')
    require('default' in model.active_adapters and not any(p.requires_grad for p in model.parameters()), 'adapter_not_active_or_model_trainable')
    require(any('lora_B' in k and torch.count_nonzero(t).item() > 0 for k, t in actual.items()), 'trained_adapter_is_zero')
    return {'active_adapters': list(model.active_adapters), 'LoRA_layers': len(layers), 'adapter_tensors': len(actual),
        'exact_tensor_equality_after_FP16_cast': True, 'inference_only': True, 'precision': 'float16',
        'adapter_sha256': sha256(FINAL / 'adapter_model.safetensors'), 'final_manifest_sha256': sha256(FINAL / 'manifest.json')}


def verify_proof(folder, state):
    require('adapter_proof_sha256' in state, 'missing_runtime_adapter_activation_proof')
    path = folder / 'adapter-activation.json'
    require(sha256(path) == state['adapter_proof_sha256'], 'runtime_adapter_proof_changed')
    proof = strict_loads(path.read_text())
    require(proof['adapter_sha256'] == sha256(FINAL / 'adapter_model.safetensors') and
            proof['final_manifest_sha256'] == sha256(FINAL / 'manifest.json') and
            proof['exact_tensor_equality_after_FP16_cast'] and proof['active_adapters'] == ['default'] and
            proof['LoRA_layers'] > 0 and proof['inference_only'] and proof['precision'] == 'float16', 'invalid_adapter_activation_proof')


def run_shard(run, index):
    freeze, cfg, _, inputs = assert_frozen(run)
    require(0 <= index < freeze['shard_count'], 'invalid_shard')
    folder = run / 'shards' / f's{index:02d}'
    with base.lock(folder / '.writer.lock'):
        expected, rows, _, state, journal = base.inspect_shard(run, index, freeze, inputs)
        if rows or (state and state['status'] == 'completed'):
            verify_proof(folder, state)
        if state and state['status'] == 'completed':
            return
        journal = journal or TokenJournal(folder / 'generated-token-ids.jsonl')
        extra = {k: state[k] for k in ('environment', 'adapter_proof_sha256') if state and k in state}
        base.checkpoint_state(run, index, expected, rows, journal, 'prepared', extra)
        if len(rows) == len(expected):
            base.checkpoint_state(run, index, expected, rows, journal, 'completed', extra)
            return
        import torch
        from transformers import AutoProcessor, AutoModelForMultimodalLM, set_seed
        from peft import PeftModel
        from safetensors.torch import load_file
        env = base.gpu_environment(run, torch)
        old_env = strict_loads((BASELINE / 'runtime-environment.json').read_text())
        require(env == old_env, 'post_hardware_or_software_differs_from_base')
        processor = AutoProcessor.from_pretrained(ROOT / cfg['model_path'], local_files_only=True, trust_remote_code=False)
        require(digest(processor.tokenizer.chat_template) == freeze['chat_template_digest'] and processor.tokenizer.eos_token_id == cfg['pad_token_id'], 'tokenizer_changed')
        model = base_model = None
        try:
            set_seed(cfg['seed'])
            base_model = AutoModelForMultimodalLM.from_pretrained(ROOT / cfg['model_path'], dtype=torch.float16,
                local_files_only=True, trust_remote_code=False).to('cuda').eval()
            model = PeftModel.from_pretrained(base_model, str(FINAL), is_trainable=False,
                local_files_only=True, autocast_adapter_dtype=False).eval()
            proof = activation_proof(model, load_file(str(FINAL / 'adapter_model.safetensors')), torch)
            if (folder / 'adapter-activation.json').exists():
                require(strict_loads((folder / 'adapter-activation.json').read_text()) == proof, 'resumed_adapter_activation_changed')
            else:
                durable_json(folder / 'adapter-activation.json', proof)
            extra = {'environment': env, 'adapter_proof_sha256': sha256(folder / 'adapter-activation.json')}
            model.config.use_cache = True
            if hasattr(model.config, 'text_config'):
                model.config.text_config.use_cache = True
            model.generation_config.use_cache = True
            durable_json(folder / 'generation-configuration.json', {'loaded': model.generation_config.to_dict(),
                'effective_overrides': cfg, 'base_precision': 'float16', 'adapter_precision': 'float16'})
            base.checkpoint_state(run, index, expected, rows, journal, 'running', extra)
            with (folder / 'raw-predictions.jsonl').open('a', encoding='utf-8') as dest:
                for row in expected[len(rows):]:
                    result = generate(row, cfg, processor, model, torch, journal)
                    result['record_digest'] = digest(result)
                    dest.write(json.dumps(result, ensure_ascii=False) + '\n')
                    dest.flush()
                    os.fsync(dest.fileno())
                    rows.append(result)
                    base.checkpoint_state(run, index, expected, rows, journal, 'running', extra)
                    print(json.dumps({'shard': index, 'saved': len(rows), 'expected': len(expected),
                        'failure': result.get('failure'), 'termination_reason': result.get('termination_reason')}), flush=True)
                    require(not result.get('failure'), 'runtime_failure_saved_not_retried')
            base.checkpoint_state(run, index, expected, rows, journal, 'completed', extra)
        except BaseException as exc:
            saved = strict_loads((folder / 'state.json').read_text())
            saved.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'technical_failure', run_failure=f'{type(exc).__name__}: {exc}')
            durable_json(folder / 'state.json', saved)
            raise
        finally:
            del model, base_model
            gc.collect()
            torch.cuda.empty_cache()


def runtime_proofs(run, freeze, inputs):
    for i in range(freeze['shard_count']):
        _, _, _, state, _ = base.inspect_shard(run, i, freeze, inputs)
        require(state is not None and state['status'] == 'completed', 'incomplete_post_shard')
        verify_proof(run / 'shards' / f's{i:02d}', state)


def evaluate_run(run):
    with base.lock(run / '.evaluation.lock'):
        freeze, cfg, cases, inputs = assert_frozen(run)
        runtime_proofs(run, freeze, inputs)
        merged, rows, journal = base.verify_merge(run, freeze, inputs)
        target = run / 'evaluation'
        if target.exists():
            m = strict_loads((target / 'evaluation-manifest.json').read_text())
            require(m['freeze_sha256'] == sha256(run / 'freeze-manifest.json') and m['merge_sha256'] == sha256(run / 'merged/merge-manifest.json'), 'post_evaluation_source_changed')
            for n, h in m['files_sha256'].items():
                require(sha256(target / n) == h, 'post_evaluation_changed:' + n)
        else:
            metrics, details = evaluate(cases, rows, 'B-Lite', datetime.fromisoformat(freeze['policy_evaluation_time_utc']))
            telemetry = base.termination_metrics(rows, journal)
            verdict = disposition(rows, len(inputs), telemetry['raw_predictions_without_token_ids'] == 0)
            verdict.update(status='POST_FINETUNING_BENCHMARK_COMPLETED' if verdict['technical_pipeline_status'] == 'PASS'
                else 'POST_FINETUNING_BENCHMARK_WITH_TECHNICAL_FAILURES', benchmark_executed=True)
            stage = run / 'evaluation.pending'
            preserve_pending(run, 'evaluation.pending')
            stage.mkdir()
            for name, value in zip(('raw', 'diagnostic', 'official', 'post-gate'), base.split_metrics(metrics)):
                durable_json(stage / (name + '-metrics.json'), value)
            for name, value in [('metrics-summary.json', {'metrics': metrics, 'conclusion': verdict}),
                ('failure-analysis.json', details), ('termination-metrics.json', telemetry), ('performance-metrics.json', metrics['performance'])]:
                durable_json(stage / name, value)
            base.lite.previous.write_rows(stage / 'resolved-predictions.jsonl', details['resolved_predictions'])
            base.lite.previous.write_rows(stage / 'post-gate-predictions.jsonl', details['public_predictions'])
            durable_json(stage / 'evaluation-manifest.json', {'version': VERSION, 'status': 'completed', 'conclusion': verdict,
                'freeze_sha256': sha256(run / 'freeze-manifest.json'), 'merge_sha256': sha256(run / 'merged/merge-manifest.json'),
                'files_sha256': {p.name: sha256(p) for p in stage.iterdir() if p.is_file()}})
            os.replace(stage, target)
        from b_lite_post_comparison import compare
        compare(run, BASELINE, cases, rows, freeze)
        print(json.dumps({'status': 'evaluated_and_compared', 'report': str(run / 'b-lite-post-finetuning-benchmark-report.md')}))


# Reuse the original infrastructure through explicit runtime dependency injection.
# No frozen files, scorer functions, schemas, codec, resolver, policy or gate are edited.
def wire_infrastructure():
    base.assert_frozen = assert_frozen
    base.atomic_json = durable_json
    base.VERSION = VERSION


def main():
    wire_infrastructure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run-shard', 'merge', 'evaluate', 'status', 'all'))
    parser.add_argument('--run-id', default='benchmark-v1')
    parser.add_argument('--shards', type=int, default=16)
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    require(__import__('re').fullmatch(r'[A-Za-z0-9_-]+', args.run_id), 'invalid_run_id')
    run = BASE / args.run_id
    if args.command == 'prepare':
        prepare(run, args.shards)
    elif args.command == 'run-shard':
        require(args.shard is not None, 'shard_index_required')
        run_shard(run, args.shard)
    elif args.command == 'merge':
        freeze, _, _, inputs = assert_frozen(run)
        runtime_proofs(run, freeze, inputs)
        base.merge(run)
    elif args.command == 'evaluate':
        evaluate_run(run)
    elif args.command == 'status':
        base.status(run)
    else:
        prepare(run, args.shards)
        for i in range(assert_frozen(run)[0]['shard_count']):
            run_shard(run, i)
        base.merge(run)
        evaluate_run(run)
        base.status(run)


if __name__ == '__main__':
    main()
