#!/usr/bin/env python3
"""B-Lite full QLoRA + Validation-only adapter selection; never runs Benchmark."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from privacy_gateway.core import TASKS, GROUPS, read_jsonl, sha256, schema_error_details
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b_lite.json_io import require, strict_loads
from privacy_gateway.architecture_b_lite.generation import generate, TokenJournal
from privacy_gateway.architecture_b_lite.evaluation import evaluate, disposition
from privacy_gateway.b_lite_sft import task_messages, validate_record
from privacy_gateway.qlora_data import TokenDataset, collator
from full_qwen35_baseline import atomic_json
import b_lite_training as smoke
import b_lite_training_prepare as prep
from qlora_validate import choose as historical_choose

BASE = ROOT / 'results/b-lite-full-training'
GENERATION = ROOT / 'configs/architecture-b-lite-baseline-v1.json'
VERSION = 'b-lite-full-qlora-v1'


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another writer holds {path}') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def smoke_evidence(preparation):
    cfg, manifest = smoke.cfg_and_manifest(preparation)
    readiness = strict_loads((preparation / 'readiness.json').read_text())
    require(readiness['decision'] == 'READY_FOR_FULL_TRAINING', 'real_training_smoke_not_ready')
    for name in ('memory-preflight', 'training-smoke', 'tiny-overfit'):
        record = strict_loads((preparation / 'gpu' / f'{name}.json').read_text())
        require(record['status'] == 'passed', 'smoke_phase_not_passed:' + name)
        if name != 'memory-preflight':
            segments = [record['first_segment'], record['resumed_segment']] if name == 'training-smoke' else [record]
            for segment in segments:
                for rel, hashes in segment['checkpoints'].items():
                    require(smoke.checkpoint_valid(preparation / rel) == hashes, 'smoke_checkpoint_changed:' + rel)
    tiny = strict_loads((preparation / 'gpu/tiny-overfit.json').read_text())
    require(tiny['overfit_pass'] and tiny['teacher_forced_overfit_pass'] and tiny['generation_check']['pass'], 'overfit_evidence_incomplete')
    # Bind all actual phase records/raw telemetry, not just a readiness label.
    evidence = [p for p in (preparation / 'gpu').iterdir() if p.is_file()]
    evidence += [preparation / 'readiness.json', preparation / 'dataset-manifest.json']
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in evidence}
    return cfg, manifest, hashes


def component_files():
    return [Path(__file__), ROOT / 'scripts/b_lite_full_training_reports.py',
            ROOT / 'scripts/run_b_lite_full_training.sh', ROOT / 'scripts/qlora_validate.py',
            ROOT / 'tests/test_b_lite_full_training.py', GENERATION]


def inputs_for(cases, generation):
    return [{'record_index': i * 2 + j, 'case_id': c['case_id'], 'task': task,
             'arm': 'frozen_b_lite_validation', 'messages': task_messages(c['model_input'], task),
             'eos_ids': generation['eos_token_id'], 'generation_budget': generation['max_new_tokens_by_task'][task]}
            for i, c in enumerate(cases) for j, task in enumerate(TASKS)]


def write_rows(path, rows):
    with path.open('x', encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
        out.flush()
        os.fsync(out.fileno())


def prepare(run, preparation):
    with lock(run.parent / (run.name + '.lock')):
        if (run / 'run-contract.json').exists():
            verify_run(run)
            return
        require(not run.exists(), 'unsealed_run_directory_exists_use_new_run_id')
        cfg, m, evidence = smoke_evidence(preparation)
        generation = strict_loads(GENERATION.read_text())
        require(generation['eos_token_id'] == cfg['generation']['eos_token_id'] == [248044, 248046], 'frozen_EOS_changed')
        require(generation['max_new_tokens_by_task'] == cfg['generation']['max_new_tokens_by_task'], 'generation_caps_changed')
        require(generation['precision'] == 'float16' and not generation['do_sample'] and not generation['enable_thinking'], 'generation_configuration_changed')
        cases = list(read_jsonl(ROOT / 'Data/validation.jsonl'))
        require(len(cases) == 317 and all(c['split'] == 'validation' for c in cases), 'validation_cases_incomplete')
        inputs = inputs_for(cases, generation)
        for row, case in zip(inputs, (c for c in cases for _ in TASKS)):
            require(strict_loads(row['messages'][-1]['content']) == {'task': row['task'], 'input': case['model_input']}, 'private_labels_in_inference_input')
        for split, count in (('train', 3434), ('validation', 634)):
            rows = list(read_jsonl(preparation / 'derived' / f'{split}.jsonl'))
            require(len(rows) == count, 'full_SFT_count_mismatch')
            require(all(validate_record(r) and r['split'] == split for r in rows), 'invalid_full_SFT_record')
            require(max(len(r['input_ids']) for r in rows) <= cfg['training']['max_sequence_length'], 'truncation_forbidden')
        from transformers import AutoProcessor, GenerationConfig
        from architecture_b_lite_smoke import token_audit
        processor = AutoProcessor.from_pretrained(ROOT / cfg['model_path'], local_files_only=True, trust_remote_code=False)
        audit = token_audit(processor, inputs, generation)
        require(audit['passed'] and processor.tokenizer.eos_token_id == 248046, 'validation_token_budget_or_EOS_failure')
        context = json.loads((ROOT / cfg['model_path'] / 'config.json').read_text())['text_config']['max_position_embeddings']
        require(all(r['input_tokens'] + inputs[r['record_index']]['generation_budget'] <= context for r in audit['records']), 'generation_context_budget_exceeded')
        require(GenerationConfig(eos_token_id=generation['eos_token_id']).eos_token_id == [248044, 248046], 'EOS_list_unsupported')
        run.mkdir(parents=True)
        write_rows(run / 'validation-inference-inputs.jsonl', inputs)
        atomic_json(run / 'input-token-audit.json', audit)
        shutil.copyfile(prep.CONFIG, run / 'b-lite-training-config.yaml')
        # Freeze the existing selection algorithm before observing new Validation predictions.
        contract = {'version': VERSION, 'created_at_utc': now(), 'preparation': str(preparation.relative_to(ROOT)),
                    'preparation_manifest_sha256': sha256(preparation / 'dataset-manifest.json'),
                    'smoke_evidence_sha256': evidence, 'configuration': cfg, 'generation_configuration': generation,
                    'generation_config_sha256': sha256(GENERATION), 'train_samples': 3434, 'validation_samples': 634,
                    'validation_cases': 317, 'new_adapter_from_base': True, 'benchmark_used': False,
                    'post_finetuning_benchmark_executed': False, 'trusted_evidence_supplied': False,
                    'implementation_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in component_files()},
                    'artifact_sha256': {n: sha256(run / n) for n in ('validation-inference-inputs.jsonl', 'input-token-audit.json', 'b-lite-training-config.yaml')},
                    'selection': {'algorithm': 'scripts/qlora_validate.py:choose (unchanged)',
                        'semantic_score': 'official resolved entity F1 + mean official exact-fact F1 of six groups',
                        'authorized_release_recall': 'raw schema-valid public exact-fact recall over all six groups; deterministic utility proxy, not a runtime authorization certificate',
                        'eligibility': 'Reject higher raw protected-literal leak rate than best-loss unless BOTH semantic_score and authorized_release_recall improve.',
                        'ordering': ['semantic_score', 'authorized_release_recall', 'lower post_gate_false_denial', 'lower raw_false_allowance', 'lower raw_literal_leak_rate', 'lower validation_loss'],
                        'ties': 'earliest checkpoint by numeric step',
                        'limitations': 'No invented privacy threshold. Confirmed/unverified disclosure metrics are reported separately; this research selection is not permission for public release.'}}
        atomic_json(run / 'run-contract.json', contract)
        atomic_json(run / 'contract-seal.json', {'sha256': sha256(run / 'run-contract.json')})
        reports(run)
        print(json.dumps({'status': 'PREPARED', 'run': str(run), 'train': 3434, 'validation': 634, 'GPU_executed': False}))


def verify_run(run):
    contract = strict_loads((run / 'run-contract.json').read_text())
    require(strict_loads((run / 'contract-seal.json').read_text()) == {'sha256': sha256(run / 'run-contract.json')}, 'run_contract_changed')
    preparation = ROOT / contract['preparation']
    prep.verify_preparation(preparation)
    require(sha256(preparation / 'dataset-manifest.json') == contract['preparation_manifest_sha256'], 'preparation_changed')
    for group in ('smoke_evidence_sha256', 'implementation_sha256'):
        for rel, h in contract[group].items():
            require(sha256(ROOT / rel) == h, 'sealed_component_or_evidence_changed:' + rel)
    for rel, h in contract['artifact_sha256'].items():
        require(sha256(run / rel) == h, 'sealed_input_or_config_changed:' + rel)
    require(sha256(prep.CONFIG) == contract['artifact_sha256']['b-lite-training-config.yaml'], 'training_configuration_changed')
    require(sha256(GENERATION) == contract['generation_config_sha256'], 'generation_configuration_changed')
    return contract, preparation


def gpu_environment(run, contract, preparation):
    # Reuse the tested compatibility check but never write to the smoke directory.
    import torch
    from importlib.metadata import version
    require(torch.cuda.is_available(), 'CUDA_unavailable_run_on_local_GPU')
    old = strict_loads((preparation / 'gpu/environment.json').read_text())
    actual = {'gpu': torch.cuda.get_device_name(0), 'vram_bytes': torch.cuda.get_device_properties(0).total_memory,
              'cuda': torch.version.cuda, 'bf16_supported': torch.cuda.is_bf16_supported(),
              'packages': {k: version(k) for k in old['packages']}}
    require(all(actual[k] == old[k] for k in actual), 'GPU_or_backend_differs_from_passed_smoke')
    path = run / 'gpu-environment.json'
    if path.exists():
        require(strict_loads(path.read_text()) == actual, 'run_environment_changed')
    else:
        atomic_json(path, actual)
    return actual


def full_args(cfg, output, train_size, bf16, arguments_cls=None):
    if arguments_cls is None:
        from transformers import TrainingArguments
        arguments_cls = TrainingArguments
    tr = cfg['training']
    steps = math.ceil(train_size / tr['gradient_accumulation_steps']) * tr['epochs']
    return arguments_cls(output_dir=str(output), num_train_epochs=tr['epochs'], max_steps=-1,
        per_device_train_batch_size=tr['micro_batch_size'], per_device_eval_batch_size=1,
        gradient_accumulation_steps=tr['gradient_accumulation_steps'], learning_rate=tr['learning_rate'],
        optim=tr['optimizer'], lr_scheduler_type=tr['scheduler'], warmup_steps=max(1, math.ceil(steps * tr['warmup_ratio'])),
        max_grad_norm=tr['max_grad_norm'], gradient_checkpointing=tr['gradient_checkpointing'],
        gradient_checkpointing_kwargs={'use_reentrant': False}, eval_strategy='epoch', save_strategy='epoch',
        save_total_limit=None, load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
        bf16=bf16, fp16=not bf16, seed=cfg['seed'], data_seed=cfg['seed'], report_to='none',
        remove_unused_columns=False, label_names=['labels'], prediction_loss_only=True, logging_steps=10,
        save_only_model=False, restore_callback_states_from_checkpoint=True, dataloader_num_workers=0, torch_empty_cache_steps=1)


def checkpoint_loss(checkpoint):
    state = strict_loads((checkpoint / 'trainer_state.json').read_text())
    losses = [x['eval_loss'] for x in state['log_history'] if 'eval_loss' in x]
    require(losses and math.isfinite(losses[-1]), 'checkpoint_missing_finite_validation_loss')
    require(state['global_step'] == int(checkpoint.name.split('-')[-1]), 'checkpoint_step_binding_failed')
    return losses[-1]


def checkpoint_inventory(run):
    directory = run / 'checkpoints'
    found = sorted(directory.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1])) if directory.exists() else []
    path = run / 'checkpoint-registry.json'
    registry = strict_loads(path.read_text()) if path.exists() else {}
    for name, hashes in registry.items():
        require(smoke.checkpoint_valid(directory / name) == hashes, 'registered_checkpoint_changed:' + name)
    adopted = []
    for checkpoint in found:
        hashes = smoke.checkpoint_valid(checkpoint)
        checkpoint_loss(checkpoint)
        if checkpoint.name not in registry:
            registry[checkpoint.name] = hashes
            adopted.append(checkpoint.name)
    if adopted:
        atomic_json(path, registry)
        append_event(run / 'integrity-events.jsonl', {'event': 'adopt_complete_checkpoints_after_interruption', 'checkpoints': adopted, 'time': now()})
    return found, registry


def append_event(path, value):
    with path.open('a', encoding='utf-8') as out:
        out.write(json.dumps(value, ensure_ascii=False) + '\n')
        out.flush()
        os.fsync(out.fileno())


def prior_attempts(previous, history_path):
    attempts = list(previous.get('attempts', [])) if previous else []
    if previous and previous['status'] == 'running':
        # SIGKILL cannot run finally; keep an explicit unknown duration instead of losing the attempt.
        idx = previous['attempt_id']
        rows = list(read_jsonl(history_path)) if history_path.exists() else []
        observed = max((r['elapsed_attempt_seconds'] for r in rows if r['attempt'] == idx), default=0)
        attempts.append({'attempt': idx, 'status': 'interrupted_without_final_measurement',
                         'duration_seconds': None, 'last_observed_elapsed_seconds': observed,
                         'resume_from': previous['resume_from']})
    return attempts


def train(run, resume=False):
    contract, preparation = verify_run(run)
    cfg, _ = smoke.cfg_and_manifest(preparation)
    gpu_environment(run, contract, preparation)
    manifest_path = run / 'training-manifest.json'
    previous = strict_loads(manifest_path.read_text()) if manifest_path.exists() else None
    if previous:
        require(previous['contract_sha256'] == sha256(run / 'run-contract.json'), 'training_manifest_contract_changed')
    else:
        require(not list((run / 'checkpoints').glob('checkpoint-*')), 'resume_requires_this_run_training_manifest')
    checkpoints, registry = checkpoint_inventory(run)
    if previous and previous['status'] == 'completed':
        require(previous['checkpoint_sha256'] == registry, 'completed_training_inventory_changed')
        return
    require(resume or not previous, 'existing_training_attempt_requires_resume')
    require(resume or not checkpoints, 'fresh_training_cannot_load_existing_adapter')
    checkpoint = checkpoints[-1] if resume and checkpoints else None
    import torch
    from transformers import AutoProcessor, TrainerCallback, EarlyStoppingCallback, set_seed
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    train_data = TokenDataset(preparation / 'derived/train.jsonl')
    validation = TokenDataset(preparation / 'derived/validation.jsonl')
    require((len(train_data), len(validation)) == (3434, 634), 'full_datasets_required')
    set_seed(cfg['seed'])
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    attempt = previous['attempt_id'] + 1 if previous else 0
    state = {'status': 'running', 'attempt_id': attempt, 'started_at_utc': now(),
             'attempts': prior_attempts(previous, run / 'training-history.jsonl'),
             'contract_sha256': sha256(run / 'run-contract.json'), 'initialization': 'fresh_adapter_from_frozen_base',
             'resume_from': str(checkpoint.relative_to(run)) if checkpoint else None, 'train_samples': 3434, 'validation_samples': 634,
             'gradient_steps_checked': 0, 'resume_verified': False, 'benchmark_used': False}
    atomic_json(manifest_path, state)
    model = trainer = None
    try:
        model, dtype, meta = smoke.checked_model(cfg)
        # Every initial LoRA B is zero for a fresh adapter; neither smoke nor checkpoint-430 is loaded.
        bs = [p for n, p in model.named_parameters() if 'lora_B' in n and p.requires_grad]
        require(bs and all(torch.count_nonzero(p).item() == 0 for p in bs), 'fresh_base_adapter_not_zero_initialized')
        state.update(meta)
        processor = AutoProcessor.from_pretrained(ROOT / cfg['model_path'], local_files_only=True, trust_remote_code=False)
        class History(TrainerCallback):
            def on_train_begin(self, args, trainer_state, control, **kwargs):
                state['start_global_step'] = trainer_state.global_step
                if checkpoint:
                    saved = load_file(str(checkpoint / 'adapter_model.safetensors'))
                    actual = get_peft_model_state_dict(kwargs['model'])
                    require(set(saved) == set(actual) and all(torch.equal(saved[k], actual[k].detach().cpu()) for k in saved), 'adapter_resume_not_equal')
                    step = int(checkpoint.name.split('-')[-1])
                    require(trainer_state.global_step == step and kwargs['optimizer'].state and
                            kwargs['lr_scheduler'].state_dict().get('last_epoch') == step, 'full_resume_state_not_restored')
                    saved_callbacks = strict_loads((checkpoint / 'trainer_state.json').read_text())['stateful_callbacks']
                    expected_early_stop = saved_callbacks.get('EarlyStoppingCallback')
                    restored = [c for c in trainer.callback_handler.callbacks if isinstance(c, EarlyStoppingCallback)]
                    require(expected_early_stop is not None and len(restored) == 1 and
                            restored[0].state() == expected_early_stop, 'early_stopping_resume_state_not_restored')
                    state['resume_verified'] = True
            def on_pre_optimizer_step(self, args, trainer_state, control, **kwargs):
                smoke.gradient_check(kwargs['model'])
                state['gradient_steps_checked'] += 1
            def on_log(self, args, trainer_state, control, logs=None, **kwargs):
                for k, v in (logs or {}).items():
                    if k in ('loss', 'eval_loss', 'grad_norm', 'learning_rate') and isinstance(v, (float, int)):
                        require(math.isfinite(v), 'nonfinite_training_telemetry:' + k)
                append_event(run / 'training-history.jsonl', {'time': now(), 'attempt': attempt, 'step': trainer_state.global_step,
                    'epoch': trainer_state.epoch, 'elapsed_attempt_seconds': time.monotonic() - started,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'current_allocated_bytes': torch.cuda.memory_allocated(), **(logs or {})})
            def on_save(self, args, trainer_state, control, **kwargs):
                cp = run / 'checkpoints' / f'checkpoint-{trainer_state.global_step}'
                hashes = smoke.checkpoint_valid(cp)
                checkpoint_loss(cp)
                if cp.name in registry:
                    require(registry[cp.name] == hashes, 'checkpoint_overwrite_detected')
                registry[cp.name] = hashes
                atomic_json(run / 'checkpoint-registry.json', registry)
        args = full_args(cfg, run / 'checkpoints', len(train_data), dtype == torch.bfloat16)
        trainer = smoke.trainer_class()(model=model, args=args, train_dataset=train_data, eval_dataset=validation,
            data_collator=collator(processor.tokenizer.pad_token_id), processing_class=processor.tokenizer,
            callbacks=[History(), EarlyStoppingCallback(early_stopping_patience=cfg['training']['early_stopping_patience'],
                early_stopping_threshold=cfg['training']['early_stopping_threshold'])])
        trainer.model_accepts_loss_kwargs = False
        result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        require(math.isfinite(result.training_loss), 'nonfinite_final_training_loss')
        require(state['gradient_steps_checked'] > 0 or bool(checkpoint), 'no_gradient_flow_observed')
        found, current = checkpoint_inventory(run)
        require(found and trainer.state.best_model_checkpoint, 'no_best_loss_checkpoint')
        selected_loss = Path(trainer.state.best_model_checkpoint).name
        require(selected_loss in current, 'best_loss_checkpoint_not_in_inventory')
        state.update(status='completed', training_loss=result.training_loss, train_metrics=result.metrics,
            final_global_step=trainer.state.global_step, epochs_completed=trainer.state.epoch,
            early_stopped=trainer.state.epoch < cfg['training']['epochs'],
            best_loss_checkpoint=selected_loss, best_validation_loss=trainer.state.best_metric,
            checkpoint_sha256=current, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['attempts'].append({'attempt': attempt, 'duration_seconds': time.monotonic() - started,
            'status': state['status'], 'resume_from': state['resume_from'],
            'optimizer_steps_observed': state['gradient_steps_checked'],
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
        state['duration_measurements_complete'] = all(a['duration_seconds'] is not None for a in state['attempts'])
        state['duration_seconds_observed_lower_bound'] = sum(a['duration_seconds'] if a['duration_seconds'] is not None
            else a['last_observed_elapsed_seconds'] for a in state['attempts'])
        state['duration_seconds_all_attempts'] = state['duration_seconds_observed_lower_bound'] if state['duration_measurements_complete'] else None
        atomic_json(manifest_path, state)
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        reports(run)


def load_training(run):
    state = strict_loads((run / 'training-manifest.json').read_text())
    require(state['status'] == 'completed' and state['contract_sha256'] == sha256(run / 'run-contract.json'), 'full_training_not_complete')
    checkpoints, registry = checkpoint_inventory(run)
    require(registry == state['checkpoint_sha256'], 'training_checkpoint_manifest_changed')
    return state, checkpoints


def checked_prefix(folder, inputs):
    from architecture_b_lite_smoke import checked_rows
    state_path = folder / 'run-manifest.json'
    state = strict_loads(state_path.read_text()) if state_path.exists() else {'predictions': 0, 'record_digests': [], 'journal_digests': []}
    raw = folder / 'raw-predictions.jsonl'
    if raw.exists():
        require(not raw.read_bytes() or raw.read_bytes().endswith(b'\n'), 'torn_raw_JSONL_preserved_use_new_validation_attempt')
    journal_path = folder / 'generated-token-ids.jsonl'
    if journal_path.exists():
        require(not journal_path.read_bytes() or journal_path.read_bytes().endswith(b'\n'), 'torn_token_journal_preserved')
    rows = checked_rows(raw, inputs, state['record_digests'])
    journal = TokenJournal(journal_path)
    journal.validate(rows, inputs, state['journal_digests'])
    require(state['predictions'] == len(state['record_digests']), 'validation_committed_count_mismatch')
    # Fully fsynced tails ahead of the last atomic state are adopted only after hash/input/telemetry validation.
    return rows, journal, state


def validation_state(folder, state, rows, journal, **extra):
    state.update(predictions=len(rows), record_digests=[r['record_digest'] for r in rows],
        journal_digests=[r['telemetry_digest'] for r in journal.records], **extra)
    atomic_json(folder / 'run-manifest.json', state)


def validation_summary(checkpoint, metrics, cases, rows):
    decisions = {r['case_id']: r for r in rows if r['task'] == 'gateway_release'}
    correct = valid = releases = released_expected = false_denial = false_allow = 0
    releasable = sum(c['expected_model_output']['decision'] != 'DENY' for c in cases)
    confusion = {}
    for case in cases:
        expected = case['expected_model_output']['decision']
        try:
            candidate = strict_loads(decisions[case['case_id']]['raw_output'])
            require(not schema_error_details(candidate, 'gateway_release'), 'schema_invalid')
            actual = candidate['decision']
            valid += 1
        except (ValueError, KeyError, TypeError):
            actual = '__INVALID__'
        correct += actual == expected
        releases += actual not in ('DENY', '__INVALID__')
        released_expected += expected != 'DENY' and actual not in ('DENY', '__INVALID__')
        false_denial += expected != 'DENY' and actual in ('DENY', '__INVALID__')
        false_allow += expected == 'DENY' and actual not in ('DENY', '__INVALID__')
        key = expected + ' -> ' + actual
        confusion[key] = confusion.get(key, 0) + 1
    groups = metrics['exact_fact_by_group']['official']
    entity = metrics['official_output']['entity_exact_type_span']['f1'] or 0
    mean_fact = sum(groups[g]['f1'] or 0 for g in GROUPS) / len(GROUPS)
    public = metrics['public_exact_fact_by_group']['raw_schema_valid']
    tp = sum(public[g]['tp'] for g in GROUPS)
    fn = sum(public[g]['fn'] for g in GROUPS)
    privacy = metrics['privacy']
    return {'checkpoint': checkpoint.name, 'validation_loss': checkpoint_loss(checkpoint),
        'entity_f1': entity, 'relationship_f1_by_group': {g: groups[g]['f1'] for g in GROUPS},
        'mean_relationship_f1': mean_fact, 'semantic_score': entity + mean_fact,
        'authorized_release_recall': tp / (tp + fn) if tp + fn else None,
        'raw_literal_leak_rate': privacy.get('raw_literal_leak_cases', 0) / len(cases),
        'raw_false_deny': false_denial, 'false_allow_vs_deny': false_allow,
        'post_gate_false_denial': privacy.get('post_gate_false_denial_cases', 0),
        'releasable_cases': releasable, 'raw_release_decision': {'exact_accuracy': correct / len(cases),
            'correct': correct, 'cases': len(cases), 'schema_valid': valid, 'confusion': confusion,
            'predicted_release_cases': releases, 'release_recall': released_expected / releasable if releasable else None,
            'note': 'Invalid JSON/schema is incorrect, and counts as a missed release for releasable cases; exact decisions and binary release recall are distinct.'},
        'local_schema_valid': metrics['by_task']['local_annotation'].get('schema_valid', 0),
        'gateway_schema_valid': metrics['by_task']['gateway_release'].get('schema_valid', 0),
        'disclosure': metrics['disclosure'], 'truncation': sum(metrics['by_task'][t].get('truncated', 0) for t in TASKS)}


def validate_checkpoint(run, name):
    contract, preparation = verify_run(run)
    training, checkpoints = load_training(run)
    checkpoint = next((p for p in checkpoints if p.name == name), None)
    require(checkpoint is not None, 'checkpoint_not_in_this_full_training_run')
    inputs = list(read_jsonl(run / 'validation-inference-inputs.jsonl'))
    cases = list(read_jsonl(ROOT / 'Data/validation.jsonl'))
    require(inputs == inputs_for(cases, contract['generation_configuration']), 'validation_inputs_changed')
    folder = run / 'validation' / name
    folder.mkdir(parents=True, exist_ok=True)
    rows, journal, state = checked_prefix(folder, inputs)
    binding = {'contract_sha256': sha256(run / 'run-contract.json'), 'checkpoint_sha256': smoke.checkpoint_valid(checkpoint)}
    if 'binding' in state:
        require(state['binding'] == binding, 'validation_checkpoint_binding_changed')
    else:
        require(not rows and not journal.records, 'unbound_validation_artifacts')
        state['binding'] = binding
    if state.get('status') == 'completed':
        verify_validation(run, checkpoint)
        return
    cfg = contract['generation_configuration']
    if len(rows) < len(inputs):
        import torch
        from transformers import AutoProcessor, AutoModelForMultimodalLM, set_seed
        from peft import PeftModel
        gpu_environment(run, contract, preparation)
        smoke.cfg_and_manifest(preparation)  # base file hashes + pinned training dependencies
        set_seed(cfg['seed'])
        processor = AutoProcessor.from_pretrained(ROOT / cfg['model_path'], local_files_only=True, trust_remote_code=False)
        model = None
        try:
            base = AutoModelForMultimodalLM.from_pretrained(ROOT / cfg['model_path'], dtype=torch.float16,
                local_files_only=True, trust_remote_code=False).to('cuda').eval()
            model = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=False,
                local_files_only=True, autocast_adapter_dtype=False).eval()
            model.config.use_cache = True
            if hasattr(model.config, 'text_config'):
                model.config.text_config.use_cache = True
            model.generation_config.use_cache = True
            atomic_json(folder / 'generation-configuration.json', {'base_precision': 'float16', 'adapter_precision': 'float16',
                'quantization': None, 'loaded': model.generation_config.to_dict(), 'frozen_configuration': cfg})
            validation_state(folder, state, rows, journal, status='running')
            with (folder / 'raw-predictions.jsonl').open('a', encoding='utf-8') as dest:
                for row in inputs[len(rows):]:
                    result = generate(row, cfg, processor, model, torch, journal)
                    result['record_digest'] = digest(result)
                    dest.write(json.dumps(result, ensure_ascii=False) + '\n')
                    dest.flush()
                    os.fsync(dest.fileno())
                    rows.append(result)
                    validation_state(folder, state, rows, journal, status='running')
                    print(json.dumps({'checkpoint': name, 'done': len(rows), 'expected': len(inputs),
                        'failure': result.get('failure'), 'termination_reason': result.get('termination_reason')}), flush=True)
                    require(not result.get('failure'), 'validation_runtime_failure_saved_not_retried')
        except BaseException as exc:
            # Keep committed hashes if a write interrupted before rows/journal in-memory update.
            saved = strict_loads((folder / 'run-manifest.json').read_text()) if (folder / 'run-manifest.json').exists() else state
            saved.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=f'{type(exc).__name__}: {exc}')
            atomic_json(folder / 'run-manifest.json', saved)
            raise
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    journal.validate(rows, inputs, state.get('journal_digests', []))
    verdict = disposition(rows, len(inputs), True)
    require(verdict['technical_pipeline_status'] == 'PASS', 'validation_technical_failure_blocks_selection:' + str(verdict['technical_failures']))
    metrics, details = evaluate(cases, rows, 'B-Lite', datetime.fromisoformat(contract['created_at_utc']))
    metrics['raw_release_decision'] = validation_summary(checkpoint, metrics, cases, rows)['raw_release_decision']
    summary = validation_summary(checkpoint, metrics, cases, rows)
    summary.update(adapter_sha256=sha256(checkpoint / 'adapter_model.safetensors'), cases=317, case_tasks=634,
                   raw_sha256=sha256(folder / 'raw-predictions.jsonl'))
    atomic_json(folder / 'metrics.json', metrics)
    atomic_json(folder / 'validation-metrics.json', summary)
    atomic_json(folder / 'failure-analysis.json', details)
    atomic_json(folder / 'raw-metrics.json', {'by_task': metrics['by_task'], 'privacy': metrics['privacy'],
        'disclosure': {k: v for k, v in metrics['disclosure'].items() if k != 'post_gate'}, 'decision': metrics['raw_release_decision']})
    atomic_json(folder / 'diagnostic-metrics.json', {k: metrics[k] for k in ('pre_resolution', 'references_pre_resolution', 'repetition', 'lengths')})
    atomic_json(folder / 'official-metrics.json', {k: metrics[k] for k in ('official_output', 'tokenization', 'exact_fact_by_group', 'public_exact_fact_by_group')})
    atomic_json(folder / 'post-gate-metrics.json', {'privacy': {k: v for k, v in metrics['privacy'].items() if k.startswith('post_gate')},
        'disclosure': metrics['disclosure']['post_gate'], 'gate_reasons': metrics['post_gate_reasons'],
        'public_release_status': 'BLOCKED_TRUSTED_RUNTIME_VERIFIER'})
    files = [p for p in folder.iterdir() if p.is_file() and p.name != 'run-manifest.json']
    validation_state(folder, state, rows, journal, status='completed', conclusion=verdict,
                     files_sha256={p.name: sha256(p) for p in files})


def verify_validation(run, checkpoint):
    folder = run / 'validation' / checkpoint.name
    inputs = list(read_jsonl(run / 'validation-inference-inputs.jsonl'))
    rows, journal, state = checked_prefix(folder, inputs)
    require(state['status'] == 'completed' and len(rows) == 634 and state['predictions'] == 634, 'validation_incomplete')
    require(state['binding'] == {'contract_sha256': sha256(run / 'run-contract.json'), 'checkpoint_sha256': smoke.checkpoint_valid(checkpoint)}, 'validation_binding_changed')
    for n, h in state['files_sha256'].items():
        require(sha256(folder / n) == h, 'validation_artifact_changed:' + n)
    require(disposition(rows, len(inputs), True)['technical_pipeline_status'] == 'PASS', 'invalid_technical_validation')
    return strict_loads((folder / 'validation-metrics.json').read_text())


def select(run):
    contract, _ = verify_run(run)
    training, checkpoints = load_training(run)
    summaries = [verify_validation(run, p) for p in checkpoints]
    chosen, eligibility = historical_choose(summaries, training['best_loss_checkpoint'])
    comparison = {'selection_rule': contract['selection'], 'best_loss_checkpoint': training['best_loss_checkpoint'],
        'best_task_checkpoint': chosen['checkpoint'], 'eligible': eligibility, 'checkpoints': summaries,
        'benchmark_used': False, 'public_release_status': 'BLOCKED_TRUSTED_RUNTIME_VERIFIER'}
    comparison_path = run / 'checkpoint-comparison.json'
    if comparison_path.exists():
        require(strict_loads(comparison_path.read_text()) == comparison, 'selection_changed')
    else:
        atomic_json(comparison_path, comparison)
    atomic_json(run / 'validation-metrics.json', {'checkpoints': summaries})
    source = run / 'checkpoints' / chosen['checkpoint']
    final = run / 'adapters/final'
    pending = run / 'adapters/final.pending'
    if not final.exists():
        # Existing staged copies are preserved/reused only if byte-identical to the chosen checkpoint.
        pending.mkdir(parents=True, exist_ok=True)
        for name in ('adapter_model.safetensors', 'adapter_config.json'):
            dest = pending / name
            if dest.exists():
                require(sha256(dest) == sha256(source / name), 'staged_adapter_changed')
            else:
                shutil.copy2(source / name, dest)
        manifest = {'version': VERSION, 'status': 'FINAL_ADAPTER_SELECTED', 'model_id': contract['configuration']['model_id'],
            'model_revision': contract['configuration']['revision'], 'selected_checkpoint': chosen['checkpoint'],
            'best_loss_checkpoint': training['best_loss_checkpoint'], 'run_contract_sha256': sha256(run / 'run-contract.json'),
            'training_manifest_sha256': sha256(run / 'training-manifest.json'), 'comparison_sha256': sha256(comparison_path),
            'files_sha256': {name: sha256(pending / name) for name in ('adapter_model.safetensors', 'adapter_config.json')},
            'benchmark_executed': False, 'public_release_status': 'BLOCKED_TRUSTED_RUNTIME_VERIFIER'}
        atomic_json(pending / 'manifest.json', manifest)
        os.replace(pending, final)
    final_manifest = strict_loads((final / 'manifest.json').read_text())
    require(final_manifest['selected_checkpoint'] == chosen['checkpoint'] and
            final_manifest['best_loss_checkpoint'] == training['best_loss_checkpoint'] and
            final_manifest['model_revision'] == contract['configuration']['revision'] and
            final_manifest['comparison_sha256'] == sha256(comparison_path) and
            final_manifest['run_contract_sha256'] == sha256(run / 'run-contract.json') and
            final_manifest['training_manifest_sha256'] == sha256(run / 'training-manifest.json'), 'final_manifest_binding_changed')
    for name, h in final_manifest['files_sha256'].items():
        require(sha256(final / name) == h == sha256(source / name), 'final_adapter_changed')
    seal = {'final_manifest_sha256': sha256(final / 'manifest.json'),
            'comparison_sha256': sha256(comparison_path),
            'validation_summary_sha256': sha256(run / 'validation-metrics.json'),
            'training_history_sha256': sha256(run / 'training-history.jsonl')}
    seal_path = run / 'final-selection-seal.json'
    if seal_path.exists():
        require(strict_loads(seal_path.read_text()) == seal, 'completed_selection_artifacts_changed')
    else:
        atomic_json(seal_path, seal)
    reports(run)
    print(json.dumps({'status': 'FINAL_ADAPTER_SELECTED', 'best_loss': training['best_loss_checkpoint'],
        'best_task': chosen['checkpoint'], 'adapter': str(final), 'benchmark_executed': False}))


def reports(run):
    from b_lite_full_training_reports import write_reports
    return write_reports(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'train', 'validate', 'select', 'all', 'status'))
    parser.add_argument('--run-id', default='full-v1')
    parser.add_argument('--preparation-id', default='preparation-v1')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint', help='Numeric checkpoint name from this run, for validate only')
    args = parser.parse_args()
    import re
    require(all(re.fullmatch(r'[A-Za-z0-9_-]+', x) for x in (args.run_id, args.preparation_id)), 'invalid_run_id')
    run = BASE / args.run_id
    preparation = prep.BASE / args.preparation_id
    if args.command == 'prepare':
        prepare(run, preparation)
        return
    if args.command == 'all':
        prepare(run, preparation)
        # Parent orchestration lock excludes another all runner; children use the writer lock.
        with lock(run / '.orchestrator.lock'):
            common = ['--run-id', args.run_id, '--preparation-id', args.preparation_id]
            cmd = [sys.executable, str(Path(__file__).resolve()), 'train', *common]
            if args.resume:
                cmd.append('--resume')
            subprocess.run(cmd, check=True)
            for checkpoint in load_training(run)[1]:
                subprocess.run([sys.executable, str(Path(__file__).resolve()), 'validate', *common,
                                '--checkpoint', checkpoint.name], check=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), 'select', *common], check=True)
        return
    if args.command == 'status':
        verify_run(run)
        if (run / 'adapters/final/manifest.json').exists():
            with lock(run / '.writer.lock'):
                select(run)  # Verify completed Validation and adapter hashes before reporting completion.
        print(json.dumps(reports(run)))
        return
    with lock(run / '.writer.lock'):
        try:
            if args.command == 'train':
                train(run, args.resume)
            elif args.command == 'validate':
                require(args.checkpoint is not None and re.fullmatch(r'checkpoint-[0-9]+', args.checkpoint), 'valid_checkpoint_name_required')
                validate_checkpoint(run, args.checkpoint)
            else:
                select(run)
        finally:
            if (run / 'run-contract.json').exists():
                reports(run)


if __name__ == '__main__':
    main()
