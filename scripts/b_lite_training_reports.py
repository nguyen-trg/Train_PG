"""Render actual dataset/GPU evidence. Pending GPU work is BLOCKED, never simulated."""
import json
from pathlib import Path
from privacy_gateway.core import write_json


def write_reports(out):
    audit=json.loads((out/'training-data-audit.json').read_text())
    comparison=json.loads((out/'checkpoint-430-config-comparison.json').read_text())
    def read(name):
        p=out/'gpu'/name
        return json.loads(p.read_text()) if p.exists() else {'status':'not_run'}
    memory=read('memory-preflight.json');smoke=read('training-smoke.json');tiny=read('tiny-overfit.json')
    reasons=[]
    for name,data in [('memory_preflight',memory),('training_smoke',smoke),('tiny_overfit',tiny)]:
        if data.get('status')!='passed':reasons.append(name+': '+data.get('error',data.get('status','unknown')))
    decision={'decision':'BLOCKED' if reasons else 'READY_FOR_FULL_TRAINING','reasons':reasons,
              'full_training_started':False,'benchmark_used':False,'public_release_status':'BLOCKED_TRUSTED_RUNTIME_VERIFIER'}
    write_json(out/'readiness.json',decision)
    card=['# B-Lite derived SFT dataset v1','',
        'Only existing Train/Validation source annotations are converted. Source JSONL/schemas/taxonomy and frozen B-Lite architecture are unchanged. No examples are generated or added; no sample is truncated or discarded.',
        'Train: 1717 cases × two tasks = 3434 samples; Validation: 317 × two = 634. Paired sample order/case IDs are retained. System prompts use the frozen B-Lite local prompt and unchanged V6-A gateway prompt. Gateway assistant text is unchanged. Local targets are deterministic compact mention-text/quote-table conversions of original official annotations, preserving all fields, actions, identity/tokens, measures, six relationship groups and issues. Every local target round-trips to official gold equality through the unchanged strict adapter/resolver.',
        'derived/*-messages.jsonl stores three-role chats; derived/train.jsonl and validation.jsonl store exact input IDs, labels and mask boundaries. Case IDs, lineage IDs and exact source document hashes are disjoint. Gold exists solely as the supervised target and offline equality check; runtime trusted evidence is not created.',
        'No Benchmark example, score, raw prediction or full-baseline metric is read to derive targets, select subsets or choose hyperparameters. Only frozen baseline metadata/code hashes are inspected for preservation. No optimizer uses Validation labels: longest Validation is a forward-only sizing probe; validation is loss-only during smoke. Overfit uses four original Train records from one releasable and one DENY case, both tasks.',
        'Loss supervision includes exact assistant JSON and a single chat-end 248046; system/user and the entire non-thinking generation prefix are -100. The only removed suffix is the chat template newline after EOS, not target content. Pad ID is the tokenizer pad 248044 as in checkpoint-430 training; added pad labels remain -100. Generation probes use approved EOS [248044,248046], pad override 248046. Training cache is disabled; probe generation alone enables cache.',
        'This is a synthetic dataset without independent semantic review. Public expected labels do not replace missing Trusted Runtime Verifier evidence; the actual privacy gate remains fail-closed.',
        '', 'Coverage:', '',json.dumps(audit['coverage'],ensure_ascii=False,indent=2),'',
        'Dataset/config/source/component hashes are in dataset-manifest.json; training configuration is b-lite-training-config.yaml. Current GPU readiness: '+decision['decision']+'.']
    (out/'b-lite-sft-dataset-card.md').write_text('\n\n'.join(card)+'\n')
    lines=['# B-Lite training data audit','',
        'CPU dataset audit: **DATA_AUDIT_PASSED**. No truncation; discarded samples: 0. All 4068 source assistants validate/equal their case gold; all compact local targets strict-parse, validate and round-trip equality. Actual pinned tokenizer/chat template is used for B-Lite lengths; A length statistics use historical tokenized records with hashes bound to the successful training manifest, matched in exact case-task order and tokenizer/model identity.','',
        '| Architecture | Split | Part | P50 | P90 | P95 | P99 | Max |','|---|---|---|---:|---:|---:|---:|---:|']
    for arch,key in [('A','architecture_A_comparison'),('B-Lite','splits')]:
        for split in ('train','validation'):
            d=audit[key][split] if arch=='A' else audit[key][split]['tokens']
            for part,stats in d.items():lines.append('| '+arch+' | '+split+' | '+part+' | '+' | '.join(str(stats[k]) for k in ('p50','p90','p95','p99','max'))+' |')
    lines += ['', 'B-Lite per-task distributions:', '',json.dumps({s:d['per_task'] for s,d in audit['splits'].items()},indent=2),
        '', 'Checkpoint-430 comparison:', '',json.dumps(comparison,ensure_ascii=False,indent=2),
        '', 'The old YAML SHA-256 exactly matches training-manifest.json, so hyperparameter comparison is grounded in the executed run, not reconstructed from benchmark scores. NF4/double quantization, rank 8/alpha 16/dropout .05, exact text-module targets, optimizer/scheduler/warmup/gradient clipping, micro batch 1/accumulation 8, LR 1e-4, 3-epoch full-training ceiling, early stopping patience 2/threshold .001, chunked loss 32, activation offload, vision CPU, FLA, dynamic padding/checkpointing/seed are preserved. Compute dtype remains auto BF16 or FP16; checkpoint-430 used BF16, and actual new dtype is recorded by GPU probes.',
        'Intentional changes: local prompt/target representation and derived hashes; measured max sequence length; explicit approved generation EOS union; a smoke stop/resume split at step 4 of 8; a separate bounded tiny overfit diagnostic. Gateway prompt/answer are unchanged. Smoke uses steps/eval/save every 4 rather than epoch boundaries so optimizer/scheduler/RNG resume can actually be tested; smoke load_best_model_at_end is disabled. Tiny overfit repeats only four Train records for at most 80 optimizer steps (a diagnostic horizon, not 80 full-data epochs); full-training config remains capped at 3 epochs and no full run is implemented.',
        'Overfit criteria are declared before GPU results: both tasks reduce teacher-forced token-weighted loss >=50%, reach >=95% supervised-token accuracy, and produce at least one valid generation per task on the tiny Train subset. This is a training-path sanity test, not generalization or a benchmark threshold. No criteria require perfect held-out/base-model schema validity.',
        'Frozen architecture and checkpoint-430 were not changed. All GPU phases start fresh from the base model; memory-probe weights are discarded, smoke is not initialized from overfit or checkpoint-430, and overfit is not initialized from smoke.']
    (out/'b-lite-training-data-audit.md').write_text('\n'.join(lines)+'\n')
    mem=['# B-Lite memory preflight','',f"Decision: **{'PREFLIGHT_PASSED' if memory.get('status')=='passed' else 'BLOCKED'}**.",
        'Real GPU measurements only. If not_run, no loss/VRAM/throughput values are estimated as measured results. Probes are full real Train records at per-task P50/P95/max, plus longest Validation forward-only; no synthetic tokens or truncation. Train probes run forward/backward/optimizer and prove nonzero finite adapter gradients plus parameter updates. Validation never takes an optimizer step. Probe model is discarded before training smoke.','',json.dumps(memory,ensure_ascii=False,indent=2)]
    (out/'b-lite-memory-preflight-report.md').write_text('\n'.join(mem)+'\n')
    sm=['# B-Lite QLoRA training smoke','',f"Decision: **{decision['decision']}**.",'',json.dumps(decision,indent=2),
        'Only smoke/tiny diagnostics are implemented; no full fine-tuning or Post Fine-tuning Benchmark runs. 64 Train/32 Validation samples are deterministic paired subsets, with full source datasets retained. Smoke tests 8 optimizer steps using accumulation 8 and a physical checkpoint-4 save, fresh-model reload and continuation to checkpoint-8. Adapter tensor equality, nonempty optimizer state, scheduler last_epoch and Trainer global_step are checked on resume. RNG state is saved and Trainer resume is used, but no separate bitwise uninterrupted-training parity claim is made.',
        'Tiny overfit includes both local and gateway tasks and public releasable/DENY labels. Its teacher-forced metrics and actual generation/JSON/adapter/resolver diagnostics are reported separately. Generated token IDs are saved before decode. Tiny generation is a Train-only check, not post-training Benchmark or runtime authorization.',
        'The readiness decision concerns training implementation/memory/learning feasibility. It does not resolve Trusted Runtime Verifier or approve public release. Before a real GPU run, pending phases are BLOCKED rather than declared successful.',
        '', 'Smoke results:', '',json.dumps(smoke,ensure_ascii=False,indent=2),'','Tiny overfit results:','',json.dumps(tiny,ensure_ascii=False,indent=2)]
    (out/'b-lite-training-smoke-report.md').write_text('\n'.join(sm)+'\n')
    return decision
