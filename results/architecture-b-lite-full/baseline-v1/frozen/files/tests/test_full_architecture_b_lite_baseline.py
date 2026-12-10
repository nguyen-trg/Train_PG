"""CPU-only freeze/integrity/report tests; mock predictions never leave pytest tmp_path."""
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import pytest
from privacy_gateway.core import ROOT,read_jsonl,sha256
from privacy_gateway.architecture_b.gate import digest
from privacy_gateway.architecture_b_lite.generation import TokenJournal,termination

sys.path.insert(0,str(ROOT/'scripts'))
import full_architecture_b_lite_baseline as runner


def cases_and_inputs(n=2):
    source=next(read_jsonl(ROOT/'Data/train.jsonl'));cases=[]
    for i in range(n):
        case=deepcopy(source);case['case_id']=f'CPU-TEST-ONLY-{i}';cases.append(case)
    cfg=json.loads(runner.CONFIG.read_text())
    return cases,cfg,runner.make_inputs(cases,cfg)


def record(row,journal,raw='{}'):
    ids=[123,248046];t=termination(ids,row['generation_budget'],row['eos_ids'])
    result={k:row[k] for k in ('record_index','case_id','task','arm')}
    result.update({k:t[k] for k in ('output_tokens','eos_reached','truncated','termination_reason')})
    result.update(raw_output=raw,input_tokens=100,latency_seconds=1,generation_seconds=0.9,
                  peak_gpu_vram_bytes=1234,peak_reserved_vram_bytes=2048,telemetry_digest=journal.save(row,ids,t))
    result['record_digest']=digest(result)
    return result


def save_rows(path,rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def setup_shard(run,inputs,index=0,shards=1):
    (run/'freeze-manifest.json').write_text('{}')
    expected=runner.shard_rows(inputs,index,shards)
    folder=run/'shards'/f's{index:02d}';folder.mkdir(parents=True,exist_ok=True)
    journal=TokenJournal(folder/'generated-token-ids.jsonl')
    runner.checkpoint_state(run,index,expected,[],journal,'running')
    return expected,folder,journal


def test_final_configuration_is_only_approved_EOS_change():
    cfg=json.loads(runner.CONFIG.read_text());base=json.loads((ROOT/'configs/local-qwen35-v6.json').read_text())
    assert cfg['eos_token_id']==[248044,248046] and cfg['pad_token_id']==248046
    assert {k:v for k,v in cfg.items() if k not in ('eos_token_id','pad_token_id')}==base
    broken=deepcopy(cfg);broken['max_new_tokens_by_task']['local_annotation']+=1
    with pytest.raises(ValueError,match='only_EOS'):runner.approved_smoke(broken)


def test_inputs_are_frozen_prompt_and_runtime_only_and_shards_keep_cases():
    cases,cfg,inputs=cases_and_inputs(5)
    runner.validate_inputs(inputs,cases,cfg)
    assert len(inputs)==10 and all(r['eos_ids']==[248044,248046] for r in inputs)
    assert all(r['arm']!='main' for r in inputs)  # reused generate explicitly supplies EOS
    assigned=[]
    for i in range(3):
        shard=runner.shard_rows(inputs,i,3);assigned+=shard
        assert len(shard)%2==0
        assert all(shard[j]['case_id']==shard[j+1]['case_id'] for j in range(0,len(shard),2))
    assert sorted(r['record_index'] for r in assigned)==list(range(10))
    broken=deepcopy(inputs);broken[0]['messages'][-1]['content']=json.dumps({'task':'local_annotation','input':{},'private_ground_truth':{}})
    with pytest.raises(ValueError):runner.validate_inputs(broken,cases,cfg)
    broken=deepcopy(inputs);broken[0]['messages'][0]['content']+='changed'
    with pytest.raises(ValueError):runner.validate_inputs(broken,cases,cfg)


def test_contract_snapshot_and_tamper_detection_precede_benchmark(tmp_path,monkeypatch):
    root=tmp_path/'root';root.mkdir();run=root/'run'
    cfg_path=root/'cfg.json';cfg={'model_path':'model'};cfg_path.write_text(json.dumps(cfg))
    code=root/'fixed-code.py';code.write_text('unchanged prompt/codec')
    model=root/'model';model.mkdir();(model/'local-model-manifest.json').write_text('{}')
    manifest={'file_sha256':{'weights':'fixed'}}
    monkeypatch.setattr(runner,'ROOT',root);monkeypatch.setattr(runner,'CONFIG',cfg_path)
    monkeypatch.setattr(runner,'approved_smoke',lambda _:({'model_file_sha256':manifest['file_sha256']},{}))
    monkeypatch.setattr(runner,'verify',lambda *a:manifest)
    monkeypatch.setattr(runner,'freeze_files',lambda:[cfg_path,code])
    monkeypatch.setattr(runner,'system_prompt',lambda:'fixed system')
    monkeypatch.setattr(runner,'compact_schema',lambda:{'type':'object'})
    monkeypatch.setattr(runner,'software_versions',lambda:{'test':'CPU'})
    runner.seal_contract(run,2)
    assert (run/'frozen/files/fixed-code.py').read_text()=='unchanged prompt/codec'
    runner.verify_contract(run)
    code.write_text('edited')
    with pytest.raises(ValueError,match='frozen_component_changed'):runner.verify_contract(run)
    assert not (run/'inference-inputs.jsonl').exists()
    with pytest.raises(FileExistsError):runner.seal_contract(run,2)


def test_writer_lock_refuses_concurrent_writes(tmp_path):
    with runner.lock(tmp_path/'writer.lock'):
        with pytest.raises(RuntimeError,match='Another writer'):
            with runner.lock(tmp_path/'writer.lock'):pass


def test_sigkill_after_token_fsync_and_after_raw_fsync_can_adopt(tmp_path):
    _,_,inputs=cases_and_inputs(1)
    expected,folder,journal=setup_shard(tmp_path,inputs)
    # TokenJournal.save is durable, but no prediction/checkpoint yet.
    row=record(expected[0],journal)
    _,rows,_,state,reloaded=runner.inspect_shard(tmp_path,0,{'shard_count':1},inputs)
    assert rows==[] and len(reloaded.records)==1
    # A full raw append ahead of state is safe to adopt only after validating both digests.
    save_rows(folder/'raw-predictions.jsonl',[row])
    _,rows,_,state,reloaded=runner.inspect_shard(tmp_path,0,{'shard_count':1},inputs)
    assert len(rows)==1 and state['predictions']==0
    runner.checkpoint_state(tmp_path,0,expected,rows,reloaded,'prepared')
    runner.inspect_shard(tmp_path,0,{'shard_count':1},inputs)
    changed=deepcopy(rows);changed[0]['raw_output']='tampered'
    save_rows(folder/'raw-predictions.jsonl',changed)
    with pytest.raises(ValueError,match='prefix_hash_changed'):runner.inspect_shard(tmp_path,0,{'shard_count':1},inputs)


def test_orphan_attempt_preserved_and_next_attempt_is_separate(tmp_path):
    _,_,inputs=cases_and_inputs(1);expected,folder,journal=setup_shard(tmp_path,inputs)
    record(expected[0],journal)  # interrupted before raw prediction
    _,_,_,_,reloaded=runner.inspect_shard(tmp_path,0,{'shard_count':1},inputs)
    runner.checkpoint_state(tmp_path,0,expected,[],reloaded,'prepared')
    row=record(expected[0],reloaded);save_rows(folder/'raw-predictions.jsonl',[row])
    _,rows,_,_,journal=runner.inspect_shard(tmp_path,0,{'shard_count':1},inputs)
    assert [r['attempt'] for r in journal.records]==[0,1]
    t=runner.termination_metrics(rows,journal)
    assert t['global_orphan_attempts_retained']==1


def test_torn_JSONL_not_repaired_and_wrong_shard_rejected(tmp_path):
    _,_,inputs=cases_and_inputs(2);expected,folder,journal=setup_shard(tmp_path,inputs,0,2)
    raw=folder/'raw-predictions.jsonl';raw.write_bytes(b'{"unfinished"')
    with pytest.raises(ValueError,match='torn_JSONL'):runner.inspect_shard(tmp_path,0,{'shard_count':2},inputs)
    assert raw.read_bytes()==b'{"unfinished"'
    raw.unlink()  # test fixture cleanup only
    record(inputs[2],journal)  # valid global record, but it belongs to shard 1
    with pytest.raises(ValueError,match='foreign_shard'):runner.inspect_shard(tmp_path,0,{'shard_count':2},inputs)


def test_completed_checkpoint_rejects_extra_token_attempt(tmp_path):
    _,_,inputs=cases_and_inputs(1);expected,folder,journal=setup_shard(tmp_path,inputs)
    rows=[record(row,journal) for row in expected];save_rows(folder/'raw-predictions.jsonl',rows)
    runner.checkpoint_state(tmp_path,0,expected,rows,journal,'completed')
    runner.inspect_shard(tmp_path,0,{'shard_count':1},inputs)
    record(expected[-1],journal)
    with pytest.raises(ValueError,match='completed_shard'):runner.inspect_shard(tmp_path,0,{'shard_count':1},inputs)


def test_merge_order_hashes_reports_and_zero_quality_threshold(tmp_path,monkeypatch):
    cases,cfg,inputs=cases_and_inputs(2)
    freeze={'shard_count':2,'configuration':cfg,'policy_evaluation_time_utc':'2026-12-08T00:00:00+00:00','benchmark_sha256':'CPU-test-fixture-not-benchmark'}
    monkeypatch.setattr(runner,'assert_frozen',lambda run:(freeze,cfg,cases,inputs))
    for i in range(2):
        expected,folder,journal=setup_shard(tmp_path,inputs,i,2)
        rows=[record(row,journal,raw='{}') for row in expected]
        save_rows(folder/'raw-predictions.jsonl',rows)
        runner.checkpoint_state(tmp_path,i,expected,rows,journal,'completed')
    runner.merge(tmp_path)
    merged,rows,journal=runner.verify_merge(tmp_path,freeze,inputs)
    assert [r['record_index'] for r in rows]==[0,1,2,3]
    before=sha256(tmp_path/'merged/raw-predictions.jsonl')
    runner.merge(tmp_path)  # idempotent verification, not overwrite
    runner.evaluate_run(tmp_path)
    assert sha256(tmp_path/'merged/raw-predictions.jsonl')==before
    evaluation=json.loads((tmp_path/'evaluation/evaluation-manifest.json').read_text())
    assert evaluation['conclusion']['status']=='FULL_BASELINE_COMPLETED'
    assert evaluation['conclusion']['technical_pipeline_status']=='PASS'
    assert evaluation['conclusion']['public_release_status'].startswith('BLOCKED')
    official=json.loads((tmp_path/'evaluation/official-metrics.json').read_text())
    assert official['by_task']['local_annotation']['schema_valid']==0
    assert official['entity_identity']['entity_exact_type_span']['f1']==0
    for name in ('raw-metrics.json','diagnostic-metrics.json','official-metrics.json','post-gate-metrics.json','termination-metrics.json'):
        assert (tmp_path/'evaluation'/name).is_file()
    runner.evaluate_run(tmp_path)  # verify existing derived artifact hashes
    (tmp_path/'evaluation/raw-metrics.json').write_text('{}')
    with pytest.raises(ValueError,match='evaluation_artifact_changed'):runner.evaluate_run(tmp_path)
