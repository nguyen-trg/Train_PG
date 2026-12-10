"""GPU generation with durable pre-decode token journal; testable with CPU stubs."""
import json
import os
import time
from ..architecture_b.gate import digest
from .json_io import require, strict_loads

VERSION = 'b-lite-termination-telemetry-v1'
MODEL_EOS = 248044
CHAT_END = 248046


def termination(ids, budget, eos_ids):
    require(all(type(i) is int and i >= 0 for i in ids), 'invalid_generated_token_ids')
    require(len(ids)<=budget, 'generated_tokens_exceed_budget')
    configured = list(eos_ids)
    stopped = bool(ids and ids[-1] in configured)
    capped = len(ids) >= budget and not stopped
    positions = {str(i):[n for n,t in enumerate(ids) if t == i] for i in (MODEL_EOS, CHAT_END)}
    first_chat = next(iter(positions[str(CHAT_END)]), None)
    return {'configured_eos_ids':configured,'termination_reason':
                'configured_eos' if stopped else 'generation_cap' if capped else 'unexpected_stop',
            'last_token_id':ids[-1] if ids else None,'eos_reached':stopped,'truncated':capped,
            'special_token_positions':positions,
            'tokens_after_first_chat_end':len(ids)-first_chat-1 if first_chat is not None else None,
            'continued_after_chat_end':first_chat is not None and first_chat < len(ids)-1,
            'output_tokens':len(ids)}


class TokenJournal:
    def __init__(self, path):
        self.path = path
        self.records = []
        self.attempts = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = strict_loads(line)
                require(row['telemetry_digest'] == digest({k:v for k,v in row.items() if k!='telemetry_digest'}), 'token_journal_changed')
                idx = row['record_index']
                require(row['attempt'] == self.attempts.get(idx, 0), 'token_attempt_order')
                self.attempts[idx] = row['attempt'] + 1
                self.records.append(row)

    def save(self, row, ids, telemetry):
        idx = row['record_index']
        record = {'record_index':idx,'case_id':row['case_id'],'task':row['task'],'arm':row.get('arm','main'),
                  'attempt':self.attempts.get(idx,0),'generated_token_ids':ids,'termination':telemetry}
        record['telemetry_digest'] = digest(record)
        with self.path.open('a',encoding='utf-8') as dest:
            dest.write(json.dumps(record)+'\n');dest.flush();os.fsync(dest.fileno())
        self.records.append(record);self.attempts[idx] = record['attempt'] + 1
        return record['telemetry_digest']

    def validate(self, rows, inputs, committed=()):
        require([r['telemetry_digest'] for r in self.records[:len(committed)]] == list(committed), 'committed_journal_changed')
        require(len(committed) <= len(self.records), 'journal_shortened')
        by_hash = {r['telemetry_digest']:r for r in self.records}
        for record in self.records:
            idx = record['record_index']
            require(type(idx) is int and 0 <= idx < len(inputs), 'journal_record_index')
            expect = inputs[idx]
            require((record['case_id'],record['task'],record['arm']) == (expect['case_id'],expect['task'],expect.get('arm','main')), 'journal_input_binding')
            term = termination(record['generated_token_ids'], expect['generation_budget'], expect['eos_ids'])
            require(term == record['termination'], 'journal_termination_mismatch')
        for row in rows:
            key = row.get('telemetry_digest')
            if key is None:
                require(bool(row.get('failure')), 'successful_record_missing_token_ids')
                continue
            require(key in by_hash, 'missing_token_journal_entry')
            record = by_hash[key]
            require(record['record_index'] == row['record_index'], 'prediction_token_binding')
            for k in ('output_tokens','eos_reached','truncated','termination_reason'):
                require(row.get(k) == record['termination'][k], 'prediction_termination_changed')
        return by_hash


def generate(row, cfg, processor, model, torch, journal):
    result = {k:row[k] for k in ('case_id','task','record_index','arm')}
    result['generation_budget'] = row['generation_budget']
    started=time.perf_counter();stage='chat_template';io_seconds=0
    try:
        encoded=processor.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,
                    return_dict=True,return_tensors='pt',enable_thinking=cfg['enable_thinking'])
        n=int(encoded['input_ids'].shape[-1]);result['input_tokens']=n
        stage='input_length';require(n<=cfg['max_input_tokens'],'input_budget_exceeded_no_truncation')
        stage='cuda_transfer';encoded=encoded.to('cuda')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        stage='generation';gstart=time.perf_counter()
        kwargs={'do_sample':False,'max_new_tokens':row['generation_budget'],'pad_token_id':processor.tokenizer.eos_token_id}
        # The main arm deliberately inherits the original model EOS unchanged.
        if row['arm'] != 'main':kwargs['eos_token_id']=row['eos_ids']
        with torch.inference_mode():generated=model.generate(**encoded,**kwargs)
        torch.cuda.synchronize();result['generation_seconds']=time.perf_counter()-gstart
        if hasattr(generated,'sequences'):generated=generated.sequences
        ids=generated[0,n:].detach().cpu().tolist()
        stage='token_journal'
        observed=model.generation_config.eos_token_id
        observed=observed if isinstance(observed,(list,tuple)) else [observed]
        if row['arm']=='main':require(list(observed)==row['eos_ids'],'loaded_model_eos_changed')
        telemetry=termination(ids,row['generation_budget'],row['eos_ids'])
        result.update({k:telemetry[k] for k in ('output_tokens','eos_reached','truncated','termination_reason')})
        before=time.perf_counter();result['telemetry_digest']=journal.save(row,ids,telemetry);io_seconds=time.perf_counter()-before
        # Both IDs and the termination record have been fsynced BEFORE either decode.
        stage='decode';result['raw_output']=processor.decode(ids,skip_special_tokens=True)
        result['raw_output_with_special_tokens']=processor.decode(ids,skip_special_tokens=False)
    except Exception as exc:
        result.update(failure=f'{type(exc).__name__}: {exc}',failure_stage=stage)
        result.setdefault('raw_output','');result.setdefault('truncated',False)
    finally:
        result['latency_seconds']=time.perf_counter()-started
        result['telemetry_persistence_seconds']=io_seconds
        result['latency_excluding_telemetry_io_seconds']=result['latency_seconds']-io_seconds
        result['peak_gpu_vram_bytes']=torch.cuda.max_memory_allocated()
        result['peak_reserved_vram_bytes']=torch.cuda.max_memory_reserved()
    return result
