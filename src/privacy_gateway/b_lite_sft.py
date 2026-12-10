"""B-Lite SFT tokenization/masking; no benchmark dependency or runtime gold repair."""
from __future__ import annotations
import hashlib
import json
from .architecture_b_lite.contract import messages as local_messages
from .architecture_b_lite.json_io import require
from .prompt_v6 import prompt_v6

VERSION='b-lite-sft-v1'


def task_messages(model_input,task):
    require(task in ('local_annotation','gateway_release'),'invalid_task')
    return local_messages(model_input) if task=='local_annotation' else prompt_v6({'model_input':model_input},task,'v6a')


def token_record(processor,model_input,task,answer,case_id):
    messages=task_messages(model_input,task)
    settings={'tokenize':True,'return_dict':True,'return_tensors':'pt','enable_thinking':False}
    prefix=processor.apply_chat_template(messages,add_generation_prompt=True,**settings)['input_ids'][0].tolist()
    full=processor.apply_chat_template(messages+[{'role':'assistant','content':answer}],add_generation_prompt=False,**settings)['input_ids'][0].tolist()
    require(full[:len(prefix)]==prefix,'chat_template_prefix_mismatch')
    eos=processor.tokenizer.eos_token_id
    positions=[i for i in range(len(prefix),len(full)) if full[i]==eos]
    require(eos==248046 and len(positions)==1,'assistant_chat_end_missing_or_repeated')
    end=positions[0]+1
    suffix=processor.decode(full[end:],skip_special_tokens=False)
    require(suffix in ('','\n'),'unexpected_template_suffix_after_EOS')
    ids=full[:end]  # Only remove the template's final newline, never target content.
    require(processor.decode(ids[len(prefix):-1],skip_special_tokens=False)==answer,'assistant_content_token_roundtrip_failed')
    labels=[-100]*len(prefix)+ids[len(prefix):]
    row={'case_id':case_id,'task':task,'input_ids':ids,'labels':labels,'prompt_tokens':len(prefix),'completion_tokens':len(ids)-len(prefix)}
    validate_record(row,eos)
    return row,messages+[{'role':'assistant','content':answer}]


def validate_record(row,eos=248046):
    n=row['prompt_tokens'];ids=row['input_ids'];labels=row['labels']
    require(type(n) is int and 0<n<len(ids) and len(ids)==len(labels),'token_record_shape')
    require(all(type(t) is int and t>=0 for t in ids),'invalid_input_token')
    require(labels[:n]==[-100]*n and labels[n:]==ids[n:],'completion_only_mask_invalid')
    require(ids[-1]==eos and labels[-1]==eos and row['completion_tokens']==len(ids)-n,'EOS_or_completion_length_invalid')
    return True


def text_digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()
