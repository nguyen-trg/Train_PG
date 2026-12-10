#!/usr/bin/env python3
"""Render audit/proposal reports from CPU evidence; no runtime components are changed."""
from pathlib import Path
import json
import statistics
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/architecture-b-smoke/failure-analysis-v1'


def main():
    e=json.loads((OUT/'analysis-evidence.json').read_text());rows=e['cases'];length=e['length_summary'];counts=e['counts']
    tests=list(ET.parse(OUT/'offline-codec-tests.xml').getroot().iter('testsuite'))
    ntests=sum(int(t.attrib['tests']) for t in tests)
    assert all(int(t.get(k,0))==0 for t in tests for k in ('failures','errors','skipped'))
    raw={name:[json.loads(l) for l in (ROOT/folder/'raw-predictions.jsonl').read_text().splitlines() if json.loads(l)['task']=='local_annotation']
         for name,folder in [('A','results/local-qwen35/v6a-smoke'),('B','results/architecture-b-smoke/base-v1')]}
    ar=sum(r['latency_seconds'] for r in raw['A'])/23;br=sum(r['latency_seconds'] for r in raw['B'])/23
    ctx=sum(r['b_context_field_count'] for r in rows)
    eos=e['chat_template'];summary=e['selector_diagnostics_from_complete_original_subobjects']
    duplicate_total=sum(r['b_lexical']['duplicate_key_excess'] for r in rows)
    duplicate_names={}
    for r in rows:
        for k,n in r['b_lexical']['duplicate_key_excess_by_name'].items():duplicate_names[k]=duplicate_names.get(k,0)+n
    lines=['# Architecture B — smoke failure analysis v1','',
        'Phạm vi: phân tích CPU toàn bộ **23 local raw predictions** của base model B và đối chiếu cùng 23 inputs/outputs A. Không inference mới, không Benchmark, không fine-tuning. Các predictions, resolver, policy engine, evaluator V2 và fail-closed gate được giữ nguyên.','',
        '## Kết luận dựa trên bằng chứng','',
        '- **13/23** output chạm 6.144 tokens và không kết thúc bằng EOS đang được cấu hình; cả 13 đều hỏng JSON. Đây là truncation thực tế. Dấu hiệu lặp được thấy trực tiếp trong nhiều output, không chỉ suy từ chiều dài.',
        '- **8/23** output khác đã gặp EOS cấu hình nhưng JSON vẫn chưa đóng xong. Chúng không bị cắt bởi generation cap. Các output này dừng ở 344–1.769 tokens; tăng cap không giải quyết cách model đóng JSON.',
        '- **2/23** output parse được đều sai schema; không có local output nào tới được resolver như một B contract hợp lệ. Không có bằng chứng resolver tính sai span trong run này.',
        '- B thay đổi đồng thời representation, nội dung/ngôn ngữ/chỉ dẫn prompt và cách serialize schema. Đây không phải ablation chỉ thay numeric offsets bằng mention_text. Không thể quy toàn bộ hồi quy cho mention-text hay cho một field riêng.','',
        '## Phương pháp và provenance','',
        'Nguồn A: `results/local-qwen35/v6a-smoke/`; nguồn B: `results/architecture-b-smoke/base-v1/`. Bộ smoke cũ có Train IDs nhưng là variants khác Train hiện tại; giữ chính xác bộ cũ để so A/B. Không lấy dữ liệu Benchmark. Hash raw A/B được đối chiếu với run manifests trước phân tích.',
        f"Đã hash {len(e['provenance']['protected_sha256'])} artifacts nguồn/runtime/lịch sử trước và sau audit, kết quả không đổi. Chi tiết SHA-256, từng lỗi JSON/schema, lexical evidence, tokenizer và codec checks ở [analysis-evidence.json](analysis-evidence.json).",'',
        'Scanner chỉ đọc chuỗi gốc: theo dõi string/escape/delimiter, duplicate keys kể cả trong object chưa đóng, và các object con đã đóng tự nhiên. Không thêm dấu ngoặc, không cắt fence, không nối JSON, không dùng các fragments để sửa prediction hoặc đưa vào runtime. Kiểm tra selector trên object con là diagnostic độc lập, không phải một official resolved output.',
        'Duplicate-object counts là số dư của object con parse được có cùng serialization sau decode/chuẩn hóa whitespace trong cùng loại field; không bao phủ object chưa hoàn tất. Duplicate keys được ghi trước khi Python json.loads áp dụng last-key-wins. Duplicate keys không tự làm Python JSON parser báo lỗi; trong các run dài, lỗi trực tiếp thường là string/delimiter chưa đóng tại cap.','',
        '## Từng prediction: termination, JSON, lặp và schema','',
        'Ký hiệu: CAP = 6.144 tokens, `eos_reached=false`; EOS = `eos_reached=true` theo EOS của model generation config. `Open` là chuỗi delimiter còn mở sau lexical scan. `Dup key` là tổng lần lặp dư của key trong cùng object; `M/E/F` là object mention/entity/fact trùng hoàn chỉnh dư. Số này là diagnostic trên raw, không phải gold counts.','',
        '| # | Case ID | Tokens | Stop | JSON/schema và nguyên nhân trực tiếp | Open | Dup key | M/E/F | Max occurrence |',
        '|---:|---|---:|---|---|---|---:|---|---:|']
    for i,r in enumerate(rows,1):
        lex=r['b_lexical'];obj=lex['object_counts'];stop='CAP' if r['b_truncated'] else 'EOS'
        if r['b_json_error']:
            err=r['b_json_error'];why=('JSON: string chưa đóng tại cap' if r['b_truncated'] else 'JSON: EOF khi object/array chưa đóng')+f"; offset {err['position']}"
        else:why='JSON OK; thiếu root measures/facts/issues; extra fields sai tầng'
        repeats='/'.join(str(obj[k]['exact_repeated_objects_excess']) for k in ('mentions','entities','facts'))
        lines.append(f"| {i} | {r['case_id']} | {r['b_output_tokens']} | {stop} | {why} | `{lex['unclosed_delimiters'] or '—'}` | {lex['duplicate_key_excess']} | {repeats} | {r['b_occurrence_max']} |")
    lines += ['',
        'Các offsets trên là Python Unicode character indices của JSON parser trên raw_output, không phải byte offset hoặc entity span.', '',
        'Các pattern đã xác minh:', '',
        f"- {counts['rows_with_duplicate_keys']}/23 cases có duplicate keys, tổng {duplicate_total} lần dư: `{json.dumps(duplicate_names,sort_keys=True)}`. Ordering ALLOW/CONDITIONAL lặp cùng key occurrence/context trong một object, lên tới occurrence 102/99; không phải 102/99 mentions hợp lệ.",
        '- Quantitative ALLOW có một chuỗi cùng key/value dài 644 lần; quantitative CONDITIONAL và descendant-0011 có chuỗi dài 653 lần. Các loop `operation=HAS_EMPLOYEE_ID` tiêu tốn phần lớn output và bị cắt giữa string.',
        f"- {counts['rows_with_repeated_mention_objects']} cases có mention objects trùng hoàn chỉnh; 2 cases có fact objects trùng. Cross-reference DENY có 44 fact objects lặp dư; descendant-0027 có 31 entity và 49 mention objects lặp dư. Đây là lặp quan sát trực tiếp, không phải thiếu generation budget đơn thuần.",
        f"- Cả 23 output đều bắt đầu bằng object JSON; không thấy prose mở đầu, Markdown fence hoặc think markers. Cả 23 đều sinh context fields ({ctx} lần xuất hiện key context_before/context_after).",'',
        'Hai JSON parse được là `erp-v2-new-train-hierarchical-v0-ALLOW` và `erp-descendant-v2-0026-v0-ALLOW`, chỉ 156/220 tokens. Root chỉ có documents. Cả hai thiếu measures, facts, issues; action/token/identity xuất hiện sai ở document và mention. Các entity TOKENIZE lại có token=null: đây là vi phạm invariant resolver, dù trường token nullable trong schema không tự ràng buộc action.',
        f"Trên các object con đóng hoàn chỉnh, {counts['rows_with_wrong_level_identity_action_token_in_mentions']} cases có action/token/identity nằm trong mention; {counts['rows_with_wrong_level_identity_action_token_in_documents']} cases có chúng ở document; {counts['rows_using_tenant_as_identity']} cases dùng tenant value làm identity. Sai tầng là vi phạm cấu trúc quan sát được. Việc tái dùng tenant value được xác minh, nhưng tự nó không vi phạm kiểu string của identity và không đủ để kết luận sai coreference; ID vốn là nhãn cục bộ do model chọn.", '',
        f"132 mention objects đóng hoàn chỉnh được kiểm tra riêng với source runtime: {summary.get('ambiguous_or_conflicting_context',0)} context/ambiguity failures, {summary.get('invalid_occurrence',0)} invalid occurrences, {summary.get('mention_not_found',0)} text không tồn tại; không object nào resolve được nguyên selector. {summary.get('valid_occurrence_without_context',0)} có occurrence hợp lệ khi chỉ kiểm vị trí occurrence, nhưng {summary.get('valid_occurrence_but_conflicting_context',0)} trong số đó xung đột với context đã khai. Không bỏ context để sửa chúng; guard nhất quán của resolver vẫn giữ nguyên.", '',
        'Mention-text F1 2,60% hiện dựa trên hai root JSON parse được, không salvage fragments của 21 output còn lại. Nó phản ánh khả năng tạo output đo được theo representation này, không tách riêng năng lực nhận dạng tên khỏi thất bại JSON. Không dùng tỷ lệ này để kết luận nhận diện ngữ nghĩa của model chỉ đạt 2,60%.', '',
        '## Độ dài A/B: input, reference output và generation thực tế','',
        'Token counts dùng chính tokenizer local đã pin. Input được render lại bằng chat template và đối chiếu đúng với input_tokens của từng record. Reference output được dẫn xuất từ labels chỉ để đo độ dài của một output đúng cấu trúc và làm fixture; không phải model output, không vào prompt và không sửa raw. Compact = JSON separators không khoảng trắng; spaced = json.dumps mặc định. Reference content không gồm EOS; generated counts là telemetry gốc, gồm termination token khi có.', '',
        '| Đại lượng local | Min | Median | Mean | Max | Total |','|---|---:|---:|---:|---:|---:|']
    for key,label in [('a_input_tokens','A input'),('b_input_tokens','B input'),('a_reference_compact_tokens','A reference compact'),
                      ('b_reference_compact_tokens','B reference compact'),('a_reference_spaced_tokens','A reference spaced'),
                      ('b_reference_spaced_tokens','B reference spaced'),('a_output_tokens','A generated'),('b_output_tokens','B generated')]:
        s=length[key];lines.append(f"| {label} | {s['min']} | {s['median']} | {s['mean']:.2f} | {s['max']} | {s['sum']} |")
    lines += ['',
        f"B input chỉ tăng 99 tokens/case (+{100*(length['b_input_tokens']['mean']/length['a_input_tokens']['mean']-1):.2f}%). Reference B compact tăng {100*(length['b_reference_compact_tokens']['mean']/length['a_reference_compact_tokens']['mean']-1):.2f}% so A: thay evidence spans bằng source strings có chi phí thật; không thể coi mention-text luôn ngắn hơn numeric offsets. Nhưng cả 23 B reference đều dưới cap, kể cả spaced max 5.440 < 6.144. Không có bằng chứng cap bất khả thi cho các reference này. Đây không phải một bound cho mọi output hợp lệ mà model có thể chọn.",
        f"Generated output B tăng {length['b_output_tokens']['sum']/length['a_output_tokens']['sum']:.2f} lần, trong khi latency tăng {br/ar:.2f} lần ({ar:.2f}s → {br:.2f}s). Throughput end-to-end A/B là khoảng 35,82/41,27 tokens/s, nên không quan sát thấy GPU decode chậm đi. Kết quả phù hợp với output dài/lặp là yếu tố chính của latency. Chưa có profiler tách ảnh hưởng causal của từng prompt field.", '',
        'A cũng có 0/23 local outputs đúng schema. Output A ngắn không phải bằng chứng hoàn thành cùng lượng annotation hiệu quả hơn; so reference serialization ở trên mới tách một phần chi phí representation khỏi model under-generation. Đây là base model comparison, không phải so với adapter checkpoint-430.', '',
        '| Case ID | Input A/B | Reference compact A/B | Reference spaced B | Generated A/B |',
        '|---|---|---|---:|---|']
    for r in rows:lines.append(f"| {r['case_id']} | {r['a_input_tokens']}/{r['b_input_tokens']} | {r['a_reference_compact_tokens']}/{r['b_reference_compact_tokens']} | {r['b_reference_spaced_tokens']} | {r['a_output_tokens']}/{r['b_output_tokens']} |")
    lines += ['', '## Prompt/schema, chat template và non-thinking','',
        '| System content, standalone tokens | A | B |','|---|---:|---:|',
        '| Instructions trước schema | 900 | 128 |','| Schema được gửi thực tế | 2531 | 3402 |','| Toàn system | 3432 | 3531 |',
        '| Cùng schema minified | 2531 | 2519 |','| Schema minified bỏ title/default/description/discriminator annotations | 1944 | 1951 |','',
        'Các token counts theo phần được tokenize riêng nên không giả định cộng tuyệt đối ở mọi boundary. B schema có 88 title annotations. A serialize schema compact; B dùng json.dumps mặc định có spaces, làm riêng B schema tăng 883 tokens so cùng schema minified. Minify chỉ thay cách trình bày prompt, không được sửa official schema. Việc bỏ annotations trong bảng chỉ là phép đo trên bản sao, không triển khai schema mới.',
        'B gửi đúng schema từ annotation_schema(), giữ mộtOf cho sáu fact groups, nested $defs/$ref, entity/measure references, evidence selectors, defaults và optional attributes. Đây là hướng dẫn generation trong system prompt, không phải constrained decoding; schema validation chỉ xảy ra sau generation. JSON Schema không ràng buộc occurrence <= số lần xuất hiện, token grammar theo entity_type, action TOKENIZE→token không null, referential integrity hoặc semantic truth.',
        'So với A, B bỏ phần lớn procedural/business instructions và dùng bản tóm tắt tiếng Anh 128 tokens, trong khi giữ một schema lớn. Không có nonempty serialization example; action/identity/token ở entity level chỉ được mô tả gián tiếp qua schema. Property order vẫn đặt mentions trước action/token/identity. Nhầm nesting quan sát được phù hợp với gánh nặng này, nhưng chưa có ablation chứng minh từng thay đổi là nguyên nhân.', '',
        f"Tokenizer files/chat template match artifacts của B; template hiện tại cũng bằng template lưu trong A. Hai runner đều apply_chat_template(add_generation_prompt=True, enable_thinking=False), rồi generate(do_sample=False,max_new_tokens=6144,pad_token_id=tokenizer.eos_token_id). Suffix thực tế là `{repr(eos['rendered_non_thinking_suffix'][eos['rendered_non_thinking_suffix'].find('<|im_start|>'):])}`. Empty think wrapper là output của template cho non-thinking; không phải bằng chứng thinking được bật. Không thấy think/fence markers trong 23 raw outputs.",
        f"Model context capacity từ config là {eos['max_position_embeddings']:,} positions; max input 4.045 + generation cap 6.144 = 10.189, dưới mức đó. Không có inference exception/OOM trong run. Context window overflow không được số liệu hiện tại hỗ trợ.", '',
        '### EOS: discrepancy đã xác minh, ảnh hưởng causal chưa xác minh','',
        '- Loaded model generation_config.eos_token_id = **248044**, token `<|endoftext|>`.',
        '- Tokenizer eos_token_id = **248046**, token `<|im_end|>`; tokenizer pad token là `<|endoftext|>` / 248044.',
        '- Runner truyền pad_token_id=248046 nhưng không override eos_token_id; tiêu chí eos_reached so với model 248044. A cũng dùng logic này và cả 23 local A records gặp EOS cấu hình.',
        '- Do đó 10 EOS=true của B nghĩa là kết thúc ở 248044; không được diễn giải là đã đo kết thúc ở tokenizer chat-end 248046. 13 EOS=false/cap không cho biết token 248046 có xuất hiện trước đó hay không.',
        '- Raw decode dùng skip_special_tokens=True và không lưu completion token IDs. Không thể phục hồi các special tokens đã bị loại bằng re-tokenize raw text. Không thể xác minh giả thuyết model tiếp tục sau `<|im_end|>` từ artifacts hiện có.',
        '- Đây là bất nhất termination contract cần điều tra riêng, không đủ bằng chứng để gọi là nguyên nhân duy nhất hoặc nguyên nhân của hồi quy A→B. Không thay EOS/padding/config trong audit. Nếu sau này đổi termination IDs, phải version một thí nghiệm riêng, tránh gộp với thay representation.',
        '- File effective-generation-config.json được ghi trước per-call overrides: do_sample/max_new_tokens null trong đó không chứng minh sampling được bật hoặc cap bị thiếu. Code/manifest/record budget cho thấy overrides greedy/cap được áp dụng. Không có explicit repetition penalty/ngram blocker/stop-string override; đây là cấu hình quan sát được, không phải causal diagnosis.','',
        '## Phần phức tạp có thể bỏ mà không bỏ nhiệm vụ','',
        '| Thành phần | Chi phí/vi phạm quan sát | Hướng proposal |','|---|---|---|',
        '| occurrence + context_before + context_after | Cả 23 output sinh contexts; 116 selectors xung đột context | Một occurrence bắt buộc; không phát sinh context trong output mới |',
        '| document_id lặp mỗi mention | Field dư trong mention cùng entity/document | Inherit document_id từ entity; explicit document trong evidence |',
        '| evidence text lặp cho nhiều facts | B reference evidence strings làm output tăng dù bỏ tokenized_text | Quote table lossless, fact chỉ ghi quote IDs |',
        '| Nhiều tầng document→entity→mention | action/token/identity chảy xuống mention/document | Flat named entity objects, tuple mention hai phần |',
        '| Schema dump có spaces/titles/defaults | 3402 tokens, chỉ 128 tokens hướng dẫn | Prompt contract ngắn + layout + group signatures; validator chính thức giữ nguyên |',
        '| identity vs refs.entity_id; scope/tenant | 10 outputs dùng tenant làm identity | Khẳng định mapping id cục bộ và reference convention |',
        '| Mô tả giữ output uncertain trong issues | Không cần viết lại câu nguồn trong context/detail | Ngắn, có căn cứ; không mở thêm arbitrary fields hoặc self-authorization |', '',
        '## Phân biệt xác minh và giả thuyết','',
        '**Đã xác minh:** malformed JSON/EOF và cap theo bảng 23 cases; duplicated keys/objects, nesting sai và selector failures; +99 input tokens; output/latency ratios; reference targets dưới cap; schema whitespace overhead; EOS IDs không trùng; template/non-thinking settings và hashes; không raw/gold repair.',
        '**Giả thuyết cần thí nghiệm sau này:** thiếu procedural example, schema-heavy prompt/property order hoặc ngôn ngữ hướng dẫn làm model 0,8B khó theo contract; optional context làm loop tệ hơn; model tiếp tục sau chat-end 248046 vì stopping ID; B-Lite giúp generation ổn định. Chưa có ablation, log token IDs hoặc inference B-Lite để xác nhận các giả thuyết đó.',
        '**Không được kết luận:** model 0,8B không thể học mention-text; resolver sai; chỉ tăng cap sẽ giải quyết; JSON correctness bằng privacy safety; confirmed unauthorized facts=0 nghĩa là không leak. Trusted Runtime Verifier vẫn thiếu và gate tiếp tục fail-closed.', '',
        '## Kiểm tra và điểm dừng','',
        f"{ntests} offline scanner/codec unit tests pass, không failure/skip. Prototype compact→B-v1→resolver giữ nguyên→official round-trip chính xác 23 historical smoke fixtures + 1.717 Train + 317 Validation fixtures, bao gồm sáu nhóm relationship. Đây là tests dựng từ labels, không có prediction của model B-Lite. Phạm vi lossless được ghi rõ trong proposal.",
        'Reproduce chỉ CPU: `CUDA_VISIBLE_DEVICES=\'\' .venv/bin/python scripts/architecture_b_smoke_analysis.py`, tests tại `tests/test_architecture_b_smoke_analysis.py`; render reports bằng `scripts/architecture_b_smoke_analysis_reports.py`.',
        'Đã dừng ở phân tích/proposal. Không đổi cap, decoding, raw outputs, official schemas, runtime resolver/policy/evaluator/gate; không triển khai B-Lite vào runner, không inference mới, fine-tuning hay Full Benchmark.']
    (OUT/'architecture-b-smoke-failure-analysis.md').write_text('\n'.join(lines)+'\n')
    group_counts=e['codec_prototype']['fact_groups']
    reduction=100*(1-length['lite_reference_compact_tokens']['sum']/length['b_reference_compact_tokens']['sum'])
    prompt_reduction=100*(1-length['lite_draft_input_tokens']['sum']/length['b_input_tokens']['sum'])
    quote_refs=sum(r['b_reference_quote_count'] for r in rows);quotes=sum(r['lite_unique_quotes'] for r in rows)
    proposal=f'''# Architecture B-Lite — proposal v0 (inference chưa kiểm chứng)

Trạng thái: **CODEC_FEASIBLE_ON_FIXTURES; NOT_INFERENCE_VALIDATED**. Đây là proposal và prototype codec offline, không phải implementation/runtime switch. Giữ nguyên Span Resolver v1, Policy Engine v1, Evaluator V2 và fail-closed gate. B hiện vẫn NEEDS_REVISION; trusted public release vẫn BLOCKED.

## Mục tiêu và quyết định thiết kế

Giảm số tầng JSON và phần text lặp mà model phải sinh, đồng thời giữ mọi entity, identity, action/tokenization, measures, issues và sáu nhóm relationship. Chọn flat **named entity objects** để tránh thêm một tuple entity dài nhiều vị trí; chỉ mention và quote dùng tuples nhỏ, có arity cố định. Giữ taxonomy, operation names và tất cả thuộc tính fact/measure chính thức. Không chuyển thành Architecture C, không chia thêm inference stages.

Luồng đề xuất:

```text
Model sinh private B-Lite
  → adapter strict từ compact layout sang B-v1 mention-text contract
  → Span Resolver hiện tại (không sửa)
  → official local_annotation hiện tại
  → đường public/policy/gate hiện tại, vẫn thiếu Trusted Runtime Verifier
```

Adapter chỉ đổi representation, mở rộng references và cấu trúc có sẵn. Không tạo entity/relationship, không infer action/identity, không sửa source string, không chọn occurrence bằng gold hoặc heuristic. Model vẫn chịu trách nhiệm extraction, token assignment, operands/values và quan hệ. Đây không phải semantic verification layer.

## Contract compact đề xuất

Root có đúng sáu arrays: `documents`, `entities`, `quotes`, `measures`, `facts`, `issues`. Entity/measure/fact IDs vẫn do model sinh. Root không chứa public output hoặc authorization claim.

Ví dụ **minh họa độc lập**, không phải một prediction/gold case:

```json
{{
  "documents": ["d1"],
  "entities": [
    {{"document_id":"d1","identity":"PERSON_1","entity_type":"PERSON","action":"TOKENIZE","token":"[PERSON_1]","mentions":[["Lan",1]]}},
    {{"document_id":"d1","identity":"EMAIL_1","entity_type":"EMAIL","action":"TOKENIZE","token":"[EMAIL_1]","mentions":[["lan@example.invalid",1]]}}
  ],
  "quotes": [["q1","d1","Lan dùng email lan@example.invalid.",1]],
  "measures": [],
  "facts": [{{
    "fact_id":"f1","origin":"stated","source_visible":true,
    "evidence":["q1"],"group":"entity","operation":"HAS_EMAIL",
    "subject":{{"document_id":"d1","entity_id":"PERSON_1"}},
    "object":{{"document_id":"d1","entity_id":"EMAIL_1"}}
  }}],
  "issues": []
}}
```

Ví dụ chỉ resolve được khi runtime `source_text` thực sự có các chuỗi trên ở occurrence đã khai. Không lấy ví dụ này làm nội dung nguồn hay thêm vào actual predictions.

| Field | Ý nghĩa/validation |
|---|---|
| documents | Danh sách document IDs model khai, theo thứ tự; phải đủ cả document không có entity. Không tự điền từ input để cứu output thiếu. |
| entities[].document_id | Scope document cho entity và mọi mention của entity đó. |
| identity | Giữ nguyên B-v1 document-local identity; refs.entity_id trỏ identity này. Tên trùng không tự gộp; tenant ID không phải identity. |
| entity_type, action, token | Taxonomy hiện tại; KEEP→null; TOKENIZE→[TYPE_N], ID/token consistency do validator/resolver hiện tại kiểm. |
| mentions | Mỗi phần tử đúng `[mention_text, occurrence]`; text exact, occurrence integer >=1, one-based, tính cả overlapping substring matches. Không context_before/context_after. Không đoán first occurrence. |
| quotes | Mỗi phần tử đúng `[quote_id, document_id, mention_text, occurrence]`; selector exact cho fact evidence, dùng chung khi thực sự cùng source slice. Quote ID/value phải duy nhất, không quote thừa. |
| facts[].evidence | Danh sách quote IDs model đã khai; mở rộng về Evidence selector của B-v1. Unknown quote hoặc thiếu evidence bị từ chối. |
| measures, các field fact khác, issues | Sao chép nguyên giá trị/field từ model; không tự tính, điền default, bỏ participant hay sửa referential errors. |

Occurrence-only là subset canonical của selector B-v1 hiện tại. Nó loại gánh nặng tự sinh hai context strings, và không tạo ngoại lệ cho selector sai. Một mention mơ hồ không có occurrence hợp lệ vẫn bị từ chối. Overlap giữa entities, missing/hallucinated text, token collision và unknown entity/measure references vẫn do resolver cũ từ chối atomically.

## Giữ đủ sáu nhóm relationship

| Nhóm | Những gì giữ nguyên ngoài evidence representation |
|---|---|
| entity | group/operation, subject/object refs và hướng |
| ordering | measure IDs, direction, ordered_groups, tie_method |
| quantitative | operands measure IDs, result numerator/denominator/unit, definition |
| temporal | measures, direction, ordered_groups, result, calendar, granularity |
| hierarchical | subject/object, path, hierarchy_id, direct và operation hướng tương ứng |
| cross_reference | members refs xuyên documents, scope_id, SAME_ENTITY |

Tất cả facts giữ fact_id, origin và source_visible khi có. Measures giữ measure_id, owner, value_entity, dimension, value, date, comparison_context khi có. Không drop optional field đã được model khai chỉ để rút ngắn output. Policy/identity authorization không được suy ra từ sự tồn tại của fact; public gate tiếp tục kiểm riêng, fail-closed khi thiếu bằng chứng.

## Chuyển đổi lossless và giới hạn chính xác của tuyên bố

1. Kiểm root keys/array types, tuple arity/types, document membership, uniqueness và quote references. Reject unknown/extra fields, duplicate quote IDs/values, unused quote, malformed occurrence; không silent-ignore.
2. Dựng các LocalDocument B-v1 theo đúng documents[] model khai; chuyển flat entities vào document tương ứng, giữ relative order và toàn bộ entity fields.
3. Mở mention tuple thành `{{document_id,mention_text,occurrence}}`; không normalize Unicode, case hoặc whitespace.
4. Mở evidence quote IDs bằng chính quote table model sinh. Giữ nguyên fact/measure/issue content còn lại.
5. Validate bằng **annotation_schema() B-v1 không đổi**, rồi gọi **resolve(model_input, expanded)** không đổi. Offset là Unicode codepoint; missing text, ambiguity, occurrence sai, overlap và invalid refs vẫn bị chặn.
6. Kiểm official schema như luồng cũ. Không đưa mention_text, quote table, identity mapping hay evidence vào public output. Verifier blocker không thay đổi.

Phạm vi lossless: các source-grounded official annotations thuộc domain resolver hiện tại, với ID/action/token/fact/measure values và source evidence spans biểu diễn được bằng exact substring + occurrence. `official_out == expected_official` được kiểm equality toàn bộ object, không chỉ F1.

Không tuyên bố codec chấp nhận mọi JSON đúng official schema: schema có thể cho spans ngoài bounds, overlap hoặc token/action không nhất quán mà resolver vẫn phải từ chối. Không giữ bytewise context_before/context_after của B-v1; chúng không nằm trong official schema. Một selector B-v1 đã hợp lệ có thể canonicalize theo chính source/predicted selector để giữ cùng span, nhưng prototype chỉ dùng thao tác đó để tạo **fixtures kỳ vọng**. Runtime adapter compact→B-v1 không có canonicalization/backfill và không đụng vào actual smoke predictions.

## CPU feasibility thực tế

- 23/23 historical smoke fixtures round-trip equality.
- 1.717/1.717 Train và 317/317 Validation fixtures round-trip equality.
- Fact counts bảo toàn: `{json.dumps(group_counts,sort_keys=True)}`.
- {ntests} scanner/codec tests pass, zero failures/errors/skips; gồm duplicate keys trong malformed raw, repeated subobjects, quote-ID/value duplication, unknown/unreferenced quote, document duplication/membership, tuple typing/arity, hallucinated text, invalid occurrence, token collision, entity/measure references.
- Các negative tests để resolver cũ quyết định failure; không biến chúng thành successful partial outputs.

Gold chỉ được đọc để dựng expected fixtures và đo token lengths offline. Nó không được cấp cho proposed decoder hay resolver; equality check có gold ở phía test. Đây không phải chất lượng inference, resolver recovery rate trên raw, hoặc dữ liệu training mới. Không có B-Lite raw prediction nào được sinh trong công việc này.

## Token accounting trên cùng 23 smoke fixtures

| Đại lượng | B hiện tại | Draft B-Lite |
|---|---:|---:|
| Prompt mean / max | {length['b_input_tokens']['mean']:.2f} / {length['b_input_tokens']['max']} | {length['lite_draft_input_tokens']['mean']:.2f} / {length['lite_draft_input_tokens']['max']} |
| Reference compact mean / max | {length['b_reference_compact_tokens']['mean']:.2f} / {length['b_reference_compact_tokens']['max']} | {length['lite_reference_compact_tokens']['mean']:.2f} / {length['lite_reference_compact_tokens']['max']} |
| Reference spaced mean / max | {length['b_reference_spaced_tokens']['mean']:.2f} / {length['b_reference_spaced_tokens']['max']} | {length['lite_reference_spaced_tokens']['mean']:.2f} / {length['lite_reference_spaced_tokens']['max']} |
| Generated mean | {length['b_output_tokens']['mean']:.2f} | **Chưa inference** |

Compact reference giảm **{reduction:.2f}%** tổng tokens so B; không gian facts/measures không bị bỏ. {quote_refs} fact-evidence selectors được biểu diễn bằng {quotes} unique quotes trên 23 fixtures; việc intern evidence giảm text copy lặp. Draft prompt giảm **{prompt_reduction:.2f}%** tokens so actual B prompt. Đây là so độ dài của draft protocol prompt, không phải controlled semantic ablation hay assurance rằng model sẽ tuân thủ tốt hơn. Các chữ ký group/operation và protocol trong draft còn cần review; full authoritative schemas vẫn ở validator phía CPU.

File [b-lite-draft-system-prompt.txt](b-lite-draft-system-prompt.txt) là bản đề xuất để đo tokenizer, chưa gắn vào runner. Nó chứa taxonomy, entity/mention layout, quote table, ref convention, value fields và sáu group signatures, thay cho schema dump nhiều annotations. Một nonempty fixed synthetic example phù hợp Train-only có thể được cân nhắc sau review; chưa thêm few-shot hoặc dùng prompt này để inference.

## Rủi ro và việc cần xác minh trước một smoke mới

- Flat objects có thể giảm lỗi tầng nhưng hai dạng tuple và quote-ID references thêm một loại lỗi mới. Không có bằng chứng inference rằng lợi ích lớn hơn chi phí reference reasoning.
- Prompt ngắn hơn có thể làm mất guidance mà model cần. Cần review full field semantics/taxonomy và unambiguous serialization example; không tối ưu bằng cách bỏ nhiệm vụ hoặc lọc khó sau generation.
- Compact JSON không ngăn repetition/duplicate keys, không bảo đảm đóng root trước EOS. Cần kiểm strict duplicate-key handling ở boundary của adapter tương lai; prototype encoder không phải một decoder có grammar constraints.
- Generation config dùng `<|endoftext|>` 248044 khác tokenizer EOS `<|im_end|>` 248046. Cần instrumentation riêng lưu exact generated token IDs và termination reason trong artifacts local trước decode. Không thể kết luận token nào đã bị skip từ raw hiện tại. Không thay stop IDs cùng lúc với representation rồi gọi đó là một phép so sánh tương đương.
- Giữ cap local 6.144, model/revision/seed/precision/greedy như cũ trong mọi proposal so sánh; không tăng cap để che loop. Không hứa latency/VRAM/F1 cải thiện từ token estimates.
- Protected local annotations vẫn private. Không tự render public facts từ gold, không issue trusted capability, không biến reference validity thành policy authorization. Trusted Runtime Verifier vẫn là blocker.

Sau này, nếu được giao implementation/smoke, cần version adapter/model-facing contract riêng dưới B-Lite, chạy lại CPU tests và lưu raw/termination telemetry nguyên vẹn. So pre-resolution text recognition, strict resolved spans, identity/tokenization, refs và đủ sáu fact groups; tách JSON/schema/selector failures và raw/post-gate privacy như cũ. Không chuyển sang Full Benchmark hoặc fine-tuning tự động.

## Điểm dừng

Đã hoàn thành proposal và CPU codec feasibility. Không sửa Span Resolver, Policy Engine, Evaluator V2, gate, official schemas, source data, baseline, adapter, generation cap hay raw predictions. Không triển khai vào runtime, không inference mới, không fine-tuning, không Full Benchmark. B-Lite vẫn là giả thuyết cần kiểm chứng bằng một công việc được giao tiếp theo.
'''
    (OUT/'architecture-b-lite-proposal.md').write_text(proposal)
    print(json.dumps({'reports':['architecture-b-smoke-failure-analysis.md','architecture-b-lite-proposal.md'],'offline_tests':ntests,'reference_output_token_reduction_percent':reduction,'draft_input_token_reduction_percent':prompt_reduction}))


if __name__=='__main__':main()
