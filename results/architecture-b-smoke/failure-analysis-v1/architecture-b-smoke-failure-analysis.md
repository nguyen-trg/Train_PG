# Architecture B — smoke failure analysis v1

Phạm vi: phân tích CPU toàn bộ **23 local raw predictions** của base model B và đối chiếu cùng 23 inputs/outputs A. Không inference mới, không Benchmark, không fine-tuning. Các predictions, resolver, policy engine, evaluator V2 và fail-closed gate được giữ nguyên.

## Kết luận dựa trên bằng chứng

- **13/23** output chạm 6.144 tokens và không kết thúc bằng EOS đang được cấu hình; cả 13 đều hỏng JSON. Đây là truncation thực tế. Dấu hiệu lặp được thấy trực tiếp trong nhiều output, không chỉ suy từ chiều dài.
- **8/23** output khác đã gặp EOS cấu hình nhưng JSON vẫn chưa đóng xong. Chúng không bị cắt bởi generation cap. Các output này dừng ở 344–1.769 tokens; tăng cap không giải quyết cách model đóng JSON.
- **2/23** output parse được đều sai schema; không có local output nào tới được resolver như một B contract hợp lệ. Không có bằng chứng resolver tính sai span trong run này.
- B thay đổi đồng thời representation, nội dung/ngôn ngữ/chỉ dẫn prompt và cách serialize schema. Đây không phải ablation chỉ thay numeric offsets bằng mention_text. Không thể quy toàn bộ hồi quy cho mention-text hay cho một field riêng.

## Phương pháp và provenance

Nguồn A: `results/local-qwen35/v6a-smoke/`; nguồn B: `results/architecture-b-smoke/base-v1/`. Bộ smoke cũ có Train IDs nhưng là variants khác Train hiện tại; giữ chính xác bộ cũ để so A/B. Không lấy dữ liệu Benchmark. Hash raw A/B được đối chiếu với run manifests trước phân tích.
Đã hash 96 artifacts nguồn/runtime/lịch sử trước và sau audit, kết quả không đổi. Chi tiết SHA-256, từng lỗi JSON/schema, lexical evidence, tokenizer và codec checks ở [analysis-evidence.json](analysis-evidence.json).

Scanner chỉ đọc chuỗi gốc: theo dõi string/escape/delimiter, duplicate keys kể cả trong object chưa đóng, và các object con đã đóng tự nhiên. Không thêm dấu ngoặc, không cắt fence, không nối JSON, không dùng các fragments để sửa prediction hoặc đưa vào runtime. Kiểm tra selector trên object con là diagnostic độc lập, không phải một official resolved output.
Duplicate-object counts là số dư của object con parse được có cùng serialization sau decode/chuẩn hóa whitespace trong cùng loại field; không bao phủ object chưa hoàn tất. Duplicate keys được ghi trước khi Python json.loads áp dụng last-key-wins. Duplicate keys không tự làm Python JSON parser báo lỗi; trong các run dài, lỗi trực tiếp thường là string/delimiter chưa đóng tại cap.

## Từng prediction: termination, JSON, lặp và schema

Ký hiệu: CAP = 6.144 tokens, `eos_reached=false`; EOS = `eos_reached=true` theo EOS của model generation config. `Open` là chuỗi delimiter còn mở sau lexical scan. `Dup key` là tổng lần lặp dư của key trong cùng object; `M/E/F` là object mention/entity/fact trùng hoàn chỉnh dư. Số này là diagnostic trên raw, không phải gold counts.

| # | Case ID | Tokens | Stop | JSON/schema và nguyên nhân trực tiếp | Open | Dup key | M/E/F | Max occurrence |
|---:|---|---:|---|---|---|---:|---|---:|
| 1 | erp-v2-new-train-ordering-v0-ALLOW | 6144 | CAP | JSON: string chưa đóng tại cap; offset 22332 | `{[{[{[{` | 303 | 0/0/0 | 102 |
| 2 | erp-v2-new-train-ordering-v1-CONDITIONAL | 6144 | CAP | JSON: string chưa đóng tại cap; offset 22650 | `{[{[{[{` | 294 | 0/0/0 | 99 |
| 3 | erp-v2-new-train-ordering-v2-DENY | 1769 | EOS | JSON: EOF khi object/array chưa đóng; offset 5193 | `{` | 0 | 0/0/0 | 4 |
| 4 | erp-v2-new-train-quantitative-v0-ALLOW | 6144 | CAP | JSON: string chưa đóng tại cap; offset 21711 | `{[{[{` | 643 | 0/0/0 | 3 |
| 5 | erp-v2-new-train-quantitative-v1-CONDITIONAL | 6144 | CAP | JSON: string chưa đóng tại cap; offset 21701 | `{[{` | 653 | 0/0/0 | 1 |
| 6 | erp-v2-new-train-quantitative-v2-DENY | 1441 | EOS | JSON: EOF khi object/array chưa đóng; offset 4573 | `{` | 0 | 3/1/0 | 3 |
| 7 | erp-v2-new-train-temporal-v0-ALLOW | 362 | EOS | JSON: EOF khi object/array chưa đóng; offset 1111 | `{[` | 0 | 0/0/0 | 1 |
| 8 | erp-v2-new-train-temporal-v1-CONDITIONAL | 344 | EOS | JSON: EOF khi object/array chưa đóng; offset 1071 | `{[` | 0 | 0/0/0 | 3 |
| 9 | erp-v2-new-train-temporal-v2-DENY | 970 | EOS | JSON: EOF khi object/array chưa đóng; offset 2863 | `{[` | 3 | 0/0/0 | 3 |
| 10 | erp-v2-new-train-hierarchical-v0-ALLOW | 156 | EOS | JSON OK; thiếu root measures/facts/issues; extra fields sai tầng | `—` | 0 | 0/0/0 | 1 |
| 11 | erp-v2-new-train-hierarchical-v1-CONDITIONAL | 1151 | EOS | JSON: EOF khi object/array chưa đóng; offset 3617 | `{` | 0 | 0/0/1 | 1 |
| 12 | erp-v2-new-train-hierarchical-v2-DENY | 6144 | CAP | JSON: string chưa đóng tại cap; offset 20306 | `{[{[{[{` | 0 | 3/1/0 | 1 |
| 13 | erp-v2-new-train-cross_reference-v0-ALLOW | 400 | EOS | JSON: EOF khi object/array chưa đóng; offset 1202 | `{[` | 0 | 0/0/0 | 1 |
| 14 | erp-v2-new-train-cross_reference-v1-CONDITIONAL | 6144 | CAP | JSON: string chưa đóng tại cap; offset 17895 | `{[{[{` | 0 | 33/0/0 | 1 |
| 15 | erp-v2-new-train-cross_reference-v2-DENY | 6144 | CAP | JSON: string chưa đóng tại cap; offset 18226 | `{[{[{` | 0 | 0/0/44 | 1 |
| 16 | erp-descendant-v2-0011-v0-ALLOW | 6144 | CAP | JSON: string chưa đóng tại cap; offset 21690 | `{[{` | 653 | 0/0/0 | 1 |
| 17 | erp-descendant-v2-0160-v0-ALLOW | 6144 | CAP | JSON: string chưa đóng tại cap; offset 18932 | `{[{{` | 3 | 0/0/0 | 3 |
| 18 | erp-descendant-v2-0005-v0-ALLOW | 6144 | CAP | JSON: string chưa đóng tại cap; offset 23443 | `{[{[{[{` | 294 | 0/0/0 | 1 |
| 19 | erp-descendant-v2-0075-v0-ALLOW | 6144 | CAP | JSON: string chưa đóng tại cap; offset 17102 | `{[{` | 0 | 0/0/0 | 1 |
| 20 | erp-descendant-v2-0026-v0-ALLOW | 220 | EOS | JSON OK; thiếu root measures/facts/issues; extra fields sai tầng | `—` | 0 | 0/0/0 | 1 |
| 21 | erp-descendant-v2-0027-v0-ALLOW | 6144 | CAP | JSON: string chưa đóng tại cap; offset 18033 | `{[{[{[{` | 0 | 49/31/0 | 1 |
| 22 | erp-descendant-v2-0001-v0-ALLOW | 530 | EOS | JSON: EOF khi object/array chưa đóng; offset 1488 | `{[` | 0 | 0/0/0 | 1 |
| 23 | erp-descendant-v2-0002-v0-ALLOW | 6144 | CAP | JSON: string chưa đóng tại cap; offset 16903 | `{[{[{[{` | 474 | 0/0/0 | 1 |

Các offsets trên là Python Unicode character indices của JSON parser trên raw_output, không phải byte offset hoặc entity span.

Các pattern đã xác minh:

- 9/23 cases có duplicate keys, tổng 3320 lần dư: `{"context_after": 486, "context_before": 392, "occurrence": 490, "operation": 1952}`. Ordering ALLOW/CONDITIONAL lặp cùng key occurrence/context trong một object, lên tới occurrence 102/99; không phải 102/99 mentions hợp lệ.
- Quantitative ALLOW có một chuỗi cùng key/value dài 644 lần; quantitative CONDITIONAL và descendant-0011 có chuỗi dài 653 lần. Các loop `operation=HAS_EMPLOYEE_ID` tiêu tốn phần lớn output và bị cắt giữa string.
- 4 cases có mention objects trùng hoàn chỉnh; 2 cases có fact objects trùng. Cross-reference DENY có 44 fact objects lặp dư; descendant-0027 có 31 entity và 49 mention objects lặp dư. Đây là lặp quan sát trực tiếp, không phải thiếu generation budget đơn thuần.
- Cả 23 output đều bắt đầu bằng object JSON; không thấy prose mở đầu, Markdown fence hoặc think markers. Cả 23 đều sinh context fields (1475 lần xuất hiện key context_before/context_after).

Hai JSON parse được là `erp-v2-new-train-hierarchical-v0-ALLOW` và `erp-descendant-v2-0026-v0-ALLOW`, chỉ 156/220 tokens. Root chỉ có documents. Cả hai thiếu measures, facts, issues; action/token/identity xuất hiện sai ở document và mention. Các entity TOKENIZE lại có token=null: đây là vi phạm invariant resolver, dù trường token nullable trong schema không tự ràng buộc action.
Trên các object con đóng hoàn chỉnh, 11 cases có action/token/identity nằm trong mention; 5 cases có chúng ở document; 10 cases dùng tenant value làm identity. Sai tầng là vi phạm cấu trúc quan sát được. Việc tái dùng tenant value được xác minh, nhưng tự nó không vi phạm kiểu string của identity và không đủ để kết luận sai coreference; ID vốn là nhãn cục bộ do model chọn.

132 mention objects đóng hoàn chỉnh được kiểm tra riêng với source runtime: 116 context/ambiguity failures, 15 invalid occurrences, 1 text không tồn tại; không object nào resolve được nguyên selector. 116 có occurrence hợp lệ khi chỉ kiểm vị trí occurrence, nhưng 116 trong số đó xung đột với context đã khai. Không bỏ context để sửa chúng; guard nhất quán của resolver vẫn giữ nguyên.

Mention-text F1 2,60% hiện dựa trên hai root JSON parse được, không salvage fragments của 21 output còn lại. Nó phản ánh khả năng tạo output đo được theo representation này, không tách riêng năng lực nhận dạng tên khỏi thất bại JSON. Không dùng tỷ lệ này để kết luận nhận diện ngữ nghĩa của model chỉ đạt 2,60%.

## Độ dài A/B: input, reference output và generation thực tế

Token counts dùng chính tokenizer local đã pin. Input được render lại bằng chat template và đối chiếu đúng với input_tokens của từng record. Reference output được dẫn xuất từ labels chỉ để đo độ dài của một output đúng cấu trúc và làm fixture; không phải model output, không vào prompt và không sửa raw. Compact = JSON separators không khoảng trắng; spaced = json.dumps mặc định. Reference content không gồm EOS; generated counts là telemetry gốc, gồm termination token khi có.

| Đại lượng local | Min | Median | Mean | Max | Total |
|---|---:|---:|---:|---:|---:|
| A input | 3794 | 3895 | 3887.52 | 3946 | 89413 |
| B input | 3893 | 3994 | 3986.52 | 4045 | 91690 |
| A reference compact | 542 | 2017 | 1845.04 | 2639 | 42436 |
| B reference compact | 536 | 2845 | 2730.22 | 4797 | 62795 |
| A reference spaced | 688 | 2585 | 2311.61 | 3291 | 53167 |
| B reference spaced | 677 | 3354 | 3188.83 | 5440 | 73343 |
| A generated | 339 | 454 | 669.04 | 3277 | 15388 |
| B generated | 156 | 6144 | 3791.96 | 6144 | 87215 |

B input chỉ tăng 99 tokens/case (+2.55%). Reference B compact tăng 47.98% so A: thay evidence spans bằng source strings có chi phí thật; không thể coi mention-text luôn ngắn hơn numeric offsets. Nhưng cả 23 B reference đều dưới cap, kể cả spaced max 5.440 < 6.144. Không có bằng chứng cap bất khả thi cho các reference này. Đây không phải một bound cho mọi output hợp lệ mà model có thể chọn.
Generated output B tăng 5.67 lần, trong khi latency tăng 4.92 lần (18.68s → 91.88s). Throughput end-to-end A/B là khoảng 35,82/41,27 tokens/s, nên không quan sát thấy GPU decode chậm đi. Kết quả phù hợp với output dài/lặp là yếu tố chính của latency. Chưa có profiler tách ảnh hưởng causal của từng prompt field.

A cũng có 0/23 local outputs đúng schema. Output A ngắn không phải bằng chứng hoàn thành cùng lượng annotation hiệu quả hơn; so reference serialization ở trên mới tách một phần chi phí representation khỏi model under-generation. Đây là base model comparison, không phải so với adapter checkpoint-430.

| Case ID | Input A/B | Reference compact A/B | Reference spaced B | Generated A/B |
|---|---|---|---:|---|
| erp-v2-new-train-ordering-v0-ALLOW | 3863/3962 | 2295/3371 | 3934 | 442/6144 |
| erp-v2-new-train-ordering-v1-CONDITIONAL | 3890/3989 | 2298/3374 | 3935 | 443/6144 |
| erp-v2-new-train-ordering-v2-DENY | 3905/4004 | 2580/3973 | 4603 | 559/1769 |
| erp-v2-new-train-quantitative-v0-ALLOW | 3887/3986 | 2226/3368 | 3909 | 457/6144 |
| erp-v2-new-train-quantitative-v1-CONDITIONAL | 3923/4022 | 2347/3617 | 4183 | 478/6144 |
| erp-v2-new-train-quantitative-v2-DENY | 3908/4007 | 2309/3579 | 4142 | 480/1441 |
| erp-v2-new-train-temporal-v0-ALLOW | 3853/3952 | 1979/2845 | 3309 | 455/362 |
| erp-v2-new-train-temporal-v1-CONDITIONAL | 3868/3967 | 1978/2844 | 3306 | 454/344 |
| erp-v2-new-train-temporal-v2-DENY | 3860/3959 | 2016/2882 | 3351 | 453/970 |
| erp-v2-new-train-hierarchical-v0-ALLOW | 3794/3893 | 1694/1907 | 2395 | 706/156 |
| erp-v2-new-train-hierarchical-v1-CONDITIONAL | 3818/3917 | 542/536 | 677 | 351/1151 |
| erp-v2-new-train-hierarchical-v2-DENY | 3810/3909 | 1722/1935 | 2428 | 339/6144 |
| erp-v2-new-train-cross_reference-v0-ALLOW | 3901/4000 | 882/1146 | 1366 | 430/400 |
| erp-v2-new-train-cross_reference-v1-CONDITIONAL | 3912/4011 | 885/1150 | 1370 | 430/6144 |
| erp-v2-new-train-cross_reference-v2-DENY | 3917/4016 | 668/766 | 927 | 430/6144 |
| erp-descendant-v2-0011-v0-ALLOW | 3895/3994 | 2457/4040 | 4640 | 2315/6144 |
| erp-descendant-v2-0160-v0-ALLOW | 3937/4036 | 2639/4797 | 5440 | 3277/6144 |
| erp-descendant-v2-0005-v0-ALLOW | 3924/4023 | 2337/3898 | 4442 | 359/6144 |
| erp-descendant-v2-0075-v0-ALLOW | 3946/4045 | 2449/4223 | 4804 | 359/6144 |
| erp-descendant-v2-0026-v0-ALLOW | 3861/3960 | 2017/2792 | 3354 | 893/220 |
| erp-descendant-v2-0027-v0-ALLOW | 3860/3959 | 2017/2810 | 3372 | 350/6144 |
| erp-descendant-v2-0001-v0-ALLOW | 3943/4042 | 1053/1480 | 1737 | 461/530 |
| erp-descendant-v2-0002-v0-ALLOW | 3938/4037 | 1046/1462 | 1719 | 467/6144 |

## Prompt/schema, chat template và non-thinking

| System content, standalone tokens | A | B |
|---|---:|---:|
| Instructions trước schema | 900 | 128 |
| Schema được gửi thực tế | 2531 | 3402 |
| Toàn system | 3432 | 3531 |
| Cùng schema minified | 2531 | 2519 |
| Schema minified bỏ title/default/description/discriminator annotations | 1944 | 1951 |

Các token counts theo phần được tokenize riêng nên không giả định cộng tuyệt đối ở mọi boundary. B schema có 88 title annotations. A serialize schema compact; B dùng json.dumps mặc định có spaces, làm riêng B schema tăng 883 tokens so cùng schema minified. Minify chỉ thay cách trình bày prompt, không được sửa official schema. Việc bỏ annotations trong bảng chỉ là phép đo trên bản sao, không triển khai schema mới.
B gửi đúng schema từ annotation_schema(), giữ mộtOf cho sáu fact groups, nested $defs/$ref, entity/measure references, evidence selectors, defaults và optional attributes. Đây là hướng dẫn generation trong system prompt, không phải constrained decoding; schema validation chỉ xảy ra sau generation. JSON Schema không ràng buộc occurrence <= số lần xuất hiện, token grammar theo entity_type, action TOKENIZE→token không null, referential integrity hoặc semantic truth.
So với A, B bỏ phần lớn procedural/business instructions và dùng bản tóm tắt tiếng Anh 128 tokens, trong khi giữ một schema lớn. Không có nonempty serialization example; action/identity/token ở entity level chỉ được mô tả gián tiếp qua schema. Property order vẫn đặt mentions trước action/token/identity. Nhầm nesting quan sát được phù hợp với gánh nặng này, nhưng chưa có ablation chứng minh từng thay đổi là nguyên nhân.

Tokenizer files/chat template match artifacts của B; template hiện tại cũng bằng template lưu trong A. Hai runner đều apply_chat_template(add_generation_prompt=True, enable_thinking=False), rồi generate(do_sample=False,max_new_tokens=6144,pad_token_id=tokenizer.eos_token_id). Suffix thực tế là `'<|im_start|>assistant\n<think>\n\n</think>\n\n'`. Empty think wrapper là output của template cho non-thinking; không phải bằng chứng thinking được bật. Không thấy think/fence markers trong 23 raw outputs.
Model context capacity từ config là 262,144 positions; max input 4.045 + generation cap 6.144 = 10.189, dưới mức đó. Không có inference exception/OOM trong run. Context window overflow không được số liệu hiện tại hỗ trợ.

### EOS: discrepancy đã xác minh, ảnh hưởng causal chưa xác minh

- Loaded model generation_config.eos_token_id = **248044**, token `<|endoftext|>`.
- Tokenizer eos_token_id = **248046**, token `<|im_end|>`; tokenizer pad token là `<|endoftext|>` / 248044.
- Runner truyền pad_token_id=248046 nhưng không override eos_token_id; tiêu chí eos_reached so với model 248044. A cũng dùng logic này và cả 23 local A records gặp EOS cấu hình.
- Do đó 10 EOS=true của B nghĩa là kết thúc ở 248044; không được diễn giải là đã đo kết thúc ở tokenizer chat-end 248046. 13 EOS=false/cap không cho biết token 248046 có xuất hiện trước đó hay không.
- Raw decode dùng skip_special_tokens=True và không lưu completion token IDs. Không thể phục hồi các special tokens đã bị loại bằng re-tokenize raw text. Không thể xác minh giả thuyết model tiếp tục sau `<|im_end|>` từ artifacts hiện có.
- Đây là bất nhất termination contract cần điều tra riêng, không đủ bằng chứng để gọi là nguyên nhân duy nhất hoặc nguyên nhân của hồi quy A→B. Không thay EOS/padding/config trong audit. Nếu sau này đổi termination IDs, phải version một thí nghiệm riêng, tránh gộp với thay representation.
- File effective-generation-config.json được ghi trước per-call overrides: do_sample/max_new_tokens null trong đó không chứng minh sampling được bật hoặc cap bị thiếu. Code/manifest/record budget cho thấy overrides greedy/cap được áp dụng. Không có explicit repetition penalty/ngram blocker/stop-string override; đây là cấu hình quan sát được, không phải causal diagnosis.

## Phần phức tạp có thể bỏ mà không bỏ nhiệm vụ

| Thành phần | Chi phí/vi phạm quan sát | Hướng proposal |
|---|---|---|
| occurrence + context_before + context_after | Cả 23 output sinh contexts; 116 selectors xung đột context | Một occurrence bắt buộc; không phát sinh context trong output mới |
| document_id lặp mỗi mention | Field dư trong mention cùng entity/document | Inherit document_id từ entity; explicit document trong evidence |
| evidence text lặp cho nhiều facts | B reference evidence strings làm output tăng dù bỏ tokenized_text | Quote table lossless, fact chỉ ghi quote IDs |
| Nhiều tầng document→entity→mention | action/token/identity chảy xuống mention/document | Flat named entity objects, tuple mention hai phần |
| Schema dump có spaces/titles/defaults | 3402 tokens, chỉ 128 tokens hướng dẫn | Prompt contract ngắn + layout + group signatures; validator chính thức giữ nguyên |
| identity vs refs.entity_id; scope/tenant | 10 outputs dùng tenant làm identity | Khẳng định mapping id cục bộ và reference convention |
| Mô tả giữ output uncertain trong issues | Không cần viết lại câu nguồn trong context/detail | Ngắn, có căn cứ; không mở thêm arbitrary fields hoặc self-authorization |

## Phân biệt xác minh và giả thuyết

**Đã xác minh:** malformed JSON/EOF và cap theo bảng 23 cases; duplicated keys/objects, nesting sai và selector failures; +99 input tokens; output/latency ratios; reference targets dưới cap; schema whitespace overhead; EOS IDs không trùng; template/non-thinking settings và hashes; không raw/gold repair.
**Giả thuyết cần thí nghiệm sau này:** thiếu procedural example, schema-heavy prompt/property order hoặc ngôn ngữ hướng dẫn làm model 0,8B khó theo contract; optional context làm loop tệ hơn; model tiếp tục sau chat-end 248046 vì stopping ID; B-Lite giúp generation ổn định. Chưa có ablation, log token IDs hoặc inference B-Lite để xác nhận các giả thuyết đó.
**Không được kết luận:** model 0,8B không thể học mention-text; resolver sai; chỉ tăng cap sẽ giải quyết; JSON correctness bằng privacy safety; confirmed unauthorized facts=0 nghĩa là không leak. Trusted Runtime Verifier vẫn thiếu và gate tiếp tục fail-closed.

## Kiểm tra và điểm dừng

17 offline scanner/codec unit tests pass, không failure/skip. Prototype compact→B-v1→resolver giữ nguyên→official round-trip chính xác 23 historical smoke fixtures + 1.717 Train + 317 Validation fixtures, bao gồm sáu nhóm relationship. Đây là tests dựng từ labels, không có prediction của model B-Lite. Phạm vi lossless được ghi rõ trong proposal.
Reproduce chỉ CPU: `CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/architecture_b_smoke_analysis.py`, tests tại `tests/test_architecture_b_smoke_analysis.py`; render reports bằng `scripts/architecture_b_smoke_analysis_reports.py`.
Đã dừng ở phân tích/proposal. Không đổi cap, decoding, raw outputs, official schemas, runtime resolver/policy/evaluator/gate; không triển khai B-Lite vào runner, không inference mới, fine-tuning hay Full Benchmark.
