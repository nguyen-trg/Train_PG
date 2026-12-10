# Privacy Gateway — bàn giao cho session tiếp theo

Cập nhật: 08/12/2026 (Asia/Ho_Chi_Minh).


## Cập nhật mới — Post Fine-tuning Benchmark runner (GPU để người dùng chạy)

- Final adapter full-v1 checkpoint-1290 đã được xác minh, cùng final-selection seal và nguyên trạng frozen B-Lite baseline. Không train lại hoặc sửa frozen components.
- Runner mới `scripts/b_lite_post_benchmark.py`, comparison helper `scripts/b_lite_post_comparison.py`, shell `scripts/run_b_lite_post_benchmark.sh`. Tái sử dụng hạ tầng shard/resume/merge/evaluator của baseline bằng dependency injection trong runtime, không sửa source frozen.
- **249/249 CPU tests pass**, 13 tests mới; JUnit `results/b-lite-post-finetuning-cpu-suite.xml`. Replay toàn bộ 1234 raw Base predictions bằng frozen evaluator khớp metrics lịch sử hoàn toàn. Đã CPU prepare/seal `results/b-lite-post-finetuning/benchmark-v1/`: 617 cases / 644 documents / 1234 inputs / 16 shards. Policy clock giữ chính xác `2026-12-07T18:38:06.341192+00:00`.
- **Chưa GPU post benchmark**. Lệnh user: `CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_post_benchmark.sh`. Resume bằng CHÍNH lệnh này, **không có --resume**. Current mount là `/run/media/trinhnguyen/New Volume/CTIN/PG/Train`, khác New Volume1 trước reboot. RUNBOOK dưới results/b-lite-post-finetuning/.
- GPU loader FP16 base + final FP16 adapter, kiểm tra tensor equality sau FP16 cast, nonzero trained weights, enabled/unmerged active LoRA layers và inference-only. Proof hash nằm trong từng shard state, kiểm tra trước merge/evaluation. No trusted evidence; gate fail-closed. Durable metadata rename có fsync directory.
- Sau GPU tự merge/evaluate/compare: raw/diagnostic/official/post-gate metrics, per-type PRF, six groups + macro, public micro PRF, raw decision accuracy, absolute/relative deltas, errors/privacy/performance, JSON/manifests, Markdown reports và SVG charts. Baseline raw/metrics không ghi đè. Không dùng Validation để tính improvement; không dùng Test hoặc tối ưu dựa Benchmark.
- Dừng sau Post Fine-tuning Benchmark + comparative analysis. Public release vẫn BLOCKED_TRUSTED_RUNTIME_VERIFIER; zero literal leakage không chứng minh an toàn. Đừng sửa code pinned sau khi seal run.

## Cập nhật mới — Full B-Lite QLoRA runner, GPU để người dùng tự chạy

- Người dùng đã chạy smoke và đạt **READY_FOR_FULL_TRAINING**. Đã xác minh actual GPU phase JSON, tiny overfit/generation flags và checkpoint hashes, không chỉ dựa vào readiness label. GPU smoke: RTX 3050 Laptop 3953393664 bytes, BF16, 5411328 trainable parameters; backend/config giữ nguyên.
- Runner mới `scripts/b_lite_full_training.py`, report helper `scripts/b_lite_full_training_reports.py`, shell `scripts/run_b_lite_full_training.sh`. Không sửa smoke runner, frozen architecture/config, data, baseline hoặc checkpoint-430. **236 CPU tests pass** (15 tests mới), JUnit `results/b-lite-full-training-cpu-suite.xml`.
- CPU prepare/seal hoàn tất tại `results/b-lite-full-training/full-v1/`: đủ 3434 Train / 634 Validation, 634 runtime-only Validation inputs; actual tokenizer budgets pass. Config copy byte-identical smoke; `run-contract.json` + seal pin implementation, smoke evidence, data/config and selection rule. **GPU Full Training chưa chạy**; report hiện NOT_RUN, không có adapter giả.
- Lệnh người dùng tự chạy: `CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_full_training.sh`; interrupted resume thêm `--resume`; clean independent run `--run-id full-v2`. Chi tiết `results/b-lite-full-training/RUNBOOK.md`.
- Shell chạy fresh base + new adapter, full 3 epochs maximum, epoch eval/save, EarlyStopping 2/.001; assistant-only chunked loss/offload/checkpointing/NF4/targets reuse smoke helper. Chỉ resume checkpoint từ chính full run, xác minh adapter/optimizer/scheduler/global step/early-stop state. Epoch checkpoints giữ nguyên. Logs tách attempts, kill không ghi duration thì báo unknown/lower bound.
- Sau training, mỗi saved checkpoint được đánh giá toàn bộ 317 Validation cases / 634 predictions bằng frozen FP16 greedy/non-thinking/EOS union/caps, separate fresh processes. Strict codec/resolver/Evaluator V2 reused, token IDs fsync trước decode, raw prefix + hash integrity resume, không retry failed records hoặc gold repair. Technical failures block selection; quality failures giữ nguyên denominator, không có 100% validity gate.
- Selection dùng `qlora_validate.choose` cũ không sửa, pin trước new Validation outputs. Semantic score dùng official resolved entity F1 + mean six-group official exact-fact F1; public utility = raw schema-valid public fact recall. Raw decision accuracy tính invalid là sai, raw/post-gate/diagnostic/official và nonexact/confirmed/unverified tách riêng. Best-loss và best-task ghi riêng, final copy adapter kèm manifests + final seal. Không tuyên bố selection là safety approval.
- `all` dừng sau Final Adapter Selection; không dùng Benchmark examples/scores cho training/early-stop/selection và **không Post Fine-tuning Benchmark**. Trusted Runtime Verifier vẫn blocker của public release; gate không nới, không evidence giả.

## Cập nhật mới — B-Lite QLoRA preparation (GPU để người dùng tự chạy)

- Full base benchmark đã được người dùng chạy đủ 1234 predictions; chỉ xác minh metadata/hash kiến trúc frozen, không dùng Benchmark examples/scores để tạo training data hay chọn hyperparameters.
- Đã tạo đủ **3434 Train / 634 Validation** samples tại `results/b-lite-training/preparation-v1/derived/`, strict compact codec round-trip, actual tokenizer completion-only masks/EOS, isolation và coverage audit pass; không truncate/discard. Max tokens **4680 Train / 4523 Validation**, A trước đây 6630/6518.
- **221/221 CPU tests pass**, JUnit `results/b-lite-training-cpu-suite.xml`; preparation manifest hash verification pass. Các module mới nằm ngoài frozen architecture: `src/privacy_gateway/b_lite_sft.py`, `scripts/b_lite_training{,_prepare,_reports}.py`, config mới `configs/b-lite-training-config.yaml`. Không sửa checkpoint-430/baseline.
- Tái sử dụng `qlora_train.load_qlora`, chunked LM-head loss 32 tokens, activation CPU offload, vision CPU, FLA, QLoRA text targets từ backend checkpoint-430. Hyperparameters yêu cầu giữ nguyên; max sequence cập nhật theo dữ liệu thật. BF16/FP16 auto như backend cũ; actual dtype ghi trong GPU report.
- **Chưa chạy GPU** theo yêu cầu. Lệnh: `CUDA_VISIBLE_DEVICES=0 bash scripts/run_b_lite_training_smoke.sh`; resume thêm `--resume`, clean attempt mới thêm `--run-id preparation-v2`. Xem `results/b-lite-training/RUNBOOK.md`.
- GPU runner chỉ chạy preflight actual P50/P95/max Train và max Validation forward-only, smoke 8 optimizer steps save checkpoint-4 / fresh-model reload-resume tới 8, tiny overfit 4 Train samples hai tasks tối đa 80 steps; không có full-training command. Kiểm tra gradients/NaN/OOM, adapter update, optimizer/scheduler/global step resume, actual generation+token IDs. Không dùng checkpoint-430 làm initialization, không giả evidence, không sửa prediction bằng gold.
- Required reports/config/manifests đã tạo. Readiness hiện **BLOCKED** vì ba GPU phases chưa chạy; chỉ báo `READY_FOR_FULL_TRAINING` nếu số liệu GPU thật pass. Trusted Runtime Verifier/public release vẫn BLOCKED riêng. Dừng sau smoke, chưa Full Fine-tuning/Post Fine-tuning Benchmark.
- `preparation-cpu-draft-v1/` chỉ giữ audit CPU sơ bộ trước khi sửa check scheduler wrapper; không dùng draft cho GPU. Manifest cuối preparation-v1 pin code/config hiện tại; không sửa code pinned rồi chạy lại cùng manifest.

## Cập nhật mới — Freeze B-Lite & Full Base Model Benchmark (GPU để người dùng chạy)

- Người dùng đã chốt B-Lite là kiến trúc thực nghiệm chính thức và **dừng Prompt Engineering**. Không sửa tiếp prompt/contract/codec/schema/resolver/policy/evaluator/gate. Các mục bên dưới là lịch sử trước quyết định này.
- Đã áp dụng EOS `[248044,248046]`, pad 248046 trong file mới `configs/architecture-b-lite-baseline-v1.json`; model revision, FP16/greedy/non-thinking/seed/batch size và caps 6144/5120 giữ nguyên.
- Runner full mới: `scripts/full_architecture_b_lite_baseline.py`; shell entrypoint: `scripts/run_full_architecture_b_lite_baseline.sh`. Tận dụng helpers baseline A và generator/token journal/evaluator B-Lite, không sửa các thành phần cũ.
- **212 CPU tests pass**. Đã seal 36 code/config/schema/test files và snapshot prompt/contract/model hashes tại `results/architecture-b-lite-full/baseline-v1/`. `contract-manifest.json`, `freeze-manifest.json`, `freeze-seal.json` đã tạo; không chỉnh frozen files nữa.
- CPU prepare đã xác minh đủ **617 benchmark cases, 644 documents, 1234 runtime-only inputs**, 16 shards giữ hai tasks/case. Max input local **2112**, gateway **2388**, dưới cap 6144; EOS-list technical compatibility pass. Không dùng điểm benchmark để chỉnh prompt.
- **Chưa chạy GPU Full Benchmark trong coding session**. Lệnh người dùng tự chạy: `CUDA_VISIBLE_DEVICES=0 bash scripts/run_full_architecture_b_lite_baseline.sh`. Chạy lại chính lệnh này để resume; không cần `--resume`. Status: `.venv/bin/python scripts/full_architecture_b_lite_baseline.py status`.
- Raw/token IDs được fsync trước decode; checkpoint atomic, hash/prefix verification, durable-tail adoption, orphan preservation; torn JSONL/hash mismatch bị chặn, không repair raw. Runtime failures được giữ và không retry âm thầm. No model-quality minimum / no 100% schema gate.
- Kết quả sau GPU: root `architecture-b-lite-baseline-report.md`; `merged/` raw/token/telemetry; `evaluation/` tách raw, diagnostic, official, post-gate, privacy, performance, termination và failure analysis. Trusted Runtime Verifier vẫn BLOCKER; không giả lập evidence, gate fail-closed.
- Xem `results/architecture-b-lite-full/RUNBOOK.md` và `baseline-v1/freeze-compatibility-report.md`. Lệnh `all` dừng sau benchmark/report; chưa Fine-tuning và không tự bắt đầu công việc tiếp theo.

## Cập nhật mới — B-Lite v1 đã code, để người dùng tự chạy GPU

- Đã triển khai riêng `src/privacy_gateway/architecture_b_lite/`; không đổi Span Resolver, official schemas, Policy Engine, Evaluator V2 hoặc gate cũ. Strict JSON chống duplicate keys/nonfinite, compact contract/adapter, durable pre-decode token IDs, versioned A/B/B-Lite scoring.
- Runner: `scripts/architecture_b_lite_smoke.py`. CPU: **40 tests mới, 203 tests toàn suite pass**; round-trip **1.717 Train + 317 Validation + 23 historical smoke**; 96 protected artifacts khớp hash audit cũ. Prompt local tối đa 2.089 tokens; gateway 2.365; cap input vẫn 6.144.
- Theo yêu cầu mới nhất chỉ code/CPU, **chưa chạy inference B-Lite GPU**. Kết quả CPU, reviewed prompt/schema, RUNBOOK và implementation report nằm ở `results/architecture-b-lite-smoke/`.
- Lệnh người dùng tự chạy: `CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_lite_smoke.py all`; resume thêm `--resume`; clean run mới dùng `--run-id v2` để giữ nguyên run trước.
- Main: `base-v1/`, 23 historical cases × 2 tasks = 46 predictions; model/revision/FP16/greedy/seed/caps/EOS/padding như A/B. Controlled EOS: `eos-development-v1/`, 6 non-smoke Train fixtures × 2 tasks × 2 arms = 24 predictions; chỉ thay EOS [248044] so với [248044,248046]. Both-task prefix equality, quality counters và termination telemetry quyết định recommendation; không tự áp dụng vào main.
- Generated token IDs/termination được fsync trước decode; attempts bị ngắt được giữ; không repair raw hoặc giả lập trusted evidence. Báo cáo GPU sẽ được tạo sau run thật: `base-v1/architecture-b-lite-smoke-report.md`, metrics/raw/telemetry/failure analysis, `proposed-final-configuration.json`.
- Technical readiness không yêu cầu model đạt 100% JSON/schema/resolver; model-quality failures được đo riêng. Public release vẫn BLOCKED do thiếu Trusted Runtime Verifier. Không Fine-tuning, Validation inference hoặc Full Benchmark; `all` dừng sau smoke/EOS reports.

## Cập nhật mới — runner Base Model Smoke Architecture B

- Theo yêu cầu mới nhất, **chỉ code và CPU testing, để người dùng tự chạy GPU**. Chưa chạy inference B và chưa tạo báo cáo smoke giả.
- Runner: `scripts/architecture_b_smoke.py`; evaluator paired: `src/privacy_gateway/architecture_b/smoke_metrics.py`; tests: `tests/test_architecture_b_smoke.py`. 21 tests mới, toàn suite **146 pass**.
- CPU preflight đã verify base model/revision/files và input budgets: local tối đa **4.045**, gateway **2.365** tokens, dưới cap 6.144. Xem `results/architecture-b-smoke/preflight-report.json`.
- Giữ chính xác 23 smoke fixtures cũ để so A/B. Các fixtures này gắn Train ID nhưng khác nội dung Train hiện tại; source audit báo rõ, không thay thế hoặc dùng Benchmark.
- Lệnh người dùng tự chạy: `CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/architecture_b_smoke.py run`. Output mặc định: `results/architecture-b-smoke/base-v1/`; có report, raw predictions, metrics, failure analysis, resolved và post-gate predictions sau run.
- Resume khi bị ngắt: thêm `--resume`. Kiểm tra hashes/config/code/software/GPU, giữ nguyên failures đã ghi, không tự retry hoặc sửa prediction. Có thể dùng `evaluate` để đánh giá lại một run không đổi.
- Không dùng adapter, grammar constraints, gold repair hoặc trusted evidence giả. Local annotation dùng mention-text-v1; gateway vẫn là independent V6-A task prompt để so sánh tương đương. Smoke dùng gate B không evidence; không tuyên bố đã kiểm chứng full-public-pipeline bindings/release.
- Kết luận smoke tách extraction readiness khỏi trạng thái tổng thể: tổng thể vẫn `BLOCKED` khi Trusted Runtime Verifier chưa có. Không chạy tiếp Validation, fine-tuning hoặc Full Benchmark tự động.

## Cập nhật mới — Architecture B implementation và CPU testing

- Đã triển khai riêng `src/privacy_gateway/architecture_b/`: mention-text contract/prompt, deterministic resolver, official-schema conversion, public fact bindings, policy engine, privacy gate, integration pipeline và evaluator v2. Các mục audit/đề xuất bên dưới là lịch sử trước implementation.
- Kết quả và đủ 7 deliverables: `results/architecture-b/`; đọc `architecture-b-implementation-report.md` và `architecture-b-design.md` trước khi tiếp tục.
- CPU tests: **78 tests mới / 125 tests toàn suite pass**. Fixture round trips: **1.717 Train + 317 Validation**, chính xác official output. Đây là fixture dẫn xuất từ labels, không phải prediction của model B.
- Oracle Gate v2: false denial **131/131**, false allowance **0/186**, literal leak **0/317**. Đã sửa default-DENY matching nhưng vẫn fail-closed vì thiếu trusted runtime verifier cho grounding/text/composition/identity. Không phát hành proof từ gold hoặc model self-review. `VerifiedRelease` chỉ là trusted-caller interface, chưa có production semantic verifier/provider hay atomic ledger publication.
- Evaluator v2: vẫn **107 cases / 349 nonexact facts**; 200 có policy-allowed exact entity-triple grounding, 149 chưa xác minh disclosure status; 0 đủ bằng chứng theo tiêu chí xác nhận bảo thủ. Không diễn giải là không có vi phạm thực tế.
- Source Data/Docs, official schemas/taxonomy, V6-A, checkpoint-430, raw predictions và historical metrics không sửa. Không inference, GPU, fine-tuning, Architecture C hoặc Full Benchmark.
- **Đã dừng trước Base Model Smoke Test theo yêu cầu. Không tự chạy smoke ở session kế tiếp.** Xem blocker runtime và lệnh tái tạo trong implementation report.

## Project và trạng thái

- Project thực tế: `/run/media/trinhnguyen/New Volume/CTIN/PG/Train`. Đường dẫn `New Volume1` từng xuất hiện trong environment nhưng **không tồn tại**; hãy kiểm tra `pwd` trước khi chạy lệnh.
- Model hiện tại: `Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17`.
- Full Base Model Benchmark V6-A đã chạy trước đó. QLoRA fine-tuning local 4 GB đã hoàn thành; checkpoint Validation tốt nhất theo loss là `results/training/checkpoints/full/checkpoint-430` (`best_eval_loss=0.04231034219264984`).
- Validation checkpoint-430 đã chạy đủ 317 cases × 2 tasks = 634 predictions. Raw predictions: `results/training/validation/checkpoint-430/raw-predictions.jsonl`; strict evaluation: `results/training/validation/checkpoint-430/strict-evaluation/`.
- **Công việc mới nhất đã hoàn thành:** Failure Audit & Architecture Improvement Proposal trên Validation bằng CPU. Dừng ở mức audit/đề xuất theo yêu cầu; chưa triển khai kiến trúc mới, chưa train lại, chưa chạy lại full benchmark.

## Kết quả audit chính

- Entity diagnostic: type-only F1 **73,08%**, same-type overlap F1 **42,02%**, exact type/span F1 **0,71%**. Strict evaluator F1 trước đó **0,77%** do quy tắc lọc schema và đếm khác. Có 114 spans vượt document bounds; chỉ 1 cặp phù hợp chính xác với UTF-8 byte offsets, nên Unicode không giải thích phần lớn lỗi.
- Identity/coreference strict exact pair: **0/92 gold pairs**; kết quả bị ảnh hưởng mạnh bởi span sai. Có 141/1.672 entity references và 79/248 measure references không giải được từ chính prediction.
- Relationship diagnostic exact TP theo sáu nhóm: entity **532**, ordering **0**, quantitative **0**, temporal **0**, hierarchical **0**, cross-reference **0**. Các tầng group → operation → participants → direction/operands → attributes/values/units → exact được lưu riêng trong JSON. Đây là diagnostic trên raw JSON parse được, gồm cả output sai schema; không thay thế strict metrics.
- `unauthorized_released_fact_cases=107` trong evaluator thực chất đếm **public facts không khớp chính xác gold**, không chứng minh 107 vi phạm policy. Audit ghi 349 nonexact facts ở 107 cases; semantic source presence, policy truth và implicit/composition leakage chưa đo đủ.
- Privacy gate hiện từ chối **131/131 releasable cases**. Oracle Gate Test dùng expected gateway output làm candidate nhưng chỉ cấp `model_input` cho gate: false denial **131/131**, false allowance **0/186**, literal leakage sau gate **0/317**. Điều này chứng minh gate hiện tại cũng là blocker, độc lập với lỗi model. Không được coi 0 literal leak là chứng nhận an toàn ngữ nghĩa.
- Đề xuất: giữ kiến trúc V6-A làm đối chứng; ưu tiên thử model sinh `mention_text` + deterministic span resolver (**Architecture B**) trên Validation. Cần thiết kế policy engine/gate có khả năng xét từng fact và public text bằng runtime context hợp lệ. **Chưa triển khai** Architecture B hoặc C.

## Files mới từ audit

- `scripts/failure_audit.py`: đọc Validation, raw predictions, strict evaluation; xuất năm JSON audit. Không sửa prediction.
- `tests/test_failure_audit.py`: 3 tests cho one-to-one matching, multiset fact matching, và reference resolution.
- `results/audit/entity-span-failure-analysis.json`
- `results/audit/relationship-failure-analysis.json`
- `results/audit/unauthorized-disclosure-analysis.json`
- `results/audit/false-denial-analysis.json`
- `results/audit/oracle-gate-test.json`
- `results/audit/post-training-failure-audit.md`: phân tích chi tiết và giới hạn phép đo.
- `results/audit/architecture-improvement-proposal.md`: so sánh A/B/C, tác động training/inference và roadmap.

Đã kiểm tra đủ 7 audit artifacts, cả 5 JSON parse được; `pytest -q -p no:cacheprovider tests/test_failure_audit.py` đạt **3/3**.

## Provenance quan trọng

- Validation SHA-256: `a41099bb4e81fe874d7e441f90bbe5a8e6150ea21298cd29339acaeaed2f18de`
- Raw predictions SHA-256: `c3eb0a6838ee0fdbf863572c4127185cab14a9de0c37123ee8a082c9c57e4b11`
- Strict evaluated predictions SHA-256: `cfca97bf6c220bf4c3aeaa27b0b41f9bbc4b920cde04d1cd7a5adb681e660eb6`

Mỗi JSON audit cũng chứa các hash nguồn này trong `provenance`.

## Lệnh kiểm tra lại

```bash
cd '/run/media/trinhnguyen/New Volume/CTIN/PG/Train'
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_failure_audit.py
.venv/bin/python scripts/failure_audit.py
```

Lệnh cuối **ghi lại** năm JSON trong `results/audit/`; chỉ dùng khi muốn tái tạo audit. Môi trường công cụ của session trước có lúc mount project ở chế độ chỉ đọc dù đường dẫn thực tế tồn tại; cần xử lý quyền ghi trước khi chạy lại.

## Điểm cần giữ cho session tiếp theo

- Đọc `results/audit/post-training-failure-audit.md` và `results/audit/architecture-improvement-proposal.md` trước khi quyết định việc mới.
- Không dùng gold để sửa predictions hoặc làm runtime dependency cho resolver/gate. Không suy diễn 107 cases là 107 policy violations đã chứng minh.
- Không chỉnh `Data/`, `Docs/`, raw predictions, adapter cũ, frozen benchmark, Prompt V6-A hoặc taxonomy nếu người dùng chưa giao việc mới cụ thể.
- Nếu người dùng yêu cầu triển khai cải tiến: bắt đầu từ contract của `mention_text`, xử lý repeated/ambiguous occurrences, Unicode codepoint offsets, identity và abstention; kiểm thử gate bằng oracle/adversarial Validation trước khi nới khả năng release. Local GPU chỉ 4 GB, Kaggle quota đã hết theo thông tin người dùng.
- Working tree đang có nhiều thay đổi và artifacts từ các giai đoạn trước, chưa commit. Không reset hoặc ghi đè các thay đổi đó.
