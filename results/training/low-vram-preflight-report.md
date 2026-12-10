# Low-VRAM QLoRA preflight — Qwen3.5-0.8B, Prompt V6-A

Decision: **LOCAL_PREFLIGHT_FAILED** on NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB reported, 3.68 GiB usable by CUDA). No full fine-tuning was started.

The frozen configuration is NF4 4-bit with double quantization, BF16 compute on this GPU, LoRA rank 8 / alpha 16 / dropout 0.05, batch 1, accumulation 8, at most 3 epochs, early stopping patience 2, gradient checkpointing, dynamic padding, no packing, no KV cache, and assistant completion-only loss. The existing V6-A tokenized samples and schemas were not changed. The loss backend remains Transformers default; no experimental loss patch was applied.

| Split | Samples | ≤1024 | ≤2048 | ≤4096 | ≤6630 | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Train | 3434 | 0 | 0 | 1920 | 3434 | 6630 |
| Validation | 634 | 0 | 0 | 317 | 634 | 6518 |

The 1024/2048/4096 probes used synthetic token sequences solely for memory sizing. The 6630 probe used the longest intact Train record. None was used to modify training data. All four probes loaded the pinned model in NF4 and attached 186 text-only LoRA modules (5,411,328 trainable parameters); each OOMed during forward before backward and optimizer step. The model produces full sequence × vocabulary logits before cross-entropy, explaining the large requested allocations.

| Length | Peak allocated | Largest failed allocation | Forward/backward/optimizer |
|---:|---:|---:|---|
| 1024 | 3.26 GiB | 970 MiB | Failed during forward |
| 2048 | 3.37 GiB | 1.89 GiB | Failed during forward |
| 4096 | 2.13 GiB | 3.79 GiB | Failed during forward |
| 6630 | 2.67 GiB | 6.13 GiB | Failed during forward |

These numbers are from `vram-preflight/length-*.json`; peak allocated is a partial peak before OOM, not the VRAM required to succeed. There is no measured training throughput or credible total GPU-hours estimate because no optimizer step completed. `vram-preflight/summary.json` records this as null.

## Memory-efficient loss and compatibility

The installed Transformers 5.25.0 Qwen3.5 multimodal forward computes `lm_head(hidden_states)` for all tokens before calling its loss function. [TRL documents `chunked_nll`](https://huggingface.co/docs/trl/v1.7.0/en/reducing_memory_usage) as a way to avoid full logits, but a [reported Qwen3.5 incompatibility](https://github.com/huggingface/trl/issues/6483) exists in its forward patch. Apple's [Cut Cross-Entropy implementation](https://github.com/apple/ml-cross-entropy) lists Llama, Phi3, Mistral, and Gemma2 for its Transformers patch, not Qwen3.5. [Unsloth reports Qwen3.5 support](https://github.com/unslothai/unsloth/issues/4108), but this project uses a pinned Transformers/PEFT model loader, a text-only LoRA target regex, and pretokenized V6-A completion masks; Unsloth parity and the 6630-token optimizer step have not been verified here. These alternatives require a separate controlled compatibility and semantic parity test before use. Neither was silently substituted.

NF4 load and LoRA attachment passed, but no optimizer step completed, so quantized training quality and convergence are unmeasured. Post-training validation against the frozen benchmark remains necessary. Transformers warned that its `causal_conv1d_fn` and `chunk_gated_delta_rule` kernels fell back to reference PyTorch implementations; this can slow training. PEFT also warned about a deprecated gradient checkpointing argument. Neither warning proves incorrect outputs.

## Kaggle next step

The Kaggle runner now has a `preflight` mode that executes the same four forward/backward/optimizer probes in separate processes. It refuses smoke/full training until all four pass on the same GPU and configuration hash. If Kaggle preflight passes, the 6630-token step throughput is used to provide a rough three-epoch GPU-hour estimate; validation, checkpoint I/O, and setup are excluded. Run Kaggle preflight before deciding whether to start training. This report does not claim Kaggle compatibility or available quota.
