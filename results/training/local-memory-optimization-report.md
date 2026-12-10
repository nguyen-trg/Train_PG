# Local memory optimization — Qwen3.5-0.8B V6-A SFT

**Decision:** Local 4 GB fine-tuning is technically feasible with the measured NF4 QLoRA configuration. The four sequence-length probes and a 64-sample Train / 32-sample Validation smoke completed. **Full training has not been started.** BF16 LoRA also passed the four probes and was faster at 6630 tokens, so the choice between QLoRA and BF16 LoRA should be made before full training. The BF16 path is an experimental comparator, not a completed Trainer smoke.

## Hardware and data

| Item | Measured value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB nominal, compute capability 8.6 |
| Driver / CUDA runtime | 595.99.02 / Torch CUDA 13.2 |
| Torch / Transformers / PEFT / bitsandbytes | 2.15.0+cu132 / 5.25.0 / 0.22.0 / 0.50.2 |
| BF16 | `torch.cuda.is_bf16_supported() == True` |
| GPU processes before probes | None; `nvidia-smi` showed 12 MiB in use |
| System RAM | 14 GiB total, about 6.5 GiB available at initial inspection; 4 GiB swap |
| Derived SFT | 3434 Train, 634 Validation, longest Train 6630 and Validation 6518 tokens |

No source SFT, Prompt V6-A, model revision, schema, taxonomy, or frozen benchmark file was modified. All probes used the pinned `Qwen/Qwen3.5-0.8B` revision `2fc06364715b967f1860aea9cf38778875588b17`. The 1024/2048/4096 probes used synthetic token sequences for memory sizing only; the 6630 probe used the longest intact Train record. Every real SFT sequence remains available to the Trainer with dynamic padding and no truncation or packing.

## OOM diagnosis

The original Qwen3.5 conditional-generation forward constructs full `[sequence, vocabulary]` logits before computing loss. The original NF4 rank-8 pipeline OOMed at all four lengths; at 6630 it requested another 6.13 GiB while the GPU had only 3.68 GiB available to CUDA. These failed-run peaks are partial measurements and do not represent sufficient VRAM. [Transformers' Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5) also notes that its Gated DeltaNet path falls back to slower, more memory-hungry PyTorch operations without FLA/causal-conv1d kernels.

With the selected QLoRA path, CUDA allocated 823 MB after NF4 model load; moving the unused vision tower to CPU reduced this to 767 MB. K-bit preparation increased it to 1276 MB and PEFT initialization to 1298 MB. At 6630 tokens, allocation immediately after forward and chunked loss was 1329 MB; the peak during the train step was 3029 MB. The vision tower is frozen, receives no image input and has no LoRA targets. Activation tensors saved for backward are offloaded to system RAM, while the adapter and text computations remain on the GPU.

## Method comparison

All peak values below are CUDA **allocated** bytes, not the full card reservation. Step time excludes model load and the first-time Triton compilation. `pass` means finite forward loss, finite LoRA gradients and a completed paged 8-bit optimizer step.

| Method | 1024 | 2048 | 4096 | 6630 intact Train sample |
|---|---|---|---|---|
| Original NF4, full logits | OOM | OOM | OOM | OOM |
| NF4 + chunked CE | pass, 1.86 GB / 2.25 s | pass, 2.36 GB / 4.42 s | pass, 3.34 GB / 10.85 s | OOM |
| NF4 + chunked CE + activation offload, vision on GPU | — | — | — | OOM |
| NF4 + chunked CE + vision on CPU, without activation offload | — | — | — | pass, 3.58 GB / 12.00 s |
| **NF4 + chunked CE + FLA + activation offload + vision on CPU** | **pass, 1.59 GB / 2.18 s** | **pass, 1.85 GB / 3.42 s** | **pass, 2.38 GB / 6.25 s** | **pass, 3.03 GB / 12.42 s** |
| BF16 LoRA comparator, same memory controls | pass, 1.93 GB / 120.61 s* | pass, 1.96 GB / 2.69 s | pass, 2.36 GB / 4.46 s | pass, 2.86 GB / 7.62 s |

*The first BF16 LoRA step included first-time kernel compilation; its step time is not a steady-state throughput measurement. At 6630, QLoRA measured 534 tokens/s and BF16 LoRA 870 tokens/s. Their peak process RSS was about 2.90 GB and 2.82 GB respectively. The BF16 result is a PEFT/Transformers control, **not an Unsloth runtime result**. The FLA kernel was imported and used; `causal_conv1d_fn` still reported a PyTorch fallback.

The selected QLoRA uses NF4 double quantization, BF16 compute, text-only rank 8 / alpha 16 / dropout 0.05, micro batch 1, gradient accumulation 8, gradient checkpointing, chunk size 32, CPU activation offload, vision tower on CPU, no packing, no training KV cache, and assistant completion-only loss. Dropout 0 was unnecessary.

## Loss and gradient correctness

The local `qlora_loss.py` implementation follows the [TRL chunked cross-entropy approach](https://huggingface.co/docs/trl/v1.7.0/en/reducing_memory_usage): shift labels by one token, select only labels other than `-100`, apply the pinned model's LM head in chunks, sum cross-entropy, then divide by the number of supervised tokens. It does not regenerate labels or omit EOS. The generated SFT labels mask every prompt token and include exactly one assistant EOS. The unit test checks the causal shift, mask, EOS and gradients. A direct model comparison on the same 128-token masked probe gave stock loss `0.3154678345` and chunked loss `0.3154681027` (absolute difference `2.68e-7`); the largest absolute LoRA-gradient difference across 372 tensors was `0.0018161` under BF16 arithmetic. The parity check passed.

TRL's higher-level SFTTrainer was not inserted into the pinned training pipeline. Its API and Qwen3.5 forward integration have changed, and a [Qwen3.5 forward-wrapper incompatibility](https://github.com/huggingface/trl/issues/6483) has been reported. The exact chunked-loss operation was implemented and experimentally compared against the stock loss instead. The downloaded Unsloth 2026.12.3 wheel accepts Python 3.14 but requires Torch `<2.15.0` and Transformers `<=5.17.0`; this project pins Torch 2.15.0 and Transformers 5.25.0. Installing it would replace the tested model runtime. Consequently no Unsloth forward/backward or Unsloth BF16/FP16 trial was claimed; an isolated compatible environment is a separate experiment. The plain BF16 LoRA control above supplies the requested precision comparison without changing the pinned QLoRA runtime.

## Training smoke and time estimate

The local smoke completed 64 Train samples, 32 Validation samples and 8 optimizer steps in 368.46 seconds wall-clock; Trainer reported 337.1 seconds for Train and 43.53 seconds for Validation. Training loss was 0.5536 and Validation loss 0.2314. Peak allocated VRAM was 3.104 GB. All observed adapter gradients were finite. The epoch checkpoint contains `adapter_model.safetensors` and `optimizer.pt`; reloading the adapter produced 128 output tokens. It did not reach EOS within that deliberately short generation cap, so the smoke does **not** establish generation quality or semantic privacy performance.

The 6630-token QLoRA step rate gives a rough 17.8 GPU-hours for three passes through 11,389,767 Train tokens. This excludes Validation, checkpoint I/O and startup; early stopping may reduce epochs. The measured 64-sample smoke extrapolates to roughly 15 GPU-hours of Train compute for three full epochs, but the smoke is not representative of every long sample. A practical estimate is therefore **about 15–18+ GPU-hours**, subject to long-sample distribution and additional Validation/checkpoint time. BF16 LoRA's 6630-token preflight suggests faster compute, but no BF16 Trainer smoke or end-to-end time estimate exists.

## Recommendation and limits

The existing QLoRA path is ready for a user-authorized full local run from a **memory** standpoint; no full training was launched. BF16 LoRA is a viable alternative and measured faster with slightly lower peak VRAM on the longest probe, but it has only preflight evidence and no smoke/checkpoint validation. Select the method before full training. NF4 quantization quality and eventual semantic performance cannot be inferred from memory preflight or smoke loss and must be evaluated on Validation and later on the unchanged frozen benchmark. More concurrent GPU use or lower free system RAM could invalidate the measured headroom. No dataset samples were removed, truncated, repacked or used from Test/Benchmark in training.

Artifacts: `vram-preflight/optimized-summary.json`, per-length JSON probes, `vram-preflight/loss-parity.json`, `training-smoke-manifest.json`, `training-smoke-history.jsonl`, `training-smoke-report.md`, and `checkpoints/smoke/checkpoint-8/`. Local tests: 44 passed.
