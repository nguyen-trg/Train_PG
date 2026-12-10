#!/usr/bin/env python3
"""Compare stock and chunked causal CE plus adapter gradients on a masked probe."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import write_json
from qlora_train import read_config, load_qlora
from qlora_vram_preflight import chunked_loss


def main():
    import torch
    from transformers import AutoProcessor
    cfg = read_config()
    torch.manual_seed(cfg["seed"])
    processor = AutoProcessor.from_pretrained(ROOT / cfg["model_path"], local_files_only=True)
    eos = processor.tokenizer.eos_token_id
    ids = torch.tensor([[1000] * 127 + [eos]], device="cuda")
    labels = torch.tensor([[-100] * 95 + [1000] * 32 + [eos]], device="cuda")
    assert labels.shape == ids.shape and labels[0, -1] == eos
    model, _, _, _ = load_qlora(cfg)
    model.eval()  # Disables dropout for exact comparison, keeps LoRA gradients enabled.
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    stock = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
    stock.backward()
    stock_grads = {name: p.grad.detach().clone() for name, p in params if p.grad is not None}
    model.zero_grad(set_to_none=True)
    chunked = chunked_loss(model, ids, torch.ones_like(ids), labels, 8)
    chunked.backward()
    diffs = [float((p.grad - stock_grads[name]).abs().max()) for name, p in params
             if p.grad is not None and name in stock_grads]
    report = {"stock_loss": float(stock.detach()), "chunked_loss": float(chunked.detach()),
              "loss_abs_diff": abs(float(stock.detach()) - float(chunked.detach())),
              "max_adapter_gradient_abs_diff": max(diffs), "compared_gradient_tensors": len(diffs),
              "prompt_labels_masked": bool(torch.all(labels[0, :95] == -100)),
              "eos_label_preserved": bool(labels[0, -1] == eos)}
    if report["loss_abs_diff"] > 1e-4 or not diffs or report["max_adapter_gradient_abs_diff"] > 0.005:
        report["status"] = "failed"
    else:
        report["status"] = "passed"
    write_json(ROOT / "results/training/vram-preflight/loss-parity.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
