"""Exact completion-masked causal cross entropy with a chunked LM head."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def chunked_loss(model, input_ids, attention_mask, labels, chunk_size: int = 32):
    """Compute CE on labeled next tokens only, preserving the original labels and EOS."""
    if input_ids.shape != labels.shape or chunk_size < 1:
        raise ValueError("Input/label shape or chunk size invalid")
    core = model.get_base_model()
    hidden_states = core.model(input_ids=input_ids, attention_mask=attention_mask)[0]
    hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    targets = labels[:, 1:].reshape(-1)
    keep = targets != -100
    hidden, targets = hidden[keep], targets[keep]
    if not len(targets):
        raise ValueError("No supervised assistant completion tokens")
    total = None
    for offset in range(0, len(targets), chunk_size):
        h, t = hidden[offset:offset + chunk_size], targets[offset:offset + chunk_size]

        def ce(x, y):
            logits = F.linear(x, core.lm_head.weight)
            return F.cross_entropy(logits.float(), y, reduction="sum")

        part = checkpoint(ce, h, t, use_reentrant=False)
        total = part if total is None else total + part
    return total / len(targets)
