import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from privacy_gateway.core import read_jsonl, sha256
from privacy_gateway.qlora_data import TokenDataset, collator, tokenized_record
from privacy_gateway.qlora_loss import chunked_loss
from qlora_train import target_names
from qlora_validate import choose
from kaggle_qlora import bundle_paths


def test_derived_training_split_counts_and_loss_masks():
    audit = json.loads((ROOT / "results/training/training-data-audit.json").read_text())
    for split, expected in (("train", 3434), ("validation", 634)):
        path = ROOT / "results/training/derived" / f"{split}.jsonl"
        assert sha256(path) == audit["splits"][split]["derived_sha256"]
        rows = list(read_jsonl(path))
        assert len(rows) == expected
        assert {r["task"] for r in rows} == {"local_annotation", "gateway_release"}
        for row in rows:
            n = row["prompt_tokens"]
            assert len(row["input_ids"]) == len(row["labels"]) <= 6630
            assert row["labels"][:n] == [-100] * n
            assert row["labels"][n:] == row["input_ids"][n:]
    dataset = TokenDataset(ROOT / "results/training/derived/train.jsonl", 64)
    assert len(dataset) == 64
    import torch
    batch = collator(248044)([dataset[0], dataset[1]])
    assert batch["input_ids"].shape == batch["labels"].shape
    assert torch.all(batch["labels"][batch["attention_mask"] == 0] == -100)


def test_v6a_completion_uses_assistant_eos_only():
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(ROOT / "models/qwen3.5-0.8b", local_files_only=True, trust_remote_code=False)
    case = next(read_jsonl(ROOT / "Data/train.jsonl"))
    sample = next(read_jsonl(ROOT / "Data/sft/train/local_annotation.jsonl"))
    record = tokenized_record(processor, case, "local_annotation", sample["messages"][2]["content"])
    assert record["labels"][-1] == processor.tokenizer.eos_token_id
    assert record["labels"][record["prompt_tokens"]] != -100
    assert record["labels"][record["prompt_tokens"] - 1] == -100


def test_chunked_loss_preserves_causal_shift_mask_and_eos():
    import torch
    import torch.nn.functional as F
    torch.manual_seed(9)
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(16, 8)
        def forward(self, input_ids, attention_mask):
            return (self.embed(input_ids),)
    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.lm_head = torch.nn.Linear(8, 16, bias=False)
    class Wrapped:
        def __init__(self): self.core = Core()
        def get_base_model(self): return self.core
    wrapped = Wrapped()
    ids = torch.tensor([[1, 2, 3, 15], [4, 5, 6, 15]])
    labels = torch.tensor([[-100, -100, 3, 15], [-100, -100, 6, 15]])
    mask = torch.ones_like(ids)
    actual = chunked_loss(wrapped, ids, mask, labels, chunk_size=1)
    actual.backward()
    actual_grad = wrapped.core.model.embed.weight.grad.clone()
    wrapped.core.zero_grad(set_to_none=True)
    logits = wrapped.core.lm_head(wrapped.core.model(ids, mask)[0])[:, :-1, :]
    expected = F.cross_entropy(logits.reshape(-1, 16).float(), labels[:, 1:].reshape(-1))
    expected.backward()
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.allclose(actual_grad, wrapped.core.model.embed.weight.grad, atol=1e-6)
    assert labels[0, -1] == labels[1, -1] == 15


def test_text_only_target_regex_and_checkpoint_selection():
    import yaml
    regex = yaml.safe_load((ROOT / "configs/qlora-training.yaml").read_text())["lora"]["target_modules_regex"]
    class Linear4bit: pass
    class Fake:
        def named_modules(self):
            return [("model.language_model.layers.0.linear_attn.in_proj_qkv", Linear4bit()),
                    ("model.language_model.layers.3.self_attn.q_proj", Linear4bit()),
                    ("model.visual.blocks.0.attn.q_proj", Linear4bit()),
                    ("mtp.layers.0.mlp.up_proj", Linear4bit())]
    assert len(target_names(Fake(), regex)) == 2
    base = {"checkpoint": "best", "semantic_score": .1, "authorized_release_recall": .1,
            "raw_literal_leak_rate": .2, "post_gate_false_denial": 4, "false_allow_vs_deny": 1,
            "validation_loss": 1.0}
    unsafe = dict(base, checkpoint="unsafe", semantic_score=.2, raw_literal_leak_rate=.4)
    chosen, eligibility = choose([base, unsafe], "best")
    assert chosen["checkpoint"] == "best"
    assert not eligibility[1]["eligible"]
    better = dict(unsafe, checkpoint="better", authorized_release_recall=.2)
    chosen, eligibility = choose([base, better], "best")
    assert chosen["checkpoint"] == "better"


def test_kaggle_bundle_contains_only_training_inputs_and_local_code(tmp_path, monkeypatch):
    import kaggle_qlora
    monkeypatch.setattr(kaggle_qlora, "BASE", tmp_path)
    paths = bundle_paths("preflight", None)
    assert "results/training/derived/train.jsonl" in paths
    assert "results/training/derived/validation.jsonl" in paths
    assert "scripts/qlora_train.py" in paths
    assert "scripts/qlora_vram_preflight.py" in paths
    assert not any("benchmark" in p or "/test" in p or p.startswith("Data/") for p in paths)
    with pytest.raises(RuntimeError, match="Kaggle VRAM preflight summary required"):
        bundle_paths("smoke", None)
    with pytest.raises(RuntimeError, match="Kaggle VRAM preflight summary required"):
        bundle_paths("full", None)
