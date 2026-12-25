"""The one checkpoint can be migrated to a factorised output head in place."""
from __future__ import annotations

from dataclasses import asdict

import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.factorized_head import FactorizedHead
from tools.migrate_factorized_output import migrate


def tiny_checkpoint(tmp_path):
    torch.manual_seed(5)
    config = BlockLMConfig(vocab_size=37, dim=16, conv_channels=12,
                           dilations=(1, 2), ticks=2, n_anchors=2,
                           plastic_newborn_max=32)
    model = Brain3BlockLM(config)
    path = tmp_path / "brain3.pt"
    torch.save({"model": {k: v.clone() for k, v in model.state_dict().items()},
                "optimizer": {"state": {}, "param_groups": [{"params": list(range(
                    len([n for n, _ in model.named_parameters()]))) }]},
                "config": asdict(config), "global_step": 3, "seen_tokens": 99,
                "epoch": 0, "shard": 0, "block_offset": 14,
                "tokenizer_hash": "a" * 64}, path)
    dense = model.lm_head.weight.detach().clone()
    return path, config, dense


def test_migration_replaces_only_the_output_head(tmp_path):
    path, config, dense = tiny_checkpoint(tmp_path)
    receipt = migrate(path, rank=8, backup=tmp_path / "backup.pt")
    assert receipt["rank"] == 8
    assert (tmp_path / "backup.pt").exists()
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["config"]["lm_head_rank"] == 8
    assert "lm_head.weight" not in state["model"]
    restored = Brain3BlockLM(BlockLMConfig(**state["config"]))
    restored.load_state_dict(state["model"], strict=True)
    assert isinstance(restored.lm_head, FactorizedHead)
    probe = torch.randn(3, config.dim)
    original = probe @ dense.T
    error = float((restored.lm_head(probe) - original).norm()
                  / original.norm().clamp_min(1e-12))
    assert error < 0.9
