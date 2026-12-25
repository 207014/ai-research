import hashlib
import json
from pathlib import Path

import pytest
import torch

from brain3.checkpoint import build_ckpt, save_ckpt
from brain3.learning_stages import LearningStage, stamp_stage, validate_checkpoint_contract
from brain3.stage_promotion import promote_memory_checkpoint_to_dialogue


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tiny_checkpoint(path: Path, stage: LearningStage, *, bind_memory: bool = True) -> dict:
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.optim import DMLFriendlyAdamW

    config = dict(vocab_size=32, dim=16, conv_channels=4, ticks=2, n_anchors=2,
                  context_residual_dilations=(), cognitive_expansion_blocks=1,
                  cognitive_expansion_hidden=8, plastic_newborn_max=8)
    model = Brain3BlockLM(BlockLMConfig(**config))
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=2.8e-7)
    identity = ({
        "schema": "brain3-persistent-memory/v4", "store_uuid": "store-uuid",
        "latest_version": 0, "transaction_id": None} if bind_memory else None)
    extra = stamp_stage({}, stage, persistent_memory=identity)
    state = build_ckpt(model, optimizer, config=config, global_step=5, seen_tokens=100,
                       epoch=0, shard=0, block_offset=0, extra=extra)
    save_ckpt(state, str(path))
    return state


def acceptance(path: Path, checkpoint: Path, *, sha: str | None = None,
               step: int = 5, seen: int = 100) -> dict:
    payload = {
        "schema": "brain3-memory-stage-acceptance/v1",
        "passed": True,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha or _sha(checkpoint),
        "checkpoint_step": step,
        "seen_tokens": seen,
        "splits": {
            "development": {"passed": True,
                            "checks": {"normal_beats_off": True,
                                       "normal_beats_shuffled": True,
                                       "future_leaks_zero": True,
                                       "probes_positive": True}},
            "confirmation": {"passed": True,
                             "checks": {"normal_beats_off": True,
                                        "normal_beats_shuffled": True,
                                        "future_leaks_zero": True,
                                        "probes_positive": True}},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_memory_to_dialogue_promotion_stamps_stage_and_archives(tmp_path):
    checkpoint = tmp_path / "brain3.pt"
    tiny_checkpoint(checkpoint, LearningStage.MEMORY_PRETRAINING)
    before = _sha(checkpoint)
    evidence = tmp_path / "memory_acceptance.json"
    acceptance(evidence, checkpoint)
    result = promote_memory_checkpoint_to_dialogue(checkpoint, evidence)
    assert result["from"] == "memory_pretraining"
    assert result["to"] == "dialogue_posttraining"
    assert result["weights_optimizer_rng_cursor_unchanged"] is True
    reloaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert validate_checkpoint_contract(reloaded["extra"]) is LearningStage.DIALOGUE_POSTTRAINING
    archive = checkpoint.parent / "archive" / "brain3_memory_final_000000005.pt"
    assert archive.is_file() and _sha(archive) == before
    receipt = checkpoint.with_suffix(checkpoint.suffix + ".stage-promotion.json")
    assert receipt.is_file()


def test_promotion_rejects_evidence_from_other_weights(tmp_path):
    checkpoint = tmp_path / "brain3.pt"
    tiny_checkpoint(checkpoint, LearningStage.MEMORY_PRETRAINING)
    evidence = tmp_path / "memory_acceptance.json"
    acceptance(evidence, checkpoint, sha="0" * 64)
    with pytest.raises(RuntimeError, match="different weights"):
        promote_memory_checkpoint_to_dialogue(checkpoint, evidence)


def test_promotion_requires_memory_stage(tmp_path):
    checkpoint = tmp_path / "brain3.pt"
    tiny_checkpoint(checkpoint, LearningStage.FOUNDATION_PRETRAINING, bind_memory=False)
    evidence = tmp_path / "memory_acceptance.json"
    acceptance(evidence, checkpoint)
    with pytest.raises(RuntimeError, match="memory checkpoint"):
        promote_memory_checkpoint_to_dialogue(checkpoint, evidence)
