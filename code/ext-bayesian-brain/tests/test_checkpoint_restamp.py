import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig
from brain3.checkpoint import build_ckpt, restamp_tokenizer_hash, save_ckpt, tokenizer_hash
from brain3.learning_stages import LearningStage, stamp_stage


def _tiny(path):
    from brain3.optim import DMLFriendlyAdamW

    config = dict(vocab_size=32, dim=16, conv_channels=4, ticks=2, n_anchors=2,
                  context_residual_dilations=(), cognitive_expansion_blocks=0,
                  plastic_newborn_max=8)
    model = Brain3BlockLM(BlockLMConfig(**config))
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=2.8e-7)
    extra = stamp_stage({}, LearningStage.MEMORY_PRETRAINING, persistent_memory={
        "schema": "brain3-persistent-memory/v4", "store_uuid": "store-uuid",
        "latest_version": 0, "transaction_id": None})
    save_ckpt(build_ckpt(model, optimizer, config=config, global_step=1, seen_tokens=2,
                         epoch=0, shard=0, block_offset=0, extra=extra),
              str(path))
    return {name: tensor.clone() for name, tensor in model.state_dict().items()}


def test_restamp_repairs_only_the_tokenizer_identity(tmp_path):
    checkpoint = tmp_path / "brain3.pt"
    expected_weights = _tiny(checkpoint)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text('{"model": {"type": "BPE"}}', encoding="utf-8")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state.get("tokenizer_hash") is None
    result = restamp_tokenizer_hash(checkpoint, tokenizer)
    assert result["changed"] is True
    assert result["tokenizer_hash"] == tokenizer_hash(tokenizer)
    reloaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert reloaded["tokenizer_hash"] == tokenizer_hash(tokenizer)
    for name, tensor in reloaded["model"].items():
        assert torch.equal(tensor, expected_weights[name])
    again = restamp_tokenizer_hash(checkpoint, tokenizer)
    assert again["changed"] is False
