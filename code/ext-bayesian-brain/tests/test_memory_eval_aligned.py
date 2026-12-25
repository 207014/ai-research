import json
import math

import torch


def test_acceptance_aligned_loss_rewards_the_required_ordering():
    from brain3.memory_training import acceptance_aligned_loss

    good = acceptance_aligned_loss(torch.tensor(0.9), torch.tensor(1.0), torch.tensor(1.1))
    assert abs(float(good) - 0.9) < 1e-6
    even = acceptance_aligned_loss(torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0))
    assert abs(float(even) - 1.01) < 1e-6
    bad = acceptance_aligned_loss(torch.tensor(1.1), torch.tensor(1.0), torch.tensor(1.05))
    assert float(bad) > 1.1


def test_training_loop_memory_step_runs_on_the_evaluation_path(tmp_path):
    from brain3.memory_training import train_memory_loop

    corpus = tmp_path / "corpus"
    corpus.mkdir()

    def row(number, document_id):
        return {
            "document_end": 256, "document_id": document_id, "document_start": 0,
            "evidence_id": f"ev{number}", "partition": "train",
            "source_event_time": None, "source_ref": f"t{number}",
            "source_type": "test", "text": "测试",
            "token_ids": [(number * 17 + step) % 27 + 5 for step in range(96)],
            "tokenizer_sha256": "0" * 64, "valid_at": None,
        }

    (corpus / "train_evidence.jsonl").write_text(
        "\n".join(json.dumps(row(i, f"doc{i // 2}")) for i in range(6)) + "\n",
        encoding="utf-8")
    (corpus / "development_evidence.jsonl").write_text(
        "\n".join(json.dumps(row(100 + i, f"dev{i}")) for i in range(4)) + "\n",
        encoding="utf-8")

    from brain3.checkpoint import build_ckpt, save_ckpt
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.learning_stages import LearningStage, stamp_stage
    from brain3.optim import DMLFriendlyAdamW

    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}", encoding="utf-8")
    config = dict(vocab_size=32, dim=16, conv_channels=4, ticks=2, n_anchors=2,
                  context_residual_dilations=(), cognitive_expansion_blocks=0,
                  plastic_newborn_max=8)
    model = Brain3BlockLM(BlockLMConfig(**config))
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=2.8e-7)
    extra = stamp_stage({}, LearningStage.MEMORY_PRETRAINING, persistent_memory={
        "schema": "brain3-persistent-memory/v4", "store_uuid": "u",
        "latest_version": 0, "transaction_id": None})
    checkpoint = tmp_path / "memory.pt"
    save_ckpt(build_ckpt(model, optimizer, config=config, global_step=1, seen_tokens=2,
                         epoch=0, shard=0, block_offset=0, tokenizer_path=str(tokenizer),
                         extra=extra), str(checkpoint))
    result = train_memory_loop(
        {}, checkpoint_path=checkpoint, corpus_dir=corpus, updates=2,
        mode="self_recall", save_every=0, log_path=None, dry_run=False,
        store_path=tmp_path / "train.db", store_limit=6, validate_every=1,
        replay_blocks=None, mix=("memory",), accumulate=1, tokenizer_path=tokenizer)
    assert result["completed"] == 2
    reloaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert int(reloaded["global_step"]) == 3
    assert result["best_memory_gain"] is not None
    initial_gate = -2.0
    final_gate = float(reloaded["model"]["recall_gate"])
    assert abs(final_gate - initial_gate) > 1e-6, "recall gate did not learn"
