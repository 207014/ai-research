"""One teacher correction performs one real update and survives a reload.

These tests deliberately use the tiny runtime fixture, so they exercise the
optimizer/checkpoint boundary without touching the active 18GB checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tests.test_runtime_loop import make_runtime
from tools.teach_dialogue import (
    OnlineDialogueTrainer,
    RECEIPT_SCHEMA,
    _TeachingLease,
    _manifest_path,
    _row_bytes,
    _sha256_bytes,
    _settle_online_pending,
    collect_experience,
)


def _checkpoint(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "dialogue.pt", tmp_path / "tok.json"


def test_one_correction_updates_and_reloads_adam(tmp_path: Path):
    runtime, _tokenizer, _model, _unused = make_runtime(tmp_path)
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    snapshot = tmp_path / "live.pt"
    trainer = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path, snapshot_path=snapshot, device="cpu")
    before = int(torch.load(checkpoint, map_location="cpu",
                            weights_only=False)["global_step"])
    output = tmp_path / "rows.jsonl"
    row = collect_experience(
        question="多少个", attempt="我不确定", feedback="老师说答案是2个",
        target="答案是2个", runtime=runtime, trainer=trainer,
        output_path=output, snapshot_path=snapshot)
    assert row["teaching"]["parameter_update"] is True
    assert row["teaching"]["checkpoint_written"] is True
    receipt = row["teaching"]["online_update"]
    assert receipt["applied"] is True
    assert int(receipt["global_step"]) == before + 1
    updated = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert int(updated["global_step"]) == before + 1
    assert updated["extra"]["online_learning"]["schema"] == "brain3-online-learning/v1"
    assert updated["training_state"]["global_update"] == before + 1
    assert len(updated["training_state"]["inherited_weight_digest"]) == 64

    # A fresh trainer over the same checkpoint must restore Adam; otherwise the
    # next correction silently starts from zero momentum.
    reloaded = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path, snapshot_path=snapshot, device="cpu")
    assert reloaded.global_step == before + 1
    assert len(reloaded.optimizer.state) > 0
    assert reloaded._optimizer_restored is True
    assert snapshot.is_file()
    # A second real lesson must survive the mmap/atomic-replace boundary too.
    second = collect_experience(
        question="再问一次", attempt="还是不确定", feedback="老师再说一次",
        target="答案是2个", runtime=runtime, trainer=reloaded,
        output_path=output, snapshot_path=snapshot)
    assert second["teaching"]["checkpoint_written"] is True
    assert int(second["teaching"]["online_update"]["global_step"]) == before + 2
    assert snapshot.is_file()
    saved = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert saved[-1]["teaching"]["parameter_update"] is True


def test_online_seen_tokens_count_only_ids_that_enter_f(tmp_path: Path):
    runtime, tokenizer, _model, _unused = make_runtime(tmp_path)
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    trainer = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path, snapshot_path=tmp_path / "live.pt",
        device="cpu")
    question, attempt = "多少个", "我不确定"
    feedback, target = "老师说答案是2个", "答案是2个"
    row = collect_experience(
        question=question, attempt=attempt, feedback=feedback, target=target,
        runtime=runtime, trainer=trainer,
        output_path=tmp_path / "rows.jsonl", snapshot_path=tmp_path / "live.pt")

    from brain3.dialogue_training import ASSISTANT_PREFIX, HEADER_TEMPLATE, ROLE_PREFIXES

    expected = sum(len(tokenizer.encode(text).ids) for text in (
        HEADER_TEMPLATE.format(started_at=runtime.started_at, user_id=runtime.user_id),
        f"{ROLE_PREFIXES['user']}：{question}\n",
        f"{ASSISTANT_PREFIX}{attempt}",
        f"{ROLE_PREFIXES['user']}：{feedback}\n",
        f"{ASSISTANT_PREFIX}{target}",
    ))
    receipt = row["teaching"]["online_update"]
    assert receipt["token_count_basis"] == "runtime_advance_tokens"
    assert receipt["token_count"] == expected
    # EOS is a target for the loss, not an observed token in F.
    assert receipt["token_count"] < expected + 1


def test_ordinary_dialogue_updates_only_after_explicit_correction(tmp_path: Path):
    """A normal turn and its later correction use one runtime and one update."""
    runtime, _tokenizer, _model, _unused = make_runtime(tmp_path)
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    snapshot = tmp_path / "live.pt"
    output = tmp_path / "rows.jsonl"
    trainer = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path, snapshot_path=snapshot,
        output_path=output, device="cpu")
    before_step = trainer.global_step
    before_digest = trainer.last_update
    opened_before = {
        name: parameter.detach().clone()
        for name, parameter in trainer.opened_parameters
    }

    normal = trainer.dialogue_turn("多少个", session_id="s1")
    assert normal.loss is None
    assert trainer.global_step == before_step
    assert trainer.last_update is before_digest
    assert all(torch.equal(parameter, opened_before[name])
               for name, parameter in trainer.opened_parameters)
    assert snapshot.is_file()

    corrected = trainer.dialogue_turn(
        "刚才错了，正确答案是2个", session_id="s1",
        teacher_target="答案是2个")
    assert corrected.reply == "答案是2个"
    assert trainer.global_step == before_step + 1
    assert trainer.last_update is not None
    assert any(not torch.equal(parameter, opened_before[name])
               for name, parameter in trainer.opened_parameters)
    assert trainer.last_dialogue_row is not None
    saved = json.loads(output.read_text(encoding="utf-8").splitlines()[-1])
    assert saved["teaching"]["conversation_path"] == "ordinary_dialogue_correction"
    assert saved["events"][0]["content"] == "多少个"
    assert saved["events"][1]["content"] == normal.reply
    assert saved["events"][2]["content"] == "刚才错了，正确答案是2个"
    assert saved["events"][3]["content"] == "答案是2个"
    assert saved["teaching"]["credit_assignment"]["mode"] == "connected_live_span"
    assert saved["teaching"]["credit_assignment"]["event_count"] == 4
    from brain3.dialogue_training import ASSISTANT_PREFIX, HEADER_TEMPLATE, ROLE_PREFIXES
    expected_f_tokens = sum(len(runtime.tokenizer.encode(text).ids) for text in (
        HEADER_TEMPLATE.format(started_at=runtime.started_at, user_id=runtime.user_id),
        f"{ROLE_PREFIXES['user']}：{saved['events'][0]['content']}\n",
        f"{ASSISTANT_PREFIX}{saved['events'][1]['content']}",
        f"{ROLE_PREFIXES['user']}：{saved['events'][2]['content']}\n",
        f"{ASSISTANT_PREFIX}{saved['events'][3]['content']}",
    ))
    assert trainer.last_update["token_count_basis"] == "runtime_advance_tokens"
    assert trainer.last_update["token_count"] == expected_f_tokens
    assert Path(str(snapshot) + ".online_pending").exists() is False
    manifest = json.loads(
        (tmp_path / "rows.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert manifest["row_count"] == 1
    assert snapshot.is_file()

    # A later ordinary turn advances the same live snapshot and refreshes the
    # manifest without creating a second model or an extra training row.
    later = trainer.dialogue_turn("再问一次", session_id="s1")
    assert later.loss is None
    assert trainer.global_step == before_step + 1
    refreshed = json.loads(
        (tmp_path / "rows.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert refreshed["row_count"] == 1
    assert len(refreshed["snapshot_sha256"]) == 64


def test_explicit_correction_updates_the_same_f_and_persistent_memory(tmp_path: Path):
    from brain3.persistent_memory import PersistentMemoryStore

    runtime, _tokenizer, _model, _unused = make_runtime(tmp_path)
    store = PersistentMemoryStore(tmp_path / "dialogue_memory.db", create=True)
    runtime.bind_memory(store, partition="live")
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    snapshot = tmp_path / "live.pt"
    output = tmp_path / "rows.jsonl"
    trainer = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path, snapshot_path=snapshot,
        output_path=output, device="cpu")
    try:
        version_before = store.latest_version
        step_before = trainer.global_step
        trainer.dialogue_turn("你的名字是什么？", session_id="s1")
        assert store.latest_version == version_before

        trainer.dialogue_turn(
            "你的名字叫小梦。", session_id="s1",
            teacher_target="我的名字叫小梦。")
        assert store.latest_version == version_before + 1
        assert trainer.global_step == step_before + 1
        assert store.visible_evidence_count(
            partitions=("live",), observed_through=10 ** 9) >= 1

        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        memory = saved["extra"]["persistent_memory"]
        assert memory["store_uuid"] == store.store_uuid
        assert memory["latest_version"] == store.latest_version
        assert saved["training_state"]["memory"] == {
            "identity": store.store_uuid, "version": store.latest_version}

        recalled = trainer.dialogue_turn("你的名字是什么？", session_id="s1")
        assert store.latest_version == version_before + 1
        assert recalled.recalled
        assert set(recalled.recalled) <= {
            row[0] for row in store.connection.execute(
                "SELECT evidence_id FROM observed_evidence").fetchall()
        }
        manifest = json.loads(
            (tmp_path / "rows.jsonl.manifest.json").read_text(encoding="utf-8"))
        assert manifest["memory_store_uuid"] == store.store_uuid
        assert manifest["memory_latest_version"] == store.latest_version
    finally:
        store.close()


def test_live_correction_keeps_the_same_graph_until_the_single_update(
        tmp_path: Path, monkeypatch):
    runtime, _tokenizer, _model, _unused = make_runtime(tmp_path)
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    snapshot = tmp_path / "live.pt"
    trainer = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path, snapshot_path=snapshot,
        output_path=tmp_path / "rows.jsonl", device="cpu")

    trainer.dialogue_turn("多少个", session_id="s1")
    assert trainer._credit_span_open is True
    assert runtime.thought is not None
    assert runtime.thought.state.requires_grad
    assert runtime.thought.state.grad_fn is not None
    question_state = runtime.thought.state
    question_state.retain_grad()
    captured = {}
    from brain3 import reasoning_training
    original_step = reasoning_training._clip_and_step

    def inspect_before_step(model, optimizer, **kwargs):
        captured["question_grad"] = (None if question_state.grad is None
                                      else question_state.grad.detach().clone())
        return original_step(model, optimizer, **kwargs)

    monkeypatch.setattr(reasoning_training, "_clip_and_step", inspect_before_step)

    trainer.dialogue_turn(
        "刚才错了，答案是2个", session_id="s1", teacher_target="答案是2个")
    assert trainer._credit_span_open is False
    assert runtime.thought is not None
    assert runtime.thought.state.requires_grad is False
    assert captured["question_grad"] is not None
    assert torch.isfinite(captured["question_grad"]).all()
    assert float(captured["question_grad"].abs().sum()) > 0.0


def test_snapshot_restart_does_not_silently_drop_direct_credit(tmp_path: Path):
    runtime, _tokenizer, _model, _unused = make_runtime(tmp_path)
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    snapshot = tmp_path / "live.pt"
    output = tmp_path / "rows.jsonl"
    trainer = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path, snapshot_path=snapshot,
        output_path=output, device="cpu")
    trainer.dialogue_turn("多少个", session_id="s1")

    # Re-opening the trainer restores values and timeline metadata, but an
    # autograd graph cannot be reconstructed from a torch snapshot. The
    # correction must fail closed instead of pretending it credits the old
    # answer through the current post-restart state.
    reloaded = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path, snapshot_path=snapshot,
        output_path=output, device="cpu")
    runtime.restore(snapshot)
    with pytest.raises(RuntimeError, match="direct correction credit is unavailable"):
        reloaded.dialogue_turn(
            "刚才错了，答案是2个", session_id="s1", teacher_target="答案是2个")


def test_correction_requires_a_completed_ordinary_turn(tmp_path: Path):
    runtime, _tokenizer, _model, _unused = make_runtime(tmp_path)
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    trainer = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path,
        snapshot_path=tmp_path / "live.pt", output_path=tmp_path / "rows.jsonl",
        device="cpu")
    with pytest.raises(RuntimeError, match="immediately follow"):
        trainer.dialogue_turn(
            "这是纠正", session_id="s1", teacher_target="正确答案")

    trainer.dialogue_turn("问题", session_id="s1")
    with pytest.raises(ValueError, match="session"):
        trainer.dialogue_turn(
            "跨会话纠正", session_id="s2", teacher_target="正确答案")


def test_dry_run_refuses_to_claim_an_update(tmp_path: Path):
    with pytest.raises(ValueError, match="dry run"):
        collect_experience(
            question="问题", attempt="不知道", feedback="改", target="答案",
            output_path=tmp_path / "rows.jsonl", dry_run=True,
            online_update=True)


def test_online_update_preserves_the_inherited_training_position(tmp_path: Path):
    import torch as _torch
    from brain3.checkpoint import build_training_state, save_ckpt

    runtime, _tokenizer, model, _unused = make_runtime(tmp_path)
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    state = _torch.load(checkpoint, map_location="cpu", weights_only=False)
    training = build_training_state(
        model=model, global_update=int(state["global_step"]),
        tokenizer_tokens=int(state["seen_tokens"]),
        memory_cursor=7, data_cursor=9, row_order={"seed": 123},
        credit_spans={"sample_id": "kept"},
        memory_identity="mem-1", memory_version=3,
        recovery_mode="fresh_optimizer")
    state["training_state"] = training
    save_ckpt(state, str(checkpoint))
    trainer = OnlineDialogueTrainer(
        runtime=runtime, checkpoint_path=checkpoint,
        tokenizer_path=tokenizer_path,
        snapshot_path=tmp_path / "live.pt", device="cpu")
    collect_experience(
        question="问题", attempt="旧答案", feedback="老师纠正", target="新答案",
        runtime=runtime, trainer=trainer,
        output_path=tmp_path / "rows.jsonl",
        snapshot_path=tmp_path / "live.pt")
    updated = _torch.load(checkpoint, map_location="cpu", weights_only=False)
    kept = updated["training_state"]
    assert kept["memory_cursor"] == 7
    assert kept["data_cursor"] == 9
    assert kept["row_order"] == {"seed": 123}
    assert kept["credit_spans"] == {"sample_id": "kept"}
    assert kept["memory"] == {"identity": "mem-1", "version": 3}
    assert kept["inherited_weight_digest"] == training["inherited_weight_digest"]


def test_a_pending_online_update_blocks_before_touching_the_runtime(tmp_path: Path):
    runtime, _tokenizer, _model, _unused = make_runtime(tmp_path)
    snapshot = tmp_path / "live.pt"
    Path(str(snapshot) + ".online_pending").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="previous online update"):
        collect_experience(
            question="问题", attempt="旧答案", feedback="纠正", target="新答案",
            runtime=runtime, output_path=tmp_path / "rows.jsonl",
            snapshot_path=snapshot)


def test_pending_marker_after_complete_commit_is_cleared_idempotently(tmp_path: Path):
    checkpoint = tmp_path / "brain3.pt"
    snapshot = tmp_path / "live.pt"
    output = tmp_path / "rows.jsonl"
    pending = Path(str(snapshot) + ".online_pending")
    checkpoint.write_bytes(b"new-checkpoint")
    snapshot.write_bytes(b"committed-snapshot")
    row = {"sample_id": "experience-1"}
    output.write_bytes(_row_bytes(row))
    manifest = {
        "schema": RECEIPT_SCHEMA,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256_bytes(checkpoint.read_bytes()),
        "output_path": str(output.resolve()),
        "snapshot_path": str(snapshot.resolve()),
        "row_count": 1,
        "last_experience_id": "experience-1",
        "last_row_sha256": _sha256_bytes(_row_bytes(row)),
        "snapshot_sha256": _sha256_bytes(snapshot.read_bytes()),
        "memory_store_uuid": None,
        "memory_latest_version": None,
    }
    _manifest_path(output).write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    pending.write_text(json.dumps({
        "schema": "brain3-online-update-pending/v1",
        "experience_id": "experience-1",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256_before": "0" * 64,
        "snapshot": str(snapshot.resolve()),
        "output": str(output.resolve()),
        "memory_store_uuid_before": None,
        "memory_version_before": None,
    }), encoding="utf-8")

    _settle_online_pending(pending, checkpoint, snapshot=snapshot, output=output)
    assert not pending.exists()


def test_completed_pending_with_bound_memory_requires_the_store(tmp_path: Path):
    checkpoint = tmp_path / "brain3.pt"
    snapshot = tmp_path / "live.pt"
    output = tmp_path / "rows.jsonl"
    pending = Path(str(snapshot) + ".online_pending")
    checkpoint.write_bytes(b"new-checkpoint")
    snapshot.write_bytes(b"committed-snapshot")
    row = {"sample_id": "experience-1"}
    output.write_bytes(_row_bytes(row))
    _manifest_path(output).write_text(json.dumps({
        "schema": RECEIPT_SCHEMA,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256_bytes(checkpoint.read_bytes()),
        "output_path": str(output.resolve()),
        "snapshot_path": str(snapshot.resolve()),
        "row_count": 1,
        "last_experience_id": "experience-1",
        "last_row_sha256": _sha256_bytes(_row_bytes(row)),
        "snapshot_sha256": _sha256_bytes(snapshot.read_bytes()),
        "memory_store_uuid": "store-1",
        "memory_latest_version": 4,
    }), encoding="utf-8")
    pending.write_text(json.dumps({
        "schema": "brain3-online-update-pending/v1",
        "experience_id": "experience-1",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256_before": "0" * 64,
        "snapshot": str(snapshot.resolve()),
        "output": str(output.resolve()),
        "memory_store_uuid_before": "store-1",
        "memory_version_before": 3,
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="previous online update"):
        _settle_online_pending(pending, checkpoint, snapshot=snapshot, output=output)
    assert pending.is_file()


def test_current_course_checkpoint_is_refused_for_local_teaching(tmp_path: Path):
    from brain3.checkpoint import build_training_state, save_ckpt

    runtime, _tokenizer, model, _unused = make_runtime(tmp_path)
    checkpoint, tokenizer_path = _checkpoint(tmp_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    training = build_training_state(
        model=model, global_update=int(state["global_step"]),
        tokenizer_tokens=int(state["seen_tokens"]),
        memory_cursor=0, data_cursor=0,
        recovery_mode="exact_resume")
    training["optimizer_state_parameter_names"] = []
    state["training_state"] = training
    save_ckpt(state, str(checkpoint))
    with pytest.raises(ValueError, match="current unified-course checkpoint"):
        OnlineDialogueTrainer(
            runtime=runtime, checkpoint_path=checkpoint,
            tokenizer_path=tokenizer_path,
            snapshot_path=tmp_path / "live.pt", device="cpu")


def test_teaching_lease_rejects_a_second_writer(tmp_path: Path):
    checkpoint = tmp_path / "brain3.pt"
    checkpoint.write_bytes(b"checkpoint")
    first = _TeachingLease(checkpoint)
    with first:
        with pytest.raises(RuntimeError, match="another local teaching writer"):
            with _TeachingLease(checkpoint):
                pass
    assert not Path(str(checkpoint) + ".teach.lock").exists()


def test_pending_marker_requires_complete_memory_identity_fields(tmp_path: Path):
    checkpoint = tmp_path / "brain3.pt"
    checkpoint.write_bytes(b"checkpoint")
    snapshot = tmp_path / "live.pt"
    output = tmp_path / "rows.jsonl"
    pending = Path(str(snapshot) + ".online_pending")
    pending.write_text(json.dumps({
        "schema": "brain3-online-update-pending/v1",
        "experience_id": "lesson",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256_before": "0" * 64,
        "snapshot": str(snapshot.resolve()),
        "output": str(output.resolve()),
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="previous online update"):
        _settle_online_pending(pending, checkpoint, snapshot=snapshot, output=output)
    assert pending.is_file()
