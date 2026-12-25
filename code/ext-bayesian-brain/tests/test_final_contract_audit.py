"""Executable counterexamples from the final source audit; tiny local fixtures."""
import copy
import json
import random

import numpy as np
import pytest
import torch

from tests.test_runtime_loop import make_runtime, assert_nested_equal


def test_failed_second_transition_preserves_the_previous_event(tmp_path, monkeypatch):
    runtime, _, model, _ = make_runtime(tmp_path)
    runtime.observe_message("你好", session_id="first")
    before = runtime.snapshot()
    transition = model.token_step
    count = 0

    def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected second-token failure")
        return transition(*args, **kwargs)

    monkeypatch.setattr(model, "token_step", fail_second)
    with pytest.raises(RuntimeError, match="second-token"):
        runtime.observe_event("user", "你好呀", session_id="next", event_id="failed")
    assert count == 2
    assert_nested_equal(before, runtime.snapshot(), exact=True)


def test_initial_content_uses_the_state_radius_for_history(tmp_path, monkeypatch):
    runtime, _, model, _ = make_runtime(tmp_path)
    radius = float(model.config.state_radius)
    content = torch.zeros(1, 1, model.config.dim)
    content[..., 0] = radius * 1.5
    assert content.norm() < model.config.content_radius
    monkeypatch.setattr(model, "encode_causal_positions", lambda *a, **kw: content)
    thought = model.begin_thought(torch.tensor([[5]]))
    assert thought.history_mean.norm() <= radius + 1e-4
    assert torch.equal(thought.content, content[:, 0])
    step = model.cognitive_step
    def checked(thought, **kwargs):
        assert thought.history_mean.norm() <= radius + 1e-4
        return step(thought, **kwargs)
    monkeypatch.setattr(model, "cognitive_step", checked)
    model.reasoning_logits(torch.tensor([[5, 6]]), anchors=[0], ticks=1)


def test_first_position_stop_can_produce_an_empty_utterance(tmp_path):
    runtime, _, model, _ = make_runtime(tmp_path)
    with torch.no_grad():
        model.cognitive_stop_head.weight.zero_()
        model.cognitive_stop_head.bias.zero_()
        model.cognitive_stop_head.bias[0] = 20
    result = runtime.say_turn("你好", session_id="s1")
    assert result.reply == ""
    assert runtime.last_speech_trace == []
    assert runtime.latest_observation.source == "endogenous"
    path = tmp_path / "empty.pt"
    runtime.save(path)
    runtime.restore(path)


def test_sensory_failure_rolls_back_text_and_sensory_state(tmp_path, monkeypatch):
    runtime, _, _, _ = make_runtime(tmp_path)
    runtime.observe_message("你好", session_id="s1")
    before = runtime.snapshot()
    monkeypatch.setattr(runtime.sensory, "encode", lambda *a: None)

    def failed(*args, **kwargs):
        runtime.thought.content = runtime.thought.content + 1
        raise RuntimeError("sensory F failed")

    monkeypatch.setattr(runtime.sensory, "observe", failed)
    with pytest.raises(RuntimeError, match="sensory F"):
        runtime.observe_image("image", torch.zeros(1, 3, 8, 8))
    assert_nested_equal(before, runtime.snapshot(), exact=True)


def test_restore_rejects_a_different_open_observation(tmp_path):
    runtime, _, _, _ = make_runtime(tmp_path)
    runtime.observe_message("你好", session_id="s1")
    before = runtime.snapshot()
    corrupt = copy.deepcopy(before)
    corrupt["dialogue"]["last_observed"]["content"] = "未观察过的内容"
    path = tmp_path / "corrupt.pt"
    torch.save(corrupt, path)
    with pytest.raises(ValueError, match="open event"):
        runtime.restore(path)
    assert_nested_equal(before, runtime.snapshot(), exact=True)
    corrupt["latest_observation"]["text"] = "再见"
    corrupt["observation_log"][-1]["text"] = "再见"
    corrupt["dialogue"]["last_observed"]["content"] = "再见"
    torch.save(corrupt, path)
    with pytest.raises(ValueError, match="observed tokens"):
        runtime.restore(path)
    assert_nested_equal(before, runtime.snapshot(), exact=True)


def test_memory_ingest_failure_cannot_publish_a_partial_event(tmp_path, monkeypatch):
    from brain3.dialogue_memory import write_dialogue_facts
    runtime, tokenizer, _, store = make_runtime(tmp_path, with_store=True)
    before = store.latest_version
    original = store.stage_observed
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second staging chunk failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "stage_observed", fail_second)
    try:
        with pytest.raises(RuntimeError, match="staging chunk"):
            write_dialogue_facts(store, [{"sample_id": "s", "events": [
                {"event_id": "e", "role": "user", "content": "预算三千块。改成两千八。"}]}],
                tokenizer, tokenizer_sha256=runtime.tokenizer_sha256, batch=1)
        assert calls == 2
        assert store.latest_version == before
        assert not store.connection.execute(
            "SELECT 1 FROM transactions WHERE status='open'").fetchone()
    finally:
        store.close()


def test_replay_stays_mapped_and_integer_conversion_is_per_block(tmp_path):
    from brain3.reasoning_training import _load_replay_blocks
    path = tmp_path / "replay.npy"
    np.save(path, np.arange(128, dtype=np.uint32).reshape(8, 16))
    blocks = _load_replay_blocks(path)
    assert isinstance(blocks, np.memmap) and blocks.dtype == np.uint32
    selected = torch.tensor(blocks[3][None], dtype=torch.long)
    assert selected.dtype == torch.int64 and selected.shape == (1, 16)
    np.save(path.with_name("bad.npy"), np.ones((2, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="integer"):
        _load_replay_blocks(path.with_name("bad.npy"))


def test_reasoning_stop_label_is_eos_at_every_depth(tmp_path, monkeypatch):
    from brain3 import block_lm, reasoning_training as training
    from brain3.dialogue_training import EOS_ID
    runtime, tokenizer, model, _ = make_runtime(tmp_path)
    captured = {}
    objective = block_lm.multi_depth_reasoning_loss

    def capture(output, tokens, **kwargs):
        captured["labels"] = kwargs["stop_labels"]
        captured["targets"] = tokens[:, 1:][:, output["anchors"]].reshape(-1)
        return objective(output, tokens, **kwargs)

    monkeypatch.setattr(block_lm, "multi_depth_reasoning_loss", capture)
    training.reasoning_step(model, tokenizer,
        {"prompt": "你好", "answer": "你好呀", "depth_hint": 2}, random.Random(2), device="cpu")
    expected = (captured["targets"] == EOS_ID).float()
    assert expected.sum() == 1
    assert torch.equal(captured["labels"], expected.expand_as(captured["labels"]))


def test_formal_gate_rejects_missing_receipt_before_opening_assets(tmp_path):
    from brain3.reasoning_training import train_reasoning_loop
    with pytest.raises(ValueError, match="hardware-probe-receipt"):
        train_reasoning_loop({}, checkpoint_path=tmp_path / "missing.pt",
            tasks_path=tmp_path / "missing.jsonl", tokenizer_path=tmp_path / "missing.json",
            formal=True, updates=1)


def test_event_depth_configuration_cannot_claim_unexecuted_ticks(tmp_path):
    from brain3.reasoning_training import train_reasoning_loop
    with pytest.raises(ValueError, match="one F per token"):
        train_reasoning_loop({}, checkpoint_path=tmp_path / "missing.pt",
            tasks_path=tmp_path / "missing.jsonl", tokenizer_path=tmp_path / "missing.json",
            memory_rows_path=tmp_path / "memory.jsonl", memory_every=2,
            memory_ticks=2, updates=1)


def test_hardware_receipt_binds_code_data_device_and_actual_checks(tmp_path):
    from tools.unified_training_readiness import HARDWARE_SCHEMA, validate_hardware_probe
    path = tmp_path / "receipt.json"
    contract = {"code": "current", "training_data_sha256": "current"}
    device = {"name": "test_device_not_real", "total_memory": 1000}
    receipt = {"schema": HARDWARE_SCHEMA, "status": "PASS", "contract": contract,
        "device": device, "cases": [{"kind": "memory"}, {"kind": "reasoning"}],
        "checks": {"real_updates": 3, "saved_and_exact_resumed": True,
            "finite_gradients": True, "language_replay_in_memory_updates": True,
            "resource_extrema_covered": True, "all_reasoning_cases_at_max_ticks": True},
        "peak_allocated_bytes": 800}
    path.write_text(json.dumps(receipt), encoding="utf-8")
    validate_hardware_probe(path, expected_contract=contract, expected_device=device)
    with pytest.raises(ValueError, match="contract differs"):
        validate_hardware_probe(path, expected_contract={"code": "changed"})
    with pytest.raises(ValueError, match="device"):
        validate_hardware_probe(path, expected_contract=contract, expected_device={"name": "other"})
    receipt["checks"]["saved_and_exact_resumed"] = False
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="save/restore"):
        validate_hardware_probe(path, expected_contract=contract)


def test_probe_selects_token_and_event_extrema_and_uses_real_depth_policy(tmp_path, monkeypatch):
    from tools.admission_hardware_probe import select_resource_cases, probe_schedule
    from brain3 import reasoning_training as training
    _, tokenizer, _, _ = make_runtime(tmp_path)
    def row(name, repeats, text):
        return {"sample_id": name, "events": [
            {"event_id": str(i), "session_id": "s1", "role": "user" if i % 2 == 0 else "assistant",
             "content": text, "train_target": i % 2 == 1} for i in range(repeats)]}
    rows = [row("many", 6, "你好"), row("long", 2, "你好呀" * 30)]
    tasks = [{"task_id": "short", "prompt": "你好", "answer": "你好", "depth_hint": 2},
             {"task_id": "long", "prompt": "你好呀" * 30, "answer": "你好呀" * 5, "depth_hint": 2}]
    memory, selected, cases = select_resource_cases(tokenizer, rows, tasks)
    assert {r["sample_id"] for r in memory} == {"many", "long"}
    seed, updates = probe_schedule(selected, len(memory), 11, 6)
    rng, covered = random.Random(seed), set()
    for _ in range(updates // 2):
        i = rng.randrange(len(selected))
        if training.choose_ticks(selected[i], rng, max_ticks=6) == 6:
            covered.add(i)
        rng.randrange(11)
    assert covered == set(range(len(selected)))


def test_computational_identity_includes_transitive_f_dependencies():
    from tools.unified_training_readiness import training_code_identity
    identity = training_code_identity()
    for path in ("brain3/encoder.py", "brain3/liquid.py", "brain3/context_memory.py",
                 "tools/admission_hardware_probe.py"):
        assert len(identity[path]) == 64


def test_probe_orchestration_uses_real_trainer_and_exact_resume_on_disposable_fixture(
        tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tools import admission_hardware_probe as probe
    from tests.test_reasoning_training import make_setup
    checkpoint, tokenizer, tasks = make_setup(tmp_path)
    original = checkpoint.read_bytes()
    memory = tmp_path / "memory.jsonl"
    memory.write_text(json.dumps({"sample_id": "fixture", "events": [
        {"event_id": "e1", "session_id": "s1", "role": "user", "content": "hello world"},
        {"event_id": "e2", "session_id": "s1", "role": "assistant", "content": "hello",
         "train_target": True}]}), encoding="utf-8")
    replay = tmp_path / "replay.npy"
    np.save(replay, np.array([[3, 4, 5, 6, 7, 8]], dtype=np.uint32))
    # Tests the orchestration only. Fake hardware counters never leave tmp_path
    # and are not installed in production or written as a project receipt.
    monkeypatch.setattr(probe, "current_hardware_identity", lambda: {
        "name": "unit_test_cpu_fixture", "total_memory": 1000})
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 800)
    report = probe.run_probe(SimpleNamespace(
        checkpoint=checkpoint, tokenizer=tokenizer, tasks=tasks, memory_rows=memory,
        replay_blocks=replay, max_ticks=2, memory_ticks=1, amp="off", scratch_dir=tmp_path))
    assert report["checks"]["saved_and_exact_resumed"]
    assert report["checks"]["resource_extrema_covered"]
    assert report["checks"]["all_reasoning_cases_at_max_ticks"]
    assert checkpoint.read_bytes() == original
    assert not list(tmp_path.glob("brain3_hardware_*"))


@pytest.mark.parametrize("foundation", [False, True])
def test_foundation_plan_identity_applies_only_to_its_own_stage(tmp_path, monkeypatch, foundation):
    from brain3 import architecture_guard as guard, learning_stages
    root = tmp_path / "project"
    (root / "checkpoints").mkdir(parents=True)
    checkpoint = root / "checkpoints/brain3.pt"
    checkpoint.write_bytes(b"test fixture")
    plan = root / "foundation.json"
    plan.write_text(json.dumps({"checkpoint": str(checkpoint), "identity": "old_foundation"}))
    monkeypatch.setattr(guard, "ROOT", root)
    monkeypatch.setattr(guard, "CHECKPOINT", checkpoint)
    monkeypatch.setattr(guard, "PLAN", plan)
    stage = (learning_stages.LearningStage.FOUNDATION_PRETRAINING if foundation
             else learning_stages.LearningStage.DIALOGUE_POSTTRAINING)
    monkeypatch.setattr(learning_stages, "validate_checkpoint_contract", lambda extra: stage)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: {
        "config": {"dim": 16}, "global_step": 7, "extra": {}})
    if foundation:
        with pytest.raises(RuntimeError, match="plan identity"):
            guard.current_model()
    else:
        assert guard.current_model()["learning_stage"] == stage.value
