"""Canonical capacity admission and recovery at actual persistence boundaries."""

import os

import pytest

from mind_seed import CharacterOrgan, CoreConfig, SeedCore, SeedRuntime
from mind_seed.checkpoint import CheckpointError
from mind_seed.gate import BirthSpec, GateError
from mind_seed.schema import canonical_bytes, freeze_json, capacity_contract


def runtime_at(root, *, interval=32, goals=None):
    return SeedRuntime.local(
        SeedCore(CoreConfig(initial_nodes=4, initial_edges=8)), CharacterOrgan(),
        checkpoint_dir=root, checkpoint_every=interval, goals=goals)


def test_birth_local_uses_the_canonical_default_encoding_capacity(tmp_path):
    runtime = runtime_at(tmp_path)
    contract = capacity_contract()
    birth = BirthSpec.local(runtime.organ.describe(), runtime.core.config)
    assert "encoding_capacity" not in birth.resources
    assert runtime.core.config.encoding_capacity == contract["core_default_bytes"]
    birth.validate(runtime.organ.describe(), runtime.core.config)

    larger = SeedCore(CoreConfig(encoding_capacity=contract["core_default_bytes"] * 2))
    larger_birth = BirthSpec.local(runtime.organ.describe(), larger.config)
    assert larger_birth.resources["encoding_capacity"] == larger.config.encoding_capacity
    larger_birth.validate(runtime.organ.describe(), larger.config)


def fill_to_size(mapping, size, key="容量边界"):
    """Fill a real canonical JSON object with three-byte Chinese characters."""
    mapping[key] = ""
    remaining = size - len(canonical_bytes(mapping))
    assert remaining >= 0
    mapping[key] = "中" * (remaining // 3) + "x" * (remaining % 3)
    assert len(canonical_bytes(mapping)) == size
    assert freeze_json(mapping).byte_length == size


def test_chinese_experience_at_exact_memory_bound_restores_and_one_byte_more_refuses(tmp_path):
    runtime = runtime_at(tmp_path)
    text = "你好，世界。"
    result = runtime.receive(payload=list(text.encode("utf-8")), authority="owner", lesson_id="中文")
    assert result["learned_symbols"] == len(text.encode("utf-8"))
    candidate = runtime.core.clone()
    fill_to_size(candidate.memory, candidate.config.memory_capacity * 128)
    runtime._commit(core=candidate)
    accepted = runtime.state_digest()
    # The full runtime may exceed 512 KiB; only Core.memory has that bound.
    assert len(canonical_bytes(runtime.state_dict())) > 524288
    restored = runtime_at(tmp_path)
    assert restored.restore_latest() and restored.state_digest() == accepted
    assert restored.core.memory["experience_model"] == candidate.memory["experience_model"]

    too_large = runtime.core.clone()
    too_large.memory["容量边界"] += "x"
    with pytest.raises(GateError, match="invalid checkpoint memory"):
        runtime._commit(core=too_large)
    with pytest.raises(ValueError, match="invalid checkpoint memory"):
        SeedCore.from_state_dict(too_large.state_dict())
    assert runtime.state_digest() == accepted
    assert runtime_at(tmp_path).restore_latest()
    assert runtime.checkpoints.latest()[0] == runtime.state_dict()


def test_real_receive_rejects_without_replacing_full_memory_or_input(tmp_path):
    runtime = runtime_at(tmp_path)
    fill_to_size(runtime.core.memory, runtime.core.config.memory_capacity * 128)
    runtime.save_checkpoint()
    before = runtime.state_dict()
    with pytest.raises(GateError, match="invalid checkpoint memory"):
        runtime.receive(payload=list("你好".encode("utf-8")), authority="owner", lesson_id="中文")
    assert runtime.state_dict() == before
    restored = runtime_at(tmp_path)
    assert restored.restore_latest() and restored.state_dict() == before


def test_explicit_snapshot_rejects_over_capacity_without_overwriting_durable_head(tmp_path):
    runtime = runtime_at(tmp_path)
    runtime.receive(payload=list("已有经验".encode("utf-8")), authority="owner")
    runtime.save_checkpoint()
    before = runtime.state_dict()
    fill_to_size(runtime.core.memory, runtime.core.config.memory_capacity * 128 + 1)
    with pytest.raises(GateError, match="invalid checkpoint memory"):
        runtime.save_checkpoint()
    restored = runtime_at(tmp_path)
    assert restored.restore_latest() and restored.state_dict() == before


def test_pending_staged_capacity_refuses_before_execute(tmp_path, monkeypatch):
    runtime = runtime_at(tmp_path, goals={"read.present": 1.0})
    runtime.organ.feed("中".encode("utf-8"))
    runtime.save_checkpoint()
    before = runtime.state_dict()
    original_tick = SeedCore.tick
    executed = []

    def stage_over_capacity(self, *args, **kwargs):
        result = original_tick(self, *args, **kwargs)
        fill_to_size(self.memory, self.config.memory_capacity * 128 + 1)
        return result

    monkeypatch.setattr(SeedCore, "tick", stage_over_capacity)
    monkeypatch.setattr(runtime.organ, "execute_command", lambda *args: executed.append(args))
    with pytest.raises(GateError, match="invalid checkpoint memory"):
        runtime.tick()
    assert executed == [] and runtime.pending_effect is None
    assert runtime.state_dict() == before
    restored = runtime_at(tmp_path)
    assert restored.restore_latest() and restored.state_dict() == before


@pytest.mark.parametrize("boundary", ["core", "runtime", "pending"])
def test_canonical_chinese_encoding_bounds_are_inclusive(tmp_path, boundary):
    runtime = runtime_at(tmp_path)
    state = runtime.state_dict()
    if boundary == "core":
        target, limit = state["core"], runtime.core.config.encoding_capacity
    elif boundary == "runtime":
        target, limit = state, 4 * runtime.core.config.encoding_capacity
    else:
        target = state["pending_effect"] = {"staged": runtime.core.state_dict()}
        limit = 8388608
    fill_to_size(target, limit)
    runtime._check_state_capacity(state)
    target["容量边界"] += "x"
    with pytest.raises(GateError, match="encoding capacity"):
        runtime._check_state_capacity(state)


def test_restore_over_capacity_keeps_live_subject_and_organ_unchanged(tmp_path):
    runtime = runtime_at(tmp_path)
    runtime.receive(payload=list("原状态".encode("utf-8")), authority="owner")
    before = runtime.state_dict()
    corrupt = runtime.state_dict()
    fill_to_size(corrupt["core"]["memory"], runtime.core.config.memory_capacity * 128 + 1)
    # The generic byte journal authenticates bytes, not Runtime's capacity contract.
    runtime.checkpoints.save(corrupt, runtime.sequence)
    with pytest.raises(CheckpointError, match="invalid checkpoint memory"):
        runtime.restore_latest()
    assert runtime.state_dict() == before


@pytest.mark.parametrize("when", ["before_replace", "after_replace"])
def test_chinese_receive_interrupt_restores_exact_durable_side(tmp_path, monkeypatch, when):
    runtime = runtime_at(tmp_path)
    runtime.receive(payload=list("原有经验".encode("utf-8")), authority="owner")
    runtime.save_checkpoint()
    before = runtime.state_dict()
    original_replace = os.replace

    def interrupt(src, dst):
        if "transaction_" in str(dst):
            if when == "after_replace":
                original_replace(src, dst)
            raise KeyboardInterrupt("journal boundary interruption")
        return original_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr("mind_seed.checkpoint.os.replace", interrupt)
        with pytest.raises(KeyboardInterrupt, match="journal boundary"):
            runtime.receive(payload=list("继续学习".encode("utf-8")), authority="owner")
    assert runtime.state_dict() == before
    restored = runtime_at(tmp_path)
    assert restored.restore_latest()
    if when == "before_replace":
        assert restored.state_dict() == before
        restored.receive(payload=list("继续学习".encode("utf-8")), authority="owner")
    else:
        assert restored.sequence == before["sequence"] + 1
    assert restored.core.memory["experience_model"]["pos"] == len("原有经验继续学习".encode("utf-8"))
    durable = restored.state_dict()
    again = runtime_at(tmp_path)
    assert again.restore_latest() and again.state_dict() == durable


def test_chinese_experience_journal_survives_failed_snapshot(tmp_path, monkeypatch):
    runtime = runtime_at(tmp_path, interval=1)
    runtime.save_checkpoint()

    def fail_snapshot(*args, **kwargs):
        raise OSError("snapshot interrupted after durable journal")

    monkeypatch.setattr(runtime.checkpoints, "_write_snapshot", fail_snapshot)
    runtime.receive(payload=list("你好，世界。".encode("utf-8")), authority="owner")
    assert "snapshot interrupted" in runtime.checkpoints.last_snapshot_error
    restored = runtime_at(tmp_path)
    assert restored.restore_latest() and restored.state_dict() == runtime.state_dict()


def test_real_pending_admission_reserves_exact_recovery_halt_bytes(tmp_path, monkeypatch):
    runtime = runtime_at(tmp_path, goals={"read.present": 1.0})
    runtime.organ.feed("中".encode("utf-8"))

    def interrupt_before_execute(*args):
        raise KeyboardInterrupt("prepared action remains unresolved")

    with monkeypatch.context() as patch:
        patch.setattr(runtime.organ, "execute_command", interrupt_before_execute)
        with pytest.raises(KeyboardInterrupt, match="prepared action"):
            runtime.tick()
    assert runtime.pending_effect is not None and runtime.halted is None
    contract = capacity_contract()
    reserve = (len(canonical_bytes(contract["pending_recovery_halt"]))
               - len(canonical_bytes(None)))
    assert reserve > 0
    limit = runtime.core.config.encoding_capacity * contract["runtime_core_multiplier"]
    state = runtime.state_dict()
    state["rewrite_status"] = {}
    room = limit - reserve - len(canonical_bytes(state)) + len(canonical_bytes({}))
    fill_to_size(state["rewrite_status"], room)
    runtime._commit(pending=runtime.pending_effect,
                    protected={"rewrite_status": state["rewrite_status"]}, advance=False)
    assert len(canonical_bytes(runtime.state_dict())) == limit - reserve
    before = runtime.state_digest()
    too_large = dict(state["rewrite_status"])
    too_large["容量边界"] += "x"
    with pytest.raises(GateError, match="authorized encoding capacity"):
        runtime._commit(pending=runtime.pending_effect,
                        protected={"rewrite_status": too_large}, advance=False)
    assert runtime.state_digest() == before
    runtime.save_checkpoint()
    expected = runtime.state_dict()
    expected["halted"] = contract["pending_recovery_halt"]
    assert len(canonical_bytes(expected)) == limit
    restored = runtime_at(tmp_path)
    assert restored.restore_latest() and restored.state_dict() == expected


@pytest.mark.parametrize("halted", [None, "", "already paused"])
def test_recovery_reserve_matches_actual_halt_normalization(tmp_path, halted):
    state = runtime_at(tmp_path).state_dict()
    state["pending_effect"] = {"staged": state["core"]}
    state["halted"] = halted
    contract = capacity_contract()
    limit = state["core"]["config"].get("encoding_capacity", contract["core_default_bytes"]) * contract["runtime_core_multiplier"]
    normalized_halt = halted or contract["pending_recovery_halt"]
    reserve = max(0, len(canonical_bytes(normalized_halt)) - len(canonical_bytes(halted)))
    fill_to_size(state, limit - reserve)
    SeedRuntime._check_state_capacity(state)
    state["容量边界"] += "x"
    with pytest.raises(GateError, match="authorized encoding capacity"):
        SeedRuntime._check_state_capacity(state)


@pytest.mark.parametrize("old_contract", ["missing", "different_pending_bound"])
def test_old_capacity_contract_certificate_rejected_without_state_change(tmp_path, monkeypatch, old_contract):
    from mind_seed import certify_future, check_future, GoalSpec, certify_history_goal
    from mind_seed.machine import ProofError
    from test_future import born, authorize
    import mind_seed.runtime as runtime_module

    runtime = born(tmp_path)
    runtime.set_goal(GoalSpec(kind="history", history=certify_history_goal({
        "op": "constant", "value": "1/2"})), authority="owner")
    authorize(runtime)
    proposal = runtime.core.propose_rewrite([
        {"op": "learning", "field": "trace_decay", "value": 0.2}])
    before = canonical_bytes(runtime.state_dict())
    current_context = runtime.rewrite_certificate_context
    with monkeypatch.context() as old:
        if old_contract == "missing":
            # Reproduce the previous certificate context: no capacity binding.
            def legacy_context():
                context = current_context()
                del context["capacity_contract"]
                return context
            old.setattr(runtime, "rewrite_certificate_context", legacy_context)
        else:
            contract = runtime_module.capacity_contract()
            contract["pending_bytes"] += 1
            old.setattr(runtime_module, "capacity_contract", lambda: contract)
        certificate = certify_future(runtime, proposal)
        assert certificate["support"]["status"] == "VALID"
        assert check_future(runtime, proposal, certificate) == certificate
    with pytest.raises(ProofError, match="another life context"):
        check_future(runtime, proposal, certificate)
    assert canonical_bytes(runtime.state_dict()) == before
