"""协议层与 checkpoint 层单元测试（方案书 §14 Step 2、Step 3）。

这些测试全部在单进程内完成，不启动主体；进程级验证在 test_recovery.py 与
test_fault_injection.py。
"""

from __future__ import annotations

import json
import os

import pytest

from cno_runtime import checkpoint as C
from cno_runtime import protocol as P


# --------------------------------------------------------------------------
# protocol
# --------------------------------------------------------------------------


def test_canonical_bytes_stable_and_key_order_independent():
    state = P.default_state()
    forward = P.canonical_json_bytes(state)
    shuffled = {key: state[key] for key in reversed(list(state))}
    assert forward == P.canonical_json_bytes(shuffled)
    assert forward == P.canonical_json_bytes(json.loads(forward))
    assert b" " not in forward.replace(b'"', b"")


def test_sha256_known_vector():
    assert (
        P.sha256_hex(b"abc")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda state: state.update({"schema": 2}),
        lambda state: state.update({"extra": 1}),
        lambda state: state.pop("counter"),
        lambda state: state.update({"counter": -1}),
        lambda state: state.update({"event_seq": "3"}),
        lambda state: state["memory"].update({"running_sum": "5"}),
        lambda state: state["memory"].update({"observations": [1, "2"]}),
    ],
)
def test_validate_state_rejects(mutate):
    state = P.default_state()
    mutate(state)
    with pytest.raises(P.SchemaIncompatible):
        P.validate_state(state)


@pytest.mark.parametrize(
    "event",
    [
        {"seq": 0, "task_id": "t", "op": "add", "value": 1},
        {"seq": 1, "task_id": "", "op": "add", "value": 1},
        {"seq": 1, "task_id": "t", "op": "mul", "value": 1},
        {"seq": 1, "task_id": "t", "op": "add", "value": "1"},
        {"seq": 1, "task_id": "t", "op": "add", "value": True},
        {"seq": 1, "task_id": "t", "op": "add"},
    ],
)
def test_parse_input_event_rejects(event):
    with pytest.raises(P.EventLogError):
        P.parse_input_event(event)


def test_apply_event_is_pure_and_bounded():
    event = {"seq": 1, "task_id": "t-0001", "op": "add", "value": 3}
    base = P.default_state()
    first = P.apply_event(base, event)
    second = P.apply_event(base, event)
    assert P.canonical_json_bytes(first) == P.canonical_json_bytes(second)
    assert base["counter"] == 0 and base["event_seq"] == 0
    assert first["counter"] == 1
    assert first["memory"]["running_sum"] == 3

    state = base
    for seq in range(1, 21):
        state = P.apply_event(
            state, {"seq": seq, "task_id": f"t-{seq:04d}", "op": "add", "value": seq}
        )
    assert len(state["memory"]["observations"]) == P.OBSERVATION_LIMIT
    assert state["memory"]["observations"][-1] == 20
    assert state["event_seq"] == 20
    assert state["counter"] == 20


def test_read_input_events_rejects_gap(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text(
        '{"op":"add","seq":1,"task_id":"t-1","value":1}\n'
        '{"op":"add","seq":3,"task_id":"t-3","value":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(P.EventLogError):
        P.read_input_events(path)


def test_read_input_events_rejects_duplicate_task_id(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text(
        '{"op":"add","seq":1,"task_id":"t-1","value":1}\n'
        '{"op":"add","seq":2,"task_id":"t-1","value":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(P.EventLogError):
        P.read_input_events(path)


def test_jsonl_reader_drops_torn_last_line(tmp_path):
    path = tmp_path / "output.jsonl"
    path.write_bytes(b'{"a":1}\n{"b":2}\n{"c":')
    assert P.read_jsonl_bytes(path) == [{"a": 1}, {"b": 2}]


# --------------------------------------------------------------------------
# checkpoint：往返、轮换、校验
# --------------------------------------------------------------------------


def _advance(state, events):
    for event in events:
        state = P.apply_event(state, event)
    return state


def _events(count, start=1):
    return [
        {"seq": seq, "task_id": f"t-{seq:04d}", "op": "add", "value": seq}
        for seq in range(start, count + 1)
    ]


def test_save_and_validate_roundtrip(tmp_path):
    root = tmp_path / "checkpoints"
    state = _advance(P.default_state(), _events(3))
    saved = C.save_checkpoint(root, state, generation=7)
    assert saved.name == "slot_000"
    loaded, meta = C.validate_slot(saved.path)
    assert P.canonical_json_bytes(loaded) == P.canonical_json_bytes(state)
    assert meta["generation"] == 7
    assert meta["event_seq"] == 3
    assert meta["committed"] is True
    assert meta["payload_sha256"] == P.sha256_hex(P.canonical_json_bytes(state))


def test_rotation_keeps_three_newest(tmp_path):
    root = tmp_path / "checkpoints"
    state = P.default_state()
    for index in range(1, 8):
        state = P.apply_event(state, _events(index)[-1])
        C.save_checkpoint(root, state, generation=index)
    valid, rejected = C.scan_valid_slots(root)
    assert not rejected
    assert len(valid) == C.SLOT_COUNT
    assert sorted(slot.generation for slot in valid) == [5, 6, 7]
    assert sorted(path.name for path in C.list_slot_dirs(root)) == list(C.SLOT_NAMES)
    assert not [p for p in root.iterdir() if p.name.endswith((".tmp", ".old"))]


def test_save_keeps_previous_slot_intact_until_commit(tmp_path, monkeypatch):
    """提交成功前旧 slot 不得动：临时目录里的写入失败必须回滚干净。"""
    root = tmp_path / "checkpoints"
    state = _advance(P.default_state(), _events(2))
    C.save_checkpoint(root, state, generation=1)
    before = (root / "slot_000" / "payload.json").read_bytes()

    real_validate = C.validate_slot

    def exploding_validate(path):
        raise P.CheckpointError("injected_verify_failure")

    monkeypatch.setattr(C, "validate_slot", exploding_validate)
    with pytest.raises(P.CheckpointError):
        C.save_checkpoint(root, _advance(state, _events(4, start=3)), generation=2)
    monkeypatch.setattr(C, "validate_slot", real_validate)

    assert (root / "slot_000" / "payload.json").read_bytes() == before
    assert not [p for p in root.iterdir() if p.name.endswith(".tmp")]


def test_generation_regression_rejected(tmp_path):
    root = tmp_path / "checkpoints"
    state = _advance(P.default_state(), _events(1))
    C.save_checkpoint(root, state, generation=3)
    with pytest.raises(P.CheckpointError):
        C.save_checkpoint(root, state, generation=3)


def test_choose_latest_valid_picks_highest_generation(tmp_path):
    root = tmp_path / "checkpoints"
    state = P.default_state()
    saved = {}
    for generation in (1, 2, 3):
        state = P.apply_event(state, _events(generation)[-1])
        saved[generation] = C.save_checkpoint(root, state, generation=generation)
    valid, _ = C.scan_valid_slots(root)
    chosen = C.choose_latest_valid(valid)
    assert chosen.generation == 3
    assert chosen.name == saved[3].name


# --------------------------------------------------------------------------
# F1–F8 单元级
# --------------------------------------------------------------------------


def _prepared_slots(tmp_path):
    root = tmp_path / "checkpoints"
    state = P.default_state()
    saved = {}
    for generation in (1, 2, 3):
        state = P.apply_event(state, _events(generation)[-1])
        saved[generation] = C.save_checkpoint(root, state, generation=generation)
    return root, saved


def _corrupt_payload_byte(path):
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))


def _resign(path, meta_path, mutate):
    state = json.loads(path.read_text("utf-8"))
    mutate(state)
    payload = P.canonical_json_bytes(state)
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["payload_bytes"] = len(payload)
    meta["payload_sha256"] = P.sha256_hex(payload)
    path.write_bytes(payload)
    meta_path.write_bytes(P.canonical_json_bytes(meta))


@pytest.mark.parametrize(
    ("fault", "expected_reason"),
    [
        ("payload_byte", "sha256_mismatch"),
        ("meta_hash", "sha256_mismatch"),
        ("truncate", "payload_bytes_mismatch"),
        ("delete_meta", "missing_meta"),
        ("delete_payload", "missing_payload"),
        ("identity", "identity_mismatch"),
        ("event_seq", "event_seq_mismatch"),
    ],
)
def test_faults_f1_to_f7_are_detected_and_older_slot_wins(tmp_path, fault, expected_reason):
    root, saved = _prepared_slots(tmp_path)
    target = saved[3]
    payload_path = target.path / C.PAYLOAD_NAME
    meta_path = target.path / C.META_NAME

    if fault == "payload_byte":
        _corrupt_payload_byte(payload_path)
    elif fault == "meta_hash":
        meta = json.loads(meta_path.read_text("utf-8"))
        sha = meta["payload_sha256"]
        meta["payload_sha256"] = ("e" if sha[0] != "e" else "f") + sha[1:]
        meta_path.write_bytes(P.canonical_json_bytes(meta))
    elif fault == "truncate":
        data = payload_path.read_bytes()
        payload_path.write_bytes(data[: len(data) // 2])
    elif fault == "delete_meta":
        meta_path.unlink()
    elif fault == "delete_payload":
        payload_path.unlink()
    elif fault == "identity":
        _resign(payload_path, meta_path, lambda state: state.update({"organism_id": "x"}))
    elif fault == "event_seq":
        _resign(
            payload_path,
            meta_path,
            lambda state: state.update({"event_seq": state["event_seq"] - 1}),
        )

    valid, rejected = C.scan_valid_slots(root)
    reasons = {item.name: item.code for item in rejected}
    assert reasons.get(target.name) == expected_reason
    assert [slot.generation for slot in valid] == [1, 2]
    assert C.choose_latest_valid(valid).generation == 2


def test_f8_delete_all_slots_leaves_no_valid_checkpoint(tmp_path):
    root, _saved = _prepared_slots(tmp_path)
    for path in C.list_slot_dirs(root):
        for child in path.iterdir():
            child.unlink()
        path.rmdir()
    valid, rejected = C.scan_valid_slots(root)
    assert valid == []
    assert rejected == []
    assert C.list_slot_dirs(root) == []


def test_tmp_and_old_directories_are_ignored_by_scan(tmp_path):
    root, saved = _prepared_slots(tmp_path)
    stray = root / ".slot_000.tmp"
    stray.mkdir()
    (stray / C.PAYLOAD_NAME).write_bytes(b"{}")
    stray_old = root / ".slot_001.old"
    stray_old.mkdir()
    valid, rejected = C.scan_valid_slots(root)
    assert len(valid) == 3
    assert rejected == []
    removed = C.rotate_slots(root)
    assert ".slot_000.tmp" in removed
    assert not stray.exists() and not stray_old.exists()


def test_append_runtime_event_writes_jsonl(tmp_path):
    path = tmp_path / "organism_events.jsonl"
    C.append_runtime_event(path, {"type": "START", "pid": 1})
    C.append_runtime_event(path, {"type": "ROLLBACK", "from_generation": 3, "to_generation": 2})
    records = P.read_jsonl_bytes(path)
    assert [record["type"] for record in records] == ["START", "ROLLBACK"]
    assert all("time_ns" in record for record in records)


def test_append_jsonl_repairs_torn_tail(tmp_path):
    """强杀可能留下半行；下一次追加必须先截断，否则日志永久不可读。"""
    path = tmp_path / "output.jsonl"
    P.append_jsonl(path, {"seq": 1, "task_id": "t", "counter": 1, "running_sum": 1})
    with open(path, "ab") as handle:
        handle.write(b'{"seq":2,"task_id":"t-0002","counte')
    P.append_jsonl(path, {"seq": 2, "task_id": "t-0002", "counter": 2, "running_sum": 3})
    records = P.read_output_records(path)
    assert [record["seq"] for record in records] == [1, 2]
    assert records[1]["counter"] == 2


def test_save_rejects_event_seq_regression(tmp_path):
    root = tmp_path / "checkpoints"
    state = _advance(P.default_state(), _events(3))
    C.save_checkpoint(root, state, generation=4)
    with pytest.raises(P.CheckpointError) as excinfo:
        C.save_checkpoint(root, state, generation=5)
    assert excinfo.value.code == "event_seq_regression"


def test_same_event_seq_at_higher_generation_is_rejected(tmp_path):
    """一致篡改：把旧状态整份贴上更大代数，event_seq 与旧 slot 相同。

    必须被"event_seq 严格递增"拒绝，否则坏 checkpoint 会静默冒充最新状态。
    """
    root, saved = _prepared_slots(tmp_path)
    newest = saved[3]
    older = saved[2]
    state = json.loads((older.path / C.PAYLOAD_NAME).read_text("utf-8"))
    payload = P.canonical_json_bytes(state)
    meta = json.loads((newest.path / C.META_NAME).read_text("utf-8"))
    meta["payload_bytes"] = len(payload)
    meta["payload_sha256"] = P.sha256_hex(payload)
    meta["event_seq"] = state["event_seq"]
    # 让 previous_sha256 指向更早的 slot，避免落到"自环"规则上，
    # 从而确保这里考的是 event_seq 严格递增这一条。
    meta["previous_sha256"] = saved[1].payload_sha256
    (newest.path / C.PAYLOAD_NAME).write_bytes(payload)
    (newest.path / C.META_NAME).write_bytes(P.canonical_json_bytes(meta))

    valid, rejected = C.scan_valid_slots(root)
    assert [slot.generation for slot in valid] == [1, 2]
    assert {item.code for item in rejected} == {"event_seq_not_increasing"}


def test_orphan_tmp_is_promoted_and_old_dropped(tmp_path):
    root, saved = _prepared_slots(tmp_path)
    target = saved[3]
    tmp_dir = root / f".{target.name}.tmp"
    tmp_dir.mkdir()
    (tmp_dir / C.PAYLOAD_NAME).write_bytes((target.path / C.PAYLOAD_NAME).read_bytes())
    (tmp_dir / C.META_NAME).write_bytes((target.path / C.META_NAME).read_bytes())
    for child in target.path.iterdir():
        child.unlink()
    target.path.rmdir()

    actions = C.recover_orphans(root)
    assert {"action": "promoted_tmp", "slot": target.name} in actions
    valid, rejected = C.scan_valid_slots(root)
    assert not rejected
    assert [slot.generation for slot in valid] == [1, 2, 3]


def test_orphan_old_is_restored_when_target_missing(tmp_path):
    """强杀落在两次 rename 之间时，旧内容在 `.old` 里；目标 slot 缺失时应还原。"""
    root, saved = _prepared_slots(tmp_path)
    target = saved[3]
    os.replace(target.path, root / f".{target.name}.old")

    actions = C.recover_orphans(root)
    assert {"action": "restored_old", "slot": target.name} in actions
    valid, rejected = C.scan_valid_slots(root)
    assert not rejected
    assert [slot.generation for slot in valid] == [1, 2, 3]
