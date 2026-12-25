"""进程级恢复测试（方案书 §10 强制重启、§8 输出 exactly-once）。

主体以独立子进程运行，测试器只做：造输入、启停进程、比较结果。
"""

from __future__ import annotations

import json

import pytest

from cno_runtime import checkpoint as C
from cno_runtime import protocol as P
from cno_runtime import runner as R

TOTAL = 30


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("baseline") / "baseline"
    R._init_run(run_dir, 0, TOTAL, TOTAL, None)
    assert R.start_and_wait(run_dir) == P.EXIT_OK
    receipt = R.write_receipt(run_dir, run_dir)
    assert receipt["status"] == "PASS", receipt
    return run_dir


def test_continuous_run_is_deterministic(tmp_path, baseline):
    run_dir = tmp_path / "second_continuous"
    R._init_run(run_dir, 0, TOTAL, TOTAL, None)
    assert R.start_and_wait(run_dir) == P.EXIT_OK
    assert (run_dir / "output.jsonl").read_bytes() == (baseline / "output.jsonl").read_bytes()
    assert (run_dir / "final_state.json").read_bytes() == (
        baseline / "final_state.json"
    ).read_bytes()


@pytest.mark.parametrize("after_seq", [1, 11, 29])
def test_kill_then_resume_matches_baseline(tmp_path, baseline, after_seq):
    run_dir = tmp_path / f"kill_{after_seq:02d}"
    R._init_run(run_dir, 0, TOTAL, TOTAL, {"kind": "kill", "after_seq": after_seq})
    fault = R.kill_after_seq(run_dir, after_seq)
    R._update_meta(run_dir, fault=fault)
    assert fault["observed"], fault

    code = R.start_and_wait(run_dir)
    assert code == P.EXIT_OK

    receipt = R.write_receipt(run_dir, baseline)
    assert receipt["status"] == "PASS", receipt
    assert receipt["duplicate_output_count"] == 0
    assert receipt["missing_output_count"] == 0
    assert (run_dir / "output.jsonl").read_bytes() == (baseline / "output.jsonl").read_bytes()
    assert (run_dir / "final_state.json").read_bytes() == (
        baseline / "final_state.json"
    ).read_bytes()

    # 强杀预注册在 after_output 窗口：output 已 fsync、状态未提交，重启必须走静默重放。
    event_types = [row.get("type") for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")]
    assert "REPLAY" in event_types, event_types

    state = C.validate_slot(C.choose_latest_valid(C.scan_valid_slots(run_dir / "checkpoints")[0]).path)[0]
    assert state["event_seq"] == TOTAL
    assert state["organism_id"] == P.DEFAULT_ORGANISM_ID


def test_restart_without_new_events_is_idempotent(tmp_path):
    run_dir = tmp_path / "idempotent"
    R._init_run(run_dir, 0, 6, 6, None)
    assert R.start_and_wait(run_dir) == P.EXIT_OK
    first_output = (run_dir / "output.jsonl").read_bytes()
    first_state = (run_dir / "final_state.json").read_bytes()

    assert R.start_and_wait(run_dir) == P.EXIT_OK
    assert (run_dir / "output.jsonl").read_bytes() == first_output
    assert (run_dir / "final_state.json").read_bytes() == first_state


def test_synthetic_crash_window_replays_without_duplicate_output(tmp_path):
    """人为构造"output 已落盘、checkpoint 落后"的强杀窗口，验证 §8 第 2 步。

    这是白盒单测（不是 B0d 判定）：只检查主体是否会重复输出或漏推进状态。
    """
    run_dir = tmp_path / "crash_window"
    run_dir.mkdir()
    events = R.make_events(0, 5)
    P.write_bytes_fsync(
        run_dir / "input.jsonl", b"".join(P.canonical_json_bytes(e) + b"\n" for e in events)
    )

    # 状态只推进到 seq=2，但 output 已经有 seq=1..3（模拟 checkpoint 落在输出之后）。
    state = P.default_state()
    for event in events[:2]:
        state = P.apply_event(state, event)
    saved = C.save_checkpoint(run_dir / "checkpoints", state, generation=1)

    records = []
    replay_state = P.default_state()
    for event in events[:3]:
        replay_state = P.apply_event(replay_state, event)
        records.append(P.output_record_for(replay_state, event))
    P.write_bytes_fsync(
        run_dir / "output.jsonl", b"".join(P.canonical_json_bytes(r) + b"\n" for r in records)
    )
    P.write_bytes_fsync(
        run_dir / "run_meta.json",
        P.canonical_json_bytes(
            {
                "run_id": "synthetic/crash_window",
                "seed": 0,
                "events_total": 5,
                "phase_events": 5,
                "fault": None,
                "exit_codes": [],
            }
        )
        + b"\n",
    )

    assert R.start_and_wait(run_dir) == P.EXIT_OK

    counts = P.output_seq_multiset(run_dir / "output.jsonl")
    assert counts == {1: 1, 2: 1, 3: 1, 4: 1, 5: 1}

    expected_state = P.default_state()
    for event in events:
        expected_state = P.apply_event(expected_state, event)
    assert (run_dir / "final_state.json").read_bytes() == P.canonical_json_bytes(expected_state)

    event_types = [record["type"] for record in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")]
    assert "REPLAY" in event_types
    assert saved.name == "slot_000"


def test_no_valid_checkpoint_fails_closed_after_history(tmp_path):
    """有过历史但所有 slot 消失时，必须退出 41，且不写伪造状态。"""
    run_dir = tmp_path / "fail_closed"
    R._init_run(run_dir, 0, 6, 6, None)
    assert R.start_and_wait(run_dir) == P.EXIT_OK
    state_bytes = (run_dir / "final_state.json").read_bytes()
    output_bytes = (run_dir / "output.jsonl").read_bytes()

    for path in C.list_slot_dirs(run_dir / "checkpoints"):
        for child in path.iterdir():
            child.unlink()
        path.rmdir()

    code = R.start_and_wait(run_dir)
    assert code == P.EXIT_NO_VALID_CHECKPOINT
    assert (run_dir / "final_state.json").read_bytes() == state_bytes
    assert (run_dir / "output.jsonl").read_bytes() == output_bytes
    event_types = [record["type"] for record in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")]
    assert "NO_VALID_CHECKPOINT" in event_types


def test_corrupt_input_log_exits_with_43(tmp_path):
    run_dir = tmp_path / "bad_input"
    R._init_run(run_dir, 0, 6, 6, None)
    with open(run_dir / "input.jsonl", "ab") as handle:
        handle.write(b'{"op":"add","seq":9,"task_id":"t-9","value":1}\n')
    code = R.start_and_wait(run_dir)
    assert code == P.EXIT_EVENT_LOG_CORRUPT


def test_genesis_requires_host_authorization(tmp_path):
    """没有宿主授权的新目录不得凭空诞生主体状态（防"删除证据后重建"）。"""
    run_dir = tmp_path / "no_intent"
    R._init_run(run_dir, 0, 6, 6, None)
    (run_dir / "genesis_intent.json").unlink()

    code = R.start_and_wait(run_dir)
    assert code == P.EXIT_NO_VALID_CHECKPOINT
    assert not (run_dir / "checkpoints").exists() or C.list_slot_dirs(
        run_dir / "checkpoints"
    ) == []
    assert not (run_dir / "final_state.json").exists()
    event_types = [row.get("type") for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")]
    assert "NO_VALID_CHECKPOINT" in event_types
    assert "GENESIS" not in event_types


def test_deleting_all_subject_evidence_still_fails_closed(tmp_path):
    """连主体自己的证据文件一起删掉，也不能被当成"全新主体"复活。"""
    run_dir = tmp_path / "wipe_evidence"
    R._init_run(run_dir, 0, 6, 6, None)
    assert R.start_and_wait(run_dir) == P.EXIT_OK
    for path in C.list_slot_dirs(run_dir / "checkpoints"):
        for child in path.iterdir():
            child.unlink()
        path.rmdir()
    for name in ("organism_events.jsonl", "output.jsonl", "final_state.json", "genesis_intent.json"):
        (run_dir / name).unlink(missing_ok=True)

    code = R.start_and_wait(run_dir)
    assert code == P.EXIT_NO_VALID_CHECKPOINT
    assert not (run_dir / "output.jsonl").exists()


def test_schema_incompatible_checkpoints_exit_with_42(tmp_path):
    run_dir = tmp_path / "schema_next_version"
    R._init_run(run_dir, 0, 6, 6, None)
    assert R.start_and_wait(run_dir) == P.EXIT_OK

    for slot in C.list_slot_dirs(run_dir / "checkpoints"):
        meta_path = slot / "meta.json"
        meta = json.loads(meta_path.read_text("utf-8"))
        meta["schema"] = 2
        meta_path.write_bytes(P.canonical_json_bytes(meta))

    code = R.start_and_wait(run_dir)
    assert code == P.EXIT_SCHEMA_INCOMPATIBLE
    reasons = [
        row.get("reason")
        for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")
        if row.get("type") == "CHECKPOINT_REJECTED"
    ]
    assert reasons and set(reasons) == {"meta_schema_mismatch"}
