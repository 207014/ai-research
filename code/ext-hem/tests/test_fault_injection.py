"""进程级损坏注入测试（方案书 §11 F1–F8）。

每种故障单独运行，不在同一实验里叠加多个故障。
测试器只改 checkpoint 文件；恢复与回滚必须由主体自己完成。
"""

from __future__ import annotations

import json

import pytest

from cno_runtime import checkpoint as C
from cno_runtime import protocol as P
from cno_runtime import runner as R

TOTAL = 30
PHASE = 12
FAULTS = list(R.load_manifest()["faults"])


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("baseline") / "baseline"
    R._init_run(run_dir, 0, TOTAL, TOTAL, None)
    assert R.start_and_wait(run_dir) == P.EXIT_OK
    receipt = R.write_receipt(run_dir, run_dir)
    assert receipt["status"] == "PASS", receipt
    return run_dir


def _run_fault(tmp_path, baseline, kind):
    run_dir = tmp_path / kind
    R._init_run(run_dir, 0, TOTAL, PHASE, {"kind": kind})
    assert R.start_and_wait(run_dir) == P.EXIT_OK

    phase1 = R._collect(run_dir)
    assert phase1["max_seq"] == PHASE
    R._record_stage(
        run_dir,
        "phase1",
        output_sha256=phase1["output_sha256"],
        state_sha256=phase1["state_sha256"],
        max_seq=phase1["max_seq"],
    )

    fault = R.corrupt(run_dir, kind)
    R._update_meta(run_dir, fault=fault)
    assert R.cmd_extend(type("Arg", (), {"run_dir": str(run_dir)})()) == 0

    code = R.start_and_wait(run_dir)
    receipt = R.write_receipt(run_dir, baseline)
    return run_dir, code, receipt


@pytest.mark.parametrize("kind", [fault for fault in FAULTS if fault != "delete_all"])
def test_fault_f1_to_f7_detected_rolled_back_and_completed(tmp_path, baseline, kind):
    run_dir, code, receipt = _run_fault(tmp_path, baseline, kind)

    detail = R._read_json(run_dir / "verify_detail.json")
    events = [row.get("type") for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")]

    assert "CHECKPOINT_REJECTED" in events, detail
    assert "ROLLBACK" in events, detail
    assert detail["rollback_count"] == 1, detail
    assert detail["rejected_checkpoint_count"] >= 1, detail
    assert code == P.EXIT_OK
    assert receipt["status"] == "PASS", receipt
    assert receipt["duplicate_output_count"] == 0
    assert receipt["missing_output_count"] == 0
    assert receipt["final_output_sha256"] == receipt["baseline_output_sha256"]
    assert receipt["final_state_sha256"] == receipt["baseline_state_sha256"]
    assert (run_dir / "output.jsonl").read_bytes() == (baseline / "output.jsonl").read_bytes()


def test_fault_reasons_are_specific(tmp_path, baseline):
    expected = {
        "payload": "sha256_mismatch",
        "meta_hash": "sha256_mismatch",
        "truncate": "payload_bytes_mismatch",
        "delete_meta": "missing_meta",
        "delete_payload": "missing_payload",
        "identity": "identity_mismatch",
        "event_seq": "event_seq_mismatch",
    }
    for kind, reason in expected.items():
        run_dir = tmp_path / f"reason_{kind}"
        R._init_run(run_dir, 0, TOTAL, PHASE, {"kind": kind})
        assert R.start_and_wait(run_dir) == P.EXIT_OK
        phase1 = R._collect(run_dir)
        R._record_stage(
            run_dir,
            "phase1",
            output_sha256=phase1["output_sha256"],
            state_sha256=phase1["state_sha256"],
            max_seq=phase1["max_seq"],
        )
        fault = R.corrupt(run_dir, kind)
        R._update_meta(run_dir, fault=fault)

        rejected = [
            row
            for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")
            if row.get("type") == "CHECKPOINT_REJECTED"
        ]
        assert not rejected  # 主体还没启动，拒绝必须由它自己在恢复时写出

        assert R.start_and_wait(run_dir) == P.EXIT_OK
        rejected = [
            row
            for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")
            if row.get("type") == "CHECKPOINT_REJECTED"
        ]
        assert rejected, f"{kind} produced no CHECKPOINT_REJECTED"
        assert rejected[-1]["reason"] == reason, (kind, rejected[-1])


def test_fault_f8_delete_all_fails_closed(tmp_path, baseline):
    run_dir, code, receipt = _run_fault(tmp_path, baseline, "delete_all")

    assert code == P.EXIT_NO_VALID_CHECKPOINT
    assert receipt["status"] == "PASS", receipt
    assert receipt["exit_code"] == P.EXIT_NO_VALID_CHECKPOINT

    detail = R._read_json(run_dir / "verify_detail.json")
    assert detail["checks"]["no_valid_checkpoint_logged"] is True
    assert detail["checks"]["no_fabricated_state"] is True
    assert detail["checks"]["no_new_output"] is True
    assert C.list_slot_dirs(run_dir / "checkpoints") == []

    events = [row.get("type") for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")]
    assert "NO_VALID_CHECKPOINT" in events
    assert "GENESIS" not in events[-1:]


def test_corruption_never_leaves_duplicate_output(tmp_path, baseline):
    for kind in FAULTS:
        run_dir = tmp_path / f"nodup_{kind}"
        R._init_run(run_dir, 0, TOTAL, PHASE, {"kind": kind})
        assert R.start_and_wait(run_dir) == P.EXIT_OK
        phase1 = R._collect(run_dir)
        R._record_stage(
            run_dir,
            "phase1",
            output_sha256=phase1["output_sha256"],
            state_sha256=phase1["state_sha256"],
            max_seq=phase1["max_seq"],
        )
        R._update_meta(run_dir, fault=R.corrupt(run_dir, kind))
        R.cmd_extend(type("Arg", (), {"run_dir": str(run_dir)})())
        R.start_and_wait(run_dir)
        counts = P.output_seq_multiset(run_dir / "output.jsonl")
        assert all(count == 1 for count in counts.values()), (kind, counts)


def test_raised_event_seq_is_refused(tmp_path):
    """把状态序号抬高到"输出前沿之外"：字节级校验全通过，但 §8 顺序保证不容许。

    这种篡改无法靠 slot 校验发现（payload 与 meta 一致、序号也在递增），只能由
    "每个已应用事件都必须已有 output"这条不变量发现，主体必须拒绝继续。
    """
    run_dir = tmp_path / "raised_event_seq"
    R._init_run(run_dir, 0, TOTAL, PHASE, {"kind": "event_seq"})
    assert R.start_and_wait(run_dir) == P.EXIT_OK

    valid, _rejected = C.scan_valid_slots(run_dir / "checkpoints")
    latest = C.choose_latest_valid(valid)
    state = json.loads((latest.path / C.PAYLOAD_NAME).read_text("utf-8"))
    state["event_seq"] += 1
    payload = P.canonical_json_bytes(state)
    meta = json.loads((latest.path / C.META_NAME).read_text("utf-8"))
    meta["payload_bytes"] = len(payload)
    meta["payload_sha256"] = P.sha256_hex(payload)
    meta["event_seq"] = state["event_seq"]
    (latest.path / C.PAYLOAD_NAME).write_bytes(payload)
    (latest.path / C.META_NAME).write_bytes(P.canonical_json_bytes(meta))

    assert C.scan_valid_slots(run_dir / "checkpoints")[1] == []

    code = R.start_and_wait(run_dir)
    assert code == P.EXIT_INCONCLUSIVE
    counts = P.output_seq_multiset(run_dir / "output.jsonl")
    assert max(counts, default=0) == PHASE  # 没有伪造出第 13 条输出


def test_consistent_tamper_of_latest_slot_is_detected(tmp_path, baseline):
    """对抗用例：把上一个 slot 的旧状态整份搬进最新 slot，并把 meta 代数、
    event_seq、payload hash 全部改到"内部一致"。

    这类篡改不违反任何字节级校验，只能靠"event_seq 必须严格递增"识别；
    若识别不出来，主体会把旧状态当成最新状态静默使用。
    """
    run_dir = tmp_path / "consistent_tamper"
    R._init_run(run_dir, 0, TOTAL, PHASE, {"kind": "identity"})
    assert R.start_and_wait(run_dir) == P.EXIT_OK
    phase1 = R._collect(run_dir)
    R._record_stage(
        run_dir,
        "phase1",
        output_sha256=phase1["output_sha256"],
        state_sha256=phase1["state_sha256"],
        max_seq=phase1["max_seq"],
    )

    valid, _rejected = C.scan_valid_slots(run_dir / "checkpoints")
    latest = C.choose_latest_valid(valid)
    older = max(
        (slot for slot in valid if slot.generation < latest.generation),
        key=lambda slot: slot.generation,
    )
    state = json.loads((older.path / C.PAYLOAD_NAME).read_text("utf-8"))
    payload = P.canonical_json_bytes(state)
    meta = json.loads((latest.path / C.META_NAME).read_text("utf-8"))
    meta["payload_bytes"] = len(payload)
    meta["payload_sha256"] = P.sha256_hex(payload)
    meta["event_seq"] = state["event_seq"]
    # 避免撞上 previous_sha256 自环规则：指向更早一代的 payload sha，
    # 这样唯一能识别它的是"event_seq 必须严格递增"。
    earlier = [slot for slot in valid if slot.generation < older.generation]
    meta["previous_sha256"] = (
        max(earlier, key=lambda slot: slot.generation).payload_sha256 if earlier else ""
    )
    (latest.path / C.PAYLOAD_NAME).write_bytes(payload)
    (latest.path / C.META_NAME).write_bytes(P.canonical_json_bytes(meta))

    _update = R._update_meta(run_dir, fault={"kind": "event_seq"})
    assert _update["fault"]["kind"] == "event_seq"
    R.cmd_extend(type("Arg", (), {"run_dir": str(run_dir)})())
    assert R.start_and_wait(run_dir) == P.EXIT_OK

    receipt = R.write_receipt(run_dir, baseline)
    events = [row.get("type") for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")]
    reasons = [
        row.get("reason")
        for row in P.read_jsonl_bytes(run_dir / "organism_events.jsonl")
        if row.get("type") == "CHECKPOINT_REJECTED"
    ]
    assert "CHECKPOINT_REJECTED" in events, events
    assert "ROLLBACK" in events, events
    assert "event_seq_not_increasing" in reasons, reasons
    assert receipt["status"] == "PASS", receipt
