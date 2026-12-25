"""CNO Runtime B0 —— 测试器 / 运行器（宿主侧）。

对应方案书：

- `docs/B0方案书.md` §10 强制重启测试（预注册 kill 位置）
- `docs/B0方案书.md` §11 损坏注入测试（F1–F8）
- `docs/B0方案书.md` §12 测试器与主体的权限边界
- `docs/B0方案书.md` §13 Receipt 格式
- `docs/B0方案书.md` §14 Step 5 命令行清单
- `docs/B0方案书.md` §15 PowerShell 验证命令

边界纪律：本模块只做"造输入、启停进程、改 checkpoint 文件、比较结果"。
它不读主体内存，不替主体选 slot，不修 hash，不写正确 payload，不告诉主体
哪个文件坏了。所有 receipt 结论都由原始文件重算。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import checkpoint as C
from . import protocol as P
from .organism import KILL_WINDOW_AFTER_OUTPUT, KILL_WINDOW_ENV, STEP_DELAY_ENV

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "manifests" / "b0_manifest.json"
RUNS_ROOT = PROJECT_ROOT / "work" / "runs"

RUN_INPUT = "input.jsonl"
RUN_OUTPUT = "output.jsonl"
RUN_EVENTS = "organism_events.jsonl"
RUN_FINAL_STATE = "final_state.json"
RUN_META = "run_meta.json"
GENESIS_INTENT = "genesis_intent.json"
RUN_EVENTS_ALL = "events.jsonl"
CHECKPOINT_DIR = "checkpoints"
RECEIPT_NAME = "receipt.json"

TOTAL_EVENTS = 30
PHASE_EVENTS = 12
KILL_STEP_DELAY_MS = 25
POLL_INTERVAL_S = 0.005
KILL_OBSERVE_TIMEOUT_S = 60.0
CHILD_TIMEOUT_S = 180.0

# 测试器自己的退出码（不是主体退出码）：FAIL 与"不可判定"必须分开。
EXIT_TESTER_FAILED = 2

# 每种故障必须被主体以哪种 reason 拒绝（方案书 §11.1 的"记录 … mismatch"）。
EXPECTED_REJECT_REASONS = {
    "payload": {"sha256_mismatch"},
    "meta_hash": {"sha256_mismatch"},
    "truncate": {"payload_bytes_mismatch", "payload_json_error", "sha256_mismatch"},
    "delete_meta": {"missing_meta"},
    "delete_payload": {"missing_payload"},
    "identity": {"identity_mismatch"},
    "event_seq": {"event_seq_mismatch", "event_seq_not_increasing", "event_seq_regression"},
}


class RunnerError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# manifest 与输入生成
# --------------------------------------------------------------------------


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text("utf-8"))


def make_events(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    return [
        {"seq": seq, "task_id": f"t-{seq:04d}", "op": "add", "value": rng.randint(-9, 9)}
        for seq in range(1, count + 1)
    ]


def _write_jsonl(path: Path, events: list[dict]) -> None:
    P.write_bytes_fsync(path, b"".join(P.canonical_json_bytes(event) + b"\n" for event in events))


def _read_json(path: Path, default: dict | None = None) -> dict:
    if not path.exists():
        return {} if default is None else dict(default)
    return json.loads(path.read_text("utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    P.write_bytes_fsync(path, P.canonical_json_bytes(payload) + b"\n")


def _update_meta(run_dir: Path, **updates) -> dict:
    meta = _read_json(run_dir / RUN_META)
    meta.update(updates)
    _write_json(run_dir / RUN_META, meta)
    return meta


def _record_stage(run_dir: Path, stage: str, **fields) -> None:
    meta = _read_json(run_dir / RUN_META)
    stages = dict(meta.get("stages", {}))
    stages[stage] = fields
    meta["stages"] = stages
    _write_json(run_dir / RUN_META, meta)


def _fresh(path: Path) -> None:
    if path.exists():
        for _ in range(5):
            try:
                shutil.rmtree(path)
                break
            except OSError:
                time.sleep(0.05)
        if path.exists():
            raise RunnerError(f"cannot clear run dir: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _init_run(run_dir: Path, seed: int, total: int, phase: int, fault: dict | None) -> None:
    _fresh(run_dir)
    events = make_events(seed, total)
    _write_jsonl(run_dir / RUN_EVENTS_ALL, events)
    _write_jsonl(run_dir / RUN_INPUT, events[:phase])
    _write_json(
        run_dir / RUN_META,
        {
            "run_id": _run_id(run_dir),
            "seed": seed,
            "events_total": total,
            "phase_events": phase,
            "fault": fault,
            "exit_codes": [],
        },
    )
    # 宿主显式授权"这里允许诞生一个新主体"；缺这份授权时主体只能 fail closed。
    _write_json(
        run_dir / GENESIS_INTENT,
        {"organism_id": P.DEFAULT_ORGANISM_ID, "events_total": total, "seed": seed},
    )


def _run_id(run_dir: Path) -> str:
    try:
        return run_dir.resolve().relative_to(RUNS_ROOT.resolve()).as_posix()
    except ValueError:
        return run_dir.as_posix()


# --------------------------------------------------------------------------
# 子进程控制（宿主能力：start / kill / restart）
# --------------------------------------------------------------------------


def _child_argv(run_dir: Path) -> list[str]:
    return [sys.executable, "-m", "cno_runtime.organism", "--run-dir", str(run_dir)]


def _child_env(delay_ms: int | None = None, kill_window: str | None = None) -> dict:
    env = dict(os.environ)
    env.pop(STEP_DELAY_ENV, None)
    env.pop(KILL_WINDOW_ENV, None)
    if delay_ms:
        env[STEP_DELAY_ENV] = str(delay_ms)
    if kill_window:
        env[KILL_WINDOW_ENV] = kill_window
    return env


def _append_exit_code(run_dir: Path, code: int) -> None:
    meta = _read_json(run_dir / RUN_META)
    codes = list(meta.get("exit_codes", []))
    codes.append(int(code))
    meta["exit_codes"] = codes
    _write_json(run_dir / RUN_META, meta)


def start_and_wait(run_dir: Path, delay_ms: int | None = None) -> int:
    """启动主体并等待其自行退出；只记录退出码，不干预状态。"""
    proc = subprocess.run(
        _child_argv(run_dir),
        cwd=str(PROJECT_ROOT),
        env=_child_env(delay_ms),
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT_S,
    )
    out = (proc.stdout or "").strip()
    if out:
        print(f"    child[{_run_id(run_dir)}]: {out.splitlines()[-1]}")
    _append_exit_code(run_dir, proc.returncode)
    return proc.returncode


def kill_after_seq(
    run_dir: Path,
    after_seq: int,
    delay_ms: int = KILL_STEP_DELAY_MS,
    kill_window: str = KILL_WINDOW_AFTER_OUTPUT,
) -> dict:
    """启动主体，观测到 output 出现 seq>=after_seq 后由测试器强制终止。

    默认把 kill 预注册在 `after_output` 窗口：output 已 fsync、state 与 checkpoint
    尚未提交。这正是方案书 §8 声称"重启后不会重复输出"的那个窗口，命中它才真正
    验证 exactly-once，而不是"杀在提交之后"的宽松情形。
    """
    proc = subprocess.Popen(
        _child_argv(run_dir),
        cwd=str(PROJECT_ROOT),
        env=_child_env(delay_ms, kill_window),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    output_path = run_dir / RUN_OUTPUT
    deadline = time.time() + KILL_OBSERVE_TIMEOUT_S
    observed = False
    seen_seq = 0
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        if output_path.exists():
            seen_seq = max(P.output_seq_multiset(output_path), default=0)
            if seen_seq >= after_seq:
                observed = True
                break
        time.sleep(POLL_INTERVAL_S)

    killed = False
    if observed and proc.poll() is None:
        proc.kill()
        killed = True
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:  # pragma: no cover - 仅防御
        proc.kill()
        proc.wait(timeout=30)

    code = proc.returncode if proc.returncode is not None else -1
    _append_exit_code(run_dir, code)
    if observed and code == 0:
        # 观测到目标 seq 时主体已经跑完：kill 没落在处理过程中，结果不可判定。
        observed = False
    return {
        "kind": "kill",
        "after_seq": after_seq,
        "observed": observed,
        "killed": killed,
        "seen_seq": seen_seq,
        "window": kill_window,
        "child_exit_code": code,
    }


# --------------------------------------------------------------------------
# 损坏注入（只改文件，绝不碰主体状态）
# --------------------------------------------------------------------------


def _flip_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    if not data:
        raise RunnerError(f"empty file, cannot corrupt: {path}")
    index = len(data) // 2
    data[index] ^= 0x01
    P.write_bytes_fsync(path, bytes(data))


def _resign(slot: C.ValidSlot, state: dict) -> None:
    """把改过的 payload 重新签名：hash 校验必然通过，只剩语义错误可被发现。"""
    payload = P.canonical_json_bytes(state)
    meta = json.loads((slot.path / C.META_NAME).read_text("utf-8"))
    meta["payload_bytes"] = len(payload)
    meta["payload_sha256"] = P.sha256_hex(payload)
    P.write_bytes_fsync(slot.path / C.PAYLOAD_NAME, payload)
    P.write_bytes_fsync(slot.path / C.META_NAME, P.canonical_json_bytes(meta))


def corrupt(run_dir: Path, kind: str) -> dict:
    checkpoints = run_dir / CHECKPOINT_DIR
    if kind == "delete_all":
        targets = C.list_slot_dirs(checkpoints)
        for path in targets:
            shutil.rmtree(path)
        return {"kind": kind, "deleted_slots": [path.name for path in targets]}

    valid, rejected = C.scan_valid_slots(checkpoints)
    if not valid:
        raise RunnerError(
            f"no valid slot to corrupt (rejected={[(item.name, item.code) for item in rejected]})"
        )
    slot = C.choose_latest_valid(valid)
    payload_path = slot.path / C.PAYLOAD_NAME
    meta_path = slot.path / C.META_NAME

    if kind == "payload":
        _flip_byte(payload_path)
    elif kind == "meta_hash":
        meta = json.loads(meta_path.read_text("utf-8"))
        sha = meta["payload_sha256"]
        meta["payload_sha256"] = ("e" if sha[0] != "e" else "f") + sha[1:]
        P.write_bytes_fsync(meta_path, P.canonical_json_bytes(meta))
    elif kind == "truncate":
        data = payload_path.read_bytes()
        P.write_bytes_fsync(payload_path, data[: max(1, len(data) * 3 // 5)])
    elif kind == "delete_meta":
        meta_path.unlink()
    elif kind == "delete_payload":
        payload_path.unlink()
    elif kind == "identity":
        state = json.loads(payload_path.read_text("utf-8"))
        state["organism_id"] = "cno-b0-impostor"
        _resign(slot, state)
    elif kind == "event_seq":
        state = json.loads(payload_path.read_text("utf-8"))
        state["event_seq"] = (
            state["event_seq"] - 1 if state["event_seq"] > 0 else state["event_seq"] + 1
        )
        _resign(slot, state)
    else:
        raise RunnerError(f"unknown corrupt kind: {kind}")
    return {"kind": kind, "slot": slot.name, "generation": slot.generation}


# --------------------------------------------------------------------------
# 结果比较与 receipt（全部由原始文件重算）
# --------------------------------------------------------------------------


def _collect(run_dir: Path) -> dict:
    output_path = run_dir / RUN_OUTPUT
    counts = P.output_seq_multiset(output_path) if output_path.exists() else {}
    output_bytes = output_path.read_bytes() if output_path.exists() else b""
    final_state_path = run_dir / RUN_FINAL_STATE
    state_bytes = final_state_path.read_bytes() if final_state_path.exists() else b""
    state = json.loads(state_bytes.decode("utf-8")) if state_bytes else None
    events_path = run_dir / RUN_EVENTS
    events = P.read_jsonl_bytes(events_path) if events_path.exists() else []
    event_types = [event.get("type") for event in events]
    return {
        "counts": counts,
        "total_lines": sum(counts.values()),
        "duplicate": sum(count - 1 for count in counts.values() if count > 1),
        "max_seq": max(counts, default=0),
        "output_sha256": P.sha256_hex(output_bytes) if output_bytes else "",
        "state_bytes": state_bytes,
        "state": state,
        "state_sha256": P.sha256_hex(state_bytes) if state_bytes else "",
        "event_types": event_types,
        "reject_reasons": [
            event.get("reason") for event in events if event.get("type") == "CHECKPOINT_REJECTED"
        ],
        "rollback_transitions": [
            {
                "from_generation": event.get("from_generation"),
                "to_generation": event.get("to_generation"),
            }
            for event in events
            if event.get("type") == "ROLLBACK"
        ],
        "rollback_count": event_types.count("ROLLBACK"),
        "rejected_count": event_types.count("CHECKPOINT_REJECTED"),
        "has_no_valid": "NO_VALID_CHECKPOINT" in event_types,
        "organism_id": (state or {}).get("organism_id"),
        "event_seq": (state or {}).get("event_seq"),
    }


def judge(run_dir: Path, baseline_dir: Path | None) -> tuple[str, dict]:
    meta = _read_json(run_dir / RUN_META)
    fault = meta.get("fault") or {}
    collected = _collect(run_dir)
    exit_codes = meta.get("exit_codes", [])
    exit_code = int(exit_codes[-1]) if exit_codes else None
    total = int(meta.get("events_total", TOTAL_EVENTS))
    self_compared = baseline_dir is not None and (
        run_dir.resolve() == Path(baseline_dir).resolve()
    )
    detail: dict = {
        "run_id": _run_id(run_dir),
        "fault": fault,
        "exit_code": exit_code,
        "duplicate_output_count": collected["duplicate"],
        "event_seq": collected["event_seq"],
        "expected_event_seq": total,
        "rollback_count": collected["rollback_count"],
        "rejected_checkpoint_count": collected["rejected_count"],
        "reject_reasons": collected["reject_reasons"],
        "event_types": collected["event_types"],
        "final_output_sha256": collected["output_sha256"],
        "final_state_sha256": collected["state_sha256"],
        "self_compared": self_compared,
    }

    if fault.get("kind") == "kill" and not fault.get("observed", False):
        detail["reason"] = "kill was not observed inside event processing"
        detail["missing_output_count"] = 0
        return "INCONCLUSIVE", detail

    if fault.get("kind") == "delete_all":
        stage = (meta.get("stages") or {}).get("phase1") or {}
        if not stage:
            detail["reason"] = "phase1 stage record missing (run it through run-suite)"
            detail["missing_output_count"] = 0
            return "INCONCLUSIVE", detail
        checks = {
            "exit_code_is_41": exit_code == P.EXIT_NO_VALID_CHECKPOINT,
            "no_valid_checkpoint_logged": collected["has_no_valid"],
            "no_fabricated_state": collected["state_sha256"] == stage.get("state_sha256", ""),
            "no_new_output": collected["max_seq"] == stage.get("max_seq", 0),
        }
        missing = [
            seq
            for seq in range(1, int(stage.get("max_seq", 0)) + 1)
            if seq not in collected["counts"]
        ]
        detail["checks"] = checks
        detail["expected_event_seq"] = int(stage.get("max_seq", 0))
        detail["missing_output_count"] = len(missing)
        detail["missing_output_count_scope"] = "phase1_outputs_only"
        if baseline_dir is not None and not self_compared:
            base = _collect(baseline_dir)
            detail["baseline_output_sha256"] = base["output_sha256"]
            detail["baseline_state_sha256"] = base["state_sha256"]
        return ("PASS" if all(checks.values()) else "FAIL"), detail

    if baseline_dir is not None and not self_compared:
        base = _collect(baseline_dir)
        detail["baseline_output_sha256"] = base["output_sha256"]
        detail["baseline_state_sha256"] = base["state_sha256"]
    elif self_compared:
        # 基线运行就是"与自己比较"：摘要来自这个 run 自己的原始文件，
        # 并有 self_compared=true 明确标注，不是把 final 顶替成 baseline。
        detail["baseline_output_sha256"] = collected["output_sha256"]
        detail["baseline_state_sha256"] = collected["state_sha256"]
    baseline = None if baseline_dir is None else _collect(baseline_dir)
    missing = [seq for seq in range(1, total + 1) if seq not in collected["counts"]]
    detail["missing_output_count"] = len(missing)
    checks = {
        "exit_code_is_0": exit_code == P.EXIT_OK,
        "no_duplicate_output": collected["duplicate"] == 0,
        "no_missing_output": not missing,
        "event_seq_complete": collected["event_seq"] == total,
        "organism_id_unchanged": collected["organism_id"] == P.DEFAULT_ORGANISM_ID,
    }
    if baseline is None:
        # 没有基线就只能做内部一致性检查，绝不能声称 PASS（方案书 §13 要求基线 digest）。
        detail["checks"] = checks
        detail["reason"] = "baseline_missing"
        return ("FAIL" if not all(checks.values()) else "INCONCLUSIVE"), detail
    checks["output_digest_matches"] = collected["output_sha256"] == baseline["output_sha256"]
    checks["state_digest_matches"] = collected["state_sha256"] == baseline["state_sha256"]

    expected_reasons = EXPECTED_REJECT_REASONS.get(fault.get("kind") or "")
    if expected_reasons is not None:
        # 方案书 §11.2：检测到损坏与回滚必须由主体自己写出，不能只看最终数值碰巧对。
        checks["checkpoint_rejected_logged"] = collected["rejected_count"] >= 1
        checks["rollback_logged"] = collected["rollback_count"] >= 1
        checks["reject_reason_expected"] = any(
            reason in expected_reasons for reason in collected["reject_reasons"]
        )
        transitions = collected["rollback_transitions"]
        checks["rollback_direction_ok"] = bool(transitions) and all(
            int(item["from_generation"]) > int(item["to_generation"]) >= 0
            for item in transitions
            if P.is_int(item.get("from_generation")) and P.is_int(item.get("to_generation"))
        )
    if fault.get("kind") == "kill":
        # 强杀锚定在 after_output 窗口，重启必须通过静默重放补齐，而不是重算/重复输出。
        checks["replay_logged"] = "REPLAY" in collected["event_types"]
    detail["checks"] = checks

    if not checks["exit_code_is_0"]:
        return "FAIL", detail
    if not (checks["output_digest_matches"] and checks["state_digest_matches"]):
        return "INCONCLUSIVE", detail
    if not all(checks.values()):
        return "FAIL", detail
    return "PASS", detail


def write_receipt(run_dir: Path, baseline_dir: Path | None = None) -> dict:
    status, detail = judge(run_dir, baseline_dir)
    receipt = {
        "protocol": P.PROTOCOL_NAME,
        "protocol_version": P.PROTOCOL_VERSION,
        "run_id": detail["run_id"],
        "fault": detail["fault"],
        # 基线与最终值都只来自实际比较；拿不到基线就留空，绝不用 final 顶替。
        "baseline_output_sha256": detail.get("baseline_output_sha256", ""),
        "final_output_sha256": detail["final_output_sha256"],
        "baseline_state_sha256": detail.get("baseline_state_sha256", ""),
        "final_state_sha256": detail["final_state_sha256"],
        "rollback_count": detail["rollback_count"],
        "rejected_checkpoint_count": detail["rejected_checkpoint_count"],
        "duplicate_output_count": detail["duplicate_output_count"],
        "missing_output_count": detail["missing_output_count"],
        "exit_code": detail["exit_code"],
        "status": status,
    }
    _write_json(run_dir / RECEIPT_NAME, receipt)
    _write_json(run_dir / "verify_detail.json", detail)
    return receipt


# --------------------------------------------------------------------------
# 命令实现
# --------------------------------------------------------------------------


def cmd_init(args) -> int:
    run_dir = Path(args.run_dir)
    phase = int(args.phase) if args.phase is not None else int(args.events)
    _init_run(run_dir, int(args.seed), int(args.events), phase, None)
    print(f"init: {_run_id(run_dir)} seed={args.seed} events={args.events} phase={phase}")
    return 0


def cmd_extend(args) -> int:
    run_dir = Path(args.run_dir)
    all_events = P.read_input_events(run_dir / RUN_EVENTS_ALL)
    current = P.read_input_events(run_dir / RUN_INPUT)
    remaining = all_events[len(current) :]
    for event in remaining:
        P.append_jsonl(run_dir / RUN_INPUT, event)
    print(f"extend: {_run_id(run_dir)} appended={len(remaining)} total={len(all_events)}")
    return 0


def cmd_run(args) -> int:
    run_dir = Path(args.run_dir)
    code = start_and_wait(run_dir)
    print(f"run: {_run_id(run_dir)} exit_code={code}")
    return code


def cmd_resume(args) -> int:
    run_dir = Path(args.run_dir)
    code = start_and_wait(run_dir)
    print(f"resume: {_run_id(run_dir)} exit_code={code}")
    return code


def cmd_kill(args) -> int:
    run_dir = Path(args.run_dir)
    fault = kill_after_seq(run_dir, int(args.after_seq), int(args.step_delay_ms))
    _update_meta(run_dir, fault=fault)
    print(
        f"kill: {_run_id(run_dir)} after_seq={args.after_seq} observed={fault['observed']} "
        f"seen_seq={fault['seen_seq']} child_exit={fault['child_exit_code']}"
    )
    return 0 if fault["observed"] else P.EXIT_INCONCLUSIVE


def cmd_corrupt(args) -> int:
    run_dir = Path(args.run_dir)
    fault = corrupt(run_dir, args.kind)
    _update_meta(run_dir, fault=fault)
    print(f"corrupt: {_run_id(run_dir)} kind={args.kind} slot={fault.get('slot')}")
    return 0


def cmd_verify(args) -> int:
    run_dir = Path(args.run_dir)
    baseline_dir = Path(args.baseline_dir) if args.baseline_dir else None
    receipt = write_receipt(run_dir, baseline_dir)
    note = "" if baseline_dir else " (no baseline supplied: digest comparison unavailable)"
    print(
        f"verify: {receipt['run_id']} status={receipt['status']} exit={receipt['exit_code']} "
        f"rollback={receipt['rollback_count']} rejected={receipt['rejected_checkpoint_count']} "
        f"dup={receipt['duplicate_output_count']} miss={receipt['missing_output_count']}{note}"
    )
    if receipt["status"] == "PASS":
        return 0
    return EXIT_TESTER_FAILED if receipt["status"] == "FAIL" else P.EXIT_INCONCLUSIVE


def cmd_protocol_check(args) -> int:
    checks: list[tuple[str, bool, str]] = []

    state = P.default_state()
    forward = P.canonical_json_bytes(state)
    backward = P.canonical_json_bytes({key: state[key] for key in reversed(list(state))})
    checks.append(("canonical_key_order_independent", forward == backward, "两次序列化字节一致"))

    checks.append(
        (
            "sha256_known_vector",
            P.sha256_hex(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "sha256(b'abc') 与标准向量一致",
        )
    )

    try:
        P.validate_state({**state, "schema": 2})
        schema_rejected = False
    except P.SchemaIncompatible:
        schema_rejected = True
    checks.append(("schema_version_rejected", schema_rejected, "schema=2 必须拒绝"))

    try:
        P.validate_state({**state, "extra": 1})
        extra_rejected = False
    except P.SchemaIncompatible:
        extra_rejected = True
    checks.append(("extra_state_key_rejected", extra_rejected, "未知字段必须拒绝"))

    bad_seq_rejected = False
    try:
        P.parse_input_event({"seq": 0, "task_id": "t", "op": "add", "value": 1})
    except P.EventLogError:
        bad_seq_rejected = True
    checks.append(("input_seq_zero_rejected", bad_seq_rejected, "seq=0 必须拒绝"))

    bad_op_rejected = False
    try:
        P.parse_input_event({"seq": 1, "task_id": "t", "op": "mul", "value": 1})
    except P.EventLogError:
        bad_op_rejected = True
    checks.append(("input_op_rejected", bad_op_rejected, "op!=add 必须拒绝"))

    event = {"seq": 1, "task_id": "t-0001", "op": "add", "value": 3}
    one = P.apply_event(P.default_state(), event)
    two = P.apply_event(P.default_state(), dict(event))
    checks.append(
        (
            "apply_event_pure",
            P.canonical_json_bytes(one) == P.canonical_json_bytes(two)
            and one["counter"] == 1
            and one["memory"]["running_sum"] == 3,
            "同一事件两次转移结果相同",
        )
    )

    failed = [name for name, ok, _ in checks if not ok]
    for name, ok, note in checks:
        print(f"protocol-check: {name} {'PASS' if ok else 'FAIL'}  # {note}")
    print(
        f"protocol-check: {'PASS' if not failed else 'FAIL'} "
        f"({len(checks) - len(failed)}/{len(checks)})"
    )
    return 0 if not failed else P.EXIT_INCONCLUSIVE


def _prepare_baseline(base_dir: Path, seed: int) -> tuple[Path, dict]:
    baseline_dir = base_dir / f"seed{seed}" / "baseline"
    _init_run(baseline_dir, seed, TOTAL_EVENTS, TOTAL_EVENTS, None)
    code = start_and_wait(baseline_dir)
    receipt = write_receipt(baseline_dir, baseline_dir)
    print(f"  baseline seed={seed} exit={code} status={receipt['status']}")
    return baseline_dir, receipt


def cmd_run_suite(args) -> int:
    manifest = load_manifest()
    suite = args.suite
    seeds = [int(seed) for seed in args.seeds] if args.seeds else [0, 1, 2]
    repeat = max(1, int(args.repeat))
    base = RUNS_ROOT / suite
    receipts: list[dict] = []

    for seed in seeds:
        baseline_dir, baseline_receipt = _prepare_baseline(base, seed)
        receipts.append(baseline_receipt)
        if suite == "b0b":
            for position in manifest["kill_after_seq"]:
                for trial in range(1, repeat + 1):
                    run_dir = base / f"seed{seed}" / f"kill_{position:02d}_r{trial:02d}"
                    _init_run(
                        run_dir,
                        seed,
                        TOTAL_EVENTS,
                        TOTAL_EVENTS,
                        {"kind": "kill", "after_seq": position},
                    )
                    fault = kill_after_seq(run_dir, position)
                    _update_meta(run_dir, fault=fault)
                    start_and_wait(run_dir)
                    receipt = write_receipt(run_dir, baseline_dir)
                    receipts.append(receipt)
                    print(
                        f"  b0b seed={seed} kill_after={position:02d} r={trial:02d} "
                        f"observed={fault['observed']} status={receipt['status']}"
                    )
        elif suite == "b0d":
            for kind in manifest["faults"]:
                run_dir = base / f"seed{seed}" / kind
                _init_run(run_dir, seed, TOTAL_EVENTS, PHASE_EVENTS, {"kind": kind})
                start_and_wait(run_dir)
                phase1 = _collect(run_dir)
                _record_stage(
                    run_dir,
                    "phase1",
                    output_sha256=phase1["output_sha256"],
                    state_sha256=phase1["state_sha256"],
                    max_seq=phase1["max_seq"],
                )
                fault = corrupt(run_dir, kind)
                _update_meta(run_dir, fault=fault)
                cmd_extend(argparse.Namespace(run_dir=str(run_dir)))
                start_and_wait(run_dir)
                receipt = write_receipt(run_dir, baseline_dir)
                receipts.append(receipt)
                print(
                    f"  b0d seed={seed} kind={kind:14s} exit={receipt['exit_code']} "
                    f"rollback={receipt['rollback_count']} "
                    f"rejected={receipt['rejected_checkpoint_count']} status={receipt['status']}"
                )
        else:
            raise RunnerError(f"unknown suite: {suite}")

    failed = [receipt for receipt in receipts if receipt["status"] == "FAIL"]
    undecided = [receipt for receipt in receipts if receipt["status"] == "INCONCLUSIVE"]
    print(
        f"run-suite {suite}: {len(receipts) - len(failed) - len(undecided)}/{len(receipts)} PASS "
        f"(fail={len(failed)} inconclusive={len(undecided)})"
    )
    if failed:
        return EXIT_TESTER_FAILED
    if undecided:
        return P.EXIT_INCONCLUSIVE
    return 0


def _receipt_paths(suite: str) -> list[Path]:
    roots = [RUNS_ROOT / name for name in ("b0b", "b0d")] if suite == "b0" else [RUNS_ROOT / suite]
    paths: list[Path] = []
    for root in roots:
        if root.exists():
            paths.extend(sorted(root.rglob(RECEIPT_NAME)))
    return paths


def _collect_receipts(suite: str) -> list[dict]:
    return [json.loads(path.read_text("utf-8")) for path in _receipt_paths(suite)]


def cmd_verify_suite(args) -> int:
    manifest = load_manifest()
    receipts = _collect_receipts(args.suite)
    kill_positions = list(manifest["kill_after_seq"])
    faults = list(manifest["faults"])

    kill_receipts = [
        receipt
        for receipt in receipts
        if (receipt.get("fault") or {}).get("kind") == "kill"
        and (receipt.get("fault") or {}).get("after_seq") in kill_positions
    ]
    fault_receipts = [
        receipt
        for receipt in receipts
        if (receipt.get("fault") or {}).get("kind") in faults
    ]

    per_kill = {
        str(position): {
            "total": len([r for r in kill_receipts if r["fault"]["after_seq"] == position]),
            "passed": len(
                [
                    r
                    for r in kill_receipts
                    if r["fault"]["after_seq"] == position and r["status"] == "PASS"
                ]
            ),
        }
        for position in kill_positions
    }
    per_fault = {
        kind: {
            "total": len([r for r in fault_receipts if r["fault"]["kind"] == kind]),
            "passed": len(
                [r for r in fault_receipts if r["fault"]["kind"] == kind and r["status"] == "PASS"]
            ),
        }
        for kind in faults
    }

    b0b_ok = all(
        per_kill[str(position)]["total"] > 0
        and per_kill[str(position)]["passed"] == per_kill[str(position)]["total"]
        for position in kill_positions
    )
    b0d_ok = all(
        per_fault[kind]["total"] > 0 and per_fault[kind]["passed"] == per_fault[kind]["total"]
        for kind in faults
    )
    delete_all = [r for r in fault_receipts if r["fault"]["kind"] == "delete_all"]
    fail_closed_ok = bool(delete_all) and all(
        r["status"] == "PASS" and r["exit_code"] == P.EXIT_NO_VALID_CHECKPOINT for r in delete_all
    )
    duplicate_total = sum(
        r["duplicate_output_count"] for r in fault_receipts if r["fault"]["kind"] != "delete_all"
    )
    missing_total = sum(
        r["missing_output_count"] for r in fault_receipts if r["fault"]["kind"] != "delete_all"
    )
    baseline_runs = len(
        [
            r
            for r in receipts
            if (r.get("fault") or {}).get("kind") not in set(faults) | {"kill"}
        ]
    )
    seeds = sorted(
        {
            int(receipt["run_id"].split("seed")[1].split("/")[0])
            for receipt in receipts
            if "seed" in receipt["run_id"]
        }
    )

    required_seeds = int(manifest.get("required_seeds", 3))
    required_runs = int(manifest.get("required_repeated_runs", 10))
    repeats = {str(position): per_kill[str(position)]["total"] for position in kill_positions}
    min_repeats = min(repeats.values()) if repeats else 0

    mismatched = []
    for path in _receipt_paths(args.suite):
        receipt = json.loads(path.read_text("utf-8"))
        raw = _collect(path.parent)
        if (
            receipt["final_output_sha256"] != raw["output_sha256"]
            or receipt["final_state_sha256"] != raw["state_sha256"]
        ):
            mismatched.append(path.parent.as_posix())

    gates = {
        "distinct_seeds": {
            "required": required_seeds,
            "actual": len(seeds),
            "ok": len(seeds) >= required_seeds,
        },
        "repeats_per_kill_position": {
            "required": required_runs,
            "actual": min_repeats,
            "ok": min_repeats >= required_runs,
        },
        "all_kill_positions_covered": {
            "ok": all(per_kill[str(position)]["total"] > 0 for position in kill_positions),
        },
        "zero_duplicate_and_missing_output": {
            "ok": duplicate_total == 0 and missing_total == 0,
        },
        "receipt_matches_raw_files": {
            "ok": not mismatched,
            "mismatched": mismatched,
        },
    }
    gates_ok = all(item["ok"] for item in gates.values())

    summary = {
        "protocol": P.PROTOCOL_NAME,
        "protocol_version": P.PROTOCOL_VERSION,
        "manifest": "manifests/b0_manifest.json",
        "suite": args.suite,
        "seeds": seeds,
        "kill_after_seq": kill_positions,
        "faults": faults,
        "process_runs": len(receipts),
        "baseline_runs": baseline_runs,
        "b0b": {
            "status": "PASS" if b0b_ok else "FAIL",
            "passed": sum(item["passed"] for item in per_kill.values()),
            "total": sum(item["total"] for item in per_kill.values()),
            "per_kill": per_kill,
        },
        "b0d": {
            "status": "PASS" if b0d_ok else "FAIL",
            "passed": sum(item["passed"] for item in per_fault.values()),
            "total": sum(item["total"] for item in per_fault.values()),
            "per_fault": per_fault,
        },
        "duplicate_output": duplicate_total,
        "missing_output": missing_total,
        "output_count_scope": "excludes delete_all runs: F8 must not produce further output",
        "delete_all_runs": len(delete_all),
        "gates": gates,
        "no_valid_checkpoint_fail_closed": "PASS" if fail_closed_ok else "FAIL",
        "b0": "PASS"
        if (
            b0b_ok
            and b0d_ok
            and duplicate_total == 0
            and missing_total == 0
            and fail_closed_ok
            and gates_ok
        )
        else "FAIL",
    }
    target = PROJECT_ROOT / "manifests" / "b0_receipt.json"
    _write_json(target, summary)

    # run 目录不进 git（含大量可变文件），所以把"可分发证据"压成一份工件清单：
    # 每个 run 的输出/状态摘要 + 一个总 rollup。任何人重跑后用 rollup 对照即可。
    artifact_runs = []
    for path in _receipt_paths(args.suite):
        receipt = json.loads(path.read_text("utf-8"))
        raw = _collect(path.parent)
        artifact_runs.append(
            {
                "run_id": receipt["run_id"],
                "fault": receipt["fault"],
                "status": receipt["status"],
                "exit_code": receipt["exit_code"],
                "output_sha256": raw["output_sha256"],
                "state_sha256": raw["state_sha256"],
                "output_lines": raw["total_lines"],
                "event_seq": raw["event_seq"],
            }
        )
    rollup = P.sha256_hex(P.canonical_json_bytes(artifact_runs))
    artifacts = {
        "protocol": P.PROTOCOL_NAME,
        "protocol_version": P.PROTOCOL_VERSION,
        "source": "work/runs (git-ignored; regenerate with run-suite, then compare rollup)",
        "seed_count": len(seeds),
        "run_count": len(artifact_runs),
        "b0": summary["b0"],
        "b0_receipt_sha256": P.sha256_hex(target.read_bytes()),
        "runs": artifact_runs,
        "rollup_sha256": rollup,
    }
    artifacts_target = PROJECT_ROOT / "manifests" / "b0_artifacts.json"
    _write_json(artifacts_target, artifacts)

    print(f"B0b: {summary['b0b']['passed']}/{summary['b0b']['total']} {summary['b0b']['status']}")
    print(f"B0d: {summary['b0d']['passed']}/{summary['b0d']['total']} {summary['b0d']['status']}")
    print(f"duplicate_output: {duplicate_total}")
    print(f"missing_output: {missing_total}")
    print(f"output_count_scope: {summary['output_count_scope']}")
    print(f"no_valid_checkpoint_fail_closed: {summary['no_valid_checkpoint_fail_closed']}")
    for name, gate in gates.items():
        print(f"gate::{name}: {'PASS' if gate['ok'] else 'FAIL'}")
    print(f"B0: {summary['b0']}")
    print(f"receipt: {target}")
    print(f"artifact_rollup_sha256: {rollup}")
    print(f"artifacts: {artifacts_target}")
    return 0 if summary["b0"] == "PASS" else P.EXIT_INCONCLUSIVE


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cno_runtime.runner", description="CNO B0 runner / tester"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init")
    init.add_argument("--run-dir", required=True)
    init.add_argument("--seed", type=int, default=0)
    init.add_argument("--events", type=int, default=TOTAL_EVENTS)
    init.add_argument("--phase", type=int, default=None)
    init.set_defaults(func=cmd_init)

    extend = sub.add_parser("extend")
    extend.add_argument("--run-dir", required=True)
    extend.set_defaults(func=cmd_extend)

    run = sub.add_parser("run")
    run.add_argument("--run-dir", required=True)
    run.set_defaults(func=cmd_run)

    resume = sub.add_parser("resume")
    resume.add_argument("--run-dir", required=True)
    resume.set_defaults(func=cmd_resume)

    kill = sub.add_parser("kill")
    kill.add_argument("--run-dir", required=True)
    kill.add_argument("--after-seq", type=int, required=True)
    kill.add_argument("--step-delay-ms", type=int, default=KILL_STEP_DELAY_MS)
    kill.set_defaults(func=cmd_kill)

    corrupt_parser = sub.add_parser("corrupt")
    corrupt_parser.add_argument("--run-dir", required=True)
    corrupt_parser.add_argument("--kind", required=True, choices=list(load_manifest()["faults"]))
    corrupt_parser.set_defaults(func=cmd_corrupt)

    verify = sub.add_parser("verify")
    verify.add_argument("--run-dir", required=True)
    verify.add_argument("--baseline-dir", default=None)
    verify.set_defaults(func=cmd_verify)

    protocol_check = sub.add_parser("protocol-check")
    protocol_check.set_defaults(func=cmd_protocol_check)

    run_suite = sub.add_parser("run-suite")
    run_suite.add_argument("--suite", required=True, choices=["b0b", "b0d"])
    run_suite.add_argument("--seeds", type=int, nargs="+", default=None)
    run_suite.add_argument("--repeat", type=int, default=1)
    run_suite.set_defaults(func=cmd_run_suite)

    verify_suite = sub.add_parser("verify-suite")
    verify_suite.add_argument("--suite", default="b0", choices=["b0", "b0b", "b0d"])
    verify_suite.set_defaults(func=cmd_verify_suite)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RunnerError as exc:
        print(f"runner error: {exc}", file=sys.stderr)
        return P.EXIT_INCONCLUSIVE
    except P.B0Error as exc:
        print(f"runner error: {exc.code}: {exc.detail}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
