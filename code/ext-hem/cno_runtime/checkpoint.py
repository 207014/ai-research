"""CNO Runtime B0 —— checkpoint 层（3 slot 轮换 + 校验 + 原子提交）。

对应方案书：

- `docs/B0方案书.md` §5 checkpoint 目录结构与 meta 校验规则
- `docs/B0方案书.md` §6 提交流程（临时目录、双 fsync、重读验证、原子改名）
- `docs/B0方案书.md` §7 启动扫描与选择算法
- `docs/B0方案书.md` §14 Step 3（本文件职责清单）

`root` 一律指 `<run_dir>/checkpoints`。本模块不知道"当前时间"，也不知道
"最新文件名"，slot 是否可信只由内容决定（见理论 I2）。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .protocol import (
    SCHEMA_VERSION,
    CheckpointError,
    B0Error,
    canonical_json_bytes,
    event_time_ns,
    fsync_directory,
    is_int,
    sha256_hex,
    validate_state,
    write_bytes_fsync,
)

SLOT_COUNT = 3
SLOT_NAMES = tuple(f"slot_{index:03d}" for index in range(SLOT_COUNT))
_SLOT_RE = re.compile(r"^slot_\d{3}$")

PAYLOAD_NAME = "payload.json"
META_NAME = "meta.json"

# 这些 reason 表示"schema 版本不符"而非字节损坏：全部 slot 都属此类时，
# 主体不能把它当作普通损坏回滚，而应按方案书 §16.3 退出 42。
SCHEMA_REJECT_CODES = frozenset({"meta_schema_mismatch", "payload_schema_incompatible"})

META_KEYS = (
    "schema",
    "generation",
    "event_seq",
    "payload_bytes",
    "payload_sha256",
    "previous_sha256",
    "organism_id",
    "committed",
)


@dataclass(frozen=True)
class ValidSlot:
    """一个通过全部校验的 slot。"""

    name: str
    path: Path
    generation: int
    event_seq: int
    payload_sha256: str
    payload_bytes: int
    state: dict
    meta: dict


@dataclass(frozen=True)
class RejectedSlot:
    """一个未通过校验的 slot：自报原因，供主体写 CHECKPOINT_REJECTED。"""

    name: str
    code: str
    detail: str


@dataclass(frozen=True)
class SavedSlot:
    name: str
    path: Path
    generation: int
    event_seq: int
    payload_sha256: str
    dropped: tuple[str, ...] = ()


# --------------------------------------------------------------------------
# 目录工具
# --------------------------------------------------------------------------


def list_slot_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        (child for child in root.iterdir() if child.is_dir() and _SLOT_RE.match(child.name)),
        key=lambda path: path.name,
    )


def _remove_tree(path: Path) -> bool:
    """Windows 上句柄可能短暂占用，重试几次；失败不阻塞提交。"""
    for _ in range(5):
        if not path.exists():
            return True
        try:
            shutil.rmtree(path)
            return True
        except OSError:
            time.sleep(0.02)
    return not path.exists()


# --------------------------------------------------------------------------
# 单 slot 校验
# --------------------------------------------------------------------------


def _read_meta(meta_path: Path) -> dict:
    try:
        raw = meta_path.read_bytes()
    except OSError as exc:
        raise CheckpointError("meta_read_error", str(exc)) from exc
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError("meta_json_error", str(exc)) from exc
    if not isinstance(meta, dict):
        raise CheckpointError("meta_schema_error", "meta root is not an object")
    if set(meta.keys()) != set(META_KEYS):
        raise CheckpointError(
            "meta_schema_error",
            f"keys missing={sorted(set(META_KEYS) - set(meta.keys()))} "
            f"extra={sorted(set(meta.keys()) - set(META_KEYS))}",
        )
    if meta["schema"] != SCHEMA_VERSION:
        raise CheckpointError("meta_schema_mismatch", f"schema={meta['schema']!r}")
    for key in ("generation", "event_seq", "payload_bytes"):
        if not is_int(meta[key]) or meta[key] < 0:
            raise CheckpointError("meta_field_error", f"{key} must be a non-negative int")
    if meta["committed"] is not True:
        raise CheckpointError("not_committed", f"committed={meta['committed']!r}")
    if not isinstance(meta["organism_id"], str) or not meta["organism_id"]:
        raise CheckpointError("meta_field_error", "organism_id must be a non-empty string")
    for key in ("payload_sha256", "previous_sha256"):
        value = meta[key]
        if not isinstance(value, str):
            raise CheckpointError("meta_field_error", f"{key} must be a string")
    if not _is_sha(value=meta["payload_sha256"]):
        raise CheckpointError("meta_field_error", "payload_sha256 must be 64 hex chars")
    if meta["previous_sha256"] and not _is_sha(value=meta["previous_sha256"]):
        raise CheckpointError("meta_field_error", "previous_sha256 must be '' or 64 hex chars")
    if meta["previous_sha256"] and meta["previous_sha256"] == meta["payload_sha256"]:
        # 规则 9：不能形成错误的自环。
        raise CheckpointError("previous_sha256_self_reference", "previous_sha256 == payload_sha256")
    return meta


def _is_sha(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def validate_slot(slot_dir: Path, validator: Any = None) -> tuple[dict, dict]:
    """校验一个 slot 目录：文件存在 → meta 结构 → 长度 → hash → JSON → 身份 → 序号。

    校验顺序刻意固定：先做"廉价且确定"的元数据与长度检查，再做 hash，
    最后才解析 payload；这样 F1–F7 每种注入都落到唯一、可复现的 reason 上。

    `validator` 允许上层换一套状态 schema（C1 核心主体用 `cno-core/v1`）；
    默认仍是 B0 的 `validate_state`，因此 B0 行为逐位不变。
    """
    slot_dir = Path(slot_dir)
    check_state = validator or validate_state
    payload_path = slot_dir / PAYLOAD_NAME
    meta_path = slot_dir / META_NAME
    if not meta_path.exists():
        raise CheckpointError("missing_meta", f"{slot_dir.name}: no meta.json")
    if not payload_path.exists():
        raise CheckpointError("missing_payload", f"{slot_dir.name}: no payload.json")

    meta = _read_meta(meta_path)
    payload = payload_path.read_bytes()
    if len(payload) != meta["payload_bytes"]:
        raise CheckpointError(
            "payload_bytes_mismatch",
            f"{slot_dir.name}: actual={len(payload)} meta={meta['payload_bytes']}",
        )
    actual_sha = sha256_hex(payload)
    if actual_sha != meta["payload_sha256"]:
        raise CheckpointError(
            "sha256_mismatch",
            f"{slot_dir.name}: actual={actual_sha} meta={meta['payload_sha256']}",
        )
    try:
        state = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError("payload_json_error", f"{slot_dir.name}: {exc}") from exc
    try:
        check_state(state, where=f"{slot_dir.name}/payload")
    except B0Error as exc:
        raise CheckpointError(f"payload_{exc.code}", exc.detail) from exc
    if state["organism_id"] != meta["organism_id"]:
        raise CheckpointError(
            "identity_mismatch",
            f"{slot_dir.name}: payload={state['organism_id']!r} meta={meta['organism_id']!r}",
        )
    if state["event_seq"] != meta["event_seq"]:
        raise CheckpointError(
            "event_seq_mismatch",
            f"{slot_dir.name}: payload={state['event_seq']} meta={meta['event_seq']}",
        )
    # 重新序列化必须与磁盘字节一致，否则说明 payload 不是 canonical 形式，
    # 后续 digest 比较将失去意义。
    if canonical_json_bytes(state) != payload:
        raise CheckpointError("payload_not_canonical", f"{slot_dir.name}")
    return state, meta


# --------------------------------------------------------------------------
# 扫描与选择
# --------------------------------------------------------------------------


def scan_valid_slots(root: Path, validator: Any = None) -> tuple[list[ValidSlot], list[RejectedSlot]]:
    """扫描全部 slot，逐个校验。坏 slot 必须留下原因，禁止静默跳过。"""
    root = Path(root)
    valid: list[ValidSlot] = []
    rejected: list[RejectedSlot] = []
    for slot_dir in list_slot_dirs(root):
        try:
            state, meta = validate_slot(slot_dir) if validator is None else validate_slot(
                slot_dir, validator
            )
        except CheckpointError as exc:
            rejected.append(RejectedSlot(slot_dir.name, exc.code, exc.detail))
            continue
        valid.append(
            ValidSlot(
                name=slot_dir.name,
                path=slot_dir,
                generation=meta["generation"],
                event_seq=meta["event_seq"],
                payload_sha256=meta["payload_sha256"],
                payload_bytes=meta["payload_bytes"],
                state=state,
                meta=meta,
            )
        )
    valid, regressed = _drop_sequence_regressions(valid)
    rejected.extend(regressed)
    valid.sort(key=lambda slot: (slot.generation, slot.event_seq))
    return valid, rejected


def _drop_sequence_regressions(slots: list[ValidSlot]) -> tuple[list[ValidSlot], list[RejectedSlot]]:
    """规则 7：generation 更大时 event_seq 不能倒退。

    本实现里每次提交恰好推进一个事件，因此 event_seq 在有效 slot 中必须严格递增。
    相等也算异常：它意味着"旧状态被贴上更大代数的标签"（同一 seq 出现两次），
    这正是"一致篡改"能绕过点数比较的唯一入口，必须拒绝而不是更信任大代数。
    """
    ordered = sorted(slots, key=lambda slot: (slot.generation, slot.event_seq))
    kept: list[ValidSlot] = []
    rejected: list[RejectedSlot] = []
    highest_seq = -1
    for slot in ordered:
        if slot.event_seq <= highest_seq:
            rejected.append(
                RejectedSlot(
                    slot.name,
                    "event_seq_not_increasing",
                    f"event_seq={slot.event_seq} after {highest_seq}",
                )
            )
            continue
        highest_seq = slot.event_seq
        kept.append(slot)
    return kept, rejected


def choose_latest_valid(slots: list[ValidSlot]) -> ValidSlot:
    if not slots:
        raise CheckpointError("no_valid_slot", "choose_latest_valid needs at least one slot")
    return max(slots, key=lambda slot: (slot.generation, slot.event_seq, slot.name))


def highest_generation(slots: list[ValidSlot]) -> int:
    return max((slot.generation for slot in slots), default=0)


def meta_generations(root: Path) -> list[int]:
    """所有 slot 目录里可读出的 meta.generation（含校验不通过的 slot）。

    F4/F5 删掉的是 payload 或整个 meta，被删掉的那一代只能从主体自己的日志或
    仍可读的 meta 里恢复；这里补上"meta 仍可读但 payload 已坏"的那部分证据。
    """
    generations: list[int] = []
    for slot_dir in list_slot_dirs(root):
        meta_path = slot_dir / META_NAME
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict) or meta.get("schema") != SCHEMA_VERSION:
            continue
        if is_int(meta.get("generation")) and meta["generation"] >= 0:
            generations.append(meta["generation"])
    return generations


def is_schema_reject(reason: str) -> bool:
    return reason in SCHEMA_REJECT_CODES


def recover_orphans(root: Path) -> list[dict]:
    """处理上次强杀留下的 `.slot.tmp` / `.slot.old` 残留。

    已通过完整校验的 `.tmp` 说明"写入并验证完成，只差改名就被杀"，直接提升为
    正式 slot；无效的残留一律删除。这样扫不到临时目录，也不会永久堆积孤儿。
    """
    root = Path(root)
    actions: list[dict] = []
    if not root.exists():
        return actions

    for tmp in sorted(root.glob(".slot_*.tmp")):
        name = tmp.name[len(".") : -len(".tmp")]
        if name not in SLOT_NAMES:
            _remove_tree(tmp)
            continue
        target = root / name
        try:
            validate_slot(tmp)
        except CheckpointError:
            _remove_tree(tmp)
            actions.append({"action": "dropped_invalid_tmp", "slot": name})
            continue
        if target.exists():
            try:
                validate_slot(target)
                _remove_tree(tmp)
                actions.append({"action": "dropped_redundant_tmp", "slot": name})
                continue
            except CheckpointError:
                _remove_tree(target)
        os.replace(tmp, target)
        actions.append({"action": "promoted_tmp", "slot": name})

    for old in sorted(root.glob(".slot_*.old")):
        name = old.name[len(".") : -len(".old")]
        target = root / name
        if name in SLOT_NAMES:
            target_ok = False
            if target.exists():
                try:
                    validate_slot(target)
                    target_ok = True
                except CheckpointError:
                    target_ok = False
            if not target_ok:
                try:
                    validate_slot(old)
                except CheckpointError:
                    pass
                else:
                    if target.exists():
                        _remove_tree(target)
                    os.replace(old, target)
                    actions.append({"action": "restored_old", "slot": name})
                    continue
        _remove_tree(old)
        actions.append({"action": "dropped_old", "slot": old.name})
    return actions


# --------------------------------------------------------------------------
# 提交
# --------------------------------------------------------------------------


def build_meta(
    state: dict,
    payload_bytes: int,
    payload_sha256: str,
    generation: int,
    previous_sha256: str,
) -> dict:
    return {
        "schema": SCHEMA_VERSION,
        "generation": generation,
        "event_seq": state["event_seq"],
        "payload_bytes": payload_bytes,
        "payload_sha256": payload_sha256,
        "previous_sha256": previous_sha256,
        "organism_id": state["organism_id"],
        "committed": True,
    }


def _pick_target_slot(root: Path, valid: list[ValidSlot]) -> str:
    existing = {path.name for path in list_slot_dirs(root)}
    free = [name for name in SLOT_NAMES if name not in existing]
    if free:
        return free[0]
    valid_names = {slot.name for slot in valid}
    stale = [name for name in SLOT_NAMES if name not in valid_names]
    if stale:
        return stale[0]
    oldest = min(valid, key=lambda slot: (slot.generation, slot.name))
    return oldest.name


def save_checkpoint(
    root: Path,
    state: dict,
    *,
    generation: int | None = None,
    previous_sha256: str | None = None,
    slot_name: str | None = None,
    validator: Any = None,
) -> SavedSlot:
    """按方案书 §6 顺序提交一个 checkpoint。

    1. 校验 state；2. generation 不倒退；3. canonical bytes + sha256；
    4. 写 `.slot.tmp` 并双 fsync；5. 重读验证；6. 原子换入；7. rotate。
    """
    root = Path(root)
    check_state = validator or validate_state
    check_state(state)
    root.mkdir(parents=True, exist_ok=True)
    recover_orphans(root)
    valid, _rejected = scan_valid_slots(root, validator)

    max_generation = highest_generation(valid)
    target_generation = max_generation + 1 if generation is None else generation
    if target_generation <= max_generation:
        raise CheckpointError(
            "generation_regression",
            f"requested={target_generation} existing_max={max_generation}",
        )
    # 方案书 §6.1 第 3 步：提交前校验 event_seq 没有倒退。
    if valid:
        max_event_seq = max(slot.event_seq for slot in valid)
        if state["event_seq"] <= max_event_seq:
            raise CheckpointError(
                "event_seq_regression",
                f"state={state['event_seq']} existing_max={max_event_seq}",
            )
    if previous_sha256 is None:
        latest = choose_latest_valid(valid) if valid else None
        previous_sha256 = latest.payload_sha256 if latest else ""

    target = slot_name or _pick_target_slot(root, valid)
    if target not in SLOT_NAMES:
        raise CheckpointError("bad_slot_name", target)

    payload = canonical_json_bytes(state)
    payload_sha = sha256_hex(payload)
    meta = build_meta(state, len(payload), payload_sha, target_generation, previous_sha256)

    tmp_dir = root / f".{target}.tmp"
    if tmp_dir.exists():
        _remove_tree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    try:
        write_bytes_fsync(tmp_dir / PAYLOAD_NAME, payload)
        write_bytes_fsync(tmp_dir / META_NAME, canonical_json_bytes(meta))
        # 方案书 §6.2 第 7 步：重读并验证，任何不一致都丢弃临时目录。
        verified_state, verified_meta = (
            validate_slot(tmp_dir) if validator is None else validate_slot(tmp_dir, validator)
        )
        if canonical_json_bytes(verified_state) != payload:
            raise CheckpointError("verify_mismatch", "payload changed after fsync")
        if verified_meta["generation"] != target_generation:
            raise CheckpointError("verify_mismatch", "generation changed after fsync")
        fsync_directory(tmp_dir)

        slot_dir = root / target
        old_dir = root / f".{target}.old"
        if old_dir.exists():
            _remove_tree(old_dir)
        # 只有新 slot 已完整写入并通过验证，才允许动旧 slot（方案书 §6.3）。
        if slot_dir.exists():
            os.replace(slot_dir, old_dir)
        os.replace(tmp_dir, slot_dir)
        fsync_directory(root)
        if old_dir.exists():
            _remove_tree(old_dir)
    except BaseException:
        _remove_tree(tmp_dir)
        raise

    dropped = rotate_slots(root, validator)
    return SavedSlot(
        name=target,
        path=root / target,
        generation=target_generation,
        event_seq=state["event_seq"],
        payload_sha256=payload_sha,
        dropped=tuple(dropped),
    )


# --------------------------------------------------------------------------
# 轮换与清理
# --------------------------------------------------------------------------


def rotate_slots(root: Path, validator: Any = None) -> list[str]:
    """保留 generation 最大的 3 个有效 slot，删除更老的、损坏的和临时目录。"""
    root = Path(root)
    if not root.exists():
        return []
    valid, _rejected = scan_valid_slots(root, validator)
    ordered = sorted(valid, key=lambda slot: (slot.generation, slot.event_seq), reverse=True)
    keep = {slot.name for slot in ordered[:SLOT_COUNT]}
    removed: list[str] = []

    for slot_dir in list_slot_dirs(root):
        if slot_dir.name in keep:
            continue
        if _remove_tree(slot_dir):
            removed.append(slot_dir.name)

    for child in root.iterdir():
        if not child.is_dir():
            continue
        if child.name.endswith(".tmp") or child.name.endswith(".old"):
            if _remove_tree(child):
                removed.append(child.name)
    return removed


# --------------------------------------------------------------------------
# 主体事件日志
# --------------------------------------------------------------------------


def append_runtime_event(path: Path, event: dict) -> dict:
    """写主体事件日志；CHECKPOINT_REJECTED / ROLLBACK 只能由主体自己写。"""
    from .protocol import append_jsonl

    if not isinstance(event, dict) or "type" not in event:
        raise CheckpointError("bad_event", "runtime event needs a type")
    record = {"type": event["type"]}
    for key, value in event.items():
        if key != "type":
            record[key] = value
    if "time_ns" not in record:
        record["time_ns"] = event_time_ns()
    append_jsonl(path, record)
    return record
