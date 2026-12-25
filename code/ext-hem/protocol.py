"""CNO Runtime B0 —— 协议层（格式与不变量）。

本模块只放"格式、校验、纯函数转移"，不涉及文件系统布局，也不涉及进程。
对应方案书：

- `docs/B0方案书.md` §3 状态模型（键集固定、schema 版本化）
- `docs/B0方案书.md` §4 输入/输出事件格式
- `docs/B0方案书.md` §5.1 canonical JSON 与 SHA256
- `docs/B0方案书.md` §14 Step 2（本文件职责清单）
- `docs/B0方案书.md` §16 退出码

设计约束：B0 状态推进必须是纯函数，才能让"连续运行"和"杀+恢复后重放"
产生完全相同的字节，这是 B0b digest 相等的根据。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_ORGANISM_ID = "cno-b0-0001"
PROTOCOL_NAME = "CNO-B0"
PROTOCOL_VERSION = 1

# 退出码：docs/B0方案书.md §16
EXIT_OK = 0
EXIT_NO_VALID_CHECKPOINT = 41
EXIT_SCHEMA_INCOMPATIBLE = 42
EXIT_EVENT_LOG_CORRUPT = 43
EXIT_INCONCLUSIVE = 44

# 状态键集固定，禁止运行时增加字段：docs/B0方案书.md §3
STATE_KEYS = (
    "schema",
    "organism_id",
    "generation",
    "event_seq",
    "counter",
    "history_digest",
    "last_task_id",
    "memory",
)
MEMORY_KEYS = ("last_value", "running_sum", "observations")
OBSERVATION_LIMIT = 8
ALLOWED_OPS = ("add",)

INPUT_EVENT_KEYS = ("seq", "task_id", "op", "value")
OUTPUT_EVENT_KEYS = ("seq", "task_id", "counter", "running_sum")


# --------------------------------------------------------------------------
# 异常：每个异常自带退出码，organism/runner 直接按类型映射，不做字符串猜测
# --------------------------------------------------------------------------


class B0Error(Exception):
    """B0 运行期错误基类。子类定义 code 与 exit_code。"""

    code = "inconclusive"
    exit_code = EXIT_INCONCLUSIVE

    def __init__(self, detail: str = "") -> None:
        self.detail = detail
        super().__init__(f"{self.code}: {detail}" if detail else self.code)


class EventLogError(B0Error):
    """输入日志损坏：退出码 43，禁止猜测缺失事件。"""

    code = "event_log_corrupt"
    exit_code = EXIT_EVENT_LOG_CORRUPT


class SchemaIncompatible(B0Error):
    """schema 不兼容：退出码 42。"""

    code = "schema_incompatible"
    exit_code = EXIT_SCHEMA_INCOMPATIBLE


class Inconsistent(B0Error):
    """连续运行与恢复运行不一致：退出码 44。"""

    code = "inconsistent"
    exit_code = EXIT_INCONCLUSIVE


class NoValidCheckpoint(B0Error):
    """没有有效 checkpoint：退出码 41，必须 fail closed。"""

    code = "no_valid_checkpoint"
    exit_code = EXIT_NO_VALID_CHECKPOINT


class CheckpointError(B0Error):
    """单个 slot 校验失败。code 会写进 CHECKPOINT_REJECTED.reason。"""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(detail)


# --------------------------------------------------------------------------
# 类型与 canonical JSON
# --------------------------------------------------------------------------


def is_int(value: Any) -> bool:
    """严格整数：排除 bool（bool 是 int 子类，混入会破坏 digest 语义）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def canonical_json_bytes(obj: Any) -> bytes:
    """方案书 §5.1 指定的唯一序列化方式。"""
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def state_digest(state: dict) -> str:
    return sha256_hex(canonical_json_bytes(state))


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


# --------------------------------------------------------------------------
# 状态模型
# --------------------------------------------------------------------------


def default_state(organism_id: str = DEFAULT_ORGANISM_ID) -> dict:
    """方案书 §3 的初始状态。generation 在 B0 固定为 0，提交代数由 meta 承担。"""
    return {
        "schema": SCHEMA_VERSION,
        "organism_id": organism_id,
        "generation": 0,
        "event_seq": 0,
        "counter": 0,
        "history_digest": "",
        "last_task_id": "",
        "memory": {
            "last_value": 0,
            "running_sum": 0,
            "observations": [],
        },
    }


def validate_state(state: Any, where: str = "state") -> dict:
    """校验状态键集与字段类型。返回原对象，不做修补。"""
    if not isinstance(state, dict):
        raise SchemaIncompatible(f"{where}: not a JSON object")
    if set(state.keys()) != set(STATE_KEYS):
        missing = sorted(set(STATE_KEYS) - set(state.keys()))
        extra = sorted(set(state.keys()) - set(STATE_KEYS))
        raise SchemaIncompatible(f"{where}: keys mismatch missing={missing} extra={extra}")
    if state["schema"] != SCHEMA_VERSION:
        raise SchemaIncompatible(f"{where}: schema={state['schema']!r} expected={SCHEMA_VERSION}")
    if not isinstance(state["organism_id"], str) or not state["organism_id"]:
        raise SchemaIncompatible(f"{where}: organism_id must be a non-empty string")
    for key in ("generation", "event_seq", "counter"):
        if not is_int(state[key]) or state[key] < 0:
            raise SchemaIncompatible(f"{where}: {key} must be a non-negative int")
    if not isinstance(state["history_digest"], str):
        raise SchemaIncompatible(f"{where}: history_digest must be a string")
    if state["history_digest"] and not _is_sha256_hex(state["history_digest"]):
        raise SchemaIncompatible(f"{where}: history_digest must be '' or 64 hex chars")
    if not isinstance(state["last_task_id"], str):
        raise SchemaIncompatible(f"{where}: last_task_id must be a string")
    memory = state["memory"]
    if not isinstance(memory, dict) or set(memory.keys()) != set(MEMORY_KEYS):
        raise SchemaIncompatible(f"{where}: memory keys must be {list(MEMORY_KEYS)}")
    if not is_int(memory["last_value"]):
        raise SchemaIncompatible(f"{where}: memory.last_value must be int")
    if not is_int(memory["running_sum"]):
        raise SchemaIncompatible(f"{where}: memory.running_sum must be int")
    observations = memory["observations"]
    if not isinstance(observations, list):
        raise SchemaIncompatible(f"{where}: memory.observations must be a list")
    if len(observations) > OBSERVATION_LIMIT:
        raise SchemaIncompatible(f"{where}: memory.observations exceeds {OBSERVATION_LIMIT}")
    for item in observations:
        if not is_int(item):
            raise SchemaIncompatible(f"{where}: memory.observations items must be int")
    return state


def extend_history_digest(previous: str, event: dict) -> str:
    """已处理事件序列的链式摘要；只依赖事件内容，重放可完全复现。"""
    digest = hashlib.sha256()
    digest.update(previous.encode("ascii"))
    digest.update(b"|")
    digest.update(
        f"{event['seq']}|{event['task_id']}|{event['op']}|{event['value']}".encode("utf-8")
    )
    return digest.hexdigest()


def apply_event(state: dict, event: dict) -> dict:
    """B0 唯一的状态转移：纯函数，输入旧状态与事件，返回新状态。

    不修改入参，保证"静默重放"与"正常处理"得到同一结果。
    序号连续性在函数内部断言，避免任何调用方（含将来的 B1）产生跳号状态。
    """
    validate_state(state)
    if not is_int(event.get("seq")) or event["seq"] != state["event_seq"] + 1:
        raise Inconsistent(
            f"apply_event: event seq {event.get('seq')!r} != state.event_seq "
            f"{state['event_seq']} + 1"
        )
    new_state = {
        "schema": state["schema"],
        "organism_id": state["organism_id"],
        "generation": state["generation"],
        "event_seq": event["seq"],
        "counter": state["counter"] + 1,
        "history_digest": extend_history_digest(state["history_digest"], event),
        "last_task_id": event["task_id"],
        "memory": {
            "last_value": event["value"],
            "running_sum": state["memory"]["running_sum"] + event["value"],
            "observations": (list(state["memory"]["observations"]) + [event["value"]])[
                -OBSERVATION_LIMIT:
            ],
        },
    }
    validate_state(new_state)
    return new_state


def output_record_for(state: dict, event: dict) -> dict:
    """由转移后的状态与输入事件构造输出行（方案书 §4.2）。"""
    return {
        "seq": event["seq"],
        "task_id": event["task_id"],
        "counter": state["counter"],
        "running_sum": state["memory"]["running_sum"],
    }


# --------------------------------------------------------------------------
# 事件解析与校验
# --------------------------------------------------------------------------


def parse_input_event(raw: Any, where: str = "input") -> dict:
    if not isinstance(raw, dict):
        raise EventLogError(f"{where}: not a JSON object")
    if set(raw.keys()) != set(INPUT_EVENT_KEYS):
        raise EventLogError(f"{where}: keys must be {list(INPUT_EVENT_KEYS)}")
    if not is_int(raw["seq"]) or raw["seq"] < 1:
        raise EventLogError(f"{where}: seq must be an int >= 1")
    if not isinstance(raw["task_id"], str) or not raw["task_id"]:
        raise EventLogError(f"{where}: task_id must be a non-empty string")
    if raw["op"] not in ALLOWED_OPS:
        raise EventLogError(f"{where}: op must be one of {list(ALLOWED_OPS)}")
    if not is_int(raw["value"]):
        raise EventLogError(f"{where}: value must be an int")
    return {
        "seq": raw["seq"],
        "task_id": raw["task_id"],
        "op": raw["op"],
        "value": raw["value"],
    }


def parse_output_record(raw: Any, where: str = "output") -> dict:
    if not isinstance(raw, dict):
        raise Inconsistent(f"{where}: not a JSON object")
    if set(raw.keys()) != set(OUTPUT_EVENT_KEYS):
        raise Inconsistent(f"{where}: keys must be {list(OUTPUT_EVENT_KEYS)}")
    if not is_int(raw["seq"]) or raw["seq"] < 1:
        raise Inconsistent(f"{where}: seq must be an int >= 1")
    if not isinstance(raw["task_id"], str) or not raw["task_id"]:
        raise Inconsistent(f"{where}: task_id must be a non-empty string")
    for key in ("counter", "running_sum"):
        if not is_int(raw[key]):
            raise Inconsistent(f"{where}: {key} must be an int")
    return raw


def read_jsonl_bytes(path: Path) -> list[dict]:
    """读取 JSONL。末尾没有换行符的残行视为"未提交"，直接丢弃。

    强杀可能把最后一次写打断在半行上；fsync 语义只保护"整行 + 换行"的写入，
    因此丢弃残行是有依据的，不是容错猜测。
    """
    data = path.read_bytes()
    if not data:
        return []
    if not data.endswith(b"\n"):
        cut = data.rfind(b"\n")
        data = data[: cut + 1] if cut >= 0 else b""
        if not data:
            return []
    records: list[dict] = []
    for index, line in enumerate(data.split(b"\n"), 1):
        if not line:
            continue
        try:
            records.append(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Inconsistent(f"{path.name}: line {index} is not valid JSON: {exc}") from exc
    return records


def read_input_events(path: Path) -> list[dict]:
    """严格校验输入日志：seq 从 1 连续、task_id 唯一、op/value 合法。"""
    if not path.exists():
        raise EventLogError(f"missing input log: {path}")
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise EventLogError("input log ends with an unterminated line")
    events: list[dict] = []
    seen_task_ids: set[str] = set()
    expected = 1
    for index, line in enumerate(raw.split(b"\n"), 1):
        if not line:
            continue
        try:
            obj = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EventLogError(f"input line {index} is not valid JSON: {exc}") from exc
        event = parse_input_event(obj, where=f"input line {index}")
        if event["seq"] != expected:
            raise EventLogError(f"input line {index}: seq {event['seq']} != expected {expected}")
        if event["task_id"] in seen_task_ids:
            raise EventLogError(f"input line {index}: duplicate task_id {event['task_id']}")
        seen_task_ids.add(event["task_id"])
        expected += 1
        events.append(event)
    return events


def read_output_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [parse_output_record(rec, where=f"{path.name}") for rec in read_jsonl_bytes(path)]


def output_seq_multiset(path: Path) -> dict[int, int]:
    counts: dict[int, int] = {}
    for record in read_output_records(path):
        counts[record["seq"]] = counts.get(record["seq"], 0) + 1
    return counts


# --------------------------------------------------------------------------
# 追加写（fsync）
# --------------------------------------------------------------------------


def append_jsonl(path: Path, record: dict) -> None:
    """追加一行并 fsync。fsync 是 B0 顺序保证的物理基础（方案书 §4.2、§6.2）。

    追加前先丢弃上次强杀留下的残行（没有换行结尾的那一段）。残行本身不是已提交
    数据，若不截断，下一次追加会与它拼成一行，使日志从此永久不可读。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(record) + b"\n"
    with open(path, "ab+") as handle:
        _drop_torn_tail(handle)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _drop_torn_tail(handle) -> None:
    handle.seek(0, os.SEEK_END)
    size = handle.tell()
    if size == 0:
        return
    handle.seek(max(0, size - 4096), os.SEEK_SET)
    tail = handle.read()
    if not tail or tail.endswith(b"\n"):
        return
    cut = tail.rfind(b"\n")
    keep = size - len(tail) + (cut + 1 if cut >= 0 else 0)
    handle.truncate(keep)
    handle.seek(0, os.SEEK_END)


def write_bytes_fsync(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def fsync_directory(path: Path) -> None:
    """尽力 fsync 目录项。Windows 不支持目录句柄，降级为 no-op，不算失败。"""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def event_time_ns() -> int:
    return time.time_ns()
