"""B2 主脑：经验账本（append-only）+ 策略版本（可回滚）+ 验证门 + checkpoint。

规格：`docs/B2理论关卡.md` §2.1–§4.4。

三条不可交换的规则：

```text
1. 经验先落盘（append + fsync），再改策略/统计，最后 checkpoint。
2. 去重键 = (hand_id, trial_id)：同一份经验重复提交 ⇒ 账本不增长（幂等）。
3. checkpoint 里的 ledger_count 是"已提交的经验条数"；恢复时账本被截断到这个条数，
   因此崩溃只会丢掉未提交的尾部，不会重复、不会静默丢中间段。
```
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from . import world as W

BRAIN_SCHEMA = "cno-brain/v1"
STATE_KEYS = (
    "schema",
    "organism_id",
    "event_seq",
    "brain_id",
    "version",
    "ledger_count",
    "ledger_sha256",
    "strategy",
    "log",
    "stats",
)
STAT_KEYS = (
    "submitted",
    "duplicates",
    "accepted",
    "rejected",
    "promotions",
    "rollbacks",
    "queries",
)
GENESIS_INTENT = "brain_genesis.json"
LEDGER_NAME = "experience.jsonl"
LEDGER_TMP = "experience.jsonl.tmp"

VALIDATION_OFF = 0
VALIDATION_TWO_ACCEPTS = 2


# --------------------------------------------------------------------------
# 账本
# --------------------------------------------------------------------------


class ExperienceLedger:
    """append-only 经验账本；内存里维护去重键与计数索引。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.records: list[dict] = []
        self._ids: set[tuple[str, str]] = set()
        self._counts: dict[tuple[int, int, int], list[int]] = {}
        self._visits: dict[int, dict[int, int]] = {}

    # -- 读写 -------------------------------------------------------------

    def load(self, limit: int | None = None) -> "ExperienceLedger":
        """读账本；`limit` 用于截断到已提交前缀。"""
        if not self.path.exists():
            return self
        raw = self.path.read_bytes()
        lines = raw.split(b"\n")
        complete = [line for line in lines[:-1] if line.strip()]
        if limit is not None:
            complete = complete[: int(limit)]
        for line in complete:
            record = json.loads(line.decode("utf-8"))
            self._index(record)
        return self

    def truncate_to(self, count: int) -> None:
        """把账本物理截断到前 `count` 条完整记录（恢复用）。"""
        if not self.path.exists():
            return
        lines = [line for line in self.path.read_bytes().split(b"\n") if line.strip()]
        kept = lines[: int(count)]
        blob = b"".join(line + b"\n" for line in kept)
        P.write_bytes_fsync(self.path, blob)

    def _index(self, record: dict) -> None:
        key = (record["hand_id"], record["trial_id"])
        if key in self._ids:
            return
        self._ids.add(key)
        self.records.append(record)
        cell = self._counts.setdefault(
            (int(record["context"]), int(record["probe"]), int(record["transform"])), [0, 0]
        )
        cell[0 if record["accepted"] else 1] += 1
        visits = self._visits.setdefault(int(record["context"]), {})
        code = W.pair_code(record["probe"], record["transform"])
        visits[code] = visits.get(code, 0) + 1

    # -- 查询 -------------------------------------------------------------

    def has(self, hand_id: str, trial_id: str) -> bool:
        return (hand_id, trial_id) in self._ids

    def counts(self, context: int, probe: int, transform: int) -> tuple[int, int]:
        cell = self._counts.get((int(context), int(probe), int(transform)))
        return (0, 0) if cell is None else (cell[0], cell[1])

    def visit_counts(self, context: int) -> dict[int, int]:
        return dict(self._visits.get(int(context), {}))

    def rejected_pairs(self, context: int) -> set[int]:
        return {
            W.pair_code(probe, transform)
            for (ctx, probe, transform), cell in self._counts.items()
            if ctx == int(context) and cell[1] > 0
        }

    def unconfirmed_accepts(self, context: int, threshold: int) -> list[tuple[int, int]]:
        out = []
        for (ctx, probe, transform), cell in sorted(self._counts.items()):
            if ctx == int(context) and 0 < cell[0] < threshold and cell[1] == 0:
                out.append((probe, transform))
        return out

    def sha256(self) -> str:
        if not self.path.exists():
            return P.sha256_hex(b"")
        return P.sha256_hex(self.path.read_bytes())

    def __len__(self) -> int:
        return len(self.records)


# --------------------------------------------------------------------------
# 主脑
# --------------------------------------------------------------------------


def default_brain_state(brain_id: str = "brain-0001") -> dict:
    return {
        "schema": BRAIN_SCHEMA,
        "organism_id": str(brain_id),
        "event_seq": 0,
        "brain_id": str(brain_id),
        "version": 0,
        "ledger_count": 0,
        "ledger_sha256": P.sha256_hex(b""),
        "strategy": {},
        "log": [],
        "stats": {key: 0 for key in STAT_KEYS},
    }


def validate_brain_state(state, where: str = "brain_state") -> dict:
    if not isinstance(state, dict):
        raise P.Inconsistent(f"{where}: not a dict")
    if state.get("schema") != BRAIN_SCHEMA:
        raise P.SchemaIncompatible(f"{where}: schema {state.get('schema')!r}")
    if set(state.keys()) != set(STATE_KEYS) or len(state) != len(STATE_KEYS):
        raise P.Inconsistent(f"{where}: keyset mismatch")
    for key in ("version", "ledger_count"):
        if not P.is_int(state[key]) or state[key] < 0:
            raise P.Inconsistent(f"{where}: {key} must be a non-negative int")
    if not P.is_int(state["event_seq"]) or state["event_seq"] < 0:
        raise P.Inconsistent(f"{where}: event_seq must be a non-negative int")
    if not isinstance(state["organism_id"], str) or not state["organism_id"]:
        raise P.Inconsistent(f"{where}: bad organism_id")
    if not isinstance(state["strategy"], dict):
        raise P.Inconsistent(f"{where}: strategy must be a dict")
    for context_key, entry in state["strategy"].items():
        if not isinstance(entry, dict) or set(entry.keys()) != {"k", "version"}:
            raise P.Inconsistent(f"{where}: strategy entry malformed")
        if not P.is_int(entry["k"]) or not (0 <= entry["k"] < 8):
            raise P.Inconsistent(f"{where}: strategy k out of range")
        if not P.is_int(entry["version"]):
            raise P.Inconsistent(f"{where}: strategy version must be int")
    if not isinstance(state["log"], list):
        raise P.Inconsistent(f"{where}: log must be a list")
    if set(state["stats"].keys()) != set(STAT_KEYS) or len(state["stats"]) != len(STAT_KEYS):
        raise P.Inconsistent(f"{where}: stats keyset mismatch")
    for name, value in state["stats"].items():
        if not P.is_int(value) or value < 0:
            raise P.Inconsistent(f"{where}: stats.{name} must be a non-negative int")
    if not isinstance(state["brain_id"], str) or not state["brain_id"]:
        raise P.Inconsistent(f"{where}: bad brain_id")
    if not isinstance(state["ledger_sha256"], str) or len(state["ledger_sha256"]) != 64:
        raise P.Inconsistent(f"{where}: bad ledger_sha256")
    return state


class Brain:
    def __init__(self, run_dir: Path, *, validation: int, encode_accepts: int | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.validation = int(validation)
        self.need_accepts = int(encode_accepts or (2 if validation == VALIDATION_TWO_ACCEPTS else 1))
        self.checkpoints = self.run_dir / "brain_checkpoints"
        self.ledger = ExperienceLedger(self.run_dir / LEDGER_NAME)
        self.state: dict = {}
        self.max_generation_seen = 0
        self.last_payload_sha = ""

    # -- 生命周期 ---------------------------------------------------------

    def start_or_restore(self) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        C.recover_orphans(self.checkpoints)
        valid, rejected = C.scan_valid_slots(self.checkpoints, validate_brain_state)
        if not valid:
            intent = self.run_dir / GENESIS_INTENT
            if not intent.exists():
                raise P.NoValidCheckpoint(
                    f"no valid brain checkpoint (rejected={[s.code for s in rejected]})"
                )
            intent.unlink()
            self.state = default_brain_state()
            self.ledger = ExperienceLedger(self.run_dir / LEDGER_NAME)
            saved = C.save_checkpoint(
                self.checkpoints, self.state, generation=1, validator=validate_brain_state
            )
            self.max_generation_seen = saved.generation
            self.last_payload_sha = saved.payload_sha256
            return self.state
        chosen = C.choose_latest_valid(valid)
        highest = max(C.highest_generation(valid), max(C.meta_generations(self.checkpoints), default=0))
        self.state = chosen.state
        self.max_generation_seen = max(highest, chosen.generation)
        self.last_payload_sha = chosen.payload_sha256
        # 恢复语义：账本只保留已提交前缀；未提交尾部的经验全部丢弃（不重放）。
        self.ledger = ExperienceLedger(self.run_dir / LEDGER_NAME)
        self.ledger.truncate_to(self.state["ledger_count"])
        self.ledger.load(limit=self.state["ledger_count"])
        if self.ledger.sha256() != self.state["ledger_sha256"]:
            raise P.Inconsistent("ledger bytes do not match committed digest")
        return self.state

    def checkpoint(self) -> C.SavedSlot:
        self.state["ledger_count"] = len(self.ledger)
        self.state["ledger_sha256"] = self.ledger.sha256()
        self.state["event_seq"] = int(self.state["event_seq"]) + 1
        generation = self.max_generation_seen + 1
        saved = C.save_checkpoint(
            self.checkpoints,
            self.state,
            generation=generation,
            previous_sha256=self.last_payload_sha,
            validator=validate_brain_state,
        )
        self.max_generation_seen = saved.generation
        self.last_payload_sha = saved.payload_sha256
        return saved

    # -- 查询 -------------------------------------------------------------

    def verified(self, context: int) -> int | None:
        entry = self.state["strategy"].get(str(int(context)))
        return None if entry is None else int(entry["k"])

    def visit_counts(self, context: int) -> dict[int, int]:
        return self.ledger.visit_counts(context)

    def rejected_pairs(self, context: int) -> set[int]:
        return self.ledger.rejected_pairs(context)

    def unconfirmed_accepts(self, context: int) -> list[tuple[int, int]]:
        return self.ledger.unconfirmed_accepts(context, self.need_accepts)

    # -- 提交 -------------------------------------------------------------

    def submit(
        self,
        *,
        hand_id: str,
        trial_id: str,
        context: int,
        probe: int,
        transform: int,
        accepted: bool,
        cost: int,
        brain_version: int,
    ) -> dict:
        """提交一条经验。返回 {status, promoted, k, duplicate}。"""
        if self.ledger.has(hand_id, trial_id):
            self.state["stats"]["duplicates"] += 1
            self.state["stats"]["submitted"] += 1
            return {"status": "duplicate", "promoted": False, "k": None, "duplicate": True}

        record = {
            "hand_id": str(hand_id),
            "trial_id": str(trial_id),
            "context": int(context),
            "probe": int(probe),
            "transform": int(transform),
            "accepted": bool(accepted),
            "cost": int(cost),
            "brain_version": int(brain_version),
        }
        P.append_jsonl(self.run_dir / LEDGER_NAME, record)
        self.ledger._index(record)
        self.state["stats"]["submitted"] += 1
        self.state["stats"]["queries"] += 1
        self.state["stats"]["accepted" if accepted else "rejected"] += 1

        promoted = False
        promoted_k = None
        if accepted:
            accepts, rejects = self.ledger.counts(context, probe, transform)
            if rejects == 0 and accepts >= self.need_accepts:
                promoted_k = (int(transform) - int(probe)) % 8
                self._promote(int(context), promoted_k)
                promoted = True
        else:
            entry = self.state["strategy"].get(str(int(context)))
            if entry is not None and (int(probe) + int(entry["k"])) % 8 == int(transform):
                # 已提交的 k 被证伪 ⇒ 追加一条回滚记录（不删除历史）
                self._rollback_context(int(context), reason="falsified")
        return {"status": "ok", "promoted": promoted, "k": promoted_k, "duplicate": False}

    def _promote(self, context: int, k: int) -> None:
        version = int(self.state["version"]) + 1
        self.state["version"] = version
        previous = self.state["strategy"].get(str(context))
        self.state["strategy"][str(context)] = {"k": int(k), "version": version}
        self.state["log"].append(
            {
                "version": version,
                "action": "promote",
                "context": int(context),
                "k": int(k),
                "previous": None if previous is None else dict(previous),
            }
        )
        self.state["stats"]["promotions"] += 1

    def _rollback_context(self, context: int, reason: str) -> None:
        previous = self.state["strategy"].pop(str(context), None)
        if previous is None:
            return
        version = int(self.state["version"]) + 1
        self.state["version"] = version
        self.state["log"].append(
            {
                "version": version,
                "action": "rollback",
                "context": int(context),
                "k": int(previous["k"]),
                "reason": str(reason),
            }
        )
        self.state["stats"]["rollbacks"] += 1

    # -- 显式版本控制（恢复测试用） ---------------------------------------

    def promote_version(self, context: int, k: int) -> int:
        self._promote(int(context), int(k))
        return int(self.state["version"])

    def rollback_version(self, context: int, reason: str = "manual") -> None:
        self._rollback_context(int(context), reason)

    def snapshot_strategy(self) -> dict:
        return {key: dict(value) for key, value in self.state["strategy"].items()}
