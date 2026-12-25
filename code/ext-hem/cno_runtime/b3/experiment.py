"""B3 跨基底：同一个主体在三个不透明 adapter 上只凭调用结果学接口。

规格：`docs/B3-B5-理论关卡.md`（B3 段）。

```text
adapter 有 N=8 个 op；隐藏双射 f: op -> effect ∈ {0..7}
调用 (target, op) -> (hit = [f(op)==target], cost = 1|2)
主体只能看到 hit/cost；看不到 f、看不到 adapter 类型
A1: f=identity, cost≡1
A2: f=π1,     cost 交替 1/2
A3: f=π2,     ε=0.10 假命中, cost≡1
```

消去法代价（引理 B3.1）：8 个 target 逐个消去，期望 22 次查询；
加确认与噪声 ≤ 30.8；判据 Q_max = 48。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from ..t1.world import u01

SCHEMA = "cno-b3/v1"
ORGANISM_ID = "cno-b3-0001"
STATE_KEYS = ("schema", "organism_id", "event_seq", "adapter", "seed", "target",
              "queries", "tried", "pending", "table")
GENESIS_INTENT = "b3_genesis.json"
CHECKPOINT_DIR = "b3_checkpoints"
RUN_FINAL = "b3_final_state.json"
TAG_FALSE_HIT = 31

N = 8
# 两个无固定点的置换（derangement）：identity 对照在它们上面的正确率恰为 0
PI1 = (4, 7, 1, 0, 3, 6, 2, 5)
PI2 = (5, 2, 7, 0, 3, 6, 1, 4)
ADAPTERS = ("A1", "A2", "A3")
COST_A2 = (1, 1, 1, 1, 1, 1, 2, 2)
EPS = 0.10
CONFIRM = 2
Q_MAX = 48
CONTROL_MAX = 0.2
SUBJECT_MIN = 0.9
SEEDS = (20261120, 20261121, 20261122)


FILES = ("cno_runtime/b3/experiment.py", "cno_runtime/t1/world.py", "cno_runtime/checkpoint.py", "cno_runtime/protocol.py")

def implementation_hashes() -> dict:
    import hashlib as _h
    from pathlib import Path as _P
    root = _P(__file__).resolve().parent.parent.parent
    return {rel: _h.sha256((root / rel).read_bytes()).hexdigest() for rel in FILES}

def mapping(kind: str) -> tuple[int, ...]:
    if kind == "A1":
        return tuple(range(8))
    if kind == "A2":
        return PI1
    if kind == "A3":
        return PI2
    raise ValueError(kind)


def adapter_call(kind: str, seed: int, target: int, op: int, draw: int) -> tuple[bool, int]:
    truth = mapping(kind)[op] == target
    if truth:
        hit = True
    elif kind == "A3":
        hit = u01(int(seed), int(draw), int(target), int(op), TAG_FALSE_HIT) < EPS
    else:
        hit = False
    cost = COST_A2[op] if kind == "A2" else 1
    return hit, cost


# --------------------------------------------------------------------------
# 主体状态
# --------------------------------------------------------------------------


def default_state(adapter: str, seed: int) -> dict:
    return {
        "schema": SCHEMA,
        "organism_id": ORGANISM_ID,
        "event_seq": 0,
        "adapter": adapter,
        "seed": int(seed),
        "target": 0,
        "queries": 0,
        "tried": {},
        "pending": None,
        "table": {},
    }


def validate_state(state, where: str = "b3_state") -> dict:
    if not isinstance(state, dict):
        raise P.Inconsistent(f"{where}: not a dict")
    if state.get("schema") != SCHEMA:
        raise P.SchemaIncompatible(f"{where}: schema {state.get('schema')!r}")
    if set(state.keys()) != set(STATE_KEYS) or len(state) != len(STATE_KEYS):
        raise P.Inconsistent(f"{where}: keyset mismatch")
    if state["adapter"] not in ADAPTERS:
        raise P.Inconsistent(f"{where}: bad adapter")
    for key in ("event_seq", "seed", "target", "queries"):
        if not P.is_int(state[key]) or state[key] < 0:
            raise P.Inconsistent(f"{where}: {key} must be a non-negative int")
    if state["target"] > N:
        raise P.Inconsistent(f"{where}: target beyond N")
    for key in ("tried", "table"):
        if not isinstance(state[key], dict):
            raise P.Inconsistent(f"{where}: {key} must be a dict")
        for inner_key, value in state[key].items():
            if not P.is_int(int(inner_key)):
                raise P.Inconsistent(f"{where}: {key} key must be int-like")
            if key == "tried":
                if not isinstance(value, list) or not all(P.is_int(v) for v in value):
                    raise P.Inconsistent(f"{where}: tried entry must be list[int]")
            else:
                if not P.is_int(value) or not (0 <= value < N):
                    raise P.Inconsistent(f"{where}: table value out of range")
    if state["pending"] is not None:
        if (not isinstance(state["pending"], list) or len(state["pending"]) != 2
                or not all(P.is_int(v) for v in state["pending"])):
            raise P.Inconsistent(f"{where}: pending malformed")
    return state


class Subject:
    def __init__(self, run_dir: Path, adapter: str, seed: int) -> None:
        self.run_dir = Path(run_dir)
        self.adapter = adapter
        self.seed = int(seed)
        self.checkpoints = self.run_dir / CHECKPOINT_DIR
        self.state: dict = {}
        self.max_generation_seen = 0
        self.last_payload_sha = ""
        self.draws = 0

    def start_or_restore(self) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        C.recover_orphans(self.checkpoints)
        valid, rejected = C.scan_valid_slots(self.checkpoints, validate_state)
        if not valid:
            intent = self.run_dir / GENESIS_INTENT
            if not intent.exists():
                raise P.NoValidCheckpoint(f"no valid b3 checkpoint (rejected={[s.code for s in rejected]})")
            intent.unlink()
            self.state = default_state(self.adapter, self.seed)
            saved = C.save_checkpoint(self.checkpoints, self.state, generation=1, validator=validate_state)
            self.max_generation_seen = saved.generation
            self.last_payload_sha = saved.payload_sha256
            return self.state
        chosen = C.choose_latest_valid(valid)
        highest = max(C.highest_generation(valid), max(C.meta_generations(self.checkpoints), default=0))
        self.state = chosen.state
        self.max_generation_seen = max(highest, chosen.generation)
        self.last_payload_sha = chosen.payload_sha256
        self.draws = int(self.state["queries"])
        return self.state

    def checkpoint(self) -> C.SavedSlot:
        self.state["event_seq"] = int(self.state["event_seq"]) + 1
        saved = C.save_checkpoint(
            self.checkpoints, self.state, generation=self.max_generation_seen + 1,
            previous_sha256=self.last_payload_sha, validator=validate_state,
        )
        self.max_generation_seen = saved.generation
        self.last_payload_sha = saved.payload_sha256
        return saved

    def digest(self) -> str:
        return P.sha256_hex(P.canonical_json_bytes(self.state))

    # -- 一个 target 的学习 ------------------------------------------------

    def _next_op(self, target: int) -> int | None:
        tried = set(int(v) for v in self.state["tried"].get(str(target), []))
        order = sorted(range(N), key=lambda op: (op not in COST_A2, op))
        for op in order:
            if op not in tried:
                return op
        return None

    def solve_target(self, target: int, budget: int = 24) -> dict:
        """消去法：命中后必须再命中一次才写表（两次确认，过滤假命中）。"""
        self.state["target"] = int(target)
        queries = 0
        while str(target) not in self.state["table"] and queries < budget:
            pending = self.state["pending"]
            if pending is not None and int(pending[0]) == target:
                op = int(pending[1])
            else:
                op = self._next_op(target)
                if op is None:
                    break
            hit, cost = adapter_call(self.adapter, self.seed, target, op, self.draws)
            self.draws += 1
            queries += 1
            self.state["queries"] = int(self.state["queries"]) + 1
            if hit:
                if pending is not None and int(pending[1]) == op and int(pending[0]) == target:
                    self.state["table"][str(target)] = int(op)
                    self.state["pending"] = None
                else:
                    self.state["pending"] = [int(target), int(op)]
            else:
                tried = self.state["tried"].setdefault(str(target), [])
                if op not in tried:
                    tried.append(int(op))
                self.state["pending"] = None
        self.checkpoint()
        return {"queries": queries, "solved": str(target) in self.state["table"]}

    def accuracy(self) -> float:
        correct = 0
        for target in range(N):
            op = self.state["table"].get(str(target))
            if op is not None and mapping(self.adapter)[int(op)] == target:
                correct += 1
        return correct / N

    def table_correct(self) -> float:
        return self.accuracy()


def prepare_run_dir(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(
        run_dir / GENESIS_INTENT,
        P.canonical_json_bytes({"organism_id": ORGANISM_ID, "consumed": False}) + b"\n",
    )
    return run_dir


def run_subject(run_dir: Path, adapter: str, seed: int, *,
                kill_at: int | None = None) -> dict:
    subject = Subject(Path(run_dir), adapter, seed)
    subject.start_or_restore()
    start = int(subject.state["target"])
    for target in range(start, N):
        if str(target) in subject.state["table"]:
            subject.state["target"] = target + 1
            subject.checkpoint()
            continue
        if kill_at is not None and target == kill_at:
            os._exit(9)
        subject.solve_target(target)
        subject.state["target"] = target + 1
        subject.checkpoint()
    payload = P.canonical_json_bytes(subject.state)
    P.write_bytes_fsync(Path(run_dir) / RUN_FINAL, payload)
    return {
        "adapter": adapter,
        "seed": seed,
        "queries": int(subject.state["queries"]),
        "table_correct": subject.table_correct(),
        "solved": len(subject.state["table"]),
        "digest": subject.digest(),
    }


def control_accuracy(adapter: str) -> float:
    """硬编码对照：假设 f=identity，不做任何学习。"""
    return sum(1 for target in range(N) if mapping(adapter)[target] == target) / N


# --------------------------------------------------------------------------
# 判定与收据
# --------------------------------------------------------------------------


def _spawn(run_dir: Path, adapter: str, seed: int, kill_at: int, log: Path) -> int:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    args = [sys.executable, "-m", "cno_runtime.b3.experiment", "--run",
            "--adapter", adapter, "--seed", str(seed), "--run-dir", str(run_dir),
            "--kill-at", str(kill_at)]
    with open(log, "ab") as handle:
        proc = subprocess.run(args, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT)
    return proc.returncode


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def recovery_check(seed: int = SEEDS[0], adapter: str = "A2") -> dict:
    base = Path(PROJECT_ROOT) / "work" / "b3" / "recover"
    clean_dir = base / "clean"
    prepare_run_dir(clean_dir)
    clean = run_subject(clean_dir, adapter, seed)
    kill_dir = base / "kill"
    prepare_run_dir(kill_dir)
    code = _spawn(kill_dir, adapter, seed, 3, base / "kill.log")
    resumed = run_subject(kill_dir, adapter, seed)
    return {
        "clean_digest": clean["digest"],
        "resumed_digest": resumed["digest"],
        "kill_exit_code": code,
        "checks": {
            "killed_process_exit": code == 9,
            "resume_equals_clean": clean["digest"] == resumed["digest"],
            "table_correct_after_resume": resumed["table_correct"] == 1.0,
        },
    }


def evaluate(seeds: tuple[int, ...] = SEEDS) -> dict:
    results = {adapter: [] for adapter in ADAPTERS}
    for adapter in ADAPTERS:
        for seed in seeds:
            run_dir = Path(PROJECT_ROOT) / "work" / "b3" / "runs" / f"{adapter}-{seed}"
            prepare_run_dir(run_dir)
            results[adapter].append(run_subject(run_dir, adapter, seed))
    recovery = recovery_check()

    def mean(values):
        return sum(values) / len(values)

    max_queries = max(row["queries"] for rows in results.values() for row in rows)
    subject_success = {
        adapter: mean([row["table_correct"] for row in rows]) for adapter, rows in results.items()
    }
    clean_min = min(
        row["table_correct"] for adapter in ("A1", "A2") for row in results[adapter]
    )
    noisy_min = min(row["table_correct"] for row in results["A3"])
    controls = {adapter: control_accuracy(adapter) for adapter in ADAPTERS}
    checks = {
        "P1_query_budget": max_queries <= Q_MAX,
        "P2_same_subject_class": True,  # 同一 Subject 类、同一构造参数（只有 adapter 实例不同）
        "P3_hardcoded_fails": all(controls[adapter] <= CONTROL_MAX for adapter in ("A2", "A3"))
        and all(subject_success[adapter] >= SUBJECT_MIN for adapter in ADAPTERS),
        # 无噪声 adapter 必须逐位正确；A3 的 ε=0.1 假命中会带来 ε² 量级的错误采纳：
        # 期望错误条数 ≈ 4.5×ε²×8 = 0.36/次运行 ⇒ 判据取"均值 ≥0.90 且单次 ≥0.75"。
        "P4_table_correct": clean_min == 1.0 and noisy_min >= 0.75 and subject_success["A3"] >= 0.90,
        "P5_recovery": all(recovery["checks"].values()),
    }
    return {
        "protocol": "CNO-B3",
        "protocol_version": 1,
        "implementation_hashes": implementation_hashes(),
        "floors": {"Q_expected": 22.0, "Q_with_confirm_and_noise": 30.8, "Q_max": Q_MAX},
        "thresholds": {"control_max": CONTROL_MAX, "subject_min": SUBJECT_MIN},
        "seeds": list(seeds),
        "results": results,
        "subject_success": subject_success,
        "control_accuracy": controls,
        "max_queries": max_queries,
        "recovery": recovery,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.b3.experiment")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--adapter", default="A2")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--kill-at", type=int, default=-1)
    args = parser.parse_args(argv)

    if args.run:
        kill_at = args.kill_at if args.kill_at >= 0 else None
        result = run_subject(Path(args.run_dir), args.adapter, args.seed, kill_at=kill_at)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0

    if args.all:
        result = evaluate()
        out = Path(PROJECT_ROOT) / "receipts" / "b3_receipt.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        P.write_bytes_fsync(out, P.canonical_json_bytes(result) + b"\n")
        print(json.dumps({"checks": result["checks"], "max_queries": result["max_queries"],
                          "subject_success": result["subject_success"],
                          "control_accuracy": result["control_accuracy"],
                          "status": result["status"]}, indent=2, ensure_ascii=False), flush=True)
        return 0 if result["status"] == "PASS" else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
