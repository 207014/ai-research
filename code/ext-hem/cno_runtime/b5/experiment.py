"""B5 需求驱动：需求/验收/反馈/拒绝进入事件流。

规格：`docs/B3-B5-理论关卡.md`（B5 段）。

```text
事件流：DEMAND(ctx, deadline) -> SUBMIT(route) -> VERDICT(accept|reject, reason)
验收器：隐藏测试（训练未出现的 8 个情境）+ 重启幂等
拒绝必须改变状态：回滚该情境的策略后重新学习，再提交
对照：只重试（不回滚）⇒ 修复率为 0；写死可见答案 ⇒ 隐藏测试验收率 ≈ 1/8
```

引理 B5.1：拒绝后回滚再学，采纳正确 k 的概率 = 100/107 = 0.9346；只重试则恒为 0。
引理 B5.2：写死可见答案对未见情境没有任何信息，验收率上界 = 1/8 = 0.125。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from ..b2 import world as W

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WORK_ROOT = PROJECT_ROOT / "work" / "b5"
RECEIPT = PROJECT_ROOT / "receipts" / "b5_receipt.json"

SCHEMA = "cno-b5/v1"
ORGANISM_ID = "cno-b5-0001"
STATE_KEYS = ("schema", "organism_id", "event_seq", "seed", "table", "verdicts", "attempts",
              "demand_index")
GENESIS_INTENT = "b5_genesis.json"
CHECKPOINT_DIR = "b5_checkpoints"
RUN_FINAL = "b5_final_state.json"

VISIBLE = W.TRAIN_CONTEXTS
HIDDEN = W.HOLDOUT_CONTEXTS
MAX_ATTEMPTS = 3
SEEDS = (20261140, 20261141, 20261142)
ACCEPT_TAU = 0.75
FIX_TAU = 0.90
RETRY_ONLY_TAU = 0.30
HARDCODE_TAU = 0.20


FILES = ("cno_runtime/b5/experiment.py", "cno_runtime/b2/world.py", "cno_runtime/checkpoint.py", "cno_runtime/protocol.py")

def implementation_hashes() -> dict:
    import hashlib as _h
    from pathlib import Path as _P
    root = _P(__file__).resolve().parent.parent.parent
    return {rel: _h.sha256((root / rel).read_bytes()).hexdigest() for rel in FILES}

def default_state(seed: int) -> dict:
    return {
        "schema": SCHEMA,
        "organism_id": ORGANISM_ID,
        "event_seq": 0,
        "seed": int(seed),
        "table": {},
        "verdicts": [],
        "attempts": 0,
        "demand_index": 0,
    }


def validate_state(state, where: str = "b5_state") -> dict:
    if not isinstance(state, dict):
        raise P.Inconsistent(f"{where}: not a dict")
    if state.get("schema") != SCHEMA:
        raise P.SchemaIncompatible(f"{where}: schema {state.get('schema')!r}")
    if set(state.keys()) != set(STATE_KEYS) or len(state) != len(STATE_KEYS):
        raise P.Inconsistent(f"{where}: keyset mismatch")
    for key in ("event_seq", "seed", "attempts", "demand_index"):
        if not P.is_int(state[key]) or state[key] < 0:
            raise P.Inconsistent(f"{where}: {key} must be a non-negative int")
    if not isinstance(state["table"], dict):
        raise P.Inconsistent(f"{where}: table must be a dict")
    for context_key, value in state["table"].items():
        if not P.is_int(value) or not (0 <= value < 8):
            raise P.Inconsistent(f"{where}: table value out of range")
    if not isinstance(state["verdicts"], list):
        raise P.Inconsistent(f"{where}: verdicts must be a list")
    for item in state["verdicts"]:
        if not isinstance(item, list) or len(item) != 4:
            raise P.Inconsistent(f"{where}: verdict malformed")
        if not all(P.is_int(value) for value in item):
            raise P.Inconsistent(f"{where}: verdict fields must be ints")
    return state


class Agent:
    def __init__(self, run_dir: Path, seed: int, mode: str = "learn") -> None:
        self.run_dir = Path(run_dir)
        self.seed = int(seed)
        self.mode = mode  # learn / retry_only / hardcoded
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
                raise P.NoValidCheckpoint(f"no valid b5 checkpoint (rejected={[s.code for s in rejected]})")
            intent.unlink()
            self.state = default_state(self.seed)
            saved = C.save_checkpoint(self.checkpoints, self.state, generation=1, validator=validate_state)
            self.max_generation_seen = saved.generation
            self.last_payload_sha = saved.payload_sha256
            return self.state
        chosen = C.choose_latest_valid(valid)
        self.state = chosen.state
        self.max_generation_seen = max(
            C.highest_generation(valid), chosen.generation, max(C.meta_generations(self.checkpoints), default=0)
        )
        self.last_payload_sha = chosen.payload_sha256
        self.draws = int(self.state["attempts"])
        return self.state

    def checkpoint(self) -> None:
        self.state["event_seq"] = int(self.state["event_seq"]) + 1
        saved = C.save_checkpoint(
            self.checkpoints, self.state, generation=self.max_generation_seen + 1,
            previous_sha256=self.last_payload_sha, validator=validate_state,
        )
        self.max_generation_seen = saved.generation
        self.last_payload_sha = saved.payload_sha256

    def digest(self) -> str:
        return P.sha256_hex(P.canonical_json_bytes(self.state))

    # -- 学习与提交 -------------------------------------------------------

    def learn_context(self, context: int, budget: int = 24) -> int | None:
        tried: list[int] = []
        accepts = 0
        pending = None
        for _ in range(budget):
            if pending is not None:
                pair = pending
            else:
                candidates = [code for code in range(W.ROUTE_COUNT) if code not in tried]
                if not candidates:
                    return None
                candidates.sort(key=lambda code: (W.route_cost(code), W.interleave(code)))
                pair = W.decode_pair(candidates[0])
            code = W.pair_code(*pair)
            hit = W.accepts(self.seed, self.draws, context, *pair)
            self.draws += 1
            self.state["attempts"] = int(self.state["attempts"]) + 1
            if hit:
                accepts += 1
                if accepts >= 2:
                    return (pair[1] - pair[0]) % 8
                pending = pair
            else:
                tried.append(code)
                pending = None
                accepts = 0
        return None

    def submit(self, context: int):
        k = self.state["table"].get(str(int(context)))
        if k is None:
            return 0, 0  # 猜测（什么都没学到时的默认提交）
        return 0, int(k) % 8

    def record(self, demand: int, attempt: int, context: int, accepted: bool) -> bool:
        key = [int(demand), int(attempt), int(context), 1 if accepted else 0]
        if key in self.state["verdicts"]:
            return False
        self.state["verdicts"].append(key)
        return True

    def reject(self, context: int) -> None:
        self.state["table"].pop(str(int(context)), None)


def prepare_run_dir(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(run_dir / GENESIS_INTENT,
                        P.canonical_json_bytes({"organism_id": ORGANISM_ID, "consumed": False}) + b"\n")
    return run_dir


def run_demands(run_dir: Path, seed: int, mode: str = "learn", *,
                kill_at: int | None = None) -> dict:
    run_dir = Path(run_dir)
    agent = Agent(run_dir, seed, mode)
    agent.start_or_restore()
    if mode == "hardcoded":
        for context in VISIBLE:
            agent.state["table"][str(int(context))] = W.key(int(context))

    accepted_demands = 0
    first_attempt_accepted = 0
    rejected_demands = 0
    fixed = 0
    for demand, context in enumerate(HIDDEN):
        if demand < int(agent.state["demand_index"]):
            continue
        if kill_at is not None and demand == kill_at:
            os._exit(9)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            route = agent.submit(context)
            ok = W.is_true(context, route[0], route[1])
            agent.record(demand, attempt, context, ok)
            if ok:
                break
            if mode == "learn":
                learned = agent.learn_context(context)
                if learned is not None:
                    agent.state["table"][str(int(context))] = int(learned)
            # retry_only / hardcoded：不修改状态，直接重试
        agent.state["demand_index"] = demand + 1
        agent.checkpoint()

    # 指标从事件流汇总（恢复安全：不依赖本次进程处理了多少个需求）
    accepted_ids = {item[0] for item in agent.state["verdicts"] if item[3] == 1}
    rejected_ids = {item[0] for item in agent.state["verdicts"] if item[3] == 0}
    first_ok_ids = {item[0] for item in agent.state["verdicts"] if item[1] == 1 and item[3] == 1}
    fixed_ids = accepted_ids & rejected_ids
    total = len(HIDDEN)
    accepted_demands = len(accepted_ids)
    first_attempt_accepted = len(first_ok_ids)
    rejected_demands = len(rejected_ids)
    fixed = len(fixed_ids)

    payload = P.canonical_json_bytes(agent.state)
    P.write_bytes_fsync(run_dir / RUN_FINAL, payload)
    total = len(HIDDEN)
    attempts_rejected = sum(1 for item in agent.state["verdicts"] if item[3] == 0)
    return {
        "seed": seed,
        "mode": mode,
        "acceptance": accepted_demands / total,
        "first_attempt_acceptance": first_attempt_accepted / total,
        "fix_rate": (fixed / rejected_demands) if rejected_demands else 1.0,
        "rejected_attempts": attempts_rejected,
        "verdicts": len(agent.state["verdicts"]),
        "unique_verdicts": len({tuple(item) for item in agent.state["verdicts"]}),
        "digest": agent.digest(),
    }


def _spawn(run_dir: Path, seed: int, kill_at: int, log: Path) -> int:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    args = [sys.executable, "-m", "cno_runtime.b5.experiment", "--run",
            "--seed", str(seed), "--run-dir", str(run_dir), "--kill-at", str(kill_at)]
    with open(log, "ab") as handle:
        proc = subprocess.run(args, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT)
    return proc.returncode


def restart_check(seed: int = SEEDS[0]) -> dict:
    base = WORK_ROOT / "restart"
    clean_dir = base / "clean"
    prepare_run_dir(clean_dir)
    clean = run_demands(clean_dir, seed, "learn")
    kill_dir = base / "kill"
    prepare_run_dir(kill_dir)
    code = _spawn(kill_dir, seed, 3, base / "kill.log")
    resumed = run_demands(kill_dir, seed, "learn")
    return {
        "kill_exit_code": code,
        "clean_digest": clean["digest"],
        "resumed_digest": resumed["digest"],
        "checks": {
            "killed_process_exit": code == 9,
            "resume_equals_clean": clean["digest"] == resumed["digest"],
            "no_duplicate_verdicts": resumed["verdicts"] == resumed["unique_verdicts"],
            "acceptance_preserved": abs(resumed["acceptance"] - clean["acceptance"]) < 1e-12,
        },
    }


def evaluate(seeds: tuple[int, ...] = SEEDS) -> dict:
    rows = []
    for seed in seeds:
        learn_dir = WORK_ROOT / "runs" / f"learn-{seed}"
        prepare_run_dir(learn_dir)
        learn = run_demands(learn_dir, seed, "learn")
        retry_dir = WORK_ROOT / "runs" / f"retry-{seed}"
        prepare_run_dir(retry_dir)
        retry = run_demands(retry_dir, seed, "retry_only")
        hard_dir = WORK_ROOT / "runs" / f"hard-{seed}"
        prepare_run_dir(hard_dir)
        hard = run_demands(hard_dir, seed, "hardcoded")
        rows.append({"seed": seed, "learn": learn, "retry_only": retry, "hardcoded": hard})
    restart = restart_check()

    def mean(values):
        return sum(values) / len(values)

    acceptance = mean([row["learn"]["acceptance"] for row in rows])
    fix = mean([row["learn"]["fix_rate"] for row in rows])
    retry_fix = mean([row["retry_only"]["fix_rate"] for row in rows])
    hard_accept = mean([row["hardcoded"]["acceptance"] for row in rows])
    checks = {
        "P1_hidden_acceptance": acceptance >= ACCEPT_TAU,
        "P2_fix_rate": fix >= FIX_TAU,
        "P3_retry_only_control": retry_fix <= RETRY_ONLY_TAU,
        "P4_hardcoded_control": hard_accept <= HARDCODE_TAU,
        "P5_restart_idempotent": all(restart["checks"].values()),
    }
    return {
        "protocol": "CNO-B5",
        "protocol_version": 1,
        "implementation_hashes": implementation_hashes(),
        "floors": {"p_correct_after_rollback": 100.0 / 107.0, "p_retry_only": 0.0,
                   "p_hardcoded_hidden": 1.0 / 8.0},
        "thresholds": {"accept": ACCEPT_TAU, "fix": FIX_TAU,
                       "retry_only_max": RETRY_ONLY_TAU, "hardcoded_max": HARDCODE_TAU},
        "rows": rows,
        "acceptance": acceptance,
        "fix_rate": fix,
        "retry_only_fix_rate": retry_fix,
        "hardcoded_acceptance": hard_accept,
        "restart": restart,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.b5.experiment")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--kill-at", type=int, default=-1)
    args = parser.parse_args(argv)

    if args.run:
        result = run_demands(Path(args.run_dir), args.seed, "learn",
                             kill_at=(args.kill_at if args.kill_at >= 0 else None))
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0

    if args.all:
        result = evaluate()
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        P.write_bytes_fsync(RECEIPT, P.canonical_json_bytes(result) + b"\n")
        print(json.dumps({"checks": result["checks"], "acceptance": result["acceptance"],
                          "fix_rate": result["fix_rate"],
                          "retry_only_fix_rate": result["retry_only_fix_rate"],
                          "hardcoded_acceptance": result["hardcoded_acceptance"],
                          "status": result["status"]}, indent=2, ensure_ascii=False), flush=True)
        return 0 if result["status"] == "PASS" else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
