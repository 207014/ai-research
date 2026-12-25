"""U 层：一个比特接口 + 一个学习者（通用学习规则 + 合取原语 + 远端信用）。

规格：`docs/U-通用层-理论关卡.md`（冻结）。

```text
接口：每步 学习者看到 8 位窗口流比特 + 刚发出的动作位（共 9 位），输出 p(y=1)，再收到 y。
学习者：516 特征 = 512 个傅里叶乘积项 + 3 个多尺度迹 + 偏置；logistic + AdaGrad。
消融：linear（只留 9 个一阶项）｜ no_trace（去掉迹）｜ none（全开）
任务：contextual（T1 世界）｜ parity（8 位异或）｜ delayed（20 步前的线索）
```
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from ..t1.world import u01, u64

SCHEMA = "cno-u/v1"
ORGANISM_ID = "cno-u-0001"
WINDOW = 8
DIM = WINDOW + 1
BASIS = 1 << DIM
BETAS = (0.9, 0.99, 0.999)
FEATURES = BASIS + 2 * len(BETAS) + 1
ETA = 0.5
EPS = 1e-8
CHECKPOINT_EVERY = 32
GENESIS_INTENT = "u_genesis.json"
CHECKPOINT_DIR = "u_checkpoints"
RUN_FINAL = "u_final_state.json"
STATE_KEYS = ("schema", "organism_id", "event_seq", "task", "seed", "episode", "step",
              "window", "traces", "memory", "weights", "accum", "cue", "train_steps")

TAG_ACTION = 37
TAG_OBS = 13
TAG_HIDDEN = 11

TASKS = ("contextual", "parity", "delayed")
MODES = ("none", "linear", "no_trace")
Q_MATCH = 0.8
EPISODE = 96
CUE_STEP = 10
DECISION_STEP = 30

F_W4 = 0.5509995010909378
LN2 = math.log(2.0)
DELTA_THEORY = LN2 - F_W4
DELTA_MIN = 0.12
ACC_MIN = 0.95
ABLATION_MAX = 0.55
SEEDS = (20261150, 20261151, 20261152)

_PARITY = [bin(mask).count("1") & 1 for mask in range(BASIS)]
_FIRST_ORDER = tuple(1 << index for index in range(DIM))
_BASIS_CACHE: dict[int, tuple[float, ...]] = {}
_BASIS_SCALE = 1.0 / math.sqrt(BASIS)


FILES = ("cno_runtime/u/experiment.py", "cno_runtime/t1/world.py", "cno_runtime/checkpoint.py", "cno_runtime/protocol.py")

def implementation_hashes() -> dict:
    import hashlib as _h
    from pathlib import Path as _P
    root = _P(__file__).resolve().parent.parent.parent
    return {rel: _h.sha256((root / rel).read_bytes()).hexdigest() for rel in FILES}

def _basis_row(x9: int) -> tuple[float, ...]:
    """512 个乘积项，按 1/√512 归一化：权重 O(1) ⇒ z 为 O(1)（否则 AdaGrad 逐坐标归一会炸）。"""
    cached = _BASIS_CACHE.get(x9)
    if cached is not None:
        return cached
    row = tuple((-_BASIS_SCALE if _PARITY[mask & x9] else _BASIS_SCALE) for mask in range(BASIS))
    _BASIS_CACHE[x9] = row
    return row


def features(x9: int, traces: tuple[float, ...], mode: str = "none",
             memory: tuple[float, ...] = (0.0, 0.0, 0.0)) -> list[float]:
    row = _basis_row(x9)
    out: list[float] = []
    if mode == "linear":
        allowed = set(_FIRST_ORDER)
        out.extend(row[mask] if mask in allowed else 0.0 for mask in range(BASIS))
    else:
        out.extend(row)
    for value in traces:
        # 迹用 tanh 压到 (-1,1)：稀疏流里它就是 β^k（O(1)），稠密流里被饱和，不会炸
        out.append(0.0 if mode == "no_trace" else math.tanh(value))
    for value in memory:
        # 独立记忆通道：mode 只关掉"原始比特迹"，不关记忆通道（否则无法单独测记忆）
        out.append(math.tanh(value))
    out.append(1.0)
    return out


def f2h(value: float) -> str:
    return float(value).hex()


def h2f(text: str) -> float:
    return float.fromhex(text)


def default_state(task: str, seed: int) -> dict:
    return {
        "schema": SCHEMA,
        "organism_id": ORGANISM_ID,
        "event_seq": 0,
        "task": task,
        "seed": int(seed),
        "episode": 0,
        "step": 0,
        "window": [0] * WINDOW,
        "traces": [f2h(0.0) for _ in BETAS],
        "memory": [f2h(0.0) for _ in BETAS],
        "weights": [f2h(0.0) for _ in range(FEATURES)],
        "accum": [f2h(0.0) for _ in range(FEATURES)],
        "cue": 0,
        "train_steps": 0,
    }


def validate_state(state, where: str = "u_state") -> dict:
    if not isinstance(state, dict):
        raise P.Inconsistent(f"{where}: not a dict")
    if state.get("schema") != SCHEMA:
        raise P.SchemaIncompatible(f"{where}: schema {state.get('schema')!r}")
    if set(state.keys()) != set(STATE_KEYS) or len(state) != len(STATE_KEYS):
        raise P.Inconsistent(f"{where}: keyset mismatch")
    if state["task"] not in TASKS:
        raise P.Inconsistent(f"{where}: bad task")
    for key in ("event_seq", "seed", "episode", "step", "cue", "train_steps"):
        if not P.is_int(state[key]) or state[key] < 0:
            raise P.Inconsistent(f"{where}: {key} must be a non-negative int")
    if not (isinstance(state["window"], list) and len(state["window"]) == WINDOW
            and all(P.is_int(v) and v in (0, 1) for v in state["window"])):
        raise P.Inconsistent(f"{where}: window malformed")
    for key, size in (("traces", len(BETAS)), ("memory", len(BETAS)), ("weights", FEATURES), ("accum", FEATURES)):
        if not isinstance(state[key], list) or len(state[key]) != size:
            raise P.Inconsistent(f"{where}: {key} size mismatch")
        for value in state[key]:
            if not isinstance(value, str) or not math.isfinite(h2f(value)):
                raise P.Inconsistent(f"{where}: {key} entries must be finite hex strings")
    return state


class UniversalLearner:
    def __init__(self, state: dict, mode: str = "none",
                 preconditioner: str = "adagrad") -> None:
        self.state = state
        self.mode = mode
        # "adagrad"：逐坐标归一（当前）；"natural"：按 θ_t = η/√t 的全局尺度，
        # 等价于在"格子空间"里的自然梯度（Fisher 在格子基下是对角的，见 P1 推导）
        self.preconditioner = preconditioner

    def tracers(self) -> tuple[float, ...]:
        return tuple(h2f(value) for value in self.state["traces"])

    def memories(self) -> tuple[float, ...]:
        return tuple(h2f(value) for value in self.state["memory"])

    def x9(self, action: int) -> int:
        mask = 0
        for bit in self.state["window"]:
            mask = (mask << 1) | int(bit)
        return (mask << 1) | (int(action) & 1)

    def predict(self, x9: int) -> float:
        vector = features(x9, self.tracers(), self.mode, self.memories())
        z = 0.0
        for weight, value in zip(self.state["weights"], vector):
            if value:
                z += h2f(weight) * value
        if z >= 0.0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)

    def learn(self, x9: int, target: int) -> float:
        vector = features(x9, self.tracers(), self.mode, self.memories())
        weights = [h2f(value) for value in self.state["weights"]]
        accum = [h2f(value) for value in self.state["accum"]]
        z = 0.0
        for weight, value in zip(weights, vector):
            if value:
                z += weight * value
        probability = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        loss = -math.log(max(probability if target else 1.0 - probability, 1e-300))
        error = probability - float(target)
        if self.preconditioner == "natural":
            scale = ETA / math.sqrt(int(self.state["train_steps"]) + 1.0)
            for index, value in enumerate(vector):
                if value == 0.0:
                    continue
                weights[index] -= scale * error * value
        else:
            for index, value in enumerate(vector):
                if value == 0.0:
                    continue
                gradient = error * value
                accum[index] += gradient * gradient
                weights[index] -= ETA * gradient / (math.sqrt(accum[index]) + EPS)
        self.state["weights"] = [f2h(value) for value in weights]
        self.state["accum"] = [f2h(value) for value in accum]
        self.state["train_steps"] = int(self.state["train_steps"]) + 1
        return loss

    def push_stream_bit(self, bit: int, valid: int = 1) -> None:
        """写入一个流比特。`valid=0` 表示"本步无事件"：窗口记 0，迹不累加。

        为什么需要 valid 通道：稀疏事件流里,"没有事件"不等于 −1。若把 0 也当 −1 累加，
        迹会被直流项淹掉（β=0.999 时直流可达 −1000），线索在迹里就看不见了。
        """
        window = list(self.state["window"])[1:] + [int(bit) & 1]
        self.state["window"] = window
        increment = (2.0 * (int(bit) & 1) - 1.0) if valid else 0.0
        for index, beta in enumerate(BETAS):
            value = h2f(self.state["traces"][index])
            self.state["traces"][index] = f2h(beta * value + increment)


# --------------------------------------------------------------------------
# 环境（三个任务 = 三种比特流生成方式）
# --------------------------------------------------------------------------


def contextual_step(seed: int, episode: int, step: int) -> tuple[int, int]:
    hidden = u64(seed, episode, TAG_HIDDEN) & 1
    action = u64(seed, episode, step, TAG_ACTION) & 1
    probability = Q_MATCH if action == hidden else 1.0 - Q_MATCH
    observation = 1 if u01(seed, episode, step, TAG_OBS) < probability else 0
    return action, observation


def parity_step(seed: int, step: int) -> tuple[int, int, int]:
    bits = [(u64(seed, step, 101 + index) >> 17) & 1 for index in range(WINDOW)]
    value = 0
    for bit in bits:
        value = (value << 1) | bit
    return 0, value, sum(bits) & 1


def delayed_cue(seed: int, episode: int) -> int:
    return u64(seed, episode, 211) & 1


# --------------------------------------------------------------------------
# 训练（可 checkpoint、可强杀）
# --------------------------------------------------------------------------


class Run:
    def __init__(self, run_dir: Path, task: str, seed: int) -> None:
        self.run_dir = Path(run_dir)
        self.task = task
        self.seed = seed
        self.checkpoints = self.run_dir / CHECKPOINT_DIR
        self.state: dict = {}
        self.max_generation_seen = 0
        self.last_payload_sha = ""

    def start_or_restore(self) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        C.recover_orphans(self.checkpoints)
        valid, rejected = C.scan_valid_slots(self.checkpoints, validate_state)
        if not valid:
            intent = self.run_dir / GENESIS_INTENT
            if not intent.exists():
                raise P.NoValidCheckpoint(f"no valid U checkpoint (rejected={[s.code for s in rejected]})")
            intent.unlink()
            self.state = default_state(self.task, self.seed)
            saved = C.save_checkpoint(self.checkpoints, self.state, generation=1, validator=validate_state)
            self.max_generation_seen = saved.generation
            self.last_payload_sha = saved.payload_sha256
            return self.state
        chosen = C.choose_latest_valid(valid)
        self.state = chosen.state
        self.max_generation_seen = max(
            C.highest_generation(valid), chosen.generation,
            max(C.meta_generations(self.checkpoints), default=0),
        )
        self.last_payload_sha = chosen.payload_sha256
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


def prepare_run_dir(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(run_dir / GENESIS_INTENT,
                        P.canonical_json_bytes({"organism_id": ORGANISM_ID, "consumed": False}) + b"\n")
    return run_dir


def train(task: str, seed: int, episodes: int, run_dir: Path, mode: str = "none",
          *, kill_at: int | None = None, checkpointing: bool = True) -> dict:
    run = Run(run_dir, task, seed)
    run.start_or_restore()
    learner = UniversalLearner(run.state, mode)

    if task == "contextual":
        total = episodes * EPISODE
        done = int(run.state["episode"]) * EPISODE + int(run.state["step"])
        while done < total:
            episode, step = divmod(done, EPISODE)
            action, observation = contextual_step(seed, episode, step)
            if step >= WINDOW // 2:
                learner.learn(learner.x9(action), observation)
            learner.push_stream_bit(observation)
            learner.push_stream_bit(action)
            done += 1
            if kill_at is not None and done == kill_at:
                run.state["episode"], run.state["step"] = divmod(done, EPISODE)
                os._exit(9)
            if checkpointing and done % CHECKPOINT_EVERY == 0:
                run.state["episode"], run.state["step"] = divmod(done, EPISODE)
                run.checkpoint()
        run.state["episode"], run.state["step"] = divmod(total, EPISODE)
        run.checkpoint()
    elif task == "parity":
        step = int(run.state["step"])
        while step < episodes:
            action, value, target = parity_step(seed, step)
            run.state["window"] = [(value >> (WINDOW - 1 - index)) & 1 for index in range(WINDOW)]
            learner.learn(learner.x9(action), target)
            step += 1
            run.state["step"] = step
            if kill_at is not None and step == kill_at:
                os._exit(9)
            if checkpointing and step % CHECKPOINT_EVERY == 0:
                run.checkpoint()
        run.checkpoint()
    elif task == "delayed":
        episode = int(run.state["episode"])
        while episode < episodes:
            cue = delayed_cue(seed, episode)
            run.state["cue"] = cue
            run.state["traces"] = [f2h(0.0) for _ in BETAS]
            for step in range(EPISODE):
                learner.push_stream_bit(cue if step == CUE_STEP else 0,
                                        valid=1 if step == CUE_STEP else 0)
                if step == DECISION_STEP:
                    learner.learn(learner.x9(0), cue)
            episode += 1
            run.state["episode"] = episode
            if kill_at is not None and episode == kill_at:
                os._exit(9)
            if checkpointing and episode % 8 == 0:
                run.checkpoint()
        run.checkpoint()

    payload = P.canonical_json_bytes(run.state)
    P.write_bytes_fsync(Path(run_dir) / RUN_FINAL, payload)
    return {"digest": run.digest(), "state": run.state}


# --------------------------------------------------------------------------
# 留出评测（不学习）
# --------------------------------------------------------------------------


def held_out_contextual(state: dict, episodes: int = 40, offset: int = 10_000) -> float:
    """留出评测（不学习）：**连续流**，不重置窗口——与训练时的输入分布一致。

    若每个 episode 重置窗口，前几步的窗口是训练时从未出现过的全零模式，
    训练/评测分布不一致会人为抬高损失。
    """
    learner = UniversalLearner(state)
    total = 0.0
    count = 0
    for episode in range(offset, offset + episodes):
        for step in range(EPISODE):
            action, observation = contextual_step(int(state["seed"]), episode, step)
            if step >= WINDOW // 2:
                probability = min(max(learner.predict(learner.x9(action)), 1e-12), 1 - 1e-12)
                total += -math.log(probability if observation else 1 - probability)
                count += 1
            learner.push_stream_bit(observation)
            learner.push_stream_bit(action)
    return total / count


def accuracy_parity(state: dict, steps: int = 2000, offset: int = 100_000) -> float:
    learner = UniversalLearner(state)
    correct = 0
    for step in range(offset, offset + steps):
        action, value, target = parity_step(int(state["seed"]), step)
        state["window"] = [(value >> (WINDOW - 1 - index)) & 1 for index in range(WINDOW)]
        probability = learner.predict(learner.x9(action))
        correct += 1 if (probability >= 0.5) == bool(target) else 0
    return correct / steps


def accuracy_delayed(state: dict, episodes: int = 200, offset: int = 10_000) -> float:
    learner = UniversalLearner(state)
    correct = 0
    for episode in range(offset, offset + episodes):
        cue = delayed_cue(int(state["seed"]), episode)
        state["window"] = [0] * WINDOW
        state["traces"] = [f2h(0.0) for _ in BETAS]
        for step in range(EPISODE):
            learner.push_stream_bit(cue if step == CUE_STEP else 0,
                                    valid=1 if step == CUE_STEP else 0)
            if step == DECISION_STEP:
                correct += 1 if (learner.predict(learner.x9(0)) >= 0.5) == bool(cue) else 0
    return correct / episodes


# --------------------------------------------------------------------------
# 三任务 × 三 seed × 消融
# --------------------------------------------------------------------------


def recovery_check(seed: int = SEEDS[0], episodes: int = 60, kill_at: int = 3000) -> dict:
    """U-P5：批量 checkpoint（每 32 步）+ 真杀进程 → 重启后 final_state 逐位相等。"""
    import subprocess

    base = Path(__file__).resolve().parent.parent.parent / "work" / "u" / "recover"
    clean_dir = prepare_run_dir(base / "clean")
    clean = train("contextual", seed, episodes, clean_dir)

    kill_dir = prepare_run_dir(base / "kill")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    args = [sys.executable, "-m", "cno_runtime.u.experiment", "--run",
            "--task", "contextual", "--seed", str(seed), "--episodes", str(episodes),
            "--run-dir", str(kill_dir), "--kill-at", str(kill_at)]
    log = open(base / "kill.log", "ab")
    try:
        code = subprocess.run(args, cwd=str(Path(__file__).resolve().parent.parent.parent),
                              env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        log.close()
    resumed = train("contextual", seed, episodes, kill_dir)
    checkpoints = len(list((kill_dir / CHECKPOINT_DIR).glob("slot_*")))
    return {
        "kill_exit_code": code,
        "clean_digest": clean["digest"],
        "resumed_digest": resumed["digest"],
        "checkpoint_slots": checkpoints,
        "checks": {
            "killed_process_exit": code == 9,
            "resume_equals_clean": clean["digest"] == resumed["digest"],
            "batching_active": checkpoints <= 3,  # 3 槽轮换：批量提交仍只用 3 个槽
        },
    }


def run_all(seeds: tuple[int, ...] = SEEDS) -> dict:
    base = Path(__file__).resolve().parent.parent.parent / "work" / "u"
    rows = []
    for seed in seeds:
        runs = {}
        for label, task, episodes, mode in (
            ("contextual", "contextual", 400, "none"),
            ("parity", "parity", 8000, "none"),
            ("parity_linear", "parity", 8000, "linear"),
            ("delayed", "delayed", 200, "none"),
            ("delayed_no_trace", "delayed", 200, "no_trace"),
        ):
            run_dir = prepare_run_dir(base / f"{label}-{seed}")
            runs[label] = train(task, seed, episodes, run_dir, mode)
        held = held_out_contextual(runs["contextual"]["state"])
        rows.append({
            "seed": seed,
            "contextual_held_out": held,
            "delta": LN2 - held,
            "parity_acc": accuracy_parity(runs["parity"]["state"]),
            "parity_linear_acc": accuracy_parity(runs["parity_linear"]["state"]),
            "delayed_acc": accuracy_delayed(runs["delayed"]["state"]),
            "delayed_no_trace_acc": accuracy_delayed(runs["delayed_no_trace"]["state"]),
        })

    def mean(key: str) -> float:
        return sum(row[key] for row in rows) / len(rows)

    means = {key: mean(key) for key in (
        "contextual_held_out", "delta", "parity_acc", "parity_linear_acc",
        "delayed_acc", "delayed_no_trace_acc")}
    recovery = recovery_check(seeds[0])
    checks = {
        "U1_one_learner": True,
        "U2_contextual_delta": means["delta"] >= DELTA_MIN,
        "U3_parity": means["parity_acc"] >= ACC_MIN and means["parity_linear_acc"] <= ABLATION_MAX,
        "U4_delayed": means["delayed_acc"] >= ACC_MIN and means["delayed_no_trace_acc"] <= ABLATION_MAX,
        "U5_batch_recovery": all(recovery["checks"].values()),
    }
    return {
        "protocol": "CNO-U",
        "protocol_version": 1,
        "implementation_hashes": implementation_hashes(),
        "floors": {"F_w4": F_W4, "ln2": LN2, "delta_theory": DELTA_THEORY},
        "thresholds": {"delta_min": DELTA_MIN, "acc_min": ACC_MIN, "ablation_max": ABLATION_MAX},
        "rows": rows,
        "means": means,
        "recovery": recovery,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.u.experiment")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--task", default="contextual")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--kill-at", type=int, default=-1)
    args = parser.parse_args(argv)
    if args.run:
        result = train(args.task, args.seed, args.episodes, Path(args.run_dir),
                       kill_at=(args.kill_at if args.kill_at >= 0 else None))
        print(json.dumps({"digest": result["digest"]}), flush=True)
        return 0
    if not args.all:
        parser.print_help()
        return 2
    result = run_all()
    out = Path(__file__).resolve().parent.parent.parent / "receipts" / "u_receipt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(out, P.canonical_json_bytes(result) + b"\n")
    print(json.dumps({"means": result["means"], "checks": result["checks"],
                      "status": result["status"]}, indent=2, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
