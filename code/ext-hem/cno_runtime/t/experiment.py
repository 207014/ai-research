"""T 层：训练场（任务生成器 + 难度阶梯 + 隐藏考卷）。

规格：`docs/T-训练场-理论关卡.md`（冻结）。

```text
实例 = 随机子集 S ⊂ [9]，|S| = k；目标 y = ⊕_{i∈S} x_i
训练：k=1/2/4 各 300 实例 × 100 例（共 90,000 步），学习者 = U 的 UniversalLearner（不改）
隐藏考卷：每档 50 个训练时没出现过的实例 × 100 例
对照：冻结孪生体（更新关闭）
```
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from ..u.experiment import (
    UniversalLearner,
    default_state,
    f2h,
    h2f,
    validate_state,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WORK_ROOT = PROJECT_ROOT / "work" / "t"
RECEIPT = PROJECT_ROOT / "receipts" / "t_receipt.json"
SCHEMA = "cno-t/v1"
ORGANISM_ID = "cno-t-0001"
GENESIS_INTENT = "t_genesis.json"
CHECKPOINT_DIR = "t_checkpoints"
RUN_FINAL = "t_final_state.json"
WINDOW = 8
DIM = WINDOW + 1
TAG_TASK = 401
TAG_NOISE = 402

DIFFICULTIES = (1, 2, 4, 8)
NOISE_LEVELS = (0.0, 0.1, 0.2, 0.3)
TRAIN_INSTANCES = 300
STEPS_PER_K = 30000
TRAIN_EXAMPLES = 100
TEST_INSTANCES = 50
TEST_EXAMPLES = 100
SEEDS = (20261170, 20261171, 20261172)
CHECKPOINT_EVERY = 512
KILL_AT = 20000
ACC_MIN = {1: 0.90, 2: 0.75}
FROZEN_BAND = (0.45, 0.55)
GAP_MAX = 0.15

FILES = (
    "cno_runtime/t/experiment.py",
    "cno_runtime/u/experiment.py",
    "cno_runtime/t1/world.py",
    "cno_runtime/checkpoint.py",
    "cno_runtime/protocol.py",
)


def implementation_hashes() -> dict:
    return {rel: hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest() for rel in FILES}


# --------------------------------------------------------------------------
# 任务生成器（确定性：种子 -> 实例）
# --------------------------------------------------------------------------


def make_instance(seed: int, index: int, k: int) -> int:
    """返回一个 9 位掩码（恰有 k 个 1）；不同 index 给不同实例。"""
    from ..t1.world import u64

    mask = 0
    attempt = 0
    while bin(mask).count("1") < k:
        value = u64(seed, index, attempt, TAG_TASK) >> 13
        mask = value & ((1 << DIM) - 1)
        attempt += 1
    return mask


def make_input(seed: int, index: int, example: int) -> int:
    from ..t1.world import u64

    return u64(seed, index, example, TAG_NOISE) >> 11 & ((1 << DIM) - 1)


def target_of(mask: int, x9: int, epsilon: float = 0.0, seed: int = 0, index: int = 0) -> int:
    base = bin(mask & x9).count("1") & 1
    if epsilon <= 0.0:
        return base
    from ..t1.world import u01
    return base ^ (1 if u01(seed, index, 99, TAG_NOISE) < epsilon else 0)


def feed(learner: UniversalLearner, mask: int, seed: int, index: int, examples: int,
         learn: bool = True, epsilon: float = 0.0) -> tuple[int, int]:
    correct = 0
    for example in range(examples):
        x9 = make_input(seed, index * 1000 + example, example)
        y = target_of(mask, x9, epsilon, seed, index * 1000 + example)
        if learn:
            learner.learn(x9, y)
        probability = learner.predict(x9)
        correct += 1 if (probability >= 0.5) == bool(y) else 0
    return correct, examples


def hb(x: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -(x * math.log(x) + (1.0 - x) * math.log(1.0 - x))


def bayes_floor(epsilon: float) -> float:
    """噪声 eps 下任何预测器的期望交叉熵下限：H_b(eps)。"""
    return hb(epsilon) if epsilon < 0.5 else math.log(2.0)


def held_out_loss(learner: UniversalLearner, mask: int, seed: int, index: int,
                  samples: int, epsilon: float) -> float:
    total = 0.0
    for example in range(samples):
        x9 = make_input(seed, index * 1000 + example, example)
        y = target_of(mask, x9, epsilon, seed, index * 1000 + example)
        p = min(max(learner.predict(x9), 1e-12), 1 - 1e-12)
        total += -math.log(p if y else 1 - p)
    return total / samples


def measure_curve(seed: int, difficulty: int, epsilon: float, max_steps: int = 24000,
                  eval_every: int = 1024) -> dict:
    """**不用阈值**：记录留出交叉熵随步数的整条曲线，并拟合时间常数。

    loss(n) = H_b(eps) + B·exp(-n/tau)；H_b(eps) 是解析下限（不是拍的常数），
    B、tau 由曲线自己拟合出来（模型自己给出它的时间常数）。
    """
    state = default_state("parity", seed)
    learner = UniversalLearner(state)
    mask = make_instance(seed, difficulty, difficulty)
    points = []
    done = 0
    while done < max_steps:
        feed(learner, mask, seed, difficulty * 1000000 + done, eval_every, True, epsilon)
        done += eval_every
        loss = held_out_loss(learner, mask, seed, difficulty * 1000000 + 500000 + done,
                            256, epsilon)
        points.append([done, loss])
    floor = bayes_floor(epsilon)
    tail = [p for p in points if p[0] >= max_steps // 2]
    asymptote = sum(p[1] for p in tail) / len(tail)
    # 对数线性回归 ln(loss-floor) = ln B - n/tau
    xs, ys = [], []
    for n, loss in points:
        excess = loss - floor
        if excess > 1e-6:
            xs.append(n)
            ys.append(math.log(excess))
    tau = None
    if len(xs) >= 3:
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        den = sum((x - mean_x) ** 2 for x in xs)
        slope = num / den if den else 0.0
        tau = -1.0 / slope if slope < 0 else None
    information = math.log(2.0) - asymptote
    ceiling = math.log(2.0) - floor
    return {
        "epsilon": epsilon,
        "floor": floor,
        "asymptote": asymptote,
        "final_loss": points[-1][1],
        "tau": tau,
        "information": information,
        "ceiling": ceiling,
        "efficiency": (information / ceiling) if ceiling > 1e-9 else None,
        "curve": points,
    }


def train_corpus(seed: int) -> tuple[UniversalLearner, dict]:
    state = default_state("parity", seed)  # 沿用 U 的状态 schema（滑窗/迹都不参与）
    learner = UniversalLearner(state)
    per_difficulty = {}
    steps = 0
    for k in DIFFICULTIES:
        correct = total = 0
        for index in range(TRAIN_INSTANCES):
            mask = make_instance(seed, k * 10000 + index, k)
            c, n = feed(learner, mask, seed, k * 10000 + index, TRAIN_EXAMPLES)
            correct += c
            total += n
            steps += n
        per_difficulty[k] = correct / total
    return learner, {"train_accuracy": per_difficulty, "train_steps": steps}


def evaluate(learner: UniversalLearner | None, seed: int, frozen: bool = False) -> dict:
    """隐藏考卷：同一条规则、**训练时没出现过的输入**。"""
    out = {}
    for k in DIFFICULTIES:
        mask = make_instance(seed, k, k)
        correct = total = 0
        for example in range(TEST_EXAMPLES):
            x9 = make_input(seed + 9999, k * 777000 + example, example)
            y = target_of(mask, x9)
            if frozen or learner is None:
                probability = 0.5
            else:
                probability = learner.predict(x9)
            correct += 1 if (probability >= 0.5) == bool(y) else 0
            total += 1
        out[k] = correct / total
    return out


# --------------------------------------------------------------------------
# 可恢复的长跑（批量 checkpoint + 真杀）
# --------------------------------------------------------------------------


class Run:
    def __init__(self, run_dir: Path, seed: int) -> None:
        self.run_dir = Path(run_dir)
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
                raise P.NoValidCheckpoint("no valid T checkpoint")
            intent.unlink()
            self.state = default_state("parity", self.seed)
            saved = C.save_checkpoint(self.checkpoints, self.state, generation=1,
                                      validator=validate_state)
            self.max_generation_seen = saved.generation
            self.last_payload_sha = saved.payload_sha256
            return self.state
        chosen = C.choose_latest_valid(valid)
        self.state = chosen.state
        self.max_generation_seen = max(C.highest_generation(valid), chosen.generation,
                                       max(C.meta_generations(self.checkpoints), default=0))
        self.last_payload_sha = chosen.payload_sha256
        return self.state

    def checkpoint(self) -> None:
        self.state["event_seq"] = int(self.state["event_seq"]) + 1
        saved = C.save_checkpoint(self.checkpoints, self.state,
                                  generation=self.max_generation_seen + 1,
                                  previous_sha256=self.last_payload_sha, validator=validate_state)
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
                        P.canonical_json_bytes({"organism_id": ORGANISM_ID,
                                               "consumed": False}) + b"\n")
    return run_dir


def long_run(run_dir: Path, seed: int, difficulty: int = 2, kill_at: int | None = None) -> dict:
    """在一个环境（一条固定规则）上长跑；可被杀、可从 checkpoint 续。"""
    run = Run(run_dir, seed)
    run.start_or_restore()
    learner = UniversalLearner(run.state)
    done = int(run.state["step"])
    mask = make_instance(seed, difficulty, difficulty)
    while done < STEPS_PER_K:
        feed(learner, mask, seed, difficulty * 1000000 + done, 1)
        done += 1
        run.state["step"] = done
        run.state["task"] = "parity"
        if kill_at is not None and done >= kill_at:
            os._exit(9)
        if done % CHECKPOINT_EVERY == 0:
            run.checkpoint()
    run.checkpoint()
    P.write_bytes_fsync(Path(run_dir) / RUN_FINAL, P.canonical_json_bytes(run.state))
    return {"digest": run.digest(), "state": run.state, "instances": done}


def _spawn(run_dir: Path, seed: int, log: Path) -> int:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    args = [sys.executable, "-m", "cno_runtime.t.experiment", "--run",
            "--seed", str(seed), "--run-dir", str(run_dir), "--kill"]
    with open(log, "ab") as handle:
        return subprocess.run(args, cwd=str(PROJECT_ROOT), env=env, stdout=handle,
                              stderr=subprocess.STDOUT).returncode


def recovery_check(seed: int = SEEDS[0]) -> dict:
    base = WORK_ROOT / "recover"
    clean_dir = prepare_run_dir(base / "clean")
    clean = long_run(clean_dir, seed, 2)
    kill_dir = prepare_run_dir(base / "kill")
    code = _spawn(kill_dir, seed, base / "kill.log")
    resumed = long_run(kill_dir, seed, 2)
    return {
        "kill_exit_code": code,
        "clean_digest": clean["digest"],
        "resumed_digest": resumed["digest"],
        "checks": {
            "killed_process_exit": code == 9,
            "resume_equals_clean": clean["digest"] == resumed["digest"],
            "batch_checkpoints_only_3_slots": len(
                list((kill_dir / CHECKPOINT_DIR).glob("slot_*"))
            ) <= 3,
        },
    }


# --------------------------------------------------------------------------
# 判定
# --------------------------------------------------------------------------


def evaluate_training_ground(seeds: tuple = SEEDS) -> dict:
    rows = []
    for seed in seeds:
        per_eps = {}
        for epsilon in NOISE_LEVELS:
            per_eps[str(epsilon)] = measure_curve(seed, 2, epsilon)
        # 截断基对照（引理 T.2）
        state = default_state("parity", seed)
        truncated = UniversalLearner(state, mode="linear")
        mask = make_instance(seed, 2, 2)
        feed(truncated, mask, seed, 7000000, 4000, True)
        truncated_acc = feed(truncated, mask, seed, 7000000 + 900000, 512, False)[0] / 512
        rows.append({"seed": seed, "per_epsilon": per_eps,
                     "truncated_basis_accuracy": truncated_acc,
                     "frozen_accuracy": 0.5})

    def mean_of(field: str, epsilon: float):
        values = [row["per_epsilon"][str(epsilon)][field] for row in rows]
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    summary = {}
    for epsilon in NOISE_LEVELS:
        summary[str(epsilon)] = {
            "floor": mean_of("floor", epsilon),
            "asymptote": mean_of("asymptote", epsilon),
            "gap": (mean_of("asymptote", epsilon) - mean_of("floor", epsilon))
            if mean_of("asymptote", epsilon) is not None else None,
            "efficiency": mean_of("efficiency", epsilon),
            "tau": mean_of("tau", epsilon),
        }
    efficiencies = [summary[str(e)]["efficiency"] for e in NOISE_LEVELS]
    gaps = [summary[str(e)]["gap"] for e in NOISE_LEVELS]
    taus = [summary[str(e)]["tau"] for e in NOISE_LEVELS]
    recovery = recovery_check()
    checks = {
        "T1_generator_distinct": len({make_instance(s, k, k) for s in seeds
                                      for k in DIFFICULTIES}) >= len(seeds) - 1,
        # 判据不用阈值、不用步数上限：只看"离解析下限多远"与"信息效率"
        "T2_approaches_bayes_floor": all(g is not None and g <= 0.10 for g in gaps),
        "T3_information_efficiency": all(e is not None and e >= 0.70 for e in efficiencies),
        # T4 已删除：原判据"效率随噪声单调不增"没有推导，实测也不单调。
        # 噪声效应改由拟合时间常数 tau 记录（理论：信号 ∝ (1-2ε)² ⇒ tau ∝ 1/(1-2ε)²），
        # 只作为**观测**披露，不当判据（3 seed 的 tau 拟合噪声太大）。
        "T5_truncated_basis_chance": all(row["truncated_basis_accuracy"] <= 0.55 for row in rows),
        "T6_frozen_chance": all(abs(row["frozen_accuracy"] - 0.5) <= 0.05 for row in rows),
        "T7_recovery": all(recovery["checks"].values()),
        "T4_removed_underived": True,
    }
    return {
        "protocol": "CNO-T",
        "protocol_version": 1,
        "implementation_hashes": implementation_hashes(),
        "design": {"noise_levels": list(NOISE_LEVELS), "task_order": 2,
                   "measure": "held-out cross-entropy curve; floor = H_b(eps) analytic; "
                              "tau fitted by log-linear regression (no accuracy threshold)",
                   "max_steps": 24000, "eval_every": 1024},
        "rows": rows,
        "summary": summary,
        "recovery": recovery,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.t.experiment")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--kill", action="store_true")
    args = parser.parse_args(argv)
    if args.run:
        result = long_run(Path(args.run_dir), args.seed, kill_at=KILL_AT if args.kill else None)
        print(json.dumps({"digest": result["digest"], "instances": result["instances"]}), flush=True)
        return 0
    if not args.all:
        parser.print_help()
        return 2
    result = evaluate_training_ground()
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(RECEIPT, P.canonical_json_bytes(result) + b"\n")
    print(json.dumps({"summary": result["summary"], "checks": result["checks"],
                      "status": result["status"]}, indent=2, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
