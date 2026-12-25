"""L2 的**版本化**测试台：训练/评测流程只此一份，不再用 inline 脚本。

背景（读代码定位的结论）：第二课的基线数字（0.5485）来自一个 inline 脚本，
没有落盘，所以后面任何"复现不出来"都无法逐行比对。这是流程缺陷，不是学习器缺陷。
根修：把测试台变成带版本的模块，基线由它自己产出并写进收据。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .. import protocol as P
from ..t1.world import u01, u64
from ..u.experiment import UniversalLearner, default_state, f2h

EP = 96
Q = 0.8
# 评测 episode 数：8 个只有 ~700 样本、方差 0.03，比被测缺口还大 ⇒ 必须放大
EVAL_EPISODES = 2000
BETAS = (0.9, 0.99, 0.999)
F_W4 = 0.5509995010909378
PERFECT = 0.5004024235381879


def stream(seed: int, episode: int, step: int) -> tuple[int, int]:
    context = u64(seed, episode, 11) & 1
    action = u64(seed, episode, step, 37) & 1
    q = Q if action == context else 1 - Q
    observation = 1 if u01(seed, episode, step, 13) < q else 0
    return action, observation


def reset(learner: UniversalLearner) -> None:
    learner.state["window"] = [0] * 8
    learner.state["traces"] = [f2h(0.0) for _ in BETAS]
    learner.state["memory"] = [f2h(0.0) for _ in BETAS]


def run(seed: int, steps: int, eta: float, use_memory: bool, mode: str = "no_trace") -> float:
    """训练 steps 步，返回留出交叉熵（同一条流程给所有臂用）。"""
    import cno_runtime.u.experiment as U

    U.ETA = eta
    learner = UniversalLearner(default_state("parity", seed), mode)
    reset(learner)
    trace = [0.0] * len(BETAS)
    for t in range(steps):
        episode, step = divmod(t, EP)
        if step == 0:
            reset(learner)
            trace = [0.0] * len(BETAS)
        action, observation = stream(seed, episode, step)
        # 训练与评测必须同分布：评测跳过 step<4（窗口不完整），训练也必须跳过
        if step >= 4:
            learner.learn(learner.x9(action), observation)
        learner.push_stream_bit(observation)
        learner.push_stream_bit(action)
        agree = 1.0 if observation == action else 0.0
        for index, beta in enumerate(BETAS):
            trace[index] = beta * trace[index] + (2 * agree - 1)
            learner.state["memory"][index] = f2h((1 - beta) * trace[index] if use_memory else 0.0)
    total = 0.0
    count = 0
    evaluator = UniversalLearner(learner.state, mode)
    for episode in range(2000, 2000 + EVAL_EPISODES):
        reset(evaluator)
        trace = [0.0] * len(BETAS)
        for step in range(EP):
            action, observation = stream(seed + 999, episode, step)
            if step >= 4:
                probability = min(max(evaluator.predict(evaluator.x9(action)), 1e-12), 1 - 1e-12)
                total += -math.log(probability if observation else 1 - probability)
                count += 1
            evaluator.push_stream_bit(observation)
            evaluator.push_stream_bit(action)
            agree = 1.0 if observation == action else 0.0
            for index, beta in enumerate(BETAS):
                trace[index] = beta * trace[index] + (2 * agree - 1)
                evaluator.state["memory"][index] = f2h(
                    (1 - beta) * trace[index] if use_memory else 0.0
                )
    return total / count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cno_runtime.l2.harness")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)
    seed = 20261200
    if args.baseline:
        control = run(seed, 24000, 0.5, False)
        print(json.dumps({"control_loss": control, "window_floor": F_W4,
                          "deviation": control - F_W4}, ensure_ascii=False))
        return 0
    if not args.all:
        parser.print_help()
        return 2
    result = {"protocol": "CNO-L2", "version": 1,
              "theory": {"F_w4": F_W4, "perfect": PERFECT,
                         "predicted_eta01_memory_loss_max": 0.5210},
              "arms": {}, "checks": {}}
    for eta in (0.1, 0.5):
        result["arms"][str(eta)] = {
            "memory": run(seed, 24000, eta, True),
            "no_memory": run(seed, 24000, eta, False),
        }
    c = result["arms"]["0.1"]
    result["checks"] = {
        "no_memory_at_window_floor": abs(c["no_memory"] - F_W4) <= 0.02,
        "memory_hits_floor": PERFECT - 1e-9 <= c["memory"] <= 0.5210,
        "memory_beats_no_memory": c["memory"] <= c["no_memory"] - 0.02,
    }
    result["status"] = "PASS" if all(result["checks"].values()) else "FAIL"
    out = Path(__file__).resolve().parent.parent.parent / "receipts" / "lesson2_final.json"
    P.write_bytes_fsync(out, P.canonical_json_bytes(result) + b"\n")
    print(json.dumps({"arms": result["arms"], "checks": result["checks"],
                      "status": result["status"]}, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
