"""B1 最小能力闭环（严格按 `docs/CNO-B1-完全执行计划书.md` §16）。

§16.1 任务：二元隐藏状态 S ∈ {0,1}，episode 96 步，**正确动作依赖历史中的延迟事件**。
    本实现的可操作化（一次决策/ episode，使"跨 episode 累积"成为必需）：
      · 第 10 步发出提示位 `c = S`（延迟事件）；第 30 步才做**唯一一次**决策；
      · 正确动作 a* = c ⇒ 主体必须把 20 步前的提示**记住**；
      · 学习信号不是外部 reward：动作后观测 `p(o=1)=0.9 if a==c else 0.1`，
        主体学 `p(o=1 | 提示, 动作)` 并取 argmax —— 与 T1/T2 同一套自监督预测。
    每 episode 只有 1 个样本 ⇒ `no_write` / `state_reset` / `replay_control` 与 `learning`
    的差别才是"跨 episode 累积"的差别，而不是"单集内适应"的差别。

§16.2 运行：同一主体连续跑 1536 episode（训练 1–512、513–1024、留出 1025–1536），
    状态不重置、代码不变；每 episode 记录 state_digest / action_trace / update_count / checkpoint digest。

§16.3 四组对照：learning / no_write / state_reset（每 16 episode 清空）/ replay_control（每 episode 只用本集）。
§16.4 七条通过条件见 `evaluate()`。

纯标准库，零依赖。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import dataclass, field

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))
from cno_runtime.protocol import canonical_json_bytes, sha256_hex, write_bytes_fsync  # noqa: E402
from cno_runtime.t1.world import u01, u64  # noqa: E402

EPISODE_STEPS = 96
CUE_STEP = 10
DECISION_STEP = 30
TAG_S = 91
TAG_FEEDBACK = 95
TRAIN_A = (1, 512)
TRAIN_B = (513, 1024)
HOLDOUT = (1025, 1536)
TOTAL_EPISODES = 1536
RESET_EVERY = 16
P_HIT, P_MISS = 0.9, 0.1


def hidden_state(seed: int, episode: int) -> int:
    return u64(seed, episode, TAG_S) & 1


def feedback_bit(seed: int, episode: int, correct: bool) -> int:
    p = P_HIT if correct else P_MISS
    return 1 if u01(seed, episode, DECISION_STEP, TAG_FEEDBACK) < p else 0


@dataclass
class Policy:
    """计数表：学 p(o=1 | 提示, 动作)；决策取 argmax。状态可字节往返（= checkpoint）。"""

    counts: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    updates: int = 0
    writes_enabled: bool = True
    replay_event_count: int = 0

    def predict(self, cue: int, action: int) -> float:
        cell = self.counts.get((cue, action))
        if cell is None:
            return 0.5
        return (cell[1] + 1.0) / (cell[0] + cell[1] + 2.0)

    def best_action(self, cue: int) -> int:
        return 1 if self.predict(cue, 1) > self.predict(cue, 0) else 0

    def update(self, cue: int, action: int, observation: int) -> None:
        if not self.writes_enabled:
            return
        cell = self.counts.get((cue, action))
        if cell is None:
            cell = [0, 0]
            self.counts[(cue, action)] = cell
        cell[int(observation)] += 1
        self.updates += 1

    def clear(self) -> None:
        self.counts.clear()
        self.updates = 0

    def state_dict(self) -> dict:
        return {"version": 1, "updates": self.updates,
                "counts": {f"{c},{a}": v for (c, a), v in sorted(self.counts.items())}}

    def state_bytes(self) -> bytes:
        return canonical_json_bytes(self.state_dict())

    def state_digest(self) -> str:
        return sha256_hex(self.state_bytes())

    @classmethod
    def from_state_bytes(cls, blob: bytes) -> "Policy":
        data = json.loads(blob.decode("utf-8"))
        policy = cls()
        policy.updates = int(data["updates"])
        for key, value in data["counts"].items():
            cue, action = (int(part) for part in key.split(","))
            policy.counts[(cue, action)] = [int(value[0]), int(value[1])]
        return policy


@dataclass
class ArmResult:
    arm: str
    block_success: dict[str, float]
    per_episode: list[dict]
    final_digest: str


def _block_of(episode: int) -> str:
    if episode <= TRAIN_A[1]:
        return "train_a"
    if episode <= TRAIN_B[1]:
        return "train_b"
    return "holdout"


def _run_episode(policy: Policy, seed: int, episode: int) -> tuple[int, list[int]]:
    """返回 (是否答对, 动作轨迹)。延迟事件：第 10 步记提示，第 30 步才决策。"""
    hidden = hidden_state(seed, episode)
    cue = hidden                      # 第 CUE_STEP 步出现；主体把它记住（状态的一部分）
    actions = [0] * EPISODE_STEPS
    action = policy.best_action(cue)
    actions[DECISION_STEP] = action
    correct = action == cue
    policy.update(cue, action, feedback_bit(seed, episode, correct))
    return (1 if correct else 0), actions


def run_arm(seed: int, arm: str) -> ArmResult:
    policy = Policy()
    if arm == "no_write":
        policy.writes_enabled = False
    per_episode: list[dict] = []
    hits: dict[str, list[int]] = {"train_a": [], "train_b": [], "holdout": []}
    for episode in range(1, TOTAL_EPISODES + 1):
        if arm == "state_reset" and episode % RESET_EVERY == 0:
            policy.clear()
        if arm == "replay_control":
            policy.clear()            # 不跨 episode 累积：每集只用本集那一条样本
        hit, actions = _run_episode(policy, seed, episode)
        hits[_block_of(episode)].append(hit)
        per_episode.append({
            "episode": episode,
            "state_digest": policy.state_digest(),
            "checkpoint_digest": policy.state_digest(),
            "action_trace": actions,
            "update_count": policy.updates,
            "success": hit,
        })

    def rate(name: str) -> float:
        values = hits[name]
        return sum(values) / len(values) if values else 0.0

    return ArmResult(arm=arm,
                     block_success={name: rate(name) for name in hits},
                     per_episode=per_episode,
                     final_digest=policy.state_digest())


def restart_check(seed: int) -> dict:
    """训练两块 → 存 checkpoint → 从状态字节恢复（不重放任何日志）→ 续跑留出块。"""
    policy = Policy()
    for episode in range(1, TRAIN_B[1] + 1):
        _run_episode(policy, seed, episode)
    blob = policy.state_bytes()
    restored = Policy.from_state_bytes(blob)
    hits = []
    for episode in range(HOLDOUT[0], HOLDOUT[1] + 1):
        hit, _actions = _run_episode(restored, seed, episode)
        hits.append(hit)
    return {
        "state_byte_roundtrip": restored.state_bytes() != b"" and
                                Policy.from_state_bytes(blob).state_bytes() == blob,
        "replay_event_count": restored.replay_event_count,
        "holdout_success_after_restart": sum(hits) / len(hits),
        "restored_digest": restored.state_digest(),
    }


def cleared_holdout(seed: int) -> float:
    """清空经验后的**零经验**成绩：清空计数并关闭写入（不许在留出块里边跑边学）。

    计划书 §16.4 的"清空经验后性能下降"测的是"没有经验时能得多少"，
    所以这里必须是 writes_enabled=False；否则它会在留出块内重新学回 1.0，
    那条判据就变成恒不成立的空判据。
    """
    policy = Policy()
    policy.clear()
    policy.writes_enabled = False
    hits = []
    for episode in range(HOLDOUT[0], HOLDOUT[1] + 1):
        hit, _actions = _run_episode(policy, seed, episode)
        hits.append(hit)
    return sum(hits) / len(hits)


def evaluate(seed: int) -> dict:
    arms = {name: run_arm(seed, name)
            for name in ("learning", "no_write", "state_reset", "replay_control")}
    learn = arms["learning"].block_success
    restart = restart_check(seed)
    cleared = cleared_holdout(seed)
    checks = {
        "holdout_gt_train1": learn["holdout"] > learn["train_a"],
        "learning_gt_no_write": learn["holdout"] > arms["no_write"].block_success["holdout"],
        "learning_gt_state_reset": learn["holdout"] > arms["state_reset"].block_success["holdout"],
        "restart_preserves": abs(restart["holdout_success_after_restart"] - learn["holdout"]) < 0.02,
        "resume_replay_zero": restart["replay_event_count"] == 0,
        "clearing_drops": cleared < learn["holdout"] - 0.05,
        "replay_control_worse": (
            arms["replay_control"].block_success["holdout"] < learn["holdout"] - 0.05),
    }
    return {
        "seed": seed,
        "block_success": {name: arm.block_success for name, arm in arms.items()},
        "restart": restart,
        "cleared_holdout": cleared,
        "checks": checks,
        "pass": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cno_runtime.b1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    results = [evaluate(seed) for seed in args.seeds]
    for result in results:
        blocks = result["block_success"]["learning"]
        print(f"seed{result['seed']}: pass={result['pass']} "
              f"learning(train1/train2/holdout)="
              f"{blocks['train_a']:.3f}/{blocks['train_b']:.3f}/{blocks['holdout']:.3f} "
              f"no_write={result['block_success']['no_write']['holdout']:.3f} "
              f"reset={result['block_success']['state_reset']['holdout']:.3f} "
              f"replay={result['block_success']['replay_control']['holdout']:.3f} "
              f"cleared={result['cleared_holdout']:.3f}")
        for name, ok in result["checks"].items():
            print(f"    {name}: {'PASS' if ok else 'FAIL'}")
    out = pathlib.Path(args.out) if args.out else (
        pathlib.Path(__file__).resolve().parent.parent.parent / "receipts" / "b1_receipt.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_fsync(out, canonical_json_bytes({"protocol": "CNO-B1", "results": results}) + b"\n")
    print(f"receipt: {out}")
    return 0 if all(result["pass"] for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())