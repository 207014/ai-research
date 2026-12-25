"""C1 核心主体：自激主循环 + 每 tick checkpoint + 字节级恢复。

规格 `docs/C1-核心主体完全体-方案书.md` §1 / §6 / §7。

一个 tick 的顺序（不可交换）：

```text
1) 情境边界：step==0 时清空情境信念（情境本身不给）
2) 动作     ：a = world.action(tick)           （v1 策略 = 均匀随机，架构决定）
3) 预测     ：p = P(o=1 | 信念, a)             （先预测，后观测 ⇒ 闭环）
4) 输出     ：写 output.jsonl 一条并 fsync     （必须在状态推进之前）
5) 观测     ：o = world.observation(...)       （世界是 (seed, ep, step, S, a) 的纯函数）
6) 学习     ：滤波 + EM + 损失累计
7) 时钟     ：tick/episode/step/event_seq 推进
8) 链       ：history_digest ← H(prev | tick_record)
9) 提交     ：checkpoint（generation = tick+1）
```

第 4 步与第 9 步之间被强杀，就是 B0 §8 要验证的「输出已落盘、状态未提交」窗口。
恢复时只读自己的 slot 字节，**不读任何输入日志、不重放历史**；被中断的那 1 个 tick
由「恢复出的状态 + 无状态世界函数」重新执行，结果唯一（纯函数性）。

每 tick 提交一次，是「恢复 = 读字节」而不是「恢复 = 重算历史」的物理前提
（定理 6：把窗口压到 0，才没有可重算的历史）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from . import learner
from . import state as S
from .world import CoreWorld, KIND_KNOWN_POSITIVE, KIND_NULL

RUN_OUTPUT = "output.jsonl"
RUN_EVENTS = "core_events.jsonl"
RUN_FINAL_STATE = "final_state.json"
CHECKPOINT_DIR = "checkpoints"
GENESIS_INTENT = "genesis_intent.json"

KILL_AFTER_TICK_ENV = "CNO_CORE_KILL_AFTER_TICK"
KILL_SLEEP_ENV = "CNO_CORE_KILL_SLEEP_MS"

ARM_TO_KIND = {
    S.ARM_NULL: KIND_NULL,
}
ARM_PI_PRIOR = {
    S.ARM_FROZEN: S.PI_PRIOR_FROZEN,
}


def kind_for_arm(arm: str) -> str:
    return ARM_TO_KIND.get(arm, KIND_KNOWN_POSITIVE)


def chain(previous: str, payload: dict) -> str:
    """C1 自己的历史链：只依赖 (前一环, 本 tick 记录)，可由第三方逐步复算。"""
    return P.sha256_hex(previous.encode("ascii") + b"|" + P.canonical_json_bytes(payload))


def write_genesis_intent(run_dir: Path, organism_id: str = S.DEFAULT_ORGANISM_ID) -> Path:
    """宿主显式授权一个新主体诞生（一次性；读完即 consumed）。"""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / GENESIS_INTENT
    P.write_bytes_fsync(
        path, P.canonical_json_bytes({"organism_id": organism_id, "consumed": False}) + b"\n"
    )
    return path


def read_final_state(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / RUN_FINAL_STATE).read_text("utf-8"))


class CoreSubject:
    def __init__(
        self,
        run_dir: Path,
        *,
        seed: int,
        arm: str = S.ARM_LEARNING,
        life: int = S.LIFE_TICKS,
        organism_id: str = S.DEFAULT_ORGANISM_ID,
        checkpoints: bool = True,
    ) -> None:
        if arm not in S.ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.run_dir = Path(run_dir)
        self.seed = int(seed)
        self.arm = arm
        self.life = int(life)
        self.organism_id = organism_id
        self.checkpoints_enabled = bool(checkpoints)

        self.output_path = self.run_dir / RUN_OUTPUT
        self.events_path = self.run_dir / RUN_EVENTS
        self.final_state_path = self.run_dir / RUN_FINAL_STATE
        self.checkpoints = self.run_dir / CHECKPOINT_DIR

        self.world = CoreWorld(self.seed, kind_for_arm(arm))
        self.state: dict = {}
        self.frontier = -1
        self.reexecuted = 0
        self._logged_reexecute = False
        self.max_generation_seen = 0
        self.last_payload_sha = ""

        self.kill_after_tick = int(os.environ.get(KILL_AFTER_TICK_ENV, "-1") or -1)
        self.kill_sleep = float(os.environ.get(KILL_SLEEP_ENV, "8000") or 0) / 1000.0

    # -- 日志 -------------------------------------------------------------

    def log(self, event: dict) -> dict:
        return C.append_runtime_event(self.events_path, event)

    # -- 诞生授权 ---------------------------------------------------------

    def _genesis_authorized(self) -> bool:
        path = self.run_dir / GENESIS_INTENT
        if not path.exists():
            return False
        try:
            intent = json.loads(path.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        if not isinstance(intent, dict):
            return False
        if intent.get("organism_id") != self.organism_id:
            return False
        return not intent.get("consumed", False)

    def _consume_genesis_intent(self) -> None:
        path = self.run_dir / GENESIS_INTENT
        intent = json.loads(path.read_text("utf-8"))
        intent["consumed"] = True
        P.write_bytes_fsync(path, P.canonical_json_bytes(intent) + b"\n")

    # -- 启动与恢复 -------------------------------------------------------

    def start_or_restore(self) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        orphans = C.recover_orphans(self.checkpoints)
        if orphans:
            self.log({"type": "ORPHAN_RECOVERY", "actions": orphans})
        self.log(
            {
                "type": "START",
                "pid": os.getpid(),
                "organism_id": self.organism_id,
                "arm": self.arm,
                "seed": self.seed,
                "life": self.life,
            }
        )

        valid, rejected = C.scan_valid_slots(self.checkpoints, S.validate_core_state)
        for slot in rejected:
            self.log(
                {
                    "type": "CHECKPOINT_REJECTED",
                    "slot": slot.name,
                    "reason": slot.code,
                    "detail": slot.detail,
                }
            )

        if not valid:
            if not self._genesis_authorized():
                raise P.NoValidCheckpoint(
                    f"no slot passed validation (rejected={[s.code for s in rejected]})"
                )
            self._consume_genesis_intent()
            self.state = S.default_core_state(
                self.organism_id,
                self.arm,
                ARM_PI_PRIOR.get(self.arm, S.PI_PRIOR_LEARNING),
                world_seed=self.seed,
            )
            saved = C.save_checkpoint(
                self.checkpoints,
                self.state,
                generation=1,
                validator=S.validate_core_state,
            )
            self.max_generation_seen = saved.generation
            self.last_payload_sha = saved.payload_sha256
            self.log({"type": "GENESIS", "generation": saved.generation, "slot": saved.name})
        else:
            chosen = C.choose_latest_valid(valid)
            highest = max(
                C.highest_generation(valid),
                max(C.meta_generations(self.checkpoints), default=0),
            )
            if chosen.generation < highest:
                self.log(
                    {
                        "type": "ROLLBACK",
                        "from_generation": highest,
                        "to_generation": chosen.generation,
                        "slot": chosen.name,
                        "tick": chosen.event_seq,
                    }
                )
            self.state = chosen.state
            self.max_generation_seen = max(highest, chosen.generation)
            self.last_payload_sha = chosen.payload_sha256
            self.log(
                {
                    "type": "RESTORED",
                    "generation": chosen.generation,
                    "slot": chosen.name,
                    "tick": self.state["tick"],
                }
            )

        # 恢复后的身份/配置一致性：任何不一致都 fail closed，不允许"猜一个"。
        if self.state["organism_id"] != self.organism_id:
            raise P.Inconsistent(
                f"identity changed: state={self.state['organism_id']!r} "
                f"expected={self.organism_id!r}"
            )
        if self.state["arm"] != self.arm:
            raise P.Inconsistent(f"arm changed: state={self.state['arm']!r} expected={self.arm!r}")
        if int(self.state["world_seed"]) != self.seed:
            raise P.Inconsistent(
                f"world_seed changed: state={self.state['world_seed']} expected={self.seed}"
            )

        self.frontier = self._output_frontier()
        return self.state

    def _output_frontier(self) -> int:
        if not self.output_path.exists():
            return -1
        frontier = -1
        for record in P.read_jsonl_bytes(self.output_path):
            seq = record.get("seq")
            if P.is_int(seq) and seq > frontier:
                frontier = seq
        return frontier

    # -- 一个 tick --------------------------------------------------------

    def tick_once(self) -> float:
        state = self.state
        tick = state["tick"]
        if tick >= self.life:
            raise P.Inconsistent(f"tick {tick} beyond life {self.life}")

        # 1) 情境边界
        if state["step"] == 0:
            state = S.reset_episode_belief(state)

        episode = state["episode"]
        step = state["step"]

        # 2) 动作
        action = self.world.action(tick)

        # 3) 预测
        probability = learner.predict(state, action, self.arm)

        # 4) 输出（先落盘）
        if tick > self.frontier:
            record = {
                "seq": tick,
                "episode": episode,
                "step": step,
                "action": action,
                "pred_hex": S.f2h(probability),
                "pred": probability,
            }
            P.append_jsonl(self.output_path, record)
            self.frontier = tick
            if self.kill_after_tick >= 0 and tick == self.kill_after_tick:
                # 强杀窗口：输出已 fsync，状态与 checkpoint 未落盘。
                time.sleep(self.kill_sleep)
        else:
            self.reexecuted += 1

        # 5) 观测（主体只经 world.observe 拿观测比特，接触不到隐藏情境）
        observation = self.world.observe(episode, step, action)

        # 6) 学习
        loss = learner.log_loss(probability, observation)
        if self.arm != S.ARM_FROZEN:
            state = learner.learn(
                state, action, observation, update_pi=(self.arm != S.ARM_PRIOR_ONLY)
            )
        stats = dict(state["stats"])
        stats["steps"] = int(stats["steps"]) + 1
        stats["logloss_sum"] = S.f2h(S.h2f(stats["logloss_sum"]) + loss)
        hit = (probability > 0.5 and observation == 1) or (probability < 0.5 and observation == 0)
        stats["hits"] = int(stats["hits"]) + (1 if hit else 0)
        state["stats"] = stats
        state["last_action"] = int(action)

        # 7) 时钟
        next_tick = tick + 1
        state["tick"] = next_tick
        state["event_seq"] = next_tick
        state["episode"] = next_tick // S.EPISODE_LENGTH
        state["step"] = next_tick % S.EPISODE_LENGTH

        # 8) 历史链
        state["history_digest"] = chain(
            state["history_digest"],
            {
                "tick": tick,
                "action": int(action),
                "observation": int(observation),
                "pred_hex": S.f2h(probability),
            },
        )

        self.state = state

        # 9) 提交
        if self.checkpoints_enabled:
            self.commit()
        return loss

    def commit(self) -> C.SavedSlot:
        generation = self.max_generation_seen + 1
        saved = C.save_checkpoint(
            self.checkpoints,
            self.state,
            generation=generation,
            previous_sha256=self.last_payload_sha,
            validator=S.validate_core_state,
        )
        self.max_generation_seen = saved.generation
        self.last_payload_sha = saved.payload_sha256
        if saved.generation % 1024 == 0 or saved.generation == 1:
            self.log(
                {
                    "type": "CHECKPOINT_COMMITTED",
                    "generation": saved.generation,
                    "slot": saved.name,
                    "tick": self.state["tick"],
                }
            )
        return saved

    # -- 主循环 -----------------------------------------------------------

    def write_final_state(self) -> str:
        payload = P.canonical_json_bytes(self.state)
        P.write_bytes_fsync(self.final_state_path, payload)
        return P.sha256_hex(payload)

    def run(self) -> list[float]:
        self.start_or_restore()
        losses: list[float] = []
        while self.state["tick"] < self.life:
            losses.append(self.tick_once())
            if self.reexecuted and not self._logged_reexecute:
                self.log({"type": "REEXECUTED", "ticks": self.reexecuted,
                          "tick": self.state["tick"]})
                self._logged_reexecute = True
        digest = self.write_final_state()
        self.log(
            {
                "type": "STOP",
                "reason": "life_exhausted",
                "tick": self.state["tick"],
                "state_sha256": digest,
                "reexecuted_ticks": self.reexecuted,
                "replay_event_count": 0,
                "input_reread_count": 0,
            }
        )
        return losses


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.core.subject", description="CNO Core v1 subject")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", default=S.ARM_LEARNING)
    parser.add_argument("--life", type=int, default=S.LIFE_TICKS)
    parser.add_argument("--organism-id", default=S.DEFAULT_ORGANISM_ID)
    args = parser.parse_args(argv)

    subject = CoreSubject(
        Path(args.run_dir),
        seed=args.seed,
        arm=args.arm,
        life=args.life,
        organism_id=args.organism_id,
    )
    try:
        subject.run()
        return P.EXIT_OK
    except P.B0Error as exc:
        try:
            subject.log({"type": "ERROR", "code": exc.code, "detail": exc.detail})
        except OSError:
            pass
        print(f"core error: {exc.code}: {exc.detail}", flush=True)
        return exc.exit_code
    except OSError as exc:
        print(f"core io error: {exc}", flush=True)
        return P.EXIT_INCONCLUSIVE


if __name__ == "__main__":
    sys.exit(main())
