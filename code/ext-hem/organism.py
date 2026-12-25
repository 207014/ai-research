"""CNO Runtime B0 —— 最小主体。

对应方案书：

- `docs/B0方案书.md` §1.1 主体定义（自己的状态、自己的恢复逻辑、自己的日志）
- `docs/B0方案书.md` §7 启动恢复流程
- `docs/B0方案书.md` §8 事件处理与防重复输出顺序
- `docs/B0方案书.md` §9 最小主体行为（整数累加器）
- `docs/B0方案书.md` §16 失败处理规则

主体不接收任何"正确状态"。唯一可信来源是 checkpoint 与该主体自己的事件日志。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import checkpoint as C
from . import protocol as P

RUN_INPUT = "input.jsonl"
RUN_OUTPUT = "output.jsonl"
RUN_EVENTS = "organism_events.jsonl"
RUN_FINAL_STATE = "final_state.json"
CHECKPOINT_DIR = "checkpoints"
GENESIS_INTENT = "genesis_intent.json"

# 故障注入挂钩：测试器需要在"处理过程中"强杀；默认 0 不改变行为语义。
STEP_DELAY_ENV = "CNO_STEP_DELAY_MS"
# 预注册强杀窗口：after_output = 在 output fsync 之后、state/checkpoint 之前停住，
# 这正是方案书 §8 要验证的"输出已存在但状态未提交"窗口。
KILL_WINDOW_ENV = "CNO_KILL_WINDOW"
KILL_WINDOW_AFTER_OUTPUT = "after_output"


class Organism:
    def __init__(self, run_dir: Path, organism_id: str = P.DEFAULT_ORGANISM_ID) -> None:
        self.run_dir = Path(run_dir)
        self.organism_id = organism_id
        self.input_path = self.run_dir / RUN_INPUT
        self.output_path = self.run_dir / RUN_OUTPUT
        self.events_path = self.run_dir / RUN_EVENTS
        self.final_state_path = self.run_dir / RUN_FINAL_STATE
        self.checkpoints = self.run_dir / CHECKPOINT_DIR

        self.state: dict = {}
        self.output_seqs: dict[int, int] = {}
        self.max_generation_seen = 0
        self.last_payload_sha = ""
        self.step_delay = max(0.0, float(os.environ.get(STEP_DELAY_ENV, "0") or 0) / 1000.0)
        in_window_mode = os.environ.get(KILL_WINDOW_ENV, "") == KILL_WINDOW_AFTER_OUTPUT
        self.window_delay = self.step_delay if in_window_mode else 0.0
        self.post_event_delay = 0.0 if self.window_delay else self.step_delay

    # -- 日志 -------------------------------------------------------------

    def log(self, event: dict) -> dict:
        return C.append_runtime_event(self.events_path, event)

    def _genesis_authorized(self) -> bool:
        """只有宿主显式 `init` 过的新目录才允许建立初始状态。

        "从未存在过"不能靠删文件来伪造：没有这份授权，缺 slot 就一律 fail closed
        （方案书 §7 "不能创建一个猜测出来的默认状态"、§11.2 F8）。
        授权是一次性的：读完立刻标记 consumed，避免"删掉历史文件后再次诞生"。
        """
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

    def _logged_generation(self) -> int:
        """主体自己记录过的最高提交代数。

        这是 F4/F5（meta 或 payload 被删、代数无从读取）仍能判定"发生过回滚"
        的唯一依据，仍然完全属于主体自身记录，测试器无法代写。
        """
        if not self.events_path.exists():
            return 0
        highest = 0
        for record in P.read_jsonl_bytes(self.events_path):
            if record.get("type") != "CHECKPOINT_COMMITTED":
                continue
            generation = record.get("generation")
            if P.is_int(generation) and generation > highest:
                highest = generation
        return highest

    def _history_exists(self) -> bool:
        """除 checkpoint 之外是否还有"这个主体曾经存在过"的证据。"""
        if self._logged_generation() > 0:
            return True
        if self.final_state_path.exists():
            return True
        if self.output_path.exists() and self.output_path.stat().st_size > 0:
            return True
        return False

    # -- 启动与恢复 -------------------------------------------------------

    def start_or_restore(self) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        orphans = C.recover_orphans(self.checkpoints)
        if orphans:
            self.log({"type": "ORPHAN_RECOVERY", "actions": orphans})
        self.log({"type": "START", "pid": os.getpid(), "organism_id": self.organism_id})

        valid, rejected = C.scan_valid_slots(self.checkpoints)
        for slot in rejected:
            self.log(
                {
                    "type": "CHECKPOINT_REJECTED",
                    "slot": slot.name,
                    "reason": slot.code,
                    "detail": slot.detail,
                }
            )

        logged_generation = self._logged_generation()
        if not valid:
            history = bool(logged_generation or C.meta_generations(self.checkpoints))
            if history or self._history_exists() or not self._genesis_authorized():
                # 方案书 §7 / §16.1：没有有效 checkpoint 必须 fail closed。
                self.log(
                    {
                        "type": "NO_VALID_CHECKPOINT",
                        "logged_generation": logged_generation,
                        "rejected": [
                            {"slot": slot.name, "reason": slot.code} for slot in rejected
                        ],
                    }
                )
                if rejected and all(C.is_schema_reject(slot.code) for slot in rejected):
                    # 方案书 §16.3：schema 不兼容不得解释成当前字段，退出 42。
                    raise P.SchemaIncompatible(
                        "all slots rejected for schema incompatibility: "
                        f"{[slot.code for slot in rejected]}"
                    )
                raise P.NoValidCheckpoint(
                    f"no slot passed validation (logged_generation={logged_generation})"
                )
            # 全新主体：第一次启动没有历史，且宿主已显式授权建立初始状态。
            # 先消费授权再写状态：若在两者之间被杀，下次启动仍然 fail closed。
            self._consume_genesis_intent()
            self.state = P.default_state(self.organism_id)
            saved = C.save_checkpoint(self.checkpoints, self.state, generation=1)
            self.max_generation_seen = saved.generation
            self.last_payload_sha = saved.payload_sha256
            self.log(
                {
                    "type": "GENESIS",
                    "generation": saved.generation,
                    "slot": saved.name,
                    "event_seq": saved.event_seq,
                }
            )
            self.log(
                {
                    "type": "CHECKPOINT_COMMITTED",
                    "generation": saved.generation,
                    "slot": saved.name,
                    "event_seq": saved.event_seq,
                }
            )
        else:
            chosen = C.choose_latest_valid(valid)
            highest = max(
                C.highest_generation(valid),
                logged_generation,
                max(C.meta_generations(self.checkpoints), default=0),
            )
            if chosen.generation < highest:
                # 方案书 §7：选择代数低于已见代数时必须留下 ROLLBACK 记录。
                self.log(
                    {
                        "type": "ROLLBACK",
                        "from_generation": highest,
                        "to_generation": chosen.generation,
                        "slot": chosen.name,
                        "event_seq": chosen.event_seq,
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
                    "event_seq": chosen.event_seq,
                }
            )

        if self.state["organism_id"] != self.organism_id:
            raise P.Inconsistent(
                f"identity changed: state={self.state['organism_id']!r} "
                f"expected={self.organism_id!r}"
            )

        self.output_seqs = P.output_seq_multiset(self.output_path)
        return self.state

    def replay_committed(self, events: list[dict]) -> int:
        """把"输出已落盘、状态未提交"的事件窗口静默补进状态。

        方案书 §8 第 2 步：output 已有该 seq 时只重放状态，不重复输出。
        """
        frontier = max(self.output_seqs, default=0)
        if self.state["event_seq"] > frontier:
            # §8 的顺序保证推出：任何被应用的事件都已经先写过 output。
            # 状态序号越过输出前沿只可能是状态被篡改，不能继续当作可信状态使用。
            raise P.Inconsistent(
                f"state event_seq {self.state['event_seq']} beyond output frontier {frontier}"
            )
        if frontier and events and frontier > events[-1]["seq"]:
            raise P.Inconsistent(
                f"output frontier {frontier} beyond input log end {events[-1]['seq']}"
            )
        applied = 0
        for event in events:
            if event["seq"] > frontier:
                break
            if event["seq"] <= self.state["event_seq"]:
                continue
            self.state = P.apply_event(self.state, event)
            applied += 1
        if frontier and frontier in self.output_seqs:
            expected = None
            for record in P.read_output_records(self.output_path):
                if record["seq"] == frontier:
                    expected = record
            if expected is None:
                raise P.Inconsistent(f"frontier {frontier} missing from output log")
            if (
                expected["counter"] != self.state["counter"]
                or expected["running_sum"] != self.state["memory"]["running_sum"]
            ):
                raise P.Inconsistent(
                    f"replay diverged at seq {frontier}: "
                    f"output counter={expected['counter']} sum={expected['running_sum']} "
                    f"state counter={self.state['counter']} "
                    f"sum={self.state['memory']['running_sum']}"
                )
        return applied

    # -- 事件处理 ---------------------------------------------------------

    def process_event(self, event: dict) -> dict | None:
        if event["seq"] in self.output_seqs:
            self.state = P.apply_event(self.state, event)
            return None
        new_state = P.apply_event(self.state, event)
        record = P.output_record_for(new_state, event)
        # 顺序不可交换：先 output + fsync，再推进内存与 checkpoint（方案书 §8）。
        P.append_jsonl(self.output_path, record)
        if self.window_delay:
            # 预注册强杀窗口：output 已 fsync、state 与 checkpoint 尚未落盘。
            time.sleep(self.window_delay)
        self.output_seqs[event["seq"]] = self.output_seqs.get(event["seq"], 0) + 1
        self.state = new_state
        self.commit()
        return record

    def commit(self) -> C.SavedSlot:
        valid, _rejected = C.scan_valid_slots(self.checkpoints)
        generation = max(C.highest_generation(valid), self.max_generation_seen) + 1
        saved = C.save_checkpoint(
            self.checkpoints,
            self.state,
            generation=generation,
            previous_sha256=self.last_payload_sha,
        )
        self.max_generation_seen = saved.generation
        self.last_payload_sha = saved.payload_sha256
        self.log(
            {
                "type": "CHECKPOINT_COMMITTED",
                "generation": saved.generation,
                "slot": saved.name,
                "event_seq": saved.event_seq,
            }
        )
        return saved

    # -- 主循环 -----------------------------------------------------------

    def write_final_state(self) -> str:
        payload = P.canonical_json_bytes(self.state)
        P.write_bytes_fsync(self.final_state_path, payload)
        return P.sha256_hex(payload)

    def run(self) -> int:
        events = P.read_input_events(self.input_path)
        self.start_or_restore()
        replayed = self.replay_committed(events)
        if replayed:
            self.log({"type": "REPLAY", "events": replayed, "event_seq": self.state["event_seq"]})
        for event in events:
            if event["seq"] <= self.state["event_seq"]:
                continue
            self.process_event(event)
            if self.post_event_delay:
                time.sleep(self.post_event_delay)
        digest = self.write_final_state()
        self.log(
            {
                "type": "STOP",
                "reason": "input_exhausted",
                "event_seq": self.state["event_seq"],
                "counter": self.state["counter"],
                "state_sha256": digest,
            }
        )
        return P.EXIT_OK


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.organism", description="CNO B0 organism")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--organism-id", default=P.DEFAULT_ORGANISM_ID)
    args = parser.parse_args(argv)

    organism = Organism(Path(args.run_dir), args.organism_id)
    try:
        return organism.run()
    except P.B0Error as exc:
        try:
            organism.log({"type": "ERROR", "code": exc.code, "detail": exc.detail})
        except OSError:
            pass
        print(f"organism error: {exc.code}: {exc.detail}", flush=True)
        return exc.exit_code
    except OSError as exc:
        print(f"organism io error: {exc}", flush=True)
        return P.EXIT_INCONCLUSIVE


if __name__ == "__main__":
    sys.exit(main())
