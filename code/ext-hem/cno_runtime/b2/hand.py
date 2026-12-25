"""B2 手：一个独立主体（自己的状态、自己的 checkpoint、自己的恢复）。

规格：`docs/B2理论关卡.md` §2.1。

一个手**不共享**：完整内部状态、未验证权重、未提交策略。
它共享的只有：带 context 的经验、失败条件、验证结果、策略版本（都经由主脑）。

每条 episode 的预算 = 4 成本单位；probe 0..5 成本 1，probe 6/7 成本 2。
"""

from __future__ import annotations

from pathlib import Path

from .. import checkpoint as C
from .. import protocol as P
from . import world as W

HAND_SCHEMA = "cno-hand/v1"
STATE_KEYS = (
    "schema",
    "organism_id",
    "event_seq",
    "hand_id",
    "world_seed",
    "role",
    "round",
    "finished_round",
    "draws",
    "verified",
    "local",
    "pending",
    "promotion_log",
    "stats",
)
STAT_KEYS = (
    "queries",
    "commits",
    "successes",
    "promotions",
    "dead_requeries",
)
GENESIS_INTENT = "hand_genesis.json"

VALIDATION_TWO_ACCEPTS = 2


def default_hand_state(hand_id: str, role: str, seed: int) -> dict:
    return {
        "schema": HAND_SCHEMA,
        "organism_id": str(hand_id),
        "event_seq": 0,
        "hand_id": str(hand_id),
        "world_seed": int(seed),
        "role": str(role),
        "round": 0,
        "finished_round": -1,
        "draws": 0,
        "verified": {},
        "local": {},
        "pending": {},
        "promotion_log": [],
        "stats": {key: 0 for key in STAT_KEYS},
    }


def validate_hand_state(state, where: str = "hand_state") -> dict:
    if not isinstance(state, dict):
        raise P.Inconsistent(f"{where}: not a dict")
    if state.get("schema") != HAND_SCHEMA:
        raise P.SchemaIncompatible(f"{where}: schema {state.get('schema')!r}")
    if set(state.keys()) != set(STATE_KEYS) or len(state) != len(STATE_KEYS):
        raise P.Inconsistent(f"{where}: keyset mismatch")
    if not isinstance(state["hand_id"], str) or not state["hand_id"]:
        raise P.Inconsistent(f"{where}: bad hand_id")
    if state["role"] not in W.ROLES:
        raise P.Inconsistent(f"{where}: bad role")
    for key in ("world_seed", "round", "draws"):
        if not P.is_int(state[key]) or state[key] < 0:
            raise P.Inconsistent(f"{where}: {key} must be a non-negative int")
    if not P.is_int(state["event_seq"]) or state["event_seq"] < 0:
        raise P.Inconsistent(f"{where}: event_seq must be a non-negative int")
    if not P.is_int(state["finished_round"]) or state["finished_round"] < -1:
        raise P.Inconsistent(f"{where}: finished_round out of domain")
    if not isinstance(state["organism_id"], str) or not state["organism_id"]:
        raise P.Inconsistent(f"{where}: bad organism_id")
    if not isinstance(state["verified"], dict):
        raise P.Inconsistent(f"{where}: verified must be a dict")
    for context_key, value in state["verified"].items():
        if not P.is_int(value) or not (0 <= value < 8):
            raise P.Inconsistent(f"{where}: verified k out of range")
    if not isinstance(state["local"], dict):
        raise P.Inconsistent(f"{where}: local must be a dict")
    for context_key, table in state["local"].items():
        if not isinstance(table, dict):
            raise P.Inconsistent(f"{where}: local table must be a dict")
        for code_key, cell in table.items():
            if not isinstance(cell, list) or len(cell) != 2:
                raise P.Inconsistent(f"{where}: local cell malformed")
            if not all(P.is_int(value) and value >= 0 for value in cell):
                raise P.Inconsistent(f"{where}: local counts malformed")
    if not isinstance(state["promotion_log"], list):
        raise P.Inconsistent(f"{where}: promotion_log must be a list")
    if not isinstance(state["pending"], dict):
        raise P.Inconsistent(f"{where}: pending must be a dict")
    for context_key, code in state["pending"].items():
        if not P.is_int(code) or not (0 <= code < W.ROUTE_COUNT):
            raise P.Inconsistent(f"{where}: pending code out of range")
    if set(state["stats"].keys()) != set(STAT_KEYS) or len(state["stats"]) != len(STAT_KEYS):
        raise P.Inconsistent(f"{where}: stats keyset mismatch")
    for name, value in state["stats"].items():
        if not P.is_int(value) or value < 0:
            raise P.Inconsistent(f"{where}: stats.{name} must be a non-negative int")
    return state


class Hand:
    def __init__(self, run_dir: Path, *, hand_id: str, role: str, seed: int,
                 has_own_ledger: bool = False) -> None:
        self.run_dir = Path(run_dir)
        self.hand_id = hand_id
        self.role = role
        self.seed = int(seed)
        self.has_own_ledger = bool(has_own_ledger)  # A 组：本地就是真相来源
        self.checkpoints = self.run_dir / "hand_checkpoints"
        self.state: dict = {}
        self.max_generation_seen = 0
        self.last_payload_sha = ""

    # -- 生命周期 ---------------------------------------------------------

    def start_or_restore(self) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        C.recover_orphans(self.checkpoints)
        valid, rejected = C.scan_valid_slots(self.checkpoints, validate_hand_state)
        if not valid:
            intent = self.run_dir / GENESIS_INTENT
            if not intent.exists():
                raise P.NoValidCheckpoint(
                    f"no valid hand checkpoint (rejected={[s.code for s in rejected]})"
                )
            intent.unlink()
            self.state = default_hand_state(self.hand_id, self.role, self.seed)
            saved = C.save_checkpoint(
                self.checkpoints, self.state, generation=1, validator=validate_hand_state
            )
            self.max_generation_seen = saved.generation
            self.last_payload_sha = saved.payload_sha256
            return self.state
        chosen = C.choose_latest_valid(valid)
        highest = max(C.highest_generation(valid), max(C.meta_generations(self.checkpoints), default=0))
        self.state = chosen.state
        self.max_generation_seen = max(highest, chosen.generation)
        self.last_payload_sha = chosen.payload_sha256
        return self.state

    def checkpoint(self) -> C.SavedSlot:
        self.state["event_seq"] = int(self.state["event_seq"]) + 1
        generation = self.max_generation_seen + 1
        saved = C.save_checkpoint(
            self.checkpoints,
            self.state,
            generation=generation,
            previous_sha256=self.last_payload_sha,
            validator=validate_hand_state,
        )
        self.max_generation_seen = saved.generation
        self.last_payload_sha = saved.payload_sha256
        return saved

    def state_digest(self) -> str:
        return P.sha256_hex(P.canonical_json_bytes(self.state))

    # -- 本地账本（A 组） -------------------------------------------------

    def local_counts(self, context: int, probe: int, transform: int) -> tuple[int, int]:
        cell = self.state["local"].get(str(int(context)), {}).get(
            str(W.pair_code(probe, transform))
        )
        return (0, 0) if cell is None else (int(cell[0]), int(cell[1]))

    def local_rejected(self, context: int) -> set[int]:
        table = self.state["local"].get(str(int(context)), {})
        return {int(code) for code, cell in table.items() if int(cell[1]) > 0}

    def local_visits(self, context: int) -> dict[int, int]:
        table = self.state["local"].get(str(int(context)), {})
        return {int(code): int(cell[0]) + int(cell[1]) for code, cell in table.items()}

    def _record_local(self, context: int, probe: int, transform: int, accepted: bool) -> None:
        table = self.state["local"].setdefault(str(int(context)), {})
        cell = table.setdefault(str(W.pair_code(probe, transform)), [0, 0])
        cell[0 if accepted else 1] += 1

    def _maybe_promote_local(self, context: int, probe: int, transform: int) -> None:
        if not self.has_own_ledger:
            return
        accepts, rejects = self.local_counts(context, probe, transform)
        if rejects == 0 and accepts >= VALIDATION_TWO_ACCEPTS:
            k = (int(transform) - int(probe)) % 8
            if str(int(context)) not in self.state["verified"]:
                self.state["verified"][str(int(context))] = int(k)
                self.state["promotion_log"].append([int(context), int(k)])
                self.state["stats"]["promotions"] += 1

    # -- 一个 episode -----------------------------------------------------

    def _verified(self, context: int, brain) -> int | None:
        if self.has_own_ledger or brain is None:
            value = self.state["verified"].get(str(int(context)))
            return None if value is None else int(value)
        return brain.verified(int(context))

    def _choose_pair(self, context: int, brain) -> tuple[int, int] | None:
        if brain is not None and not self.has_own_ledger:
            visits = brain.visit_counts(context)
            dead = brain.rejected_pairs(context)
        else:
            visits = self.local_visits(context)
            dead = self.local_rejected(context)
        probe_visits: dict[int, int] = {}
        for code, count in visits.items():
            probe = int(code) // 8
            probe_visits[probe] = probe_visits.get(probe, 0) + int(count)
        best = None
        best_score = None
        for code in range(W.ROUTE_COUNT):
            if code in dead:
                continue
            probe = code // 8
            score = (visits.get(code, 0), probe_visits.get(probe, 0), W.route_cost(code),
                     W.interleave(code))
            if best_score is None or score < best_score:
                best, best_score = code, score
        if best is None:
            return None
        return W.decode_pair(best)

    def play_episode(self, context: int, brain, collective_dead: dict[int, set[int]],
                     need_accepts: int = VALIDATION_TWO_ACCEPTS, reward_fn=None) -> dict:
        """一个 episode。提交奖励由**环境**（测试器侧）给：手自己不知道路线真值。"""
        if reward_fn is None:
            raise ValueError("play_episode requires reward_fn (the environment owns the truth)")
        metrics = {"queries": 0, "success": 0, "dead_requeries": 0}
        budget = W.EPISODE_BUDGET

        # Validator：优先复现**别的**手只接受过一次的候选（"至少一个独立手重现"）
        replicate = None
        if brain is not None and self.role == "validator" and not self.has_own_ledger:
            pending = brain.unconfirmed_accepts(context)
            if pending:
                replicate = pending[0]
        # 自我确认必须跨 episode 存活：上一 episode 预算用尽时留下的待确认路线
        if replicate is None:
            own_pending = self.state["pending"].get(str(int(context)))
            if own_pending is not None:
                replicate = W.decode_pair(int(own_pending))

        k = self._verified(context, brain)
        if k is not None:
            probe, transform = 0, int(k) % 8
            reward = int(reward_fn(context, probe, transform))
            if reward == 0:
                self._falsify(context, probe, transform, brain)
            self.state["stats"]["commits"] += 1
            self.state["stats"]["successes"] += reward
            metrics["success"] = reward
            return metrics

        accept_counts: dict[tuple[int, int], int] = {}
        while True:
            if replicate is not None:
                pair = replicate
                replicate = None
            else:
                pair = self._choose_pair(context, brain)
            if pair is None:
                break
            code = W.pair_code(*pair)
            cost = W.route_cost(code)
            if cost > budget:
                break
            budget -= cost
            if code in collective_dead.get(int(context), set()):
                self.state["stats"]["dead_requeries"] += 1
                metrics["dead_requeries"] += 1
            draw = int(self.state["draws"])
            self.state["draws"] = draw + 1
            accepted = W.accepts(self.seed, draw, context, *pair)
            metrics["queries"] += 1
            self.state["stats"]["queries"] += 1
            self._report_observation(context, pair, accepted, brain)
            if accepted:
                accept_counts[pair] = accept_counts.get(pair, 0) + 1
                if accept_counts[pair] < need_accepts:
                    replicate = pair  # 自我确认：同一 (情境,路线) 再查一次才算数
                    self.state["pending"][str(int(context))] = code
                else:
                    self.state["pending"].pop(str(int(context)), None)
            else:
                collective_dead.setdefault(int(context), set()).add(code)
                if replicate == pair:
                    replicate = None
                if self.state["pending"].get(str(int(context))) == code:
                    self.state["pending"].pop(str(int(context)), None)

        if accept_counts:
            probe, transform = max(accept_counts.items(), key=lambda item: (item[1], -W.pair_code(*item[0])))[0]
        else:
            guess = self._choose_pair(context, brain)
            probe, transform = (0, 0) if guess is None else guess
        reward = int(reward_fn(context, probe, transform))
        if reward == 0:
            self._falsify(context, probe, transform, brain)
        self.state["stats"]["commits"] += 1
        self.state["stats"]["successes"] += reward
        metrics["success"] = reward
        return metrics

    # -- 经验上报 ---------------------------------------------------------

    def _report_observation(self, context: int, pair: tuple[int, int], accepted: bool, brain) -> None:
        if brain is not None and not self.has_own_ledger:
            trial_id = f"{self.hand_id}:{self.state['round']}:{pair[0]}:{pair[1]}:{self.state['draws']}"
            brain.submit(
                hand_id=self.hand_id,
                trial_id=trial_id,
                context=int(context),
                probe=pair[0],
                transform=pair[1],
                accepted=bool(accepted),
                cost=W.route_cost(W.pair_code(*pair)),
                brain_version=int(brain.state["version"]),
            )
            return
        self._record_local(context, pair[0], pair[1], accepted)
        self._maybe_promote_local(context, pair[0], pair[1])

    def _falsify(self, context: int, probe: int, transform: int, brain) -> None:
        """提交失败 ⇒ 上报一条拒绝，让主脑/本地把该策略回滚。手**不查真值**。"""
        if brain is not None and not self.has_own_ledger:
            trial_id = f"{self.hand_id}:commitfail:{self.state['round']}:{context}"
            brain.submit(
                hand_id=self.hand_id,
                trial_id=trial_id,
                context=int(context),
                probe=int(probe),
                transform=int(transform),
                accepted=False,
                cost=0,
                brain_version=int(brain.state["version"]),
            )
            return
        self.state["verified"].pop(str(int(context)), None)
        self._record_local(int(context), int(probe), int(transform), False)
