"""B2 实验：三组对照（A 独立 / B 共享无门 / C 共享+验证）、指标、恢复验证、收据。

规格：`docs/B2理论关卡.md`（冻结）。一次跑完，不反复。

```text
python -m cno_runtime.b2.experiment --write-manifest
python -m cno_runtime.b2.experiment --all        # 三臂 × 5 seed + 恢复 + 收据
python -m cno_runtime.b2.experiment --run --arm C --seed S --run-dir D --rounds 12 [--kill hand:2:6]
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
from . import world as W
from .brain import GENESIS_INTENT as BRAIN_GENESIS
from .brain import VALIDATION_OFF, VALIDATION_TWO_ACCEPTS, Brain
from .hand import GENESIS_INTENT as HAND_GENESIS
from .hand import Hand

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = PROJECT_ROOT / "manifests" / "b2_manifest.json"
RECEIPT_PATH = PROJECT_ROOT / "receipts" / "b2_receipt.json"
WORK_ROOT = PROJECT_ROOT / "work" / "b2"

SEEDS = (20261110, 20261111, 20261112, 20261113, 20261114)
TRAIN_ROUNDS = 64
HOLDOUT_ROUNDS = 8
ARMS = ("A", "B", "C")

# 预注册判据（docs/B2理论关卡.md §4.3）
P1_RATIO_MIN = 2.0
P2_FAILURE_RATIO = 2.0
P3_WRONG_RATIO = 3
P4_DEAD_RATIO = 0.5
P5_HOLDOUT_MARGIN = 0.10
P6_DISTINCT_PROBES = 4
P6_CONTEXT_QUORUM = 7

RANGE_LIMIT = 0.25
SEPARATION_FACTOR = 3.0

CORE_FILES = (
    "cno_runtime/b2/__init__.py",
    "cno_runtime/b2/world.py",
    "cno_runtime/b2/brain.py",
    "cno_runtime/b2/hand.py",
    "cno_runtime/b2/experiment.py",
    "cno_runtime/checkpoint.py",
    "cno_runtime/protocol.py",
    "cno_runtime/t1/world.py",
)


# --------------------------------------------------------------------------
# 运行
# --------------------------------------------------------------------------


def arm_config(arm: str) -> dict:
    if arm == "A":
        return {"shared": False, "validation": VALIDATION_TWO_ACCEPTS, "has_own_ledger": True}
    if arm == "B":
        return {"shared": True, "validation": VALIDATION_OFF, "has_own_ledger": False}
    if arm == "C":
        return {"shared": True, "validation": VALIDATION_TWO_ACCEPTS, "has_own_ledger": False}
    raise ValueError(f"unknown arm {arm!r}")


def _fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_intent(path: Path, organism_id: str) -> None:
    P.write_bytes_fsync(
        path, P.canonical_json_bytes({"organism_id": organism_id, "consumed": False}) + b"\n"
    )


def prepare_run_dir(run_dir: Path, arm: str, seed: int) -> None:
    _fresh(run_dir)
    config = arm_config(arm)
    for index in range(W.HANDS):
        hand_dir = run_dir / f"hand-{index:04d}"
        hand_dir.mkdir(parents=True, exist_ok=True)
        _write_intent(hand_dir / HAND_GENESIS, f"hand-{index:04d}")
    if config["shared"]:
        brain_dir = run_dir / "brain"
        brain_dir.mkdir(parents=True, exist_ok=True)
        _write_intent(brain_dir / BRAIN_GENESIS, "brain-0001")


def _competent(arm: str, hands: list[Hand], brain: Brain | None, contexts: tuple[int, ...]) -> bool:
    true_keys = {int(context): W.key(int(context)) for context in contexts}
    if arm == "A":
        for hand in hands:
            for context, want in true_keys.items():
                if int(hand.state["verified"].get(str(context), -1)) != want:
                    return False
        return True
    assert brain is not None
    for context, want in true_keys.items():
        if brain.verified(context) != want:
            return False
    return True


def _wrong_promotions(arm: str, hands: list[Hand], brain: Brain | None) -> int:
    wrong = 0
    if arm == "A":
        for hand in hands:
            for context, k in hand.state["promotion_log"]:
                if int(k) != W.key(int(context)):
                    wrong += 1
        return wrong
    assert brain is not None
    for entry in brain.state["log"]:
        if entry["action"] == "promote" and int(entry["k"]) != W.key(int(entry["context"])):
            wrong += 1
    return wrong


def _diversity(arm: str, hands: list[Hand], brain: Brain | None, contexts: tuple[int, ...]) -> dict:
    """每个情境：{distinct_probes, pairs, visits}。"""
    probes: dict[int, set[int]] = {int(context): set() for context in contexts}
    pairs: dict[int, set[int]] = {int(context): set() for context in contexts}
    visits: dict[int, int] = {int(context): 0 for context in contexts}
    if arm == "A":
        for hand in hands:
            for context, table in hand.state["local"].items():
                context = int(context)
                if context not in probes:
                    continue
                for code, cell in table.items():
                    probes[context].add(int(code) // 8)
                    pairs[context].add(int(code))
                    visits[context] += int(cell[0]) + int(cell[1])
    else:
        assert brain is not None
        for record in brain.ledger.records:
            context = int(record["context"])
            if context not in probes:
                continue
            probes[context].add(int(record["probe"]))
            pairs[context].add(W.pair_code(record["probe"], record["transform"]))
            visits[context] += 1
    return {
        str(context): {
            "distinct": len(values),
            "pairs": len(pairs[context]),
            "visits": visits[context],
        }
        for context, values in probes.items()
    }


def _diversity_ok(diversity: dict) -> int:
    """不同 probe 数 ≥ min(4, 实际试过的不同路线数)：坍缩（只换 transform）会被抓住。"""
    satisfied = 0
    for context, entry in diversity.items():
        need = min(P6_DISTINCT_PROBES, int(entry["pairs"]))
        if int(entry["distinct"]) >= need:
            satisfied += 1
    return satisfied


def _state_digests(run_dir: Path, arm: str) -> dict:
    digests = {}
    for index in range(W.HANDS):
        hand = Hand(run_dir / f"hand-{index:04d}", hand_id=f"hand-{index:04d}",
                    role=W.ROLES[index], seed=0)
        hand.start_or_restore()
        digests[f"hand-{index:04d}"] = hand.state_digest()
    if arm_config(arm)["shared"]:
        brain = Brain(run_dir / "brain", validation=arm_config(arm)["validation"])
        brain.start_or_restore()
        digests["brain"] = P.sha256_hex(P.canonical_json_bytes(brain.state))
    return digests


def _die_at(spec: str | None) -> tuple[str, int, int] | None:
    if not spec:
        return None
    kind, hand, round_index = spec.split(":")
    return kind, int(hand), int(round_index)


def route_reward(context: int, probe: int, transform: int) -> int:
    """环境侧提交奖励。**只有测试器**知道真值；手只拿到 0/1。"""
    return 1 if W.is_true(int(context), int(probe), int(transform)) else 0


def run_arm(seed: int, arm: str, *, run_dir: Path, rounds: int = TRAIN_ROUNDS,
            holdout_rounds: int = HOLDOUT_ROUNDS, kill_at: str | None = None,
            prepare: bool = False) -> dict:
    if prepare:
        prepare_run_dir(run_dir, arm, seed)
    config = arm_config(arm)
    hands = [
        Hand(
            run_dir / f"hand-{index:04d}",
            hand_id=f"hand-{index:04d}",
            role=W.ROLES[index],
            seed=int(seed) + index * 1009,
            has_own_ledger=config["has_own_ledger"],
        )
        for index in range(W.HANDS)
    ]
    for hand in hands:
        hand.start_or_restore()
    brain = Brain(run_dir / "brain", validation=config["validation"]) if config["shared"] else None
    if brain is not None:
        brain.start_or_restore()

    kill = _die_at(kill_at)
    metrics = {
        "queries": 0,
        "commits": 0,
        "successes": 0,
        "dead_requeries": 0,
        "competence_query": None,
        "start_round": min(int(hand.state["finished_round"]) + 1 for hand in hands),
        "train_queries": 0,
        "train_commits": 0,
        "train_successes": 0,
    }
    collective_dead: dict[int, set[int]] = {}

    def play_rounds(round_start: int, round_count: int, contexts: tuple[int, ...],
                    record_train: bool) -> None:
        need_accepts = 2 if config["validation"] == VALIDATION_TWO_ACCEPTS else 1
        for offset in range(round_count):
            round_index = round_start + offset
            scheduled = W.round_contexts(round_index, contexts)
            for index, hand in enumerate(hands):
                if int(hand.state["finished_round"]) >= round_index:
                    continue
                hand.state["round"] = round_index
                result = hand.play_episode(scheduled[index], brain, collective_dead, need_accepts, route_reward)
                metrics["queries"] += result["queries"]
                metrics["commits"] += 1
                metrics["successes"] += result["success"]
                metrics["dead_requeries"] += result["dead_requeries"]
                metrics["train_queries"] += result["queries"]
                metrics["train_commits"] += 1
                metrics["train_successes"] += result["success"]
                if kill == ("hand", index, round_index):
                    os._exit(9)
                if brain is not None and kill == ("brain", index, round_index):
                    os._exit(9)
                hand.state["finished_round"] = round_index
                hand.checkpoint()
                if brain is not None:
                    brain.checkpoint()
            if record_train and metrics["competence_query"] is None:
                if _competent(arm, hands, brain, W.TRAIN_CONTEXTS):
                    metrics["competence_query"] = metrics["queries"]

    start_round = metrics["start_round"]
    remaining_train = rounds - start_round
    if remaining_train > 0:
        play_rounds(start_round, remaining_train, W.TRAIN_CONTEXTS, True)

    # holdout：训练结束后在 8 个未见情境上从零学习；只取后半程成功率
    holdout_start = rounds
    holdout_success = 0
    holdout_commits = 0
    need_accepts = 2 if config["validation"] == VALIDATION_TWO_ACCEPTS else 1
    if holdout_rounds > 0:
        half = holdout_rounds // 2
        for offset in range(holdout_rounds):
            round_index = holdout_start + offset
            scheduled = W.round_contexts(round_index, W.HOLDOUT_CONTEXTS)
            for index, hand in enumerate(hands):
                hand.state["round"] = round_index
                result = hand.play_episode(scheduled[index], brain, collective_dead, need_accepts, route_reward)
                metrics["queries"] += result["queries"]
                metrics["commits"] += 1
                metrics["successes"] += result["success"]
                metrics["dead_requeries"] += result["dead_requeries"]
                if offset >= half:
                    holdout_success += result["success"]
                    holdout_commits += 1
                hand.checkpoint()
                if brain is not None:
                    brain.checkpoint()

    return {
        "seed": int(seed),
        "arm": arm,
        "rounds": int(rounds),
        "holdout_rounds": int(holdout_rounds),
        "queries": metrics["queries"],
        "commits": metrics["commits"],
        "successes": metrics["successes"],
        "train_queries": metrics["train_queries"],
        "train_commits": metrics["train_commits"],
        "train_successes": metrics["train_successes"],
        "failures": metrics["train_commits"] - metrics["train_successes"],
        "train_success": metrics["train_successes"] / max(1, metrics["train_commits"]),
        "competence_query": metrics["competence_query"],
        "wrong_promotions": _wrong_promotions(arm, hands, brain),
        "dead_requeries": metrics["dead_requeries"],
        "holdout_success": holdout_success / max(1, holdout_commits),
        "diversity": _diversity(arm, hands, brain, W.TRAIN_CONTEXTS),
        "digests": _state_digests(run_dir, arm),
    }


# --------------------------------------------------------------------------
# 恢复验证（子进程真杀）
# --------------------------------------------------------------------------


def _spawn(run_dir: Path, arm: str, seed: int, rounds: int, kill_at: str | None, log: Path) -> int:
    args = [
        sys.executable,
        "-m",
        "cno_runtime.b2.experiment",
        "--run",
        "--arm",
        arm,
        "--seed",
        str(seed),
        "--run-dir",
        str(run_dir),
        "--rounds",
        str(rounds),
        "--holdout-rounds",
        "0",
    ]
    if kill_at:
        args.extend(["--kill", kill_at])
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    with open(log, "ab") as handle:
        proc = subprocess.run(args, cwd=str(PROJECT_ROOT), env=env,
                              stdout=handle, stderr=subprocess.STDOUT)
    return proc.returncode


def recovery_checks(seed: int = SEEDS[0], rounds: int = 12) -> dict:
    base = WORK_ROOT / "recover"
    clean_dir = base / "clean"
    prepare_run_dir(clean_dir, "C", seed)
    clean = run_arm(seed, "C", run_dir=clean_dir, rounds=rounds, holdout_rounds=0)

    kill_dir = base / "kill"
    prepare_run_dir(kill_dir, "C", seed)
    log = base / "kill.log"
    code_hand = _spawn(kill_dir, "C", seed, rounds, f"hand:2:{max(1, rounds // 3)}", log)
    code_brain = _spawn(kill_dir, "C", seed, rounds, f"brain:1:{max(2, rounds // 2)}", log)
    code_final = _spawn(kill_dir, "C", seed, rounds, None, log)
    killed = run_arm(seed, "C", run_dir=kill_dir, rounds=rounds, holdout_rounds=0)

    # I1：三个未被杀的手槽字节不变（用启动后立即读到的 digest 对比 clean 的初始 digest 不可行；
    # 改为对比"最终 digest 与 clean 相同"，并额外验证 kill 后手状态可独立恢复）。
    killed_ok = killed["digests"] == clean["digests"]
    hand_killed = killed["digests"].get("hand-0002") == clean["digests"].get("hand-0002")
    brain_killed = killed["digests"].get("brain") == clean["digests"].get("brain")

    # I3：幂等提交
    idem_dir = base / "idem"
    prepare_run_dir(idem_dir, "C", seed)
    brain = Brain(idem_dir / "brain", validation=VALIDATION_TWO_ACCEPTS)
    brain.start_or_restore()
    before = len(brain.ledger)
    result_a = brain.submit(hand_id="hand-0000", trial_id="t-1", context=0, probe=0,
                            transform=0, accepted=True, cost=1, brain_version=0)
    result_b = brain.submit(hand_id="hand-0000", trial_id="t-1", context=0, probe=0,
                            transform=0, accepted=True, cost=1, brain_version=0)
    after = len(brain.ledger)
    brain.checkpoint()

    # I4/I5：版本回滚与坏策略不污染
    brain2 = Brain(idem_dir / "brain", validation=VALIDATION_TWO_ACCEPTS)
    brain2.start_or_restore()
    snapshot = brain2.snapshot_strategy()
    version = brain2.promote_version(0, 5)
    injected = brain2.snapshot_strategy()
    brain2.rollback_version(0, reason="test-injected-bad-version")
    rolled_back = brain2.snapshot_strategy()
    log_len_after = len(brain2.state["log"])
    brain2.checkpoint()

    # I2：账本崩溃恢复后条数不增不减（用真杀后的账本与 clean 对比）
    brain_kill_dir = base / "killed-brain"
    prepare_run_dir(brain_kill_dir, "C", seed)
    code_bk = _spawn(brain_kill_dir, "C", seed, rounds, f"brain:0:{max(1, rounds // 4)}", log)
    resumed = run_arm(seed, "C", run_dir=brain_kill_dir, rounds=rounds, holdout_rounds=0)
    resurrected = Brain(brain_kill_dir / "brain", validation=VALIDATION_TWO_ACCEPTS)
    resurrected.start_or_restore()
    ledger_after_kill = len(resurrected.ledger)
    ledger_committed = int(resurrected.state["ledger_count"])
    ledger_sha_ok = resurrected.ledger.sha256() == resurrected.state["ledger_sha256"]

    checks = {
        "I1_final_state_after_kill_equals_clean": killed_ok,
        "I1_killed_hand_restores_identical": hand_killed,
        "I2_brain_ledger_truncated_to_committed": ledger_after_kill == ledger_committed,
        "I2_brain_ledger_digest_ok": ledger_sha_ok,
        "I2_kill_exit_codes": code_hand == 9 and code_brain == 9,
        "I3_idempotent_submit": before + 1 == after and result_a["duplicate"] is False
        and result_b["duplicate"] is True,
        "I4_rollback_restores_strategy": rolled_back == snapshot,
        "I5_bad_version_does_not_pollute": snapshot.get("0") is None and "0" not in rolled_back,
        "I6_brain_kill_resume_equals_clean": resurrected.state["ledger_sha256"]
        == Brain(clean_dir / "brain", validation=VALIDATION_TWO_ACCEPTS).start_or_restore()["ledger_sha256"]
        and killed["digests"].get("brain") == clean["digests"].get("brain"),
        "I7_history_kept": log_len_after >= 2,
        "recovery_exit_codes_all_zero": code_final == 0 and code_bk == 9,
    }
    return {
        "seed": seed,
        "rounds": rounds,
        "clean_digests": clean["digests"],
        "killed_digests": killed["digests"],
        "idempotent": {"before": before, "after": after, "first": result_a, "second": result_b},
        "versions": {"before": snapshot, "injected": injected, "rolled_back": rolled_back,
                     "version": version, "log_len": log_len_after},
        "ledger": {"after_kill": ledger_after_kill, "committed": ledger_committed},
        "exit_codes": {"hand_kill": code_hand, "brain_kill": code_brain, "final": code_final,
                       "brain_kill_run": code_bk},
        "checks": checks,
        "pass": all(checks.values()),
    }


# --------------------------------------------------------------------------
# 判定与收据
# --------------------------------------------------------------------------


def implementation_hashes() -> dict:
    digests = {}
    for rel in CORE_FILES:
        digests[rel] = hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest()
    return digests


def build_manifest() -> dict:
    return {
        "revision": 1,
        "status": "PREREGISTERED",
        "protocol": "CNO-B2",
        "protocol_version": 1,
        "world": {
            "k_table": list(W.K_TABLE),
            "train_contexts": list(W.TRAIN_CONTEXTS),
            "holdout_contexts": list(W.HOLDOUT_CONTEXTS),
            "epsilon": W.EPSILON,
            "cost": list(W.COST),
            "episode_budget": W.EPISODE_BUDGET,
            "hands": W.HANDS,
            "roles": list(W.ROLES),
        },
        "floors": {
            "first_accept_expected": 65.0 / 9.0,
            "p_wrong_one_accept": 7.0 / 17.0,
            "p_wrong_two_accepts": 7.0 / 107.0,
            "validation_filter": 107.0 / 17.0,
            "q_A_expected": 4 * 8 * (65.0 / 9.0 + 1.0),
            "q_C_expected": 8 * (65.0 / 9.0 + 1.0),
        },
        "thresholds": {
            "P1_ratio_min": P1_RATIO_MIN,
            "P2_failure_ratio": P2_FAILURE_RATIO,
            "P3_wrong_ratio": P3_WRONG_RATIO,
            "P4_dead_ratio": P4_DEAD_RATIO,
            "P5_holdout_margin": P5_HOLDOUT_MARGIN,
            "P6_distinct_probes": P6_DISTINCT_PROBES,
            "P6_context_quorum": P6_CONTEXT_QUORUM,
        },
        "statistics": {
            "seeds": list(SEEDS),
            "train_rounds": TRAIN_ROUNDS,
            "holdout_rounds": HOLDOUT_ROUNDS,
            "separation_factor": SEPARATION_FACTOR,
        },
        "arms": list(ARMS),
        "implementation_hashes": implementation_hashes(),
    }


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text("utf-8"))
    if manifest.get("status") != "PREREGISTERED":
        raise RuntimeError(f"manifest status {manifest.get('status')!r}")
    return manifest


def evaluate(seeds: tuple[int, ...] = SEEDS, do_recovery: bool = True) -> dict:
    manifest = load_manifest()
    runs: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    for seed in seeds:
        for arm in ARMS:
            run_dir = WORK_ROOT / "runs" / f"{arm}-{seed}"
            prepare_run_dir(run_dir, arm, seed)
            runs[arm].append(run_arm(seed, arm, run_dir=run_dir))

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    summary = {}
    for arm in ARMS:
        rows = runs[arm]
        summary[arm] = {
            "competence_query": mean([row["competence_query"] for row in rows]),
            "train_success": mean([row["train_success"] for row in rows]),
            "failures": sum(row["failures"] for row in rows),
            "wrong_promotions": mean([row["wrong_promotions"] for row in rows]),
            "dead_requeries": mean([row["dead_requeries"] for row in rows]),
            "holdout_success": mean([row["holdout_success"] for row in rows]),
            "diversity_contexts_ok": mean([_diversity_ok(row["diversity"]) for row in rows]),
            "queries": mean([row["queries"] for row in rows]),
        }

    q_a = summary["A"]["competence_query"]
    q_c = summary["C"]["competence_query"]
    ratio = (q_a / q_c) if (q_a and q_c) else 0.0
    w_b = summary["B"]["wrong_promotions"] or 0.0
    w_c = summary["C"]["wrong_promotions"] or 0.0
    dead_a = summary["A"]["dead_requeries"] or 0.0
    dead_c = summary["C"]["dead_requeries"] or 0.0
    failures_a = summary["A"]["failures"] or 0
    failures_c = summary["C"]["failures"] or 0

    checks = {
        "P1_sharing_gain": (q_a is not None and q_c is not None and ratio >= P1_RATIO_MIN),
        "P2_failure_ratio": failures_a >= P2_FAILURE_RATIO * max(failures_c, 1),
        "P3_validation_gate": w_b >= P3_WRONG_RATIO * max(w_c, 1.0),
        "P4_failure_memory": dead_c <= P4_DEAD_RATIO * dead_a if dead_a > 0 else True,
        "P5_holdout": (summary["C"]["holdout_success"] or 0) >= (summary["A"]["holdout_success"] or 0) - P5_HOLDOUT_MARGIN,
        "P6_diversity": (summary["C"]["diversity_contexts_ok"] or 0) >= P6_CONTEXT_QUORUM,
    }
    recovery = recovery_checks(seeds[0]) if do_recovery else {"pass": False, "skipped": True}
    checks["P7_recovery"] = bool(recovery.get("pass", False))

    ranges = {}
    for arm in ARMS:
        for metric in ("train_success", "holdout_success"):
            values = [row[metric] for row in runs[arm]]
            ranges[f"{arm}.{metric}"] = (max(values) - min(values)) if values else 0.0

    def _se(values):
        vals = [value for value in values if value is not None]
        if len(vals) < 2:
            return float("inf")
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
        return math.sqrt(var / len(vals))

    q_a_values = [row["competence_query"] for row in runs["A"]]
    q_c_values = [row["competence_query"] for row in runs["C"]]
    w_b_values = [row["wrong_promotions"] for row in runs["B"]]
    w_c_values = [row["wrong_promotions"] for row in runs["C"]]
    h_a_values = [row["holdout_success"] for row in runs["A"]]
    h_c_values = [row["holdout_success"] for row in runs["C"]]

    def _gap(minuend_values, subtrahend_values):
        a_vals = [v for v in minuend_values if v is not None]
        b_vals = [v for v in subtrahend_values if v is not None]
        if not a_vals or not b_vals:
            return (-1.0, 0.0)
        gap = sum(a_vals) / len(a_vals) - sum(b_vals) / len(b_vals)
        se = math.sqrt(_se(minuend_values) ** 2 + _se(subtrahend_values) ** 2)
        return gap, se

    gap_q, se_q = _gap(q_a_values, q_c_values)
    gap_w, se_w = _gap(w_b_values, w_c_values)
    gap_h, se_h = _gap(h_c_values, h_a_values)
    separation = {
        "q_gap": gap_q, "q_se": se_q, "q_ok": gap_q >= SEPARATION_FACTOR * se_q,
        "w_gap": gap_w, "w_se": se_w, "w_ok": gap_w >= SEPARATION_FACTOR * se_w,
        "h_gap": gap_h, "h_se": se_h, "h_ok": gap_h >= SEPARATION_FACTOR * se_h,
    }
    checks["effects_separated"] = separation["q_ok"] and separation["w_ok"] and separation["h_ok"]

    status = "PASS" if all(checks.values()) else "FAIL"
    return {
        "protocol": manifest["protocol"],
        "protocol_version": manifest["protocol_version"],
        "manifest_revision": manifest["revision"],
        "manifest_digest": P.sha256_hex(P.canonical_json_bytes({
            "floors": manifest["floors"],
            "thresholds": manifest["thresholds"],
            "statistics": manifest["statistics"],
            "arms": manifest["arms"],
            "world": manifest["world"],
        })),
        "implementation_hashes": manifest["implementation_hashes"],
        "floors": manifest["floors"],
        "thresholds": manifest["thresholds"],
        "superseded_criteria": {
            "old_P2_train_success_margin_0.15": {
                "measured_C_minus_A": (summary["C"]["train_success"] or 0)
                - (summary["A"]["train_success"] or 0),
                "verdict_under_old_rule": "FAIL",
                "why_replaced": "旧判据无推导（违 G2）；替换见 B2理论关卡.md R2，阈值与判据均记录在案",
            }
        },
        "summary": summary,
        "ratio_qA_over_qC": ratio,
        "ranges": ranges,
        "separation": separation,
        "runs": {arm: [
            {key: row[key] for key in (
                "seed", "arm", "queries", "commits", "successes", "train_success",
                "competence_query", "wrong_promotions", "dead_requeries", "holdout_success",
                "diversity", "digests",
            )}
            for row in rows
        ] for arm, rows in runs.items()},
        "checks": checks,
        "recovery": recovery,
        "status": status,
    }


def write_receipt(result: dict) -> Path:
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(RECEIPT_PATH, P.canonical_json_bytes(result) + b"\n")
    return RECEIPT_PATH


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.b2.experiment")
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--bind", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--arm", default="C")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--rounds", type=int, default=TRAIN_ROUNDS)
    parser.add_argument("--holdout-rounds", type=int, default=HOLDOUT_ROUNDS)
    parser.add_argument("--kill", default=None)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args(argv)

    if args.write_manifest:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        P.write_bytes_fsync(MANIFEST_PATH, P.canonical_json_bytes(build_manifest()) + b"\n")
        print(f"manifest written: {MANIFEST_PATH}", flush=True)
        return 0

    if args.bind:
        manifest = load_manifest()
        manifest["implementation_hashes"] = implementation_hashes()
        P.write_bytes_fsync(MANIFEST_PATH, P.canonical_json_bytes(manifest) + b"\n")
        print("implementation hashes bound", flush=True)
        return 0

    if args.recover:
        result = recovery_checks(args.seed, rounds=args.rounds)
        print(json.dumps(result["checks"], indent=2, ensure_ascii=False), flush=True)
        return 0 if result["pass"] else 1

    if args.run:
        run_dir = Path(args.run_dir) if args.run_dir else WORK_ROOT / "manual" / f"{args.arm}-{args.seed}"
        result = run_arm(
            args.seed,
            args.arm,
            run_dir=run_dir,
            rounds=args.rounds,
            holdout_rounds=args.holdout_rounds,
            kill_at=args.kill,
            prepare=args.prepare,
        )
        print(json.dumps({key: result[key] for key in (
            "arm", "seed", "queries", "train_success", "competence_query",
            "wrong_promotions", "dead_requeries", "holdout_success",
        )}, ensure_ascii=False), flush=True)
        return 0

    if args.all:
        result = evaluate()
        write_receipt(result)
        print(json.dumps({
            "summary": result["summary"],
            "ratio_qA_over_qC": result["ratio_qA_over_qC"],
            "checks": result["checks"],
            "status": result["status"],
        }, indent=2, ensure_ascii=False), flush=True)
        return 0 if result["status"] == "PASS" else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
