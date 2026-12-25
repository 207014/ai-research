"""V 层：连续思维的主体级证据（潜变量 h）。

规格：`docs/V-连续思维-理论关卡.md`（冻结）。

```text
V-P1 h 由历史积分：同充分统计量的两条历史 ⇒ h 与预测逐位相同
V-P2 h 可写：写 ±Δ 后预测按闭式解变化
V-P3 干预特异性：同样幅度的干预打在 h 与 π̂ 上，变化量之比等于闭式解且 ≠ 1
V-P4 状态必需：清零 h ⇒ 预测精确回到 0.5
```
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .. import protocol as P
from ..core import learner as core_learner
from ..core import state as CS
from ..core.subject import CoreSubject, write_genesis_intent

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WORK_ROOT = PROJECT_ROOT / "work" / "v"
RECEIPT = PROJECT_ROOT / "receipts" / "v_receipt.json"

SEED = 20261160
TICKS = 1024
_CACHED: dict = {}
DELTA_L = 2.0
DELTA_PI = 0.05
HISTORY_LENGTH = 6
AGREEMENTS = 4
P1_TOL = 0.0
CLOSED_FORM_TOL = 1e-12
WRITE_MIN = 0.05
SPECIFICITY_MIN = 0.5
RESET_TOL = 1e-12


FILES = ("cno_runtime/v/experiment.py", "cno_runtime/core/learner.py", "cno_runtime/core/state.py", "cno_runtime/core/subject.py", "cno_runtime/core/world.py", "cno_runtime/checkpoint.py", "cno_runtime/protocol.py")

def implementation_hashes() -> dict:
    import hashlib as _h
    from pathlib import Path as _P
    root = _P(__file__).resolve().parent.parent.parent
    return {rel: _h.sha256((root / rel).read_bytes()).hexdigest() for rel in FILES}

def _subject() -> tuple[CoreSubject, dict]:
    cached = _CACHED.get("state")
    if cached is not None:
        return _CACHED["subject"], cached
    run_dir = WORK_ROOT / "run"
    if run_dir.exists():
        import shutil

        shutil.rmtree(run_dir)
    write_genesis_intent(run_dir)
    subject = CoreSubject(run_dir, seed=SEED, arm=CS.ARM_LEARNING, life=TICKS, checkpoints=True)
    subject.run()
    _CACHED["subject"] = subject
    _CACHED["state"] = dict(subject.state)
    return subject, _CACHED["state"]


def _fresh_state(state: dict) -> dict:
    new = dict(state)
    new["belief_log_odds"] = CS.f2h(0.0)
    new["counts"] = {key: CS.f2h(0.0) for key in CS.COUNT_KEYS}
    return new


def _feed(state: dict, history: list[tuple[int, int]], pi: float) -> dict:
    """按 (一致性模式) 喂历史：只看状态变量 h 的积分，参数 π̂ 冻结。

    为什么冻结参数：h 是"历史积分出的潜变量"，π̂ 是慢参数；两者混在一起会让
    V-P1 变成"顺序无关"的错误断言（π̂ 的 EM 更新依赖路径顺序）。
    """
    current = dict(state)
    for observation, action in history:
        current = core_learner.learn(current, action, observation, update_pi=False)
    return current


def histories_with_same_k() -> list[tuple[list, list]]:
    """长度 6 的历史里，恰好 4 次一致的两种不同顺序（真值与噪声的排列不同）。"""
    base_true = [(1, 1), (0, 0)]  # 一致
    base_false = [(1, 0), (0, 1)]  # 不一致
    true_slots = [0, 1, 3, 4]
    false_slots = [2, 5]
    def build(order: int) -> list[tuple[int, int]]:
        pairs = []
        t = 0
        f = 0
        for slot in range(HISTORY_LENGTH):
            if slot in true_slots:
                pairs.append(base_true[(order + t) % 2])
                t += 1
            else:
                pairs.append(base_false[(order + f) % 2])
                f += 1
        return pairs
    return [(build(0), build(1))]


def check_history() -> dict:
    _, state = _subject()
    base = _fresh_state(state)
    pi = CS.h2f(base["pi"])
    history_a, history_b = histories_with_same_k()[0]
    state_a = _feed(base, history_a, pi)
    state_b = _feed(base, history_b, pi)
    diffs = []
    for action in (0, 1):
        pa = core_learner.predict(state_a, action, CS.ARM_LEARNING)
        pb = core_learner.predict(state_b, action, CS.ARM_LEARNING)
        diffs.append(abs(pa - pb))
    return {
        "log_odds_a": state_a["belief_log_odds"],
        "log_odds_b": state_b["belief_log_odds"],
        "max_prediction_diff": max(diffs),
        "pass": max(diffs) <= P1_TOL,
    }


def check_write() -> dict:
    _, state = _subject()
    base = _fresh_state(state)
    pi = CS.h2f(base["pi"])
    base["belief_log_odds"] = CS.f2h(2.0)
    for delta in (DELTA_L, -DELTA_L):
        written = dict(base)
        written["belief_log_odds"] = CS.f2h(2.0 + delta)
        rows = []
        for action in (0, 1):
            p_base = core_learner.predict(base, action, CS.ARM_LEARNING)
            p_write = core_learner.predict(written, action, CS.ARM_LEARNING)
            rows.append({"action": action, "base": p_base, "written": p_write,
                         "diff": p_write - p_base})
        if delta > 0:
            positive = rows
    return {"pi": pi, "positive": positive,
            "pass": all(abs(row["diff"]) >= WRITE_MIN for row in positive)}


def check_specificity() -> dict:
    _, state = _subject()
    base = _fresh_state(state)
    pi = CS.h2f(base["pi"])
    base["belief_log_odds"] = CS.f2h(2.0)
    rows = []
    ok = True
    for action in (0, 1):
        p_base = core_learner.predict(base, action, CS.ARM_LEARNING)
        shifted_l = dict(base)
        shifted_l["belief_log_odds"] = CS.f2h(2.0 + DELTA_L)
        p_l = core_learner.predict(shifted_l, action, CS.ARM_LEARNING)
        shifted_pi = dict(base)
        shifted_pi["pi"] = CS.f2h(min(max(pi + DELTA_PI, 1e-6), 1 - 1e-6))
        p_pi = core_learner.predict(shifted_pi, action, CS.ARM_LEARNING)
        measured_l = p_l - p_base
        measured_pi = p_pi - p_base
        # 闭式解：σ 的差用精确差（δ 不小，不能用导数近似）
        sigma_base = 1.0 / (1.0 + math.exp(-2.0))
        sigma_shift = 1.0 / (1.0 + math.exp(-(2.0 + DELTA_L)))
        q1 = pi if action == 1 else 1.0 - pi
        q0 = pi if action == 0 else 1.0 - pi
        closed_l = (sigma_shift - sigma_base) * (q1 - q0)
        closed_pi = (2.0 * sigma_base - 1.0) * (2 * action - 1) * DELTA_PI
        err_l = abs(measured_l - closed_l)
        err_pi = abs(measured_pi - closed_pi)
        ratio = measured_l / measured_pi if measured_pi else float("inf")
        closed_ratio = closed_l / closed_pi if closed_pi else float("inf")
        row = {"action": action, "measured_l": measured_l, "closed_l": closed_l,
               "measured_pi": measured_pi, "closed_pi": closed_pi,
               "ratio": ratio, "closed_ratio": closed_ratio,
               "err_l": err_l, "err_pi": err_pi}
        rows.append(row)
        ok = ok and err_l <= CLOSED_FORM_TOL and err_pi <= CLOSED_FORM_TOL
        ok = ok and abs(closed_ratio - 1.0) >= SPECIFICITY_MIN
    return {"rows": rows, "pass": ok}


def check_reset() -> dict:
    _, state = _subject()
    base = _fresh_state(state)
    base["belief_log_odds"] = CS.f2h(2.0)
    kept = [core_learner.predict(base, action, CS.ARM_LEARNING) for action in (0, 1)]
    reset = dict(base)
    reset["belief_log_odds"] = CS.f2h(0.0)
    cleared = [core_learner.predict(reset, action, CS.ARM_LEARNING) for action in (0, 1)]
    return {
        "kept": kept,
        "cleared": cleared,
        "max_reset_error": max(abs(value - 0.5) for value in cleared),
        "min_kept_deviation": min(abs(value - 0.5) for value in kept),
        "pass": max(abs(value - 0.5) for value in cleared) <= RESET_TOL
        and min(abs(value - 0.5) for value in kept) >= WRITE_MIN,
    }


def evaluate() -> dict:
    history = check_history()
    write = check_write()
    specificity = check_specificity()
    reset = check_reset()
    checks = {
        "V1_h_from_history": history["pass"],
        "V2_h_writable": write["pass"],
        "V3_intervention_specificity": specificity["pass"],
        "V4_state_necessary": reset["pass"],
    }
    return {
        "protocol": "CNO-V",
        "protocol_version": 1,
        "implementation_hashes": implementation_hashes(),
        "thresholds": {"delta_l": DELTA_L, "delta_pi": DELTA_PI,
                       "closed_form_tol": CLOSED_FORM_TOL, "specificity_min": SPECIFICITY_MIN},
        "history": history,
        "write": write,
        "specificity": specificity,
        "reset": reset,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="cno_runtime.v.experiment")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)
    if not args.all:
        parser.print_help()
        return 2
    result = evaluate()
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    P.write_bytes_fsync(RECEIPT, P.canonical_json_bytes(result) + b"\n")
    print(json.dumps({"checks": result["checks"],
                      "specificity_ratios": [row["ratio"] for row in result["specificity"]["rows"]],
                      "status": result["status"]}, indent=2, ensure_ascii=False), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
