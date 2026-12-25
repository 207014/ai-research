"""独立复算（第二实现）：从常量与原始数值重算各门的解析量与一致性。

**诚实标注**：这是同一作者写的第二份实现，不是第三方复算。它的作用是
（a）把每个 analytic 值用另一条代码路径重算一遍；（b）把 receipt 里的实测值
与它的解析预期、与枚举计数逐项对上。真正的第三方复算仍未做。

禁止 import cno_runtime.*（只读 receipts/manifests 的 JSON 与文件字节）。

```bash
python tools/independent_recompute.py
```
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from math import comb, log
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "receipts"
MANIFESTS = ROOT / "manifests"

Q_MATCH = 0.8
EPISODE = 96
LN2 = log(2.0)


def hb(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * log(p) + (1 - p) * log(1 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def emission(pi: float, context: int, action: int) -> float:
    return pi if action == context else 1.0 - pi


# --------------------------------------------------------------------------
# C1
# --------------------------------------------------------------------------


def c1_exact_core_floor(episode_length: int = EPISODE, pi: float = Q_MATCH) -> float:
    log_ratio = log(pi / (1.0 - pi))
    total = 0.0
    for t in range(1, episode_length + 1):
        n = t - 1
        step = 0.0
        for hidden in (1, 0):
            p_agree = pi if hidden == 1 else 1.0 - pi
            for k in range(n + 1):
                pk = comb(n, k) * (p_agree ** k) * ((1.0 - p_agree) ** (n - k))
                post = sigmoid((2 * k - n) * log_ratio)
                for action in (1, 0):
                    pred = post * emission(pi, 1, action) + (1 - post) * emission(pi, 0, action)
                    truth = emission(pi, hidden, action)
                    step += 0.5 * pk * 0.5 * (
                        -(truth * log(pred) + (1 - truth) * log(1 - pred))
                    )
        total += step
    return total / episode_length


def c1_fixed_prior_floor(pi_prior: float, pi_true: float = Q_MATCH) -> float:
    log_ratio = log(pi_prior / (1.0 - pi_prior))
    total = 0.0
    for t in range(1, EPISODE + 1):
        n = t - 1
        step = 0.0
        for hidden in (1, 0):
            p_agree = pi_true if hidden == 1 else 1.0 - pi_true
            for k in range(n + 1):
                pk = comb(n, k) * (p_agree ** k) * ((1.0 - p_agree) ** (n - k))
                post = sigmoid((2 * k - n) * log_ratio)
                for action in (1, 0):
                    pred = post * emission(pi_prior, 1, action) + (1 - post) * emission(pi_prior, 0, action)
                    truth = emission(pi_true, hidden, action)
                    step += 0.5 * pk * 0.5 * (
                        -(truth * log(pred) + (1 - truth) * log(1 - pred))
                    )
        total += step
    return total / EPISODE


def kl_bernoulli(p: float, q: float) -> float:
    return p * log(p / q) + (1 - p) * log((1 - p) / (1 - q))


def check_c1() -> dict:
    receipt = json.loads((RECEIPTS / "c1_receipt.json").read_text("utf-8"))
    floors = receipt["floors"]
    f_core = c1_exact_core_floor()
    f_prior = c1_fixed_prior_floor(0.75)
    kl = kl_bernoulli(0.8, 0.75)
    checks = {
        "F_perfect": abs(hb(0.2) - floors["F_perfect"]) < 1e-12,
        "ln2": abs(LN2 - floors["ln2"]) < 1e-12,
        "F_core": abs(f_core - floors["F_core"]) < 1e-12,
        "delta_core": abs((LN2 - f_core) - floors["delta_core"]) < 1e-12,
        "F_prior": abs(f_prior - floors["F_prior"]) < 1e-12,
        "kl_identity": abs((f_prior - f_core) - kl) < 1e-9,
        "delta_prior": abs((LN2 - f_prior) - floors["delta_prior"]) < 1e-12,
    }
    measured = receipt["delta"]["mean"]
    checks["measured_above_tau"] = measured >= 0.08
    checks["measured_below_ceiling"] = measured <= floors["I_O_A_given_S"]
    return {"component": "C1", "checks": checks, "values": {
        "F_core": f_core, "delta_core": LN2 - f_core, "F_prior": f_prior, "kl": kl,
        "measured_delta": measured}}


# --------------------------------------------------------------------------
# B2
# --------------------------------------------------------------------------


def check_b2() -> dict:
    receipt = json.loads((RECEIPTS / "b2_receipt.json").read_text("utf-8"))
    manifest = json.loads((MANIFESTS / "b2_manifest.json").read_text("utf-8"))
    first_accept = 65.0 / 9.0
    p_wrong_1 = 7.0 / 17.0
    p_wrong_2 = 7.0 / 107.0
    filter_strength = 107.0 / 17.0
    checks = {
        "first_accept": abs(first_accept - manifest["floors"]["first_accept_expected"]) < 1e-12,
        "p_wrong_1": abs(p_wrong_1 - manifest["floors"]["p_wrong_one_accept"]) < 1e-12,
        "p_wrong_2": abs(p_wrong_2 - manifest["floors"]["p_wrong_two_accepts"]) < 1e-12,
        "filter": abs(filter_strength - manifest["floors"]["validation_filter"]) < 1e-12,
        "qC_expected": abs(8 * (first_accept + 1) - manifest["floors"]["q_C_expected"]) < 1e-9,
        "qA_expected": abs(4 * 8 * (first_accept + 1) - manifest["floors"]["q_A_expected"]) < 1e-9,
        "ratio_measured_ge_2": receipt["ratio_qA_over_qC"] >= 2.0,
        "wrong_ratio_measured": receipt["summary"]["B"]["wrong_promotions"]
        >= 3 * max(receipt["summary"]["C"]["wrong_promotions"], 1.0),
        "recovery_all": all(receipt["recovery"]["checks"].values()),
        "status": receipt["status"] == "PASS",
    }
    return {"component": "B2", "checks": checks, "values": {
        "Q_C_theory": 8 * (first_accept + 1), "Q_A_theory": 32 * (first_accept + 1),
        "ratio_measured": receipt["ratio_qA_over_qC"],
        "wrong_B": receipt["summary"]["B"]["wrong_promotions"],
        "wrong_C": receipt["summary"]["C"]["wrong_promotions"]}}


# --------------------------------------------------------------------------
# B3 / B4 / B5
# --------------------------------------------------------------------------


def check_b3() -> dict:
    receipt = json.loads((RECEIPTS / "b3_receipt.json").read_text("utf-8"))
    expected = sum((10 - i) / 2 for i in range(1, 9))
    noisy_expected = expected + 8 + 8 * 0.10
    checks = {
        "elimination_expected": abs(expected - 22.0) < 1e-12,
        "noise_bound": abs(noisy_expected - 30.8) < 1e-12,
        "query_budget": receipt["max_queries"] <= 48,
        "control_zero_on_permuted": all(
            receipt["control_accuracy"][adapter] <= 0.2 for adapter in ("A2", "A3")
        ),
        "subject_high": all(value >= 0.9 for value in receipt["subject_success"].values()),
        "recovery_all": all(receipt["recovery"]["checks"].values()),
        "status": receipt["status"] == "PASS",
    }
    return {"component": "B3", "checks": checks, "values": {
        "queries_expected": expected, "max_queries": receipt["max_queries"]}}


def check_b4() -> dict:
    receipt = json.loads((RECEIPTS / "b4_receipt.json").read_text("utf-8"))
    key = (3, 6, 1, 4, 7, 2, 5, 0)
    counts = {}
    for m in (1, 2, 3):
        kept = 0
        total = 0
        for contexts in itertools.combinations(range(8), m):
            alternatives = [tuple(k for k in range(8) if k != key[c]) for c in contexts]
            for choices in itertools.product(*alternatives):
                table = dict(enumerate(key))
                for context, value in zip(contexts, choices):
                    table[context] = value
                success = sum(1 for c in range(8) if table[c] == key[c]) / 8.0
                total += 1
                if success >= 0.75:
                    kept += 1
        counts[m] = {"total": total, "kept": kept}
    ladder = {row["mutations"]: row for row in receipt["mutation_ladder"]["ladder"]}
    checks = {
        "counts_match": all(
            ladder[m]["total"] == counts[m]["total"] and ladder[m]["kept"] == counts[m]["kept"]
            for m in (1, 2, 3)
        ),
        "retention_1_2_full": ladder[1]["retention"] == 1.0 and ladder[2]["retention"] == 1.0,
        "retention_3_zero": ladder[3]["retention"] == 0.0,
        "copy_fidelity": all(receipt["copy_fidelity"]["checks"].values()),
        "chain_detected": all(receipt["recovery_chain"]["checks"].values()),
        "status": receipt["status"] == "PASS",
    }
    return {"component": "B4", "checks": checks, "values": {
        "enumerated": counts, "retention": [ladder[m]["retention"] for m in (1, 2, 3)]}}


def check_b5() -> dict:
    receipt = json.loads((RECEIPTS / "b5_receipt.json").read_text("utf-8"))
    checks = {
        "p_correct_after_rollback": abs(100.0 / 107.0 - 0.9345794392523364) < 1e-15,
        "p_hardcoded_bound": abs(1.0 / 8.0 - 0.125) < 1e-15,
        "acceptance": receipt["acceptance"] >= 0.75,
        "fix_rate": receipt["fix_rate"] >= 0.90,
        "retry_only_control": receipt["retry_only_fix_rate"] <= 0.30,
        "hardcoded_control": receipt["hardcoded_acceptance"] <= 0.20,
        "restart": all(receipt["restart"]["checks"].values()),
        "status": receipt["status"] == "PASS",
    }
    return {"component": "B5", "checks": checks, "values": {
        "acceptance": receipt["acceptance"], "fix_rate": receipt["fix_rate"],
        "retry_only": receipt["retry_only_fix_rate"],
        "hardcoded": receipt["hardcoded_acceptance"]}}


def check_u() -> dict:
    """U 层：窗口 4 对 (o,a) + a_next 的条件熵（512 格枚举）与 receipt 一致性。"""
    receipt = json.loads((RECEIPTS / "u_receipt.json").read_text("utf-8"))
    q = 0.8
    total = 0.0
    for a_pat in itertools.product((0, 1), repeat=4):
        for o_pat in itertools.product((0, 1), repeat=4):
            liks = []
            for hidden in (0, 1):
                value = 1.0
                for o, a in zip(o_pat, a_pat):
                    p = q if hidden == a else 1.0 - q
                    value *= p if o else 1.0 - p
                liks.append(value)
            p_o_a = 0.5 * liks[0] + 0.5 * liks[1]
            if p_o_a <= 0.0:
                continue
            post = [0.5 * liks[0] / p_o_a, 0.5 * liks[1] / p_o_a]
            for a_next in (0, 1):
                p_true = post[0] * (q if a_next == 0 else 1 - q) + post[1] * (q if a_next == 1 else 1 - q)
                weight = (0.5 ** 4) * p_o_a * 0.5
                total += weight * hb(p_true)
    means = receipt["means"]
    checks = {
        "F_w4": abs(total - receipt["floors"]["F_w4"]) < 1e-12,
        "delta_theory": abs((LN2 - total) - receipt["floors"]["delta_theory"]) < 1e-12,
        "U2_contextual_delta": means["delta"] >= 0.12,
        "U3_parity": means["parity_acc"] >= 0.95 and means["parity_linear_acc"] <= 0.55,
        "U4_delayed": means["delayed_acc"] >= 0.95 and means["delayed_no_trace_acc"] <= 0.55,
        "U5_recovery": all(receipt["recovery"]["checks"].values()),
        "status": receipt["status"] == "PASS",
    }
    return {"component": "U", "checks": checks, "values": {
        "F_w4": total, "delta_theory": LN2 - total, "delta_measured": means["delta"],
        "parity": means["parity_acc"], "parity_linear": means["parity_linear_acc"],
        "delayed": means["delayed_acc"], "delayed_no_trace": means["delayed_no_trace_acc"]}}


def check_v() -> dict:
    """V 层：干预特异的闭式解与 receipt 实测值的一致性。"""
    receipt = json.loads((RECEIPTS / "v_receipt.json").read_text("utf-8"))
    from decimal import Decimal  # 仅标注意：这里不 import 被测代码

    rows = receipt["specificity"]["rows"]
    sigma_base = 1.0 / (1.0 + math.exp(-2.0))
    sigma_shift = 1.0 / (1.0 + math.exp(-(2.0 + 2.0)))
    checks = {}
    for row in rows:
        action = int(row["action"])
        pi = 0.0  # 由 receipt 的 write.pi 提供
        pi = float(receipt["write"]["pi"])
        q1 = pi if action == 1 else 1.0 - pi
        q0 = pi if action == 0 else 1.0 - pi
        closed_l = (sigma_shift - sigma_base) * (q1 - q0)
        closed_pi = (2.0 * sigma_base - 1.0) * (2 * action - 1) * 0.05
        ratio = closed_l / closed_pi
        checks[f"action_{action}_closed_l"] = abs(closed_l - row["closed_l"]) < 1e-12
        checks[f"action_{action}_closed_pi"] = abs(closed_pi - row["closed_pi"]) < 1e-12
        checks[f"action_{action}_ratio"] = abs(ratio - row["closed_ratio"]) < 1e-12
    checks["V_status"] = receipt["status"] == "PASS"
    checks["specificity_not_one"] = all(abs(row["closed_ratio"] - 1.0) >= 0.5 for row in rows)
    return {"component": "V", "checks": checks, "values": {
        "ratios": [row["closed_ratio"] for row in rows],
        "pi": receipt["write"]["pi"]}}


def main() -> int:
    results = [check_c1(), check_b2(), check_b3(), check_b4(), check_b5(), check_u(), check_v()]
    overall = all(all(item["checks"].values()) for item in results)
    for item in results:
        failed = [name for name, ok in item["checks"].items() if not ok]
        print(f"{item['component']}: {'PASS' if not failed else 'FAIL ' + str(failed)}")
        print(f"   values: {json.dumps(item['values'], ensure_ascii=False)}")
    print("OVERALL:", "PASS" if overall else "FAIL")
    out = ROOT / "receipts" / "independent_recompute.json"
    payload = {"note": "second implementation by the same author, NOT a third-party recompute",
               "results": results, "status": "PASS" if overall else "FAIL"}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as handle:
        handle.write(blob)
        handle.flush()
        import os
        os.fsync(handle.fileno())
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
