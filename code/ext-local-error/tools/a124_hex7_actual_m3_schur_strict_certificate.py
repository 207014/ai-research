"""Final strict actual finite-probe m=3+ DC Schur certificate runner.

THEORY §40.41 fixes the complete proof protocol:
  * exact dyadic descriptor cover on (u,tau) in [0,1]^2,
  * strict 101-D/structured-L2 finite prefix with h=1/128,
  * physical (X,Y,Z,B) endpoint readout,
  * §40.39 quantitative resolvent tail,
  * exact-mass aggregation and §40.17 sign/product-dominance stopping.

The scheduler is sign-blind.  This runner supports short checkpointed segments
so the shared terminal never needs to be held by one long command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from fractions import Fraction as F
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.validated_actual_m3 import (
    DI,
    Q,
    actual_m3_prefix_infinite_response,
    actual_m3_prefix_step,
    build_hex7_feedback_fixture,
    initial_actual_m3_prefix_proof_state,
)

H = F(1, 128)
CHECKPOINT = Path("reports/a124_hex7_actual_m3_schur_strict_checkpoint.pkl")
PROGRESS = Path("reports/a124_hex7_actual_m3_schur_strict_progress.json")
REPORT = Path("reports/a124_hex7_actual_m3_schur_strict_certificate.json")
ENGINE = Path("brain3/validated_actual_m3.py")
TAIL_RECEIPT = Path("reports/a124_hex7_actual_m3_tail_comparison_certificate.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qstr(x: F) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def qfloat(x: F) -> float:
    return float(x)


def di_from_q_bounds(lo: F, hi: F) -> DI:
    if lo > hi:
        raise ValueError("empty rational descriptor interval")
    a = DI.point(lo)
    b = DI.point(hi)
    return DI(a.lo, b.hi)


def dyadic_bounds(index: int, depth: int) -> tuple[F, F]:
    if depth < 0 or index < 0 or index >= (1 << depth):
        raise ValueError("invalid dyadic cell")
    den = 1 << depth
    return F(index, den), F(index + 1, den)


def dyadic_cos_endpoint(index: int, depth: int) -> DI:
    """Outward cos(k*pi/2^m) using only §40.41r arithmetic."""
    if depth < 0:
        raise ValueError("negative dyadic depth")
    den = 1 << depth
    if not (0 <= index <= den):
        raise ValueError("dyadic cosine endpoint outside [0,pi]")
    if index == 0:
        return DI.point(1)
    if index == den:
        return DI.point(-1)
    if depth == 0:
        raise AssertionError("depth-0 cosine endpoint should be 0 or pi")
    half = den // 2
    if index == half:
        return DI.point(0)
    if index > half:
        return -dyadic_cos_endpoint(den - index, depth)

    # c1=cos(pi/2^depth) from repeated positive half-angle identities.
    c1 = DI.point(0)  # cos(pi/2)
    for _m in range(2, depth + 1):
        c1 = ((DI.point(1) + c1) / 2).sqrt()
    if index == 1:
        return c1

    c_prev = DI.point(1)
    c_cur = c1
    for _k in range(1, index):
        c_next = DI.point(2) * c1 * c_cur - c_prev
        c_prev, c_cur = c_cur, c_next
    return c_cur


def dyadic_sin_endpoint(index: int, depth: int) -> DI:
    """Outward sin(k*pi/2^m) via exact complement symmetry."""
    den = 1 << depth
    if not (0 <= index <= den):
        raise ValueError("dyadic sine endpoint outside [0,pi]")
    if depth == 0:
        return DI.point(0)
    half = den // 2
    return dyadic_cos_endpoint(abs(index - half), depth)


def orientation_box(index: int, depth: int) -> tuple[DI, DI]:
    """Rectangular outward (cos(phi),sin(phi)) box for one dyadic tau cell."""
    if depth < 1:
        raise ValueError("orientation cover must retain the pi/2 split")
    den = 1 << depth
    lo_i, hi_i = index, index + 1
    half = den // 2
    if lo_i < half < hi_i:
        raise AssertionError("orientation leaf crosses the sin turning point")
    c_lo_angle = dyadic_cos_endpoint(lo_i, depth)
    c_hi_angle = dyadic_cos_endpoint(hi_i, depth)
    cos_box = DI(c_hi_angle.lo, c_lo_angle.hi)  # cos decreases on [0,pi]
    s_lo_angle = dyadic_sin_endpoint(lo_i, depth)
    s_hi_angle = dyadic_sin_endpoint(hi_i, depth)
    if hi_i <= half:
        sin_box = DI(s_lo_angle.lo, s_hi_angle.hi)
    else:
        sin_box = DI(s_hi_angle.lo, s_lo_angle.hi)
    return cos_box, sin_box


def trig_self_test() -> dict[str, bool]:
    c0 = dyadic_cos_endpoint(0, 1)
    c90 = dyadic_cos_endpoint(1, 1)
    c180 = dyadic_cos_endpoint(2, 1)
    s0 = dyadic_sin_endpoint(0, 1)
    s90 = dyadic_sin_endpoint(1, 1)
    s180 = dyadic_sin_endpoint(2, 1)
    c45 = dyadic_cos_endpoint(1, 2)
    s45 = dyadic_sin_endpoint(1, 2)
    half = F(1, 2)
    c45_sq = c45.square()
    s45_sq = s45.square()
    checks = {
        "cos_0_exact": c0.lo_q() == c0.hi_q() == 1,
        "cos_pi_over_2_exact": c90.lo_q() == c90.hi_q() == 0,
        "cos_pi_exact": c180.lo_q() == c180.hi_q() == -1,
        "sin_0_exact": s0.lo_q() == s0.hi_q() == 0,
        "sin_pi_over_2_exact": s90.lo_q() == s90.hi_q() == 1,
        "sin_pi_exact": s180.lo_q() == s180.hi_q() == 0,
        "cos_pi_over_4_squared_contains_half": c45_sq.lo_q() <= half <= c45_sq.hi_q(),
        "sin_pi_over_4_squared_contains_half": s45_sq.lo_q() <= half <= s45_sq.hi_q(),
    }
    if not all(checks.values()):
        raise AssertionError(f"dyadic trig identity failed: {checks}")
    return checks


def make_leaf(fx, u_index: int, u_depth: int, tau_index: int, tau_depth: int) -> dict:
    ulo, uhi = dyadic_bounds(u_index, u_depth)
    u = di_from_q_bounds(ulo, uhi)
    c0, s0 = orientation_box(tau_index, tau_depth)
    proof = initial_actual_m3_prefix_proof_state(
        fx,
        u=u,
        cos2theta=c0,
        sin2theta=s0,
    )
    return {
        "u_index": u_index,
        "u_depth": u_depth,
        "tau_index": tau_index,
        "tau_depth": tau_depth,
        "steps": 0,
        "proof": proof,
    }


def leaf_mass(leaf: dict) -> F:
    return F(1, 1 << (leaf["u_depth"] + leaf["tau_depth"]))


def leaf_bounds(leaf: dict) -> tuple[F, F, F, F]:
    ulo, uhi = dyadic_bounds(leaf["u_index"], leaf["u_depth"])
    tlo, thi = dyadic_bounds(leaf["tau_index"], leaf["tau_depth"])
    return ulo, uhi, tlo, thi


def leaf_metrics(fx, leaf: dict) -> dict:
    response = actual_m3_prefix_infinite_response(fx, leaf["proof"])
    prefix = response["prefix_bounds"]
    tails = response["tail_radii"]
    p = max(((hi - lo) / 2 for lo, hi in prefix), default=F(0))
    t = max(tails, default=F(0))
    mass = leaf_mass(leaf)
    return {
        "response": response,
        "P": p,
        "T": t,
        "W": mass * (p + t),
        "mass": mass,
    }


def aggregate(fx, leaves: list[dict]) -> dict:
    totals = [[F(0), F(0)] for _ in range(4)]
    metrics: list[dict] = []
    mass_total = F(0)
    for leaf in leaves:
        m = leaf_metrics(fx, leaf)
        metrics.append(m)
        mass = m["mass"]
        mass_total += mass
        for i, (lo, hi) in enumerate(m["response"]["response_bounds"]):
            totals[i][0] += mass * lo
            totals[i][1] += mass * hi
    if mass_total != 1:
        raise AssertionError(f"descriptor cover mass is not one: {mass_total}")
    bounds = tuple((x[0], x[1]) for x in totals)
    m00, m01, m10, m11 = bounds
    signs = (
        m00[0] > 0,
        m01[0] > 0,
        m10[1] < 0,
        m11[1] < 0,
    )
    lhs = m00[0] * (-m11[1])
    rhs = m01[1] * (-m10[0])
    product = lhs > rhs
    det_fast = F(35316, 625)
    passed = all(signs) and product and det_fast > 0
    return {
        "bounds": bounds,
        "metrics": metrics,
        "mass": mass_total,
        "signs": signs,
        "product_lhs": lhs,
        "product_rhs": rhs,
        "product_dominance": product,
        "det_minus_fast_A": det_fast,
        "passed": passed,
    }


def select_leaf(leaves: list[dict], metrics: list[dict]) -> int:
    # Maximum W; exact lexicographic (u_lo,tau_lo) tie break.
    best = 0
    for i in range(1, len(leaves)):
        if metrics[i]["W"] > metrics[best]["W"]:
            best = i
            continue
        if metrics[i]["W"] == metrics[best]["W"]:
            ai = leaf_bounds(leaves[i])
            ab = leaf_bounds(leaves[best])
            if (ai[0], ai[2]) < (ab[0], ab[2]):
                best = i
    return best


def split_leaf(fx, leaf: dict) -> tuple[dict, dict, str]:
    du = leaf["u_depth"]
    dt = leaf["tau_depth"]
    # Longer normalized side; ties are u first.
    split_u = du <= dt
    if split_u:
        d = du + 1
        k = 2 * leaf["u_index"]
        a = make_leaf(fx, k, d, leaf["tau_index"], dt)
        b = make_leaf(fx, k + 1, d, leaf["tau_index"], dt)
        return a, b, "u"
    d = dt + 1
    k = 2 * leaf["tau_index"]
    a = make_leaf(fx, leaf["u_index"], du, k, d)
    b = make_leaf(fx, leaf["u_index"], du, k + 1, d)
    return a, b, "tau"


def fingerprint() -> dict[str, str]:
    return {
        "runner_sha256": sha256(Path(__file__)),
        "engine_sha256": sha256(ENGINE),
        "tail_receipt_sha256": sha256(TAIL_RECEIPT),
    }


def new_checkpoint(fx) -> dict:
    return {
        "version": 1,
        "fingerprint": fingerprint(),
        "actions": 0,
        "history": [],
        "leaves": [
            make_leaf(fx, 0, 0, 0, 1),
            make_leaf(fx, 0, 0, 1, 1),
        ],
    }


def load_checkpoint(fx, reset: bool) -> dict:
    if reset or not CHECKPOINT.exists():
        return new_checkpoint(fx)
    with CHECKPOINT.open("rb") as f:
        data = pickle.load(f)
    if data.get("version") != 1:
        raise RuntimeError("unsupported strict Schur checkpoint version")
    current = fingerprint()
    if data.get("fingerprint") != current:
        raise RuntimeError(
            "strict Schur checkpoint fingerprint changed; restart with --reset rather than "
            "mixing proof-engine versions"
        )
    return data


def save_checkpoint(data: dict) -> None:
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(CHECKPOINT)


def summary_payload(data: dict, agg: dict, trig_checks: dict) -> dict:
    leaves = data["leaves"]
    metrics = agg["metrics"]
    top = select_leaf(leaves, metrics)
    leaf = leaves[top]
    lm = metrics[top]
    ulo, uhi, tlo, thi = leaf_bounds(leaf)
    return {
        "gate": "A124_actual_m3_strict_schur_descriptor_prefix",
        "proof_status": "PASSED" if agg["passed"] else "RUNNING",
        "actions": data["actions"],
        "leaf_count": len(leaves),
        "cover_mass": qstr(agg["mass"]),
        "h": "1/128",
        "global_response_bounds_A00_A01_A10_A11": [
            [qstr(lo), qstr(hi)] for lo, hi in agg["bounds"]
        ],
        "global_response_bounds_decimal": [
            [qfloat(lo), qfloat(hi)] for lo, hi in agg["bounds"]
        ],
        "sign_conditions_A00_A01_A10_A11": list(agg["signs"]),
        "product_lhs": qstr(agg["product_lhs"]),
        "product_rhs": qstr(agg["product_rhs"]),
        "product_dominance": agg["product_dominance"],
        "det_minus_fast_A": qstr(agg["det_minus_fast_A"]),
        "top_width_leaf": {
            "u": [qstr(ulo), qstr(uhi)],
            "tau": [qstr(tlo), qstr(thi)],
            "steps": leaf["steps"],
            "time": qstr(H * leaf["steps"]),
            "mass": qstr(lm["mass"]),
            "P": qstr(lm["P"]),
            "T": qstr(lm["T"]),
            "W": qstr(lm["W"]),
            "P_decimal": qfloat(lm["P"]),
            "T_decimal": qfloat(lm["T"]),
            "W_decimal": qfloat(lm["W"]),
        },
        "max_steps_any_leaf": max((x["steps"] for x in leaves), default=0),
        "max_u_depth": max((x["u_depth"] for x in leaves), default=0),
        "max_tau_depth": max((x["tau_depth"] for x in leaves), default=0),
        "scheduler_reads_sign": False,
        "descriptor_probability_weights_exact": True,
        "trusted_trig_uses_libm": False,
        "trig_self_test": trig_checks,
        "fingerprint": data["fingerprint"],
        "passed": agg["passed"],
    }


def final_leaf_payload(fx, leaf: dict) -> dict:
    m = leaf_metrics(fx, leaf)
    ulo, uhi, tlo, thi = leaf_bounds(leaf)
    response = m["response"]
    blocks = response["tail_blocks"]
    return {
        "u": [qstr(ulo), qstr(uhi)],
        "tau": [qstr(tlo), qstr(thi)],
        "u_depth": leaf["u_depth"],
        "tau_depth": leaf["tau_depth"],
        "mass": qstr(m["mass"]),
        "steps": leaf["steps"],
        "time": qstr(H * leaf["steps"]),
        "prefix_bounds": [[qstr(a), qstr(b)] for a, b in response["prefix_bounds"]],
        "tail_radii": [qstr(x) for x in response["tail_radii"]],
        "response_bounds": [[qstr(a), qstr(b)] for a, b in response["response_bounds"]],
        "z_sum_XY ZB".replace(" ", ""): [qstr(x) for x in blocks["sum"]],
        "z_diff_XY ZB".replace(" ", ""): [qstr(x) for x in blocks["diff"]],
        "w_upper": qstr(blocks["w_upper"]),
        "inertia_interval": [qstr(x) for x in blocks["inertia_interval"]],
    }


def write_progress(data: dict, agg: dict, trig_checks: dict) -> dict:
    payload = summary_payload(data, agg, trig_checks)
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def write_final(fx, data: dict, agg: dict, trig_checks: dict) -> dict:
    payload = summary_payload(data, agg, trig_checks)
    payload["proof_status"] = "PASSED"
    payload["scope"] = (
        "strict actual finite-probe m3+ DC Schur block only; does not yet prove competing-"
        "sector dominance, nonlinear morphology, persistence, division, training, or 通用智能"
    )
    payload["acceptance"] = {
        "M00_lower_gt_0": agg["signs"][0],
        "M01_lower_gt_0": agg["signs"][1],
        "M10_upper_lt_0": agg["signs"][2],
        "M11_upper_lt_0": agg["signs"][3],
        "product_dominance": agg["product_dominance"],
        "det_minus_fast_A_gt_0": agg["det_minus_fast_A"] > 0,
    }
    payload["leaves"] = [final_leaf_payload(fx, leaf) for leaf in data["leaves"]]
    REPORT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    payload["report_sha256"] = sha256(REPORT)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-actions", type=int, default=1)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    if args.max_actions < 0:
        raise SystemExit("--max-actions must be non-negative")

    trig_checks = trig_self_test()
    fx = build_hex7_feedback_fixture()
    data = load_checkpoint(fx, args.reset)

    agg = aggregate(fx, data["leaves"])
    if agg["passed"]:
        final = write_final(fx, data, agg, trig_checks)
        print(json.dumps(final, indent=2, ensure_ascii=False))
        return

    for _ in range(args.max_actions):
        agg = aggregate(fx, data["leaves"])
        if agg["passed"]:
            break
        idx = select_leaf(data["leaves"], agg["metrics"])
        leaf = data["leaves"][idx]
        metric = agg["metrics"][idx]
        action: dict[str, object]
        if metric["T"] > metric["P"]:
            try:
                new_proof, step_info = actual_m3_prefix_step(fx, leaf["proof"], h=H)
            except RuntimeError as exc:
                # §40.41x: a failed strict step causes descriptor subdivision,
                # never a smaller physical probe or an adaptive proof step.
                a, b, axis = split_leaf(fx, leaf)
                data["leaves"][idx : idx + 1] = [a, b]
                action = {
                    "type": "split_after_step_nonclosure",
                    "axis": axis,
                    "reason": str(exc),
                }
            else:
                leaf["proof"] = new_proof
                leaf["steps"] += 1
                action = {
                    "type": "advance",
                    "tube_iterations": step_info["tube_iterations"],
                    "mechanical_endpoint_radii": [
                        qstr(x) for x in step_info["mechanical_endpoint_radii"]
                    ],
                }
        else:
            a, b, axis = split_leaf(fx, leaf)
            data["leaves"][idx : idx + 1] = [a, b]
            action = {"type": "split", "axis": axis}

        ulo, uhi, tlo, thi = leaf_bounds(leaf)
        data["actions"] += 1
        data["history"].append({
            "action": data["actions"],
            "selected_u": [qstr(ulo), qstr(uhi)],
            "selected_tau": [qstr(tlo), qstr(thi)],
            "selected_steps_before": leaf["steps"] - (1 if action["type"] == "advance" else 0),
            "selected_P": qstr(metric["P"]),
            "selected_T": qstr(metric["T"]),
            "selected_W": qstr(metric["W"]),
            **action,
        })
        # Keep history bounded in the checkpoint; final proof is in leaf data.
        if len(data["history"]) > 200:
            data["history"] = data["history"][-200:]
        save_checkpoint(data)

    agg = aggregate(fx, data["leaves"])
    progress = write_progress(data, agg, trig_checks)
    if agg["passed"]:
        final = write_final(fx, data, agg, trig_checks)
        print(json.dumps(final, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(progress, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
