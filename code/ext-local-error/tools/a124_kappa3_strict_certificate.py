"""Strict four-sector certificate for THEORY.md §39 corrected kappa_3.

This is the canonical gate tool for the pre-registered H_3R witness.  It does
not scan sectors or physical parameters.  It resumes the exact dyadic prefix
states to the fixed T=6 proof horizon, constructs weighted-contraction tail
candidates, then accepts them only through brain3.validated_kappa3's exact
integer certificate.  SciPy is used only to find candidate positive scales;
no floating quantity participates in certificate acceptance.
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3 import hex7_kappa3_sectors as D
from brain3.validated_kappa3 import (
    DI,
    SCALE,
    ZERO,
    advance_prefix,
    compile_block,
    dump_prefix_state,
    initial_prefix_state,
    load_prefix_state,
    state_report,
    strict_tail_certificate,
    weight_integrals_range,
)

H_DEN = 1024
PREFIX_STEPS = 6 * H_DEN
PREFIX_CHUNK = 1024
TAIL_SEARCH_ALPHA = 1.0e-5  # candidate construction only; never trusted
TAIL_CERT_ALPHA = Q(1, 100_000_000)  # exact alpha=1e-8
SECTOR_WEIGHTS = (Q(1, 6), Q(1, 3), Q(1, 3), Q(1, 6))
REPORT = ROOT / "reports" / "a124_kappa3_strict_certificate.json"
DIAGNOSTIC = ROOT / "reports" / "a124_hex7_kappa3_corotation_diagnostic.json"


def checkpoint_path(m: int) -> Path:
    return ROOT / "reports" / f"a124_kappa3_m{m}.prefix.json"


def ensure_prefix(m: int):
    path = checkpoint_path(m)
    state = load_prefix_state(path, m=m, h_den=H_DEN) if path.exists() else initial_prefix_state(m)
    if state.step_index > PREFIX_STEPS:
        raise ValueError(f"m={m} checkpoint is beyond fixed proof horizon")
    while state.step_index < PREFIX_STEPS:
        count = min(PREFIX_CHUNK, PREFIX_STEPS - state.step_index)
        weights = weight_integrals_range(state.step_index, count, H_DEN)
        state = advance_prefix(state, m=m, steps=count, h_den=H_DEN, weights=weights)
        dump_prefix_state(path, state, m=m, h_den=H_DEN)
        print(f"m={m} prefix {state.step_index}/{PREFIX_STEPS}", flush=True)
    return state


def endpoint_magnitudes(state) -> np.ndarray:
    return np.asarray(
        [max(abs(c - r), abs(c + r)) / SCALE for c, r in zip(state.center, state.radius, strict=True)],
        dtype=float,
    )


def comparison_matrix_float(block, scales: np.ndarray) -> np.ndarray:
    domain = []
    for i, value in enumerate(scales):
        q = max(1, int(math.ceil(float(value) * SCALE)))
        domain.append(DI(0, q) if i < 4 else DI(-q, q))
    jac = block.jac(domain)
    C = np.zeros((block.dim, block.dim), dtype=float)
    for i, row in enumerate(jac):
        for j, value in row:
            C[i, j] = (value.hi if i == j else value.abs_upper()) / SCALE
    return C


def candidate_tail_scales(state, m: int) -> list[int]:
    """Find a candidate scale; the caller must exact-verify it.

    The search deliberately uses a stronger alpha (1e-5) than the final exact
    certificate (1e-8), leaving a large arithmetic margin.  This routine is not
    part of the trust root and its floating result is never written as proof.
    """
    block = compile_block(m)
    endpoint = endpoint_magnitudes(state)
    scales = np.maximum(endpoint * 1.005, 1.0e-12)
    lower = np.maximum(endpoint * 1.001, 1.0e-12)

    for _ in range(30):
        C = comparison_matrix_float(block, scales)
        result = linprog(
            np.ones(block.dim, dtype=float),
            A_ub=C + TAIL_SEARCH_ALPHA * np.eye(block.dim),
            b_ub=np.zeros(block.dim, dtype=float),
            bounds=[(float(x), None) for x in lower],
            method="highs",
        )
        if not result.success:
            raise RuntimeError(f"m={m} tail-scale candidate LP failed: {result.message}")
        new_scales = result.x * 1.0002
        rel = np.max(np.abs(new_scales - scales) / np.maximum(scales, 1.0e-15))
        scales = new_scales
        if rel < 1.0e-8:
            break

    return [max(1, int(math.ceil(float(x) * SCALE))) for x in scales]


def exact_identity_receipts() -> dict:
    spin = {}
    for m in (0, 3):
        residual = [sp.simplify(x) for x in D.full_fast_jet(m)["spin_residual"]]
        spin[str(m)] = all(x == 0 for x in residual)
        if not spin[str(m)]:
            raise AssertionError(f"m={m} exact spin-zero identity failed: {residual}")

    # Real D6 conjugacy for q=4~2 and q=5~1.  At material sites the cosine
    # coordinate is identical, while sine/tangential and edge-midpoint cosine
    # coordinates acquire exactly one sign.  This is an invertible diagonal
    # basis map, not an approximation or sector deletion.
    conjugacy = {}
    for representative in (1, 2):
        conjugate = 6 - representative
        material_cos = []
        material_sin = []
        edge_cos = []
        for k in range(6):
            theta = sp.Rational(k) * sp.pi / 3
            edge_theta = (sp.Rational(k) + sp.Rational(1, 2)) * sp.pi / 3
            material_cos.append(sp.simplify(sp.cos(conjugate * theta) - sp.cos(representative * theta)))
            material_sin.append(sp.simplify(sp.sin(conjugate * theta) + sp.sin(representative * theta)))
            edge_cos.append(sp.simplify(sp.cos(conjugate * edge_theta) + sp.cos(representative * edge_theta)))
        ok = all(x == 0 for x in material_cos + material_sin + edge_cos)
        if not ok:
            raise AssertionError(f"D6 real-sector conjugacy failed for {conjugate}~{representative}")
        conjugacy[f"m{conjugate}_to_m{representative}"] = {
            "exact": True,
            "material_radial_cos_sign": 1,
            "material_tangential_sin_sign": -1,
            "edge_midpoint_cos_sign": -1,
        }

    return {
        "m0_m3_probe_induced_spin_exact_zero": spin,
        "real_fourier_conjugacy": conjugacy,
    }


def diagnostic_attachment() -> dict:
    if not DIAGNOSTIC.exists():
        return {"path": str(DIAGNOSTIC.relative_to(ROOT)), "present": False}
    data = json.loads(DIAGNOSTIC.read_text(encoding="utf-8"))
    return {
        "path": str(DIAGNOSTIC.relative_to(ROOT)),
        "present": True,
        "proof_status": data.get("proof_status"),
        "kappa_3_corrected_diagnostic": data.get("kappa_3_corrected_diagnostic"),
        "weighted_sectors": data.get("kappa_3_weighted_sector_diagnostic"),
    }


def main() -> int:
    identities = exact_identity_receipts()
    total = ZERO
    sector_reports = []

    for m, weight in enumerate(SECTOR_WEIGHTS):
        state = ensure_prefix(m)
        scales = candidate_tail_scales(state, m)
        tail = strict_tail_certificate(
            state,
            m=m,
            h_den=H_DEN,
            scales=scales,
            alpha=TAIL_CERT_ALPHA,
        )
        full = state.integral + tail.tail_interval()
        weighted = DI.rational(weight) * full
        total = total + weighted
        sector_reports.append(
            {
                "m": m,
                "weight": {
                    "numerator": weight.numerator,
                    "denominator": weight.denominator,
                },
                "prefix": {
                    **state_report(state, h_den=H_DEN),
                    "lower_hex": hex(state.integral.lo),
                    "upper_hex": hex(state.integral.hi),
                    "checkpoint": str(checkpoint_path(m).relative_to(ROOT)),
                },
                "tail": tail.to_report(),
                "K_m_full_interval": {
                    "lower_hex": hex(full.lo),
                    "upper_hex": hex(full.hi),
                    "lower": full.lo / SCALE,
                    "upper": full.hi / SCALE,
                },
                "weighted_interval": {
                    "lower_hex": hex(weighted.lo),
                    "upper_hex": hex(weighted.hi),
                    "lower": weighted.lo / SCALE,
                    "upper": weighted.hi / SCALE,
                },
            }
        )

    dN = DI.rational(Q(3, 50)) * total
    passed = total.lo > 0
    zero_excluded = not (total.lo <= 0 <= total.hi)
    if not passed or not zero_excluded:
        raise AssertionError(
            f"strict kappa_3 gate unresolved: [{total.lo / SCALE}, {total.hi / SCALE}]"
        )

    diagnostic = diagnostic_attachment()
    diag_sectors = diagnostic.get("weighted_sectors") if diagnostic.get("present") else None
    diagnostic_sum_roundoff = bool(
        diag_sectors is not None
        and abs(float(diag_sectors["sum_minus_owner_local"])) < 1.0e-14
    )

    report = {
        "gate": "A124_corrected_kappa3_strict_four_sector_certificate",
        "proof_status": "PASSED",
        "scope": "pre-registered H_3R, t*=0+ first-order/linear positive amplification only; no nonlinear morphology, persistence, saturation, division, learning, training, sector scan, fixture scan, tau_p scan, or physical parameter scan",
        "controls": {
            "tau_p": 1.0,
            "rho": 1.0,
            "prefix_horizon": PREFIX_STEPS / H_DEN,
            "h_den": H_DEN,
            "dyadic_bits": 72,
            "tail_candidate_search_alpha_float_not_trusted": TAIL_SEARCH_ALPHA,
            "tail_certificate_alpha": {
                "numerator": TAIL_CERT_ALPHA.numerator,
                "denominator": TAIL_CERT_ALPHA.denominator,
                "decimal": float(TAIL_CERT_ALPHA),
            },
        },
        "theory": {
            "criterion": "sum L_m > 0 and 0 not in [sum L_m,sum U_m]",
            "identity": "kappa_3=K_0/6+K_1/3+K_2/3+K_3/6",
            "growth_identity": "D_t^+ N_S(0+)=(3/50) kappa_3",
            "next_gate": "finite-amplitude persistence / saturation",
        },
        "exact_identity_receipts": identities,
        "sectors": sector_reports,
        "kappa_3_interval": {
            "lower_hex": hex(total.lo),
            "upper_hex": hex(total.hi),
            "lower": total.lo / SCALE,
            "upper": total.hi / SCALE,
            "width": (total.hi - total.lo) / SCALE,
            "zero_excluded": zero_excluded,
        },
        "D_t_plus_N_S_interval": {
            "lower_hex": hex(dN.lo),
            "upper_hex": hex(dN.hi),
            "lower": dN.lo / SCALE,
            "upper": dN.hi / SCALE,
        },
        "diagnostic_attachment_not_used_as_proof": diagnostic,
        "checks": {
            "all_four_prefixes_reach_fixed_T6": all(x["prefix"]["step_index"] == PREFIX_STEPS for x in sector_reports),
            "all_tail_certificates_exact_integer_contraction": all(min(int(v) for v in x["tail"]["row_margins_integer"]) >= 0 for x in sector_reports),
            "m0_m3_spin_exact_zero": all(identities["m0_m3_probe_induced_spin_exact_zero"].values()),
            "m4_m2_m5_m1_real_sector_isomorphism_exact": all(v["exact"] for v in identities["real_fourier_conjugacy"].values()),
            "diagnostic_four_sector_sum_matches_owner_to_roundoff": diagnostic_sum_roundoff,
            "sum_lower_strictly_positive": passed,
            "zero_excluded": zero_excluded,
            "scope_is_first_order_t0_plus_not_morphology": True,
        },
        "passed": passed and zero_excluded,
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = REPORT.with_suffix(REPORT.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(REPORT)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
