"""Formula identity acceptance for THEORY.md §39.9–§39.11 kappa_3 sectors.

Compares the exact low-dimensional four-sector algebra against the full
compression-side objective causal ODE at one D6-symmetric witness.  This is an
identity gate only: no kappa_3 sign, morphology, division, training, or scan.
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import sympy as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools._tmp_derive_kappa3_sectors as D
from brain3.hex7_fixture import build_hex7_fixture
from brain3.material_world import MaterialWorld
from brain3.mechanochemistry import CohesiveBond
from brain3.mixed_response import MixedResponseInspector
from brain3.spatial_resource import SpatialResourceField

DTYPE = torch.float64
REPORT = ROOT / "reports" / "a124_kappa3_sector_formula_acceptance.json"


class CompressionSideBond(CohesiveBond):
    """Read-only smooth extension whose derivative at r0 is the r<r0 side."""
    def energy_gradient(self, r):
        rt = torch.as_tensor(r)
        grad = self.compression_stiffness * (rt - float(self.cfg.r0))
        return torch.where(rt < float(self.cutoff), grad, torch.zeros_like(rt))


def f64(x) -> float:
    return float(sp.N(sp.sympify(x), 30))


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def tensor_from_exact(field) -> torch.Tensor:
    return torch.tensor(
        [[[f64(field[i][a][b]) for b in range(2)] for a in range(2)] for i in range(7)],
        dtype=DTYPE,
    )


def full_fast_from_exact(m: int, coeffs) -> torch.Tensor:
    dx, C, e, src = D.combine_fast(m, [sp.Rational(c.numerator, c.denominator) for c in coeffs])
    x = torch.tensor([[f64(v[0]), f64(v[1])] for v in dx], dtype=DTYPE)
    Ct = torch.tensor([f64(v) for v in C], dtype=DTYPE)
    et = torch.tensor([f64(v) for v in e], dtype=DTYPE)
    st = torch.tensor(f64(src), dtype=DTYPE)
    return torch.cat([x.reshape(-1), Ct, et, st.reshape(1)])


def project_fast(ins: MixedResponseInspector, m: int, v: torch.Tensor) -> torch.Tensor:
    cols = []
    for basis in D.BASIS[m]:
        _, bx, bC, be, bs = basis
        x = torch.tensor([[f64(z[0]), f64(z[1])] for z in bx], dtype=DTYPE)
        C = torch.tensor([f64(z) for z in bC], dtype=DTYPE)
        e = torch.tensor([f64(z) for z in be], dtype=DTYPE)
        s = torch.tensor(f64(bs), dtype=DTYPE)
        cols.append(ins.pack_state(x, C, e, s))
    B = torch.stack(cols, dim=1)
    gram = B.T @ B
    return torch.linalg.solve(gram, B.T @ v)


def reconstruct_fast(ins: MixedResponseInspector, m: int, coeff: torch.Tensor) -> torch.Tensor:
    cols = []
    for basis in D.BASIS[m]:
        _, bx, bC, be, bs = basis
        x = torch.tensor([[f64(z[0]), f64(z[1])] for z in bx], dtype=DTYPE)
        C = torch.tensor([f64(z) for z in bC], dtype=DTYPE)
        e = torch.tensor([f64(z) for z in be], dtype=DTYPE)
        s = torch.tensor(f64(bs), dtype=DTYPE)
        cols.append(ins.pack_state(x, C, e, s))
    return torch.stack(cols, dim=1) @ coeff


def project_tensor(ins: MixedResponseInspector, field: torch.Tensor, exact_basis) -> tuple[torch.Tensor, float]:
    b = tensor_from_exact(exact_basis)
    den = torch.sum(b * b)
    coeff = torch.sum(b * field) / den
    residual = max_abs(field - coeff * b)
    return coeff, residual


def eval_expr(exprs, subs) -> torch.Tensor:
    return torch.tensor([f64(sp.cancel(x.subs(subs))) for x in exprs], dtype=DTYPE)


def main() -> int:
    bw, bf = build_hex7_fixture(dtype=DTYPE)
    cohesive = CompressionSideBond(bw.cohesive.cfg)
    Cw = Fraction(1, 4)
    eCw = Fraction(3, 4)
    eBw = Fraction(29, 32)
    Sw = Fraction(7, 4)
    resources = torch.tensor([float(eCw)] + [float(eBw)] * 6, dtype=DTYPE)
    world = MaterialWorld(
        bw.positions.detach().clone(), resources,
        cohesive=cohesive, cfg=bw.cfg, structure_cfg=bw.structure.cfg,
        structure=torch.zeros_like(bw.structure.S),
    )
    field = SpatialResourceField(
        bf.positions, bf.volumes, torch.full((6,), float(Cw), dtype=DTYPE), bf.G,
        source_inventory=float(Sw), source_weights=bf.source_weights,
        loss_weights=bf.loss_weights, cfg=bf.cfg,
    )
    ins = MixedResponseInspector(world, field)
    z = ins.base_state.detach().clone()
    s0 = torch.zeros(ins.n_probe, dtype=DTYPE)
    p0 = torch.zeros(ins.n_probe, dtype=DTYPE)
    jac = ins.first_jacobians(z, s0, create_graph=False)

    H = ins.probe_coordinates(tensor_from_exact(D.H3))
    # Deliberately non-special exact coordinates; same Y for all four blocks.
    yq = [Fraction(1, 31), Fraction(-2, 37)]
    Y = full_fast_from_exact(3, yq)

    base_subs = {
        D.C0: sp.Rational(Cw.numerator, Cw.denominator),
        D.eC: sp.Rational(eCw.numerator, eCw.denominator),
        D.eB: sp.Rational(eBw.numerator, eBw.denominator),
        D.Sig: sp.Rational(Sw.numerator, Sw.denominator),
    }

    fast0 = ins.fast_rate_mixed(z, s0, p0)
    _, Cdot, edot, srcdot = ins.unpack_state(fast0)
    runtime_base = torch.stack([Cdot[0], edot[0], edot[1], srcdot])
    exact_base = eval_expr(D.baseline_rate(), base_subs)
    base_error = max_abs(runtime_base - exact_base)

    rows = []
    overall = base_error
    for m in range(4):
        d = D.full_fast_jet(m)
        qsec = d["q"]
        nx = len(d["xs"])
        nz = len(d["zs"])
        xq = [Fraction(((-1) ** j) * (j + 1), 41 + 2 * j) for j in range(nx)]
        zq = [Fraction(((-1) ** (j + 1)) * (j + 2), 53 + 2 * j) for j in range(nz)]
        uq = Fraction(3, 47) if m in (1, 2) else Fraction(0, 1)
        X = full_fast_from_exact(m, xq)
        Z = full_fast_from_exact(qsec, zq)
        P_tensor = tensor_from_exact(D.Pm_field(m))
        P = ins.probe_coordinates(P_tensor)
        U_tensor = tensor_from_exact(D.Us_basis(m)) * float(uq) if m in (1, 2) else torch.zeros((7, 2, 2), dtype=DTYPE)
        U = ins.probe_coordinates(U_tensor)

        Ydot_full = jac.F_z @ Y + jac.F_S @ H
        Xdot_full = jac.F_z @ X + jac.F_P @ P

        def probe_direction_at(zz: torch.Tensor, ss: torch.Tensor) -> torch.Tensor:
            return torch.autograd.functional.jvp(
                lambda zzz, pp: ins.fast_rate_mixed(zzz, ss, pp),
                (zz, p0), (X, P), create_graph=True, strict=False,
            )[1]

        cross = torch.autograd.functional.jvp(
            lambda zz, ss: probe_direction_at(zz, ss),
            (z, s0), (Y, H), create_graph=False, strict=False,
        )[1]
        Zdot_full = jac.F_z @ Z + jac.F_S @ U + cross

        # U_Sdot=[Omega_X,H].  Omega_X is generated by the complete current
        # probe tangent (fast state X plus held probe P), not by P alone.
        def dXP_sdot(zz: torch.Tensor, ss: torch.Tensor) -> torch.Tensor:
            return torch.autograd.functional.jvp(
                lambda zzz, pp: ins.objective_causal_rates(zzz, ss, pp)[1],
                (zz, p0), (X, P), create_graph=True, strict=False,
            )[1]

        mixed_US = torch.autograd.functional.jvp(
            lambda zz, ss: dXP_sdot(zz, ss),
            (z, s0), (Y, H), create_graph=False, strict=False,
        )[1]

        Yred = project_fast(ins, 3, Ydot_full)
        Xred = project_fast(ins, m, Xdot_full)
        Zred = project_fast(ins, qsec, Zdot_full)
        residual_Y = max_abs(Ydot_full - reconstruct_fast(ins, 3, Yred))
        residual_X = max_abs(Xdot_full - reconstruct_fast(ins, m, Xred))
        residual_Z = max_abs(Zdot_full - reconstruct_fast(ins, qsec, Zred))

        subs = dict(base_subs)
        subs.update({sym: sp.Rational(v.numerator, v.denominator) for sym, v in zip(d["ys"], yq, strict=True)})
        subs.update({sym: sp.Rational(v.numerator, v.denominator) for sym, v in zip(d["xs"], xq, strict=True)})
        subs.update({sym: sp.Rational(v.numerator, v.denominator) for sym, v in zip(d["zs"], zq, strict=True)})
        if m in (1, 2):
            subs[d["u"]] = sp.Rational(uq.numerator, uq.denominator)
        exact_Y = eval_expr(d["Ydot"], subs)
        exact_X = eval_expr(d["Xdot"], subs)
        exact_Z = eval_expr(d["Zdot"], subs)
        err_Y = max_abs(Yred - exact_Y)
        err_X = max_abs(Xred - exact_X)
        err_Z = max_abs(Zred - exact_Z)

        if m in (1, 2):
            Ucoeff, Uresidual = project_tensor(ins, ins.structure_tensor(mixed_US), D.Us_basis(m))
            exact_U = f64(sp.cancel(d["Udot"].subs(subs)))
            err_U = abs(float(Ucoeff.item()) - exact_U)
        else:
            Uresidual = max_abs(mixed_US)
            err_U = Uresidual

        block_max = max(err_Y, err_X, err_Z, err_U, residual_Y, residual_X, residual_Z, Uresidual)
        overall = max(overall, block_max)
        rows.append({
            "m": m, "mixed_sector": qsec,
            "Y_formula_error": err_Y, "X_formula_error": err_X,
            "Z_formula_error": err_Z, "U_formula_error": err_U,
            "Y_sector_residual": residual_Y, "X_sector_residual": residual_X,
            "Z_sector_residual": residual_Z, "U_sector_residual": Uresidual,
            "block_max_error": block_max,
        })

    scale = max(1.0, max_abs(jac.F_z), max_abs(jac.F_S), max_abs(jac.F_P))
    roundoff_bound = 1048576.0 * torch.finfo(DTYPE).eps * scale
    checks = {
        "baseline_exact_reduction_matches_runtime": base_error <= roundoff_bound,
        "all_four_sector_formulas_match_runtime": overall <= roundoff_bound,
        "all_projected_derivatives_remain_in_preregistered_subspaces": all(
            max(r["Y_sector_residual"], r["X_sector_residual"], r["Z_sector_residual"], r["U_sector_residual"]) <= roundoff_bound
            for r in rows
        ),
        "four_probe_sectors_all_present": [r["m"] for r in rows] == [0, 1, 2, 3],
    }
    report = {
        "gate": "A124_corrected_kappa3_four_sector_formula_identity",
        "scope": "exact reduced-formula identity only; no kappa_3 sign/morphology/division/training/scan",
        "base_witness": {"C": float(Cw), "e_C": float(eCw), "e_B": float(eBw), "source": float(Sw)},
        "baseline_error": base_error,
        "sector_rows": rows,
        "overall_max_error": overall,
        "derived_roundoff_bound": roundoff_bound,
        "checks": checks,
        "passed": all(checks.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
