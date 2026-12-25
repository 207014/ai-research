"""High-precision read-only diagnostic for THEORY.md §38 HEX7 L_m(0+).

This is NOT a proof receipt.  It differentiates a fixed-step RK4 approximation
of the real nonstationary exponential-lifetime functional with autograd (no
finite differences), using the one-sided compression chart at r=r0.  Its only
purpose is to identify which pre-registered m=1,2,3 sector requires the strict
certificate.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture
from brain3.hex7_symmetry import build_hex7_symmetry_operators, fourier_projector
from brain3.mechanochemistry import CohesiveBond
from brain3.mixed_response import MixedResponseInspector

DTYPE = torch.float64
RHO = 1.0
HORIZON = 6.0
STEP = 0.025
REPORT = ROOT / "reports" / "a124_hex7_sector_feedback_diagnostic.json"


class CompressionChartBond(CohesiveBond):
    """Smooth extension carrying the r<r0 derivative through r=r0.

    Only the force gradient is needed by the read-only inspector.  This is the
    one-sided chart from THEORY.md §31/§38, not a replacement material law.
    """

    def energy_gradient(self, r):
        r_t = torch.as_tensor(r, dtype=DTYPE)
        comp = self.compression_stiffness * (r_t - float(self.cfg.r0))
        return torch.where(r_t < self.cutoff, comp, torch.zeros_like(r_t))


def block_diag(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((a.shape[0] + b.shape[0], a.shape[1] + b.shape[1]), dtype=a.dtype)
    out[: a.shape[0], : a.shape[1]] = a
    out[a.shape[0] :, a.shape[1] :] = b
    return out


def imex_lifetime_value(
    ins: MixedResponseInspector,
    u: torch.Tensor,
    owner: int,
    p_local: torch.Tensor,
    A_x: torch.Tensor,
    x_reference: torch.Tensor,
) -> torch.Tensor:
    nz, np = ins.n_state, ins.n_probe
    z_current = u[:nz]
    s = u[nz:]
    p = torch.zeros(np, dtype=DTYPE)
    p = p.index_copy(0, torch.arange(owner * ins.n_sym, (owner + 1) * ins.n_sym), p_local)
    z = z_current + ins.initial_debit_matrix() @ p
    value = torch.zeros((), dtype=DTYPE)

    x_size = ins._x_size
    eye_x = torch.eye(x_size, dtype=DTYPE)
    implicit = eye_x - STEP * A_x
    n_steps = int(round(HORIZON / STEP))
    for k in range(n_steps):
        t = k * STEP
        rate = ins.fast_rate_mixed(z, s, p)
        h = ins.operating_surplus_mixed(z, s, p)[owner]
        # Exact integral of the exponential survival weight over this step;
        # only h itself is held at the left endpoint in this diagnostic.
        weight = math.exp(-RHO * t) - math.exp(-RHO * (t + STEP))
        value = value + weight * h

        dx = z[:x_size] - x_reference
        remainder_x = rate[:x_size] - A_x @ dx
        dx_next = torch.linalg.solve(implicit, dx + STEP * remainder_x)
        y_next = z[x_size:] + STEP * rate[x_size:]
        z = torch.cat([x_reference + dx_next, y_next])
    return value


def owner_credit_and_derivative(
    ins: MixedResponseInspector,
    u0: torch.Tensor,
    owner: int,
    A_x: torch.Tensor,
    x_reference: torch.Tensor,
):
    def credit_at(u: torch.Tensor) -> torch.Tensor:
        p = torch.zeros(ins.n_sym, dtype=DTYPE, requires_grad=True)
        value = imex_lifetime_value(ins, u, owner, p, A_x, x_reference)
        return torch.autograd.grad(value, p, create_graph=True)[0]

    u = u0.detach().clone().requires_grad_(True)
    g = credit_at(u)
    dg = torch.autograd.functional.jacobian(
        credit_at, u, create_graph=False, strict=False, vectorize=False
    )
    return g.detach(), dg.detach()


def real_sector_basis(T: torch.Tensor, m: int) -> torch.Tensor:
    if m in (1, 2):
        P = (fourier_projector(T, m) + fourier_projector(T, 6 - m)).real
    elif m == 3:
        P = fourier_projector(T, 3).real
    else:
        raise ValueError("diagnostic only uses m=1,2,3")
    P = 0.5 * (P + P.T)
    evals, evecs = torch.linalg.eigh(P)
    expected = {1: 16, 2: 16, 3: 7}[m]
    order = torch.argsort(evals, descending=True)[:expected]
    return evecs[:, order]


def real_projector_basis(P: torch.Tensor, rank: int) -> torch.Tensor:
    P = 0.5 * (P + P.T)
    evals, evecs = torch.linalg.eigh(P)
    order = torch.argsort(evals, descending=True)[:rank]
    return evecs[:, order]


def physical_m3_plus_bases(ins, world):
    """Exact-meaning orthonormal bases for the m=3 reflection-even sector.

    Fast basis: alternating boundary resource, alternating radial displacement.
    Structure basis: alternating boundary radial tensor, alternating tangential tensor.
    The only irrational normalization is 1/sqrt(6); the underlying unnormalised
    directions are the physical +/- patterns themselves.
    """
    root6 = torch.sqrt(torch.as_tensor(6.0, dtype=DTYPE))
    Uz = torch.zeros((ins.n_state, 2), dtype=DTYPE)
    tensors_r = torch.zeros((ins.n_material, 2, 2), dtype=DTYPE)
    tensors_t = torch.zeros_like(tensors_r)
    for k in range(6):
        sign = 1.0 if k % 2 == 0 else -1.0
        i = 1 + k
        n = world.positions[i] / torch.linalg.vector_norm(world.positions[i])
        t = torch.stack([-n[1], n[0]])
        Uz[ins._e_start + i, 0] = sign / root6
        Uz[2 * i : 2 * i + 2, 1] = sign * n / root6
        tensors_r[i] = sign * torch.outer(n, n) / root6
        tensors_t[i] = sign * torch.outer(t, t) / root6
    Us = torch.stack(
        [ins.probe_coordinates(tensors_r), ins.probe_coordinates(tensors_t)], dim=1
    )
    return Uz, Us


def tensor_rotation_block(ops) -> torch.Tensor:
    return ops.T_S[:3, :3]


def reconstruct_dg(ins, ops, dg_center, dg_boundary) -> torch.Tensor:
    nz, np = ins.n_state, ins.n_probe
    nu = nz + np
    Tu = block_diag(ops.T_z, ops.T_S)
    R3 = tensor_rotation_block(ops)
    out = torch.zeros((np, nu), dtype=DTYPE)
    out[0:3] = dg_center
    Tinv = torch.linalg.matrix_power(Tu, 5)
    uk = torch.eye(nu, dtype=DTYPE)
    rk = torch.eye(3, dtype=DTYPE)
    for k in range(6):
        # owner 1+k: rotate input back by k, read owner-1 response, rotate tensor forward.
        if k > 0:
            uk = uk @ Tinv
            rk = R3 @ rk
        out[3 * (1 + k) : 3 * (2 + k)] = rk @ dg_boundary @ uk
    return out


def reconstruct_base_g(ins, ops, g_center, g_boundary) -> torch.Tensor:
    out = torch.zeros(ins.n_probe, dtype=DTYPE)
    out[0:3] = g_center
    R3 = tensor_rotation_block(ops)
    q = g_boundary
    for k in range(6):
        if k > 0:
            q = R3 @ q
        out[3 * (1 + k) : 3 * (2 + k)] = q
    return out


def main() -> int:
    world, field = build_hex7_fixture(dtype=DTYPE)
    world.cohesive = CompressionChartBond(world.cohesive.cfg)
    ins = MixedResponseInspector(world, field)
    ops = build_hex7_symmetry_operators(ins)
    nz, np = ins.n_state, ins.n_probe
    nu = nz + np
    u0 = torch.cat([ins.base_state, torch.zeros(np, dtype=DTYPE)])

    # Constant one-sided compression mechanical block.  At S=P=0 the HEX7
    # base has static geometry, so this is exactly the stiff linear part that
    # made an explicit h=0.05 RK4 diagnostic numerically invalid.
    first0 = ins.first_jacobians(
        state=ins.base_state,
        structure_coordinates=torch.zeros(np, dtype=DTYPE),
    )
    A_x = first0.F_z[: ins._x_size, : ins._x_size].detach()
    x_reference = ins.base_state[: ins._x_size].detach()

    g_c, dg_c = owner_credit_and_derivative(ins, u0, 0, A_x, x_reference)
    g_b, dg_b = owner_credit_and_derivative(ins, u0, 1, A_x, x_reference)
    G = reconstruct_base_g(ins, ops, g_c, g_b)
    DG = reconstruct_dg(ins, ops, dg_c, dg_b)

    first = first0
    F_u = torch.cat([first.F_z, first.F_S], dim=1)
    Qs = ins.initial_debit_matrix()

    # At t=0+, all three invariant base credit eigenvalues are strictly positive
    # (§33), so d(G_+)/dG is identity.  e_i=1 gives phi=1/2, phi'=1/4.
    mu = float(world.structure.cfg.growth_mobility)
    C = 0.5 * mu * DG
    for i in range(ins.n_material):
        e_col = ins._e_start + i
        C[3 * i : 3 * (i + 1), e_col] += 0.25 * mu * G[3 * i : 3 * (i + 1)]

    L = torch.cat([F_u + Qs @ C, C], dim=0)
    Tu = block_diag(ops.T_z, ops.T_S)
    Ku = block_diag(ops.K_z, ops.K_S)

    sectors = {}
    for m in (1, 2, 3):
        U = real_sector_basis(Tu, m)
        Lm = U.T @ L @ U
        eigvals, eigvecs = torch.linalg.eig(Lm)
        idx = int(torch.argmax(eigvals.real).item())
        lam = eigvals[idx]
        vec = U.to(torch.complex128) @ eigvecs[:, idx]
        fast = vec[:nz]
        struct = vec[nz:]
        positions = fast[: 14].reshape(7, 2)
        # Existing 12 HEX7 edges; edge-length derivative detects non-rigid strain.
        edges = [(0, 1 + k) for k in range(6)] + [(1 + k, 1 + ((k + 1) % 6)) for k in range(6)]
        x0 = world.positions
        strains = []
        for i, j in edges:
            n = (x0[j] - x0[i]) / torch.linalg.vector_norm(x0[j] - x0[i])
            strains.append(torch.dot(n.to(torch.complex128), positions[j] - positions[i]))
        strain_norm = torch.linalg.vector_norm(torch.stack(strains))
        sectors[str(m)] = {
            "dimension_real": int(U.shape[1]),
            "max_real_eigenvalue": float(lam.real.item()),
            "max_eigenvalue_imag": float(lam.imag.item()),
            "leading_structure_norm": float(torch.linalg.vector_norm(struct).item()),
            "leading_edge_strain_norm": float(strain_norm.item()),
            "eigenvalues": [[float(x.real.item()), float(x.imag.item())] for x in eigvals],
        }
        if m == 3:
            Km = 0.5 * (U.T @ Ku @ U + (U.T @ Ku @ U).T)
            ke, kv = torch.linalg.eigh(Km)
            plus = kv[:, ke > 0.0]
            minus = kv[:, ke < 0.0]
            parity = {}
            for name, V in (("plus", plus), ("minus", minus)):
                block = V.T @ Lm @ V
                vals = torch.linalg.eigvals(block)
                parity[name] = {
                    "dimension": int(V.shape[1]),
                    "max_real_eigenvalue": float(torch.max(vals.real).item()),
                    "eigenvalues": [[float(x.real.item()), float(x.imag.item())] for x in vals],
                    "matrix": [[float(x) for x in row] for row in block],
                }
            sectors[str(m)]["reflection_parity"] = parity
            sectors[str(m)]["reflection_commutator_max_abs"] = float(
                torch.max(torch.abs(Lm @ Km - Km @ Lm)).item()
            )

            # Keep fast and structure coordinates separated before the final
            # Schur reduction.  This avoids mixing the O(10^2) fast stiffness
            # scale with the O(10^-5) slow credit-feedback scale.
            Pz3 = fourier_projector(ops.T_z, 3).real
            Ps3 = fourier_projector(ops.T_S, 3).real
            Pz_plus = Pz3 @ (torch.eye(nz, dtype=DTYPE) + ops.K_z) / 2.0
            Ps_plus = Ps3 @ (torch.eye(np, dtype=DTYPE) + ops.K_S) / 2.0
            Uz = real_projector_basis(Pz_plus, 2)
            Us = real_projector_basis(Ps_plus, 2)
            Usep = torch.zeros((nu, 4), dtype=DTYPE)
            Usep[:nz, :2] = Uz
            Usep[nz:, 2:] = Us
            B4 = Usep.T @ L @ Usep
            Af, Bfs = B4[:2, :2], B4[:2, 2:]
            Csf, Ds = B4[2:, :2], B4[2:, 2:]
            Schur = Ds - Csf @ torch.linalg.solve(Af, Bfs)
            sectors[str(m)]["plus_fast_structure_block"] = {
                "matrix": [[float(x) for x in row] for row in B4],
                "A_fast": [[float(x) for x in row] for row in Af],
                "B_fast_from_structure": [[float(x) for x in row] for row in Bfs],
                "C_structure_from_fast": [[float(x) for x in row] for row in Csf],
                "D_structure": [[float(x) for x in row] for row in Ds],
                "schur_at_lambda_zero": [[float(x) for x in row] for row in Schur],
                "det_minus_A_fast": float(torch.linalg.det(-Af).item()),
                "det_minus_schur": float(torch.linalg.det(-Schur).item()),
                "det_minus_full": float(torch.linalg.det(-B4).item()),
            }

            Uzp, Usp = physical_m3_plus_bases(ins, world)
            Uphys = torch.zeros((nu, 4), dtype=DTYPE)
            Uphys[:nz, :2] = Uzp
            Uphys[nz:, 2:] = Usp
            P4 = Uphys.T @ L @ Uphys
            Paf, Pbs = P4[:2, :2], P4[:2, 2:]
            Pcf, Pds = P4[2:, :2], P4[2:, 2:]
            Pschur = Pds - Pcf @ torch.linalg.solve(Paf, Pbs)
            sectors[str(m)]["plus_physical_basis"] = {
                "basis_order": ["boundary_resource_alt", "boundary_radial_displacement_alt", "boundary_radial_structure_alt", "boundary_tangential_structure_alt"],
                "matrix": [[float(x) for x in row] for row in P4],
                "A_fast": [[float(x) for x in row] for row in Paf],
                "B_fast_from_structure": [[float(x) for x in row] for row in Pbs],
                "C_structure_from_fast": [[float(x) for x in row] for row in Pcf],
                "D_structure": [[float(x) for x in row] for row in Pds],
                "schur_at_lambda_zero": [[float(x) for x in row] for row in Pschur],
                "det_minus_A_fast": float(torch.linalg.det(-Paf).item()),
                "det_minus_schur": float(torch.linalg.det(-Pschur).item()),
                "det_minus_full": float(torch.linalg.det(-P4).item()),
            }

    report = {
        "gate": "A124_HEX7_Lm_0plus_DIAGNOSTIC_ONLY",
        "proof_status": "NOT_A_CERTIFICATE",
        "scope": "autograd derivative of a fixed-step IMEX nonstationary exponential-lifetime diagnostic on the explicit compression-side chart; the stiff compression Jacobian is implicit and all remaining terms use the canonical fast rate; no finite differences, morphology run, division, learning, training, or parameter scan",
        "controls": {"rho": RHO, "horizon": HORIZON, "step": STEP},
        "base_local_credit": {
            "center_coefficients": [float(x) for x in g_c],
            "boundary0_coefficients": [float(x) for x in g_b],
        },
        "sectors": sectors,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
