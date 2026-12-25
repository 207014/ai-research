"""One-shot diagnostic for THEORY §40 actual finite-probe m=3+ feedback.

NOT A CERTIFICATE.  This uses the canonical finite temporary probe amplitude,
inventory debit, objective S/P corotation and operating surplus.  It integrates
the exponential death law deterministically and differentiates the resulting
mean sample by autograd JVP; no finite differences or physical parameter scan.

Purpose: decide whether the actual a=1/9 finite-probe bias obviously destroys
the ideal m=3+ DC sign before building the strict interval implementation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.hex7_fixture import build_hex7_fixture
from brain3.mixed_response import MixedResponseInspector


DTYPE = torch.float64
OWNER = 1  # +x boundary representative
HORIZON = 8.0
STEP = 0.01
N_U = 2
N_THETA = 3
REPORT = Path("reports/a124_hex7_actual_finite_probe_m3_diagnostic.json")


def gauss_unit(n: int) -> list[tuple[float, float]]:
    x, w = np.polynomial.legendre.leggauss(n)
    return [(0.5 * (float(xx) + 1.0), 0.5 * float(ww)) for xx, ww in zip(x, w)]


def gauss_boundary_theta(n: int) -> list[tuple[float, float]]:
    """Reflection-even reduction of projective theta integral to [0,pi/2]."""
    x, w = np.polynomial.legendre.leggauss(n)
    # Uniform projective measure is dtheta/pi on [0,pi).  Boundary-owner
    # reflection makes radial/tangential outputs even under theta -> pi-theta,
    # hence 2/pi * integral_[0,pi/2].  Mapping [-1,1] contributes pi/4, so
    # normalized Gauss weights are w/2.
    return [
        (0.25 * math.pi * (float(xx) + 1.0), 0.5 * float(ww))
        for xx, ww in zip(x, w)
    ]


def physical_m3_plus_bases(ins: MixedResponseInspector, positions: torch.Tensor):
    root6 = torch.sqrt(torch.tensor(6.0, dtype=DTYPE))
    Uz = torch.zeros((ins.n_state, 2), dtype=DTYPE)
    Sr = torch.zeros((ins.n_material, 2, 2), dtype=DTYPE)
    St = torch.zeros_like(Sr)
    for k in range(6):
        sign = 1.0 if k % 2 == 0 else -1.0
        i = 1 + k
        n = positions[i] / torch.linalg.vector_norm(positions[i])
        t = torch.stack((-n[1], n[0]))
        Uz[ins._e_start + i, 0] = sign / root6
        Uz[2 * i : 2 * i + 2, 1] = sign * n / root6
        Sr[i] = sign * torch.outer(n, n) / root6
        St[i] = sign * torch.outer(t, t) / root6
    Us = torch.stack((ins.probe_coordinates(Sr), ins.probe_coordinates(St)), dim=1)
    return Uz, Us


def sample_from_batch(
    basis: torch.Tensor,
    p: torch.Tensor,
    q: torch.Tensor,
    amplitude: torch.Tensor,
) -> torch.Tensor:
    tensors = _tensor_from_coordinates(p, basis)
    eye = torch.eye(2, dtype=DTYPE)
    zeta = tensors[:, OWNER] / amplitude - eye / 4.0
    raw = zeta * (q / amplitude)[:, None, None]
    tr = torch.diagonal(raw, dim1=-2, dim2=-1).sum(-1)
    iso = (tr / 2.0)[:, None, None] * eye
    traceless = raw - iso
    # LocalStructureField._inverse_unit_probe_covariance for d=2.
    sample = 12.0 * traceless + 24.0 * iso
    return torch.einsum("bij,kij->bk", sample, basis)


def build_direct_context(ins: MixedResponseInspector, world, field) -> dict[str, torch.Tensor]:
    """Precompute immutable indices/constants used by the canonical local rates."""
    pair_i, pair_j = torch.triu_indices(7, 7, offset=1)
    return {
        "pair_i": pair_i,
        "pair_j": pair_j,
        "env_positions": field.positions.detach(),
        "env_volumes": field.volumes.detach(),
        "env_G": field.G.detach(),
        "source_weights": field.source_weights.detach(),
        "loss_weights": field.loss_weights.detach(),
        "basis": ins.basis.detach(),
        "owner_selector": torch.nn.functional.one_hot(
            torch.tensor(OWNER), num_classes=7
        ).to(dtype=DTYPE),
    }


def _tensor_from_coordinates(coords: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    leading = coords.shape[:-1]
    shaped = coords.reshape(*leading, 7, 3)
    return torch.einsum("...ik,kab->...iab", shaped, basis)


def _coordinates_from_tensor(tensor: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    coords = torch.einsum("...iab,kab->...ik", tensor, basis)
    return coords.reshape(*coords.shape[:-2], 21)


def rate_bundle_direct(
    ins: MixedResponseInspector,
    ctx: dict[str, torch.Tensor],
    z: torch.Tensor,
    s: torch.Tensor,
    p: torch.Tensor,
):
    """Tensorized transcription of MaterialWorld/SpatialResource canonical rates.

    No new physics is introduced here.  The formulas are the same ones in
    material_world.py, local_structure.py and spatial_resource.py; immutable
    graph/geometry metadata are merely hoisted out of the time loop.
    """
    if z.ndim != 2:
        raise ValueError("direct diagnostic rate expects a descriptor batch")
    batch = z.shape[0]
    x = z[:, : ins._x_size].reshape(batch, 7, 2)
    C = z[:, ins._c_start : ins._e_start]
    e = z[:, ins._e_start : ins._source_index]
    source = z[:, ins._source_index]
    pair_i, pair_j = ctx["pair_i"], ctx["pair_j"]
    S = _tensor_from_coordinates(s, ctx["basis"])
    P = _tensor_from_coordinates(p, ctx["basis"])
    T = S + P

    # --- Material mechanics: all 21 unique pairs, exactly as MaterialWorld. ---
    disp = x[:, pair_j] - x[:, pair_i]
    distance = torch.linalg.vector_norm(disp, dim=-1)
    direction = disp / distance[..., None]
    dr = distance - 1.0
    xstretch = 4.0 * dr
    grad_compression = 96.0 * dr
    grad_stretch = 24.0 * xstretch * (1.0 - xstretch)
    d_u_dr = torch.where(
        distance < 1.0,
        grad_compression,
        torch.where(distance < 1.25, grad_stretch, torch.zeros_like(distance)),
    )
    cohesive_pair = d_u_dr[..., None] * direction
    cohesive_force = torch.zeros_like(x).index_add(1, pair_i, cohesive_pair)
    cohesive_force = cohesive_force.index_add(1, pair_j, -cohesive_pair)

    qdist = distance / 1.25
    contact_kernel = torch.where(
        distance < 1.25,
        (1.0 - qdist.square()).square(),
        torch.zeros_like(distance),
    )
    phi = e / (e + 1.0)
    proj_i = torch.einsum("bpi,bpij,bpj->bp", direction, T[:, pair_i], direction)
    proj_j = torch.einsum("bpi,bpij,bpj->bp", direction, T[:, pair_j], direction)
    amp_i = phi[:, pair_i] * contact_kernel * proj_i
    amp_j = phi[:, pair_j] * contact_kernel * proj_j
    active_pair = (amp_i + amp_j)[..., None] * direction
    active_force = torch.zeros_like(x).index_add(1, pair_i, active_pair)
    active_force = active_force.index_add(1, pair_j, -active_pair)
    velocity = cohesive_force + active_force  # drag=1

    r_dot = torch.einsum(
        "bpi,bpi->bp", direction, velocity[:, pair_j] - velocity[:, pair_i]
    )
    resource_work = torch.zeros_like(e).index_add(1, pair_i, amp_i * r_dot)
    resource_work = resource_work.index_add(1, pair_j, amp_j * r_dot)
    maintenance = 0.1 * phi * torch.diagonal(T, dim1=-2, dim2=-1).sum(-1)
    mechanical_resource_rate = resource_work - maintenance

    # --- Local rigid spin and objective S/P corotation. ---
    d_perp = torch.stack((-disp[..., 1], disp[..., 0]), dim=-1)
    dv = velocity[:, pair_j] - velocity[:, pair_i]
    pair_num = contact_kernel * torch.einsum("bpi,bpi->bp", d_perp, dv)
    pair_den = contact_kernel * distance.square()
    numerator = torch.zeros_like(e).index_add(1, pair_i, pair_num)
    numerator = numerator.index_add(1, pair_j, pair_num)
    denominator = torch.zeros_like(e).index_add(1, pair_i, pair_den)
    denominator = denominator.index_add(1, pair_j, pair_den)
    omega = numerator / denominator
    zeros = torch.zeros_like(omega)
    spin = torch.stack(
        (
            torch.stack((zeros, -omega), dim=-1),
            torch.stack((omega, zeros), dim=-1),
        ),
        dim=-2,
    )
    S_dot_tensor = 0.5 * (
        (spin @ S - S @ spin) + (spin @ S - S @ spin).transpose(-1, -2)
    )
    P_dot_tensor = 0.5 * (
        (spin @ P - P @ spin) + (spin @ P - P @ spin).transpose(-1, -2)
    )
    s_dot = _coordinates_from_tensor(S_dot_tensor, ctx["basis"])
    p_dot = _coordinates_from_tensor(P_dot_tensor, ctx["basis"])

    # --- Spatial resource transport, exactly SpatialResourceField.rates(). ---
    volumes = ctx["env_volumes"]
    concentration = C / volumes
    env_flux = ctx["env_G"][None, :, :] * (
        concentration[:, :, None] - concentration[:, None, :]
    )
    env_diff_rate = -env_flux.sum(dim=2)

    env_disp = ctx["env_positions"][None, :, None, :] - x[:, None, :, :]
    env_d2 = env_disp.square().sum(dim=-1)
    env_q2 = env_d2 / (1.25**2)
    env_kernel = torch.where(
        env_d2 < 1.25**2,
        (1.0 - env_q2).square(),
        torch.zeros_like(env_d2),
    )
    env_mat_flux = (
        0.75
        * volumes[None, :, None]
        * env_kernel
        * (concentration[:, :, None] - e[:, None, :])
    )
    env_exchange_rate = -env_mat_flux.sum(dim=2)
    mat_env_rate = env_mat_flux.sum(dim=1)

    mat_disp = x[:, :, None, :] - x[:, None, :, :]
    mat_d2 = mat_disp.square().sum(dim=-1)
    mat_q2 = mat_d2 / (1.25**2)
    mat_kernel = torch.where(
        mat_d2 < 1.25**2,
        (1.0 - mat_q2).square(),
        torch.zeros_like(mat_d2),
    )
    mat_kernel = mat_kernel * (
        1.0 - torch.eye(7, dtype=z.dtype, device=z.device)[None, :, :]
    )
    mat_flux = 0.5 * mat_kernel * (e[:, :, None] - e[:, None, :])
    mat_internal_rate = -mat_flux.sum(dim=2)

    injection = 0.125 * source[:, None] * ctx["source_weights"][None, :]
    loss = 0.125 * ctx["loss_weights"][None, :] * C
    env_rate = env_diff_rate + env_exchange_rate + injection - loss
    mat_rate = mat_env_rate + mat_internal_rate
    source_rate = -injection.sum(dim=1)

    fast = torch.cat(
        (
            velocity.reshape(batch, -1),
            env_rate,
            mat_rate + mechanical_resource_rate,
            source_rate[:, None],
        ),
        dim=1,
    )
    surplus = mat_env_rate + mat_internal_rate + mechanical_resource_rate
    return fast, s_dot, p_dot, surplus[:, OWNER]


def actual_owner_gbar(
    ins: MixedResponseInspector,
    ctx: dict[str, torch.Tensor],
    u0: torch.Tensor,
    A_x: torch.Tensor,
    x_reference: torch.Tensor,
) -> torch.Tensor:
    nz = ins.n_state
    z0 = u0[:nz]
    s0 = u0[nz:]
    e_owner = z0[ins._e_start + OWNER]
    cfg = ins.structure_cfg
    a = float(cfg.probe_max) * e_owner / (
        e_owner + float(cfg.kappa_s) * float(cfg.probe_max)
    )

    inject = torch.zeros((ins.n_probe, ins.n_sym), dtype=DTYPE)
    inject[OWNER * ins.n_sym : (OWNER + 1) * ins.n_sym, :] = torch.eye(
        ins.n_sym, dtype=DTYPE
    )
    e_debit_direction = torch.zeros(nz, dtype=DTYPE)
    e_debit_direction[ins._e_start + OWNER] = 1.0
    implicit = torch.eye(ins._x_size, dtype=DTYPE) - STEP * A_x

    descriptor_rows = [
        (uu, theta, wu * wt)
        for uu, wu in gauss_unit(N_U)
        for theta, wt in gauss_boundary_theta(N_THETA)
    ]
    u = torch.tensor([row[0] for row in descriptor_rows], dtype=DTYPE)
    theta = torch.tensor([row[1] for row in descriptor_rows], dtype=DTYPE)
    quad_weight = torch.tensor([row[2] for row in descriptor_rows], dtype=DTYPE)
    v = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    xi = u[:, None, None] * v[:, :, None] * v[:, None, :]
    p_local = torch.einsum("bij,kij->bk", a * xi, ctx["basis"])
    p = (
        ctx["owner_selector"][None, :, None] * p_local[:, None, :]
    ).reshape(len(descriptor_rows), -1)
    z = z0[None, :] - (
        float(cfg.kappa_s) * a * u[:, None] * e_debit_direction[None, :]
    )
    s = s0[None, :].expand(len(descriptor_rows), -1)
    q = torch.zeros(len(descriptor_rows), dtype=DTYPE)

    y_prev = sample_from_batch(ctx["basis"], p, q, a)
    acc = torch.zeros((len(descriptor_rows), ins.n_sym), dtype=DTYPE)
    n_steps = int(round(HORIZON / STEP))
    for k in range(n_steps):
        t = k * STEP
        fast, s_dot, p_dot, h = rate_bundle_direct(ins, ctx, z, s, p)

        # IMEX split only for the stiff regular-wheel mechanical block.
        dx = z[:, : ins._x_size] - x_reference[None, :]
        remainder_x = fast[:, : ins._x_size] - dx @ A_x.T
        rhs = (dx + STEP * remainder_x).T
        dx_new = torch.linalg.solve(implicit, rhs).T
        z_new = torch.cat(
            (
                x_reference[None, :] + dx_new,
                z[:, ins._x_size :] + STEP * fast[:, ins._x_size :],
            ),
            dim=1,
        )
        s_new = s + STEP * s_dot
        p_new = p + STEP * p_dot
        q_new = q + STEP * h
        y_next = sample_from_batch(ctx["basis"], p_new, q_new, a)

        et = math.exp(-t)
        eh = math.exp(-STEP)
        w0 = et * (1.0 - eh)
        w1 = et * (1.0 - (STEP + 1.0) * eh) / STEP
        acc = acc + (w0 - w1) * y_prev + w1 * y_next

        z, s, p, q, y_prev = z_new, s_new, p_new, q_new, y_next

    return torch.einsum("b,bk->k", quad_weight, acc)


def main() -> None:
    world, field = build_hex7_fixture(dtype=DTYPE)
    ins = MixedResponseInspector(world, field)
    ctx = build_direct_context(ins, world, field)
    zero_s = torch.zeros(ins.n_probe, dtype=DTYPE)
    first = ins.first_jacobians(
        state=ins.base_state,
        structure_coordinates=zero_s,
    )
    A_x = first.F_z[: ins._x_size, : ins._x_size].detach()
    x_ref = ins.base_state[: ins._x_size].detach()
    Uz, Us = physical_m3_plus_bases(ins, world.positions)

    u0 = torch.cat((ins.base_state, zero_s)).detach()
    Uin = torch.zeros((ins.n_state + ins.n_probe, 4), dtype=DTYPE)
    Uin[: ins.n_state, :2] = Uz
    Uin[ins.n_state :, 2:] = Us
    F_u = torch.cat((first.F_z, first.F_S), dim=1)
    F_red = Uz.T @ F_u @ Uin
    A = F_red[:, :2]
    B = F_red[:, 2:]

    # THEORY §40.10 static Schur reduction.  With xdot=A x+B s+Q sdot,
    # set y=x-Qs; at lambda=0 the Q terms cancel exactly and the deciding
    # structure Schur block is Cs-Cf A^-1 B.  Therefore its two columns are
    # obtained by evaluating C directly on (-A^-1 B e_j, e_j): only two JVPs.
    fast_coeff = -torch.linalg.solve(A, B)
    directions = []
    for j in range(2):
        coeff = torch.cat(
            (fast_coeff[:, j], torch.eye(2, dtype=DTYPE)[:, j])
        )
        directions.append(Uin @ coeff)

    def f(u: torch.Tensor) -> torch.Tensor:
        return actual_owner_gbar(ins, ctx, u, A_x, x_ref)

    base_g = None
    local_jvps = []
    for direction in directions:
        # True forward-mode JVP.  ``torch.autograd.functional.jvp`` implements
        # JVP via a reverse-over-reverse construction and retains the entire
        # 800-step live-probe graph before its backward sweep; that is the wrong
        # computational representation for a long causal tangent.  Forward AD
        # propagates the one requested directional derivative locally through
        # the same canonical trajectory and changes no model/diagnostic control.
        val, jvp = torch.func.jvp(f, (u0,), (direction,))
        if base_g is None:
            base_g = val.detach()
        local_jvps.append(jvp.detach())
    assert base_g is not None

    # Convert representative local derivatives to the normalized full m=3+
    # Schur block.  Equivariance gives the alternating six-site pattern.
    root6 = math.sqrt(6.0)
    mu = float(world.structure.cfg.growth_mobility)
    phi = 0.5
    phi_prime = 0.25
    S_dc = torch.zeros((2, 2), dtype=DTYPE)
    for j, (direction, dg) in enumerate(zip(directions, local_jvps, strict=True)):
        delta_e_owner = direction[ins._e_start + OWNER]
        S_dc[:, j] = (
            mu * phi * root6 * dg[:2]
            + mu * phi_prime * root6 * delta_e_owner * base_g[:2]
        )
    det_minus_A = torch.linalg.det(-A)
    det_minus_S = torch.linalg.det(-S_dc)
    det_minus_L = det_minus_A * det_minus_S

    report = {
        "proof_status": "NOT_A_CERTIFICATE",
        "scope": "one-shot canonical actual finite-probe m3+ diagnostic; deterministic Gauss descriptor quadrature, IMEX live future, autograd JVP; no finite difference and no parameter scan",
        "controls": {
            "horizon": HORIZON,
            "step": STEP,
            "n_u": N_U,
            "n_theta_reflection_half": N_THETA,
            "tail_survival_not_certified": math.exp(-HORIZON),
        },
        "actual_probe_amplitude_at_e1": 1.0 / 9.0,
        "boundary_base_gbar_even_coords_xx_yy": [float(x) for x in base_g[:2]],
        "boundary_base_gbar_min_diagonal": float(torch.min(base_g[:2]).item()),
        "local_schur_direction_jvps_even_xx_yy": [
            [float(x) for x in v[:2]] for v in local_jvps
        ],
        "half_angle_odd_coordinate_note": (
            "theta was reduced to [0,pi/2] only for reflection-even xx/yy readouts; "
            "the raw global xy coordinate is not integrated over its mirror and is "
            "therefore intentionally not reported or interpreted as odd leakage"
        ),
        "fast_basis_order": ["boundary_resource_alt", "boundary_radial_displacement_alt"],
        "structure_basis_order": ["boundary_radial_structure_alt", "boundary_tangential_structure_alt"],
        "A_fast": [[float(x) for x in row] for row in A],
        "B_fast_from_structure": [[float(x) for x in row] for row in B],
        "static_fast_coeff_minus_AinvB": [[float(x) for x in row] for row in fast_coeff],
        "S_dc_actual_target": [[float(x) for x in row] for row in S_dc],
        "det_minus_A": float(det_minus_A.item()),
        "det_minus_S_dc": float(det_minus_S.item()),
        "det_minus_L_via_exact_schur": float(det_minus_L.item()),
        "positive_real_root_implied_if_negative": bool(det_minus_L.item() < 0.0),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
