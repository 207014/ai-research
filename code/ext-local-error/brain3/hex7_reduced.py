"""Exact D6-invariant restriction of the frozen HEX7 local physics.

This module introduces no new dynamics.  It rewrites the existing HEX7
MaterialWorld + SpatialResourceField + LocalStructureField equations on the
D6-invariant manifold described in THEORY.md §36.
"""
from __future__ import annotations

import torch

from brain3.local_structure import LocalStructureConfig
from brain3.mechanochemistry import CohesiveBondConfig
from brain3.spatial_resource import SpatialResourceConfig

Tensor = torch.Tensor

STATE_NAMES = ("a", "C", "e_C", "e_B", "source", "s_C", "s_R", "s_T")


def _as_scalar(value, *, like: Tensor) -> Tensor:
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def scalar_structure_rate(e: Tensor, g: Tensor, cfg: LocalStructureConfig) -> Tensor:
    """Scalar eigenvalue form of the interior projected structure law."""
    phi = e / (e + float(cfg.e_half))
    g_pos = torch.clamp_min(g, 0.0)
    g_neg = torch.clamp_min(-g, 0.0)
    return float(cfg.growth_mobility) * phi * g_pos - float(cfg.removal_mobility) * g_neg


def d6_tensor_field(center: Tensor, radial: Tensor, tangential: Tensor) -> Tensor:
    """Return centre-isotropic / boundary radial-tangential D6 tensor field."""
    if center.ndim != 0 or radial.ndim != 0 or tangential.ndim != 0:
        raise ValueError("D6 scalar tensor coordinates must be rank-0 tensors")
    dtype, device = center.dtype, center.device
    out = torch.zeros((7, 2, 2), dtype=dtype, device=device)
    eye = torch.eye(2, dtype=dtype, device=device)
    out[0] = center * eye
    root3 = torch.sqrt(torch.as_tensor(3.0, dtype=dtype, device=device))
    ring = torch.stack(
        [
            torch.stack([_as_scalar(1.0, like=center), _as_scalar(0.0, like=center)]),
            torch.stack([_as_scalar(0.5, like=center), root3 / 2.0]),
            torch.stack([_as_scalar(-0.5, like=center), root3 / 2.0]),
            torch.stack([_as_scalar(-1.0, like=center), _as_scalar(0.0, like=center)]),
            torch.stack([_as_scalar(-0.5, like=center), -root3 / 2.0]),
            torch.stack([_as_scalar(0.5, like=center), -root3 / 2.0]),
        ]
    )
    for k, n in enumerate(ring, start=1):
        t = torch.stack([-n[1], n[0]])
        out[k] = radial * torch.outer(n, n) + tangential * torch.outer(t, t)
    return out


def reduced_rate(
    state: Tensor,
    credit: Tensor,
    *,
    structure_cfg: LocalStructureConfig | None = None,
    resource_cfg: SpatialResourceConfig | None = None,
    cohesive_cfg: CohesiveBondConfig | None = None,
) -> dict[str, Tensor]:
    """Return the exact THEORY §36 D6-invariant rate and named subterms.

    ``state`` order is ``(a,C,e_C,e_B,source,s_C,s_R,s_T)``.
    ``credit`` is ``(g_C,g_R,g_T)`` and is treated only as the current exact
    lifetime-credit input to the already-defined local structure flow.
    """
    if state.shape != (8,):
        raise ValueError("HEX7 reduced state must have shape [8]")
    if credit.shape != (3,):
        raise ValueError("HEX7 reduced credit must have shape [3]")
    if not torch.is_floating_point(state) or not torch.is_floating_point(credit):
        raise TypeError("HEX7 reduced state/credit must be floating point")

    scfg = structure_cfg or LocalStructureConfig()
    rcfg = resource_cfg or SpatialResourceConfig(
        material_volume=1.0,
        environment_diffusion_cutoff=1.25,
        environment_exchange_conductance=0.75,
        environment_exchange_cutoff=1.25,
        material_exchange_conductance=0.5,
        source_rate=0.125,
        loss_rate=0.125,
    )
    ccfg = cohesive_cfg or CohesiveBondConfig()

    a, C, e_c, e_b, source, s_c, s_r, s_t = state.unbind()
    g_c, g_r, g_t = credit.unbind()
    cutoff = float(ccfg.r0 + ccfg.delta)
    cutoff_sq = cutoff * cutoff

    phi_c = e_c / (e_c + float(scfg.e_half))
    phi_b = e_b / (e_b + float(scfg.e_half))
    contact_kernel = (1.0 - a.square() / cutoff_sq).square()

    center_env_d2 = _as_scalar(0.75, like=state)
    k_center = (1.0 - center_env_d2 / cutoff_sq).square()
    boundary_env_d2 = a.square() - 1.5 * a + 0.75
    k_boundary = (1.0 - boundary_env_d2 / cutoff_sq).square()

    env_pair_prefactor = float(rcfg.environment_exchange_conductance) * 0.25
    J_c = env_pair_prefactor * k_center * (4.0 * C - e_c)
    J_b = env_pair_prefactor * k_boundary * (4.0 * C - e_b)

    active_scale = float(scfg.active_force_scale)
    A_c = active_scale * contact_kernel * phi_c * s_c
    A_b = active_scale * contact_kernel * phi_b * 1.5 * (s_r + s_t)
    compression_stiffness = 6.0 * float(ccfg.bond_energy) / float(ccfg.delta) ** 2
    a_dot = 2.0 * compression_stiffness * (float(ccfg.r0) - a) - A_c - A_b

    C_dot = (
        -J_c
        - 2.0 * J_b
        + float(rcfg.source_rate) * source / 6.0
        - float(rcfg.loss_rate) * C
    )
    source_dot = -float(rcfg.source_rate) * source
    outflow_dot = 6.0 * float(rcfg.loss_rate) * C

    internal_prefactor = float(rcfg.material_exchange_conductance) * contact_kernel
    transport_c = 6.0 * J_c - 6.0 * internal_prefactor * (e_c - e_b)
    transport_b = 2.0 * J_b + internal_prefactor * (e_c - e_b)

    active_work_c = 6.0 * A_c * a_dot
    active_work_b = A_b * a_dot
    maintenance_c = 2.0 * float(scfg.maintenance_rate) * phi_c * s_c
    maintenance_b = float(scfg.maintenance_rate) * phi_b * (s_r + s_t)

    s_c_dot = scalar_structure_rate(e_c, g_c, scfg)
    s_r_dot = scalar_structure_rate(e_b, g_r, scfg)
    s_t_dot = scalar_structure_rate(e_b, g_t, scfg)
    principal_c = -2.0 * float(scfg.kappa_s) * s_c_dot
    principal_b = -float(scfg.kappa_s) * (s_r_dot + s_t_dot)

    e_c_dot = transport_c + active_work_c - maintenance_c + principal_c
    e_b_dot = transport_b + active_work_b - maintenance_b + principal_b

    state_rate = torch.stack(
        [a_dot, C_dot, e_c_dot, e_b_dot, source_dot, s_c_dot, s_r_dot, s_t_dot]
    )
    return {
        "state_rate": state_rate,
        "contact_kernel": contact_kernel,
        "center_environment_kernel": k_center,
        "boundary_environment_kernel": k_boundary,
        "environment_center_pair_flux": J_c,
        "environment_boundary_pair_flux": J_b,
        "active_center_amplitude": A_c,
        "active_boundary_radial_amplitude": A_b,
        "transport_center": transport_c,
        "transport_boundary": transport_b,
        "active_work_center": active_work_c,
        "active_work_boundary": active_work_b,
        "maintenance_center": maintenance_c,
        "maintenance_boundary": maintenance_b,
        "principal_center": principal_c,
        "principal_boundary": principal_b,
        "outflow_rate": outflow_dot,
    }
