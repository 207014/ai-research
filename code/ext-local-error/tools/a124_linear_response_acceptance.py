"""Formula-level acceptance for the A124 deterministic linear-response inspector.

No morphology, division, learning, or time integration is performed.  The
script only checks derivatives and symmetry identities already fixed by
THEORY.md §25.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain3.linear_response import LinearResponseInspector  # noqa: E402
from brain3.local_structure import LocalStructureConfig  # noqa: E402
from brain3.material_world import MaterialWorld, MaterialWorldConfig  # noqa: E402
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig  # noqa: E402
from brain3.spatial_resource import (  # noqa: E402
    SpatialResourceConfig,
    SpatialResourceField,
)


DTYPE = torch.float64
TOL_DERIV = 3e-7
TOL_ID = 3e-11
REPORT = ROOT / "reports" / "a124_linear_response_acceptance.json"


def max_abs(x: torch.Tensor) -> float:
    return float(torch.max(torch.abs(x)).item()) if x.numel() else 0.0


def generic_system() -> tuple[MaterialWorld, SpatialResourceField]:
    cohesive = CohesiveBond(
        CohesiveBondConfig(r0=1.0, delta=0.30, bond_energy=0.7)
    )
    structure_cfg = LocalStructureConfig(
        kappa_s=2.5,
        e_half=0.8,
        active_force_scale=0.75,
        maintenance_rate=0.06,
        probe_max=0.15,
        credit_gain=0.05,
        growth_mobility=0.03,
        removal_mobility=0.04,
    )
    world = MaterialWorld(
        torch.tensor(
            [[0.05, 0.08], [0.96, 0.18], [0.55, 0.92]], dtype=DTYPE
        ),
        torch.tensor([0.72, 1.08, 0.51], dtype=DTYPE),
        cohesive=cohesive,
        cfg=MaterialWorldConfig(drag=1.4),
        structure_cfg=structure_cfg,
    )
    env_pos = torch.tensor(
        [[-0.20, 0.25], [0.72, -0.18], [1.20, 0.86]], dtype=DTYPE
    )
    env_vol = torch.tensor([0.8, 1.1, 0.65], dtype=DTYPE)
    env_conc = torch.tensor([1.15, 0.62, 0.93], dtype=DTYPE)
    conductance = torch.tensor(
        [[0.0, 0.35, 0.0], [0.35, 0.0, 0.25], [0.0, 0.25, 0.0]],
        dtype=DTYPE,
    )
    field = SpatialResourceField(
        env_pos,
        volumes=env_vol,
        resource=env_vol * env_conc,
        conductance=conductance,
        source_inventory=2.2,
        source_weights=torch.tensor([0.7, 0.3, 0.0], dtype=DTYPE),
        loss_weights=torch.tensor([0.0, 0.4, 0.9], dtype=DTYPE),
        cfg=SpatialResourceConfig(
            material_volume=0.9,
            environment_diffusion_cutoff=1.20,
            environment_exchange_conductance=0.85,
            environment_exchange_cutoff=1.35,
            material_exchange_conductance=0.38,
            source_rate=0.11,
            loss_rate=0.14,
        ),
    )
    return world, field


def symmetric_stationary_system() -> tuple[MaterialWorld, SpatialResourceField]:
    d = 2
    r0 = 1.0
    ring = [
        [r0 * math.cos(k * math.pi / 3.0), r0 * math.sin(k * math.pi / 3.0)]
        for k in range(6)
    ]
    positions = torch.tensor([[0.0, 0.0], *ring], dtype=DTYPE)
    cohesive = CohesiveBond(
        CohesiveBondConfig(r0=r0, delta=0.20, bond_energy=0.8)
    )
    structure_cfg = LocalStructureConfig(
        kappa_s=3.0,
        e_half=0.7,
        active_force_scale=0.9,
        maintenance_rate=0.08,
        probe_max=0.16,
        credit_gain=0.05,
        growth_mobility=0.04,
        removal_mobility=0.06,
    )
    material_volume = 1.0
    concentration = 1.0
    world = MaterialWorld(
        positions,
        torch.full((7,), concentration * material_volume, dtype=DTYPE),
        cohesive=cohesive,
        cfg=MaterialWorldConfig(drag=1.7),
        structure_cfg=structure_cfg,
    )

    env_radius = 0.45
    env_pos = torch.tensor(
        [
            [
                env_radius * math.cos((k + 0.5) * math.pi / 3.0),
                env_radius * math.sin((k + 0.5) * math.pi / 3.0),
            ]
            for k in range(6)
        ],
        dtype=DTYPE,
    )
    env_vol = torch.full((6,), 0.30, dtype=DTYPE)
    field = SpatialResourceField(
        env_pos,
        volumes=env_vol,
        resource=env_vol * concentration,
        conductance=torch.zeros((6, 6), dtype=DTYPE),
        source_inventory=0.0,
        source_weights=torch.ones(6, dtype=DTYPE),
        loss_weights=torch.zeros(6, dtype=DTYPE),
        cfg=SpatialResourceConfig(
            material_volume=material_volume,
            environment_diffusion_cutoff=1.0,
            environment_exchange_conductance=0.8,
            environment_exchange_cutoff=1.4,
            material_exchange_conductance=0.45,
            source_rate=0.0,
            loss_rate=0.0,
        ),
    )
    return world, field


def gradient_second_order(
    gradient_x: float,
    *,
    rotation: float = 0.0,
) -> torch.Tensor:
    """Exact local O(T^2) tensor response for a rotated linear resource gradient."""
    world, field = symmetric_stationary_system()
    c = math.cos(rotation)
    s = math.sin(rotation)
    R = torch.tensor([[c, -s], [s, c]], dtype=DTYPE)
    world.positions = world.positions @ R.T
    field.positions = field.positions @ R.T
    gradient = R @ torch.tensor([gradient_x, 0.0], dtype=DTYPE)
    field.C = field.volumes * (1.0 + field.positions @ gradient)
    inspector = LinearResponseInspector(world, field)
    coeff = inspector.trajectory_short_time_coefficients()
    return inspector.local_marginal_tensors(coeff["second"])


def main() -> int:
    # ------------------------------------------------------------------
    # 1. AD Jacobians against direct directional finite differences.
    # ------------------------------------------------------------------
    world, field = generic_system()
    inspector = LinearResponseInspector(world, field)
    jac = inspector.jacobians()
    z = inspector.base_state.clone()
    p0 = torch.zeros(inspector.n_probe, dtype=DTYPE)

    gen = torch.Generator().manual_seed(20261031)
    eps = 2e-6
    rate_errors: list[float] = []
    surplus_errors: list[float] = []
    for _ in range(3):
        dz = torch.randn(inspector.n_state, dtype=DTYPE, generator=gen)
        dp = torch.randn(inspector.n_probe, dtype=DTYPE, generator=gen)
        dz = dz / torch.linalg.vector_norm(dz)
        dp = dp / torch.linalg.vector_norm(dp)

        fd_rate = (
            inspector.fast_rate(z + eps * dz, p0 + eps * dp)
            - inspector.fast_rate(z - eps * dz, p0 - eps * dp)
        ) / (2.0 * eps)
        ad_rate = jac.A @ dz + jac.B @ dp
        rate_errors.append(max_abs(fd_rate - ad_rate))

        fd_surplus = (
            inspector.operating_surplus(z + eps * dz, p0 + eps * dp)
            - inspector.operating_surplus(z - eps * dz, p0 - eps * dp)
        ) / (2.0 * eps)
        ad_surplus = jac.C @ dz + jac.D @ dp
        surplus_errors.append(max_abs(fd_surplus - ad_surplus))

    max_rate_directional_error = max(rate_errors)
    max_surplus_directional_error = max(surplus_errors)

    # ------------------------------------------------------------------
    # 2. Q must be exactly the physical e <-> kappa_s tr(P) transaction.
    # ------------------------------------------------------------------
    v = torch.tensor([0.6, 0.8], dtype=DTYPE)
    P0 = 0.13 * torch.outer(v, v)
    P = torch.zeros((inspector.n_material, inspector.d, inspector.d), dtype=DTYPE)
    P[0] = P0
    p_phys = inspector.probe_coordinates(P)
    q_state_delta = jac.Q @ p_phys
    expected_q = torch.zeros_like(q_state_delta)
    expected_q[inspector._e_start] = -float(world.structure.cfg.kappa_s) * torch.trace(P0)
    q_transaction_error = max_abs(q_state_delta - expected_q)

    # One-sided physical derivative: probe is PSD and initial debit is applied.
    physical_eps = 5e-7
    physical_fd = (
        inspector.operating_surplus(
            z + physical_eps * (jac.Q @ p_phys), physical_eps * p_phys
        )
        - inspector.operating_surplus(z, p0)
    ) / physical_eps
    physical_ad = (jac.D + jac.C @ jac.Q) @ p_phys
    physical_probe_derivative_error = max_abs(physical_fd - physical_ad)

    # ------------------------------------------------------------------
    # 3. Strictly stationary D6-symmetric body: center first-order marginal
    #    must be isotropic and match the analytic O(T) coefficient exactly.
    # ------------------------------------------------------------------
    sym_world, sym_field = symmetric_stationary_system()
    sym_inspector = LinearResponseInspector(sym_world, sym_field)
    sym_p0 = torch.zeros(sym_inspector.n_probe, dtype=DTYPE)
    stationary_rate = sym_inspector.fast_rate(sym_inspector.base_state, sym_p0)
    stationary_rate_norm = float(torch.linalg.vector_norm(stationary_rate).item())

    coeff = sym_inspector.short_time_coefficients()
    first_tensors = sym_inspector.local_marginal_tensors(coeff["first"])
    center_G1 = first_tensors[0]
    center_iso = 0.5 * torch.trace(center_G1)
    center_anisotropic = center_G1 - center_iso * torch.eye(2, dtype=DTYPE)
    center_anisotropy_error = max_abs(center_anisotropic)

    exchange = sym_field.environment_material_exchange(
        sym_world.positions, sym_world.resources
    )
    material_diff = sym_field.material_diffusion(
        sym_world.positions,
        sym_world.resources,
        material_cutoff=sym_world.cohesive.cutoff,
    )
    env_weight = torch.sum(sym_field.volumes * exchange["kernel"][:, 0])
    mat_weight = torch.sum(material_diff["kernel"][0])
    e0 = sym_world.resources[0]
    phi0 = e0 / (e0 + float(sym_world.structure.cfg.e_half))
    expected_g_iso = (
        float(sym_world.structure.cfg.kappa_s)
        / float(sym_field.cfg.material_volume)
        * (
            float(sym_field.cfg.environment_exchange_conductance) * env_weight
            + float(sym_field.cfg.material_exchange_conductance) * mat_weight
        )
        - float(sym_world.structure.cfg.maintenance_rate) * phi0
    )
    center_isotropic_formula_error = abs(float(center_iso.item() - expected_g_iso.item()))
    center_first_eigenvalues = torch.linalg.eigvalsh(center_G1)

    # The frozen finite-window response is not used as a morphology experiment;
    # just verify its T->0 derivative converges to the already-proved first term.
    small_T = 1e-5
    small_response = sym_inspector.frozen_response(small_T)
    small_tensors = sym_inspector.local_marginal_tensors(small_response)
    frozen_small_T_error = max_abs(small_tensors / small_T - first_tensors)

    # ------------------------------------------------------------------
    # 4. Exact nonstationary T^2 coefficient implementation.
    #    At a stationary base it must reduce to the frozen formula.  At a
    #    moving base, nested AD is checked once against a central directional
    #    difference of L(z)=D+C Q.  The finite difference is only an identity
    #    check; the canonical coefficient is the nested-AD value.
    # ------------------------------------------------------------------
    trajectory_stationary = sym_inspector.trajectory_short_time_coefficients()
    stationary_first_reduction_error = max_abs(
        trajectory_stationary["first"] - coeff["first"]
    )
    stationary_second_reduction_error = max_abs(
        trajectory_stationary["second"] - coeff["second"]
    )

    grad_world, grad_field = symmetric_stationary_system()
    gradient_strength = 0.45
    grad_field.C = grad_field.volumes * (
        1.0 + gradient_strength * grad_field.positions[:, 0]
    )
    grad_inspector = LinearResponseInspector(grad_world, grad_field)
    grad_coeff = grad_inspector.trajectory_short_time_coefficients()
    grad_F0 = grad_coeff["base_rate"]
    grad_z = grad_inspector.base_state
    material_eps = 1e-6
    L_plus = grad_inspector.instantaneous_probe_response(
        grad_z + material_eps * grad_F0
    )
    L_minus = grad_inspector.instantaneous_probe_response(
        grad_z - material_eps * grad_F0
    )
    material_derivative_fd = (L_plus - L_minus) / (2.0 * material_eps)
    nonstationary_material_derivative_error = max_abs(
        grad_coeff["material_derivative_of_first"] - material_derivative_fd
    )

    # Physical covariance of the exact nonstationary O(T^2) direction signal.
    # D6 symmetry maps right<->left when the x-gradient is reversed.  A rigid
    # rotation of body+environment+gradient must rotate the response tensor.
    plus = gradient_second_order(0.25)
    minus = gradient_second_order(-0.25)
    gradient_flip_right_left_error = max_abs(plus[1] - minus[4])
    gradient_flip_left_right_error = max_abs(plus[4] - minus[1])

    theta = 0.37
    rotated = gradient_second_order(0.25, rotation=theta)
    c = math.cos(theta)
    s = math.sin(theta)
    R = torch.tensor([[c, -s], [s, c]], dtype=DTYPE)
    rotation_right_error = max_abs(rotated[1] - R @ plus[1] @ R.T)
    rotation_center_error = max_abs(rotated[0] - R @ plus[0] @ R.T)
    right_eigenvalues = torch.linalg.eigvalsh(plus[1])
    right_anisotropy = float((right_eigenvalues[1] - right_eigenvalues[0]).item())

    # ------------------------------------------------------------------
    # 5. Physical exponential probe lifetime.  Verify the canonical resolvent
    #    against one independent block-generator resolvent identity.  No time
    #    integration or tuned cutoff enters this check.
    # ------------------------------------------------------------------
    mean_lifetime = float(sym_world.structure.cfg.probe_mean_lifetime)
    lifetime = sym_inspector.exponential_lifetime_marginal(mean_lifetime)
    lifetime_residual_b = max_abs(lifetime["residual_b"])
    lifetime_residual_q = max_abs(lifetime["residual_q"])
    rho = float(lifetime["rho"].item())
    sym_jac = sym_inspector.jacobians()
    nz, np = sym_inspector.n_state, sym_inspector.n_probe
    block_generator = torch.zeros((nz + np, nz + np), dtype=DTYPE)
    block_generator[:nz, :nz] = sym_jac.A
    block_generator[:nz, nz:] = sym_jac.B
    initial_map = torch.zeros((nz + np, np), dtype=DTYPE)
    initial_map[:nz] = sym_jac.Q
    initial_map[nz:] = torch.eye(np, dtype=DTYPE)
    output_map = torch.cat([sym_jac.C, sym_jac.D], dim=1)
    killed_operator = rho * torch.eye(nz + np, dtype=DTYPE) - block_generator
    block_lifetime_gain = rho * output_map @ torch.linalg.solve(
        killed_operator, initial_map
    )
    lifetime_block_identity_error = max_abs(
        lifetime["gain"] - block_lifetime_gain
    )
    lifetime_tensors = sym_inspector.local_marginal_tensors(lifetime["gain"])
    lifetime_center = lifetime_tensors[0]
    lifetime_center_eigenvalues = torch.linalg.eigvalsh(lifetime_center)
    lifetime_center_anisotropy = max_abs(
        lifetime_center
        - 0.5 * torch.trace(lifetime_center) * torch.eye(2, dtype=DTYPE)
    )

    # ------------------------------------------------------------------
    # 6. The complete closed pulse is retained only as a diagnostic identity
    #    and long-time operating-rate limit; it is not the canonical credit.
    # ------------------------------------------------------------------
    closed = sym_inspector.closed_cycle_marginal()
    closed_poisson_error = max_abs(closed["poisson_residual"])
    closed_eigenvalues = closed["eigenvalues"]
    closed_max_real_eigenvalue = float(closed_eigenvalues.real.max().item())
    closed_rank = int(closed["rank"].item())
    closed_rank_square = int(closed["rank_square"].item())
    closed_nullity = sym_inspector.n_state - closed_rank
    neutral_semisimple = closed_rank_square == closed_rank
    closed_tensors = sym_inspector.local_marginal_tensors(
        closed["gain_per_hold_time"]
    )
    closed_center = closed_tensors[0]
    closed_boundary = closed_tensors[1]
    closed_center_eigenvalues = torch.linalg.eigvalsh(closed_center)
    closed_boundary_eigenvalues = torch.linalg.eigvalsh(closed_boundary)
    closed_uniformity_error = max_abs(closed_tensors - closed_center.unsqueeze(0))

    pulse_window = 0.73
    pulse = sym_inspector.closed_cycle_pulse_identity(pulse_window)
    closed_pulse_identity_error = max_abs(pulse["identity_residual"])

    # The +4.18 I open-window term and the negative long-time diagnostic are
    # both legitimate temporal limits.  Neither alone is the canonical birth
    # verdict: the material phenotype tau_p selects the exponential resolvent.
    open_window_transient_positive = bool(torch.min(center_first_eigenvalues) > 0.0)
    temporal_sign_conflict = bool(
        torch.min(center_first_eigenvalues) > 0.0
        and torch.max(closed_center_eigenvalues) < 0.0
    )

    passed = all(
        [
            max_rate_directional_error < TOL_DERIV,
            max_surplus_directional_error < TOL_DERIV,
            q_transaction_error < TOL_ID,
            physical_probe_derivative_error < TOL_DERIV,
            stationary_rate_norm < 2e-11,
            center_anisotropy_error < TOL_ID,
            center_isotropic_formula_error < TOL_ID,
            frozen_small_T_error < 2e-4,
            stationary_first_reduction_error < TOL_ID,
            stationary_second_reduction_error < 2e-10,
            nonstationary_material_derivative_error < 3e-7,
            gradient_flip_right_left_error < TOL_ID,
            gradient_flip_left_right_error < TOL_ID,
            rotation_right_error < TOL_ID,
            rotation_center_error < TOL_ID,
            lifetime_residual_b < TOL_ID,
            lifetime_residual_q < TOL_ID,
            lifetime_block_identity_error < TOL_ID,
            lifetime_center_anisotropy < TOL_ID,
            closed_poisson_error < TOL_ID,
            closed_max_real_eigenvalue < TOL_ID,
            neutral_semisimple,
            closed_pulse_identity_error < 2e-10,
            closed_uniformity_error < TOL_ID,
            temporal_sign_conflict,
        ]
    )

    result = {
        "gate": "A124_linear_response_formula_acceptance",
        "scope": "Jacobian and symmetry identities only; no morphology, division, learning, or training",
        "dtype": str(DTYPE),
        "directional_derivatives": {
            "rate_errors": rate_errors,
            "surplus_errors": surplus_errors,
            "max_rate_error": max_rate_directional_error,
            "max_surplus_error": max_surplus_directional_error,
        },
        "probe_initial_debit": {
            "Q_transaction_error": q_transaction_error,
            "physical_one_sided_derivative_error": physical_probe_derivative_error,
        },
        "symmetric_stationary_base": {
            "fast_rate_norm": stationary_rate_norm,
            "center_G1": center_G1.tolist(),
            "center_G1_eigenvalues": center_first_eigenvalues.tolist(),
            "center_anisotropy_error": center_anisotropy_error,
            "analytic_g_iso": float(expected_g_iso.item()),
            "center_isotropic_formula_error": center_isotropic_formula_error,
            "open_window_transient_positive": open_window_transient_positive,
            "canonical_birth_verdict": "use exponential_lifetime_G_tau for the material's physical tau_p",
            "frozen_small_T_over_T_error": frozen_small_T_error,
        },
        "trajectory_second_order": {
            "stationary_first_reduction_error": stationary_first_reduction_error,
            "stationary_second_reduction_error": stationary_second_reduction_error,
            "nonstationary_base_rate_norm": float(torch.linalg.vector_norm(grad_F0).item()),
            "nested_AD_vs_directional_difference_error": nonstationary_material_derivative_error,
            "directionality_gradient_x": 0.25,
            "right_tensor": plus[1].tolist(),
            "right_eigenvalues": right_eigenvalues.tolist(),
            "right_anisotropy": right_anisotropy,
            "gradient_flip_right_left_error": gradient_flip_right_left_error,
            "gradient_flip_left_right_error": gradient_flip_left_right_error,
            "rotation_angle_rad": theta,
            "rotation_right_error": rotation_right_error,
            "rotation_center_error": rotation_center_error,
            "interpretation": "finite-window directionality diagnostic; canonical temporal weighting comes from probe lifetime",
        },
        "exponential_lifetime_credit": {
            "mean_lifetime": mean_lifetime,
            "death_hazard_rho": rho,
            "solve_residual_B": lifetime_residual_b,
            "solve_residual_Q": lifetime_residual_q,
            "block_resolvent_identity_error": lifetime_block_identity_error,
            "center_tensor": lifetime_center.tolist(),
            "center_eigenvalues": lifetime_center_eigenvalues.tolist(),
            "center_anisotropy_error": lifetime_center_anisotropy,
        },
        "closed_cycle_diagnostic": {
            "poisson_residual": closed_poisson_error,
            "max_real_A_eigenvalue": closed_max_real_eigenvalue,
            "rank_A": closed_rank,
            "rank_A2": closed_rank_square,
            "nullity_A": closed_nullity,
            "neutral_modes_semisimple": neutral_semisimple,
            "center_tensor_per_hold_time": closed_center.tolist(),
            "center_eigenvalues": closed_center_eigenvalues.tolist(),
            "boundary_tensor_per_hold_time": closed_boundary.tolist(),
            "boundary_eigenvalues": closed_boundary_eigenvalues.tolist(),
            "uniformity_error": closed_uniformity_error,
            "pulse_window": pulse_window,
            "exact_open_plus_tail_vs_poisson_error": closed_pulse_identity_error,
            "temporal_sign_conflict_with_short_limit": temporal_sign_conflict,
            "interpretation": "diagnostic/long-time operating-rate limit only, not canonical finite-lifetime credit",
        },
        "passed": passed,
    }
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
