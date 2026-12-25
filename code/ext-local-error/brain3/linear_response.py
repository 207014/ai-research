"""Read-only linear-response inspector for the A124 microscopic equations.

This module does not integrate morphology or update persistent structure.  It
only assembles the already-canonical fast ODE and differentiates it.  Probe
coordinates use an orthonormal basis of symmetric tensors, so the returned
local gradients map back to physical symmetric tensors without coordinate
weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from brain3.material_world import MaterialWorld, MaterialWorldConfig
from brain3.mechanochemistry import CohesiveBond
from brain3.spatial_resource import SpatialResourceField


Tensor = torch.Tensor


def symmetric_basis(
    spatial_dim: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> Tensor:
    """Return an orthonormal Frobenius basis of Sym(d)."""
    d = int(spatial_dim)
    if d <= 0:
        raise ValueError("spatial_dim must be positive")
    out: list[Tensor] = []
    for a in range(d):
        x = torch.zeros((d, d), dtype=dtype, device=device)
        x[a, a] = 1.0
        out.append(x)
    inv_sqrt2 = 2.0**-0.5
    for a in range(d):
        for b in range(a + 1, d):
            x = torch.zeros((d, d), dtype=dtype, device=device)
            x[a, b] = inv_sqrt2
            x[b, a] = inv_sqrt2
            out.append(x)
    return torch.stack(out)


@dataclass(frozen=True)
class LinearResponseJacobians:
    A: Tensor
    B: Tensor
    C: Tensor
    D: Tensor
    Q: Tensor


class LinearResponseInspector:
    """Differentiate the current fast mechanics/resource equations at fixed S."""

    def __init__(self, world: MaterialWorld, field: SpatialResourceField) -> None:
        if world.spatial_dim != field.spatial_dim:
            raise ValueError("world/field spatial dimensions differ")
        if world.structure.probe_active or world.structure.credit_pending:
            raise ValueError("linear response requires no runtime probe transaction")

        self.n_material = world.n_material
        self.d = world.spatial_dim
        self.n_env = field.n_env
        self.n_sym = self.d * (self.d + 1) // 2
        self.n_probe = self.n_material * self.n_sym
        self.n_state = self.n_material * self.d + self.n_env + self.n_material + 1

        self.dtype = world.positions.dtype
        self.device = world.positions.device
        self.basis = symmetric_basis(
            self.d, dtype=self.dtype, device=self.device
        )

        self.cohesive: CohesiveBond = world.cohesive
        self.world_cfg: MaterialWorldConfig = world.cfg
        self.structure_cfg = world.structure.cfg
        self.persistent_structure = world.structure.S.detach().clone()

        self.env_positions = field.positions.detach().clone()
        self.env_volumes = field.volumes.detach().clone()
        self.env_conductance = field.G.detach().clone()
        self.source_weights = field.source_weights.detach().clone()
        self.loss_weights = field.loss_weights.detach().clone()
        self.resource_cfg = field.cfg

        self.base_state = self.pack_state(
            world.positions.detach(),
            field.C.detach(),
            world.resources.detach(),
            field.source.detach(),
        )

    @property
    def _x_size(self) -> int:
        return self.n_material * self.d

    @property
    def _c_start(self) -> int:
        return self._x_size

    @property
    def _e_start(self) -> int:
        return self._x_size + self.n_env

    @property
    def _source_index(self) -> int:
        return self.n_state - 1

    def pack_state(
        self,
        positions: Tensor,
        environment_resource: Tensor,
        material_resource: Tensor,
        source_inventory: Tensor,
    ) -> Tensor:
        return torch.cat(
            [
                positions.reshape(-1),
                environment_resource.reshape(-1),
                material_resource.reshape(-1),
                source_inventory.reshape(1),
            ]
        )

    def unpack_state(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if state.shape != (self.n_state,):
            raise ValueError("state has wrong shape")
        x_end = self._x_size
        c_end = self._e_start
        e_end = self._source_index
        positions = state[:x_end].reshape(self.n_material, self.d)
        environment_resource = state[x_end:c_end]
        material_resource = state[c_end:e_end]
        source_inventory = state[e_end]
        return positions, environment_resource, material_resource, source_inventory

    def probe_tensor(self, probe_coordinates: Tensor) -> Tensor:
        if probe_coordinates.shape != (self.n_probe,):
            raise ValueError("probe_coordinates has wrong shape")
        coeff = probe_coordinates.reshape(self.n_material, self.n_sym)
        return torch.einsum("nk,kab->nab", coeff, self.basis)

    def probe_coordinates(self, probe_tensor: Tensor) -> Tensor:
        if probe_tensor.shape != (self.n_material, self.d, self.d):
            raise ValueError("probe_tensor has wrong shape")
        coeff = torch.einsum("nab,kab->nk", probe_tensor, self.basis)
        return coeff.reshape(-1)

    def initial_debit_matrix(self) -> Tensor:
        """Return Q in delta z(0)=Q p from e<->kappa_s tr(P)."""
        Q = torch.zeros(
            (self.n_state, self.n_probe), dtype=self.dtype, device=self.device
        )
        traces = torch.diagonal(self.basis, dim1=-2, dim2=-1).sum(-1)
        kappa = float(self.structure_cfg.kappa_s)
        for i in range(self.n_material):
            row = self._e_start + i
            col = i * self.n_sym
            Q[row, col : col + self.n_sym] = -kappa * traces
        return Q

    def _objects(self, state: Tensor, probe_coordinates: Tensor) -> tuple[MaterialWorld, SpatialResourceField]:
        x, C, e, source = self.unpack_state(state)
        world = MaterialWorld(
            x,
            e,
            cohesive=self.cohesive,
            cfg=self.world_cfg,
            structure_cfg=self.structure_cfg,
            structure=self.persistent_structure,
        )
        world.structure.P = self.probe_tensor(probe_coordinates)
        field = SpatialResourceField(
            self.env_positions,
            self.env_volumes,
            C,
            self.env_conductance,
            source_inventory=source,
            source_weights=self.source_weights,
            loss_weights=self.loss_weights,
            cfg=self.resource_cfg,
        )
        return world, field

    def fast_rate(self, state: Tensor, probe_coordinates: Tensor) -> Tensor:
        world, field = self._objects(state, probe_coordinates)
        mechanics = world.mechanical_rates()
        transport = world.spatial_resource_rates(field)
        x_dot = mechanics["velocity"]
        C_dot = transport["environment_rate"]
        e_dot = transport["material_rate"] + mechanics["resource_rate"]
        source_dot = transport["source_rate"]
        return self.pack_state(x_dot, C_dot, e_dot, source_dot)

    def operating_surplus(self, state: Tensor, probe_coordinates: Tensor) -> Tensor:
        world, field = self._objects(state, probe_coordinates)
        return world.operating_metabolic_surplus(field)["surplus"]

    def dynamics_jacobians(self, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return only A=dF/dz and B=dF/dp for the fast ODE."""
        z = self.base_state if state is None else state
        if z.shape != (self.n_state,):
            raise ValueError("state has wrong shape")
        p0 = torch.zeros(self.n_probe, dtype=self.dtype, device=self.device)
        A, B = torch.autograd.functional.jacobian(
            lambda zz, pp: self.fast_rate(zz, pp),
            (z, p0),
            create_graph=False,
            strict=False,
            vectorize=False,
        )
        return A, B

    def output_jacobians(self, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return only C=dr/dz and D=dr/dp for local operating surplus."""
        z = self.base_state if state is None else state
        if z.shape != (self.n_state,):
            raise ValueError("state has wrong shape")
        p0 = torch.zeros(self.n_probe, dtype=self.dtype, device=self.device)
        C, D = torch.autograd.functional.jacobian(
            lambda zz, pp: self.operating_surplus(zz, pp),
            (z, p0),
            create_graph=False,
            strict=False,
            vectorize=False,
        )
        return C, D

    def jacobians(self, state: Tensor | None = None) -> LinearResponseJacobians:
        z = self.base_state if state is None else state
        if z.shape != (self.n_state,):
            raise ValueError("state has wrong shape")
        A, B = self.dynamics_jacobians(z)
        C, D = self.output_jacobians(z)
        return LinearResponseJacobians(A=A, B=B, C=C, D=D, Q=self.initial_debit_matrix())

    def short_time_coefficients(
        self, state: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Return stationary/frozen G(T)=T G1 + T^2 G2 + O(T^3).

        This form is exact only when the unprobed base state is stationary.
        For a moving base trajectory use ``trajectory_short_time_coefficients``.
        """
        jac = self.jacobians(state)
        first = jac.D + jac.C @ jac.Q
        second = 0.5 * (jac.C @ jac.A @ jac.Q + jac.C @ jac.B)
        return {"first": first, "second": second}

    def instantaneous_probe_response(
        self,
        state: Tensor,
        *,
        create_graph: bool = False,
    ) -> Tensor:
        """Return L(z)=D(z)+C(z)Q, the physical t=0 probe response."""
        if state.shape != (self.n_state,):
            raise ValueError("state has wrong shape")
        p0 = torch.zeros(self.n_probe, dtype=self.dtype, device=self.device)
        C, D = torch.autograd.functional.jacobian(
            lambda zz, pp: self.operating_surplus(zz, pp),
            (state, p0),
            create_graph=create_graph,
            strict=False,
            vectorize=False,
        )
        return D + C @ self.initial_debit_matrix()

    def trajectory_short_time_coefficients(
        self, state: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Exact local Taylor coefficients along an arbitrary unprobed base.

        For z_dot=F(z,p), z(0,p)=z0+Qp and operating output h(z,p),

            G(T) = T L0
                 + T^2/2 [ dL0/dz F0 + C0(A0 Q + B0) ]
                 + O(T^3),

        with L0=D0+C0Q.  The material derivative is evaluated by nested
        automatic differentiation; no finite-difference scale enters this
        canonical coefficient.
        """
        z = self.base_state if state is None else state
        if z.shape != (self.n_state,):
            raise ValueError("state has wrong shape")
        p0 = torch.zeros(self.n_probe, dtype=self.dtype, device=self.device)
        jac = self.jacobians(z)
        first = jac.D + jac.C @ jac.Q
        base_rate = self.fast_rate(z, p0)

        def first_at(zz: Tensor) -> Tensor:
            return self.instantaneous_probe_response(zz, create_graph=True)

        _, material_derivative = torch.autograd.functional.jvp(
            first_at,
            z,
            base_rate,
            create_graph=False,
            strict=False,
        )
        second = 0.5 * (
            material_derivative + jac.C @ (jac.A @ jac.Q + jac.B)
        )
        return {
            "first": first,
            "second": second,
            "base_rate": base_rate,
            "material_derivative_of_first": material_derivative,
        }

    def frozen_response(
        self, window: float, state: Tensor | None = None
    ) -> Tensor:
        """Exact constant-coefficient linear response d integral(r) / d p.

        This is exact for a stationary base with constant A/B/C/D.  On a
        nonstationary trajectory it is only the local frozen-coefficient
        response and must not be mislabeled as the full causal response.
        """
        if window <= 0.0:
            raise ValueError("window must be positive")
        jac = self.jacobians(state)
        nz, np = self.n_state, self.n_probe
        nr = self.n_material
        total = nz + np + nr
        generator = torch.zeros((total, total), dtype=self.dtype, device=self.device)
        generator[:nz, :nz] = jac.A
        generator[:nz, nz : nz + np] = jac.B
        generator[nz + np :, :nz] = jac.C
        generator[nz + np :, nz : nz + np] = jac.D

        initial_map = torch.zeros((total, np), dtype=self.dtype, device=self.device)
        initial_map[:nz] = jac.Q
        initial_map[nz : nz + np] = torch.eye(np, dtype=self.dtype, device=self.device)
        propagated = torch.matrix_exp(generator * float(window)) @ initial_map
        return propagated[nz + np :]

    def frozen_state_sensitivity(
        self, window: float, state: Tensor | None = None
    ) -> Tensor:
        """Exact held-probe state sensitivity immediately before retraction.

        The physical probe starts with ``delta z(0+)=Qp`` and remains constant
        for ``window``.  This returns ``partial z(window-)/partial p`` under the
        frozen stationary linearization.  No numerical time stepping is used.
        """
        if window <= 0.0:
            raise ValueError("window must be positive")
        jac = self.jacobians(state)
        nz, np = self.n_state, self.n_probe
        generator = torch.zeros(
            (nz + np, nz + np), dtype=self.dtype, device=self.device
        )
        generator[:nz, :nz] = jac.A
        generator[:nz, nz:] = jac.B

        initial_map = torch.zeros(
            (nz + np, np), dtype=self.dtype, device=self.device
        )
        initial_map[:nz] = jac.Q
        initial_map[nz:] = torch.eye(np, dtype=self.dtype, device=self.device)
        propagated = torch.matrix_exp(generator * float(window)) @ initial_map
        return propagated[:nz]

    def exponential_lifetime_marginal(
        self, mean_lifetime: float, state: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Exact stationary marginal for a local exponential probe lifetime.

        If ``T_p ~ Exp(rho)`` with ``rho=1/mean_lifetime``, the normalized
        expected operating consequence is

            G_tau = D + C (rho I-A)^-1 B
                      + rho C (rho I-A)^-1 Q.

        This is a physical lifetime resolvent, not a numerical regularizer:
        ``rho`` is the actual death hazard of the metastable probe.  The method
        reports solve residuals explicitly and never adds an epsilon shift.
        """
        if mean_lifetime <= 0.0:
            raise ValueError("mean_lifetime must be positive")
        z = self.base_state if state is None else state
        if z.shape != (self.n_state,):
            raise ValueError("state has wrong shape")
        jac = self.jacobians(z)
        rho = 1.0 / float(mean_lifetime)
        operator = rho * torch.eye(
            self.n_state, dtype=self.dtype, device=self.device
        ) - jac.A
        response_b = torch.linalg.solve(operator, jac.B)
        response_q = torch.linalg.solve(operator, jac.Q)
        gain = (
            jac.D
            + jac.C @ response_b
            + rho * (jac.C @ response_q)
        )
        return {
            "gain": gain,
            "rho": torch.as_tensor(rho, dtype=self.dtype, device=self.device),
            "operator": operator,
            "response_b": response_b,
            "response_q": response_q,
            "residual_b": operator @ response_b - jac.B,
            "residual_q": operator @ response_q - jac.Q,
        }

    def closed_cycle_marginal(
        self, state: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Diagnostic stationary marginal after a fully closed probe cycle.

        For a stationary base, solve the unregularized adjoint Poisson equation

            A^T Lambda = -C^T.

        Whenever the observable causal tail is integrable, the complete-pulse
        marginal per unit probe-hold time is

            G_cycle / T_p = D + Lambda^T B.

        ``Q`` is absent because the probe inventory debit and refund are the two
        opposite jumps of one reversible transaction.  This remains useful as
        an implementation identity and long-time operating-rate diagnostic,
        but it is not the canonical finite-lifetime structural credit.
        """
        z = self.base_state if state is None else state
        if z.shape != (self.n_state,):
            raise ValueError("state has wrong shape")
        jac = self.jacobians(z)
        # A is allowed to have exact conservation/rigid-motion zero modes.
        # Use the Moore-Penrose minimum-norm solution of the *unregularized*
        # consistent Poisson equation.  No epsilon shift or tuned rcond enters.
        adjoint = -torch.linalg.pinv(jac.A.T) @ jac.C.T
        poisson_residual = jac.A.T @ adjoint + jac.C.T
        gain = jac.D + adjoint.T @ jac.B
        eigenvalues = torch.linalg.eigvals(jac.A)
        singular_values = torch.linalg.svdvals(jac.A)
        rank = torch.linalg.matrix_rank(jac.A)
        rank_square = torch.linalg.matrix_rank(jac.A @ jac.A)
        return {
            "gain_per_hold_time": gain,
            "adjoint": adjoint,
            "poisson_residual": poisson_residual,
            "eigenvalues": eigenvalues,
            "singular_values": singular_values,
            "rank": rank,
            "rank_square": rank_square,
        }

    def closed_cycle_pulse_identity(
        self, window: float, state: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Exact matrix-exponential decomposition of one closed probe pulse.

        This is an identity check, not a time-domain morphology simulation.
        It decomposes the total first-order causal result into:

        1. held-probe output integral over ``[0, window]``;
        2. the full post-retraction observable tail;
        3. the Poisson closed-cycle prediction ``window * G_cycle_per_time``.
        """
        if window <= 0.0:
            raise ValueError("window must be positive")
        z = self.base_state if state is None else state
        jac = self.jacobians(z)
        closed = self.closed_cycle_marginal(z)
        open_integral = self.frozen_response(window, z)
        pre_retract = self.frozen_state_sensitivity(window, z)
        post_retract = pre_retract - jac.Q
        tail_integral = closed["adjoint"].T @ post_retract
        total = open_integral + tail_integral
        predicted = float(window) * closed["gain_per_hold_time"]
        return {
            "open_integral": open_integral,
            "pre_retract_state": pre_retract,
            "post_retract_state": post_retract,
            "tail_integral": tail_integral,
            "total_integral": total,
            "predicted_integral": predicted,
            "identity_residual": total - predicted,
        }

    def local_marginal_tensors(self, response: Tensor) -> Tensor:
        """Extract output-i / probe-i blocks and map them back to Sym(d)."""
        if response.shape != (self.n_material, self.n_probe):
            raise ValueError("response has wrong shape")
        tensors: list[Tensor] = []
        for i in range(self.n_material):
            start = i * self.n_sym
            coeff = response[i, start : start + self.n_sym]
            tensors.append(torch.einsum("k,kab->ab", coeff, self.basis))
        return torch.stack(tensors)

