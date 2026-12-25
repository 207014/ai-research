"""Read-only mixed response inspector for THEORY.md §29.

This module never updates morphology or structure. It exposes the canonical fast
mechanics/resource equations as F(z,S,P) and h(z,S,P), using the same Sym(d)
coordinates for persistent structure S and temporary probe P.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

from brain3.linear_response import LinearResponseInspector
from brain3.material_world import MaterialWorld
from brain3.spatial_resource import SpatialResourceField

Tensor = torch.Tensor


@dataclass(frozen=True)
class MixedFirstJacobians:
    F_z: Tensor
    F_S: Tensor
    F_P: Tensor
    h_z: Tensor
    h_S: Tensor
    h_P: Tensor
    Q: Tensor


class MixedResponseInspector(LinearResponseInspector):
    """Differentiate the current fast physics with respect to z, S and P."""

    def __init__(self, world: MaterialWorld, field: SpatialResourceField) -> None:
        super().__init__(world, field)
        self.base_structure_coordinates = self.probe_coordinates(
            world.structure.S.detach()
        ).clone()

    def structure_tensor(self, coordinates: Tensor) -> Tensor:
        if coordinates.shape != (self.n_probe,):
            raise ValueError("structure coordinates have wrong shape")
        return self.probe_tensor(coordinates)

    def _objects_mixed(
        self,
        state: Tensor,
        structure_coordinates: Tensor,
        probe_coordinates: Tensor,
    ) -> tuple[MaterialWorld, SpatialResourceField]:
        x, C, e, source = self.unpack_state(state)
        world = MaterialWorld(
            x,
            e,
            cohesive=self.cohesive,
            cfg=self.world_cfg,
            structure_cfg=self.structure_cfg,
        )
        # This inspector differentiates signed tangent coordinates around a
        # physical reference state.  Do not ask the runtime PSD validator to
        # reinterpret those tangent coordinates as finite physical states.
        world.structure.S = self.structure_tensor(structure_coordinates)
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

    def objective_causal_rates(
        self,
        state: Tensor,
        structure_coordinates: Tensor,
        probe_coordinates: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Fast rate plus pure material-frame transport of frozen S/P.

        During one causal probe future, persistent structure and the temporary
        probe are frozen in *amount* but not pinned to laboratory coordinates.
        They therefore corotate with the same local rigid spin while no
        structural growth/removal is applied.  This is the read-only extended
        ODE required by THEORY.md §39.4.
        """
        world, field = self._objects_mixed(
            state, structure_coordinates, probe_coordinates
        )
        mechanics = world.mechanical_rates()
        transport = world.spatial_resource_rates(field)
        fast = self.pack_state(
            mechanics["velocity"],
            transport["environment_rate"],
            transport["material_rate"] + mechanics["resource_rate"],
            transport["source_rate"],
        )
        spin = world.local_rigid_spin(mechanics["velocity"])
        s_dot = self.probe_coordinates(
            world.structure.corotation_rate(world.structure.S, spin)
        )
        p_dot = self.probe_coordinates(
            world.structure.corotation_rate(world.structure.P, spin)
        )
        return fast, s_dot, p_dot

    def fast_rate_mixed(
        self, state: Tensor, structure_coordinates: Tensor, probe_coordinates: Tensor
    ) -> Tensor:
        world, field = self._objects_mixed(
            state, structure_coordinates, probe_coordinates
        )
        mechanics = world.mechanical_rates()
        transport = world.spatial_resource_rates(field)
        return self.pack_state(
            mechanics["velocity"],
            transport["environment_rate"],
            transport["material_rate"] + mechanics["resource_rate"],
            transport["source_rate"],
        )

    def operating_surplus_mixed(
        self, state: Tensor, structure_coordinates: Tensor, probe_coordinates: Tensor
    ) -> Tensor:
        world, field = self._objects_mixed(
            state, structure_coordinates, probe_coordinates
        )
        return world.operating_metabolic_surplus(field)["surplus"]

    def first_jacobians(
        self,
        state: Tensor | None = None,
        structure_coordinates: Tensor | None = None,
        *,
        create_graph: bool = False,
    ) -> MixedFirstJacobians:
        z = self.base_state if state is None else state
        s = (
            self.base_structure_coordinates
            if structure_coordinates is None
            else structure_coordinates
        )
        p = torch.zeros(self.n_probe, dtype=self.dtype, device=self.device)
        F_z, F_S, F_P = torch.autograd.functional.jacobian(
            lambda zz, ss, pp: self.fast_rate_mixed(zz, ss, pp),
            (z, s, p),
            create_graph=create_graph,
            strict=False,
            vectorize=False,
        )
        h_z, h_S, h_P = torch.autograd.functional.jacobian(
            lambda zz, ss, pp: self.operating_surplus_mixed(zz, ss, pp),
            (z, s, p),
            create_graph=create_graph,
            strict=False,
            vectorize=False,
        )
        return MixedFirstJacobians(
            F_z=F_z, F_S=F_S, F_P=F_P,
            h_z=h_z, h_S=h_S, h_P=h_P,
            Q=self.initial_debit_matrix(),
        )

    def instantaneous_probe_response_mixed(
        self,
        state: Tensor | None = None,
        structure_coordinates: Tensor | None = None,
        *,
        create_graph: bool = False,
    ) -> Tensor:
        """Return L(z,S)=h_P+h_z Q, the physical t=0 probe response."""
        z = self.base_state if state is None else state
        s = (
            self.base_structure_coordinates
            if structure_coordinates is None
            else structure_coordinates
        )
        p = torch.zeros(self.n_probe, dtype=self.dtype, device=self.device)
        h_z, _, h_P = torch.autograd.functional.jacobian(
            lambda zz, ss, pp: self.operating_surplus_mixed(zz, ss, pp),
            (z, s, p),
            create_graph=create_graph,
            strict=False,
            vectorize=False,
        )
        return h_P + h_z @ self.initial_debit_matrix()

    def instantaneous_response_derivatives(
        self,
        state: Tensor | None = None,
        structure_coordinates: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return (J, K0, Kphys) for the physical t=0 probe response."""
        z = self.base_state if state is None else state
        s = (
            self.base_structure_coordinates
            if structure_coordinates is None
            else structure_coordinates
        )
        J = torch.autograd.functional.jacobian(
            lambda zz: self.instantaneous_probe_response_mixed(
                zz, s, create_graph=True
            ),
            z,
            create_graph=False,
            strict=False,
            vectorize=False,
        )
        K0 = torch.autograd.functional.jacobian(
            lambda ss: self.instantaneous_probe_response_mixed(
                z, ss, create_graph=True
            ),
            s,
            create_graph=False,
            strict=False,
            vectorize=False,
        )
        Q = self.initial_debit_matrix()
        Kphys = K0 + torch.einsum("opz,zq->opq", J, Q)
        return J, K0, Kphys

    def direct_mixed_output_derivatives(
        self,
        state: Tensor | None = None,
        structure_coordinates: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return d_S(d_P h) and d_P(d_S h) for the C^2 identity check."""
        z = self.base_state if state is None else state
        s = (
            self.base_structure_coordinates
            if structure_coordinates is None
            else structure_coordinates
        )
        p0 = torch.zeros(self.n_probe, dtype=self.dtype, device=self.device)

        def dP_h(ss: Tensor) -> Tensor:
            return torch.autograd.functional.jacobian(
                lambda pp: self.operating_surplus_mixed(z, ss, pp),
                p0,
                create_graph=True,
                strict=False,
                vectorize=False,
            )

        def dS_h(pp: Tensor) -> Tensor:
            return torch.autograd.functional.jacobian(
                lambda ss: self.operating_surplus_mixed(z, ss, pp),
                s,
                create_graph=True,
                strict=False,
                vectorize=False,
            )

        dS_dP = torch.autograd.functional.jacobian(
            dP_h, s, create_graph=False, strict=False, vectorize=False
        )
        dP_dS = torch.autograd.functional.jacobian(
            dS_h, p0, create_graph=False, strict=False, vectorize=False
        )
        return dS_dP, dP_dS
