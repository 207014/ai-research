"""Fixed-degree-of-freedom spatial material substrate for A124.

There is deliberately no Cell object and no split/grow event API here.
The world contains a fixed number of identical material units.  Bodies are
read-only connected components of the finite-range cohesive interaction
graph; dynamics use only local pair forces and never component identities.

The module exposes continuous-time overdamped mechanical rates.  It does not
provide a generic time stepper because an arbitrary explicit integrator can
violate the exact continuous-time energy ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from brain3.local_structure import LocalStructureConfig, LocalStructureField
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig
from brain3.spatial_resource import SpatialResourceField


Tensor = torch.Tensor


@dataclass(frozen=True)
class MaterialWorldConfig:
    """Universal material constants; no cell-specific parameters."""

    mass_per_unit: float = 1.0
    drag: float = 1.0

    def __post_init__(self) -> None:
        if self.mass_per_unit <= 0.0:
            raise ValueError("mass_per_unit must be positive")
        if self.drag <= 0.0:
            raise ValueError("drag must be positive")


class MaterialWorld:
    """Fixed-N local material mechanics and read-only topology diagnostics."""

    def __init__(
        self,
        positions: Tensor,
        resources: Tensor | None = None,
        *,
        cohesive: CohesiveBond | None = None,
        cfg: MaterialWorldConfig | None = None,
        structure_cfg: LocalStructureConfig | None = None,
        structure: Tensor | None = None,
    ) -> None:
        if positions.ndim != 2:
            raise ValueError("positions must have shape [n_material, spatial_dim]")
        if positions.shape[0] < 1:
            raise ValueError("at least one material unit is required")
        if not torch.is_floating_point(positions):
            raise TypeError("positions must be floating point")

        self.positions = positions
        self.cfg = cfg or MaterialWorldConfig()
        self.cohesive = cohesive or CohesiveBond(CohesiveBondConfig())

        if resources is None:
            self.resources = torch.zeros(
                positions.shape[0], dtype=positions.dtype, device=positions.device
            )
        else:
            if resources.shape != (positions.shape[0],):
                raise ValueError("resources must have shape [n_material]")
            if bool(torch.any(resources < 0.0)):
                raise ValueError("resources must be non-negative")
            self.resources = resources.to(dtype=positions.dtype, device=positions.device)

        self.structure = LocalStructureField(
            positions.shape[0],
            positions.shape[1],
            dtype=positions.dtype,
            device=positions.device,
            cfg=structure_cfg,
            persistent=structure,
        )

        self._validate_no_coincident_units()

    @property
    def n_material(self) -> int:
        return int(self.positions.shape[0])

    @property
    def spatial_dim(self) -> int:
        return int(self.positions.shape[1])

    @property
    def total_material_mass(self) -> float:
        return self.cfg.mass_per_unit * self.n_material

    def _upper_pairs(self) -> tuple[Tensor, Tensor]:
        return torch.triu_indices(
            self.n_material,
            self.n_material,
            offset=1,
            device=self.positions.device,
        )

    def pair_geometry(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (i,j, displacement x_j-x_i, distance) for unique pairs."""
        i, j = self._upper_pairs()
        disp = self.positions[j] - self.positions[i]
        distance = torch.linalg.vector_norm(disp, dim=-1)
        return i, j, disp, distance

    def _validate_no_coincident_units(self) -> None:
        if self.n_material < 2:
            return
        _, _, _, distance = self.pair_geometry()
        if bool(torch.any(distance == 0.0)):
            raise ValueError(
                "coincident material units make a radial pair-force direction undefined"
            )

    def cohesive_energy(self) -> Tensor:
        """Total implicit pair potential; separated pairs contribute zero."""
        if self.n_material < 2:
            return torch.zeros((), dtype=self.positions.dtype, device=self.positions.device)
        _, _, _, distance = self.pair_geometry()
        return self.cohesive.energy(distance).sum()

    def cohesive_forces(self) -> Tensor:
        """Return total force on each material unit from pair potentials.

        For one pair, dU/dr > 0 on the tensile branch, so unit i is pulled
        toward j.  Pair contributions are accumulated exactly antisymmetrically.
        """
        forces = torch.zeros_like(self.positions)
        if self.n_material < 2:
            return forces

        i, j, disp, distance = self.pair_geometry()
        direction = disp / distance.unsqueeze(-1)
        d_u_dr = self.cohesive.energy_gradient(distance)
        pair_force_on_i = d_u_dr.unsqueeze(-1) * direction
        forces.index_add_(0, i, pair_force_on_i)
        forces.index_add_(0, j, -pair_force_on_i)
        return forces

    def active_pair_terms(self) -> dict[str, Tensor]:
        forces = torch.zeros_like(self.positions)
        if self.n_material < 2:
            empty = torch.empty(0, dtype=self.positions.dtype, device=self.positions.device)
            return {
                "force": forces,
                "pair_i": torch.empty(0, dtype=torch.long, device=self.positions.device),
                "pair_j": torch.empty(0, dtype=torch.long, device=self.positions.device),
                "direction": torch.empty(
                    (0, self.spatial_dim), dtype=self.positions.dtype, device=self.positions.device
                ),
                "distance": empty,
                "endpoint_i_amplitude": empty,
                "endpoint_j_amplitude": empty,
            }

        i, j, disp, distance = self.pair_geometry()
        direction = disp / distance.unsqueeze(-1)
        f_i, f_j = self.structure.endpoint_force_amplitudes(
            i,
            j,
            direction,
            distance,
            self.resources,
            self.cohesive.cutoff,
        )
        pair_force_on_i = (f_i + f_j).unsqueeze(-1) * direction
        forces.index_add_(0, i, pair_force_on_i)
        forces.index_add_(0, j, -pair_force_on_i)
        return {
            "force": forces,
            "pair_i": i,
            "pair_j": j,
            "direction": direction,
            "distance": distance,
            "endpoint_i_amplitude": f_i,
            "endpoint_j_amplitude": f_j,
        }

    def mechanical_rates(self) -> dict[str, Tensor]:
        """Overdamped cohesive+active mechanics and exact instantaneous ledger."""
        cohesive_force = self.cohesive_forces()
        active = self.active_pair_terms()
        active_force = active["force"]
        total_force = cohesive_force + active_force
        velocity = total_force / self.cfg.drag
        drag_dissipation = self.cfg.drag * velocity.square().sum()

        i = active["pair_i"]
        j = active["pair_j"]
        if i.numel() == 0:
            resource_work_rate = torch.zeros_like(self.resources)
        else:
            direction = active["direction"]
            r_dot = torch.einsum("pi,pi->p", direction, velocity[j] - velocity[i])
            resource_work_rate = torch.zeros_like(self.resources)
            resource_work_rate.index_add_(
                0, i, active["endpoint_i_amplitude"] * r_dot
            )
            resource_work_rate.index_add_(
                0, j, active["endpoint_j_amplitude"] * r_dot
            )

        maintenance = self.structure.maintenance(self.resources)
        resource_maintenance_rate = -maintenance
        maintenance_dissipation = maintenance.sum()
        cohesive_energy_rate = -(cohesive_force * velocity).sum()
        active_power = (active_force * velocity).sum()
        total_resource_rate = resource_work_rate + resource_maintenance_rate
        total_dissipation = drag_dissipation + maintenance_dissipation
        ledger_residual = cohesive_energy_rate + total_resource_rate.sum() + total_dissipation

        return {
            "force": total_force,
            "cohesive_force": cohesive_force,
            "active_force": active_force,
            "velocity": velocity,
            "active_power": active_power,
            "resource_work_rate": resource_work_rate,
            "resource_maintenance_rate": resource_maintenance_rate,
            "resource_rate": total_resource_rate,
            "maintenance_dissipation": maintenance_dissipation,
            "drag_dissipation": drag_dissipation,
            "dissipation_power": total_dissipation,
            "cohesive_energy_rate": cohesive_energy_rate,
            "mechanical_power_residual": ledger_residual,
        }

    def local_rigid_spin(self, velocity: Tensor) -> Tensor:
        """Fit each material unit's local rigid angular velocity in 2-D.

        The weight is exactly the already-existing finite-range structural
        contact kernel.  There is no added length scale, threshold, body id or
        morphology rule.  A completely isolated unit has no observable local
        orientation interaction and therefore has zero spin.
        """
        v = torch.as_tensor(
            velocity, dtype=self.positions.dtype, device=self.positions.device
        )
        if v.shape != self.positions.shape:
            raise ValueError("velocity must have shape [n_material, spatial_dim]")
        if self.spatial_dim != 2:
            raise NotImplementedError(
                "local rigid-spin transport is currently implemented for the canonical 2-D substrate"
            )

        spin = torch.zeros(
            (self.n_material, 2, 2),
            dtype=self.positions.dtype,
            device=self.positions.device,
        )
        if self.n_material < 2:
            return spin

        i, j, disp, distance = self.pair_geometry()
        weight = self.structure.contact_kernel(distance, self.cohesive.cutoff)
        dv = v[j] - v[i]
        d_perp = torch.stack((-disp[:, 1], disp[:, 0]), dim=-1)
        pair_num = weight * torch.einsum("pi,pi->p", d_perp, dv)
        pair_den = weight * distance.square()

        numerator = torch.zeros(
            self.n_material, dtype=self.positions.dtype, device=self.positions.device
        )
        denominator = torch.zeros_like(numerator)
        numerator.index_add_(0, i, pair_num)
        numerator.index_add_(0, j, pair_num)
        denominator.index_add_(0, i, pair_den)
        denominator.index_add_(0, j, pair_den)

        observable = denominator > 0.0
        safe_denominator = torch.where(
            observable, denominator, torch.ones_like(denominator)
        )
        omega = torch.where(
            observable, numerator / safe_denominator, torch.zeros_like(numerator)
        )
        spin[:, 0, 1] = -omega
        spin[:, 1, 0] = omega
        return spin

    def local_structure_rates(self) -> dict[str, Tensor]:
        """Return local structure/credit/probe rates with objective transport."""
        mechanics = self.mechanical_rates()
        spin = self.local_rigid_spin(mechanics["velocity"])
        return {
            "spin": spin,
            **self.structure.structure_rates(self.resources, spin=spin),
        }

    def begin_structure_probe(
        self, index: int, generator: torch.Generator | None = None
    ) -> Tensor:
        de = self.structure.begin_probe(index, self.resources, generator=generator)
        self.resources = self.resources + de
        if bool(torch.any(self.resources < 0.0)):
            raise RuntimeError("probe transaction violated resource positivity")
        return de

    def finish_structure_probe(self, index: int) -> dict[str, Tensor]:
        result = self.structure.finish_probe(index)
        self.resources = self.resources + result["resource_refund"]
        return result

    def spatial_resource_rates(self, field: SpatialResourceField) -> dict[str, Tensor]:
        """Local transport rates; no component/cell identity enters the exchange."""
        if field.spatial_dim != self.spatial_dim:
            raise ValueError("resource field spatial dimension mismatch")
        return field.rates(
            self.positions,
            self.resources,
            material_cutoff=self.cohesive.cutoff,
        )

    def operating_metabolic_surplus(
        self,
        field: SpatialResourceField,
    ) -> dict[str, Tensor]:
        """Actual local operating-resource rate for future structural credit.

        Internal material diffusion is included locally because transport can
        be a real structural function; its antisymmetric global sum is exactly
        zero, so it can never masquerade as resource creation. Reversible S/P
        inventory principal is not part of this operating rate.
        """
        transport = self.spatial_resource_rates(field)
        mechanics = self.mechanical_rates()
        surplus = (
            transport["material_environment_rate"]
            + transport["material_internal_rate"]
            + mechanics["resource_work_rate"]
            + mechanics["resource_maintenance_rate"]
        )
        return {
            "surplus": surplus,
            "environment_exchange": transport["material_environment_rate"],
            "active_work": mechanics["resource_work_rate"],
            "structure_maintenance": mechanics["resource_maintenance_rate"],
            "internal_redistribution": transport["material_internal_rate"],
        }

    def interaction_edges(self) -> list[tuple[int, int]]:
        """Read-only graph support for diagnostics; never used by dynamics."""
        if self.n_material < 2:
            return []
        i, j, _, distance = self.pair_geometry()
        mask = distance < self.cohesive.cutoff
        return [
            (int(a), int(b))
            for a, b in zip(i[mask].tolist(), j[mask].tolist(), strict=True)
        ]

    def connected_components(self) -> tuple[tuple[int, ...], ...]:
        """Read-only connected components of the finite-support interaction graph."""
        parent = list(range(self.n_material))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i, j in self.interaction_edges():
            union(i, j)

        groups: dict[int, list[int]] = {}
        for idx in range(self.n_material):
            root = find(idx)
            groups.setdefault(root, []).append(idx)
        return tuple(tuple(group) for group in groups.values())

    def component_masses(
        self, components: Iterable[Iterable[int]] | None = None
    ) -> tuple[float, ...]:
        comps = self.connected_components() if components is None else tuple(
            tuple(c) for c in components
        )
        return tuple(self.cfg.mass_per_unit * len(c) for c in comps)

    def component_resources(
        self, components: Iterable[Iterable[int]] | None = None
    ) -> tuple[float, ...]:
        comps = self.connected_components() if components is None else tuple(
            tuple(c) for c in components
        )
        out: list[float] = []
        for comp in comps:
            if len(comp) == 0:
                out.append(0.0)
            else:
                idx = torch.as_tensor(comp, dtype=torch.long, device=self.resources.device)
                out.append(float(self.resources[idx].sum().item()))
        return tuple(out)

