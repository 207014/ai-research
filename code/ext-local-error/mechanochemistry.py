"""Local mechanochemical material primitives for A124.

This module deliberately contains no cell object, no neck detector, and no
``split()`` operation. It implements only two universal local materials:

* ``CohesiveBond`` -- a finite-energy, finite-range ordinary material bond.
* ``ActiveBond`` -- a resource-driven contractile bond whose force follows
  from a local free energy and whose resource/mechanical ledger closes
  exactly in continuous time. It is retained as the A124 single-bond
  mechanochemical existence proof; spatial canonical structure is material-
  local (``LocalStructureField``), not a persistent ``ActiveBond`` graph.

The formulas are the canonical A124 definitions in ``THEORY.md``. The
module exposes continuous-time rates and algebraic identities only; it does
not provide an explicit-Euler ``step`` because a generic time integrator can
violate resource positivity even when the underlying ODE cannot.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


Tensor = torch.Tensor


def _as_tensor(value: Tensor | float, *, like: Tensor | None = None) -> Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if like is not None:
        return torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return torch.as_tensor(value, dtype=torch.float64)


@dataclass(frozen=True)
class CohesiveBondConfig:
    """Material constants for one ordinary finite-range cohesive bond."""

    r0: float = 1.0
    delta: float = 0.25
    bond_energy: float = 1.0
    drag: float = 1.0

    def __post_init__(self) -> None:
        if self.r0 <= 0.0:
            raise ValueError("r0 must be positive")
        if self.delta <= 0.0:
            raise ValueError("delta must be positive")
        if self.bond_energy <= 0.0:
            raise ValueError("bond_energy must be positive")
        if self.drag <= 0.0:
            raise ValueError("drag must be positive")


class CohesiveBond:
    """Finite-range local bond with no discrete broken-state switch.

    The pair potential uses the physically useful zero at separated state:
    the minimum is ``-bond_energy`` at ``r0`` and rises smoothly to zero at
    ``r0 + delta``. Beyond that physical interaction range both potential
    and force are identically zero. This lets connectivity emerge directly
    from particle positions without creating/deleting bond objects.
    """

    def __init__(self, cfg: CohesiveBondConfig | None = None) -> None:
        self.cfg = cfg or CohesiveBondConfig()

    @property
    def cutoff(self) -> float:
        return self.cfg.r0 + self.cfg.delta

    @property
    def compression_stiffness(self) -> float:
        # Matches the tensile smoothstep second derivative at r=r0.
        return 6.0 * self.cfg.bond_energy / (self.cfg.delta**2)

    @property
    def critical_tensile_force(self) -> float:
        # max_x 6 E/delta x(1-x), x in [0,1], attained at x=1/2.
        return 1.5 * self.cfg.bond_energy / self.cfg.delta

    def energy(self, r: Tensor | float) -> Tensor:
        r_t = _as_tensor(r)
        r0 = self.cfg.r0
        delta = self.cfg.delta
        e_b = self.cfg.bond_energy
        x = (r_t - r0) / delta
        compression = -e_b + 0.5 * self.compression_stiffness * (r_t - r0).square()
        stretch = -e_b + e_b * (3.0 * x.square() - 2.0 * x.pow(3))
        plateau = torch.zeros_like(r_t)
        return torch.where(
            r_t < r0,
            compression,
            torch.where(r_t < self.cutoff, stretch, plateau),
        )

    def energy_gradient(self, r: Tensor | float) -> Tensor:
        """Return dU/dr; positive values resist tensile separation."""
        r_t = _as_tensor(r)
        r0 = self.cfg.r0
        delta = self.cfg.delta
        e_b = self.cfg.bond_energy
        x = (r_t - r0) / delta
        compression = self.compression_stiffness * (r_t - r0)
        stretch = (6.0 * e_b / delta) * x * (1.0 - x)
        zero = torch.zeros_like(r_t)
        return torch.where(
            r_t < r0,
            compression,
            torch.where(r_t < self.cutoff, stretch, zero),
        )

    def rates(self, r: Tensor | float, tensile_load: Tensor | float) -> dict[str, Tensor]:
        """Continuous overdamped separation law and exact local power terms."""
        r_t = _as_tensor(r)
        load = _as_tensor(tensile_load, like=r_t)
        grad = self.energy_gradient(r_t)
        r_dot = (load - grad) / self.cfg.drag
        storage_power = grad * r_dot
        dissipation_power = self.cfg.drag * r_dot.square()
        input_power = load * r_dot
        residual = input_power - storage_power - dissipation_power
        return {
            "r_dot": r_dot,
            "energy_gradient": grad,
            "input_power": input_power,
            "storage_power": storage_power,
            "dissipation_power": dissipation_power,
            "power_residual": residual,
        }

    def critical_active_stress(self, bond_number_density: float) -> float:
        """Return tau_c from THEORY.md §18.2 for the smoothstep bond."""
        if bond_number_density <= 0.0:
            raise ValueError("bond_number_density must be positive")
        delta_ratio = self.cfg.delta / self.cfg.r0
        root = math.sqrt(delta_ratio**2 + delta_ratio + 1.0)
        x_star = (delta_ratio - 1.0 + root) / (3.0 * delta_ratio)
        return (
            12.0
            * bond_number_density
            * self.cfg.bond_energy
            * (self.cfg.r0 / self.cfg.delta)
            * (1.0 + delta_ratio * x_star)
            * x_star
            * (1.0 - x_star)
        )


@dataclass(frozen=True)
class ActiveBondConfig:
    """Material constants for one resource-driven active structural bond."""

    r0: float = 1.0
    stiffness: float = 1.0
    active_length: float = 0.2
    q_quadratic: float = 0.2
    q_quartic: float = 0.5
    chemical_affinity: float = 1.0
    mechanical_mobility: float = 1.0
    activation_mobility: float = 1.0

    def __post_init__(self) -> None:
        if self.r0 <= 0.0:
            raise ValueError("r0 must be positive")
        if self.stiffness <= 0.0:
            raise ValueError("stiffness must be positive")
        if self.active_length <= 0.0:
            raise ValueError("active_length must be positive")
        if self.q_quadratic < 0.0:
            raise ValueError("q_quadratic must be non-negative")
        if self.q_quartic <= 0.0:
            raise ValueError("q_quartic must be positive")
        if self.chemical_affinity <= 0.0:
            raise ValueError("chemical_affinity must be positive")
        if self.mechanical_mobility <= 0.0:
            raise ValueError("mechanical_mobility must be positive")
        if self.activation_mobility <= 0.0:
            raise ValueError("activation_mobility must be positive")


class ActiveBond:
    """Universal local mechanochemical actuator.

    ``q`` is a signed internal mechanochemical coordinate. Positive ``q``
    shortens the preferred bond length; negative ``q`` represents the
    reverse/extensile direction. No hard q bound is used: the quartic free
    energy makes the internal state finite by ordinary material physics.
    """

    def __init__(self, cfg: ActiveBondConfig | None = None) -> None:
        self.cfg = cfg or ActiveBondConfig()

    @property
    def q_linear_coefficient_at_r0(self) -> float:
        return self.cfg.q_quadratic + self.cfg.stiffness * self.cfg.active_length**2

    def free_energy(self, r: Tensor | float, q: Tensor | float) -> Tensor:
        r_t = _as_tensor(r)
        q_t = _as_tensor(q, like=r_t)
        strain = r_t - self.cfg.r0 + self.cfg.active_length * q_t
        return (
            0.5 * self.cfg.stiffness * strain.square()
            + 0.5 * self.cfg.q_quadratic * q_t.square()
            + 0.25 * self.cfg.q_quartic * q_t.pow(4)
        )

    def energy_gradients(self, r: Tensor | float, q: Tensor | float) -> tuple[Tensor, Tensor]:
        r_t = _as_tensor(r)
        q_t = _as_tensor(q, like=r_t)
        strain = r_t - self.cfg.r0 + self.cfg.active_length * q_t
        dpsi_dr = self.cfg.stiffness * strain
        dpsi_dq = (
            self.cfg.stiffness * self.cfg.active_length * strain
            + self.cfg.q_quadratic * q_t
            + self.cfg.q_quartic * q_t.pow(3)
        )
        return dpsi_dr, dpsi_dq

    def rates(
        self,
        r: Tensor | float,
        q: Tensor | float,
        resource: Tensor | float,
        external_force: Tensor | float = 0.0,
    ) -> dict[str, Tensor]:
        """Return continuous-time local rates and the exact energy residual."""
        r_t = _as_tensor(r)
        q_t = _as_tensor(q, like=r_t)
        e_t = _as_tensor(resource, like=r_t)
        f_ext = _as_tensor(external_force, like=r_t)
        if bool(torch.any(e_t < 0.0)):
            raise ValueError("resource must be non-negative")

        dpsi_dr, dpsi_dq = self.energy_gradients(r_t, q_t)
        mech_drive = f_ext - dpsi_dr
        chemical_drive = self.cfg.chemical_affinity - dpsi_dq
        r_dot = self.cfg.mechanical_mobility * mech_drive
        q_dot = self.cfg.activation_mobility * e_t * chemical_drive
        e_dot = -self.cfg.chemical_affinity * q_dot

        mech_dissipation = r_dot.square() / self.cfg.mechanical_mobility
        # Same as q_dot^2/(M_q e), but remains well-defined at e=0.
        activation_dissipation = self.cfg.activation_mobility * e_t * chemical_drive.square()
        dissipation_dot = mech_dissipation + activation_dissipation
        free_energy_dot = dpsi_dr * r_dot + dpsi_dq * q_dot
        external_power = f_ext * r_dot
        residual = e_dot + free_energy_dot + dissipation_dot - external_power
        return {
            "r_dot": r_dot,
            "q_dot": q_dot,
            "e_dot": e_dot,
            "dissipation_dot": dissipation_dot,
            "free_energy_dot": free_energy_dot,
            "external_power": external_power,
            "energy_residual": residual,
            "dpsi_dr": dpsi_dr,
            "dpsi_dq": dpsi_dq,
            "chemical_drive": chemical_drive,
        }

    def q_star_at_r0(self) -> float:
        """Unique positive root of beta q^3 + A q = epsilon_a."""
        a = self.q_linear_coefficient_at_r0
        beta = self.cfg.q_quartic
        eps = self.cfg.chemical_affinity
        prefactor = 2.0 * math.sqrt(a / (3.0 * beta))
        argument = (3.0 * eps / (2.0 * a)) * math.sqrt(3.0 * beta / a)
        return prefactor * math.sinh(math.asinh(argument) / 3.0)

    def coarse_contractile_stress(self, q: float, hoop_bond_number_density: float) -> float:
        """Virial hoop stress for locally aligned active bonds at r≈r0."""
        if hoop_bond_number_density <= 0.0:
            raise ValueError("hoop_bond_number_density must be positive")
        return (
            hoop_bond_number_density
            * self.cfg.r0
            * self.cfg.stiffness
            * self.cfg.active_length
            * q
        )

    def q_required_for_stress(self, stress: float, hoop_bond_number_density: float) -> float:
        if stress < 0.0:
            raise ValueError("stress must be non-negative")
        if hoop_bond_number_density <= 0.0:
            raise ValueError("hoop_bond_number_density must be positive")
        denominator = (
            hoop_bond_number_density
            * self.cfg.r0
            * self.cfg.stiffness
            * self.cfg.active_length
        )
        return stress / denominator

    def resource_required(self, q_start: float, q_end: float) -> float:
        """Exact resource transaction for a monotone q change."""
        return self.cfg.chemical_affinity * (q_end - q_start)

