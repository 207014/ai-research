"""Frozen rigid HEX7 fixture for A124 morphology theory.

This module only constructs a read-only proof/acceptance fixture from the
existing local material and resource laws.  It introduces no new dynamics,
cell roles, body identifiers, morphology targets, or hand-written adjacency.
All interaction support is derived from geometry and the existing cutoffs.
"""
from __future__ import annotations

import math
import torch

from brain3.material_world import MaterialWorld, MaterialWorldConfig
from brain3.mechanochemistry import CohesiveBond, CohesiveBondConfig
from brain3.spatial_resource import SpatialResourceConfig, SpatialResourceField

Tensor = torch.Tensor


def hex7_material_positions(*, dtype: torch.dtype = torch.float64, device=None) -> Tensor:
    """Centre plus the six unit-radius vertices of a regular hexagon."""
    root3 = math.sqrt(3.0)
    data = [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.5, 0.5 * root3),
        (-0.5, 0.5 * root3),
        (-1.0, 0.0),
        (-0.5, -0.5 * root3),
        (0.5, -0.5 * root3),
    ]
    return torch.tensor(data, dtype=dtype, device=device)


def hex7_environment_positions(material_positions: Tensor) -> Tensor:
    """Midpoints of the six outer-ring material edges, derived geometrically."""
    if material_positions.shape != (7, 2):
        raise ValueError("HEX7 material_positions must have shape [7,2]")
    ring = material_positions[1:]
    return 0.5 * (ring + torch.roll(ring, shifts=-1, dims=0))


def _geometric_conductance(positions: Tensor, cutoff: float, value: float) -> Tensor:
    """Uniform conductance on every geometrically local distinct node pair."""
    delta = positions[:, None, :] - positions[None, :, :]
    distance_sq = delta.square().sum(dim=-1)
    local = distance_sq < float(cutoff) ** 2
    local.fill_diagonal_(False)
    return local.to(dtype=positions.dtype) * float(value)


def build_hex7_fixture(
    *, dtype: torch.dtype = torch.float64, device=None
) -> tuple[MaterialWorld, SpatialResourceField]:
    """Build the pre-registered THEORY §32 rigid D6-symmetric fixture."""
    positions = hex7_material_positions(dtype=dtype, device=device)
    resources = torch.ones(7, dtype=dtype, device=device)
    world = MaterialWorld(
        positions,
        resources,
        cohesive=CohesiveBond(CohesiveBondConfig()),
        cfg=MaterialWorldConfig(),
    )

    env_positions = hex7_environment_positions(positions)
    env_volumes = torch.full((6,), 0.25, dtype=dtype, device=device)
    env_resource = torch.full((6,), 0.25, dtype=dtype, device=device)
    resource_cfg = SpatialResourceConfig(
        material_volume=1.0,
        environment_diffusion_cutoff=1.25,
        environment_exchange_conductance=0.75,
        environment_exchange_cutoff=1.25,
        material_exchange_conductance=0.5,
        source_rate=0.125,
        loss_rate=0.125,
    )
    conductance = _geometric_conductance(
        env_positions,
        resource_cfg.environment_diffusion_cutoff,
        0.25,
    )
    field = SpatialResourceField(
        env_positions,
        env_volumes,
        env_resource,
        conductance,
        source_inventory=2.0,
        source_weights=torch.ones(6, dtype=dtype, device=device),
        loss_weights=torch.ones(6, dtype=dtype, device=device),
        cfg=resource_cfg,
    )
    return world, field
