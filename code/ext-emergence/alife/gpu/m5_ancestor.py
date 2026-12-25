"""Explicit t=0 M5 ancestral reaction sequence.

This is an initial condition, not an engine privilege. Descendants use the exact same codec,
copy process, costs and mutations. No legacy w/u/theta/sigma is consulted by M5 dynamics.
"""
from __future__ import annotations

import numpy as np

from .m5_reaction import (
    SRC_CONST_ONE,
    SRC_OWN_ENERGY,
    SRC_RESOURCE_GX,
    SRC_RESOURCE_GY,
    DST_UPTAKE_DRIVE,
    DST_FORCE_X,
    DST_FORCE_Y,
    DST_BUILD_EFFORT,
    DST_BUILD_OFFSET_X,
    DST_TEMPLATE_WEIGHT,
    encode_reaction,
)


def default_ancestor_genome() -> list[tuple[int, int]]:
    return [
        # Generic resource uptake drive. Physical cap remains a world law.
        encode_reaction(SRC_CONST_ONE, DST_UPTAKE_DRIVE, gain=2.0),
        # Minimal directed motion inherited from the prior viable ecology, but now explicit genome code.
        encode_reaction(SRC_RESOURCE_GX, DST_FORCE_X, gain=8.0),
        encode_reaction(SRC_RESOURCE_GY, DST_FORCE_Y, gain=8.0),
        # Construction is an explicit action from stored energy, not engine-level theta division.
        encode_reaction(SRC_OWN_ENERGY, DST_BUILD_EFFORT, gain=3.0, bias=-0.125),
        # Put construction at the edge of the local construction radius after physical clamping.
        encode_reaction(SRC_CONST_ONE, DST_BUILD_OFFSET_X, gain=2.0),
        # The builder can act as a template. Bonded templates may later compete through the same channel.
        encode_reaction(SRC_CONST_ONE, DST_TEMPLATE_WEIGHT, gain=1.0),
    ]


def seed_ancestor(units, n_init: int, genome: list[tuple[int, int]] | None = None) -> None:
    seq = default_ancestor_genome() if genome is None else list(genome)
    if len(seq) > units.L:
        raise ValueError("祖先 genome 超过工程 genome_max_instructions")
    lo = units.genome_lo.to_numpy()
    hi = units.genome_hi.to_numpy()
    lengths = units.genome_len.to_numpy()
    lo[:n_init, :] = 0
    hi[:n_init, :] = 0
    for g, (wlo, whi) in enumerate(seq):
        lo[:n_init, g] = np.uint32(wlo)
        hi[:n_init, g] = np.uint32(whi)
    lengths[:n_init] = len(seq)
    units.genome_lo.from_numpy(lo.astype(np.uint32, copy=False))
    units.genome_hi.from_numpy(hi.astype(np.uint32, copy=False))
    units.genome_len.from_numpy(lengths.astype(np.int32, copy=False))
