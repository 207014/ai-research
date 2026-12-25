"""Minimal low-level CNO v1 ancestor program.

This is an initial condition, not a behavior API.  Every word uses the same mutation-local
microcode available to evolution; there are no privileged task or role opcodes.
"""
from __future__ import annotations

import numpy as np

from .cno_codec import (
    DST_CHILD_MASS_FRACTION,
    DST_CONVERSION,
    DST_MOVE_X,
    DST_MOVE_Y,
    DST_REPAIR_ORDER,
    DST_REPRODUCE,
    DST_REPRO_OFFSET_X,
    DST_REPRO_OFFSET_Y,
    DST_TRANSPORT,
    PRED_ALWAYS,
    PRED_POSITIVE,
    SRC_CONST_ONE,
    SRC_FREE_MATERIAL_GX,
    SRC_FREE_MATERIAL_GY,
    SRC_LOCAL_FREE_MATERIAL,
    SRC_OWN_MASS,
    encode_instruction,
)


def ancestor_program() -> list[tuple[int, int]]:
    # Reflexive initial condition only.  History-dependent computation is deliberately not
    # preinstalled; memory/predication can arise through the same ordinary mutations.
    return [
        # Uptake locally available high-potential S0.
        encode_instruction(SRC_LOCAL_FREE_MATERIAL, DST_TRANSPORT, selector=0, gain=1.0),
        # Convert owned S0 downhill to S1 to obtain work.
        encode_instruction(SRC_CONST_ONE, DST_CONVERSION, selector=0, gain=1.0),
        # Local gradient coupling to paid overdamped displacement.
        encode_instruction(SRC_FREE_MATERIAL_GX, DST_MOVE_X, selector=0, gain=1.0),
        encode_instruction(SRC_FREE_MATERIAL_GY, DST_MOVE_Y, selector=0, gain=1.0),
        # Spend work to maintain low-entropy organization.
        encode_instruction(SRC_CONST_ONE, DST_REPAIR_ORDER, gain=1.0),
        # Freeze a modest child fraction when a reproduction copy starts.
        encode_instruction(SRC_CONST_ONE, DST_CHILD_MASS_FRACTION, gain=-1.0),
        # Local split offset; no direction has semantic privilege beyond this initial condition.
        encode_instruction(SRC_CONST_ONE, DST_REPRO_OFFSET_X, gain=0.5),
        encode_instruction(SRC_CONST_ONE, DST_REPRO_OFFSET_Y, gain=0.25),
        # Reproduction is gated only by a low-level mass comparison encoded as source+bias>0.
        encode_instruction(
            SRC_OWN_MASS, DST_REPRODUCE, gain=1.0, bias=-0.75, predicate=PRED_POSITIVE
        ),
        # A second local uptake word makes material acquisition not rarer merely because pc is
        # spread across the physical-time program cycle.
        encode_instruction(SRC_LOCAL_FREE_MATERIAL, DST_TRANSPORT, selector=0, gain=1.0, predicate=PRED_ALWAYS),
    ]


def seed_ancestor_program(units) -> None:
    words = ancestor_program()
    if len(words) > units.L:
        raise ValueError("engineering genome allocation too small for CNO ancestor")
    body_micro = units.cfg.mass_to_micro(units.cfg.init_body_mass)
    initial_order_micro = min(
        body_micro,
        int(np.floor(body_micro * float(units.cfg.initial_order_fraction) + 1e-9)),
    )
    if len(words) > units.cfg.hereditary_capacity_slots(initial_order_micro):
        raise ValueError("initial CNO organization has insufficient hereditary substrate for ancestor")
    lo = units.genome_lo.to_numpy()
    hi = units.genome_hi.to_numpy()
    length = units.genome_len.to_numpy()
    for p in range(int(units.cfg.n_init)):
        length[p] = len(words)
        lo[p, :] = 0
        hi[p, :] = 0
        for g, (a, b) in enumerate(words):
            lo[p, g] = np.uint32(a)
            hi[p, g] = np.uint32(b)
    units.genome_lo.from_numpy(lo)
    units.genome_hi.from_numpy(hi)
    units.genome_len.from_numpy(length)
