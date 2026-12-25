"""CNO v1 64-bit microcode codec.

The instruction set is intentionally low-level and mutation-local.  There are no task,
role, reward, species, planning, or cooperation opcodes.
"""
from __future__ import annotations

from dataclasses import dataclass

# Sources.
SRC_CONST_ONE = 0
SRC_OWN_WORK = 1
SRC_OWN_MASS = 2
SRC_OWN_ORDER_FRACTION = 3
SRC_VELOCITY_X = 4
SRC_VELOCITY_Y = 5
SRC_LOCAL_FREE_MATERIAL = 6
SRC_FREE_MATERIAL_GX = 7
SRC_FREE_MATERIAL_GY = 8
SRC_SIGNAL_LOCAL = 9
SRC_SIGNAL_GX = 10
SRC_SIGNAL_GY = 11
SRC_LOCAL_HEAT = 12
SRC_WORK_REGISTER_REL = 13
SRC_LONG_MEMORY_REL = 14
SRC_JUNCTION_SIGNAL = 15
SRC_JUNCTION_STRENGTH_SUM = 16
CONNECTED_SOURCE_COUNT = 17

# Destinations.
DST_WORK_REGISTER_REL = 0
DST_LONG_MEMORY_REL = 1
DST_MOVE_X = 2
DST_MOVE_Y = 3
DST_TRANSPORT = 4
DST_CONVERSION = 5
DST_SIGNAL = 6
DST_REPAIR_ORDER = 7
DST_REPRODUCE = 8
DST_REPRO_OFFSET_X = 9
DST_REPRO_OFFSET_Y = 10
DST_CHILD_MASS_FRACTION = 11
DST_JUNCTION_SIGNAL = 12
DST_JUNCTION_AFFINITY = 13
CONNECTED_DEST_COUNT = 14

# Predicate modes encoded in high byte low 2 bits.
PRED_ALWAYS = 0
PRED_POSITIVE = 1
PRED_NEGATIVE = 2
PRED_ABS_GT_ONE = 3
PREDICATE_COUNT = 4

SENSOR_SOURCES = {
    SRC_OWN_WORK, SRC_OWN_MASS, SRC_OWN_ORDER_FRACTION, SRC_VELOCITY_X, SRC_VELOCITY_Y,
    SRC_LOCAL_FREE_MATERIAL, SRC_FREE_MATERIAL_GX, SRC_FREE_MATERIAL_GY,
    SRC_SIGNAL_LOCAL, SRC_SIGNAL_GX, SRC_SIGNAL_GY, SRC_LOCAL_HEAT,
    SRC_JUNCTION_SIGNAL, SRC_JUNCTION_STRENGTH_SUM,
}


def _encode_signed(value: float, scale: float, bits: int) -> int:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    q = max(lo, min(hi, int(round(float(value) * scale))))
    return q & ((1 << bits) - 1)


def _decode_signed(raw: int, bits: int) -> int:
    mask = (1 << bits) - 1
    value = int(raw) & mask
    sign = 1 << (bits - 1)
    return value - (1 << bits) if value & sign else value


def _encode_i8(value: int) -> int:
    v = int(value)
    if not (-128 <= v <= 127):
        raise ValueError("relative address must be in [-128,127]")
    return v & 0xFF


def _decode_i8(raw: int) -> int:
    v = int(raw) & 0xFF
    return v - 256 if v >= 128 else v


@dataclass(frozen=True)
class CNOInstruction:
    src: int
    dst: int
    gain: float
    bias: float
    src_addr: int
    dst_addr: int
    selector: int
    predicate: int


def encode_instruction(
    src: int,
    dst: int,
    *,
    gain: float = 1.0,
    bias: float = 0.0,
    src_addr: int = 0,
    dst_addr: int = 0,
    selector: int = 0,
    predicate: int = PRED_ALWAYS,
) -> tuple[int, int]:
    if not (0 <= int(src) < 64 and 0 <= int(dst) < 64):
        raise ValueError("src/dst must be in [0,63]")
    if not (0 <= int(selector) < 256):
        raise ValueError("selector must be in [0,255]")
    if not (0 <= int(predicate) < PREDICATE_COUNT):
        raise ValueError("invalid predicate")
    g = _encode_signed(gain, 32.0, 10)
    b = _encode_signed(bias, 64.0, 10)
    lo = (int(src) & 0x3F) | ((int(dst) & 0x3F) << 6) | (g << 12) | (b << 22)
    hi = (
        _encode_i8(src_addr)
        | (_encode_i8(dst_addr) << 8)
        | ((int(selector) & 0xFF) << 16)
        | ((int(predicate) & 0x03) << 24)
    )
    return lo & 0xFFFFFFFF, hi & 0xFFFFFFFF


def decode_instruction(lo: int, hi: int) -> CNOInstruction:
    lo = int(lo) & 0xFFFFFFFF
    hi = int(hi) & 0xFFFFFFFF
    return CNOInstruction(
        src=lo & 0x3F,
        dst=(lo >> 6) & 0x3F,
        gain=_decode_signed(lo >> 12, 10) / 32.0,
        bias=_decode_signed(lo >> 22, 10) / 64.0,
        src_addr=_decode_i8(hi),
        dst_addr=_decode_i8(hi >> 8),
        selector=(hi >> 16) & 0xFF,
        predicate=(hi >> 24) & 0x03,
    )


def is_connected_source(src: int) -> bool:
    return 0 <= int(src) < CONNECTED_SOURCE_COUNT


def is_connected_destination(dst: int) -> bool:
    return 0 <= int(dst) < CONNECTED_DEST_COUNT


def instruction_energy_surcharge(instr: CNOInstruction, *, sensor: float, reg_read: float,
                                 reg_write: float, long_read: float, long_write: float) -> float:
    e = 0.0
    if instr.src in SENSOR_SOURCES:
        e += float(sensor)
    elif instr.src == SRC_WORK_REGISTER_REL:
        e += float(reg_read)
    elif instr.src == SRC_LONG_MEMORY_REL:
        e += float(long_read)
    if instr.dst == DST_WORK_REGISTER_REL:
        e += float(reg_write)
    elif instr.dst == DST_LONG_MEMORY_REL:
        e += float(long_write)
    return e
