"""M5 reaction-word-v2 Python codec and channel definitions.

A logical instruction is two uint32 values. This module contains no biological semantics;
only low-level local physical sources and destinations frozen in M5_REACTION_WORD_V2.md.
"""
from __future__ import annotations

from dataclasses import dataclass


# ---------------- sources (6-bit)
SRC_CONST_ONE = 0
SRC_OWN_ENERGY = 1
SRC_LOCAL_RESOURCE = 2
SRC_LOCAL_MATTER = 3
SRC_LOCAL_DAMAGE = 4
SRC_LOCAL_SUBSTRATE = 5
SRC_RESOURCE_GX = 6
SRC_RESOURCE_GY = 7
SRC_VELOCITY_X = 8
SRC_VELOCITY_Y = 9
SRC_CONTACT_PRESSURE = 10
SRC_CONTACT_SIGNAL_SUM = 11
SRC_BONDED_SIGNAL_SUM = 12
SRC_LAST_BOND_NET_FLOW = 13
SRC_BOND_LOAD_SUM = 14
SRC_CHEMICAL_LOCAL = 15
SRC_CHEMICAL_GX = 16
SRC_CHEMICAL_GY = 17
SRC_PERSISTENT_STATE_REL = 18
SRC_SCRATCH_REL = 19

# ---------------- destinations (6-bit)
DST_SCRATCH_REL = 0
DST_PERSISTENT_STATE_REL = 1
DST_FORCE_X = 2
DST_FORCE_Y = 3
DST_UPTAKE_DRIVE = 4
DST_CHEMICAL_EMIT = 5
DST_SUBSTRATE_WRITE = 6
DST_SURFACE_SIGNAL = 7
DST_BOND_AFFINITY = 8
DST_BOND_ENERGY_POTENTIAL = 9
DST_BUILD_EFFORT = 10
DST_BUILD_OFFSET_X = 11
DST_BUILD_OFFSET_Y = 12
DST_TEMPLATE_WEIGHT = 13


SOURCE_NAMES_ZH = {
    SRC_CONST_ONE: "常数 1",
    SRC_OWN_ENERGY: "自身能量",
    SRC_LOCAL_RESOURCE: "当前位置自由能资源",
    SRC_LOCAL_MATTER: "当前位置自由构造物质",
    SRC_LOCAL_DAMAGE: "当前位置环境损伤",
    SRC_LOCAL_SUBSTRATE: "当前位置持久痕迹",
    SRC_RESOURCE_GX: "资源横向梯度",
    SRC_RESOURCE_GY: "资源纵向梯度",
    SRC_VELOCITY_X: "自身横向速度",
    SRC_VELOCITY_Y: "自身纵向速度",
    SRC_CONTACT_PRESSURE: "局部接触压力",
    SRC_CONTACT_SIGNAL_SUM: "接触表面信号总和",
    SRC_BONDED_SIGNAL_SUM: "连接信号总和",
    SRC_LAST_BOND_NET_FLOW: "上一步连接净能量流",
    SRC_BOND_LOAD_SUM: "连接受力总和",
    SRC_CHEMICAL_LOCAL: "局部化学通道",
    SRC_CHEMICAL_GX: "化学通道横向梯度",
    SRC_CHEMICAL_GY: "化学通道纵向梯度",
    SRC_PERSISTENT_STATE_REL: "内部持续状态",
    SRC_SCRATCH_REL: "单步临时状态",
}

DEST_NAMES_ZH = {
    DST_SCRATCH_REL: "单步临时状态",
    DST_PERSISTENT_STATE_REL: "内部持续状态",
    DST_FORCE_X: "横向物理力",
    DST_FORCE_Y: "纵向物理力",
    DST_UPTAKE_DRIVE: "资源摄取驱动力",
    DST_CHEMICAL_EMIT: "化学通道输出",
    DST_SUBSTRATE_WRITE: "当前位置持久痕迹写入",
    DST_SURFACE_SIGNAL: "表面/连接信号",
    DST_BOND_AFFINITY: "连接倾向",
    DST_BOND_ENERGY_POTENTIAL: "连接能量势",
    DST_BUILD_EFFORT: "局部构造投入",
    DST_BUILD_OFFSET_X: "构造横向偏移",
    DST_BUILD_OFFSET_Y: "构造纵向偏移",
    DST_TEMPLATE_WEIGHT: "局部遗传模板权重",
}


def _encode_signed(value: float, scale: float, bits: int) -> int:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    q = int(round(float(value) * scale))
    q = max(lo, min(hi, q))
    return q & ((1 << bits) - 1)


def _decode_signed(raw: int, bits: int) -> int:
    mask = (1 << bits) - 1
    value = int(raw) & mask
    sign = 1 << (bits - 1)
    return value - (1 << bits) if value & sign else value


def _encode_i8(value: int) -> int:
    v = int(value)
    if not (-128 <= v <= 127):
        raise ValueError("relative address 必须位于 [-128,127]")
    return v & 0xFF


def _decode_i8(raw: int) -> int:
    v = int(raw) & 0xFF
    return v - 256 if v >= 128 else v


@dataclass(frozen=True)
class ReactionWord:
    src: int
    dst: int
    gain: float
    bias: float
    src_addr: int
    dst_addr: int
    selector: int
    reserved: int


def encode_reaction(
    src: int,
    dst: int,
    *,
    gain: float = 1.0,
    bias: float = 0.0,
    src_addr: int = 0,
    dst_addr: int = 0,
    selector: int = 0,
    reserved: int = 0,
) -> tuple[int, int]:
    if not (0 <= int(src) < 64 and 0 <= int(dst) < 64):
        raise ValueError("src/dst 必须位于 [0,63]")
    if not (0 <= int(selector) < 256 and 0 <= int(reserved) < 256):
        raise ValueError("selector/reserved 必须位于 [0,255]")
    g = _encode_signed(gain, 32.0, 10)
    b = _encode_signed(bias, 64.0, 10)
    lo = (int(src) & 0x3F) | ((int(dst) & 0x3F) << 6) | (g << 12) | (b << 22)
    hi = (
        _encode_i8(src_addr)
        | (_encode_i8(dst_addr) << 8)
        | ((int(selector) & 0xFF) << 16)
        | ((int(reserved) & 0xFF) << 24)
    )
    return lo & 0xFFFFFFFF, hi & 0xFFFFFFFF


def decode_reaction(lo: int, hi: int) -> ReactionWord:
    lo = int(lo) & 0xFFFFFFFF
    hi = int(hi) & 0xFFFFFFFF
    return ReactionWord(
        src=lo & 0x3F,
        dst=(lo >> 6) & 0x3F,
        gain=_decode_signed(lo >> 12, 10) / 32.0,
        bias=_decode_signed(lo >> 22, 10) / 64.0,
        src_addr=_decode_i8(hi),
        dst_addr=_decode_i8(hi >> 8),
        selector=(hi >> 16) & 0xFF,
        reserved=(hi >> 24) & 0xFF,
    )


def explain_reaction_zh(lo: int, hi: int, index: int | None = None) -> str:
    w = decode_reaction(lo, hi)
    src = SOURCE_NAMES_ZH.get(w.src, f"未连接输入 {w.src}")
    dst = DEST_NAMES_ZH.get(w.dst, f"未连接输出 {w.dst}")
    addr = ""
    if w.src in (SRC_PERSISTENT_STATE_REL, SRC_SCRATCH_REL):
        addr += f"；读相对地址 {w.src_addr:+d}"
    if w.dst in (DST_PERSISTENT_STATE_REL, DST_SCRATCH_REL):
        addr += f"；写相对地址 {w.dst_addr:+d}"
    if w.src in (SRC_CHEMICAL_LOCAL, SRC_CHEMICAL_GX, SRC_CHEMICAL_GY) or w.dst == DST_CHEMICAL_EMIT:
        addr += f"；化学通道选择 {w.selector}"
    prefix = f"{index:03d}：" if index is not None else ""
    return (
        f"{prefix}读取“{src}” → 写入“{dst}”，"
        f"增益 {w.gain:+.5f}，偏置 {w.bias:+.5f}{addr}"
    )
