"""M6 reaction-word-v3 codec and frozen low-level channel table."""
from __future__ import annotations

from dataclasses import dataclass

# Sources 0..25 are connected. 26..63 decode as no-op.
SRC_CONST_ONE = 0
SRC_OWN_WORK_ENERGY = 1
SRC_OWN_BODY_MASS = 2
SRC_OWN_MATERIAL = 3
SRC_LOCAL_FREE_MATERIAL = 4
SRC_FREE_MATERIAL_GX = 5
SRC_FREE_MATERIAL_GY = 6
SRC_LOCAL_DETRITAL_ENERGY = 7
SRC_VELOCITY_X = 8
SRC_VELOCITY_Y = 9
SRC_CONTACT_PRESSURE = 10
SRC_CONTACT_SIGNAL_SUM = 11
SRC_JUNCTION_SIGNAL_SUM = 12
SRC_LAST_JUNCTION_ENERGY_FLOW = 13
SRC_LAST_MATERIAL_FLOW = 14
SRC_JUNCTION_LOAD_SUM = 15
SRC_SIGNAL_LOCAL = 16
SRC_SIGNAL_GX = 17
SRC_SIGNAL_GY = 18
SRC_LOCAL_SUBSTRATE = 19
SRC_PERSISTENT_STATE_REL = 20
SRC_SCRATCH_REL = 21
SRC_INTERFACE_STATE = 22
SRC_BODY_PRESENCE = 23
SRC_BODY_PRESENCE_GX = 24
SRC_BODY_PRESENCE_GY = 25
CONNECTED_SOURCE_COUNT = 26

# Destinations 0..21 are connected. 22..63 decode as no-op.
DST_SCRATCH_REL = 0
DST_PERSISTENT_STATE_REL = 1
# Historical codec names are retained so existing genomes/checkpoints keep the exact same
# channel ids. Semantically these are PAID PROPULSION REQUESTS, not free forces: the engine
# converts them to actual propulsion only to the extent current work energy can pay.
DST_FORCE_X = 2
DST_FORCE_Y = 3
DST_MATERIAL_TRANSPORT = 4
DST_MATERIAL_CONVERT = 5
DST_SIGNAL_EMIT = 6
DST_SUBSTRATE_WRITE = 7
DST_SURFACE_SIGNAL = 8
DST_JUNCTION_AFFINITY = 9
DST_JUNCTION_ENERGY_POTENTIAL = 10
DST_MATERIAL_POTENTIAL = 11
DST_INTERFACE_BARRIER = 12
DST_SURFACE_WORK = 13
DST_BUILD_EFFORT = 14
DST_BUILD_OFFSET_X = 15
DST_BUILD_OFFSET_Y = 16
DST_BUILD_MATTER_ALLOCATION = 17
DST_TEMPLATE_WEIGHT = 18
DST_FRAGMENT_POTENTIAL = 19
DST_FRAGMENT_PERMEABILITY = 20
DST_DETRITAL_ENERGY_UPTAKE = 21
CONNECTED_DEST_COUNT = 22

SOURCE_NAMES_ZH = {
    SRC_CONST_ONE: "常数 1",
    SRC_OWN_WORK_ENERGY: "自身可做功能量",
    SRC_OWN_BODY_MASS: "自身身体物质量",
    SRC_OWN_MATERIAL: "自身内部物质状态",
    SRC_LOCAL_FREE_MATERIAL: "当前位置自由物质状态",
    SRC_FREE_MATERIAL_GX: "自由物质横向梯度",
    SRC_FREE_MATERIAL_GY: "自由物质纵向梯度",
    SRC_LOCAL_DETRITAL_ENERGY: "当前位置结构逸散能量",
    SRC_VELOCITY_X: "自身横向速度",
    SRC_VELOCITY_Y: "自身纵向速度",
    SRC_CONTACT_PRESSURE: "局部接触压力",
    SRC_CONTACT_SIGNAL_SUM: "接触表面信号总和",
    SRC_JUNCTION_SIGNAL_SUM: "连接信号总和",
    SRC_LAST_JUNCTION_ENERGY_FLOW: "上一步连接净能量流",
    SRC_LAST_MATERIAL_FLOW: "上一步净物质流",
    SRC_JUNCTION_LOAD_SUM: "连接机械负载总和",
    SRC_SIGNAL_LOCAL: "局部扩散信号",
    SRC_SIGNAL_GX: "扩散信号横向梯度",
    SRC_SIGNAL_GY: "扩散信号纵向梯度",
    SRC_LOCAL_SUBSTRATE: "当前位置持久痕迹",
    SRC_PERSISTENT_STATE_REL: "内部持续状态",
    SRC_SCRATCH_REL: "单步临时状态",
    SRC_INTERFACE_STATE: "自身界面屏障/通透状态",
    SRC_BODY_PRESENCE: "附近身体物质密度",
    SRC_BODY_PRESENCE_GX: "身体物质横向梯度",
    SRC_BODY_PRESENCE_GY: "身体物质纵向梯度",
}

DEST_NAMES_ZH = {
    DST_SCRATCH_REL: "单步临时状态",
    DST_PERSISTENT_STATE_REL: "内部持续状态",
    DST_FORCE_X: "横向主动推进请求",
    DST_FORCE_Y: "纵向主动推进请求",
    DST_MATERIAL_TRANSPORT: "环境↔身体物质运输请求",
    DST_MATERIAL_CONVERT: "内部相邻能态转换请求",
    DST_SIGNAL_EMIT: "扩散信号输出",
    DST_SUBSTRATE_WRITE: "当前位置持久痕迹写入",
    DST_SURFACE_SIGNAL: "表面/连接信号",
    DST_JUNCTION_AFFINITY: "局部连接倾向",
    DST_JUNCTION_ENERGY_POTENTIAL: "连接能量势",
    DST_MATERIAL_POTENTIAL: "界面物质势",
    DST_INTERFACE_BARRIER: "自身界面屏障投入",
    DST_SURFACE_WORK: "主动表面功",
    DST_BUILD_EFFORT: "局部构造投入",
    DST_BUILD_OFFSET_X: "构造横向偏移",
    DST_BUILD_OFFSET_Y: "构造纵向偏移",
    DST_BUILD_MATTER_ALLOCATION: "构造身体物质分配请求",
    DST_TEMPLATE_WEIGHT: "局部遗传模板权重",
    DST_FRAGMENT_POTENTIAL: "遗传片段势",
    DST_FRAGMENT_PERMEABILITY: "遗传片段通透率",
    DST_DETRITAL_ENERGY_UPTAKE: "结构逸散能量摄取请求",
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
        raise ValueError("relative address 必须位于 [-128,127]")
    return v & 0xFF


def _decode_i8(raw: int) -> int:
    v = int(raw) & 0xFF
    return v - 256 if v >= 128 else v


@dataclass(frozen=True)
class ReactionWordV3:
    src: int
    dst: int
    gain: float
    bias: float
    src_addr: int
    dst_addr: int
    selector: int
    reserved: int


def encode_reaction_v3(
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


def decode_reaction_v3(lo: int, hi: int) -> ReactionWordV3:
    lo = int(lo) & 0xFFFFFFFF
    hi = int(hi) & 0xFFFFFFFF
    return ReactionWordV3(
        src=lo & 0x3F,
        dst=(lo >> 6) & 0x3F,
        gain=_decode_signed(lo >> 12, 10) / 32.0,
        bias=_decode_signed(lo >> 22, 10) / 64.0,
        src_addr=_decode_i8(hi),
        dst_addr=_decode_i8(hi >> 8),
        selector=(hi >> 16) & 0xFF,
        reserved=(hi >> 24) & 0xFF,
    )


def is_connected_source(src: int) -> bool:
    return 0 <= int(src) < CONNECTED_SOURCE_COUNT


def is_connected_destination(dst: int) -> bool:
    return 0 <= int(dst) < CONNECTED_DEST_COUNT


def remap_source(lo: int, new_src: int) -> int:
    if not is_connected_source(new_src):
        raise ValueError("new_src 必须是 M6 已连接 source")
    return ((int(lo) & 0xFFFFFFFF) & ~0x3F) | int(new_src)


def remap_destination(lo: int, new_dst: int) -> int:
    if not is_connected_destination(new_dst):
        raise ValueError("new_dst 必须是 M6 已连接 destination")
    return ((int(lo) & 0xFFFFFFFF) & ~(0x3F << 6)) | (int(new_dst) << 6)


def channel_pair_distance(src_a: int, dst_a: int, src_b: int, dst_b: int) -> int:
    """Exact distance under the frozen one-field channel-remap mutation."""
    if not (is_connected_source(src_a) and is_connected_source(src_b)):
        raise ValueError("source 必须是已连接通道")
    if not (is_connected_destination(dst_a) and is_connected_destination(dst_b)):
        raise ValueError("destination 必须是已连接通道")
    return int(src_a != src_b) + int(dst_a != dst_b)


def explain_reaction_v3_zh(lo: int, hi: int, index: int | None = None) -> str:
    w = decode_reaction_v3(lo, hi)
    src = SOURCE_NAMES_ZH.get(w.src, f"未连接输入 {w.src}")
    dst = DEST_NAMES_ZH.get(w.dst, f"未连接输出 {w.dst}")
    extra: list[str] = []
    if w.src in (SRC_PERSISTENT_STATE_REL, SRC_SCRATCH_REL):
        extra.append(f"读相对地址 {w.src_addr:+d}")
    if w.dst in (DST_PERSISTENT_STATE_REL, DST_SCRATCH_REL):
        extra.append(f"写相对地址 {w.dst_addr:+d}")
    if w.src in (
        SRC_OWN_MATERIAL,
        SRC_LOCAL_FREE_MATERIAL,
        SRC_FREE_MATERIAL_GX,
        SRC_FREE_MATERIAL_GY,
        SRC_LAST_MATERIAL_FLOW,
    ) or w.dst in (DST_MATERIAL_TRANSPORT, DST_MATERIAL_CONVERT, DST_MATERIAL_POTENTIAL):
        extra.append(f"物质/转换选择 {w.selector}")
    if w.src in (SRC_SIGNAL_LOCAL, SRC_SIGNAL_GX, SRC_SIGNAL_GY) or w.dst == DST_SIGNAL_EMIT:
        extra.append(f"信号通道选择 {w.selector}")
    suffix = "；" + "；".join(extra) if extra else ""
    prefix = f"{index:03d}：" if index is not None else ""
    return (
        f"{prefix}读取“{src}” → 写入“{dst}”，"
        f"增益 {w.gain:+.5f}，偏置 {w.bias:+.5f}{suffix}"
    )
