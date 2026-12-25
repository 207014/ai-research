"""M3B：开放 genome word 的最低层“局部反应”编码。

这不是神经元/记忆/规划 VM。每个 word 只有：
    source channel -> gain*tanh(source+bias) -> destination channel
scratch 每一步清零；跨时间状态不属于 M3B。
"""
from __future__ import annotations

# 5-bit source/destination channel IDs.
SRC_CONST = 0
SRC_RESOURCE = 1
SRC_DAMAGE = 2
SRC_OWN_MARKER = 3
SRC_ENERGY = 4
SRC_RESOURCE_GX = 5
SRC_RESOURCE_GY = 6
SRC_OWN_MARKER_GX = 7
SRC_OWN_MARKER_GY = 8
# M4A：此前未连接的通道。只有 persistent_state_enabled=True 时才有语义。
SRC_PERSISTENT_STATE = 9
# M4B：当前位置的持久世界 substrate；只有显式开启时才有语义。
SRC_PERSISTENT_SUBSTRATE = 10

SCRATCH_BASE = 16
SCRATCH_COUNT = 8

OUT_MOVE_X = 24
OUT_MOVE_Y = 25
OUT_UPTAKE_LOG_SCALE = 26
OUT_EMIT_LOG_SCALE = 27
OUT_PERSISTENT_STATE = 28
OUT_PERSISTENT_SUBSTRATE = 29


def _to_u8_signed_quantized(value: float, scale: float) -> int:
    q = int(round(float(value) * scale))
    q = max(-128, min(127, q))
    return q & 0xFF


def _to_u6_signed(value: int) -> int:
    v = int(value)
    if not (-32 <= v <= 31):
        raise ValueError("state_offset 必须位于 [-32,31]")
    return v & 0x3F


def encode_word(
    src: int,
    dst: int,
    *,
    gain: float = 1.0,
    bias: float = 0.0,
    state_offset: int = 0,
) -> int:
    """测试/实验构造器；运行时 genome 仍只是一串 uint32。

    gain quantization: signed int8 / 8  -> [-16, 15.875]
    bias quantization: signed int8 / 32 -> [-4, 3.96875]
    """
    if not (0 <= int(src) < 32 and 0 <= int(dst) < 32):
        raise ValueError("src/dst 必须位于 [0,31]")
    g = _to_u8_signed_quantized(gain, 8.0)
    b = _to_u8_signed_quantized(bias, 32.0)
    o = _to_u6_signed(state_offset)
    return int((int(src) & 31) | ((int(dst) & 31) << 5) | (g << 10) | (b << 18) | (o << 26))


def decode_word(word: int) -> dict[str, float | int]:
    w = int(word) & 0xFFFFFFFF
    src = w & 31
    dst = (w >> 5) & 31
    gr = (w >> 10) & 0xFF
    br = (w >> 18) & 0xFF
    if gr >= 128:
        gr -= 256
    if br >= 128:
        br -= 256
    return {"src": src, "dst": dst, "gain": gr / 8.0, "bias": br / 32.0}


def decode_state_offset(word: int) -> int:
    """M4A：解码高 6 bit 的有符号相对状态地址。M3 语义不读取这些位。"""
    raw = (int(word) >> 26) & 0x3F
    return raw - 64 if raw >= 32 else raw
