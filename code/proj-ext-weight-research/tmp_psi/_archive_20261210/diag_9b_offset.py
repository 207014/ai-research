"""诊断:9B GGUF 数据段起点与 Q6_K 块是否正确。"""
import struct
from pathlib import Path

import numpy as np

GGUF = Path(r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf")
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rs(h):
    n = struct.unpack("<Q", h.read(8))[0]
    return h.read(n).decode("utf-8", errors="replace")


def skip(h, k):
    if k == 8:
        rs(h)
    elif k == 9:
        e = struct.unpack("<I", h.read(4))[0]
        c = struct.unpack("<Q", h.read(8))[0]
        if e == 8:
            for _ in range(c):
                rs(h)
        else:
            h.seek(SIZES[e] * c, 1)
    else:
        h.seek(SIZES[k], 1)


with GGUF.open("rb") as h:
    h.read(4)
    struct.unpack("<I", h.read(4))
    tc = struct.unpack("<Q", h.read(8))[0]
    kc = struct.unpack("<Q", h.read(8))[0]
    align = 32
    for _ in range(kc):
        key = rs(h)
        kind = struct.unpack("<I", h.read(4))[0]
        if key == "general.alignment":
            align = struct.unpack("<I", h.read(4))[0]
        else:
            skip(h, kind)
    infos = []
    for _ in range(tc):
        name = rs(h)
        nd = struct.unpack("<I", h.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", h.read(8 * nd))
        t = struct.unpack("<I", h.read(4))[0]
        off = struct.unpack("<Q", h.read(8))[0]
        infos.append((name, dims, t, off))
    pos = h.tell()
    ds = (pos + align - 1) // align * align
    print(f"after_info={pos} align={align} data_start={ds} file_size={GGUF.stat().st_size}")
    for name, dims, t, off in infos[:3]:
        print(name, dims, "type", t, "off", off)
    emb = next(i for i in infos if i[0] == "token_embd.weight")
    print("emb", emb)
    for token in (0, 16, 100):
        start = ds + emb[3] + token * 16 * 210
        h.seek(start)
        raw = h.read(210)
        d = np.frombuffer(raw[208:210], dtype=np.float16)[0]
        sc = np.frombuffer(raw[192:208], dtype=np.int8)
        print(f"token {token} at {start}: d={d} scales[:4]={sc[:4]}")
