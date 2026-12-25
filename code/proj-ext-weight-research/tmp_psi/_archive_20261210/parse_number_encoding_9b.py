"""9B 怎么表示数字?解量化嵌入矩阵里数字词那几百行,看是否落在圆上(角度编码)。
只读文件,不加载模型。Q6_K 按 llama.cpp 参考实现解量化。"""
import json
import struct
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
EV = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206")
GGUF = Path(r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf")
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
QK_K = 256
BLOCK_BYTES = 210


def read_string(handle):
    length = struct.unpack("<Q", handle.read(8))[0]
    return handle.read(length).decode("utf-8", errors="replace")


def skip_value(handle, kind):
    if kind == 8:
        read_string(handle)
    elif kind == 9:
        element = struct.unpack("<I", handle.read(4))[0]
        count = struct.unpack("<Q", handle.read(8))[0]
        if element == 8:
            for _ in range(count):
                read_string(handle)
        else:
            handle.seek(SIZES[element] * count, 1)
    else:
        handle.seek(SIZES[kind], 1)


def dequant_q6_k(block):
    ql = np.frombuffer(block[0:128], dtype=np.uint8).astype(np.int32)
    qh = np.frombuffer(block[128:192], dtype=np.uint8).astype(np.int32)
    sc = np.frombuffer(block[192:208], dtype=np.int8).astype(np.float32)
    d = np.frombuffer(block[208:210], dtype=np.float16).astype(np.float32)[0]
    out = np.zeros(QK_K, dtype=np.float32)
    for half in range(2):
        qlh = ql[half * 64:(half + 1) * 64]
        qhh = qh[half * 32:(half + 1) * 32]
        sch = sc[half * 8:(half + 1) * 8]
        for l in range(32):
            is_ = l // 16
            q1 = ((qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32
            q2 = ((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32
            q3 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32
            q4 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32
            base = half * 128
            out[base + l] = d * sch[is_ + 0] * q1
            out[base + l + 32] = d * sch[is_ + 2] * q2
            out[base + l + 64] = d * sch[is_ + 4] * q3
            out[base + l + 96] = d * sch[is_ + 6] * q4
    return out


tokens, emb_offset, emb_dims, alignment = None, None, None, 32
with GGUF.open("rb") as handle:
    handle.read(4)
    struct.unpack("<I", handle.read(4))
    tensor_count = struct.unpack("<Q", handle.read(8))[0]
    kv_count = struct.unpack("<Q", handle.read(8))[0]
    for _ in range(kv_count):
        key = read_string(handle)
        kind = struct.unpack("<I", handle.read(4))[0]
        if key == "tokenizer.ggml.tokens":
            struct.unpack("<I", handle.read(4))
            count = struct.unpack("<Q", handle.read(8))[0]
            tokens = [read_string(handle) for _ in range(count)]
        elif key == "general.alignment":
            alignment = struct.unpack("<I", handle.read(4))[0]
        else:
            skip_value(handle, kind)
    for _ in range(tensor_count):
        name = read_string(handle)
        nd = struct.unpack("<I", handle.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", handle.read(8 * nd))
        struct.unpack("<I", handle.read(4))
        offset = struct.unpack("<Q", handle.read(8))[0]
        if name == "token_embd.weight":
            emb_offset, emb_dims = offset, dims
    data_start = (handle.tell() + alignment - 1) // alignment * alignment
    print(f"data_start={data_start} emb_offset={emb_offset} alignment={alignment}", flush=True)
    width = emb_dims[0]
    blocks_per_row = width // QK_K
    index = {t: i for i, t in enumerate(tokens)}
    ids, values = [], []
    for n in range(0, 200):
        for form in (str(n), "Ġ" + str(n), " " + str(n)):
            if form in index:
                ids.append(index[form])
                values.append(n)
                break
    print(f"number tokens {len(ids)} width={width} {time.time() - STARTED:.0f}s", flush=True)
    rows = []
    for token_id in ids:
        handle.seek(data_start + emb_offset + token_id * blocks_per_row * BLOCK_BYTES)
        raw = handle.read(blocks_per_row * BLOCK_BYTES)
        row = np.concatenate([dequant_q6_k(raw[i * BLOCK_BYTES:(i + 1) * BLOCK_BYTES])
                              for i in range(blocks_per_row)])
        if not np.isfinite(row).all():
            raise RuntimeError(f"non-finite row for token {token_id}")
        rows.append(row)
vectors = np.stack(rows).astype(np.float64)
vectors -= vectors.mean(0)
_, s, vt = np.linalg.svd(vectors, full_matrices=False)
coords = vectors @ vt[:8].T
energy = s ** 2 / (s ** 2).sum()
radius = np.linalg.norm(coords[:, :2], axis=1)
angle = np.unwrap(np.arctan2(coords[:, 1], coords[:, 0]))
order = np.argsort(values)
steps = np.diff(angle[order])
summary = {
    "question": "Are integers angle-encoded in the 9B embedding space?",
    "model": "Qwen3.5-9B-Q5_K_M",
    "numbers_found": len(ids),
    "top8_energy": [float(e) for e in energy[:8]],
    "top2_energy": float(energy[:2].sum()),
    "radius_cv": float(radius.std() / radius.mean()),
    "angle_step_cv": float(steps.std() / abs(steps.mean())) if abs(steps.mean()) > 1e-9 else None,
    "angle_monotonic_fraction": float((np.sign(steps) == np.sign(steps.mean())).mean()),
    "note": "Angle encoding predicts constant radius and near-constant monotonic angle steps. "
            "Values are dequantised from Q6_K, so small numerical noise is expected.",
}
out = EV / "number_encoding_9b.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
np.savez(EV / "number_coords_9b.npz", values=np.array(values), coords=coords, singular=s)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
