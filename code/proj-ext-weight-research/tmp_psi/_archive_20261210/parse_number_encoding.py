"""35B 怎么表示数字?若用角度/频率编码,数字词向量应落在圆/螺旋上。
解析嵌入矩阵,不抓激活。这是项目未答的问题(记录:算术非可枚举电路)。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
EV = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206")
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")

emb = np.load(WT / "token_embd_weight.npy", mmap_mode="r")
print("embedding", emb.shape, flush=True)

# Token ids for plain integers were recovered from the GGUF vocab earlier.
import struct
GGUF = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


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


tokens = None
with GGUF.open("rb") as handle:
    handle.read(4)
    struct.unpack("<I", handle.read(4))
    struct.unpack("<Q", handle.read(8))
    kv_count = struct.unpack("<Q", handle.read(8))[0]
    for _ in range(kv_count):
        key = read_string(handle)
        kind = struct.unpack("<I", handle.read(4))[0]
        if key == "tokenizer.ggml.tokens":
            struct.unpack("<I", handle.read(4))
            count = struct.unpack("<Q", handle.read(8))[0]
            tokens = [read_string(handle) for _ in range(count)]
            break
        skip_value(handle, kind)

index = {t: i for i, t in enumerate(tokens)}
numbers = list(range(0, 200))
ids, values = [], []
for n in numbers:
    for form in (str(n), " " + str(n)):
        if form in index:
            ids.append(index[form])
            values.append(n)
            break
print(f"number tokens found {len(ids)} {time.time() - STARTED:.0f}s", flush=True)

vectors = np.array(emb[ids], dtype=np.float64)
vectors -= vectors.mean(0)
u, s, vt = np.linalg.svd(vectors, full_matrices=False)
coords = vectors @ vt[:8].T
energy = s ** 2 / (s ** 2).sum()

# If numbers are angle-encoded, the top-2 coordinates trace a circle: radius constant, angle monotonic.
radius = np.linalg.norm(coords[:, :2], axis=1)
angle = np.unwrap(np.arctan2(coords[:, 1], coords[:, 0]))
order = np.argsort(values)
angle_sorted = angle[order]
steps = np.diff(angle_sorted)
summary = {
    "question": "Are integers angle-encoded in the 35B embedding space?",
    "numbers_found": len(ids),
    "top8_energy": [float(e) for e in energy[:8]],
    "top2_energy": float(energy[:2].sum()),
    "radius_mean": float(radius.mean()),
    "radius_cv": float(radius.std() / radius.mean()),
    "angle_step_mean": float(steps.mean()),
    "angle_step_cv": float(steps.std() / abs(steps.mean())) if abs(steps.mean()) > 1e-9 else None,
    "angle_monotonic_fraction": float((np.sign(steps) == np.sign(steps.mean())).mean()),
    "note": "Angle encoding predicts constant radius (low cv) and near-constant angle steps (low cv, "
            "monotonic). A lookup-style encoding would show no such structure.",
}
out = EV / "number_encoding_geometry.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
np.savez(EV / "number_coords.npz", values=np.array(values), coords=coords, singular=s)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
