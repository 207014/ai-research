"""读 9B GGUF 的张量目录:找嵌入矩阵的类型/形状/偏移。只读文件头,不加载模型。"""
import json
import struct
from pathlib import Path

GGUF = Path(r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf")
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
              9: "Q2_K", 10: "Q3_K", 11: "Q4_K", 12: "Q5_K", 13: "Q6_K", 14: "Q8_K", 30: "BF16"}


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


with GGUF.open("rb") as handle:
    handle.read(4)
    version = struct.unpack("<I", handle.read(4))[0]
    tensor_count = struct.unpack("<Q", handle.read(8))[0]
    kv_count = struct.unpack("<Q", handle.read(8))[0]
    meta = {}
    for _ in range(kv_count):
        key = read_string(handle)
        kind = struct.unpack("<I", handle.read(4))[0]
        if key in ("general.architecture", "qwen35.block_count", "qwen35.embedding_length",
                   "qwen35.vocab_size", "tokenizer.ggml.model"):
            if kind == 8:
                meta[key] = read_string(handle)
            elif kind == 4:
                meta[key] = struct.unpack("<I", handle.read(4))[0]
            else:
                skip_value(handle, kind)
        else:
            skip_value(handle, kind)
    print("meta", meta, flush=True)
    interesting = []
    for _ in range(tensor_count):
        name = read_string(handle)
        nd = struct.unpack("<I", handle.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", handle.read(8 * nd))
        ttype = struct.unpack("<I", handle.read(4))[0]
        offset = struct.unpack("<Q", handle.read(8))[0]
        if "token_embd" in name or "output.weight" in name:
            interesting.append({"name": name, "dims": list(dims),
                                "type": TYPE_NAMES.get(ttype, ttype), "offset": offset})
    print(json.dumps(interesting, ensure_ascii=False, indent=2), flush=True)
    Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\gguf9b_tensors.json").write_text(
        json.dumps({"meta": meta, "tensors": interesting}, ensure_ascii=False, indent=2), encoding="utf-8")
