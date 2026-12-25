"""从 GGUF 元数据读 35B 词表,解码输出头主方向对应的词。只读文件头。"""
import json
import struct
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
GGUF = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
ROOT = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206")

TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 8: "str", 9: "arr", 10: "Q", 11: "q", 12: "d"}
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
    magic = handle.read(4)
    version = struct.unpack("<I", handle.read(4))[0]
    tensor_count = struct.unpack("<Q", handle.read(8))[0]
    kv_count = struct.unpack("<Q", handle.read(8))[0]
    print(f"gguf v{version} tensors={tensor_count} kv={kv_count}", flush=True)
    for _ in range(kv_count):
        key = read_string(handle)
        kind = struct.unpack("<I", handle.read(4))[0]
        if key == "tokenizer.ggml.tokens":
            element = struct.unpack("<I", handle.read(4))[0]
            count = struct.unpack("<Q", handle.read(8))[0]
            tokens = [read_string(handle) for _ in range(count)]
            break
        skip_value(handle, kind)
print(f"vocab {len(tokens) if tokens else None} {time.time() - STARTED:.0f}s", flush=True)

structure = json.loads((ROOT / "output_head_structure.json").read_text(encoding="utf-8"))
for direction in structure["directions"][:12]:
    direction["top_tokens"] = [tokens[i] if tokens and i < len(tokens) else str(i)
                               for i in direction["top_token_ids"]]
    print(f"rank {direction['rank']} energy={direction['energy_share']:.4f} "
          f"tokens={direction['top_tokens']}", flush=True)
(ROOT / "output_head_structure.json").write_text(json.dumps(structure, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
print(f"decoded {time.time() - STARTED:.0f}s", flush=True)
