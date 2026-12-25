#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create a map-aware copy of a Nex GGUF without changing any model weight.

This is a diagnostic companion to ``convert_nex_moe.py``.  It keeps every
original tensor byte-for-byte (including the mixed IQ/QK quantization), adds
an identity ``logical expert -> physical expert`` map for every layer, and
sets ``nex.expert_storage_count`` to the original expert count.  Loading this
file with the map-aware llama.cpp build isolates runtime-map correctness from
expert-compression error.

It is deliberately not a compression command and must never be presented as
a smaller or more capable model.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _load_gguf_package() -> Any:
    roots = [
        Path(r"C:\aimx\src\llama.cpp\gguf-py"),
        Path(__file__).resolve().parents[2] / "src" / "llama.cpp" / "gguf-py",
    ]
    for root in roots:
        if (root / "gguf").exists():
            sys.path.insert(0, str(root))
            import gguf  # type: ignore

            return gguf
    raise RuntimeError("找不到 llama.cpp 的 gguf-py")


gguf = _load_gguf_package()
from gguf import GGUFReader, GGUFWriter  # type: ignore  # noqa: E402
from gguf.constants import GGMLQuantizationType, GGUFValueType  # type: ignore  # noqa: E402


def field_value(reader: GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.fields.get(key)
    return field.contents() if field is not None else default


def field_type(reader: GGUFReader, key: str):
    field = reader.fields.get(key)
    if field is None or not field.types:
        return None
    return field.types[0], field.types[-1] if field.types[0] == GGUFValueType.ARRAY else None


def layer_number(name: str) -> int | None:
    m = re.match(r"blk\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def is_router(name: str) -> bool:
    return name.endswith(".ffn_gate_inp.weight")


def copy_metadata(reader: GGUFReader, writer: GGUFWriter, source_name: str, count: int) -> None:
    replaced = {
        "general.architecture",
        "general.name",
        "general.basename",
        "general.size_label",
        "qwen35moe.expert_count",
        "qwen35moe.expert_used_count",
        "nex.expert_storage_count",
    }
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key in replaced or not field.types:
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), value_type, sub_type=sub_type)

    writer.add_string("general.name", f"{source_name}-Shared-E{count}-identity-map")
    writer.add_string("general.basename", f"{source_name}-Shared-E{count}-identity-map")
    count_type = field_type(reader, "qwen35moe.expert_count")
    active_type = field_type(reader, "qwen35moe.expert_used_count")
    writer.add_key_value(
        "qwen35moe.expert_count",
        count,
        count_type[0] if count_type else GGUFValueType.UINT32,
        sub_type=count_type[1] if count_type else None,
    )
    writer.add_key_value(
        "qwen35moe.expert_used_count",
        int(field_value(reader, "qwen35moe.expert_used_count", 1)),
        active_type[0] if active_type else GGUFValueType.UINT32,
        sub_type=active_type[1] if active_type else None,
    )
    writer.add_uint32("nex.expert_storage_count", count)
    writer.add_string("nex.converter.version", "nex-identity-map-v0.1")
    writer.add_string("nex.converter.warning", "diagnostic copy; original expert bytes are unchanged")


def main() -> None:
    ap = argparse.ArgumentParser(description="保留原始 Nex 权重，只添加 identity expert map")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    if output_path.exists() and not args.force:
        raise FileExistsError(f"输出已存在：{output_path}；加 --force 才覆盖")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(str(input_path), "r")
    arch = field_value(reader, "general.architecture", "qwen35moe")
    if arch != "qwen35moe":
        raise ValueError(f"输入不是 qwen35moe：{arch!r}")
    count = int(field_value(reader, "qwen35moe.expert_count", 0))
    if count <= 0:
        raise ValueError("输入缺少 expert_count")
    source_name = str(field_value(reader, "general.basename", "Nex-N2.5-mini"))
    layers = sorted({layer_number(t.name) for t in reader.tensors if is_router(t.name)})
    layers = [x for x in layers if x is not None]
    if not layers:
        raise ValueError("输入没有 router tensor")

    partial = output_path.with_suffix(output_path.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    writer = GGUFWriter(str(partial), arch=arch, endianess=reader.endianess)
    copy_metadata(reader, writer, source_name, count)
    for tensor in reader.tensors:
        writer.add_tensor_info(
            tensor.name,
            tensor.data.shape,
            tensor.data.dtype,
            tensor.data.nbytes,
            tensor.tensor_type,
        )
    identity = np.arange(count, dtype=np.int32)
    for layer in layers:
        name = f"blk.{layer}.ffn_expert_map.weight"
        writer.add_tensor_info(name, identity.shape, identity.dtype, identity.nbytes, raw_dtype=GGMLQuantizationType.I32)

    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for tensor in reader.tensors:
            writer.write_tensor_data(tensor.data, tensor_endianess=reader.endianess)
        for layer in layers:
            writer.write_tensor_data(identity, tensor_endianess=reader.endianess)
        writer.close()

        check = GGUFReader(str(partial), "r")
        try:
            if len(check.tensors) != len(reader.tensors) + len(layers):
                raise RuntimeError("输出 tensor 数量不正确")
            maps = [t for t in check.tensors if t.name.endswith(".ffn_expert_map.weight")]
            if len(maps) != len(layers) or any(t.tensor_type != GGMLQuantizationType.I32 for t in maps):
                raise RuntimeError("输出 identity map 校验失败")
        finally:
            # ``maps`` contains memmap-backed tensor objects.  Release those
            # references before Windows attempts the atomic rename.
            try:
                del maps
            except UnboundLocalError:
                pass
            del check
            gc.collect()
        if output_path.exists():
            output_path.unlink()
        partial.replace(output_path)
    except BaseException:
        writer.close()
        gc.collect()
        if partial.exists():
            partial.unlink()
        raise

    manifest = {
        "input": str(input_path),
        "output": str(output_path),
        "expert_count": count,
        "layers": layers,
        "weights_unchanged": True,
        "output_bytes": output_path.stat().st_size,
    }
    output_path.with_suffix(output_path.suffix + ".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
