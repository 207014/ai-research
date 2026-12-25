#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fit a merged physical expert's down projection on real teacher states.

The regular converter keeps a medoid expert for each group.  This script goes
one step further: it keeps the medoid gate/up matrices as a nonlinear basis,
then fits a new down matrix so that, on real Nex hidden calibration states,
the physical expert approximates the original router-weighted mixture of all
members in that group.  It is an intentionally conservative linear solve
inside the nonlinear SwiGLU, not a claim of global equivalence.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


CONVERTER = Path(r"C:\aimx\tools\nex_model_converter\convert_nex_moe.py")


def load_converter() -> Any:
    spec = importlib.util.spec_from_file_location("nex_converter_fit", CONVERTER)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 Nex 转换器")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def copy_metadata(reader: Any, writer: Any) -> None:
    from gguf.constants import GGUFValueType  # type: ignore

    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or not field.types:
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), vt, sub_type=st)
    writer.add_string("nex.converter.functional_fit", "down-diagonal-ridge-on-calibration-hidden")
    writer.add_string("nex.converter.warning", "down projections were fitted on finite calibration states; run regression")


def fit_layer(conv: Any, source: Any, groups: list[np.ndarray], hidden: np.ndarray, layer: int, active: int) -> tuple[np.ndarray, dict[str, Any]]:
    prefix = f"blk.{layer}."
    gate_t = conv._tensor_by_name(source, prefix + "ffn_gate_exps.weight")
    up_t = conv._tensor_by_name(source, prefix + "ffn_up_exps.weight")
    down_t = conv._tensor_by_name(source, prefix + "ffn_down_exps.weight")
    router_t = conv._tensor_by_name(source, prefix + "ffn_gate_inp.weight")
    gate = conv.dequantize(gate_t.data, gate_t.tensor_type).astype(np.float32, copy=False)
    up = conv.dequantize(up_t.data, up_t.tensor_type).astype(np.float32, copy=False)
    down = conv.dequantize(down_t.data, down_t.tensor_type).astype(np.float32, copy=False)
    router = router_t.data.astype(np.float32, copy=False)
    x = np.asarray(hidden, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 2048:
        raise ValueError(f"第 {layer} 层 hidden shape 异常：{x.shape}")

    # Original routing probabilities with the same top-k normalization used
    # by qwen35moe.  Only the relative probability inside a group matters for
    # fitting that group's physical expert.
    scores = x @ router.T
    top = np.argpartition(scores, -active, axis=1)[:, -active:]
    top_scores = np.take_along_axis(scores, top, axis=1)
    top_scores -= top_scores.max(axis=1, keepdims=True)
    top_probs = np.exp(top_scores, dtype=np.float32)
    top_probs /= np.maximum(top_probs.sum(axis=1, keepdims=True), 1e-8)
    probs = np.zeros_like(scores, dtype=np.float32)
    np.put_along_axis(probs, top, top_probs, axis=1)

    # Evaluate every source expert once on the calibration states.
    x_t = x.T
    gate_out = np.matmul(gate, x_t).transpose(0, 2, 1)
    up_out = np.matmul(up, x_t).transpose(0, 2, 1)
    gate_out = np.clip(gate_out, -30.0, 30.0)
    gate_out = gate_out / (1.0 + np.exp(-gate_out, dtype=np.float32))
    inner = gate_out * up_out
    outputs = np.matmul(inner, down.transpose(0, 2, 1))  # [E,S,H]

    fitted = np.empty((len(groups), 2048, 512), dtype=np.float32)
    errors: list[float] = []
    sample_counts: list[int] = []
    for out_idx, group in enumerate(groups):
        medoid = int(group[0])
        base_inner = inner[medoid]  # [S,F]
        q = probs[:, group].sum(axis=1)
        mask = q > 1e-5
        sample_count = int(mask.sum())
        sample_counts.append(sample_count)
        if sample_count < 16:
            fitted[out_idx] = down[medoid]
            errors.append(0.0)
            continue
        weights = probs[:, group][mask]
        weights /= np.maximum(q[mask, None], 1e-8)
        target = (outputs[group][:, mask, :] * weights.T[:, :, None]).sum(axis=0)
        A = base_inner[mask]
        # Diagonal ridge regression is deliberately used here: a full 512x512
        # solve for every group is expensive and unstable for small samples.
        diag = np.sum(A * A, axis=0) / max(1, sample_count)
        cross = (A.T @ target) / max(1, sample_count)
        d0 = down[medoid].T
        ridge = max(1e-5, float(np.mean(diag)) * 1e-3)
        coef = (cross + ridge * d0) / np.maximum(diag[:, None] + ridge, 1e-8)
        fitted[out_idx] = coef.T
        predicted = A @ coef
        denom = float(np.mean(target * target)) + 1e-8
        errors.append(float(np.mean((predicted - target) ** 2) / denom))

    return fitted.astype(np.float16), {
        "layer": layer,
        "mean_relative_mse": float(np.mean(errors)) if errors else 0.0,
        "max_relative_mse": float(np.max(errors)) if errors else 0.0,
        "mean_active_samples": float(np.mean(sample_counts)) if sample_counts else 0.0,
        "groups_fitted": int(sum(x >= 16 for x in sample_counts)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="在真实 teacher hidden 上拟合合并专家的 down 投影")
    ap.add_argument("--source", required=True, help="原始 Nex GGUF")
    ap.add_argument("--compact", required=True, help="已生成的 shared-router F16 候选")
    ap.add_argument("--groups", required=True, help="与 compact 对应的 groups JSON")
    ap.add_argument("--hidden", required=True, help="真实 hidden .npz")
    ap.add_argument("--output", required=True)
    ap.add_argument("--active", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=128)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    conv = load_converter()
    from gguf import GGUFReader, GGUFWriter  # type: ignore

    out = Path(args.output).resolve()
    if out.exists() and not args.force:
        raise FileExistsError(f"输出已存在：{out}；加 --force 才覆盖")
    source = GGUFReader(str(Path(args.source).resolve()), "r")
    compact = GGUFReader(str(Path(args.compact).resolve()), "r")
    payload = json.loads(Path(args.groups).read_text(encoding="utf-8"))
    raw_groups = payload.get("groups", payload)
    hidden_npz = np.load(str(Path(args.hidden).resolve()), allow_pickle=False)

    layers = sorted(int(k) for k in raw_groups)
    parsed_groups = {layer: [np.asarray(g, dtype=np.int32) for g in raw_groups[str(layer)]] for layer in layers}
    partial = out.with_suffix(out.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    writer = GGUFWriter(str(partial), arch=conv._field_value(compact, "general.architecture", "qwen35moe"), endianess=compact.endianess)
    copy_metadata(compact, writer)
    for tensor in compact.tensors:
        writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes, tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    fit_metrics: dict[str, Any] = {}
    cache_layer: int | None = None
    cache_down: np.ndarray | None = None
    try:
        for tensor in compact.tensors:
            layer = conv._layer_number(tensor.name)
            if tensor.name.endswith(".ffn_down_exps.weight"):
                if layer is None or layer not in parsed_groups:
                    raise ValueError(f"找不到 {tensor.name} 的 groups")
                if cache_layer != layer:
                    hidden = np.asarray(hidden_npz[f"layer_{layer:03d}"], dtype=np.float32)
                    if len(hidden) > args.max_samples:
                        hidden = hidden[: args.max_samples]
                    cache_down, metric = fit_layer(conv, source, parsed_groups[layer], hidden, layer, args.active)
                    fit_metrics[str(layer)] = metric
                    cache_layer = layer
                    gc.collect()
                data = cache_down
            else:
                data = tensor.data
            writer.write_tensor_data(data, tensor_endianess=compact.endianess)
        writer.close()
        # Drop memmap-backed validation handles before Windows rename.
        check = GGUFReader(str(partial), "r")
        del check
        gc.collect()
        if out.exists():
            out.unlink()
        partial.replace(out)
    except BaseException:
        writer.close()
        gc.collect()
        if partial.exists():
            partial.unlink()
        raise

    manifest = {
        "source": str(Path(args.source).resolve()),
        "compact": str(Path(args.compact).resolve()),
        "groups": str(Path(args.groups).resolve()),
        "hidden": str(Path(args.hidden).resolve()),
        "output": str(out),
        "fit": "diagonal-ridge-down-on-router-weighted-group-output",
        "metrics": fit_metrics,
        "output_bytes": out.stat().st_size,
    }
    out.with_suffix(out.suffix + ".fit.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
