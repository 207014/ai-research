#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build expert groups from real Nex hidden-state calibration samples.

This separates the expensive analysis step from GGUF writing.  The hidden
samples are captured by ``capture_nex_hidden.py`` through llama.cpp; here we
evaluate every original SwiGLU expert on those actual layer inputs, project
the output vectors to a deterministic compact signature, and cluster the
functions.  The resulting JSON can be passed to ``convert_nex_moe.py`` with
``--groups-file``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def load_converter(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("nex_converter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法导入转换器：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description="用真实 Nex hidden 输出构建函数级专家组")
    ap.add_argument("--model", required=True)
    ap.add_argument("--hidden", required=True, help="capture_nex_hidden.py 生成的 .npz")
    ap.add_argument("--output", required=True, help="输出 groups JSON")
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--projection-dim", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20260927)
    args = ap.parse_args()
    if args.experts <= 0 or args.projection_dim <= 0:
        raise ValueError("experts 和 projection-dim 必须大于 0")

    converter = load_converter(Path(r"C:\aimx\tools\nex_model_converter\convert_nex_moe.py"))
    reader = converter.GGUFReader(str(Path(args.model).resolve()), "r")
    source_experts = converter._source_expert_count(reader)
    if source_experts % args.experts:
        raise ValueError("目标专家数必须整除源专家数")
    hidden_npz = np.load(str(Path(args.hidden).resolve()), allow_pickle=False)
    layers = sorted(
        int(t.name.split(".")[1])
        for t in reader.tensors
        if t.name.endswith(".ffn_gate_inp.weight")
    )
    plans: dict[str, list[list[int]]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    started = time.time()
    for layer in layers:
        key = f"layer_{layer:03d}"
        if key not in hidden_npz:
            raise ValueError(f"hidden 文件缺少 {key}")
        hidden = np.asarray(hidden_npz[key], dtype=np.float32)
        if hidden.ndim != 2 or hidden.shape[1] != 2048:
            raise ValueError(f"{key} shape 异常：{hidden.shape}")
        if len(hidden) > args.max_samples:
            # Deterministic prefix sampling keeps the analysis reproducible;
            # capture_nex_hidden already applies a seeded random sample.
            hidden = hidden[: args.max_samples]

        prefix = f"blk.{layer}."
        gate_t = converter._tensor_by_name(reader, prefix + "ffn_gate_exps.weight")
        up_t = converter._tensor_by_name(reader, prefix + "ffn_up_exps.weight")
        down_t = converter._tensor_by_name(reader, prefix + "ffn_down_exps.weight")
        gate = converter.dequantize(gate_t.data, gate_t.tensor_type).astype(np.float32, copy=False)
        up = converter.dequantize(up_t.data, up_t.tensor_type).astype(np.float32, copy=False)
        down = converter.dequantize(down_t.data, down_t.tensor_type).astype(np.float32, copy=False)
        if gate.shape != (source_experts, 512, 2048) or up.shape != gate.shape or down.shape != (source_experts, 2048, 512):
            raise ValueError(f"第 {layer} 层 shape 异常 gate={gate.shape}, up={up.shape}, down={down.shape}")

        # E_i(x) for every expert and every sampled real hidden state.
        x_t = hidden.T
        gate_out = np.matmul(gate, x_t).transpose(0, 2, 1)
        up_out = np.matmul(up, x_t).transpose(0, 2, 1)
        gate_out = np.clip(gate_out, -30.0, 30.0)
        gate_out = gate_out / (1.0 + np.exp(-gate_out, dtype=np.float32))
        inner = gate_out * up_out
        output = np.matmul(inner, down.transpose(0, 2, 1))  # [E, samples, hidden]

        rng = np.random.default_rng(args.seed + layer)
        proj = rng.standard_normal((2048, args.projection_dim), dtype=np.float32)
        proj /= max(1.0, float(np.sqrt(args.projection_dim)))
        signature = np.matmul(output, proj).reshape(source_experts, -1)
        stats = np.stack(
            [output.mean(axis=(1, 2)), output.std(axis=(1, 2)), np.linalg.norm(output, axis=(1, 2))],
            axis=1,
        )
        signature = np.concatenate([signature, stats], axis=1)
        norms = np.linalg.norm(signature, axis=1, keepdims=True)
        signature = signature / np.maximum(norms, 1e-8)

        groups = converter._kmeans_groups(signature, args.experts, seed=layer)
        errors: list[float] = []
        cosines: list[float] = []
        for group in groups:
            center = signature[group].mean(axis=0, dtype=np.float32)
            dist = np.sum((signature[group] - center) ** 2, axis=1)
            group[:] = group[np.argsort(dist, kind="stable")]
            errors.append(float(np.mean((signature[group] - center) ** 2)))
            medoid = signature[int(group[0])]
            dots = signature[group] @ medoid
            cosines.append(float(np.mean(dots)))
        plans[str(layer)] = [group.astype(int).tolist() for group in groups]
        metrics[str(layer)] = {
            "sample_count": int(len(hidden)),
            "projection_dim": int(args.projection_dim),
            "mean_group_mse": float(np.mean(errors)),
            "max_group_mse": float(np.max(errors)),
            "mean_medoid_cosine": float(np.mean(cosines)),
            "min_medoid_cosine": float(np.min(cosines)),
            "group_mse": errors,
        }
        print(
            f"layer {layer:02d}: samples={len(hidden)} "
            f"mean_mse={metrics[str(layer)]['mean_group_mse']:.6g} "
            f"min_cos={metrics[str(layer)]['min_medoid_cosine']:.5f}",
            flush=True,
        )

    payload = {
        "source_experts": source_experts,
        "target_experts": args.experts,
        "hidden": str(Path(args.hidden).resolve()),
        "projection_dim": args.projection_dim,
        "seed": args.seed,
        "groups": plans,
        "functional_metrics": metrics,
        "elapsed_seconds": time.time() - started,
    }
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("source_experts", "target_experts", "projection_dim", "elapsed_seconds")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
