#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nex qwen35moe 权重改装器。

这不是 API 包装器，也不是改文件名。它直接读取 GGUF 中的专家张量，
按组解量化、合并、重新量化，并重写 expert_count / expert_used_count
和对应的 router 权重，输出一个新的 qwen35moe GGUF。

当前实现的目标是先得到一个可以被现有 llama.cpp 加载的“紧凑 Nex”候选：

    256 experts -> 32/16/8 experts

非专家权重和 tokenizer 原样保留。专家权重不是改名或套壳，而是按组
真实重写。对于 SwiGLU 专家，默认的 ``medoid/select`` 路径会保留一套
完整的、已经训练过的 gate/up/down 函数；不会把不同非线性函数逐元素平均。
``mean`` 只保留作明确的消融实验，不能当生产候选。路由可以选择
``fit-scale``，用原 router 行的 log-sum-exp 目标拟合一个新的线性行，
而不是无条件复制或平均 router。
任何输出都必须经过回归评测才能进入生产。

内存纪律：一次只处理一个专家张量和一个专家组，不把整个 34B 模型
解量化到内存。输入 GGUF 可以是当前 IQ2/Q3/Q4 混合文件；输出专家
默认使用 Q3_K 或 Q4_K。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_gguf_package() -> Any:
    """Load the llama.cpp bundled gguf-py package without installing anything."""
    candidates = [
        Path(r"C:\aimx\src\llama.cpp\gguf-py"),
        Path(__file__).resolve().parents[2] / "src" / "llama.cpp" / "gguf-py",
    ]
    for root in candidates:
        if (root / "gguf").exists():
            sys.path.insert(0, str(root))
            import gguf  # type: ignore

            return gguf
    raise RuntimeError("找不到 llama.cpp 的 gguf-py；请确认 C:\\aimx\\src\\llama.cpp 存在")


gguf = _load_gguf_package()
from gguf import GGUFReader, GGUFWriter  # type: ignore  # noqa: E402
from gguf.constants import GGMLQuantizationType, GGUFValueType  # type: ignore  # noqa: E402
from gguf.quants import (  # type: ignore  # noqa: E402
    dequantize,
    quant_shape_to_byte_shape,
    quantize,
)


EXPERT_SUFFIXES = (
    ".ffn_down_exps.weight",
    ".ffn_gate_exps.weight",
    ".ffn_up_exps.weight",
)
ROUTER_SUFFIX = ".ffn_gate_inp.weight"


def _field_value(reader: GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.fields.get(key)
    return field.contents() if field is not None else default


def _field_type(reader: GGUFReader, key: str) -> tuple[GGUFValueType, GGUFValueType | None] | None:
    field = reader.fields.get(key)
    if field is None:
        return None
    sub = field.types[-1] if field.types and field.types[0] == GGUFValueType.ARRAY else None
    return field.types[0], sub


def _qtype(name: str) -> GGMLQuantizationType:
    try:
        return GGMLQuantizationType[name]
    except KeyError as exc:
        allowed = ", ".join(x.name for x in GGMLQuantizationType)
        raise ValueError(f"未知量化类型 {name!r}；可用值：{allowed}") from exc


def _is_expert_tensor(name: str) -> bool:
    return name.endswith(EXPERT_SUFFIXES)


def _is_router_tensor(name: str) -> bool:
    return name.endswith(ROUTER_SUFFIX)


def _layer_number(name: str) -> int | None:
    """Return the block number embedded in a qwen35moe tensor name."""
    match = re.match(r"blk\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def _tensor_by_name(reader: GGUFReader, name: str) -> Any:
    for tensor in reader.tensors:
        if tensor.name == name:
            return tensor
    raise ValueError(f"输入 GGUF 缺少 tensor：{name}")


def _functional_signatures(
    reader: GGUFReader,
    layer: int,
    router: Any,
    *,
    probes: int = 4,
) -> np.ndarray:
    """Compute small signatures of the *actual nonlinear expert functions*.

    Router rows only describe which hidden states an expert may receive.  Two
    experts can have nearby router rows but implement very different SwiGLU
    functions.  This routine decodes one layer's gate/up/down tensors and
    evaluates every expert on a few deterministic hidden-state probes made
    from learned router directions.  Clustering these outputs is still an
    approximation, but it is tied to the function the model computes rather
    than to file order or router geometry alone.
    """
    if probes <= 0:
        raise ValueError("signature probes 必须大于 0")
    prefix = f"blk.{layer}."
    gate_t = _tensor_by_name(reader, prefix + "ffn_gate_exps.weight")
    up_t = _tensor_by_name(reader, prefix + "ffn_up_exps.weight")
    down_t = _tensor_by_name(reader, prefix + "ffn_down_exps.weight")
    gate = dequantize(gate_t.data, gate_t.tensor_type).astype(np.float32, copy=False)
    up = dequantize(up_t.data, up_t.tensor_type).astype(np.float32, copy=False)
    down = dequantize(down_t.data, down_t.tensor_type).astype(np.float32, copy=False)
    source_experts, n_ff, hidden = gate.shape
    if up.shape != gate.shape or down.shape != (source_experts, hidden, n_ff):
        raise ValueError(f"第 {layer} 层专家 shape 不匹配：gate={gate.shape}, up={up.shape}, down={down.shape}")

    router_rows = router.data.astype(np.float32, copy=False)
    norms = np.linalg.norm(router_rows, axis=1)
    # Use high-energy router directions and their signed mean as deterministic
    # probes.  This avoids introducing a corpus-dependent random seed while
    # still probing the subspace in which the router actually operates.
    order = np.argsort(norms)[::-1]
    chosen = order[: min(probes, len(order))]
    probe_mat = router_rows[chosen].copy()
    if len(probe_mat) < probes:
        rng = np.random.default_rng(layer + 0x4E4558)
        extra = rng.standard_normal((probes - len(probe_mat), hidden), dtype=np.float32)
        probe_mat = np.concatenate([probe_mat, extra], axis=0)
    probe_norms = np.linalg.norm(probe_mat, axis=1, keepdims=True)
    probe_mat = probe_mat / np.maximum(probe_norms, 1e-8)

    # f_i(x) = down_i @ (silu(gate_i @ x) * (up_i @ x)).
    # Use batched GEMM rather than a generic einsum.  On Windows NumPy's
    # einsum path can fall back to a single-threaded contraction for these
    # three-dimensional arrays; matmul dispatches to the installed BLAS and
    # is several times faster while producing the same float32 result.
    probe_t = probe_mat.T
    gate_out = np.matmul(gate, probe_t).transpose(0, 2, 1)
    up_out = np.matmul(up, probe_t).transpose(0, 2, 1)
    gate_out = np.clip(gate_out, -30.0, 30.0)
    gate_out = gate_out / (1.0 + np.exp(-gate_out, dtype=np.float32))
    hidden_out = gate_out * up_out
    output = np.matmul(hidden_out, down.transpose(0, 2, 1))

    # Normalize each expert signature so scale alone cannot make a whole
    # cluster.  Keep a few global statistics as they are cheap and capture
    # saturation differences that a flattened output can hide.
    signature = output.reshape(source_experts, -1)
    stats = np.stack(
        [
            output.mean(axis=(1, 2)),
            output.std(axis=(1, 2)),
            np.linalg.norm(output, axis=(1, 2)),
        ],
        axis=1,
    )
    signature = np.concatenate([signature, stats], axis=1).astype(np.float32, copy=False)
    sig_norm = np.linalg.norm(signature, axis=1, keepdims=True)
    return signature / np.maximum(sig_norm, 1e-8)


def _kmeans_groups(
    rows: np.ndarray,
    target_experts: int,
    *,
    seed: int = 0,
    iterations: int = 24,
) -> list[np.ndarray]:
    """Cluster router rows into target groups without sklearn.

    The old converter grouped experts by their file order.  That is a real
    weight rewrite, but file order has no semantic meaning and can merge
    unrelated experts.  The router rows are the only small, directly
    available signal that tells us which experts see similar hidden states.
    We therefore cluster normalized router rows and use the resulting groups
    for both router and FFN expert merging.  The implementation is fully
    deterministic so registration and write passes use exactly the same plan.
    """
    if rows.ndim != 2:
        raise ValueError(f"router 权重应为二维，实际是 {rows.shape}")
    source_experts = rows.shape[0]
    if target_experts <= 0 or target_experts > source_experts:
        raise ValueError("目标专家数必须在 1..source_experts 范围内")
    if source_experts == target_experts:
        return [np.array([i], dtype=np.int32) for i in range(source_experts)]

    # Router scale is less useful than direction for grouping.  Normalize
    # each row and replace zero rows with an all-zero vector.
    vectors = rows.astype(np.float32, copy=True)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, np.maximum(norms, 1e-8), where=True)

    # Deterministic k-means++ initialization.  It avoids the pathological
    # case where the first target_experts rows all belong to one cluster.
    rng = np.random.default_rng(seed)
    centers = np.empty((target_experts, vectors.shape[1]), dtype=np.float32)
    first = int(np.argmax(norms[:, 0]))
    centers[0] = vectors[first]
    closest = np.sum((vectors - centers[0]) ** 2, axis=1)
    chosen = {first}
    for ci in range(1, target_experts):
        weights = closest.copy()
        if chosen:
            weights[list(chosen)] = 0.0
        total = float(weights.sum())
        if total <= 1e-12:
            # Duplicate router rows are common; choose the first unused row.
            candidate = next(i for i in range(source_experts) if i not in chosen)
        else:
            # Use a seeded draw while retaining deterministic output.
            candidate = int(rng.choice(source_experts, p=weights / total))
            if candidate in chosen:
                candidate = next(i for i in range(source_experts) if i not in chosen)
        chosen.add(candidate)
        centers[ci] = vectors[candidate]
        distance = np.sum((vectors - centers[ci]) ** 2, axis=1)
        closest = np.minimum(closest, distance)

    assignments = np.zeros(source_experts, dtype=np.int32)
    for _ in range(iterations):
        distances = ((vectors[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_assignments = np.argmin(distances, axis=1).astype(np.int32)
        # Repair empty clusters by moving the point with the largest error.
        for ci in range(target_experts):
            if not np.any(new_assignments == ci):
                errors = distances[np.arange(source_experts), new_assignments]
                order = np.argsort(errors)[::-1]
                move = next(i for i in order if np.count_nonzero(new_assignments == new_assignments[i]) > 1)
                new_assignments[move] = ci
        assignments = new_assignments
        for ci in range(target_experts):
            members = vectors[assignments == ci]
            centers[ci] = members.mean(axis=0)
            norm = np.linalg.norm(centers[ci])
            if norm > 1e-8:
                centers[ci] /= norm

    groups = [np.flatnonzero(assignments == ci).astype(np.int32) for ci in range(target_experts)]
    if any(len(group) == 0 for group in groups):
        raise RuntimeError("router 聚类产生空专家组，已拒绝写出候选")
    return groups


def _build_group_plans(
    reader: GGUFReader,
    *,
    target_experts: int,
    grouping: str,
    signature_probes: int = 4,
    functional_metrics: dict[int, dict[str, Any]] | None = None,
    groups_file: str | None = None,
) -> dict[int, list[np.ndarray]]:
    """Build one deterministic expert mapping per transformer block.

    ``router-kmeans`` is useful as a cheap first pass, but router rows are
    only a routing *prior*.  ``functional-kmeans`` decodes each layer's real
    SwiGLU experts and clusters the outputs they produce on deterministic
    probes.  This is still a calibration approximation (it cannot prove
    equivalence on every hidden state), so the measured within-group error is
    returned in ``functional_metrics`` and is written to the manifest.
    """
    source_experts = _source_expert_count(reader)
    if groups_file:
        payload = json.loads(Path(groups_file).read_text(encoding="utf-8"))
        raw_plans = payload.get("groups", payload)
        raw_metrics = payload.get("functional_metrics", {}) if isinstance(payload, dict) else {}
        plans: dict[int, list[np.ndarray]] = {}
        if not isinstance(raw_plans, dict):
            raise ValueError("groups-file 必须是 layer -> groups 的 JSON 对象")
        for key, raw_groups in raw_plans.items():
            layer = int(key)
            if not isinstance(raw_groups, list) or len(raw_groups) != target_experts:
                raise ValueError(f"groups-file 第 {layer} 层目标专家数不匹配")
            groups = [np.asarray(group, dtype=np.int32) for group in raw_groups]
            if any(group.ndim != 1 or len(group) == 0 for group in groups):
                raise ValueError(f"groups-file 第 {layer} 层有空组或非法组")
            flat = np.concatenate(groups)
            if len(flat) != source_experts or not np.array_equal(np.sort(flat), np.arange(source_experts, dtype=np.int32)):
                raise ValueError(f"groups-file 第 {layer} 层没有覆盖 0..{source_experts - 1} 且每个只出现一次")
            plans[layer] = groups
            if functional_metrics is not None and isinstance(raw_metrics, dict) and str(layer) in raw_metrics:
                functional_metrics[layer] = raw_metrics[str(layer)]
        if not plans:
            raise ValueError("groups-file 为空")
        return plans
    contiguous = [
        np.arange(i * (source_experts // target_experts), (i + 1) * (source_experts // target_experts), dtype=np.int32)
        for i in range(target_experts)
    ]
    plans: dict[int, list[np.ndarray]] = {}
    for tensor in reader.tensors:
        if not _is_router_tensor(tensor.name):
            continue
        layer = _layer_number(tensor.name)
        if layer is None:
            continue
        if grouping == "contiguous":
            plans[layer] = [group.copy() for group in contiguous]
        elif grouping == "router-kmeans":
            rows = tensor.data.astype(np.float32, copy=False)
            groups = _kmeans_groups(rows, target_experts, seed=layer)
            # Put the router-medoid first in every group.  The ``medoid``
            # merge mode can then preserve one complete trained FFN instead
            # of averaging incompatible nonlinear gate/up/down functions.
            for group in groups:
                center = rows[group].mean(axis=0)
                distances = np.sum((rows[group] - center) ** 2, axis=1)
                order = np.argsort(distances, kind="stable")
                group[:] = group[order]
            plans[layer] = groups
        elif grouping == "functional-kmeans":
            signatures = _functional_signatures(
                reader,
                layer,
                tensor,
                probes=signature_probes,
            )
            groups = _kmeans_groups(signatures, target_experts, seed=layer)
            errors: list[float] = []
            for group in groups:
                center = signatures[group].mean(axis=0, dtype=np.float32)
                # The signatures are unit-normalized.  Mean squared error is
                # therefore a dimensionless function-distance proxy.
                errors.append(float(np.mean((signatures[group] - center) ** 2)))
                distances = np.sum((signatures[group] - center) ** 2, axis=1)
                group[:] = group[np.argsort(distances, kind="stable")]
            if functional_metrics is not None:
                functional_metrics[layer] = {
                    "probe_count": int(signature_probes),
                    "mean_group_mse": float(np.mean(errors)) if errors else 0.0,
                    "max_group_mse": float(np.max(errors)) if errors else 0.0,
                    "group_mse": errors,
                }
            plans[layer] = groups
        else:
            raise ValueError(f"未知 grouping: {grouping}")
    if not plans:
        raise ValueError("输入 GGUF 没找到任何 ffn_gate_inp router")
    return plans


def _source_expert_count(reader: GGUFReader) -> int:
    value = int(_field_value(reader, "qwen35moe.expert_count", 0))
    if value <= 0:
        raise ValueError("输入 GGUF 没有有效的 qwen35moe.expert_count")
    return value


def _source_active_count(reader: GGUFReader) -> int:
    return int(_field_value(reader, "qwen35moe.expert_used_count", 1))


def _copy_metadata(
    reader: GGUFReader,
    writer: GGUFWriter,
    *,
    target_experts: int,
    target_active: int,
    source_name: str,
    merge_mode: str,
    expert_quant: GGMLQuantizationType,
    grouping: str,
    router_merge: str,
    layout: str,
    source_experts: int,
) -> None:
    """Copy metadata while replacing the fields invalidated by surgery."""
    replaced = {
        "general.architecture",
        "general.name",
        "general.basename",
        "general.size_label",
        "general.file_type",
        "qwen35moe.expert_count",
        "qwen35moe.expert_used_count",
    }
    removed_prefixes = (
        "quantize.imatrix.",
    )

    for key, field in reader.fields.items():
        # GGUF.version/tensor_count/kv_count are synthesized by the file
        # header and must never be copied back as ordinary KV pairs.
        if key.startswith("GGUF.") or key in replaced or any(key.startswith(prefix) for prefix in removed_prefixes):
            continue
        # GGUFWriter already inserts general.architecture from `arch=`.
        if key == "general.architecture":
            continue
        if not field.types:
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), value_type, sub_type=sub_type)

    layout_tag = "Shared" if layout == "shared-router" else "Compact"
    writer.add_string("general.name", f"{source_name}-{layout_tag}-E{target_experts}")
    writer.add_string("general.basename", f"{source_name}-{layout_tag}-E{target_experts}")
    writer.add_string("general.size_label", f"{layout.lower()}-e{target_experts}")
    # The original mixed-quantization file type no longer describes a file
    # containing newly generated F16 expert tensors.  Omitting it is legal,
    # but an explicit unknown value prevents clients from mistaking this
    # candidate for the source APEX quantization.
    writer.add_uint32("general.file_type", 0)

    count_type = _field_type(reader, "qwen35moe.expert_count")
    active_type = _field_type(reader, "qwen35moe.expert_used_count")
    logical_experts = source_experts if layout == "shared-router" else target_experts
    logical_active = _source_active_count(reader) if layout == "shared-router" else target_active
    writer.add_key_value(
        "qwen35moe.expert_count",
        logical_experts,
        count_type[0] if count_type else GGUFValueType.UINT32,
        sub_type=count_type[1] if count_type else None,
    )
    writer.add_key_value(
        "qwen35moe.expert_used_count",
        logical_active,
        active_type[0] if active_type else GGUFValueType.UINT32,
        sub_type=active_type[1] if active_type else None,
    )
    writer.add_string("nex.converter.version", "nex-moe-converter-v0.2")
    writer.add_string("nex.converter.source", str(source_name))
    writer.add_string("nex.converter.merge", merge_mode)
    writer.add_string("nex.converter.expert_quant", expert_quant.name)
    writer.add_string("nex.converter.grouping", grouping)
    writer.add_string("nex.converter.router_merge", router_merge)
    writer.add_string("nex.converter.layout", layout)
    if layout == "shared-router":
        writer.add_uint32("nex.expert_storage_count", target_experts)
        writer.add_string(
            "nex.expert_layout_warning",
            "logical router count is preserved; expert tensors use per-layer storage maps and require Nex-aware llama.cpp",
        )
    writer.add_string(
        "nex.converter.warning",
        "expert weights were merged; run teacher/student regression before production",
    )


def _merge_expert_tensor(
    tensor: Any,
    *,
    target_experts: int,
    expert_quant: GGMLQuantizationType,
    merge_mode: str,
    groups: list[np.ndarray],
) -> tuple[np.ndarray, GGMLQuantizationType]:
    """Merge one [expert, rows, columns] raw tensor in bounded memory."""
    source_experts = int(tensor.shape[-1])
    if source_experts <= 0 or len(groups) != target_experts:
        raise ValueError(
            f"专家数 {source_experts} 与目标分组 {target_experts} 不匹配"
        )
    raw = tensor.data
    # ReaderTensor.data is laid out with the expert dimension first.
    # The last axis is the quantized byte row for quantized tensors.
    merged_parts: list[np.ndarray] = []

    if tensor.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
        source = raw.astype(np.float32, copy=False)
        for out_idx in range(target_experts):
            part = source[groups[out_idx]]
            if merge_mode == "mean":
                merged_parts.append(part.mean(axis=0, dtype=np.float32))
            elif merge_mode in ("medoid", "select"):
                merged_parts.append(part[0].astype(np.float32, copy=False))
            elif merge_mode == "maxabs":
                abs_part = np.abs(part)
                winner = np.argmax(abs_part, axis=0)
                merged_parts.append(np.take_along_axis(part, winner[None, ...], axis=0)[0])
            else:
                raise ValueError(f"不支持 merge mode: {merge_mode}")
    else:
        for out_idx in range(target_experts):
            if merge_mode in ("medoid", "select"):
                # Decode only the selected trained expert.  The grouped
                # average path decodes all members, but medoid is intended
                # to be a cheap, conservative conversion as well.
                member = int(groups[out_idx][0])
                decoded = dequantize(raw[member : member + 1], tensor.tensor_type)
                merged_parts.append(decoded[0])
                continue
            part = raw[groups[out_idx]]
            decoded = dequantize(part, tensor.tensor_type)
            if merge_mode == "mean":
                merged_parts.append(decoded.mean(axis=0, dtype=np.float32))
            elif merge_mode in ("medoid", "select"):
                merged_parts.append(decoded[0])
            elif merge_mode == "maxabs":
                abs_part = np.abs(decoded)
                winner = np.argmax(abs_part, axis=0)
                merged_parts.append(np.take_along_axis(decoded, winner[None, ...], axis=0)[0])
            else:
                raise ValueError(f"不支持 merge mode: {merge_mode}")

    merged = np.stack(merged_parts, axis=0).astype(np.float32, copy=False)
    if expert_quant == GGMLQuantizationType.F16:
        return merged.astype(np.float16), GGMLQuantizationType.F16
    encoded = quantize(merged, expert_quant)
    return encoded, expert_quant


def _fit_router_scale(
    source: np.ndarray,
    groups: list[np.ndarray],
) -> float:
    """Fit one temperature for a grouped router.

    The original gate is a linear map followed by softmax and top-k.  When
    several source experts are represented by one target expert, the ideal
    group score is approximately ``logsumexp(source_scores[group])``.  That
    function is not linear in the hidden state, so no exact row can exist in
    the standard qwen35moe format.  We nevertheless fit the best *linear
    temperature* for the group mean on deterministic probes made from the
    original router rows.  Centering removes the irrelevant common softmax
    offset and makes the fit target ranking/temperature rather than a bias
    that the architecture cannot represent.

    This is deliberately small and deterministic: it uses a 256x256 score
    matrix and never touches the multi-gigabyte expert tensors.
    """
    if source.ndim != 2 or not groups:
        return 1.0
    # Router rows themselves are useful probes because they span the learned
    # directions and are available even when no calibration corpus is given.
    probes = source.astype(np.float32, copy=False)
    norms = np.linalg.norm(probes, axis=1, keepdims=True)
    probes = probes / np.maximum(norms, 1e-8)
    scores = source.astype(np.float32, copy=False) @ probes.T
    target = np.stack(
        [np.logaddexp.reduce(scores[group], axis=0) for group in groups], axis=0
    )
    means = np.stack([source[group].mean(axis=0, dtype=np.float32) for group in groups], axis=0)
    base = means @ probes.T
    target -= target.mean(axis=0, keepdims=True)
    base -= base.mean(axis=0, keepdims=True)

    best_scale = 1.0
    best_error = float("inf")
    # A narrow grid is sufficient: group sizes are equal and the fit is only
    # correcting router temperature, not inventing a nonlinear router.
    for scale in np.asarray(
        [0.35, 0.5, 0.65, 0.8, 0.95, 1.0, 1.1, 1.25, 1.5, 1.8, 2.2, 2.7],
        dtype=np.float32,
    ):
        error = float(np.mean((target - float(scale) * base) ** 2))
        if error < best_error:
            best_error = error
            best_scale = float(scale)
    return best_scale


def _merge_router(
    tensor: Any,
    *,
    target_experts: int,
    merge_mode: str,
    groups: list[np.ndarray],
    router_merge: str,
) -> np.ndarray:
    """Merge router rows using the same expert grouping as the FFN weights."""
    source_experts = int(tensor.shape[-1])
    if source_experts <= 0 or len(groups) != target_experts:
        raise ValueError(f"router 专家数 {source_experts} 与分组 {target_experts} 不匹配")
    # F32 router raw layout is [expert, hidden].
    source = tensor.data.astype(np.float32, copy=False)
    rows: list[np.ndarray] = []
    fitted_scale = _fit_router_scale(source, groups) if router_merge == "fit-scale" else 1.0
    for out_idx in range(target_experts):
        part = source[groups[out_idx]]
        if router_merge == "fit-scale":
            rows.append(part.mean(axis=0, dtype=np.float32) * fitted_scale)
        elif router_merge == "representative":
            rows.append(part[0])
        elif router_merge == "mean":
            rows.append(part.mean(axis=0, dtype=np.float32))
        elif router_merge == "maxabs":
            abs_part = np.abs(part)
            winner = np.argmax(abs_part, axis=0)
            rows.append(np.take_along_axis(part, winner[None, ...], axis=0)[0])
        elif merge_mode in ("medoid", "select"):
            rows.append(part[0])
        else:
            raise ValueError(f"不支持 router merge mode: {router_merge}")
    return np.stack(rows, axis=0).astype(np.float32, copy=False)


def _estimate(reader: GGUFReader, target_experts: int, expert_quant: GGMLQuantizationType) -> dict[str, Any]:
    source_experts = _source_expert_count(reader)
    if target_experts <= 0 or target_experts > source_experts:
        raise ValueError("目标专家数必须在 1..source_experts 范围内")
    total_before = 0
    total_after = 0
    for tensor in reader.tensors:
        if _is_expert_tensor(tensor.name):
            total_before += int(tensor.n_bytes)
            # Quantized output keeps the first two logical axes and shrinks expert axis.
            logical = list(map(int, tensor.shape))
            logical[-1] = target_experts
            # Raw layout is reversed; calculate bytes from element count and type size.
            n_elements = math.prod(logical)
            qk, type_size = gguf.constants.GGML_QUANT_SIZES[expert_quant]
            total_after += n_elements * type_size // qk
        else:
            total_before += int(tensor.n_bytes)
            total_after += int(tensor.n_bytes)
    return {
        "source_experts": source_experts,
        "target_experts": target_experts,
        "source_active": _source_active_count(reader),
        "estimated_before_bytes": total_before,
        "estimated_after_bytes": total_after,
        "estimated_reduction": 1.0 - (total_after / total_before),
        "expert_quant": expert_quant.name,
    }


def _expert_output_shape(
    tensor: Any,
    *,
    target_experts: int,
    expert_quant: GGMLQuantizationType,
) -> tuple[tuple[int, ...], np.dtype[Any], int]:
    """Return raw on-disk shape/dtype/bytes without decoding the tensor."""
    logical = list(map(int, tensor.shape))
    logical[-1] = target_experts
    raw_shape = tuple(reversed(logical))
    if expert_quant in (GGMLQuantizationType.F16, GGMLQuantizationType.F32):
        dtype = np.dtype(np.float16 if expert_quant == GGMLQuantizationType.F16 else np.float32)
        return raw_shape, dtype, math.prod(raw_shape) * dtype.itemsize
    byte_shape = quant_shape_to_byte_shape(raw_shape, expert_quant)
    return byte_shape, np.dtype(np.uint8), math.prod(byte_shape)


def _validate_output(
    path: Path,
    *,
    target_experts: int,
    target_active: int,
    source_tensor_count: int,
    layout: str,
    source_experts: int,
    source_layer_count: int,
) -> None:
    """Reject truncated or metadata-only outputs before publishing them."""
    check = GGUFReader(str(path), "r")
    try:
        if len(check.tensors) != source_tensor_count:
            raise RuntimeError(f"输出 tensor 数量异常：{len(check.tensors)} != {source_tensor_count}")
        expected_experts = source_experts if layout == "shared-router" else target_experts
        if int(_field_value(check, "qwen35moe.expert_count", -1)) != expected_experts:
            raise RuntimeError("输出 expert_count 没有按计划更新")
        expected_active = _source_active_count(check) if layout == "shared-router" else target_active
        if int(_field_value(check, "qwen35moe.expert_used_count", -1)) != expected_active:
            raise RuntimeError("输出 expert_used_count 没有按计划更新")
        experts = [t for t in check.tensors if _is_expert_tensor(t.name)]
        if not experts or any(int(t.shape[-1]) != target_experts for t in experts):
            raise RuntimeError("输出专家张量的 expert 维度不一致")
        routers = [t for t in check.tensors if _is_router_tensor(t.name)]
        expected_router = source_experts if layout == "shared-router" else target_experts
        if not routers or any(int(t.shape[-1]) != expected_router for t in routers):
            raise RuntimeError("输出 router 张量的 expert 维度不一致")
        if layout == "shared-router":
            maps = [t for t in check.tensors if t.name.endswith(".ffn_expert_map.weight")]
            if len(maps) != source_layer_count:
                raise RuntimeError(f"输出专家映射数量异常：{len(maps)} != {source_layer_count}")
            if any(int(t.shape[-1]) != source_experts for t in maps):
                raise RuntimeError("输出专家映射长度不等于逻辑专家数")
    finally:
        # GGUFReader uses a NumPy memmap and has no public close() method.
        # Drop the reference before the caller tries to atomically rename or
        # remove the temporary file on Windows.
        del check


def convert(args: argparse.Namespace) -> dict[str, Any]:
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(str(input_path), "r")
    arch = _field_value(reader, "general.architecture", "qwen35moe")
    if arch != "qwen35moe":
        raise ValueError(f"当前转换器只处理 qwen35moe，输入是 {arch!r}")

    source_experts = _source_expert_count(reader)
    layout = args.layout
    # Equal-size built-in grouping needs a divisor.  An explicit calibrated
    # groups file may intentionally use unequal groups and bypass that rule.
    if args.experts <= 0 or args.experts > source_experts or (not args.groups_file and source_experts % args.experts):
        raise ValueError(f"目标专家数必须是 {source_experts} 的正整数因子，或配合 --groups-file 使用不等大小分组")
    if layout == "shared-router":
        if args.active_experts is not None and int(args.active_experts) != _source_active_count(reader):
            raise ValueError("shared-router 必须保留原 router 的 active_experts；先不要改变 top-k")
        target_active = _source_active_count(reader)
    elif args.active_experts is None:
        # Preserve the original compute budget by default.  Scaling 8-of-256
        # to 1-of-32 would make the candidate much cheaper, but it also drops
        # the number of independent expert functions by 8x.  That is a
        # separate ablation and must be requested explicitly.
        target_active = min(_source_active_count(reader), args.experts)
    else:
        target_active = int(args.active_experts)
    if target_active <= 0 or target_active > (source_experts if layout == "shared-router" else args.experts):
        raise ValueError("active_experts 超出逻辑专家数")

    expert_quant = _qtype(args.expert_quant)
    if expert_quant not in (GGMLQuantizationType.F16, GGMLQuantizationType.F32):
        # gguf-py in this checkout can decode these types but cannot encode
        # them.  Fail before touching the output instead of half-writing a
        # many-gigabyte file and only then raising NotImplementedError.
        try:
            quantize(np.zeros((1, 256), dtype=np.float32), expert_quant)
        except NotImplementedError as exc:
            raise RuntimeError(
                f"本 Python 转换器不能直接编码 {expert_quant.name}。"
                "请先使用 --expert-quant F16 生成真实合并权重，再用"
                " llama-quantize 从 F16 候选重新量化；不要对原始 APEX 文件二次量化。"
            ) from exc
    grouping = args.grouping
    estimate = _estimate(reader, args.experts, expert_quant)
    estimate.update({
        "active_experts": target_active,
        "grouping": grouping,
        "router_merge": args.router_merge,
        "layout": layout,
        "input": str(input_path),
        "output": str(output_path),
    })
    if args.dry_run:
        print(json.dumps(estimate, ensure_ascii=False, indent=2))
        return estimate

    if output_path.exists() and not args.force:
        raise FileExistsError(f"输出已存在：{output_path}；加 --force 才覆盖")

    source_name = str(_field_value(reader, "general.basename", "Nex-N2.5-mini"))
    functional_metrics: dict[int, dict[str, Any]] = {}
    group_plans = _build_group_plans(
        reader,
        target_experts=args.experts,
        grouping=grouping,
        signature_probes=args.signature_probes,
        functional_metrics=functional_metrics,
        groups_file=args.groups_file,
    )
    plan_manifest = {
        str(layer): [group.tolist() for group in groups]
        for layer, groups in group_plans.items()
    }
    partial_path = output_path.with_suffix(output_path.suffix + ".partial")
    if partial_path.exists():
        partial_path.unlink()
    writer = GGUFWriter(str(partial_path), arch=arch, endianess=reader.endianess)
    _copy_metadata(
        reader,
        writer,
        target_experts=args.experts,
        target_active=target_active,
        source_name=source_name,
        merge_mode=args.merge,
        expert_quant=expert_quant,
        grouping=grouping,
        router_merge=args.router_merge,
        layout=layout,
        source_experts=source_experts,
    )

    # Register output tensor metadata first; GGUF requires all tensor infos before data.
    for tensor in reader.tensors:
        if _is_expert_tensor(tensor.name):
            layer = _layer_number(tensor.name)
            if layer is None or layer not in group_plans:
                raise ValueError(f"无法为专家 tensor 找到 router 分组：{tensor.name}")
            shape, dtype, nbytes = _expert_output_shape(
                tensor, target_experts=args.experts, expert_quant=expert_quant
            )
            writer.add_tensor_info(tensor.name, shape, dtype, nbytes, raw_dtype=expert_quant)
        elif _is_router_tensor(tensor.name):
            if layout == "shared-router":
                shape = tensor.data.shape
            else:
                shape = (args.experts, *tensor.data.shape[1:])
            writer.add_tensor_info(tensor.name, shape, np.dtype(np.float32), math.prod(shape) * 4, raw_dtype=GGMLQuantizationType.F32)
        else:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes, tensor.tensor_type)

    # Shared-router layout keeps the original 256-way router and adds one
    # small per-layer integer map from logical expert id to the compact
    # physical expert bank.  These maps are real tensors so the runtime can
    # use them in the same graph as the converted weights.
    map_arrays: dict[int, np.ndarray] = {}
    if layout == "shared-router":
        for layer, groups in sorted(group_plans.items()):
            mapping = np.empty(source_experts, dtype=np.int32)
            for physical, group in enumerate(groups):
                mapping[group] = physical
            if np.any(mapping < 0) or np.any(mapping >= args.experts):
                raise RuntimeError(f"第 {layer} 层专家映射越界")
            map_arrays[layer] = mapping
            writer.add_tensor_info(
                f"blk.{layer}.ffn_expert_map.weight",
                mapping.shape,
                mapping.dtype,
                mapping.nbytes,
                raw_dtype=GGMLQuantizationType.I32,
            )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    started = time.time()
    try:
        for idx, tensor in enumerate(reader.tensors, 1):
            layer = _layer_number(tensor.name)
            if _is_expert_tensor(tensor.name):
                if layer is None or layer not in group_plans:
                    raise ValueError(f"无法为专家 tensor 找到 router 分组：{tensor.name}")
                data, qtype = _merge_expert_tensor(
                    tensor,
                    target_experts=args.experts,
                    expert_quant=expert_quant,
                    merge_mode=args.merge,
                    groups=group_plans[layer],
                )
            elif _is_router_tensor(tensor.name):
                if layer is None or layer not in group_plans:
                    raise ValueError(f"无法为 router tensor 找到分组：{tensor.name}")
                if layout == "shared-router":
                    # Keep the original router exactly.  Only the expert
                    # function bank is compacted; route decisions remain in
                    # the source 256-dimensional space.
                    data = tensor.data
                else:
                    data = _merge_router(
                        tensor,
                        target_experts=args.experts,
                        merge_mode=args.merge,
                        groups=group_plans[layer],
                        router_merge=args.router_merge,
                    )
            else:
                data = tensor.data
            writer.write_tensor_data(data, tensor_endianess=reader.endianess)
            if idx % 25 == 0 or idx == len(reader.tensors):
                elapsed = max(0.001, time.time() - started)
                print(f"[{idx}/{len(reader.tensors)}] {tensor.name}  {elapsed:.1f}s", flush=True)
        if layout == "shared-router":
            for layer, mapping in sorted(map_arrays.items()):
                writer.write_tensor_data(mapping, tensor_endianess=reader.endianess)
                print(f"[map {layer + 1}/{len(map_arrays)}] blk.{layer}.ffn_expert_map.weight", flush=True)
        writer.close()
        _validate_output(
            partial_path,
            target_experts=args.experts,
            target_active=target_active,
            source_tensor_count=len(reader.tensors) + len(map_arrays),
            layout=layout,
            source_experts=source_experts,
            source_layer_count=len(map_arrays),
        )
        if output_path.exists():
            output_path.unlink()
        partial_path.replace(output_path)
    except BaseException:
        writer.close()
        if partial_path.exists():
            partial_path.unlink()
        raise

    estimate["elapsed_seconds"] = time.time() - started
    estimate["output_bytes"] = output_path.stat().st_size
    estimate["group_plan"] = plan_manifest
    if functional_metrics:
        estimate["functional_metrics"] = {str(k): v for k, v in functional_metrics.items()}
    manifest = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest.write_text(json.dumps(estimate, ensure_ascii=False, indent=2), encoding="utf-8")
    output_path.with_suffix(output_path.suffix + ".groups.json").write_text(
        json.dumps(plan_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(estimate, ensure_ascii=False, indent=2))
    return estimate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nex qwen35moe 真正权重改装：重写专家函数库与路由布局")
    parser.add_argument("--input", required=True, help="源 Nex qwen35moe GGUF")
    parser.add_argument("--output", required=True, help="输出 Compact GGUF")
    parser.add_argument("--experts", type=int, default=32, help="目标专家数，例如 32/16/8")
    parser.add_argument("--active-experts", type=int, default=None, help="每 token 激活专家数；默认保留源模型的 8（仅显式指定时才降到 2/1）")
    parser.add_argument(
        "--merge",
        choices=["mean", "medoid", "select", "maxabs"],
        default="select",
        help="专家改装方法；select/medoid 保留每组一个真实专家函数；mean 仅用于消融",
    )
    parser.add_argument(
        "--router-merge",
        choices=["fit-scale", "representative", "mean", "maxabs"],
        default="fit-scale",
        help="router 行的重构方法；fit-scale 拟合组内 log-sum-exp 的线性近似",
    )
    parser.add_argument("--expert-quant", choices=["Q3_K", "Q4_K", "F16", "F32"], default="F16", help="新专家张量类型；Q3/Q4 需后续用 llama-quantize")
    parser.add_argument(
        "--grouping",
        choices=["router-kmeans", "functional-kmeans", "contiguous"],
        default="router-kmeans",
        help="专家分组；functional-kmeans 按真实 SwiGLU 输出函数聚类，耗时和内存更高",
    )
    parser.add_argument(
        "--signature-probes",
        type=int,
        default=4,
        help="functional-kmeans 使用的确定性 hidden probes 数量（默认 4）",
    )
    parser.add_argument(
        "--groups-file",
        default=None,
        help="可选：使用真实校准 hidden 生成的显式 layer->groups JSON，跳过 router/内置 probe 分组",
    )
    parser.add_argument(
        "--layout",
        choices=["reduced-router", "shared-router"],
        default="reduced-router",
        help="reduced-router 合并路由维度；shared-router 保留原 256 路由并用映射索引紧凑专家库（需 Nex-aware llama.cpp）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只估算体积和检查结构，不读取权重写文件")
    parser.add_argument("--force", action="store_true", help="允许覆盖输出文件")
    return parser.parse_args()


if __name__ == "__main__":
    convert(parse_args())
