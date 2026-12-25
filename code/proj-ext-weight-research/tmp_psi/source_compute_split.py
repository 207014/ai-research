"""源35B每token算力拆分:知识(路由专家+共享专家) vs 变换(GDN/注意力/超连接)。
用于回答「把知识外存后能力是否保留、算力能省多少」。"""
import json
import time
from pathlib import Path

import numpy as np

STARTED = time.time()
WT = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
ACTIVE_EXPERTS = 8


def size(layer, name):
    path = WT / f"blk_{layer}_{name}.npy"
    if not path.exists():
        return 0
    array = np.load(path, mmap_mode="r")
    return int(np.prod(array.shape))


def is_attention(layer):
    return layer % 4 == 3


per_layer = {}
for layer in range(40):
    routed = sum(size(layer, f"ffn_{name}_exps_weight") // 256 * ACTIVE_EXPERTS
                 for name in ("gate", "up", "down"))
    shared = sum(size(layer, f"ffn_{name}_shexp_weight") for name in ("gate", "up", "down"))
    if is_attention(layer):
        mixer = sum(size(layer, name) for name in ("attn_q_weight", "attn_k_weight", "attn_v_weight",
                                                  "attn_output_weight"))
    else:
        mixer = sum(size(layer, name) for name in ("attn_qkv_gate_weight", "ssm_beta_alpha_weight",
                                                  "ssm_out_weight"))
    hyper = sum(size(layer, name) for name in ("hc_attn_down_inject_weight", "hc_attn_up_weight",
                                               "hc_ffn_down_inject_weight", "hc_ffn_up_weight"))
    per_layer[layer] = {"knowledge": routed + shared, "transform": mixer + hyper,
                        "kind": "attention" if is_attention(layer) else "gdn"}

knowledge = sum(row["knowledge"] for row in per_layer.values())
transform = sum(row["transform"] for row in per_layer.values())
total = knowledge + transform
summary = {
    "question": "How much of the source's per-token compute is knowledge (experts) versus transformation?",
    "active_experts_per_token": ACTIVE_EXPERTS,
    "knowledge_params_per_token": knowledge,
    "transform_params_per_token": transform,
    "total_params_per_token": total,
    "knowledge_share": knowledge / total,
    "transform_share": transform / total,
    "compute_if_knowledge_fully_externalised": transform / total,
    "note": "Per-token multiply-accumulate counts from the extracted weight shapes: routed experts counted "
            "at 8 of 256 active, shared expert always active, mixer and hyper-connection matrices always "
            "active. Externalising knowledge to sparse memory removes the expert matmuls but not the "
            "transformation, so this share is the ceiling on compute saved by externalisation alone.",
}
out = Path(r"C:\权重研究\reverse_35b\evidence_repair_20261206\source_compute_split.json")
with out.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out} {time.time() - STARTED:.0f}s", flush=True)
