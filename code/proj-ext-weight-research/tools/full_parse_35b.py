# Psi-lang: COMPLETE 35B parse — every component's weights + function, to replicate capability.
# Stage 1: attention heads functional map (what each head computes).
# Runs the 35B via llama-server, captures per-head attention patterns on probe sequences.
import os, json, urllib.request
import numpy as np
API = "http://localhost:8097/v1/chat/completions"
OUT = r"C:\权重研究\full_parse"; os.makedirs(OUT, exist_ok=True)

# NOTE: llama-server OpenAI API doesn't expose per-head attention.
# For functional head analysis we need hidden states -> use transformers on a loadable model.
# 35B too big for transformers here; we parse WEIGHTS structurally + use 9B for functional probes.
# This script documents the parse plan + does weight-level structural parse of all components.

import sys
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF1 = r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"


def main():
    r = GGUFReader(GGUF1)
    T = {t.name: t for t in r.tensors}
    n_layer = 41
    report = {"layers": []}
    for il in range(n_layer):
        p = f"blk.{il}."
        is_gdn = (p + "ssm_a") in T
        is_attn = (p + "attn_q.weight") in T
        entry = dict(layer=il, type="GDN" if is_gdn else ("attn" if is_attn else "?"))
        # MoE router: expert routing weights
        if (p + "ffn_gate_inp.weight") in T:
            t = T[p + "ffn_gate_inp.weight"]
            gw = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(2048, 256)
            entry["router_norm_mean"] = round(float(np.linalg.norm(gw, axis=0).mean()), 3)
        report["layers"].append(entry)
    gdn_layers = [e["layer"] for e in report["layers"] if e["type"] == "GDN"]
    attn_layers = [e["layer"] for e in report["layers"] if e["type"] == "attn"]
    report["gdn_layers"] = gdn_layers
    report["attn_layers"] = attn_layers
    print(f"GDN layers ({len(gdn_layers)}): {gdn_layers}")
    print(f"Attention layers ({len(attn_layers)}): {attn_layers}")
    json.dump(report, open(f"{OUT}/layer_map.json", "w"), indent=1)
    print("layer map saved")


if __name__ == "__main__":
    main()