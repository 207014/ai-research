# Ψ-lang WEIGHT-PRIMITIVE COMPILER: primitives GENERATE weights, compose to WRITE a full model.
# NOT architecture description. Each primitive = weight-generator. spec -> compose -> model weights.
# Like code primitives compose into programs, weight primitives compose into a model.
import os, math, json
import torch
import torch.nn as nn
import torch.nn.functional as F
OUT = r"C:\权重研究\psi_compiler_real"; os.makedirs(OUT, exist_ok=True)

# ===== 权重原语：每个 GENERATE 权重（可写、可组合）=====
# 原语 = (参数spec) -> 权重张量集合。组合 = 把原语权重装进模型。

def prim_embedding(vocab, d, init="geometry"):
    """生成嵌入权重 [vocab, d]。init=geometry(设计语义)/random/trainable"""
    W = torch.randn(vocab, d) * 0.02
    return {"emb.weight": W}

def prim_attn(d, n_head, n_kv, dk, dv):
    """生成注意力权重 Q/K/V/O（GQA）"""
    return {
        "attn_q.weight": torch.randn(n_head*dk, d)*0.02,
        "attn_k.weight": torch.randn(n_kv*dk, d)*0.02,
        "attn_v.weight": torch.randn(n_kv*dv, d)*0.02,
        "attn_output.weight": torch.randn(d, n_head*dv)*0.02,
    }

def prim_gdn(d, groups, state, conv_k=4):
    """生成 GDN 快权重层权重（delta规则）"""
    return {
        "attn_qkv_gate.weight": torch.randn(d*6, d)*0.02,
        "ssm_conv1d.weight": torch.randn(conv_k, d*4)*0.02,
        "ssm_a": torch.zeros(groups),           # decay（可设多时间尺度）
        "ssm_beta_alpha.weight": torch.randn(d, groups*2)*0.02,
        "ssm_dt.bias": torch.zeros(groups),
        "ssm_norm.weight": torch.ones(state),
        "ssm_out.weight": torch.randn(d, d*2)*0.02,
    }

def prim_moe(d, n_exp, n_active, ff):
    """生成 MoE 权重：路由 + n_exp 专家 + 共享专家"""
    return {
        "ffn_gate_inp.weight": torch.randn(n_exp, d)*0.02,        # 路由
        "ffn_gate_exps.weight": torch.randn(n_exp, ff, d)*0.02,   # 专家gate
        "ffn_up_exps.weight": torch.randn(n_exp, ff, d)*0.02,
        "ffn_down_exps.weight": torch.randn(n_exp, d, ff)*0.02,
        "ffn_gate_shexp.weight": torch.randn(ff, d)*0.02,         # 共享专家
        "ffn_up_shexp.weight": torch.randn(ff, d)*0.02,
        "ffn_down_shexp.weight": torch.randn(d, ff)*0.02,
    }

def prim_engram(table_size, dim):
    """生成 Engram n-gram 记忆表权重"""
    return {"per_layer_token_embd.weight": torch.randn(table_size, dim)*0.02}

def prim_hyperconnect(d, branches, low_rank):
    """生成超连接权重（多分支门控）"""
    hc_dim = d*branches
    return {
        "hc_attn_norm.weight": torch.ones(d, branches),
        "hc_attn_up.weight": torch.randn(hc_dim, low_rank)*0.02,
        "hc_attn_down_inject.weight": torch.randn(low_rank+branches, hc_dim)*0.02,
        "hc_ffn_norm.weight": torch.ones(d, branches),
        "hc_ffn_up.weight": torch.randn(hc_dim, low_rank)*0.02,
        "hc_ffn_down_inject.weight": torch.randn(low_rank+branches, hc_dim)*0.02,
    }

def prim_ffn(d, ff):
    """生成普通 FFN 权重"""
    return {"ffn_gate.weight": torch.randn(ff,d)*0.02,
            "ffn_up.weight": torch.randn(ff,d)*0.02,
            "ffn_down.weight": torch.randn(d,ff)*0.02}

def prim_readout(vocab, d):
    return {"output.weight": torch.randn(vocab, d)*0.02}

PRIMITIVES = {
    "embedding": prim_embedding, "attn": prim_attn, "gdn": prim_gdn,
    "moe": prim_moe, "engram": prim_engram, "hyperconnect": prim_hyperconnect,
    "ffn": prim_ffn, "readout": prim_readout,
}

# ===== 编译器：spec（原语组合）-> 完整模型权重 =====
def compile_model(spec):
    """spec = 原语组合描述 -> 生成整套模型权重（可训练）"""
    weights = {}
    weights.update(prim_embedding(spec["vocab"], spec["d"]))
    for il in range(spec["n_layer"]):
        p = f"blk.{il}."
        kind = spec["pattern"][il]
        if kind == "G":
            w = prim_gdn(spec["d"], spec["groups"], spec["state"])
        else:
            w = prim_attn(spec["d"], spec["n_head"], spec["n_kv"], spec["dk"], spec["dv"])
        weights.update({p+k: v for k,v in w.items()})
        weights.update({p+k: v for k,v in prim_hyperconnect(spec["d"], spec["branches"], spec["low_rank"]).items()})
        if spec.get("moe"):
            weights.update({p+k: v for k,v in prim_moe(spec["d"], spec["n_exp"], spec["n_active"], spec["ff"]).items()})
        else:
            weights.update({p+k: v for k,v in prim_ffn(spec["d"], spec["ff"]).items()})
    weights.update(prim_readout(spec["vocab"], spec["d"]))
    return weights

def load_real_weights(gguf_path):
    """提取真实模型(35B)权重 -> Ψ-lang 原语权重集（可训练写出）。复刻能力的关键。"""
    import sys
    sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(gguf_path)
    weights = {}
    for t in r.tensors:
        try:
            w = dequantize(t.data, t.tensor_type).astype("float32")
            weights[t.name] = torch.from_numpy(w.copy())
        except Exception:
            pass
    return weights

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "real35b":
        # 逐张量提取35B真实权重存盘（不累积内存，防OOM）；断点续传：已存在的跳过
        import sys as _s
        _s.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
        from gguf import GGUFReader
        from gguf.quants import dequantize
        import numpy as np
        wdir = f"{OUT}/qwen4_35b_tensors"; os.makedirs(wdir, exist_ok=True)
        r = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        n=0; total=0; skipped=0
        for t in r.tensors:
            fp = f"{wdir}/{t.name.replace('.','_')}.npy"
            if os.path.exists(fp):
                skipped += 1; continue
            try:
                w = dequantize(t.data, t.tensor_type).astype("float32")
                np.save(fp, w)
                total += w.size; n+=1
                del w
                if n%50==0: print(f"  {n} tensors, {total/1e9:.2f}B params", flush=True)
            except Exception as e:
                print(f"  skip {t.name}: {str(e)[:40]}")
        print(f"shard1: 新写{n} 跳过{skipped} -> {wdir}", flush=True)
        # shard2 = Engram 160M x 128 IQ4_NL：整块反量化会OOM，按行分块 -> fp16 memmap 落D盘
        eng_dir = r"D:\qwen4_35b_engram"; os.makedirs(eng_dir, exist_ok=True)
        eng_fp = f"{eng_dir}/per_layer_token_embd_fp16.npy"
        if os.path.exists(eng_fp):
            print("engram already extracted, skip", flush=True)
        else:
            r2 = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
            t = r2.tensors[0]
            rows, row_bytes = t.data.shape
            probe = dequantize(t.data[:1], t.tensor_type)
            last = probe.shape[-1]; del probe
            out = np.lib.format.open_memmap(eng_fp, mode="w+", dtype="float16", shape=(rows, last))
            chunk = max(1, (64*1024*1024) // row_bytes)
            for i in range(0, rows, chunk):
                j = min(rows, i+chunk)
                w = dequantize(t.data[i:j], t.tensor_type).astype("float16")
                out[i:j] = w.reshape(j-i, last)
                del w
                if (i//chunk) % 20 == 0:
                    out.flush(); print(f"  engram {j}/{rows} rows", flush=True)
            out.flush(); del out
            print(f"engram fp16 写出: {rows}x{last} -> {eng_fp}", flush=True)
        print("35B权重逐张量写出完成（Ψ-lang原语的真实权重备料）")
    else:
        spec = dict(vocab=1000, d=256, n_layer=8, pattern="GGGAGGGA",
                    groups=4, state=32, n_head=8, n_kv=2, dk=32, dv=32,
                    branches=4, low_rank=64, moe=True, n_exp=16, n_active=2, ff=512)
        weights = compile_model(spec)
        total = sum(v.numel() for v in weights.values())
        print("=== Ψ-lang 权重原语编译器 ===")
        print(f"原语组合写出模型权重: {len(weights)} 张量, {total} 参数（可训练）")
        print(f"原语库: {list(PRIMITIVES.keys())}")
        torch.save(weights, f"{OUT}/compiled_model.pt")
        print("每个原语生成权重，组合写出模型。不是描述架构，是写出权重。")