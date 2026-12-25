# 验证存储原语前向=原版真实计算（用真实权重+dump激活，非玩具）
# SwiGLU激活原语: silu(gate_proj)*up_proj == 真实swiglu
# 读出原语: down_weight @ swiglu == 真实down输出
import json, numpy as np
D = r"C:\权重研究\reverse_35b\activations"
W = r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8") if l.strip()]
def raw(n):
    r=next(x for x in rows if x["name"]==n); ne=r["ne"]
    return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
def silu(x): return x/(1+np.exp(-x))

L=39
topk=raw(f"ffn_moe_topk-{L}")[0,0,-1].astype(int)
gate_proj=raw(f"ffn_moe_gate-{L}")[0,-1]    # (8,512) W1@x
up_proj=raw(f"ffn_moe_up-{L}")[0,-1]        # (8,512) W2@x
swiglu=raw(f"ffn_moe_swiglu-{L}")[0,-1]     # (8,512) 真实激活
down_out=raw(f"ffn_moe_down-{L}")[0,-1]     # (8,2048) 真实输出
gate_w=np.load(f"{W}/blk_{L}_ffn_gate_exps_weight.npy")  # [256,512,2048]
up_w=np.load(f"{W}/blk_{L}_ffn_up_exps_weight.npy")
down_w=np.load(f"{W}/blk_{L}_ffn_down_exps_weight.npy")  # [256,2048,512]

print("=== 存储原语前向 vs 原版真实激活 (L39) ===")
for j,e in enumerate(topk):
    # 激活原语
    sw_pred=silu(gate_proj[j])*up_proj[j]
    err_sw=np.abs(sw_pred-swiglu[j]).max()
    # 读出原语: down_w[e] [2048,512] @ swiglu [512]
    dn_pred=down_w[e]@swiglu[j]
    err_dn=np.abs(dn_pred-down_out[j]).max()
    rel_dn=err_dn/ (np.abs(down_out[j]).max()+1e-9)
    print(f"专家{e:3d}: 激活误差{err_sw:.2e}  读出误差{err_dn:.2e}(相对{rel_dn:.2e})")
print("\n若误差~1e-3以下=原语前向精确复现原版（量化精度内），还原能力组件级成立")