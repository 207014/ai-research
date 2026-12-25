"""补 HC_Mix 与 MoE_Expert 的纯权重对账。
取向：落盘行主序，reshape(-1, dim) 即 [T, dim]（用 qkvz 反解验证过 rel 0.0076）。
MoE 口径：用转储的 topk 索引与 swiglu，逐专家算 down@swiglu 再加权求和，对 ffn_moe_out。
        这隔离路由、只验专家函数本身（路由正确性另由 router 对账）。
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\权重研究")
W = ROOT / "psi_compiler_real" / "qwen4_35b_tensors"
sys.path.insert(0, str(ROOT / "tmp_psi"))
from mech_weight_forward import load_dump, rel

D = ROOT / "reverse_35b" / "activations"
if not (D / "manifest.jsonl").exists():   # 旧转储已移 D（49号§5.3），回退 D 归档
    D = Path(r"D:\权重研究_dump\old_activations_archive\activations")
get, rows = load_dump(D)
names = {r["name"] for r in rows}
sig = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sig(x)
T_ = lambda a, d: a.reshape(-1, d)

out = []
for L in (0, 10, 20, 30, 38):
    if f"hc_norm-{L}" in names and f"hc_mixed-{L}" in names:
        hn = T_(get(f"hc_norm-{L}"), 8192)
        n = len(hn)
        dn = np.load(W / f"blk_{L}_hc_attn_down_inject_weight.npy").astype(np.float64)
        up = np.load(W / f"blk_{L}_hc_attn_up_weight.npy").astype(np.float64)
        lo = silu((hn @ dn.T)[:, :256] / 4.0)
        gate = (lo @ up.T).reshape(n, 4, 2048)
        mixed = (hn.reshape(n, 4, 2048) * sig(gate)).mean(1)
        out.append(dict(primitive="HC_Mix", layer=L,
                        rel_l2=rel(mixed, T_(get(f"hc_mixed-{L}"), 2048))))

    # MoE：swiglu [T,8,512] × down_e [2048,512] → 加权求和
    need = [f"ffn_moe_swiglu-{L}", f"ffn_moe_topk-{L}", f"ffn_moe_weights_norm-{L}", f"ffn_moe_out-{L}"]
    if not all(x in names for x in need):
        continue
    sw = get(f"ffn_moe_swiglu-{L}")
    tk = get(f"ffn_moe_topk-{L}").reshape(-1).astype(int)
    wn = get(f"ffn_moe_weights_norm-{L}").reshape(-1)
    mo = T_(get(f"ffn_moe_out-{L}"), 2048)
    n = len(mo)
    k = len(tk) // n
    sw = sw.reshape(n, k, -1)
    wn = wn.reshape(n, k)
    tk = tk.reshape(n, k)
    down = np.load(W / f"blk_{L}_ffn_down_exps_weight.npy", mmap_mode="r")
    acc = np.zeros((n, 2048))
    for t in range(n):
        for j in range(k):
            de = np.asarray(down[tk[t, j]]).astype(np.float64)   # [2048,512]
            acc[t] += wn[t, j] * (de @ sw[t, j])
    out.append(dict(primitive="MoE_Expert", layer=L, rel_l2=rel(acc, mo),
                    note=f"top{k} 逐专家 down@swiglu 加权求和；隔离路由"))

for c in out:
    print(f"{c['primitive']:12s} L{c['layer']:<3d} rel={c['rel_l2']:.6f}", flush=True)
p = ROOT / "reverse_35b" / "verify_hc_ffn.json"
with p.open("w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved", p)