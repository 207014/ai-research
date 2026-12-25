"""扩 d 的性能账：每 token 算力(MAC)、参数量、显存，按 life 真实结构逐项算。

只算「每 token 前向」的乘加数（MAC），这是负责人定的约束（算力非内存）。
逐项公式（对照 life/model/{gdn,attn,memory,model}.py）：
  GDN/层: wq+wk+wv 投影 3*d*(H*dk or dv) + conv C*k + delta核 H*(dk*dv*2) + onorm + wo (H*dv)*d
  SWA/层: wq/wk/wv 3*d*(H*dh) + 注意力 2*window*(H*dh) + wo (H*dh)*d
  FFN/层: 3*d*ffn
  PKM/层: 半键打分 heads*2*(sub*dq/2) + 读值 topk*d + w1/w2 各 d*d
  logits: d*vocab
"""
import sys, json
from pathlib import Path
sys.path.insert(0, r"D:\研究\life")
from life.model.config import S1

OUT = Path(r"C:\权重研究\reverse_35b\expand_d_budget.json")


def budget(d, heads=8, dk=64, dv=64, ffn_mult=3, vocab=16384,
           pattern="GGGAGGGA", pkm_layers=(2, 5), pkm_sub=512,
           pkm_heads=2, pkm_k=32, pkm_dq=128, window=512, conv_k=4):
    ffn = d * ffn_mult
    per = {}
    nG = sum(1 for i, k in enumerate(pattern) if k == "G")
    nA = sum(1 for k in pattern if k == "A")
    nFFN = sum(1 for i, k in enumerate(pattern) if k == "G" and i not in pkm_layers)
    # GDN
    C = heads * (2 * dk + dv)
    g_proj = 3 * d * (heads * dk) if dk == dv else d * (heads * (2 * dk + dv))
    g_conv = C * conv_k
    g_core = heads * (dk * dv * 2)          # kv 收缩 + 外积更新
    g_read = heads * (dk * dv)              # Sᵀq
    g_out = (heads * dv) * d
    per["GDN_each"] = g_proj + g_conv + g_core + g_read + g_out
    per["GDN_total"] = per["GDN_each"] * nG
    # SWA
    dh = dk
    a_proj = 3 * d * (heads * dh)
    a_attn = 2 * window * (heads * dh)
    a_out = (heads * dh) * d
    per["SWA_each"] = a_proj + a_attn + a_out
    per["SWA_total"] = per["SWA_each"] * nA
    # FFN
    per["FFN_each"] = 3 * d * ffn
    per["FFN_total"] = per["FFN_each"] * nFFN
    # PKM
    p_score = pkm_heads * 2 * (pkm_sub * (pkm_dq // 2))
    p_read = pkm_k * d
    p_w = 2 * d * d
    per["PKM_each"] = p_score + p_read + p_w
    per["PKM_total"] = per["PKM_each"] * len(pkm_layers)
    # logits
    per["logits"] = d * vocab
    per["total_MAC"] = sum(per[k] for k in ("GDN_total", "SWA_total", "FFN_total", "PKM_total", "logits"))
    # 参数量（稠密，不含 PKM 值表）
    par = 0
    par += nG * (3 * d * heads * dk + C * conv_k + heads * dv * d + 2 * d * heads)
    par += nA * (4 * d * heads * dh)
    par += nFFN * (3 * d * ffn)
    par += len(pkm_layers) * (2 * d * d + d * pkm_dq + 2 * pkm_heads * pkm_sub * (pkm_dq // 2))
    par += d * vocab
    per["dense_params"] = par
    per["pkm_values_slots"] = len(pkm_layers) * (pkm_sub ** 2) * d
    per["pkm_values_GB_fp32"] = per["pkm_values_slots"] * 4 / 1e9
    per["dense_GB_fp32"] = par * 4 / 1e9
    return per


base = budget(512)
rows = []
for d in (512, 768, 1024, 1536, 2048):
    b = budget(d)
    rows.append(dict(d=d, MAC=b["total_MAC"], ratio_MAC=b["total_MAC"] / base["total_MAC"],
                     dense_params=b["dense_params"], dense_GB=b["dense_GB_fp32"],
                     pkm_GB=b["pkm_values_GB_fp32"]))
    print(f"d={d:5d}  每token MAC {b['total_MAC']/1e6:8.2f}M  倍数 {b['total_MAC']/base['total_MAC']:5.2f}x  "
          f"稠密参数 {b['dense_params']/1e6:7.1f}M ({b['dense_GB_fp32']:.2f}GB)  PKM值表 {b['pkm_values_GB_fp32']:.2f}GB", flush=True)

# 源 35B 每 token 激活参数约 3e9（A3B）⇒ 对照
res = dict(base=base, rows=rows,
           note="MAC=乘加数/每token；源35B-A3B每token激活约3e9参数，MAC量级约2×激活参数")
src_mac = 2 * 3e9
for r in rows:
    r["pct_of_source"] = r["MAC"] / src_mac
    print(f"  d={r['d']}: 占源35B算力 {100*r['pct_of_source']:.2f}%", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)