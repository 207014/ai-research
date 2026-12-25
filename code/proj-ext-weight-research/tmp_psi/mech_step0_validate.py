"""权重级机制逆向 第0步:核对读法。
用 activations 转储(9 token 推理提示)验证:
1) IMRoPE 重建 Qcur/Kcur;2) 从 Q/K/V 重算注意力输出 attn_pregate;
3) 门控+Wo 重建 attn_output;4) indexer 打分重建。
全部通过后才把同一读法用于偏好探针的机制定位。"""
import json
from pathlib import Path

import numpy as np

D = Path(r"C:\权重研究\reverse_35b\activations")
if not (D / "manifest.jsonl").exists():  # 旧转储已移D(49号§5.3)
    D = Path(r"D:\权重研究_dump\old_activations_archive\activations")
W = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
rows = [json.loads(l) for l in (D / "manifest.jsonl").open(encoding="utf-8")]


def get(name, occ=0):
    m = [r for r in rows if r["name"] == name]
    r = m[occ]
    a = np.fromfile(D / r["file"], dtype=np.float32).astype(np.float64)
    return a.reshape(tuple(reversed(r["ne"])))


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def rope_vec(x, p, nd=64, base=1e7):
    # IMRoPE, 文本位置 t=h=w=p:所有 section 的 theta 相同;配对是 (i, i+nd/2), i<nd/2
    y = x.copy()
    for i in range(nd // 2):
        theta = p * (base ** (-2.0 * i / nd))
        c, s = np.cos(theta), np.sin(theta)
        a, b = x[i], x[i + nd // 2]
        y[i] = a * c - b * s
        y[i + nd // 2] = a * s + b * c
    return y


report = {}
for L in [3, 35]:
    Qn = get(f"Qcur_normed-{L}")[0]
    Qr = get(f"Qcur-{L}")[0]
    Kn = get(f"Kcur_normed-{L}")[0]
    km = [r for r in rows if r["name"] == f"Kcur-{L}"]
    K1 = np.fromfile(D / km[1]["file"], dtype=np.float32).astype(np.float64).reshape(-1, 2, 256)
    T = Qn.shape[0]
    eq = [rel(rope_vec(Qn[t, h], t), Qr[t, h]) for t in range(T) for h in range(16)]
    ek = [rel(rope_vec(Kn[t, h], t), K1[t, h]) for t in range(T) for h in range(2)]
    # Vcur: 第二个 dump 是 (T,2,256)
    vm = [r for r in rows if r["name"] == f"Vcur-{L}"]
    V = np.fromfile(D / vm[1]["file"], dtype=np.float32).astype(np.float64).reshape(T, 2, 256)
    pre = get(f"attn_pregate-{L}")[0]  # (T,4096)
    # 重算注意力: 16 q头, 2 kv头, GQA 8, causal, scale 1/sqrt(256)
    scale = 1.0 / np.sqrt(256)
    out = np.zeros((T, 16, 256))
    attn_maps = []
    for h in range(16):
        kv = h // 8
        S = (Qr[:, h] @ K1[:, kv].T) * scale
        mask = np.triu(np.ones((T, T)), 1).astype(bool)
        S[mask] = -np.inf
        P = np.exp(S - S.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        attn_maps.append(P)
        out[:, h] = P @ V[:, kv]
    rep = {
        "rope_Q_rel_median": float(np.median(eq)),
        "rope_K_rel_median": float(np.median(ek)),
        "attn_pregate_rel": rel(out.reshape(T, -1), pre),
    }
    # indexer 是否存在:sel 是加性 mask(0=可见,-inf=屏蔽)
    try:
        sel = get(f"indexer_sel-{L}")[0]
        rep["indexer_sel_shape"] = list(sel.shape)
        rep["indexer_sel_visible_per_query"] = np.isfinite(sel).sum(1).tolist()
    except (StopIteration, IndexError):
        rep["indexer_sel_shape"] = None
    # 门控 + Wo
    gate_full = get(f"Qcur_full-{L}")
    print(f"L{L} Qcur_full shape", gate_full.shape)
    gf = gate_full[0].reshape(T, 16, 512)
    gate = gf[:, :, 256:].reshape(T, -1)
    gated = out.reshape(T, -1) * (1 / (1 + np.exp(-gate)))
    wo = np.load(W / f"blk_{L}_attn_output_weight.npy").astype(np.float64)
    ao = get(f"attn_output-{L}")[0]
    rep["attn_output_rel"] = rel(gated @ wo.T, ao)
    # Qcur_full 前256 = Qcur_normed?
    rep["qfull_first_half_vs_normed_rel"] = rel(gf[:, :, :256], Qn)
    report[f"L{L}"] = rep
    np.savez(Path(r"C:\权重研究\tmp_psi") / f"mech_attn_L{L}.npz",
             Q=Qr, K=K1, V=V, attn=np.array(attn_maps), gate=gate, pre=pre)
    print(L, json.dumps(rep, ensure_ascii=False), flush=True)

out_path = Path(r"C:\权重研究\reverse_35b") / "mech_reading_validation.json"
with out_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("artifact", out_path)