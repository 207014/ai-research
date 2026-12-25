"""权重级生成机制:只用磁盘权重+当层残差输入,重算注意力/GDN/FFN/HC,
在 held-out 提示上对拍实际转储。证明"给定处境算出该偏哪边"的生成器就是这些权重电路。
定位用 attn_long(111token知识),验证用 attn_long2(15token问题) 与 activations(9token推理)。"""
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors")
ROOT = Path(r"C:\权重研究\reverse_35b")
_OLD_DUMP_ARCHIVE = Path(r"D:\权重研究_dump\old_activations_archive")


def _dump_dir(name):
    """旧激活转储已移 D（49号§5.3）；先查 C 原路径，缺失回退 D 归档同名目录。"""
    d = ROOT / name
    return d if (d / "manifest.jsonl").exists() else _OLD_DUMP_ARCHIVE / name


def load_dump(d):
    rows = [json.loads(l) for l in (Path(d) / "manifest.jsonl").open(encoding="utf-8")]

    def get(name, occ=0):
        m = [r for r in rows if r["name"] == name]
        r = m[occ]
        return np.fromfile(Path(d) / r["file"], dtype=np.float32).astype(np.float64).reshape(
            tuple(reversed(r["ne"])))
    return get, rows


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def rope(x, p, nd=64, base=1e7):
    y = x.copy()
    for i in range(nd // 2):
        th = p * base ** (-2.0 * i / nd)
        c, s = np.cos(th), np.sin(th)
        a, b = x[i], x[i + nd // 2]
        y[i] = a * c - b * s
        y[i + nd // 2] = a * s + b * c
    return y


def attn_forward(L, hc):
    """权重-only 注意力:hc(T,2048) -> attn_output(T,2048), 返回每头注意力图。"""
    T = len(hc)
    wq = np.load(W / f"blk_{L}_attn_q_weight.npy").astype(np.float64).reshape(16, 2, 256, 2048)
    wk = np.load(W / f"blk_{L}_attn_k_weight.npy").astype(np.float64).reshape(2, 256, 2048)
    wv = np.load(W / f"blk_{L}_attn_v_weight.npy").astype(np.float64).reshape(2, 256, 2048)
    wo = np.load(W / f"blk_{L}_attn_output_weight.npy").astype(np.float64)
    gq = np.load(W / f"blk_{L}_attn_q_norm_weight.npy").astype(np.float64)
    gk = np.load(W / f"blk_{L}_attn_k_norm_weight.npy").astype(np.float64)
    qf = (hc @ wq.reshape(8192, 2048).T).reshape(T, 16, 512)
    qraw = qf[:, :, :256]
    gate = qf[:, :, 256:].reshape(T, -1)
    qn = qraw / np.sqrt((qraw ** 2).mean(-1, keepdims=True) + 1e-6) * gq
    kraw = (hc @ wk.reshape(512, 2048).T).reshape(T, 2, 256)
    kn = kraw / np.sqrt((kraw ** 2).mean(-1, keepdims=True) + 1e-6) * gk
    V = (hc @ wv.reshape(512, 2048).T).reshape(T, 2, 256)
    out = np.zeros((T, 16, 256))
    P = np.zeros((16, T, T))
    for h in range(16):
        Q = np.array([rope(qn[t, h], t) for t in range(T)])
        K = np.array([rope(kn[t, h // 8], t) for t in range(T)])
        S = (Q @ K.T) / np.sqrt(256)
        S[np.triu(np.ones((T, T)), 1).astype(bool)] = -np.inf
        Ee = np.exp(S - S.max(1, keepdims=True))
        P[h] = Ee / Ee.sum(1, keepdims=True)
        out[:, h] = P[h] @ V[:, h // 8]
    gated = out.reshape(T, -1) * (1 / (1 + np.exp(-gate)))
    return gated @ wo.T, P


def gdn_forward(L, hc):
    T = len(hc)
    qkv = np.load(W / f"blk_{L}_attn_qkv_gate_weight.npy").astype(np.float64)
    z_all = hc @ qkv.T
    mix = z_all[:, :8192]
    z = z_all[:, 8192:].reshape(T, 32, 128)
    conv = np.load(W / f"blk_{L}_ssm_conv1d_weight.npy").astype(np.float64)
    padded = np.vstack([np.zeros((3, 8192)), mix])
    co = np.zeros((T, 8192))
    for j in range(4):
        co += padded[j:j + T] * conv[:, j]
    co = co / (1 + np.exp(-co))
    q = co[:, :2048].reshape(T, 16, 128)
    k = co[:, 2048:4096].reshape(T, 16, 128)
    v = co[:, 4096:].reshape(T, 32, 128)
    q = q / np.sqrt((q ** 2).sum(-1, keepdims=True) + 1e-6)
    k = k / np.sqrt((k ** 2).sum(-1, keepdims=True) + 1e-6)
    ba = np.load(W / f"blk_{L}_ssm_beta_alpha_weight.npy").astype(np.float64)
    bap = hc @ ba.T
    beta = 1 / (1 + np.exp(-bap[:, :32]))
    dt = np.load(W / f"blk_{L}_ssm_dt_bias.npy").astype(np.float64)
    A = np.load(W / f"blk_{L}_ssm_a.npy").astype(np.float64)
    gate = np.log1p(np.exp(bap[:, 32:] + dt)) * A
    S = np.zeros((32, 128, 128))
    outs = []
    for t in range(T):
        for h in range(32):
            kh = h % 16
            S[h] *= np.exp(gate[t, h])
            kv = S[h].T @ k[t, kh]
            delta = (v[t, h] - kv) * beta[t, h]
            S[h] += np.outer(k[t, kh], delta)
            outs.append(S[h].T @ q[t, kh] / np.sqrt(128))
    out = np.array(outs).reshape(T, 32, 128)
    gamma = np.load(W / f"blk_{L}_ssm_norm_weight.npy").astype(np.float64)
    rms = out / np.sqrt((out ** 2).mean(-1, keepdims=True) + 1e-6)
    fin = (rms * gamma) * (1 / (1 + np.exp(-z)))
    wo = np.load(W / f"blk_{L}_ssm_out_weight.npy").astype(np.float64)
    return fin.reshape(T, -1) @ wo.T, fin.reshape(T, -1), S


report = {}
# held-out 1: attn_long2 question prompt, all attention layers
get, rows = load_dump(ROOT / "attn_long2")
attn_res = []
for L in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]:
    hc = get(f"hc_mixed-{L}", 0).reshape(-1, 2048)
    rec, P = attn_forward(L, hc)
    ao = get(f"attn_output-{L}").reshape(-1, 2048)
    attn_res.append({"layer": L, "attn_output_rel": rel(rec, ao),
                     "cos_min": float(min(rec[t] @ ao[t] / np.linalg.norm(rec[t]) / np.linalg.norm(ao[t])
                                          for t in range(len(hc))))})
report["attn_long2_attention_weight_only"] = attn_res

# held-out 2: activations reasoning prompt, GDN layers + FFN + HC
get, rows = load_dump(_dump_dir("activations"))
gdn_res = []
for L in [0, 10, 20, 30, 38]:
    hc = get(f"hc_mixed-{L}", 0).reshape(-1, 2048)
    rec, fin, S = gdn_forward(L, hc)
    la = get(f"linear_attn_out-{L}").reshape(-1, 2048)
    gdn_res.append({"layer": L, "linear_attn_out_rel": rel(rec, la)})
report["activations_gdn_weight_only"] = gdn_res

# compact descriptor: QK/OV effective ranks across layers
ranks = []
for L in [3, 35, 39]:
    wq = np.load(W / f"blk_{L}_attn_q_weight.npy").astype(np.float64).reshape(16, 2, 256, 2048)
    wk = np.load(W / f"blk_{L}_attn_k_weight.npy").astype(np.float64).reshape(2, 256, 2048)
    gq = np.load(W / f"blk_{L}_attn_q_norm_weight.npy").astype(np.float64)
    gk = np.load(W / f"blk_{L}_attn_k_norm_weight.npy").astype(np.float64)
    wo = np.load(W / f"blk_{L}_attn_output_weight.npy").astype(np.float64)
    wv = np.load(W / f"blk_{L}_attn_v_weight.npy").astype(np.float64).reshape(2, 256, 2048)
    for h in range(16):
        A = wq[h, 0] * gq[:, None]
        B = wk[h // 8] * gk[:, None]
        C = A @ B.T
        s = np.linalg.svd(C, compute_uv=False)
        c = np.cumsum(s ** 2) / (s ** 2).sum()
        OV = wo[:, h * 256:(h + 1) * 256] @ wv[h // 8]
        s2 = np.linalg.svd(OV, compute_uv=False)
        c2 = np.cumsum(s2 ** 2) / (s2 ** 2).sum()
        ranks.append({"layer": L, "head": h,
                      "qk_rank90": int(np.searchsorted(c, 0.9) + 1),
                      "ov_rank90": int(np.searchsorted(c2, 0.9) + 1)})
report["circuit_effective_ranks"] = ranks

out_path = ROOT / "mech_weight_forward.json"
with out_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
print("artifact", out_path)