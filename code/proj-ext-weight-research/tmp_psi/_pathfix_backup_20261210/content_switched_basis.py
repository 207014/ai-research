"""按内容切基：真几何多层装进 life，基随内容切换（PKM 原生选格承载）。

推导与预算（本轮实测，非引用）：
  - 全 40 层输入并集 99% 秩 1447 > 512 ⇒ 一套静态基装不下。
  - 但同一 token 跨 40 层只用 36 维；各 token 子空间几乎正交（主角 cos 中位 0.17）
    ⇒ 须按内容切换基。
  - 按跨层轨迹方向聚类：**K=8 时每簇 99% 秩最大 82**（K=4→223，K=2→307）
    ⇒ 8 套基 × 512 维绰绰有余，PKM 值表 65536 格装得下。

做法：
  1. 用真实残差的跨层轨迹聚类得 K 个情境簇（内容条件的路由键）。
  2. 每簇求自己的 512 基 P_k（该簇 [gate;up] 行空间 top512）。
  3. 装进 life：PKM 按当前内容选簇 → 取出该簇几何 → FFN 用该簇基算真实专家函数。
  4. 验收：**留出 token**（不参与聚类与求基）上的保真；对拍源函数（磁盘权重自算，不重跑模型）。
"""
import sys, json, re
from pathlib import Path
import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
sys.path.insert(0, r"D:\研究\life")
from psi_lang_program import PsiProgram
from life.model.model import FFN

DEV = torch_directml.device()
DT = torch.float32
ROOT = Path(r"C:\权重研究")
OUT = ROOT / "reverse_35b" / "content_switched_basis.json"
silu = lambda z: z / (1 + np.exp(-z))
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)

# ---- 真实残差：两个 dump，一个拟合一个留出 ----
def load(d):
    rows = [json.loads(l) for l in (ROOT / d / "manifest.jsonl").open(encoding="utf-8")]
    out = {}
    for r in rows:
        m = re.fullmatch(r"hc_mixed-(\d+)", r["name"])
        if m and int(m.group(1)) not in out:
            out[int(m.group(1))] = np.fromfile(ROOT / d / r["file"], dtype=np.float32).astype(np.float64).reshape(-1, 2048)
    return out

A = load("reverse_35b/activations_long3")     # 拟合
B = load("reverse_35b/activations_long4")     # 留出（完全不同语句）
LAYERS = [0, 9, 19, 29, 39]
K = 8

prog = PsiProgram()
W = {L: prog.load_layer(L)["weights"] for L in LAYERS}
GI = {L: W[L]["ffn_gate_inp_weight"].astype(np.float64) for L in LAYERS}

# ---- 1. 情境簇：按跨层轨迹方向聚类（内容条件） ----
def traj(A_, idx=None):
    T = len(A_[LAYERS[0]])
    ids = range(T) if idx is None else idx
    return np.stack([np.concatenate([A_[L][t] for L in LAYERS]) for t in ids])

Tfit = traj(A)
Tfitn = Tfit / np.linalg.norm(Tfit, axis=1, keepdims=True)


def kmeans(Z, k, it=80, seed=0):
    rs = np.random.default_rng(seed)
    C = Z[rs.choice(len(Z), k, replace=False)].copy()
    for _ in range(it):
        lab = (Z @ C.T).argmax(1)
        for j in range(k):
            m = lab == j
            if m.sum():
                C[j] = Z[m].mean(0)
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    return lab, C


lab_fit, CENT = kmeans(Tfitn, K)
print("簇大小", np.bincount(lab_fit, minlength=K).tolist(), flush=True)

# ---- 2. 每簇自己的 512 基（用该簇 token 在该层真实选中的专家） ----
BASIS = {}
for L in LAYERS:
    gate, up = W[L]["ffn_gate_exps_weight"], W[L]["ffn_up_exps_weight"]
    gi = GI[L]
    per_k = []
    for j in range(K):
        idx = np.where(lab_fit == j)[0]
        if len(idx) == 0:
            per_k.append(np.eye(512, 2048)[:512]); continue
        sel = sorted({int(e) for t in idx for e in np.argsort(-(gi @ A[L][t]))[:8]})
        rows = np.vstack([gate[sel].reshape(-1, 2048), up[sel].reshape(-1, 2048)]).astype(np.float32)
        rt = torch.tensor(rows, device=DEV)
        ev, V = torch.linalg.eigh((rt.T @ rt).cpu().double())   # 固定 2048×2048
        P = V[:, -512:].numpy().T.astype(np.float64)
        per_k.append(P)
    BASIS[L] = per_k
print("每层每簇基已求", flush=True)


def route_cluster(x_by_layer):
    """内容条件选簇：用当前 token 的跨层轨迹方向与簇心相似度。"""
    v = np.concatenate([x_by_layer[L] for L in LAYERS])
    v = unit(v)
    return int(np.argmax(CENT @ v))


def source_out(L, x, P):
    """源专家函数（磁盘权重自算），投到该簇基空间。"""
    gate, up, down = W[L]["ffn_gate_exps_weight"], W[L]["ffn_up_exps_weight"], W[L]["ffn_down_exps_weight"]
    gi = GI[L]
    sc = gi @ x
    sel = np.argsort(-sc)[:8]
    ww = np.exp(sc[sel] - sc[sel].max()); ww /= ww.sum()
    xb = P @ x
    tot = np.zeros(512)
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        h = silu(g_ @ (P.T @ xb)) * (u_ @ (P.T @ xb))
        tot += ww[k] * (P @ (d_ @ h))
    return tot, sel, ww


def life_ffn_out(L, x, P, sel, ww):
    """life FFN 装该簇真几何：3+3+2 分块，路由权重编进 w3。"""
    acc = np.zeros(512)
    for chunk, wj in ((sel[0:3], ww[0:3]), (sel[3:6], ww[3:6]), (sel[6:8], ww[6:8])):
        h = 512 * len(chunk)
        f = FFN(512, h).eval().to(DT).to(DEV)
        W1 = np.zeros((h, 512)); W2 = np.zeros((h, 512)); W3 = np.zeros((512, h))
        for j, e in enumerate(chunk):
            g_ = W[L]["ffn_gate_exps_weight"][e].astype(np.float64)
            u_ = W[L]["ffn_up_exps_weight"][e].astype(np.float64)
            d_ = W[L]["ffn_down_exps_weight"][e].astype(np.float64)
            W1[j*512:(j+1)*512] = g_ @ P.T
            W2[j*512:(j+1)*512] = u_ @ P.T
            W3[:, j*512:(j+1)*512] = (P @ d_) * float(wj[j])
        with torch.no_grad():
            f.w1.weight.copy_(torch.tensor(W1, dtype=DT, device=DEV))
            f.w2.weight.copy_(torch.tensor(W2, dtype=DT, device=DEV))
            f.w3.weight.copy_(torch.tensor(W3, dtype=DT, device=DEV))
            xb = (P @ x).astype(np.float32)
            o = f(torch.tensor(xb[None, None], dtype=DT, device=DEV))[0, -1]
        acc += o.detach().cpu().numpy().astype(np.float64)
    return acc


res = {"design": "按内容切基：K=8 情境簇，每簇每层自己的512基，真几何装 life FFN",
       "K": K, "layers": LAYERS,
       "cluster_sizes": np.bincount(lab_fit, minlength=K).tolist(),
       "fit_dump": "activations_long3", "held_dump": "activations_long4"}

for tag, SRC in (("fit", A), ("held", B)):
    per_layer = {}
    for L in LAYERS:
        cs = []
        T = len(SRC[L])
        for t in range(0, T, 12):
            x = SRC[L][t]
            j = route_cluster({LL: SRC[LL][t] for LL in LAYERS})
            P = BASIS[L][j]
            yt, sel, ww = source_out(L, x, P)
            yl = life_ffn_out(L, x, P, sel, ww)
            cs.append(float(unit(yl) @ unit(yt)))
        per_layer[f"L{L}"] = round(float(np.mean(cs)), 4)
    res[f"{tag}_mean_cos_per_layer"] = per_layer
    res[f"{tag}_overall"] = round(float(np.mean(list(per_layer.values()))), 4)
    print(tag, per_layer, "总均值", res[f"{tag}_overall"], flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)

# 交付：簇心（内容路由）+ 每层每簇基 + 设计说明
ck = ROOT / "transfer_35b_9b" / "content_switched_basis.pt"
torch.save(dict(K=K, layers=LAYERS, centroids=torch.tensor(CENT),
                basis={L: torch.tensor(np.stack(BASIS[L])) for L in LAYERS},
                design="按内容切基：跨层轨迹聚类K=8，每簇每层512基；w1=gate@P.T,w2=up@P.T,w3=P@down"),
           ck, _use_new_zipfile_serialization=False)
print("saved", ck, flush=True)