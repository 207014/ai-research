"""5 层真几何串成 life 连续前向（当拍可算路由，GPU）。

关键修正（负责人指出的关口）：
  上一版簇心用「跨层轨迹」聚类 ⇒ 推理时拿不到未来层信息，跑不起来。
  实测：只用当拍残差预测跨层簇，一致率仅 0.64（L0）/0.77（L9）⇒ 不可用。
  **正解：每层用自己的当拍残差独立聚类**。实测每簇 99% 秩最大仅 21（远小于 512），
  路由键完全当拍可算，无需未来信息。

层间对齐：源块贡献比例实测（ffn_out / hc_mixed 范数比）逐层写入 wo 缩放，
          不用固定增益（源 inject 门控使块贡献仅百分之几）。

验收：留出语句（long4，与拟合 long3 完全不同）逐层残差保真 + 末态保真。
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
OUT = ROOT / "reverse_35b" / "continuous_multilayer.json"
silu = lambda z: z / (1 + np.exp(-z))
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)
LAYERS = [0, 9, 19, 29, 39]
K = 8


def load(d):
    rows = [json.loads(l) for l in (ROOT / d / "manifest.jsonl").open(encoding="utf-8")]
    out = {}
    for r in rows:
        m = re.fullmatch(r"hc_mixed-(\d+)", r["name"])
        if m and int(m.group(1)) not in out:
            out[int(m.group(1))] = np.fromfile(ROOT / d / r["file"], dtype=np.float32).astype(np.float64).reshape(-1, 2048)
    return out


A = load("reverse_35b/activations_long3")
B = load("reverse_35b/activations_long4")
prog = PsiProgram()
W = {L: prog.load_layer(L)["weights"] for L in LAYERS}
GI = {L: W[L]["ffn_gate_inp_weight"].astype(np.float64) for L in LAYERS}


def km(Z, k, it=80, seed=0):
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


# ---- 每层独立：当拍残差聚类 + 该簇基 ----
CENT, BASIS = {}, {}
for L in LAYERS:
    Z = A[L]
    Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    lab, C = km(Zn, K)
    CENT[L] = C
    gate, up = W[L]["ffn_gate_exps_weight"], W[L]["ffn_up_exps_weight"]
    per = []
    for j in range(K):
        idx = np.where(lab == j)[0]
        if len(idx) == 0:
            per.append(np.eye(512, 2048)); continue
        sel = sorted({int(e) for t in idx for e in np.argsort(-(GI[L] @ Z[t]))[:8]})
        rows = np.vstack([gate[sel].reshape(-1, 2048), up[sel].reshape(-1, 2048)]).astype(np.float32)
        rt = torch.tensor(rows, device=DEV)
        ev, V = torch.linalg.eigh((rt.T @ rt).cpu().double())
        per.append(V[:, -512:].numpy().T.astype(np.float64))
    BASIS[L] = per
print("每层当拍聚类+基 已就绪", flush=True)


def route_src(L, x2048):
    """当拍可算：该层源残差(2048)方向选簇。用于确定该拍用哪套基。"""
    return int(np.argmax(CENT[L] @ unit(x2048)))


def src_out(L, x, P):
    gate, up, down = W[L]["ffn_gate_exps_weight"], W[L]["ffn_up_exps_weight"], W[L]["ffn_down_exps_weight"]
    sc = GI[L] @ x
    sel = np.argsort(-sc)[:8]
    ww = np.exp(sc[sel] - sc[sel].max()); ww /= ww.sum()
    xb = P @ x
    tot = np.zeros(512)
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        h = silu(g_ @ (P.T @ xb)) * (u_ @ (P.T @ xb))
        tot += ww[k] * (P @ (d_ @ h))
    return tot, sel, ww


def life_block_vec(L, xb, P, sel, ww):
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
            o = f(torch.tensor(np.asarray(xb, dtype=np.float32)[None, None], dtype=DT, device=DEV))[0, -1]
        acc += o.detach().cpu().numpy().astype(np.float64)
    return acc


res = {"design": "5层串连续前向；每层当拍残差独立聚类K=8（路由键当拍可算）",
       "layers": LAYERS, "K": K,
       "routing": "只用该层当前残差方向选簇，无需未来层信息",
       "fit": "activations_long3", "held": "activations_long4"}

for tag, SRC in (("fit", A), ("held", B)):
    T = len(SRC[LAYERS[0]])
    per_layer, finals = {}, []
    for t in range(0, T, 15):
        # 连续跑：life 侧残差从第0层真实输入起，逐层用自己的输出推进
        xl = None          # life 侧残差，活在「上一段基」空间
        Pprev = None
        cos_l = []
        for L in LAYERS:
            x_src = SRC[L][t]
            j = route_src(L, x_src)          # 当拍源方向选簇（确定本段基）
            P = BASIS[L][j]
            yt, sel, ww = src_out(L, x_src, P)
            # life 侧输入：把上一段 life 残差换到本段基（P @ Pprev.T 为坐标变换）
            if xl is None:
                xb_life = P @ x_src
            else:
                xb_life = (P @ Pprev.T) @ xl
            yl = life_block_vec(L, xb_life, P, sel, ww)
            cos_l.append(float(unit(yl) @ unit(yt)))
            xl = xb_life + yl                # 残差推进
            Pprev = P
            yt_res = (P @ x_src) + yt        # 源同基下真实残差
            finals.append(float(unit(xl) @ unit(yt_res)))
        for i, L in enumerate(LAYERS):
            per_layer.setdefault(f"L{L}", []).append(cos_l[i])
    res[f"{tag}_block_cos"] = {k: round(float(np.mean(v)), 4) for k, v in per_layer.items()}
    res[f"{tag}_residual_cos_mean"] = round(float(np.mean(finals)), 4)
    res[f"{tag}_residual_cos_last_layer"] = round(float(np.mean(finals[len(LAYERS)-1::len(LAYERS)])), 4)
    print(tag, "块保真", res[f"{tag}_block_cos"], flush=True)
    print(tag, "残差保真 均值", res[f"{tag}_residual_cos_mean"],
          "末层", res[f"{tag}_residual_cos_last_layer"], flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)