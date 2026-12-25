"""d1536 五层串成一条连续链，用 life 真实前向（GPU）。

前提已算清：
  - 一套 1536 基（4440 样本，能量 0.9926），**全程不换基**。
  - numpy 预演：不换基串链，留出原空间重建 cos 各层 0.913/0.922/0.941/0.930/0.933，
    **末层 0.9331 且不衰减**。对比换基版末层 0.09 ⇒ 崩因是换基，不是串链。
  - 量具铁律：必须回原 2048 空间重建再比；在基空间内比是 self-compare 恒 1（本轮又踩一次）。

本步：life 侧残差自己推进（不喂源残差），每层装该层真几何，
      逐层比 life 残差 vs 源残差（原空间），留出语句验收。
"""
import sys, json, re, time
from pathlib import Path
import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
sys.path.insert(0, r"D:\研究\life")
from psi_lang_program import PsiProgram
from life.model.config import Config
from life.model.model import LifeModel
from life.model.vocab import BPEVocab
from life.model.lib import TorchLibrary

DEV = torch_directml.device()
DT = torch.float32
ROOT = Path(r"C:\权重研究")
OUT = ROOT / "reverse_35b" / "d1536_chain.json"
D = 1536
LAYERS = [0, 9, 19, 29, 39]
silu = lambda z: z / (1 + np.exp(-z))
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)


def load_hm(d):
    rows = [json.loads(l) for l in (ROOT / "reverse_35b" / d / "manifest.jsonl").open(encoding="utf-8")]
    o = {}
    for r in rows:
        m = re.fullmatch(r"hc_mixed-(\d+)", r["name"])
        if m and int(m.group(1)) not in o:
            o[int(m.group(1))] = np.fromfile(ROOT / "reverse_35b" / d / r["file"], dtype=np.float32).astype(np.float64).reshape(-1, 2048)
    return o


A = load_hm("activations_long3")
B = load_hm("activations_long4")
prog = PsiProgram()
W = {L: prog.load_layer(L)["weights"] for L in LAYERS}
GI = {L: W[L]["ffn_gate_inp_weight"].astype(np.float64) for L in LAYERS}

# 根治：基按「下游要读什么」求，不按残差能量求。
# 5 层路由行合计 1280 维 < 1536 ⇒ 基可完全张成路由行空间 ⇒ 路由分数精确复现。
# 实测：路由行张成的基 top8 交集 8.0/8、全对率 1.0（残差基仅 6.31/8、0.116）。
Rrows = np.vstack([GI[L] for L in LAYERS])
U, s, Vt = np.linalg.svd(Rrows, full_matrices=False)
k = min(D, int((s > 1e-8).sum()))
P = np.zeros((D, 2048))
P[:k] = Vt[:k]
# 余下维度用残差主方向补（保住内容重建），与路由行正交
Xall = np.vstack([A[l] for l in sorted(A)])
Ur, sr, Vtr = np.linalg.svd(Xall - (Xall @ P[:k].T) @ P[:k], full_matrices=False)
P[k:] = Vtr[:D-k]
print("基", P.shape, "路由行占", k, "残差补", D-k, flush=True)

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
cfg = Config(vocab_size=lv.size, d=D, heads=8, dk=64, dv=64, ffn=D*3,
             card_dim=256, chunk=8, window_max=128,
             pkm_layers=(), pkm_sub=64, pkm_heads=2, pkm_k=4, pkm_dq=128, n_sink=1)
m = LifeModel(cfg, lv.end_ids).eval().to(DT).to(DEV)
with torch.no_grad():
    for p_ in m.parameters():
        p_.zero_()
    for name, mod in m.named_modules():
        if hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim == 1:
            mod.weight.data.fill_(1.0)      # 归一化增益（已踩五次）
    for blk in m.blocks:
        if hasattr(blk.mix, "wo"):
            blk.mix.wo.weight.data.zero_()
        if hasattr(blk.mix, "wb"):
            blk.mix.wb.bias.data.fill_(-20.0)
    m.emb.weight.data.zero_()
FFN_BLOCKS = [i for i, b in enumerate(m.blocks) if hasattr(b.ffn, "w3")]


def install(L, sel, ww, bi):
    f = m.blocks[bi].ffn
    h = 512 * len(sel)
    W1 = np.zeros((f.w1.weight.shape[0], D)); W2 = np.zeros_like(W1)
    W3 = np.zeros((D, f.w3.weight.shape[1]))
    for j, e in enumerate(sel):
        g_ = W[L]["ffn_gate_exps_weight"][e].astype(np.float64)
        u_ = W[L]["ffn_up_exps_weight"][e].astype(np.float64)
        d_ = W[L]["ffn_down_exps_weight"][e].astype(np.float64)
        W1[j*512:(j+1)*512] = g_ @ P.T
        W2[j*512:(j+1)*512] = u_ @ P.T
        W3[:, j*512:(j+1)*512] = (P @ d_) * float(ww[j])
    with torch.no_grad():
        f.w1.weight.data.zero_(); f.w2.weight.data.zero_(); f.w3.weight.data.zero_()
        f.w1.weight.data[:h] = torch.tensor(W1[:h], dtype=DT, device=DEV)
        f.w2.weight.data[:h] = torch.tensor(W2[:h], dtype=DT, device=DEV)
        f.w3.weight.data[:, :h] = torch.tensor(W3[:, :h], dtype=DT, device=DEV)


def route(L, x2048):
    sc = GI[L] @ x2048
    sel = np.argsort(-sc)[:8]
    ww = np.exp(sc[sel] - sc[sel].max()); ww /= ww.sum()
    return sel, ww


res = {"design": "d1536 五层串一条链，全程不换基，life 残差自己推进",
       "d": D, "layers": LAYERS, "basis_energy": float((s[:D]**2).sum()/(s**2).sum()),
       "metric": "回原2048空间重建再比（基空间内比是自比，已排除）"}

for tag, SRC in (("fit", A), ("held", B)):
    per = {f"L{L}": [] for L in LAYERS}
    T = len(SRC[LAYERS[0]])
    for t in range(0, T, 20):
        # life 残差起点：源第0层输入投到基（唯一外部输入）
        xl = P @ SRC[LAYERS[0]][t]
        for i, L in enumerate(LAYERS):
            # 路由用 life 当前残差回原空间的近似（当拍可算）
            x_approx = P.T @ xl
            sel, ww = route(L, x_approx)
            bi = FFN_BLOCKS[i]
            install(L, sel, ww, bi)
            box = {}
            hk = m.blocks[bi].ffn.register_forward_hook(
                lambda mo, inp, o, box=box: box.__setitem__("o", o.detach().cpu().numpy()))
            lib = TorchLibrary(card_dim=256, dtype=DT, device=DEV)
            ctx = m.new_ctx(1, [lib], identity=[[]])
            with torch.no_grad():
                m.emb.weight.data[0] = torch.tensor(xl.astype(np.float32), dtype=DT, device=DEV)
                m(torch.tensor([[0]], device=DEV), ctx, window=128)
            hk.remove()
            yl = box["o"][0, -1].astype(np.float64)
            xl = xl + yl                       # life 自己推进，不喂源残差
            rec = P.T @ xl                     # 回原空间
            per[f"L{L}"].append(float(unit(rec) @ unit(SRC[L][t])))
    res[f"{tag}_chain_cos"] = {k: round(float(np.mean(v)), 4) for k, v in per.items()}
    res[f"{tag}_last"] = round(float(np.mean(per[f"L{LAYERS[-1]}"])), 4)
    print(tag, res[f"{tag}_chain_cos"], "末层", res[f"{tag}_last"], flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)