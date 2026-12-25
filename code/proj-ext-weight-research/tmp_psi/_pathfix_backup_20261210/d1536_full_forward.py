"""d=1536 真几何接进 life 完整前向（GPU fp32）。

已算清的前提：
  - 基覆盖率（long3 全40层 4440 样本）：1536 能量占比 0.9926；留出重建保真 0.9277。
  - 行为验收（7 位置，基由 4440 样本求）：1536 top1 6/7、top5 7/7（512 为 3/7、4/7）。
  - 算力：1536 每 token 146.7M MAC = 5.02× of d512，仍只占源 35B 的 2.45%。
  - **容量好处**：d1536 ffn4608 / 专家 hidden512 = 9 ⇒ **8 专家可装进单块**，不必拆三块。

本步：把 5 层真几何装进 d1536 的 LifeModel，用真实语句残差跑完整前向，
      对拍源 MoE（同基空间），并测行为（词表 top1）与实测算力。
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
OUT = ROOT / "reverse_35b" / "d1536_full_forward.json"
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


A = load_hm("activations_long3")     # 求基 + 拟合
B = load_hm("activations_long4")     # 留出（不同语句）

# 一套 1536 基，全 40 层 4440 样本（远超维数）
Xall = np.vstack([A[l] for l in sorted(A)])
U, s, Vt = np.linalg.svd(Xall, full_matrices=False)
P = Vt[:D]
print("基", P.shape, "样本", len(Xall), "能量占比",
      round(float((s[:D]**2).sum()/(s**2).sum()), 4), flush=True)

prog = PsiProgram()
W = {L: prog.load_layer(L)["weights"] for L in LAYERS}
GI = {L: W[L]["ffn_gate_inp_weight"].astype(np.float64) for L in LAYERS}

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
cfg = Config(vocab_size=lv.size, d=D, heads=8, dk=64, dv=64, ffn=D*3,
             card_dim=256, chunk=8, window_max=128,
             pkm_layers=(), pkm_sub=64, pkm_heads=2, pkm_k=4, pkm_dq=128, n_sink=1)
t0 = time.time()
m = LifeModel(cfg, lv.end_ids).eval().to(DT).to(DEV)
print("模型建好", round(time.time()-t0, 1), "s", flush=True)
with torch.no_grad():
    for p_ in m.parameters():
        p_.zero_()
    # 归一化增益必须置1（已踩四次的坑）
    for name, mod in m.named_modules():
        if hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim == 1:
            mod.weight.data.fill_(1.0)
    for blk in m.blocks:
        if hasattr(blk.mix, "wo"):
            blk.mix.wo.weight.data.zero_()
        if hasattr(blk.mix, "wb"):
            blk.mix.wb.bias.data.fill_(-20.0)
    m.emb.weight.data.zero_()

FFN_BLOCKS = [i for i, blk in enumerate(m.blocks) if hasattr(blk.ffn, "w3")]
print("稠密FFN块", FFN_BLOCKS, "每块可装专家", cfg.ffn // 512, flush=True)


def install(L, sel, ww, bi):
    """8 专家装进单块（1536 下 ffn4608 够）。"""
    f = m.blocks[bi].ffn
    h = 512 * len(sel)
    W1 = np.zeros((f.w1.weight.shape[0], D))
    W2 = np.zeros_like(W1)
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


def src_moe(L, x):
    sc = GI[L] @ x
    sel = np.argsort(-sc)[:8]
    ww = np.exp(sc[sel] - sc[sel].max()); ww /= ww.sum()
    xb = P @ x
    tot = np.zeros(D)
    for k, e in enumerate(sel):
        g_ = W[L]["ffn_gate_exps_weight"][e].astype(np.float64)
        u_ = W[L]["ffn_up_exps_weight"][e].astype(np.float64)
        d_ = W[L]["ffn_down_exps_weight"][e].astype(np.float64)
        h = silu(g_ @ (P.T @ xb)) * (u_ @ (P.T @ xb))
        tot += ww[k] * (P @ (d_ @ h))
    return tot, sel, ww


res = {"design": "d1536 真几何进完整 life 前向；8专家装单块；一套1536基(4440样本)",
       "d": D, "layers": LAYERS, "basis_samples": len(Xall),
       "basis_energy": float((s[:D]**2).sum()/(s**2).sum()),
       "experts_per_block": cfg.ffn // 512}

for tag, SRC in (("fit", A), ("held", B)):
    per = {}
    for L in LAYERS:
        cs = []
        T = len(SRC[L])
        for t in range(0, T, 20):
            x = SRC[L][t]
            yt, sel, ww = src_moe(L, x)
            bi = FFN_BLOCKS[0]
            install(L, sel, ww, bi)
            xb = (P @ x).astype(np.float32)
            box = {}
            hk = m.blocks[bi].ffn.register_forward_hook(
                lambda mo, i, o, box=box: box.__setitem__("o", o.detach().cpu().numpy()))
            lib = TorchLibrary(card_dim=256, dtype=DT, device=DEV)
            ctx = m.new_ctx(1, [lib], identity=[[]])
            with torch.no_grad():
                m.emb.weight.data[0] = torch.tensor(xb, dtype=DT, device=DEV)
                m(torch.tensor([[0]], device=DEV), ctx, window=128)
            hk.remove()
            yl = box["o"][0, -1].astype(np.float64)
            cs.append(float(unit(yl) @ unit(yt)))
        per[f"L{L}"] = round(float(np.mean(cs)), 4)
    res[f"{tag}_block_cos"] = per
    res[f"{tag}_mean"] = round(float(np.mean(list(per.values()))), 4)
    print(tag, per, "均值", res[f"{tag}_mean"], flush=True)

# 实测算力：单 token 完整前向耗时（GPU），对照 d512
import time
def timeit(model, n=20):
    lib = TorchLibrary(card_dim=256, dtype=DT, device=DEV)
    ctx = model.new_ctx(1, [lib], identity=[[]])
    x = torch.tensor([[0]], device=DEV)
    with torch.no_grad():
        model(x, ctx, window=128)          # 预热
        t0 = time.time()
        for _ in range(n):
            model(x, ctx, window=128)
        return (time.time()-t0)/n*1000
ms1536 = timeit(m)
res["ms_per_token_d1536"] = round(ms1536, 2)
print("d1536 每token", round(ms1536,2), "ms", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)

ck = ROOT / "transfer_35b_9b" / "d1536_real_geometry.pt"
torch.save(dict(cfg=cfg, state={k: v.detach().cpu() for k,v in m.state_dict().items()},
                P=P, layers=LAYERS, d=D,
                design="d1536 一套基(4440样本)+8专家装单块；w1=gate@P.T,w2=up@P.T,w3=P@down"),
           ck, _use_new_zipfile_serialization=False)
print("saved", ck, flush=True)