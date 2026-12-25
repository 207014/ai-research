"""真几何接进 life 完整前向，用真实语句残差当输入（GPU fp32）。

已证：结构同构 w1=gate@P.T / w2=up@P.T / w3=P@down，8 专家 MoE 在路由探针上 fit/held 全 cos1.0。
本步换真输入：activations_long 的 hc_mixed-39（27 token 真实语句残差），
装进完整 LifeModel 的稠密 FFN 块，用 life 自己的前向跑，对拍源 MoE。

关键：输入不再是路由行方向，而是真实语句经过 39 层后的残差 ⇒ 真实分布。
留出：按 token 位置切分（前 20 求基 / 后 7 留出），不是按重复切分。
"""
import sys, json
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
OUT = Path(r"C:\权重研究\reverse_35b\real_moe_full_forward.json")
ROOT = Path(r"C:\权重研究")
silu = lambda z: z / (1 + np.exp(-z))
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)

# ---- 真实语句残差（L39 的 GDN/FFN 输入）----
D = ROOT / "reverse_35b" / "activations_long"
rows = [json.loads(l) for l in (D / "manifest.jsonl").open(encoding="utf-8")]
r = [x for x in rows if x["name"] == "hc_mixed-39"][0]
X = np.fromfile(D / r["file"], dtype=np.float32).astype(np.float64).reshape(-1, 2048)
print("真实语句残差", X.shape, flush=True)

prog = PsiProgram()
L = 39
w = prog.load_layer(L)["weights"]
gi = w["ffn_gate_inp_weight"].astype(np.float64)
gate, up, down = w["ffn_gate_exps_weight"], w["ffn_up_exps_weight"], w["ffn_down_exps_weight"]

# 按 token 位置切分：前 20 求基，后 7 留出
Xfit, Xheld = X[:20], X[20:]
sel_fit = sorted({int(e) for x in Xfit for e in np.argsort(-(gi @ x))[:8]})
rows_w = np.vstack([gate[sel_fit].reshape(-1, 2048), up[sel_fit].reshape(-1, 2048)]).astype(np.float32)
rt = torch.tensor(rows_w, device=DEV)
ev, V = torch.linalg.eigh((rt.T @ rt).cpu().double())     # 固定 2048×2048
P = V[:, -512:].numpy().T.astype(np.float64)
print("基", P.shape, "拟合专家", len(sel_fit), "留出 token", len(Xheld), flush=True)

# ---- 装进完整 life 模型 ----
lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
cfg = Config(vocab_size=lv.size, d=512, heads=1, dk=512, dv=512, ffn=1536,
             card_dim=512, chunk=8, window_max=128,
             pkm_layers=(), pkm_sub=64, pkm_heads=2, pkm_k=4, pkm_dq=128, n_sink=1)
m = LifeModel(cfg, lv.end_ids).eval().to(DT).to(DEV)
with torch.no_grad():
    for p_ in m.parameters():
        p_.zero_()
    m.fnorm.weight.data.fill_(1.0)
    # 归一化增益必须置1：parameters().zero_() 会把 n1/n2/onorm 增益清零 ⇒ 信号恒0（已踩三次）
    for name, mod in m.named_modules():
        if hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim == 1:
            mod.weight.data.fill_(1.0)
    for blk in m.blocks:
        if hasattr(blk.mix, "wo"):
            blk.mix.wo.weight.data.zero_()
        if hasattr(blk.mix, "wb"):
            blk.mix.wb.bias.data.fill_(-20.0)
    # 输入 emb 置零：本步直接喂残差（下面用 hook 注入），不经词表
    m.emb.weight.data.zero_()

FFN_BLOCKS = [i for i, blk in enumerate(m.blocks) if hasattr(blk.ffn, "w3")]
print("稠密 FFN 块", FFN_BLOCKS, flush=True)


def install_experts(experts, weights):
    """把真实专家按 3+3+2 装进前三个稠密 FFN 块，路由权重编进 w3 列缩放。"""
    chunks = [experts[0:3], experts[3:6], experts[6:8]]
    ws = [weights[0:3], weights[3:6], weights[6:8]]
    for bi, (chunk, wj) in zip(FFN_BLOCKS[:3], zip(chunks, ws)):
        f = m.blocks[bi].ffn
        h = 512 * len(chunk)
        W1 = np.zeros((f.w1.weight.shape[0], 512))
        W2 = np.zeros_like(W1)
        W3 = np.zeros((512, f.w3.weight.shape[1]))
        for j, e in enumerate(chunk):
            g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
            W1[j*512:(j+1)*512] = g_ @ P.T
            W2[j*512:(j+1)*512] = u_ @ P.T
            W3[:, j*512:(j+1)*512] = (P @ d_) * float(wj[j])
        with torch.no_grad():
            f.w1.weight.data.zero_(); f.w2.weight.data.zero_(); f.w3.weight.data.zero_()
            f.w1.weight.data[:h] = torch.tensor(W1[:h], dtype=DT, device=DEV)
            f.w2.weight.data[:h] = torch.tensor(W2[:h], dtype=DT, device=DEV)
            f.w3.weight.data[:, :h] = torch.tensor(W3[:, :h], dtype=DT, device=DEV)


def source_moe(x):
    scores = gi @ x
    sel = np.argsort(-scores)[:8]
    ww = np.exp(scores[sel] - scores[sel].max()); ww /= ww.sum()
    xb = P @ x
    tot = np.zeros(512)
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        h = silu(g_ @ (P.T @ xb)) * (u_ @ (P.T @ xb))
        tot += ww[k] * (P @ (d_ @ h))
    return tot, sel, ww


res = {"design": "真几何进 life 完整前向，真实语句残差输入（非路由探针）",
       "input": "activations_long hc_mixed-39", "n_tokens": int(len(X)),
       "fit_tokens": int(len(Xfit)), "held_tokens": int(len(Xheld)),
       "basis_experts": len(sel_fit)}

for tag, Xs in (("fit", Xfit), ("held", Xheld)):
    cs = []
    for x in Xs:
        yt, sel, ww = source_moe(x)
        install_experts([int(e) for e in sel], ww)
        # life 完整前向：把真实残差投到 512 作为输入序列（单 token）
        xb = (P @ x).astype(np.float32)
        box = {}
        hk = m.blocks[FFN_BLOCKS[2]].ffn.register_forward_hook(
            lambda mo, i, o: box.__setitem__("last", o.detach().cpu().numpy()))
        lib = TorchLibrary(card_dim=512, dtype=DT, device=DEV)
        ctx = m.new_ctx(1, [lib], identity=[[]])
        with torch.no_grad():
            # 用 emb 注入：把 xb 写进 token0 的 emb 行
            m.emb.weight.data[0] = torch.tensor(xb, dtype=DT, device=DEV)
            m(torch.tensor([[0]], device=DEV), ctx, window=128)
        hk.remove()
        # 累积三块 FFN 的输出（残差式）
        acc = np.zeros(512)
        for bi in FFN_BLOCKS[:3]:
            b2 = {}
            h2 = m.blocks[bi].ffn.register_forward_hook(
                lambda mo, i, o, b2=b2: b2.__setitem__("o", o.detach().cpu().numpy()))
            with torch.no_grad():
                m(torch.tensor([[0]], device=DEV), ctx, window=128)
            h2.remove()
            acc += b2["o"][0, -1].astype(np.float64)
        cs.append(float(unit(acc) @ unit(yt)))
    res[f"{tag}_cos"] = [round(v, 4) for v in cs]
    res[f"{tag}_mean"] = round(float(np.mean(cs)), 4)
    print(f"{tag} 保真", [round(v, 4) for v in cs], flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)

# 存交付：真几何权重 + 基 + 配置（可复现装载）
ck = ROOT / "transfer_35b_9b" / "real_geometry_moe.pt"
torch.save(dict(cfg=cfg, state={k: v.detach().cpu() for k, v in m.state_dict().items()},
                P=P, experts_used=[int(e) for e in sel_fit], layer=L,
                design="w1=gate@P.T, w2=up@P.T, w3=P@down; 按输入真路由选8专家分3块"),
           ck, _use_new_zipfile_serialization=False)
print("saved", ck, flush=True)