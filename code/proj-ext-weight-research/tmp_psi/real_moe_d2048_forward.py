"""扩维到 d=2048：真实几何装进 life 完整前向，真实语句残差输入。
基 P[2048,2048] 满秩（P.T@P=I），结构同构 w1=gate@P.T, w2=up@P.T, w3=P@down。
验证：真实残差下，life 输出 vs 源 MoE，fit/held 保真。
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
OUT = Path(r"C:\权重研究\reverse_35b\real_moe_d2048_forward.json")
ROOT = Path(r"C:\权重研究")
silu = lambda z: z / (1 + np.exp(-z))
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)

# 真实语句残差
D = ROOT / "reverse_35b" / "activations_long"
if not (D / "manifest.jsonl").exists():  # 旧转储已移D(49号§5.3)
    D = Path(r"D:\权重研究_dump\old_activations_archive\activations_long")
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
ev, V = torch.linalg.eigh((rt.T @ rt).cpu().double())
P = V[:, -2048:].numpy().T.astype(np.float64)   # 满秩基
P /= np.linalg.norm(P, axis=1, keepdims=True)
print("满秩基", P.shape, "拟合专家", len(sel_fit), "留出 token", len(Xheld), flush=True)

# life d=2048 完整模型
lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
cfg = Config(vocab_size=lv.size, d=2048, heads=1, dk=2048, dv=2048, ffn=1536,
             card_dim=2048, chunk=8, window_max=128,
             pkm_layers=(), pkm_sub=64, pkm_heads=2, pkm_k=4, pkm_dq=128, n_sink=1)
m = LifeModel(cfg, lv.end_ids).eval().to(DT).to(DEV)
with torch.no_grad():
    for p_ in m.parameters():
        p_.zero_()
    m.fnorm.weight.data.fill_(1.0)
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
print("稠密 FFN 块", FFN_BLOCKS, flush=True)


def install_experts(experts, weights):
    chunks = [experts[0:3], experts[3:6], experts[6:8]]
    ws = [weights[0:3], weights[3:6], weights[6:8]]
    for bi, (chunk, wj) in zip(FFN_BLOCKS[:3], zip(chunks, ws)):
        f = m.blocks[bi].ffn
        h = 512 * len(chunk)
        W1 = np.zeros((f.w1.weight.shape[0], 2048))
        W2 = np.zeros_like(W1)
        W3 = np.zeros((2048, f.w3.weight.shape[1]))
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
    tot = np.zeros(2048)
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        h = silu(g_ @ x) * (u_ @ x)
        tot += ww[k] * (d_ @ h)
    return tot, sel, ww


res = {"design": "扩维 d=2048 满秩基，真实几何进 life 完整前向，真实语句残差",
       "d": 2048, "n_tokens": int(len(X)), "fit_tokens": int(len(Xfit)), "held_tokens": int(len(Xheld)),
       "basis_experts": len(sel_fit)}

for tag, Xs in (("fit", Xfit), ("held", Xheld)):
    cs = []
    for x in Xs:
        yt, sel, ww = source_moe(x)
        install_experts([int(e) for e in sel], ww)
        xb = (P @ x).astype(np.float32)
        acc = np.zeros(2048)
        for bi in FFN_BLOCKS[:3]:
            b2 = {}
            h2 = m.blocks[bi].ffn.register_forward_hook(
                lambda mo, i, o, b2=b2: b2.__setitem__("o", o.detach().cpu().numpy()))
            lib = TorchLibrary(card_dim=2048, dtype=DT, device=DEV)
            ctx = m.new_ctx(1, [lib], identity=[[]])
            with torch.no_grad():
                m.emb.weight.data[0] = torch.tensor(xb, dtype=DT, device=DEV)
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
