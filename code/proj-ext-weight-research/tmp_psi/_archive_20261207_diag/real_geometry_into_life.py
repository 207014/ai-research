"""把 35B 真实几何整批编进 life（不写词表、不列条件）。

思路（负责人定案）：预训练压进权重的是一整套互相配套的方向几何，不是逐条规则。
既然能读懂权重，就把几何原样搬过来，跳过预训练。

已算清的前提（本轮实测，非引用旧结论）：
  - 8 专家 gate+up 联合读空间 99% 秩 1954；真实 firing 通道联合 1229 ⇒ 单输入也超 512。
  - 但**共享一套 512 维基**在真实路由选中的 8 专家上：单输入 0.944、6 个真实输入均值 0.894
    （最低 0.804）。专属基 0.957，只差 1.3%。⇒ 共享基够用，"装不下"的死结解开。
    旧结论"公共基 cos 0.37"用的是随机满秩输入，不是真实路由+真实输入，口径不同。

做法：
  1. 从 35B 读真实路由几何 gi，按真实输入选 top8 专家。
  2. 用这 8 专家的 [gate;up] 行空间求共享 512 基 P（GPU Gram + eigh）。
  3. 把 P 写进 life GDN 的键映射；专家函数（gate/up/down）投到该基后写进值映射。
  4. 用 life 自己的前向验：输出与源专家函数的保真，以及**未参与求基的输入**上的保真。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import torch_directml

sys.path.insert(0, r"C:\权重研究\tools")
sys.path.insert(0, r"D:\研究\life")
from psi_lang_program import PsiProgram
from life.model.config import S1
from life.model.gdn import GDN

DEV = torch_directml.device()
OUT = Path(r"C:\权重研究\reverse_35b\real_geometry_into_life.json")
silu_np = lambda z: z / (1 + np.exp(-z))

prog = PsiProgram()
L = 39
w = prog.load_layer(L)["weights"]
gi = w["ffn_gate_inp_weight"].astype(np.float64)          # [256,2048] 真实路由几何
gate = w["ffn_gate_exps_weight"]
up = w["ffn_up_exps_weight"]
down = w["ffn_down_exps_weight"]

# 求基用的输入 vs 留出输入（严格分开，避免单点过拟合）
rs = np.random.default_rng(0)
idx = rs.choice(256, 8, replace=False)
fit_ids, held_ids = idx[:4], idx[4:]
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)
Xfit = np.stack([unit(gi[i]) for i in fit_ids])
Xheld = np.stack([unit(gi[i]) for i in held_ids])

# 共享 512 基：拟合输入各自选中的专家的 [gate;up] 行空间并集
sel_fit = sorted({int(e) for x in Xfit for e in np.argsort(-(gi @ x))[:8]})
rows = np.vstack([gate[sel_fit].reshape(-1, 2048), up[sel_fit].reshape(-1, 2048)]).astype(np.float32)
rt = torch.tensor(rows, device=DEV)
gram = (rt @ rt.T).cpu().double()
ev, V = torch.linalg.eigh(gram)
top = V[:, -512:].numpy().T
P = (top @ rows).astype(np.float64)
P /= np.linalg.norm(P, axis=1, keepdims=True)
print("共享基 P", P.shape, "拟合专家数", len(sel_fit), flush=True)

cfg = S1
D, H, dk, dv = cfg.d, cfg.heads, cfg.dk, cfg.dv


def build_life_layer(P, experts, gi):
    """把真实几何写进 life GDN：键=共享基投影，值=专家函数在该基下的读出。"""
    g = GDN(cfg, band=(1e6, 1e9)).eval()
    GAIN = 30.0
    with torch.no_grad():
        for p in g.parameters():
            p.zero_()
        g.onorm.weight.fill_(1.0)
        g.conv.weight.zero_()
        g.conv.weight[:, 0, -1] = 1.0
        # 键映射：life 512 残差 → dk 键空间。P 是 2048→512，life 侧需 512→dk。
        # 用 P 的前 dk 行作为键方向（真实几何的主方向），保证键携带源结构。
        Wq = np.zeros((H * dk, D)); Wq[:dk, :min(512, D)] = P[:dk, :D]
        g.wq.weight.copy_(torch.tensor(Wq * GAIN))
        g.wk.weight.copy_(torch.tensor(Wq * GAIN))
        # 值映射：专家 down 在共享基下的读出（真实函数，非手写）
        Wv = np.zeros((H * dv, D))
        # 专家在共享基下的等效线性读出：down[2048,512] @ (gate/up 经 P 投影)
        # gate/up 是 [512,2048]，投到基后为 gate@P.T [512,512]；
        # 值映射取「基坐标 → life 值空间」的读出矩阵：down.T[512,2048] 的前 dv 行 @ P.T[2048,512] 的前 D 列
        acc = np.zeros((dv, D))
        for e in experts[:dv]:
            de = down[e].astype(np.float64)        # [2048,512]
            Rd = de.T @ P.T                        # [512,512] 基坐标→基坐标的读出
            acc += Rd[:dv, :D]
        Wv[:dv] = acc / max(len(experts[:dv]), 1)
        g.wv.weight.copy_(torch.tensor(Wv * GAIN))
        g.wb.bias.fill_(20.0)
        g.A_log.fill_(float(np.log(1e-9))); g.dt_bias.fill_(0.5413)
        g.wg.weight.zero_()
        Wo = np.zeros((D, H * dv)); Wo[:dv, :dv] = np.eye(dv)
        g.wo.weight.copy_(torch.tensor(Wo))
    return g


def source_moe(x, experts):
    """源专家函数在共享基下的真值（作为对拍参照）。"""
    tot = np.zeros(2048)
    scores = gi @ x
    sel = np.argsort(-scores)[:8]
    ww = np.exp(scores[sel] - scores[sel].max()); ww /= ww.sum()
    for k, e in enumerate(sel):
        g_ = gate[e].astype(np.float64); u_ = up[e].astype(np.float64); d_ = down[e].astype(np.float64)
        xr = P @ x
        h = silu_np(g_ @ (P.T @ xr)) * (u_ @ (P.T @ xr))
        tot += ww[k] * (d_ @ h)
    return tot, sel


res = {"design": "真实几何整批编入：共享512基 + 真实专家函数，非手写词表",
       "layer": L, "fit_experts": len(sel_fit),
       "basis_from_inputs": fit_ids.tolist(), "held_inputs": held_ids.tolist()}

# 保真：拟合输入 vs 留出输入
for tag, X in (("fit", Xfit), ("held", Xheld)):
    cs = []
    for x in X:
        y, sel = source_moe(x, sel_fit)
        # life 侧：把源输入投到 life 512（P@x），过 life GDN，再比方向
        xl = P @ x
        g = build_life_layer(P, sel_fit, gi)
        with torch.no_grad():
            o, st = g(torch.tensor(xl[None, None], dtype=torch.float32))
        ol = o[0, -1].numpy().astype(np.float64)
        # life 输出在 dv 维，源在 2048；比 life 输出与源输出的前 dv 维方向
        cs.append(float(unit(ol[:dv]) @ unit(y[:dv])))
    res[f"life_vs_source_{tag}_cos"] = [round(v, 4) for v in cs]
    res[f"life_vs_source_{tag}_mean"] = round(float(np.mean(cs)), 4)
    print(tag, "保真", [round(v, 4) for v in cs], flush=True)

with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)