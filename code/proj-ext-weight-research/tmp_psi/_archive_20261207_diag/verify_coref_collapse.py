# 只读探针：骨架指代律（GDN 承载）在真实 life 前向里的 k/q/beta/S 演化。
# 验证：rank-1 键经 gdn.py:90-91 的 L2 normalize 后是否全部塌成同一方向（选择性归零），
# 以及同拍写读是否让代词位读出的是自己而非主语。不改任何源码。
import sys, json
import numpy as np
import torch

sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

sk = Skeleton()
lv = sk.lv
subjects = ["小明", "小红", "小刚", "小丽", "老师", "医生", "猫", "狗"]
pronouns = ["他", "她", "它"]
sk.install_coreference(subjects, pronouns)
m = sk.m
g = m.blocks[6].mix

seq_words = ["小明", "说", "他"]
ids = [lv.encode(w)[0] for w in seq_words]

grab = {}
def hook(mod, inp, out):
    # GDN.forward 返回 (o, {"S":..., "conv":...})；inp[0]=n1(x)
    grab["x"] = inp[0].detach().clone()
    grab["S"] = out[1]["S"].detach().clone()
h = g.register_forward_hook(hook)

# 手动复算该层 q/k/beta（与 gdn.forward 相同路径），逐 token 记录
with torch.no_grad():
    x = m.emb(torch.tensor([ids]))
    for l in range(m.cfg.n_lo):
        x, _ = m.blocks[l](x, None)
    # 走到 block6 需要完整前向（含 A3 写 B 缓冲）——直接跑整模型，hook 抓 block6 输入
    from life.model.lib import TorchLibrary
    lib = TorchLibrary(card_dim=512, dtype=sk.dtype)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    o = m(torch.tensor([ids]), ctx, window=128)
h.remove()

xin = grab["x"][0].detach()  # [T,512] block6 的 n1(x)
T = xin.shape[0]
with torch.no_grad():
    qkv = torch.cat([g.wq(xin), g.wk(xin), g.wv(xin)], -1)
    # conv 当前拍 tap=-1（骨架设 conv[:,0,-1]=1，其余 0）⇒ conv 输出 = 当前 qkv
    qkv_c = torch.nn.functional.silu(qkv)  # conv 恒等 + silu
    H, dk, dv = g.H, g.dk, g.dv
    q, k, v = qkv_c.split([H*dk, H*dk, H*dv], -1)
    q = torch.nn.functional.normalize(q.view(T, H, dk), dim=-1) * dk ** -0.5
    k = torch.nn.functional.normalize(k.view(T, H, dk), dim=-1)
    beta = torch.sigmoid(g.wb(xin))
S = grab["S"][0]  # [H,dk,dv] 末态

rep = {"seq": seq_words, "per_token": []}
for t in range(T):
    kt = k[t, 0].numpy(); qt = q[t, 0].numpy()
    rep["per_token"].append({
        "word": seq_words[t],
        "k_unit_nonzero_dims": int((np.abs(kt) > 1e-9).sum()),
        "k_unit_argmax_dim": int(np.argmax(np.abs(kt))),
        "k_unit_value_at_ri": round(float(kt[dk-1]), 6),
        "q_unit_value_at_ri": round(float(qt[dk-1]), 6),
        "beta": round(float(beta[t, 0]), 6),
    })
# 键两两 |cos|（应全=1 ⇒ 同键）
K = k[:, 0, :].numpy()
cosmat = np.abs(K @ K.T)
rep["key_pair_abs_cos_min"] = float(cosmat.min())
# S 的 ri 行与哪个词 emb 最近（wo 只写 O 区，v=emb 前 dv 维）
srow = S[0, dk-1, :dv].numpy()
E = sk.E[:, :dv]
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
sn = srow / (np.linalg.norm(srow) + 1e-9)
sims = En @ sn
top = np.argsort(-sims)[:3]
rep["S_ri_row_nearest"] = [(lv.decode([int(i)]), round(float(sims[i]), 4)) for i in top]
rep["S_ri_row_norm"] = float(np.linalg.norm(srow))
# 末位（代词位）O 区读出预测
hO = o["h"][0, -1].numpy()[256:384]
pred = int(np.argmax(sk.enO @ (hO / (np.linalg.norm(hO) + 1e-9))))
rep["read_O_at_pronoun"] = lv.decode([pred])
print(json.dumps(rep, ensure_ascii=False, indent=1))
with open(r"C:\权重研究\tmp_psi\verify_coref_collapse.json", "w", encoding="utf-8") as f:
    json.dump(rep, f, ensure_ascii=False, indent=1)