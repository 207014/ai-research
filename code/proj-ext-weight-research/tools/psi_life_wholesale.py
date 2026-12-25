"""Ψ-lang life 批量整体编译器（交付工具，2026-12-05）。

快路：提取的35B完整程序(complete_program.json 10240专家) → 写律编译器 → life全量灌。
跳过训练=编译。非逐条手编语料。批量编译+全量评估（非抽查）。

计算说明：编译数学(pinv/QR/SVD)用numpy LAPACK（DirectML缺这些算子，必需）；
捕获/评估前向用CPU float64（life小模型轻量权重写入计算，已证正确法，不卡机）。
life PyTorch前向GPU(DirectML)全移植=另列引擎工程（内部CPU张量+零权重edge-case bug，
可靠GPU推理路=Vulkan引擎，见记忆reference-local-benchmark-environment）。

用法：python tools/psi_life_wholesale.py
交付：transfer_35b_9b/life_wholesale_full.pt（模型权重+知识S快权重，全量专家功能）
"""
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import psi_life_primitives as P

torch.manual_seed(0)
ROOT = r"C:\权重研究"
lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb = np.load(f"{ROOT}/transfer_35b_9b/life_emb_str.npy").astype(np.float64)
surf2emb = {t: emb[i] for i, t in enumerate(lv.tokens)}
prog = json.load(open(f"{ROOT}/reverse_35b/complete_program.json", encoding="utf-8"))

def tembd(t):
    return surf2emb.get(t.strip())

# ---- 批量提取全量专家关联 ----
K, V, READIDS, META = [], [], [], []
for layer, experts in prog.items():
    for eid, e in experts.items():
        rd = [tembd(t) for t in e.get("read", []) if tembd(t) is not None and not t.startswith("[PAD")]
        wr = [tembd(t) for t in e.get("write", []) if tembd(t) is not None and not t.startswith("[PAD")]
        rids = []
        for t in e.get("read", []):
            if not t.startswith("[PAD"):
                ids = lv.encode(t.strip())
                if ids: rids += ids
        if rd and wr and rids:
            k = np.mean(rd, 0); v = np.mean(wr, 0)
            if np.linalg.norm(k) > 1e-6 and np.linalg.norm(v) > 1e-6:
                K.append(k / np.linalg.norm(k)); V.append(v / np.linalg.norm(v))
                READIDS.append(rids[:8]); META.append((layer, eid))
K = np.stack(K); V = np.stack(V); N0 = len(K)
Kn = K / np.linalg.norm(K, axis=1, keepdims=True)
keep, seen = [], []
for i in range(N0):
    if seen and np.max(Kn[seen] @ Kn[i]) > 0.99: continue
    seen.append(i); keep.append(i)
K = K[keep]; V = V[keep]; READIDS = [READIDS[i] for i in keep]; META = [META[i] for i in keep]
N = len(K)
print(f"[批量提取] 全量{N0} → 去重{N}独立专家关联", flush=True)

# ---- life模型 CPU float64 ----
d = 512
cfg = Config(vocab_size=lv.size, d=d, heads=1, dk=512, dv=512, ffn=512, chunk=8, window_max=128,
             card_dim=512, k_ret=4, ret_rounds=2, cand_m=16, unit_cap=24, min_gap=3, fan=4,
             hl_base=2.0, pkm_layers=(), pkm_sub=64, pkm_heads=2, pkm_k=4, pkm_dq=128)
m = LifeModel(cfg, lv.end_ids).eval().double()
m.emb.weight.data = torch.tensor(emb[:lv.size], dtype=torch.float64)
m.fnorm.weight.data = torch.ones(d, dtype=torch.float64)
H, dk, dv = cfg.heads, cfg.dk, cfg.dv
GL = [0, 1, 2, 4, 5, 6]
for li in GL: P.setup_gdn(m.blocks[li].mix, d, H, dk, dv, wo_scale=0.0)
for li in [3, 7]:
    swa = m.blocks[li].mix
    swa.wq.weight.data.zero_(); swa.wk.weight.data.zero_()
    swa.wv.weight.data = torch.eye(H*dv, d, dtype=torch.float64)
    swa.wo.weight.data = torch.eye(d, H*dv, dtype=torch.float64) * (0.5 if li == 3 else 0.0)
    swa.sink_k.data.zero_(); swa.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn, "w3"): blk.ffn.w3.weight.data.zero_()

# ---- 批量捕获read残差键 ----
R = P.capture_residual(m, 4, READIDS, lv)
print(f"[批量捕获] read残差键 {R.shape} rank{np.linalg.matrix_rank(R)}", flush=True)

# ---- PCA均衡6层路由 + 正交写律批量编译 ----
lab = P.pca_router(R, 6)
print(f"[路由] 6层分布{[int((lab==g).sum()) for g in range(6)]}", flush=True)
S_dict = {}
for gi, li in enumerate(GL):
    idx = np.where(lab == gi)[0]; ng = len(idx)
    if ng == 0: continue
    S, codes = P.orthogonal_recall(m, li, R[idx], V[idx], emb, scale=5.0)
    S_dict[li] = S.clone()
    P.inject_recall(m, li, S)
print(f"[批量编译] {N}关联→life 6层 完成", flush=True)

# ---- 全量批量评估 ----
en = emb[:lv.size] / np.linalg.norm(emb[:lv.size], axis=1, keepdims=True)
def recall(rids):
    lib = TorchLibrary(card_dim=cfg.card_dim, dtype=torch.float64)
    ctx = m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        o = m(torch.tensor([rids]), ctx, window=128)
    h = o["h"][0, -1].numpy(); h = h / (np.linalg.norm(h) + 1e-9)
    return int(np.argmax(en @ h))

ok = 0; cos_sum = 0.0
for i in range(N):
    top = recall(READIDS[i]); c = float(en[top] @ V[i])
    cos_sum += c; ok += (c > 0.5)
print(f"[全量评估] {N}关联 复现{ok}/{N}={ok/N*100:.1f}% (cos>0.5) 平均cos{cos_sum/N:.3f}", flush=True)

torch.save({"state_dict": m.state_dict(), "S_dict": S_dict, "cfg": cfg,
            "K": K, "V": V, "READIDS": READIDS, "META": META},
           f"{ROOT}/transfer_35b_9b/life_wholesale_full.pt")
print(f"[交付] life_wholesale_full.pt（{N}专家功能全量）", flush=True)