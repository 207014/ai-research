# 主线：d1536 整团native思考共存——归纳(A/B/O区)+知识(K区)同一条life原生前向，原生tied logits读出。
# 判据：归纳未见新序列仍全对(知识不干扰) + 知识概念位原生生成答案。分区不竞争。GPU。
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel

DEV = torch_directml.device()
if DEV.type == "cpu": raise RuntimeError("GPU required")
DT = torch.float32
D = 1536; HD = 1536; H = 1
A = slice(0, 384); B = slice(384, 768); O = slice(768, 1152); K = slice(1152, 1536)
KA = slice(1152, 1535); KFLAG = 1535

lv = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
bundle = r"C:\权重研究\transfer_35b_9b\token_io_d1536_20261207"
inp = np.load(bundle + r"\input_directions.npy").astype(np.float64)
lids = np.load(bundle + r"\life_ids.npy")
sem = np.zeros((lv.size, D)); sem[lids] = inp
nz = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
semA = nz(sem[:, :384])
E = np.zeros((lv.size, D)); E[:, A] = semA * 2.0; E[:, O] = semA * 2.0

pairs = [(a, b) for a, b, dom in json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json", encoding="utf-8"))
         if a != "X" and b != "Y" and lv.encode(a) and lv.encode(b) and len(lv.encode(a)) == 1 and len(lv.encode(b)) == 1]
pairs = list(dict.fromkeys(pairs))
ans = [b for _, b in pairs]
ae = np.stack([sem[lv.encode(b)[0]] for b in ans]); cc = ae - ae.mean(0)
Vt = np.linalg.svd(cc, full_matrices=False)[2]
Pk = np.zeros((383, D)); Pk[:min(len(Vt), 383)] = Vt[:383]
enK = nz(sem @ Pk.T)
E[:, KA] = enK[:, :383]

cfg = Config(vocab_size=lv.size, d=D, heads=H, dk=HD, dv=HD, ffn=512, card_dim=D, chunk=8,
             window_max=128, pkm_layers=(5,), pkm_sub=256, pkm_heads=1, pkm_k=1, pkm_dq=128, n_sink=1)
m = LifeModel(cfg, lv.end_ids).eval().to(DT).to(DEV)
T = lambda a: torch.tensor(np.asarray(a), dtype=DT, device=DEV)
m.emb.weight.data = T(E); m.fnorm.weight.data = torch.ones(D, dtype=DT, device=DEV)
for li in (0, 1, 2, 4, 6):
    g = m.blocks[li].mix
    g.wo.weight.data.zero_(); g.wb.weight.data.zero_()
    g.wb.bias = torch.nn.Parameter(torch.full((H,), -10.0, dtype=DT, device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data = torch.full((H,), -10.0, dtype=DT, device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:, 0, -1] = 1.0
for blk in m.blocks:
    if hasattr(blk.ffn, "w3"): blk.ffn.w3.weight.data.zero_()
F = 50.0 * np.sqrt(HD); half = HD // 2
freqs = 10000.0 ** (-np.arange(half) / half)
c = np.ones(HD) * 0.5; Rc = np.zeros(HD)
for i in range(half):
    co, si = np.cos(freqs[i]), np.sin(freqs[i])
    Rc[i] = co * c[i] - si * c[i + half]; Rc[i + half] = si * c[i] + co * c[i + half]
s3 = m.blocks[3].mix
s3.wq = torch.nn.Linear(D, HD, bias=True).to(DT).to(DEV); s3.wk = torch.nn.Linear(D, HD, bias=True).to(DT).to(DEV)
s3.wq.weight.data.zero_(); s3.wk.weight.data.zero_()
s3.wq.bias.data = T(c * 3.0 * F); s3.wk.bias.data = T(Rc * 3.0 * F)
WV = np.zeros((HD, D)); WO = np.zeros((D, HD)); WV[A, A] = np.eye(384); WO[B, A] = np.eye(384)
s3.wv.weight.data = T(WV); s3.wo.weight.data = T(WO); s3.sink_k.data.zero_(); s3.sink_v.data.zero_()
m.blocks[3].n1.weight.data[0:384] = 3.0
s7 = m.blocks[7].mix
WQ = np.zeros((HD, D)); WK = np.zeros((HD, D)); WV7 = np.zeros((HD, D)); WO7 = np.zeros((D, HD))
WQ[A, A] = np.eye(384); WK[A, B] = np.eye(384); WV7[A, A] = np.eye(384); WO7[O, A] = np.eye(384)
s7.wq.weight.data = T(WQ * F); s7.wk.weight.data = T(WK * F); s7.wv.weight.data = T(WV7); s7.wo.weight.data = T(WO7)
s7.sink_k.data.zero_(); s7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:768] = 5.0
m.blocks[7].n1.weight.data[1152:1536] = 0.0      # 归纳头不见K区
cut = int(np.ceil(np.log(1 / (np.pi / 61)) / np.log(10000.0) * half))
keep = np.ones(HD, dtype=bool); keep[:cut] = False; keep[half:half + cut] = False
kt = torch.tensor(~keep, device=DEV); s7.wq.weight.data[kt] = 0.0; s7.wk.weight.data[kt] = 0.0

# PKM5 知识 → K区
pkm = m.blocks[5].ffn; dq2 = cfg.pkm_dq // 2
WQD = np.zeros((cfg.pkm_heads * cfg.pkm_dq, D)); WQD[:64, :64] = np.eye(64); WQD[64:128, 128:192] = np.eye(64)
pkm.wq.weight.data = T(WQD); pkm.qn.weight.data = torch.ones(dq2, dtype=DT, device=DEV)
capq = {}; _pf = pkm.forward
def capf(x):
    xf = x.reshape(-1, D); q = pkm.qn(pkm.wq(xf).view(-1, cfg.pkm_heads, 2, dq2))
    capq["q"] = q.detach().clone(); return _pf(x)
pkm.forward = capf
QQ = []
with torch.no_grad():
    for a, b in pairs:
        lib = TorchLibrary(card_dim=D, dtype=DT, device=DEV); ctx = m.new_ctx(1, [lib], identity=[[]])
        m(torch.tensor([lv.encode(a)], device=DEV, dtype=torch.long), ctx, window=128)
        QQ.append(capq["q"][-1].cpu().numpy())
pkm.forward = _pf
QQ = np.stack(QQ); q1, q2 = nz(QQ[:, 0, 0, :]), nz(QQ[:, 0, 1, :])
def kmeans(X, k, it=40):
    rs = np.random.default_rng(0); cen = X[rs.choice(len(X), min(k, len(X)), replace=False)].copy()
    for _ in range(it):
        lab = (X @ cen.T).argmax(1)
        for ci in range(k):
            mk = lab == ci
            if mk.sum(): cen[ci] = X[mk].mean(0)
    cen = nz(cen); return cen, (X @ cen.T).argmax(1)
n = cfg.pkm_sub
c1, l1 = kmeans(q1, n); c2, l2 = kmeans(q2, n)
k1 = np.zeros((cfg.pkm_heads, n, dq2)); k2 = np.zeros((cfg.pkm_heads, n, dq2))
k1[0, :len(c1)] = c1; k2[0, :len(c2)] = c2
pkm.k1.data = T(k1); pkm.k2.data = T(k2)
V = np.zeros((n * n, D)); cnt = np.zeros(n * n)
for i, (a, b) in enumerate(pairs):
    gg = int(l1[i]) * n + int(l2[i]); V[gg, :383] += sem[lv.encode(b)[0]] @ Pk.T; cnt[gg] += 1
wrote = cnt > 0; V[wrote, :383] /= cnt[wrote, None]; V[wrote, 383] = 1.0
pkm.values[0].weight.data = T(V)
pkm.w1 = torch.nn.Linear(D, D, bias=True).to(DT).to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data = torch.full((D,), 3.0, dtype=DT, device=DEV)
gv = float(torch.nn.functional.silu(torch.tensor(3.0)))
W2 = np.zeros((D, D)); W2[KA, :383] = np.eye(383) * 20 / gv; W2[KFLAG, 383] = 20 / gv
pkm.w2.weight.data = T(W2); pkm.wg.weight.data.zero_()
pkm.wg.bias.data = torch.full((cfg.pkm_heads,), 10.0, dtype=DT, device=DEV)
m.emb.weight.data = T(E)

def native_top1(ids):
    lib = TorchLibrary(card_dim=D, dtype=DT, device=DEV); ctx = m.new_ctx(1, [lib], identity=[[]])
    with torch.no_grad():
        o = m(torch.tensor([ids], device=DEV, dtype=torch.long), ctx, window=128)
    return int(o["logits"][0, -1].argmax().item())

rs = np.random.default_rng(7)
content = [i for i in range(286, lv.size) if np.linalg.norm(semA[i]) > 0.5]
okI = 0
for _ in range(40):
    a, b, cc = rs.choice(content, 3, replace=False).tolist()
    okI += native_top1([a, b, cc, a]) == b
print(f"[共存] 归纳未见新序列 {okI}/40", flush=True)
okK = 0; rows = []
for a, b in pairs:
    p = native_top1(lv.encode(a))
    good = p == lv.encode(b)[0]; okK += good; rows.append((a, b, lv.decode([p]), good))
for a, b, p, good in rows[:15]:
    print(f"  {a}→{p} (期{b}) {'OK' if good else 'XX'}", flush=True)
print(f"[共存] 知识概念位原生生成 {okK}/{len(pairs)}", flush=True)
torch.save(dict(cfg=cfg, state={k: v.detach().cpu() for k, v in m.state_dict().items()},
                regions=dict(A=[0, 384], B=[384, 768], O=[768, 1152], K=[1152, 1536]), d=D, rope_cut=cut,
                design="d1536 native coexist: induction(O)+knowledge(K), native tied logits"),
           r"C:\权重研究\transfer_35b_9b\life_d1536_coexist_native.pt", _use_new_zipfile_serialization=False)
print("saved life_d1536_coexist_native.pt", flush=True)
