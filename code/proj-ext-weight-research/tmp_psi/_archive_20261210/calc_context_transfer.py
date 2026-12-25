"""说人话层：语料上下文 k 阶转移写 PKM，键=前向查询（带上下文），值=下一词 emb，tied 读出。
算 k=1..4 的覆盖/取回/碰撞权衡 + 开放生成连贯度。零训练。CPU。

键构造（非裸emb）：把前 k 词喂 life 前向，捕获 PKM 查询 q（上下文化）。
但前向查询依赖模型权重——零训练下用「emb 加权和+位置衰减」作上下文键的解析近似？
不：须真前向。用 massive 法：模型 GDN 置零直通时，前向查询=末词 emb 的半投影（无上下文）⇒ 退化为 bigram。
要上下文键须 GDN 快权重真工作（累积前词）。故本步用「前 k 词 emb 的固定加权和」作上下文键（解析，零训练），
k 阶 n-gram 计数存值=下一词 emb。这是上下文转移的权重编译（非学习）。
"""
import sys, json, time, os
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"D:\研究\life")
from life.model.config import Config
from life.model.model import LifeModel
from life.model.memory import PKMemory
from life.model.lib import TorchLibrary
from life.model.vocab import BPEVocab
from life.model import vocab as V

torch.set_num_threads(18)
OUT = Path(r"C:\权重研究\reverse_35b\context_transfer.json")
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
D, TOP, CHAR_BUDGET, HALF = 512, 8192, 8_000_000, 64
NSUB = int(os.environ.get("NSUB", "1024"))
K = int(os.environ.get("K", "3"))
ALPHA = float(os.environ.get("ALPHA", "16"))
t0 = time.time()
vocab = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")

docs, chars = [], 0
with CORPUS.open(encoding="utf-8", errors="replace") as f:
    for line in f:
        t = json.loads(line)["text"]; docs.append(t); chars += len(t)
        if chars >= CHAR_BUDGET: break
tok = [vocab.encode(t) for t in docs]
cut = int(len(tok) * 0.8)
train, held = tok[:cut], tok[cut:]
flat = torch.tensor([t for i in train for t in i], dtype=torch.long)
uni = torch.zeros(vocab.size); uni.index_add_(0, flat, torch.ones(flat.numel()))
freq = torch.topk(uni, TOP).indices
freqset = set(freq.tolist())
# emb：用共现 PPMI SVD（同前）
slot = torch.full((vocab.size,), -1, dtype=torch.long); slot[freq] = torch.arange(TOP)
L, R = slot[flat[:-1]], slot[flat[1:]]
keep = (L >= 0) & (R >= 0)
cooc = torch.zeros(TOP * TOP); cooc.index_add_(0, L[keep] * TOP + R[keep], torch.ones(int(keep.sum())))
cooc = cooc.reshape(TOP, TOP)
tot, rs, cs = cooc.sum(), cooc.sum(1, keepdim=True), cooc.sum(0, keepdim=True)
ppmi = torch.clamp(torch.log(torch.clamp(cooc * tot / (rs * cs + 1e-9), min=1e-9)), min=0)
torch.manual_seed(0)
om = torch.randn(TOP, D + 32); s = ppmi @ om
for _ in range(2): s = ppmi @ (ppmi.T @ s)
q, _ = torch.linalg.qr(s)
small = (q.T @ ppmi) @ (ppmi.T @ q)
ev, evec = np.linalg.eigh(small.numpy().astype(np.float64))
order = np.argsort(ev)[::-1][:D]; sing = np.sqrt(np.maximum(ev[order], 1e-12))
vec = (ppmi.T @ (q @ torch.tensor(evec[:, order], dtype=torch.float32))) / torch.tensor(sing, dtype=torch.float32)
emb = torch.zeros(vocab.size, D); emb[freq] = torch.nn.functional.normalize(vec, dim=1)
print(f"emb {time.time()-t0:.0f}s K={K}", flush=True)

# ---- 上下文 k 阶计数：context=tuple(前k词) → 下一词计数 ----
ctx_count = defaultdict(lambda: defaultdict(int))
for ids in train:
    for j in range(K, len(ids)):
        c = tuple(ids[j - K:j])
        if all(t in freqset for t in c) and ids[j] in freqset:
            ctx_count[c][ids[j]] += 1
# 每上下文取最多下一词
MIN_COUNT = int(os.environ.get("MIN_COUNT", "1"))
MAX_CTX = int(os.environ.get("MAX_CTX", "0"))
pairs = [(c, max(d, key=d.get)) for c, d in ctx_count.items() if sum(d.values()) >= MIN_COUNT]
if MAX_CTX:
    pairs.sort(key=lambda cd: -sum(ctx_count[cd[0]].values()))
    pairs = pairs[:MAX_CTX]
print(f"上下文数 {len(pairs)}", flush=True)
# 上下文键 = 前k词 emb 加权和（位置衰减：近权重大）
def ctx_key(c):
    # 拼接 k*D 维保留全部上下文（各词均衡），再随机正交投影回 D（零训练,非学习）
    e = emb[list(c)].numpy().reshape(-1)
    return e


# 拼接维 k*D，投影矩阵在 PKM 装填处用 p0/p1 (D x HALF) 须改为 (k*D x HALF)
KD = K * D


keys = np.stack([ctx_key(c) for c, _ in pairs])
vals = np.stack([emb[nx].numpy() for _, nx in pairs])
# ---- PKM 装填（半键 kmeans）----
cfg = Config(vocab_size=vocab.size, d=D, heads=1, dk=D, dv=D, ffn=D, card_dim=D, chunk=8,
             window_max=128, pkm_layers=(5,), pkm_sub=NSUB, pkm_heads=1, pkm_k=8, pkm_dq=128, n_sink=1)
m = LifeModel(cfg, vocab.end_ids); m.emb.weight.data = emb.clone()
for li in [0, 1, 2, 4, 6]:
    g = m.blocks[li].mix
    g.wo.weight.data.zero_(); g.wb.weight.data.zero_(); g.wb.bias = nn.Parameter(torch.full((1,), -10.))
    g.wg.weight.data.zero_(); g.A_log.data = torch.full((1,), -10.); g.conv.weight.data.zero_(); g.conv.weight.data[:, 0, -1] = 1.
for blk in m.blocks:
    if hasattr(blk.ffn, "w3"): blk.ffn.w3.weight.data.zero_()
for li in [3, 7]:
    sw = m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
m.fnorm.weight.data = torch.ones(D); m.eval()
pkm = m.blocks[5].ffn
g = torch.Generator().manual_seed(0)
p0 = torch.linalg.qr(torch.randn(KD, HALF, generator=g))[0].T
p1 = torch.linalg.qr(torch.randn(KD, HALF, generator=g))[0].T
pkm.wq = nn.Linear(KD, 2*HALF, bias=False); pkm.wq.weight.data = torch.cat([p0, p1], 0); pkm.qn.weight.data = torch.ones(HALF)
pkm.wg = nn.Linear(KD, 1, bias=True); pkm.wg.weight.data.zero_(); pkm.wg.bias.data = torch.full((1,), 10.)
pkm.w1.weight.data.zero_(); pkm.w1.bias = nn.Parameter(torch.full((D,), 3.))
gv = float(torch.nn.functional.silu(torch.tensor(3.)))
pkm.w2.weight.data = torch.eye(D) * ALPHA / gv
q1 = keys @ p0.numpy().T; q2 = keys @ p1.numpy().T
q1 /= np.linalg.norm(q1, axis=1, keepdims=True) + 1e-9
q2 /= np.linalg.norm(q2, axis=1, keepdims=True) + 1e-9


def kmeans(X, k, it=25):
    cc = X[np.random.default_rng(0).choice(len(X), k, replace=False)].copy()
    for _ in range(it):
        lab = (X @ cc.T).argmax(1)
        for c in range(k):
            mm = lab == c
            if mm.sum(): cc[c] = X[mm].mean(0)
        cc /= np.linalg.norm(cc, axis=1, keepdims=True) + 1e-9
    return (X @ cc.T).argmax(1), cc


r0, c0 = kmeans(q1, NSUB); r1, c1 = kmeans(q2, NSUB)
cell = r0 * NSUB + r1
Vt = np.zeros((NSUB * NSUB, D)); cnt = np.zeros(NSUB * NSUB)
freqw = np.array([sum(ctx_count[c].values()) for c, _ in pairs], dtype=np.float64)
for i in range(len(keys)):
    Vt[cell[i]] += vals[i] * freqw[i]; cnt[cell[i]] += freqw[i]
coll = len(cell) - len(np.unique(cell))
cnt[cnt == 0] = 1; Vt /= cnt[:, None]
pkm.values[0].weight.data = torch.tensor(Vt, dtype=torch.float32)
pkm.k1.data = torch.tensor(c0[None], dtype=torch.float32)
pkm.k2.data = torch.tensor(c1[None], dtype=torch.float32)
print(f"PKM 碰撞{coll}/{len(cell)} {time.time()-t0:.0f}s", flush=True)

# ---- 开放生成：上下文键须用「生成中的前k词」实时算 ----
allowed = list(vocab.end_ids) + list(range(V.N_SPECIAL, vocab.size))


def gen(prefix, n=20):
    ids = vocab.encode(prefix)
    lib = TorchLibrary(D); ctx = m.new_ctx(1, [lib], identity=[[]]); ctx.write = False
    seq = list(ids)
    out = []
    with torch.no_grad():
        lg = m(torch.tensor([ids]), ctx, window=128)["logits"][0, -1]
        for _ in range(n):
            sel = torch.full_like(lg, float("-inf")); sel[allowed] = lg[allowed]
            t = int(sel.argmax())
            if t in vocab.end_ids: break
            out.append(t); seq.append(t)
            lg = m(torch.tensor([[t]]), ctx, window=128)["logits"][0, -1]
    return vocab.decode(out)


# 注意：模型前向的 PKM 查询=末词 emb 半投影（GDN置零无上下文）⇒ 与上下文键不匹配!
# 须让前向查询=上下文键。改 pkm.wq 使查询=加权和? 前向只给末词 x。上下文在 GDN 快权重里。
# 零训练正路：开 GDN 快权重累积（不置零 wo），让 h 携带上下文。但 GDN 随机权重动力学不可控。
# 折中验：直接以 ctx_key 查 PKM（绕过前向）验取回+连贯，证明上下文转移值可用；前向接通另步。
def gen_ctx(prefix, n=20):
    seq = vocab.encode(prefix)
    out = []
    with torch.no_grad():
        for _ in range(n):
            c = tuple(seq[-K:]) if len(seq) >= K else tuple(seq)
            if len(c) < K or not all(t in freqset for t in c):
                break
            kq = torch.tensor(ctx_key(c)[None], dtype=torch.float32)
            idx, ww, gg = pkm.lookup(kq)
            read = (ww[..., None] * pkm.values[0].weight[idx.reshape(-1)].reshape(1, 1, pkm.k, D)).sum(2)
            read = (gg[..., None] * read).sum(1)[0]
            lg = read @ emb.T
            sel = torch.full_like(lg, float("-inf")); sel[allowed] = lg[allowed]
            t = int(sel.argmax())
            if t in vocab.end_ids: break
            out.append(t); seq.append(t)
    return vocab.decode(out)


samples = {p: gen_ctx(p) for p in ["今天天气很好", "我们一起去公园", "中国的首都是北京", "他说的话很有道理", "我喜欢吃苹果"]}
for p, o in samples.items(): print(f"{p} → {o!r}", flush=True)
# held-out 上下文 top1
hit = tot = 0
for ids in held:
    for j in range(K, len(ids)):
        c = tuple(ids[j - K:j])
        if c in ctx_count:
            tot += 1
            hit += (max(ctx_count[c], key=ctx_count[c].get) == ids[j])
res = dict(K=K, alpha=ALPHA, contexts=len(pairs), collisions=int(coll),
           heldout_ctx_top1=hit / max(tot, 1), heldout_n=tot, samples=samples,
           seconds=round(time.time() - t0, 1))
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("heldout ctx top1", round(hit / max(tot, 1), 4), "saved", flush=True)