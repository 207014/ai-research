"""说人话层连续编译（满足46号checklist）：键=life真前向q（GDN累积上下文,连续可分），
值=语料该位置真实下一词emb。PKM kmeans写值表（massive法）。开放生成逐拍前向产q→读值→tied logits。
非查表：未见前缀q连续⇒近邻泛化。零训练。18线程90%。

先小语料(2M字)算验取回+开放连贯，再扩。
"""
import sys, json, time, os
from pathlib import Path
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
OUT = Path(r"C:\权重研究\reverse_35b\continuous_transfer.json")
CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
D, CHAR_BUDGET, NSUB, HALF = 512, 2_000_000, 1024, 64
ALPHA = float(os.environ.get("ALPHA", "16"))
NPOS = int(os.environ.get("NPOS", "20000"))   # 编译位置数（q捕获成本）
t0 = time.time()
vocab = BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")

docs, chars = [], 0
with CORPUS.open(encoding="utf-8", errors="replace") as f:
    for line in f:
        t = json.loads(line)["text"]; docs.append(t); chars += len(t)
        if chars >= CHAR_BUDGET: break
tok = [vocab.encode(t) for t in docs if len(vocab.encode(t)) > 4]
cut = int(len(tok) * 0.8)
train, held = tok[:cut], tok[cut:]

# emb：tied 读出锚。用随机正交 emb（零训练,词身份可分）——统计值=下一词emb
torch.manual_seed(0)
emb = torch.nn.functional.normalize(torch.randn(vocab.size, D), dim=1)
cfg = Config(vocab_size=vocab.size, d=D, heads=1, dk=D, dv=D, ffn=D, card_dim=D, chunk=8,
             window_max=128, pkm_layers=(5,), pkm_sub=NSUB, pkm_heads=1, pkm_k=8, pkm_dq=128, n_sink=1)
m = LifeModel(cfg, vocab.end_ids); m.emb.weight.data = emb.clone(); m.eval()
pkm = m.blocks[5].ffn
cap = {}
_pf = pkm.forward
def capf(x):
    xf = x.reshape(-1, D)
    q = pkm.qn(pkm.wq(xf).view(-1, 1, 2, HALF))
    cap['q'] = q.detach().clone(); return _pf(x)
pkm.forward = capf

# ---- 捕获训练位置 q + 下一词 ----
rng = np.random.default_rng(0)
pos = [(di, j) for di, ids in enumerate(train) for j in range(1, len(ids))]
rng.shuffle(pos); pos = pos[:NPOS]
QQ, NX = [], []
with torch.no_grad():
    for di, j in pos:
        ids = train[di][:j]
        ctx = m.new_ctx(1, [TorchLibrary(D)]); ctx.write = False
        m(torch.tensor([ids]), ctx, window=128)
        QQ.append(cap['q'][-1].numpy().reshape(-1)); NX.append(train[di][j])
QQ = np.stack(QQ); NX = np.array(NX)
print(f"捕获q {len(QQ)} {time.time()-t0:.0f}s", flush=True)
q1 = QQ[:, :HALF]; q2 = QQ[:, HALF:]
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
vals = emb[NX].numpy()
Vt = np.zeros((NSUB * NSUB, D)); cnt = np.zeros(NSUB * NSUB)
for i in range(len(QQ)):
    Vt[cell[i]] += vals[i]; cnt[cell[i]] += 1
coll = len(cell) - len(np.unique(cell))
cnt[cnt == 0] = 1; Vt /= cnt[:, None]
pkm.forward = _pf
pkm.values[0].weight.data = torch.tensor(Vt, dtype=torch.float32)
pkm.k1.data = torch.tensor(c0[None], dtype=torch.float32)
pkm.k2.data = torch.tensor(c1[None], dtype=torch.float32)
pkm.w1.weight.data.zero_(); pkm.w1.bias = nn.Parameter(torch.full((D,), 3.))
gv = float(torch.nn.functional.silu(torch.tensor(3.)))
pkm.w2.weight.data = torch.eye(D) * ALPHA / gv
pkm.wg.weight.data.zero_(); pkm.wg.bias.data = torch.full((1,), 10.)
print(f"PKM 碰撞{coll}/{len(cell)} {time.time()-t0:.0f}s", flush=True)

# ---- 开放生成：逐拍真前向 ----
allowed = list(vocab.end_ids) + list(range(V.N_SPECIAL, vocab.size))
def gen(prefix, n=20):
    ids = vocab.encode(prefix)
    ctx = m.new_ctx(1, [TorchLibrary(D)]); ctx.write = False
    out = []
    with torch.no_grad():
        lg = m(torch.tensor([ids]), ctx, window=128)["logits"][0, -1]
        for _ in range(n):
            sel = torch.full_like(lg, float("-inf")); sel[allowed] = lg[allowed]
            t = int(sel.argmax())
            if t in vocab.end_ids: break
            out.append(t); lg = m(torch.tensor([[t]]), ctx, window=128)["logits"][0, -1]
    return vocab.decode(out)

samples = {p: gen(p) for p in ["今天天气", "我们一起去", "中国的首都是", "他说的话", "我喜欢"]}
for p, o in samples.items(): print(f"{p} → {o!r}", flush=True)
# held-out 下一词 top1（连续泛化,非查表）
hit = tot = 0
with torch.no_grad():
    for ids in held[:200]:
        ctx = m.new_ctx(1, [TorchLibrary(D)]); ctx.write = False
        for j in range(1, len(ids)):
            lg = m(torch.tensor([ids[:j]]), ctx, window=128)["logits"][0, -1]
            sel = torch.full_like(lg, float("-inf")); sel[allowed] = lg[allowed]
            hit += (int(sel.argmax()) == ids[j]); tot += 1
            ctx = m.new_ctx(1, [TorchLibrary(D)]); ctx.write = False
res = dict(alpha=ALPHA, npos=len(QQ), collisions=int(coll), heldout_next_top1=hit/max(tot,1),
           heldout_n=tot, samples=samples, seconds=round(time.time()-t0,1))
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("heldout next top1", round(hit/max(tot,1),4), "saved", flush=True)