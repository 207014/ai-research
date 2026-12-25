"""C3 可行性：零空间维度够否。正确雅可比收集。"""
import sys, json
from pathlib import Path
import numpy as np
import torch

LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(LIFE))
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.model.memory import PKMemory
from life.model import vocab as V
from life.train.data import load_vocab

CK = LIFE / "checkpoints" / "s2_d256.pt"
OUT = Path(r"C:\权重研究\reverse_35b\nullspace_feasibility.json")
FACTS = [("中国的首都是", "北京"), ("法国的首都是", "巴黎"), ("日本的首都是", "东京"),
         ("德国的首都是", "柏林"), ("英国的首都是", "伦敦"),
         ("熊猫爱吃", "竹子"), ("老虎爱吃", "肉"), ("兔子爱吃", "草"), ("猫爱吃", "鱼")]
CTRL = ["今天天气", "我去商店", "他说的话", "这个问题", "明天早上",
        "我们一起", "昨天下午", "他们都在", "这件事情", "为什么要"]

voc = load_vocab(str(CK / "vocab.json"))
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256,
             pkm_sub=128, pkm_dq=128)
sd = dict(torch.load(str(CK / "weights.pt"), weights_only=True)["model"])
sd.setdefault("pos_w", torch.zeros(()))
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(sd, strict=True)
m.eval()
pkms = [(li, b.ffn) for li, b in enumerate(m.blocks) if isinstance(b.ffn, PKMemory)]
D = cfg.d

read_dirs = {}

def collect(texts):
    for t in texts:
        ids = voc.encode(t)
        if not ids:
            continue
        lib = TorchLibrary(D)
        ctx = m.new_ctx(1, [lib], identity=[[]])
        grab = {}
        hooks = []
        for li, p in pkms:
            def mk(li, p):
                def pre(mo, inp):
                    x = inp[0].detach().reshape(-1, D)
                    idx, w, g = p.lookup(x)
                    grab[li] = (x, idx.cpu().numpy(), w.cpu().numpy(), g.cpu().numpy())
                return pre
            hooks.append(p.register_forward_pre_hook(mk(li, p)))
        with torch.no_grad():
            m(torch.tensor([ids]), ctx, window=256)
        for h in hooks:
            h.remove()
        for li, p in pkms:
            x, idx, w, g = grab[li]
            W2 = p.w2.weight.detach().numpy()
            W1 = p.w1.weight.detach().numpy()
            b1 = p.w1.bias.detach().numpy() if p.w1.bias is not None else 0.0
            for pos in range(idx.shape[0]):
                s1 = torch.nn.functional.silu(torch.tensor(x[pos].numpy() @ W1.T + b1)).numpy()
                for h in range(idx.shape[1]):
                    for kk in range(idx.shape[2]):
                        cell = int(idx[pos, h, kk])
                        coef = float(w[pos, h, kk] * g[pos, h])
                        J = coef * (W2 * s1[None, :])   # [D,D] 雅可比行
                        read_dirs.setdefault((li, cell), []).append(J)

collect(CTRL)
fact_cells = set()
for q, a in FACTS:
    ids = voc.encode(q + a)
    lib = TorchLibrary(D); ctx = m.new_ctx(1, [lib], identity=[[]])
    for li, p in pkms:
        p.record = []
    with torch.no_grad():
        m(torch.tensor([ids]), ctx, window=256)
    for li, p in pkms:
        for r in p.record:
            for gc in r.reshape(-1).tolist():
                fact_cells.add((li, int(gc)))
        p.record = None
shared = [k for k in fact_cells if k in read_dirs]
ranks, nulls = [], []
for key in shared:
    R = np.concatenate(read_dirs[key], axis=0)
    s = np.linalg.svd(R, compute_uv=False)
    r = int((s > 1e-6 * s[0]).sum())
    ranks.append(r); nulls.append(D - r)
res = dict(n_fact_cells=len(fact_cells), n_shared=len(shared), D=D,
           readout_rank_median=int(np.median(ranks)), readout_rank_max=int(np.max(ranks)),
           null_dim_median=int(np.median(nulls)), null_dim_min=int(np.min(nulls)))
print(f"事实格{len(fact_cells)} 共享{len(shared)}", flush=True)
print(f"日常读出秩 中位{res['readout_rank_median']} 最大{res['readout_rank_max']}", flush=True)
print(f"零空间维 中位{res['null_dim_median']} 最小{res['null_dim_min']} (D={D})", flush=True)
with OUT.open("w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("saved", OUT, flush=True)