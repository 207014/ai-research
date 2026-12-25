"""Second sizing bench: what do window=512 and a bigger sparse memory cost in step time?
Each line changes ONE knob against the d=512 baseline (1.54 s/step). ASCII output."""
import sys, time, random
sys.path.insert(0, "D:/研究/life")
import torch
import psutil
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.train.data import load_vocab, make_stream, load_texts
from life.train.train import StreamSource, make_opt, set_lr

torch.set_num_threads(14)
CK = "D:/研究/life/checkpoints/"
voc = load_vocab(CK + "s5_d256.pt/vocab.json")
tr, wi = load_texts("D:/语料/四类预训练语料_最终整理", ["01_中文语料"], limit=20000)


def run(tag, d=512, heads=8, ffn=1536, steps=6, T=256, B=4, pkm_sub=256, win=(64, 128, 256), wmax=256):
    dk = dv = d // heads
    cfg = Config(vocab_size=voc.size, d=d, heads=heads, dk=dk, dv=dv, ffn=ffn, window_max=wmax,
                 window_train=win, card_dim=d, pkm_sub=pkm_sub, pkm_dq=d // 2)
    torch.manual_seed(0)
    m = LifeModel(cfg, voc.end_ids)
    src = StreamSource(make_stream(tr, voc), B=B, seed=1)
    ctx = m.new_ctx(B, [TorchLibrary(cfg.card_dim) for _ in range(B)])
    opts = make_opt(m, 2e-3, 0.01)
    m.train()
    ts = []
    for i in range(steps):
        set_lr(opts, 2e-3, i, 100)
        x, y, _ = src.next(T)
        ctx.detach()
        t = time.perf_counter()
        out = m(x, ctx, targets=y, window=random.choice(cfg.window_train), opt={"train": True})
        loss = out["loss"] + (out["aux"]["ret_loss"] or 0.0)
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.grad is not None and not p.grad.is_sparse], 1.0)
        for o in opts:
            o.step()
        ts.append(time.perf_counter() - t)
    med = sorted(ts[2:])[len(ts[2:]) // 2]
    rss = psutil.Process().memory_info().rss / 2**30
    print(f"{tag:34s} | params {m.param_count()/1e6:6.1f}M | sec/step {med:.2f} | tok/s {T*B/med:5.0f} | rss {rss:.1f}GB", flush=True)
    del m, ctx, opts


which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("all", "base"):   run("d512 base win64-256 pkm256")
if which in ("all", "w512"):   run("d512 win128-512", win=(128, 256, 512), wmax=512)
if which in ("all", "pkm512"): run("d512 pkm_sub=512 (262k slots)", pkm_sub=512)
if which in ("all", "b8"):     run("d512 T256 B8", B=8)
if which in ("all", "t512"):   run("d512 T512 B4", T=512)
