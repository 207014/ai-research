"""Measure (not guess) for the S1 sizing decision. For each candidate width: param count, real
seconds per training step at T=256,B=4, and peak memory. Small step counts; CPU; no checkpoint writes.
ASCII output. Runs serially so the numbers do not contaminate each other."""
import sys, time, random
sys.path.insert(0, "D:/研究/life")
import torch
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.train.data import load_vocab, make_stream, load_texts

torch.set_num_threads(14)
CK = "D:/研究/life/checkpoints/"
voc = load_vocab(CK + "s5_d256.pt/vocab.json")
tr, wi = load_texts("D:/语料/四类预训练语料_最终整理", ["01_中文语料"], limit=20000)


def run(d, heads, ffn, steps=6, T=256, B=4, pkm_sub=128, win=(64, 128, 256), wmax=256, n_ident=2):
    dk = dv = d // heads
    cfg = Config(vocab_size=voc.size, d=d, heads=heads, dk=dk, dv=dv, ffn=ffn, window_max=wmax,
                 window_train=win, card_dim=d, pkm_sub=pkm_sub, pkm_dq=d // 2)
    torch.manual_seed(0)
    m = LifeModel(cfg, voc.end_ids)
    from life.train.train import StreamSource, make_opt, set_lr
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
        opts[0].zero_grad(set_to_none=True); opts[1].zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.grad is not None and not p.grad.is_sparse], 1.0)
        for o in opts:
            o.step()
        ts.append(time.perf_counter() - t)
    P = m.param_count()
    mem = torch.zeros(1).element_size() * 0
    import psutil
    rss = psutil.Process().memory_info().rss / 2**30
    n_dense = sum(p.numel() for n, p in m.named_parameters() if n != "mem_values.weight")
    print(f"d={d} heads={heads} ffn={ffn} pkm_sub={pkm_sub} | params {P/1e6:.1f}M (dense {n_dense/1e6:.1f}M) | "
          f"sec/step(steady) {sorted(ts[2:])[len(ts[2:])//2]:.2f} | tok/s {T*B/sorted(ts[2:])[len(ts[2:])//2]:.0f} | rss {rss:.1f}GB", flush=True)
    del m, ctx, opts
    return P, sorted(ts[2:])[len(ts[2:]) // 2]


which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("all", "a"):
    run(256, 4, 768, pkm_sub=128)
if which in ("all", "b"):
    run(512, 8, 1536, pkm_sub=256)
if which in ("all", "c"):
    run(768, 12, 2304, pkm_sub=256)
if which in ("all", "d"):
    run(1024, 16, 3072, pkm_sub=256)
