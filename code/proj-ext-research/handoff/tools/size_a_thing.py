"""Size the "one thing" for each course, measured (not guessed):
  - how big is a library entry, in tokens (per course)
  - how much does one life/window put into the library
  - how long does ONE sleep (consolidate) take, and what does the gate say
Uses trained checkpoints where they exist (s2 for articles, s3b for facts, s4b for arithmetic,
s5 for life) so the numbers describe models that can actually read the material.
Read-only. ASCII-safe."""
import sys, time, random, statistics
sys.path.insert(0, "D:/研究/life")
import torch
from life.model import vocab as V
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.run.life import Life
from life.run.sleep import Sleeper
from life.train import stages
from life.train.data import load_texts, load_records, load_vocab, make_stream
from life.train.train import StreamSource

torch.set_num_threads(14)
CK = "D:/研究/life/checkpoints/"
ROOT = "D:/语料/四类预训练语料_最终整理"


def load(ck):
    voc = load_vocab(CK + ck + "/vocab.json")
    cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768, window_max=256,
                 window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
    m = LifeModel(cfg, voc.end_ids)
    m.load_state_dict(torch.load(CK + ck + "/weights.pt", weights_only=True)["model"], strict=True)
    return m.eval(), voc, cfg


def day(m, voc, cfg, ids):
    lib = TorchLibrary(cfg.card_dim)
    ctx = m.new_ctx(1, [lib])
    with torch.no_grad():
        for a in range(0, len(ids), 256):
            m(torch.tensor([ids[a: a + 256]]), ctx, window=256)
    return lib


def describe(tag, lib, n_tok_read):
    world = [j for j in range(lib.n) if lib.source[j] in (V.SRC_WORLD, V.SRC_BODY, V.SRC_RESULT)]
    L = [len(lib.tokens[j]) for j in world]
    if not L:
        print(f"{tag:10s} read {n_tok_read:5d} tok -> lib {lib.n:4d} entries, 0 world-source"); return
    q = statistics.quantiles(L, n=4)
    print(f"{tag:10s} read {n_tok_read:5d} tok -> lib {lib.n:4d} entries ({len(L)} world-source) | "
          f"entry tokens: median {statistics.median(L):.0f}, quartiles {q[0]:.0f}/{q[2]:.0f}, max {max(L)}")


def nap(m, voc, cfg, lib, lr=0.3):
    life = Life(m, voc, lib, window=256, temp=0.5, seed=7, path=None)
    life.sleep = lambda *a, **k: None
    sl = Sleeper(life, lr=lr, steps=6, t=200)
    t = time.perf_counter()
    rec = sl.consolidate()
    return rec, time.perf_counter() - t


# ---- articles (s2)
m, voc, cfg = load("s2_d256.pt")
tr, wi = load_texts(ROOT, ["01_中文语料"], limit=20000)
src = StreamSource(make_stream(tr, voc), B=1, seed=77)
ids = []
while len(ids) < 256 * 8:
    ids += src.next(256)[0][0].tolist()
for w in (1, 4, 8):
    lib = day(m, voc, cfg, ids[: 256 * w])
    describe(f"article x{w}", lib, 256 * w)
lib = day(m, voc, cfg, ids[: 256 * 4])
rec, dt = nap(m, voc, cfg, lib)
print(f"  nap on 4 windows (1024 tok): {dt:.1f}s | accepted={rec and rec['accepted']} d_new={rec and round(rec['d_new'], 3)} pr {rec and round(rec['pr_before'], 2)}->{rec and round(rec['pr_after'], 2)}")

# ---- facts (s3b)
m, voc, cfg = load("s3b_d256.pt")
fmake = stages.stage3(ROOT, voc, categories=("01_中文语料",), limit=20000)[0]
ids = fmake(random.Random(77))[0]
for w in (1, 4, 8):
    lib = day(m, voc, cfg, ids[: 256 * w])
    describe(f"fact x{w}", lib, 256 * w)
lib = day(m, voc, cfg, ids[: 256 * 4])
rec, dt = nap(m, voc, cfg, lib)
print(f"  nap on 4 windows (1024 tok): {dt:.1f}s | accepted={rec and rec['accepted']} d_new={rec and round(rec['d_new'], 3)} pr {rec and round(rec['pr_before'], 2)}->{rec and round(rec['pr_after'], 2)}")

# ---- arithmetic (s4b)
m, voc, cfg = load("s4b_d256.pt")
amake = stages.arithmetic_stream(voc, n_tokens=4096, max_nd=3)
ids = amake(random.Random(77))[0]
for w in (1, 4, 8):
    lib = day(m, voc, cfg, ids[: 256 * w])
    describe(f"arith x{w}", lib, 256 * w)
lib = day(m, voc, cfg, ids[: 256 * 4])
rec, dt = nap(m, voc, cfg, lib)
print(f"  nap on 4 windows (1024 tok): {dt:.1f}s | accepted={rec and rec['accepted']} d_new={rec and round(rec['d_new'], 3)} pr {rec and round(rec['pr_before'], 2)}->{rec and round(rec['pr_after'], 2)}")

# ---- life (s5): one life = 24 ticks
m, voc, cfg = load("s5_d256.pt")
lmake = stages.stage5(voc)[0]
for lives in (1, 3, 6):
    ids = []
    for _ in range(lives):
        ids += lmake(random.Random(77))[0]
    lib = day(m, voc, cfg, ids)
    describe(f"life x{lives}", lib, len(ids))
ids = lmake(random.Random(77))[0]
lib = day(m, voc, cfg, ids)
rec, dt = nap(m, voc, cfg, lib)
print(f"  nap on 1 life: {dt:.1f}s | accepted={rec and rec['accepted']} d_new={rec and round(rec['d_new'], 3)} pr {rec and round(rec['pr_before'], 2)}->{rec and round(rec['pr_after'], 2)}")
ids = sum((lmake(random.Random(77 + i))[0] for i in range(3)), [])
lib = day(m, voc, cfg, ids)
rec, dt = nap(m, voc, cfg, lib)
print(f"  nap on 3 lives: {dt:.1f}s | accepted={rec and rec['accepted']} d_new={rec and round(rec['d_new'], 3)} pr {rec and round(rec['pr_before'], 2)}->{rec and round(rec['pr_after'], 2)}")
