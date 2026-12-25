"""Diagnose the first-sleep gate rejection: print per-witness losses before/after and decoded contexts.
ASCII-safe via backslashreplace."""
import sys, os
sys.path.insert(0, "D:/研究/life")
import torch
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.run.life import Life
from life.run.sleep import Sleeper, is_witness, WORLD_SOURCES
from life.model import vocab as V
from life.train.data import load_texts, load_vocab, make_stream
from life.train.train import StreamSource

torch.set_num_threads(14)
CK = "D:/研究/life/checkpoints/s5_d256.pt"
voc = load_vocab(CK + "/vocab.json")
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(torch.load(CK + "/weights.pt", weights_only=True)["model"], strict=True)
m.eval()
lib = TorchLibrary(cfg.card_dim)
life = Life(m, voc, lib, window=256, temp=0.5, seed=7, path=None)
life.sleep = lambda *a, **k: None
tr, wi = load_texts("D:/语料/四类预训练语料_最终整理", ["01_中文语料"], limit=20000)
src = StreamSource(make_stream(tr, voc), B=1, seed=123)
spoke = 0
for i in range(24):
    x, _, _ = src.next(64)
    tk = life.tick([("<外>", x[0].tolist())])
    if tk.mode == "<说>":
        spoke += 1
print("day: lib", lib.n, "model spoke on", spoke, "/24 ticks")
src_cnt = {}
for j in range(lib.n):
    src_cnt[lib.source[j]] = src_cnt.get(lib.source[j], 0) + 1
print("sources:", {V.SPECIALS[k+0] if False else k: v for k, v in sorted(src_cnt.items())})

sl = Sleeper(life, lr=0.3, steps=6, t=200)
n = lib.n
wit = [j for j in range(n) if lib.level[j] == 0 and lib.source[j] in WORLD_SOURCES and is_witness(j, sl.wit_mod)]
w_new = [j for j in wit if j >= sl.last_n][-sl.gate_n:]
print("witness candidates", len(wit), "w_new", w_new)
Ln0, h0 = sl.measure(w_new)
print("per-witness loss BEFORE:", [round(v, 2) for v in Ln0.tolist()])
for j in w_new[:4]:
    toks, a = sl.witness(j)
    txt = voc.decode(toks)
    print("witness", j, "ctx_len", a, "ntok", len(toks), "|", txt[:90].encode("ascii", "backslashreplace").decode())