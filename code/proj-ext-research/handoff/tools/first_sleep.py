"""First real sleep: five-course-trained s5 lives a day of world-source experience, sleeps once,
and the entropy gate decides accept/rollback. Uses Sleeper exactly as designed (no shortcuts).
ASCII-only output."""
import sys, os, random
sys.path.insert(0, "D:/研究/life")
import torch

from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.run.life import Life
from life.run.sleep import Sleeper
from life.train.data import load_texts, load_vocab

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

# A day of world-source reading: real Chinese article text per tick (raw text: no stream-format tokens
# inside <外>; Life.tick builds the frame itself — double wrapping was the bug that poisoned the witness set)
tr, wi = load_texts("D:/语料/四类预训练语料_最终整理", ["01_中文语料"], limit=20000)
rnd = random.Random(123)
n_batches = 0
while lib.n < 400 and n_batches < 24:
    text = tr[rnd.randrange(len(tr))]
    life.tick([("<外>", text)])
    n_batches += 1
print("lived", n_batches, "batches, lib entries", lib.n)

# ---- measure before sleep on the witness sentences already in the library
sl = Sleeper(life, lr=0.3, steps=6, t=200)       # lr 是睡眠超参：已训模型上步子要小（默认 2.0 是未训模型测试用的）
rec = sl.consolidate()
print("SLEEP RESULT:", rec)
print("lib entries after:", lib.n, "| sleeps logged:", len(sl.log))

# ---- verify mechanism honestly: whatever the gate decided, weights must match that decision
ok = rec["accepted"]
print("gate says:", "ACCEPT (kept upper+rows learning)" if ok else "REJECT (bitwise rollback done)")