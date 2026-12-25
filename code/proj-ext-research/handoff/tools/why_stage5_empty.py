"""Why is the stage-5 day an empty library? Print what stage5's make() returns and what the model
stores from it. Read-only. ASCII-safe."""
import sys, random
sys.path.insert(0, "D:/研究/life")
import torch
from life.model import vocab as V
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
from life.train import stages
from life.train.data import load_vocab

torch.set_num_threads(14)
CK = "D:/研究/life/checkpoints/s5_d256.pt"
voc = load_vocab(CK + "/vocab.json")
make = stages.stage5(voc)[0]
ret = make(random.Random(77))
print("stage5 make() returns:", type(ret).__name__, "of len", len(ret) if hasattr(ret, "__len__") else "?")
for i, x in enumerate(ret):
    print(f"  item {i}: {type(x).__name__}", (len(x) if hasattr(x, "__len__") else x))
ids = ret[0]
print("ids: n =", len(ids), "| first 12 =", ids[:12])
print("ends in vocab:", {voc.decode([e]): 1 for e in voc.end_ids})
print("count of STOP in ids:", sum(1 for t in ids if t == V.STOP), "| of SELF:", sum(1 for t in ids if t == V.SELF))
print("decoded head:", voc.decode(ids[:30]).encode("ascii", "backslashreplace").decode())

cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768, window_max=256,
             window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(torch.load(CK + "/weights.pt", weights_only=True)["model"], strict=True)
m.eval()
lib = TorchLibrary(cfg.card_dim)
ctx = m.new_ctx(1, [lib])
with torch.no_grad():
    m(torch.tensor([ids[:256]]), ctx, window=256)
print("after one window: lib.n =", lib.n, "| ctx.write =", ctx.write)
for j in range(min(lib.n, 4)):
    print("  entry", j, "n_tok", len(lib.tokens[j]), "|", voc.decode(lib.tokens[j]).encode("ascii", "backslashreplace").decode()[:40])
