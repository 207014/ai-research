import sys; sys.path.insert(0, "D:/研究/life")
import math
import torch
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.train.data import load_texts, build_vocab, make_stream
from life.train.train import StreamSource

torch.set_num_threads(14)
ck = sys.argv[1]
tr, wi = load_texts("D:/语料/四类预训练语料_最终整理", ["01_中文语料"], limit=20000)
voc = build_vocab(tr, 8192)
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(torch.load(ck + "/weights.pt", weights_only=True)["model"], strict=True)
m.eval()
src = StreamSource(make_stream(wi, voc), B=2, seed=99)
ctx = m.new_ctx(2, [TorchLibrary(cfg.card_dim) for _ in range(2)])
losses = []
with torch.no_grad():
    for _ in range(8):
        x, y, _ = src.next(256)
        losses.append(m(x, ctx, targets=y, window=256)["loss"].item())
print("ckpt", ck.split("/")[-1], "vocab", voc.size, "params_M", round(m.param_count() / 1e6, 2), "keys_ok")
print("witness_loss", round(sum(losses) / len(losses), 4), "random_lnV", round(math.log(voc.size), 4))