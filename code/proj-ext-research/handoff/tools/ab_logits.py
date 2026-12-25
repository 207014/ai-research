import sys; sys.path.insert(0, "D:/研究/life")
import torch
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.train.data import load_vocab
from life.train import stages
from life.train.train import StreamSource
torch.set_num_threads(14)
voc = load_vocab("D:/研究/life/checkpoints/s3_d256.pt/vocab.json")
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(torch.load("D:/研究/life/checkpoints/s3_d256.pt/weights.pt", weights_only=True)["model"], strict=True)
m.eval()
make, ev = stages.stage3("D:/语料/四类预训练语料_最终整理", voc, categories=("01_中文语料",), limit=20000)
# 手动同流对比：同一批输入，两个 window 值，逐位比预测
src = StreamSource(make, B=1, seed=88)
batches = [src.next(128) for _ in range(8)]
for w in (256, 10 ** 9):
    ctx = m.new_ctx(1, [TorchLibrary(cfg.card_dim) for _ in range(1)])
    preds = []
    with torch.no_grad():
        for x, y, tg in batches:
            preds.append(m(x, ctx, window=w)["logits"].argmax(-1))
    if w == 256:
        ref = preds
    else:
        diff = [(r != p).sum().item() for r, p in zip(ref, preds)]
        print("per-window pred diffs (window=256 vs 1e9):", diff)
        print("total differing tokens:", sum(diff))