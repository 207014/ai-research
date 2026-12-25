import sys; sys.path.insert(0, "D:/研究/life")
import torch
from life.model.config import Config
from life.model.model import LifeModel
from life.train.data import load_vocab
from life.train import stages
torch.set_num_threads(14)
voc = load_vocab("D:/研究/life/checkpoints/s3_d256.pt/vocab.json")
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(torch.load("D:/研究/life/checkpoints/s3_d256.pt/weights.pt", weights_only=True)["model"], strict=True)
m.eval()
make, ev = stages.stage3("D:/语料/四类预训练语料_最终整理", voc, categories=("01_中文语料",), limit=20000)
outs = []
for blk in m.blocks:
    if blk.kind == "A":
        orig = blk.cross.forward
        def mk(orig):
            def wrapped(x, plan, kv, qadd):
                o = orig(x, plan, kv, qadd)
                outs.append(float(o.norm()) / max(1, o.numel() ** 0.5))
                return o
            return wrapped
        blk.cross.forward = mk(orig)
r = ev(m, n_windows=3, B=1, window=256)
print("answer_acc", {k: round(v, 3) for k, v in r.items()})
print("cross_out_rms", [round(v, 6) for v in outs[:10]])