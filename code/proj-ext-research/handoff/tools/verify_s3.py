"""阶段3验收：见证集上答案准确率（开检索 vs 关检索=超大窗口不借书），以及 A/B 差。
证明“用记忆”值多少：事实在 512 token 外，不开检索根本看不到。用法：python -I verify_s3.py <ckpt_dir>"""
import sys; sys.path.insert(0, "D:/研究/life")
import torch
from life.model.config import Config
from life.model.model import LifeModel
from life.train.data import load_vocab
from life.train import stages

torch.set_num_threads(14)
base = sys.argv[1].rstrip("/")
voc = load_vocab(base + "/vocab.json")
cfg = Config(vocab_size=voc.size, d=256, heads=4, dk=64, dv=64, ffn=768,
             window_max=256, window_train=(64, 128, 256), card_dim=256, pkm_sub=128, pkm_dq=128)
m = LifeModel(cfg, voc.end_ids)
m.load_state_dict(torch.load(base + "/weights.pt", weights_only=True)["model"], strict=True)
m.eval()
_, ev = stages.stage3("D:/语料/四类预训练语料_最终整理", voc, categories=("01_中文语料",), limit=20000)
on = ev(m, n_windows=16, B=2)                       # 开检索（默认 window=None ⇒ window_max）
off = ev(m, n_windows=16, B=2, window=10 ** 9)      # 关检索：窗口开满，不借书
print("ckpt", base.split("/")[-1], "vocab", voc.size, "params_M", round(m.param_count() / 1e6, 2))
print("retrieval_on ", on)
print("retrieval_off", off)
print("delta_acc", round(on["answer_acc"] - off["answer_acc"], 4), "n_targets", on["n_targets"])