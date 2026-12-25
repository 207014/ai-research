import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.core.config import CoreConfig
from life.core.model import CoreModel
import torch.nn.functional as F

torch.manual_seed(0)
cfg = CoreConfig(vocab_size=32284, d=256, n_layers=6, heads=2, dk=128, dv=128, ffn=512, n_lo=0)
m = CoreModel(cfg)
ids = np.fromfile(r"C:\权重研究\reverse_35b\pretrain_ids.bin", dtype=np.int32, count=4 * 129).reshape(4, 129)
x = torch.tensor(ids[:, :-1].astype(np.int64))
y = torch.tensor(ids[:, 1:].astype(np.int64))
with torch.no_grad():
    lg, _ = m(x)
    loss = F.cross_entropy(lg.reshape(-1, 32284), y.reshape(-1))
print("init loss", round(loss.item(), 3), "logits absmax", round(lg.abs().max().item(), 2), "logits std", round(lg.std().item(), 3))
print("random CE baseline", round(float(np.log(32284)), 3))
