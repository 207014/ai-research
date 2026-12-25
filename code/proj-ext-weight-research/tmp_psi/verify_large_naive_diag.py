import sys, torch
sys.path.insert(0, r"D:\研究\life")
sys.path.insert(0, r"C:\权重研究\tmp_psi")
from verify_large_load_recall import load_model
from life.model.model import LifeModel
from life.model.config import Config

m, cfg, lv, Pk, sd = load_model("cpu", verbose=False)
m0 = LifeModel(cfg, lv.end_ids)
r0 = m0.load_state_dict(sd, strict=False)
print("unexpected:", r0.unexpected_keys)
print("naive swa3.wq has bias:", m0.blocks[3].mix.wq.bias is not None)
print("naive swa3.wq.weight[0,:4]", m0.blocks[3].mix.wq.weight[0, :4].tolist())
print("naive pkm.w1.weight absmean", m0.blocks[5].ffn.w1.weight.abs().mean().item())
print("right pkm.w1.weight absmean", m.blocks[5].ffn.w1.weight.abs().mean().item())
print("right pkm.w1.bias[0]", m.blocks[5].ffn.w1.bias[0].item())
cfg2 = Config(vocab_size=lv.size, d=512, heads=1, dk=512, dv=512, ffn=512, card_dim=512, chunk=8,
              window_max=128, pkm_layers=(5,), pkm_sub=512, pkm_heads=1, pkm_k=1, pkm_dq=128, n_sink=1)
m2 = LifeModel(cfg2, lv.end_ids)
r2 = m2.load_state_dict(sd, strict=False)
print("pkm_sub=512 naive: missing", len(r2.missing_keys), "unexpected", len(r2.unexpected_keys))