# 测life模型DirectML GPU前向兼容性(float32),定位内部CPU张量断点
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
DEV=torch_directml.device()
print("DEV",DEV,flush=True)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
cfg=Config(vocab_size=lv.size,d=512,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float()  # float32 for DirectML
try:
    m=m.to(DEV)
    print("model.to(DEV) ok",flush=True)
except Exception as e:
    print("to(DEV) FAIL",repr(e)[:200],flush=True)
ids=torch.tensor([[1,2,3,4]],device=DEV)
try:
    lib=TorchLibrary(card_dim=512,dtype=torch.float32)
    ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(ids,ctx,window=128)
    print("forward ok h",o["h"].shape,o["h"].device,flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    print("forward FAIL",repr(e)[:300],flush=True)