# 测life forward DirectML GPU float32找op缺口
import sys, torch, numpy as np
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
dev=torch_directml.device()
# GPU适配:patch life ops float32(补GPU支持,非改架构)
import life.model.attn as attn
def rope32(x,pos,base=10000.0):
    half=x.shape[-1]//2
    freqs=base**(-torch.arange(half,device=x.device,dtype=torch.float32)/half)
    ang=pos[...,None].float()*freqs
    cos,sin=ang.cos()[:,:,None,:].to(x.dtype),ang.sin()[:,:,None,:].to(x.dtype)
    x1,x2=x[...,:half],x[...,half:]
    return torch.cat([x1*cos-x2*sin,x1*sin+x2*cos],-1)
attn.rope=rope32
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
cfg=Config(vocab_size=lv.size,d=512,heads=1,dk=512,dv=512,ffn=512,chunk=8,window_max=128,
           card_dim=512,pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().float().to(dev)
ids=lv.encode("中国的首都是")
lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float32)
ctx=m.new_ctx(1,[lib],identity=[[]])
try:
    with torch.no_grad():
        o=m(torch.tensor([ids],device=dev),ctx,window=128)
    lg=o["logits"][0,-1]
    print("life forward GPU OK, logits shape",tuple(lg.shape))
    print("top5",torch.topk(lg.cpu(),5).indices.tolist())
except Exception as e:
    import traceback; traceback.print_exc()
    print("FAIL:",type(e).__name__,str(e)[:200])