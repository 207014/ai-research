# 涌现测试:专家-only模型(无存储对话)给对话/干活prompt,专家函数能否涌现相干回应(整团核心)
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
_orig_eye=torch.eye
def _eye_cpu(*a,**k):
    k['device']='cpu'; return _orig_eye(*a,**k).to(DEV)
torch.eye=_eye_cpu
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; K=slice(256,512)
ck=torch.load(r"C:/权重研究/transfer_35b_9b/life_gen_massive.pt",weights_only=False)
cfg=ck["cfg"]; Pk=ck["Pk"]
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.blocks[5].ffn.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
m.blocks[3].mix.wq=torch.nn.Linear(d,512,bias=True).float().to(DEV)
m.blocks[3].mix.wk=torch.nn.Linear(d,512,bias=True).float().to(DEV)
m.load_state_dict({k:v.to(DEV) for k,v in ck["state_dict"].items()})
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
enK=emb[:lv.size]@Pk.T; enK=enK/(np.linalg.norm(enK,axis=1,keepdims=True)+1e-9)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def generate(prompt,n=12,full=False):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            h=o["h"][0,-1].cpu().numpy().astype(np.float64)
            if full: hn=h/(np.linalg.norm(h)+1e-9); t=int(np.argmax(en@hn))
            else: hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9); t=int(np.argmax(enK@hn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
print("=== 专家-only模型 对话prompt涌现(K readout) ===",flush=True)
for p in ["你好呀","谢谢你的","请问你叫","先打开文件","因为下雨","中国的首都是"]:
    print(f"  [{p}]→{generate(p)}",flush=True)
print("=== 全残差readout ===",flush=True)
for p in ["你好呀","先打开文件","中国的首都是"]:
    print(f"  [{p}]→{generate(p,full=True)}",flush=True)