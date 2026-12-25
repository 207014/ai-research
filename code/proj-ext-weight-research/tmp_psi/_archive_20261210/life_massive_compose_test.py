# 海量整合测试:load life_gen_massive1024(海量知识+归纳),测归纳链组合涌现+知识召回共存
import sys, numpy as np, torch, random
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
torch.manual_seed(0); random.seed(7)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); K=slice(256,512)
ck=torch.load(r"C:/权重研究/transfer_35b_9b/life_gen_massive.pt",weights_only=False)
cfg=ck["cfg"]; Pk=ck["Pk"]
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.blocks[5].ffn.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
m.blocks[3].mix.wq=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
m.blocks[3].mix.wk=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
m.load_state_dict({k:v.to(DEV) for k,v in ck["state_dict"].items()})
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=m.emb.weight.data.cpu().numpy()
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
enK=emb[:lv.size]@Pk.T; enK=enK/(np.linalg.norm(enK,axis=1,keepdims=True)+1e-9)
def predictA(ids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]
    return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
words=[lv.encode(w)[0] for w in ["猫","鱼","太阳","月亮","春天","冬天","学习","实践","森林","河流","山脉","海洋","中国","北京","法国","巴黎","日本","东京","德国","柏林"] if lv.encode(w) and len(lv.encode(w))==1]
iok=0
for t in range(30):
    ch=random.sample(words,3); seq=[ch[0],ch[1],ch[1],ch[2]]; q=ch[0]; gen=[]
    for step in range(2):
        p=predictA(seq+[q]); gen.append(p); q=p
    iok+=(gen[-1]==ch[-1])
print(f"[海量模型归纳2步组合] {iok}/30={iok/30*100:.0f}%",flush=True)
iok3=0
for t in range(30):
    ch=random.sample(words,4); seq=[ch[0],ch[1],ch[1],ch[2],ch[2],ch[3]]; q=ch[0]; gen=[]
    for step in range(3):
        p=predictA(seq+[q]); gen.append(p); q=p
    iok3+=(gen[-1]==ch[-1])
print(f"[海量模型归纳3步组合] {iok3}/30={iok3/30*100:.0f}%",flush=True)