# 关系解析律:GDN G4 conv移位2写B2=prev-prev(跳系词是)+A7关系头读B2匹配X→Y. 从"X是Y"取Y
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
_orig_eye=torch.eye
def _eye_cpu(*a,**k):
    k['device']='cpu'; return _orig_eye(*a,**k).to(DEV)
torch.eye=_eye_cpu
import life.model.attn as AT
_orig_rope=AT.rope
AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256); B2=slice(256,384)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# A3 prev-token B=prev
swa3=m.blocks[3].mix
swa3.wq=torch.nn.Linear(d,HD,bias=True).float().to(DEV); swa3.wk=torch.nn.Linear(d,HD,bias=True).float().to(DEV)
swa3.wq.weight.data.zero_(); swa3.wk.weight.data.zero_()
half=HD//2; freqs=1e7**(-np.arange(half)/half)
c=np.ones(HD)*0.5; Rc=np.zeros(HD)
for i in range(half):
    co,si=np.cos(freqs[i]),np.sin(freqs[i])
    Rc[i]=co*c[i]-si*c[i+half]; Rc[i+half]=si*c[i]+co*c[i+half]
F=50.0*np.sqrt(HD)
swa3.wq.bias.data=torch.tensor(c*3.0*F,dtype=DT,device=DEV); swa3.wk.bias.data=torch.tensor(Rc*3.0*F,dtype=DT,device=DEV)
WV=np.zeros((HD,d)); WO=np.zeros((d,HD)); md=E[:,A].mean(0); md=md/(np.linalg.norm(md)+1e-9)
WV[A,A]=np.eye(128)-np.outer(md,md); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=DT,device=DEV); swa3.wo.weight.data=torch.tensor(WO,dtype=DT,device=DEV)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=1.0
# GDN G4 conv移位2写B2=prev-prev (wo[B2,A], conv shift2)
g4=m.blocks[4].mix
g4.wq.weight.data=torch.eye(HD,d,dtype=DT).to(DEV); g4.wk.weight.data=torch.eye(HD,d,dtype=DT).to(DEV)
g4.wv.weight.data=torch.eye(HD,d,dtype=DT).to(DEV)
g4.wb.weight.data.zero_(); g4.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
g4.wg.weight.data.zero_(); g4.wg.bias=torch.nn.Parameter(torch.full((H,),10.0,dtype=DT,device=DEV))  # gate开
g4.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
g4.conv.weight.data.zero_(); g4.conv.weight.data[:,0,-3]=1.0  # conv shift2 (conv_k4, index1=shift2)
WO4=np.zeros((d,HD)); WO4[256:384,A]=np.eye(128)  # 写B2
g4.wo.weight.data=torch.tensor(WO4,dtype=DT,device=DEV); g4.onorm.weight.data=torch.ones(HD,dtype=DT,device=DEV)
# A7关系头:q读A(X),k读B2(prev-prev),match X→value A[j]=Y
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B2]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7*F,dtype=DT,device=DEV); swa7.wk.weight.data=torch.tensor(WK7*F,dtype=DT,device=DEV)
swa7.wv.weight.data=torch.tensor(WV7,dtype=DT,device=DEV); swa7.wo.weight.data=torch.tensor(WO7,dtype=DT,device=DEV)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_(); m.blocks[7].n1.weight.data[0:384]=2.0; m.blocks[7].n1.weight.data[384:512]=0.0
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def predict(ids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]
    return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
facts=[("小明","老师"),("小红","医生"),("猫","鱼"),("狗","骨头"),("太阳","月亮"),("中国","北京"),("法国","巴黎"),("日本","东京")]
print("=== 关系解析(X是Y→Y,跳是) ===",flush=True)
ok=0
for a,b in facts:
    sa=lv.encode(a); sb=lv.encode(b)
    if not sa or not sb: continue
    seq=[sa[0],lv.encode("是")[0],sb[0]]  # X是Y
    pred=predict(seq); good=(pred==sb[0]); ok+=good
    print(f"  {a}是{b}→{lv.decode([pred])} {'✓' if good else '✗'}",flush=True)
print(f"[关系解析律] {ok}/{len(facts)}",flush=True)