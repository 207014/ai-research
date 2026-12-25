# 涌现测试(非背):35B专家关联建链X→Y→Z,query X当场组合出Z(Z对X没背过). 整团组合涌现
import sys, json, numpy as np, torch, random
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
torch.manual_seed(0); random.seed(3)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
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
WV=np.zeros((HD,d)); WO=np.zeros((d,HD)); WV[A,A]=np.eye(128); WO[B,A]=np.eye(128)
swa3.wv.weight.data=torch.tensor(WV,dtype=DT,device=DEV); swa3.wo.weight.data=torch.tensor(WO,dtype=DT,device=DEV)
swa3.sink_k.data.zero_(); swa3.sink_v.data.zero_(); m.blocks[3].n1.weight.data[0:128]=3.0
swa7=m.blocks[7].mix
WQ7=np.zeros((HD,d)); WK7=np.zeros((HD,d)); WV7=np.zeros((HD,d)); WO7=np.zeros((d,HD))
WQ7[A,A]=np.eye(128); WK7[A,B]=np.eye(128); WV7[A,A]=np.eye(128); WO7[A,A]=np.eye(128)
swa7.wq.weight.data=torch.tensor(WQ7*F,dtype=DT,device=DEV); swa7.wk.weight.data=torch.tensor(WK7*F,dtype=DT,device=DEV)
swa7.wv.weight.data=torch.tensor(WV7,dtype=DT,device=DEV); swa7.wo.weight.data=torch.tensor(WO7,dtype=DT,device=DEV)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_(); m.blocks[7].n1.weight.data[0:256]=5.0
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def predict(ids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]
    return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
# 35B专家关联建链:read首token→write首token. 找X→Y,Y→Z链
prog=json.load(open("C:/权重研究/reverse_35b/complete_program.json",encoding="utf-8"))
assoc={}
for L,exps in prog.items():
    for eid,e in exps.items():
        rd=[t for t in e.get("read",[]) if not t.startswith("[PAD")]
        wt=[t for t in e.get("write",[]) if not t.startswith("[PAD")]
        if rd and wt:
            ri=lv.encode(rd[0].strip()); wi=lv.encode(wt[0].strip())
            if ri and wi: assoc[ri[0]]=wi[0]
# 找2跳链 X→Y→Z (Y在assoc值且是另一key)
chains=[]
for x,y in assoc.items():
    if y in assoc and assoc[y]!=x:
        z=assoc[y]; chains.append((x,y,z))
random.shuffle(chains); chains=chains[:100]
print(f"[35B关联链] {len(chains)}条2跳链 X→Y→Z",flush=True)
# 涌现测试:context给X→Y和Y→Z链环,query X应组合出Z(Z对X没直接背)
ok=0
for x,y,z in chains:
    seq=[x,y,y,z]  # 链环上下文
    q=x; gen=[]
    for step in range(2):
        p=predict(seq+[q]); gen.append(p); q=p
    ok+=(gen[-1]==z)
print(f"[35B知识组合涌现] {ok}/{len(chains)}={ok/len(chains)*100:.0f}% (query X组合出Z,Z对X没背)",flush=True)