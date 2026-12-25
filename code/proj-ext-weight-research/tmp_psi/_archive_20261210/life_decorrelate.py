# 一致解相关变换T保query-key匹配:T白化概念键,GDN wo=T+FFN键T@K+readout T@emb同变换,概念解相关中国
import sys, numpy as np, torch, json
sys.path.insert(0,r"D:\研究\life")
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
_orig_rope=AT.rope; AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
def te(w):
    ids=lv.encode(w); return emb[ids].mean(0) if ids else None
pairs=[]
for a,b,dom in ck:
    if a in('X','Y') or b in('X','Y'): continue
    ka=te(a); vb=te(b)
    if ka is not None and vb is not None and np.linalg.norm(ka)>1e-6 and np.linalg.norm(vb)>1e-6: pairs.append((ka,vb))
h=len(pairs)
K=np.stack([p[0] for p in pairs]); Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
# 白化变换T:概念键协方差白化(解相关),T=(Kn^T Kn)^{-1/2}
cov=Kn.T@Kn/len(Kn); w,Vv=np.linalg.eigh(cov); w=np.clip(w,1e-3,None)
T=(Vv*np.sqrt(1/w))@Vv.T  # (512,512)白化
T=T/np.linalg.norm(T)  # 归一化保尺度
print(f"白化变换T 概念{h} 条件数{w.max()/w.min():.1f}→解相关",flush=True)
d=512; A=slice(0,128); E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=h,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
Tt=torch.tensor(T,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    g.wv.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,0]=1.0; g.conv.weight.data=cw
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),2.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),-3.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_()
    wo=torch.zeros(d,512,dtype=DT,device=DEV); wo[A,:128]=torch.eye(128,dtype=DT,device=DEV)*0.5
    g.wo.weight.data=(wo@Tt)  # GDN主语输出经T解相关
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
ffn=m.blocks[5].ffn
Km=np.stack([T@p[0] for p in pairs]); Vm=np.stack([T@p[1] for p in pairs])  # FFN键值经T
Kmn=Km/np.linalg.norm(Km,axis=1,keepdims=True); Vmn=Vm/np.linalg.norm(Vm,axis=1,keepdims=True)
ffn.w1.weight.data=torch.tensor(Kmn,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(Kmn,dtype=DT,device=DEV)
G=Kmn@Kmn.T; H=(G/(1+np.exp(-G)))*G
downL=Vmn.T@np.linalg.pinv(H.T)
ffn.w3.weight.data=torch.tensor(downL*8.0,dtype=DT,device=DEV)
ET=E@T.T  # readout经T同变换
en=ET/(np.linalg.norm(ET,axis=1,keepdims=True)+1e-9)
def gen(prompt,n=3):
    ids=lv.encode(prompt); seq=list(ids); out=[]
    for _ in range(n):
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        with torch.no_grad(): o=m(torch.tensor([seq],device=DEV),ctx,window=128)
        hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
        t=int(np.argmax(en@(T@hh)))
        if t in lv.end_ids: break
        out.append(t); seq.append(t)
    return lv.decode(out)
ok=0
for p,exp in [("中国的首都是","北京"),("法国的首都是","巴黎"),("熊猫吃","竹子"),("老虎吃","肉"),("日本的首都是","东京")]:
    g=gen(p); good=exp in g; ok+=good; print(f"[{p}]→'{g}'(期{exp}){'OK' if good else 'XX'}",flush=True)
print(f"[一致解相关T] {ok}/5 (P_str中国重叠6/8)",flush=True)