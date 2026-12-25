# 整套程序+软件同空间对齐:软件键K=life前向残差R(程序输出空间),hierarchical批量编译,自然格式query的R匹配
import sys, json, numpy as np, torch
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
d=512; HD=512; A=slice(0,128)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.eye(HD,d,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(HD,d,dtype=DT,device=DEV); g.wv.weight.data=torch.eye(HD,d,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]; cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,0]=1.0; g.conv.weight.data=cw
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),4.0,dtype=DT,device=DEV))
    g.wa.weight.data=torch.tensor((emb[lv.encode("。")[0]]*5.0).reshape(1,d),dtype=DT,device=DEV)  # 句号边界重置S只存当前句主语
    g.A_log.data=torch.full((H,),-1.0,dtype=DT,device=DEV); g.wg.weight.data.zero_()
    g.wo.weight.data=torch.eye(d,HD,dtype=DT,device=DEV)*0.5
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_(); sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge_scale.json",encoding="utf-8"))
# 捕获read概念a的life前向G4残差R作软件键(程序输出空间)
g4=m.blocks[4].mix; _o4=g4.forward; cap={}
def cap4(x,st=None,impl="auto"): cap['x']=x.detach().clone(); return _o4(x,st,impl)
g4.forward=cap4
Ks=[]; Vs=[]; pairs=[]
with torch.no_grad():
    for a,b,dom in ck:
        ia=lv.encode(a); ib=lv.encode(b)
        if not ia or not ib: continue
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        m(torch.tensor([ia],device=DEV),ctx,window=128)
        R=cap['x'][0,-1].cpu().numpy().astype(np.float64)
        Ks.append(R); Vs.append(emb[ib[0]]); pairs.append((a,b))
g4.forward=_o4
K=np.stack(Ks); V=np.stack(Vs); N=len(K)
Kn=K/(np.linalg.norm(K,axis=1,keepdims=True)+1e-9); G=40
cent=Kn[np.random.choice(N,G,replace=False)].copy()
for _ in range(30):
    lab=(Kn@cent.T).argmax(1)
    for g in range(G):
        mm=lab==g
        if mm.sum(): cent[g]=Kn[mm].mean(0)
    cent/=np.linalg.norm(cent,axis=1,keepdims=True)+1e-9
Ws=[V[lab==g].T@np.linalg.pinv(K[lab==g].T) for g in range(G)]
print(f"整套对齐编译{N}概念 R键40组",flush=True)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def gen(prompt,n=4):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            hh=o["h"][0,-1].cpu().numpy().astype(np.float64); hn=hh/(np.linalg.norm(hh)+1e-9)
            g=int(np.argmax(cent@hn)); ov=Ws[g]@hh; ovn=ov/(np.linalg.norm(ov)+1e-9)
            t=int(np.argmax(en@ovn))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("日本的首都是","东京"),("德国的首都是","柏林"),("熊猫吃","竹子"),("沙子可以制成","玻璃"),("木材可以制成","家具")]
ok=0
for p,exp in tests:
    g=gen(p); good=(exp in g or g.startswith(exp)); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'✓' if good else '✗'}",flush=True)
print(f"[整套R键对齐自然格式] {ok}/{len(tests)}",flush=True)