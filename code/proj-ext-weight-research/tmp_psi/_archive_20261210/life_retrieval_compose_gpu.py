# 整合:life本源检索(lib知识卡)+归纳组合. 检索召回subject→property入残差,归纳组合新query涌现
import sys, numpy as np, torch, random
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
d=512; HD=512; A=slice(0,128); B=slice(128,256)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           k_ret=4,ret_rounds=2,cand_m=16,unit_cap=24,min_gap=3,fan=4,hl_base=2.0,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
for li in [0,1,2]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.eye(HD,d,dtype=DT).to(DEV); g.wk.weight.data=torch.eye(HD,d,dtype=DT).to(DEV); g.wv.weight.data=torch.eye(HD,d,dtype=DT).to(DEV)
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.zeros(H,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-2.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
    g.wo.weight.data=torch.eye(d,HD,dtype=DT).to(DEV)*0.15; g.onorm.weight.data=torch.ones(HD,dtype=DT,device=DEV)
# 检索投影:wc_ret卡键=subject emb, wq_ret查询=subject emb (匹配召回)
m.wc_ret.weight.data=torch.eye(512,d,dtype=DT).to(DEV)
m.wq_ret.weight.data=torch.eye(512,d,dtype=DT).to(DEV)
m.wq_res.weight.data.zero_()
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
for li in [3,7]:
    if hasattr(m.blocks[li],'cross'): m.blocks[li].cross.wo.weight.data=torch.eye(d,dtype=DT).to(DEV)*20  # 检索召回写残差增益
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
facts=[(a,b) for a,b in [("小明","老师"),("小红","医生"),("猫","鱼"),("狗","骨头"),("太阳","月亮"),("中国","北京"),("法国","巴黎"),("日本","东京")] if lv.encode(a) and lv.encode(b)]
def make_lib():
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV)
    for a,b in facts:
        sa=lv.encode(a); sb=lv.encode(b)
        if not sa or not sb: continue
        s=sa[0]; p=sb[0]
        card=E[s]  # 键=subject emb
        content=E[p]  # 值=property emb
        lib.append([s],torch.tensor(card,dtype=DT,device=DEV),torch.tensor(content,dtype=DT,device=DEV),0,0)
    lib.detach()
    return lib
def recall(prompt):
    ids=lv.encode(prompt)
    if not ids: return ""
    lib=make_lib(); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]
    return lv.decode([int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))])
print("=== 检索召回知识(subject→property) ===",flush=True)
ok=0
for a,b in facts:
    g=recall(a+"是"); good=(g==b or b.startswith(g)); ok+=good
    print(f"  [{a}是]→{g}(期{b}){'✓' if good else '✗'}",flush=True)
print(f"[检索召回] {ok}/{len(facts)}",flush=True)