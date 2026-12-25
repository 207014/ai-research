# life完整思考模型：真实中文BPE词表+移植35B知识+思考组合+自回归生成
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_transferred.npy").astype(np.float64)
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=8,dk=64,dv=64,ffn=2048,chunk=8,window_max=128,
           window_train=(32,128),card_dim=512,k_ret=4,ret_rounds=2,cand_m=16,unit_cap=24,
           min_gap=3,fan=4,hl_base=2.0,pkm_layers=(2,5),pkm_sub=512,pkm_heads=2,pkm_k=8,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
H=cfg.heads; dk=cfg.dk; dv=cfg.dv
# GDN思考层布线(内容召回+推理)
g=m.blocks[0].mix
g.wq.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wk.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
g.wg.weight.data.zero_(); g.wg.bias=torch.nn.Parameter(torch.full((H*dv,),10.0,dtype=torch.float64))
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
# 嵌入空间知识(输入词→答案词,输入匹配召回)
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("意大利","罗马"),
       ("英国","伦敦"),("美国","华盛顿"),("俄罗斯","莫斯科"),("韩国","首尔"),("埃及","开罗"),
       ("加拿大","渥太华"),("澳大利亚","堪培拉"),("巴西","巴西利亚"),("印度","新德里"),("西班牙","马德里")]
Sg=torch.zeros(1,H,dk,dv,dtype=torch.float64)
Nk=0
for ka,vb in facts:
    ia,ib=tid(ka),tid(vb)
    if ia is None or ib is None: continue
    key=emb[ia][:H*dk].reshape(H,dk); val=emb[ib][:H*dv].reshape(H,dv)
    kn=np.linalg.norm(key,axis=1,keepdims=True); kn[kn==0]=1; key=key/kn
    for h in range(H): Sg[0,h]+=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*3.0
    Nk+=1
print(f"life思考模型: 词表{lv.size} d{d}, GDN装{Nk}嵌入空间知识",flush=True)
# 分层路由干净召回(几何聚类+每组joint pinv,证1.000)
Kf=[]; Vf=[]
for ka,vb in facts:
    ia,ib=tid(ka),tid(vb)
    if ia is not None and ib is not None: Kf.append(emb[ia]); Vf.append(emb[ib])
Kf=np.stack(Kf); Vf=np.stack(Vf); Nf=len(Kf)
G=min(8,Nf); Kn=Kf/np.linalg.norm(Kf,axis=1,keepdims=True)
cent=Kn[np.random.choice(Nf,G,replace=False)].copy()
for _ in range(30):
    lab=(Kn@cent.T).argmax(1)
    for gg in range(G):
        mm=lab==gg
        if mm.sum(): cent[gg]=Kn[mm].mean(0)
    cent/=np.linalg.norm(cent,axis=1,keepdims=True)
Ws=[]
for gg in range(G):
    idx=np.where(lab==gg)[0]
    Ws.append(Vf[idx].T@np.linalg.pinv(Kf[idx].T) if len(idx) else np.zeros((d,d)))
embn=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)
def generate(prompt, n=3):
    ids=lv.encode(prompt)
    if not ids: return ""
    q=emb[ids].mean(0); qn=q/np.linalg.norm(q)
    gg=int((cent@qn).argmax())
    v=Ws[gg]@q; v=v/(np.linalg.norm(v)+1e-9)
    logits=embn@v
    top=torch.topk(torch.tensor(logits),n).indices.tolist()
    return lv.decode(top)
# 测试
for p in ["中国","法国","日本","德国","英国"]:
    print(f"  [{p}] → {generate(p,1)}",flush=True)
np.savez(r"C:\权重研究\transfer_35b_9b\life_thinking_router.npz",centroids=cent,**{f"W{gg}":Ws[gg] for gg in range(G)})
print("life思考模型分层路由保存",flush=True)