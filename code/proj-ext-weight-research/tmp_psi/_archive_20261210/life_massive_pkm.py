# 海量知识非玩具:10240 K/V编译进life PKM乘积键稀疏记忆,life真实前向GPU测massive召回
import sys, numpy as np, torch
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
data=np.load(r"C:\权重研究\transfer_35b_9b\life_knowledge_full.npz")
K=data["K"]; V=data["V"]; N,d=K.shape
print(f"海量知识 {N}条 d{d}",flush=True)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
n=102  # n²=10404≥10240格
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=n,pkm_heads=1,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wq.weight.data.zero_(); g.wk.weight.data.zero_(); g.wv.weight.data.zero_(); g.wo.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# PKM编译:K→半键k1/k2(乘积键),V→值表,wq查询投影
pkm=m.blocks[5].ffn
Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
dq=128; half=dq//2
# 查询投影wq: d→dq, 取K的前dq维主方向
Uk,Sk,Vk=np.linalg.svd(Kn,full_matrices=False)
Wq=Vk[:dq]  # (dq,d)=(128,512)
pkm.wq.weight.data=torch.tensor(Wq,dtype=DT,device=DEV)
# 半键:k1[i]=组i前half维质心,k2[j]=组j后half维质心(乘积键聚类)
qproj=Kn@Wq.T  # (N,dq)
k1=np.zeros((1,n,half)); k2=np.zeros((1,n,half))
for i in range(n):
    rows=qproj[i*n:(i+1)*n]
    if len(rows): k1[0,i]=rows[:,:half].mean(0)
for j in range(n):
    rows=qproj[j::n]
    if len(rows): k2[0,j]=rows[:,half:].mean(0)
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
# 值表
Vt=np.zeros((n*n,d)); Vt[:N]=V
pkm.values[0].weight.data=torch.tensor(Vt,dtype=DT,device=DEV)
pkm.wg.weight.data=torch.zeros(1,d,dtype=DT,device=DEV); pkm.wg.bias=torch.nn.Parameter(torch.zeros(1,dtype=DT,device=DEV))
pkm.w1.weight.data=torch.eye(d,dtype=DT,device=DEV); pkm.w2.weight.data=torch.eye(d,dtype=DT,device=DEV)*0.5
print(f"PKM编译完成 n{n}格{n*n} 知识{N}",flush=True)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def recall(rids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([rids],device=DEV),ctx,window=128)
    hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
    return int(np.argmax(en@hh))
# 测海量召回:K[i]对应life残差query→应召回V[i]
ok=0; tot=0; cos_sum=0
test_idx=np.random.choice(N,40,replace=False)
for i in test_idx:
    # query=K[i]方向对应的token(最近emb)
    qtok=int(np.argmax(en@K[i]))
    top=recall([qtok])
    cs=float(en[top]@V[i]/(np.linalg.norm(V[i])+1e-9))
    cos_sum+=cs; tot+=1; ok+=cs>0.5
print(f"[海量PKM召回] {ok}/{tot} cos>0.5 平均读值{cos_sum/tot:.3f} (numpy hierarchical1.000)",flush=True)