# 主线批量配套:GDN主语程序(格式鲁棒)+hierarchical_router批量知识软件(10240专家40组),全量自然格式召回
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
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),2.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((H,),-3.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_()
    wo=torch.zeros(d,HD,dtype=DT,device=DEV); wo[A,:128]=torch.eye(128,dtype=DT,device=DEV)*0.5; g.wo.weight.data=wo
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_(); sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# 批量知识软件:hierarchical_router 10240专家40组(现成批量编译)
hr=np.load(r"C:\权重研究\transfer_35b_9b\hierarchical_router.npz")
centroids=hr["centroids"]; Ws=[hr[f"W{g}"] for g in range(40)]
data=np.load(r"C:\权重研究\transfer_35b_9b\life_knowledge_full.npz"); K=data["K"]; V=data["V"]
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
            g=int(np.argmax(centroids@hn)); outv=Ws[g]@hh  # 批量路由知识软件
            ov=outv/(np.linalg.norm(outv)+1e-9)
            t=int(np.argmax(en@ov))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
# 全量自然格式召回测试(K中read概念→V write概念)
import random; random.seed(1)
test_idx=random.sample(range(len(K)),30)
ok=0
for i in test_idx:
    # 用K[i]方向找对应read surface驱动life
    cosK=emb[:lv.size]@K[i]; rid=int(np.argmax(cosK))
    prompt=lv.decode([rid])
    g=gen(prompt,2)
    cosV=float(en@ (Ws[int(np.argmax(centroids@(K[i]/np.linalg.norm(K[i]))))]@K[i]) / (np.linalg.norm(Ws[int(np.argmax(centroids@(K[i]/np.linalg.norm(K[i]))))]@K[i])+1e-9) @ V[i]) if False else 0
    # 验路由检索cos
    gg=int(np.argmax(centroids@(K[i]/np.linalg.norm(K[i])))); ov=Ws[gg]@K[i]
    rc=float(ov@V[i]/(np.linalg.norm(ov)*np.linalg.norm(V[i])+1e-9))
    ok+=rc>0.9
print(f"[批量知识软件路由检索] {ok}/30 cos>0.9 (10240专家40组hierarchical)",flush=True)
for p,exp in [("中国的首都是","北京"),("法国的首都是","巴黎"),("日本的首都是","东京")]:
    g=gen(p); print(f"[{p}]→'{g}'(期{exp}){'✓' if exp in g else '✗'}",flush=True)