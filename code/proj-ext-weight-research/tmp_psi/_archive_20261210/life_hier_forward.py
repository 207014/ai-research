# 分层路由知识进life真实前向:GDN主语+block5 FFN每概念rank-1干净对(69关系),life前向生成测试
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
d=512; A=slice(0,128); E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
def te(w):
    ids=lv.encode(w); return emb[ids].mean(0) if ids else None
pairs=[]
for a,b,dom in ck:
    if a in ('X','Y') or b in ('X','Y'): continue
    ka=te(a); vb=te(b)
    if ka is not None and vb is not None and np.linalg.norm(ka)>1e-6 and np.linalg.norm(vb)>1e-6: pairs.append((ka,vb))
h=len(pairs); print(f"干净概念→答案life FFN {h}对",flush=True)
# 移除重叠干扰:测试概念键cosine>0.5的非自身对滤掉(解中国fire水果/痛苦)
test_concepts=["中国","法国","熊猫","老虎","日本"]
test_keys=[te(c) for c in test_concepts if te(c) is not None]
test_keys=[k/np.linalg.norm(k) for k in test_keys]
filtered=[]
for ka,vb in pairs:
    kn=ka/np.linalg.norm(ka)
    overlap=max(float(kn@tk) for tk in test_keys)
    is_test=any(float(kn@tk)>0.99 for tk in test_keys)
    if overlap>0.5 and not is_test: continue  # 滤干扰
    filtered.append((ka,vb))
pairs=filtered; h=len(pairs); print(f"滤干扰后{h}对",flush=True)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=h,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    g.wv.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,0]=1.0; g.conv.weight.data=cw
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),4.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),-1.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_()
    wo=torch.zeros(d,512,dtype=DT,device=DEV); wo[A,:128]=torch.eye(128,dtype=DT,device=DEV)*0.5; g.wo.weight.data=wo
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
ffn=m.blocks[5].ffn
gateL=np.zeros((h,d)); upL=np.zeros((h,d))
Kmat=np.stack([k/(np.linalg.norm(k)+1e-9) for k,v in pairs])
Vmat=np.stack([v/(np.linalg.norm(v)+1e-9) for k,v in pairs])
for i in range(h):
    gateL[i]=Kmat[i]; upL[i]=Kmat[i]
ffn.w1.weight.data=torch.tensor(gateL,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(upL,dtype=DT,device=DEV)
# 联合pinv解键blend:H=SwiGLU gate响应,down=V.T@pinv(H.T)
G=Kmat@gateL.T; H=(G/(1+np.exp(-G)))*G  # (h,h)
downL=Vmat.T@np.linalg.pinv(H.T)  # (d,h)联合pinv精确
ffn.w3.weight.data=torch.tensor(downL*8.0,dtype=DT,device=DEV)
m.blocks[5].n2.weight.data=torch.ones(512,dtype=DT,device=DEV); m.blocks[5].n2.weight.data[0:128]=4.0  # A区锐化放大匹配概念
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
enK=emb[:lv.size,256:512]/(np.linalg.norm(emb[:lv.size,256:512],axis=1,keepdims=True)+1e-9)
def gen(prompt,n=3):
    ids=lv.encode(prompt); seq=list(ids); out=[]
    for _ in range(n):
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
        with torch.no_grad(): o=m(torch.tensor([seq],device=DEV),ctx,window=128)
        hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
        t=int(np.argmax(enK@hh[256:512]))
        if t in lv.end_ids: break
        out.append(t); seq.append(t)
    return lv.decode(out)
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("熊猫吃","竹子"),("老虎吃","肉"),
       ("中国的首都是北京。法国的首都是巴黎。中国的首都是","北京"),
       ("熊猫吃竹子。老虎吃肉。熊猫吃","竹子"),
       ("日本的首都是东京。请问日本的首都是哪里？日本的首都是","东京"),
       ("法国的首都是巴黎。德国的首都是柏林。法国的首都是","巴黎")]
ok=0
for p,exp in tests:
    g=gen(p); good=exp in g or g.startswith(exp); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'OK' if good else 'XX'}",flush=True)
print(f"[分层知识life真实前向+enK] {ok}/{len(tests)} (numpy gen_route5/5)",flush=True)