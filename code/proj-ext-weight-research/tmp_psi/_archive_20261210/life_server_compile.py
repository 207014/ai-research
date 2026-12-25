# 整套批量函数编译:35B server批量prompt→输出(权重前向),life前向h K+输出emb V→写律hierarchical编译whole函数→life复刻
import sys, json, numpy as np, torch, urllib.request, re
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
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; A=slice(0,128)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
surf2emb={t:emb[i] for i,t in enumerate(lv.tokens)}
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for li,blk in enumerate(m.blocks):
    if li in [3,7]:
        sw=blk.mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_(); sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
        if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
        continue
    blk.mix.wo.weight.data.zero_(); blk.mix.wb.weight.data.zero_(); blk.mix.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    blk.mix.wg.weight.data.zero_(); blk.mix.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV); blk.mix.conv.weight.data.zero_(); blk.mix.conv.weight.data[:,0,-1]=1.0
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
def server(prompt,n=8):
    data=json.dumps({"prompt":prompt,"n_predict":n,"temperature":0.0,"cache_prompt":True}).encode()
    req=urllib.request.Request("http://127.0.0.1:8099/completion",data=data,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=60) as r: return json.loads(r.read()).get("content","")
    except Exception as ex: return ""
prompts=["中国的首都是","法国的首都是","日本的首都是","德国的首都是","意大利的首都是","英国的首都是",
 "猫吃","鸟吃","牛吃","马吃","熊猫吃","狮子吃",
 "医生负责","老师负责","农民负责","工人负责",
 "木材可以制成","沙子可以制成","铁矿石可以制成","棉花可以制成",
 "因为下雨","因为天冷","先打开文件","先学习"]
Ks=[]; Vs=[]; meta=[]
for p in prompts:
    out=server(p,4).strip()
    if not out: continue
    otok=re.sub(r'[^\u4e00-\u9fffA-Za-z]','',out.split()[0]) if out.split() else ''
    if otok not in surf2emb: continue
    ids=lv.encode(p)
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
    Ks.append(hh); Vs.append(surf2emb[otok]); meta.append((p,otok))
K=np.stack(Ks); V=np.stack(Vs); N=len(K)
print(f"35B server批量{N}配对 (prompt→输出)",flush=True)
Kn=K/(np.linalg.norm(K,axis=1,keepdims=True)+1e-9); G=min(8,N)
cent=Kn[np.random.choice(N,G,replace=False)].copy()
for _ in range(30):
    lab=(Kn@cent.T).argmax(1)
    for g in range(G):
        mm=lab==g
        if mm.sum(): cent[g]=Kn[mm].mean(0)
    cent/=np.linalg.norm(cent,axis=1,keepdims=True)+1e-9
Ws=[V[lab==g].T@np.linalg.pinv(K[lab==g].T) for g in range(G)]
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def gen(prompt,n=3):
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
ok=0
for p,exp in meta[:12]:
    g=gen(p); good=(exp in g or g.startswith(exp)); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'✓' if good else '✗'}",flush=True)
print(f"[整套server批量函数编译] {ok}/{min(12,len(meta))}",flush=True)