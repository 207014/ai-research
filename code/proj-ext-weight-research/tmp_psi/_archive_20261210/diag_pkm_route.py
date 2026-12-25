# 诊断PKM全量0%根因:capture标签格 vs runtime idx vs cos (权重层根因,非硬门控)
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
ck=torch.load(r"C:/权重研究/transfer_35b_9b/life_pkm_full10240.pt",weights_only=False)
cfg=ck["cfg"]; sd=ck["state_dict"]; d=512
m=LifeModel(cfg,lv.end_ids).eval().double()
pkm=m.blocks[2].ffn
pkm.w1=torch.nn.Linear(d,d,bias=True).double()
m.load_state_dict(sd)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
OV=np.load(r"C:\权重研究\transfer_35b_9b\ov_directions.npy").astype(np.float64)
prog=json.load(open(r"C:\权重研究\reverse_35b\complete_program.json",encoding='utf-8'))
READ=[]; VAL=[]
for L,exps in prog.items():
    for eid,e in exps.items():
        rids=[]
        for t in e.get('read',[]):
            if not t.startswith('[PAD'):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        if rids: READ.append(rids[:8]); VAL.append(OV[int(L),int(eid)])
VAL=np.stack(VAL); N=len(READ)
k1=pkm.k1.data.numpy()[0]; k2=pkm.k2.data.numpy()[0]
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
VALn=VAL/(np.linalg.norm(VAL,axis=1,keepdims=True)+1e-9)
V=pkm.values[0].weight.data.numpy()
import random
idxs=random.sample(range(N),30)
match=0; cossum=0; routematch=0
cap={}; _pf=pkm.forward
def capf(x):
    xf=x.reshape(-1,d)
    q=pkm.qn(pkm.wq(xf).view(-1,cfg.pkm_heads,2,cfg.pkm_dq//2))
    cap['q']=q.detach().clone(); return _pf(x)
for i in idxs:
    rids=READ[i]
    lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    pkm.record=[]; pkm.forward=capf
    with torch.no_grad(): o=m(torch.tensor([rids]),ctx,window=128)
    pkm.forward=_pf
    rt_idx=int(pkm.record[-1][0,-1,0])  # runtime最后token head0格
    cq=cap['q'][-1].numpy()  # [H,2,dq2]
    q1=cq[0,0]; q2=cq[0,1]
    q1n=q1/(np.linalg.norm(q1)+1e-9); q2n=q2/(np.linalg.norm(q2)+1e-9)
    lab1=int(np.argmax(k1@q1n)); lab2=int(np.argmax(k2@q2n))
    lab_grid=lab1*cfg.pkm_sub+lab2
    routematch+=(lab_grid==rt_idx)
    pkm.record=None
    h=o["h"][0,-1].numpy(); hn=h/(np.linalg.norm(h)+1e-9)
    pred=int(np.argmax(en@hn)); c=float(en[pred]@VALn[i]); cossum+=c
    vgrid=V[rt_idx]; vgn=vgrid/(np.linalg.norm(vgrid)+1e-9)
    cg=float(vgn@VALn[i]); match+=(cg>0.5)
    if len([x for x in idxs if x<=i])<=6:
        print(f"  expert{i} 标签格{lab_grid} runtime格{rt_idx} {'同' if lab_grid==rt_idx else '异'} 格值cos{cg:.3f} readout{c:.3f}",flush=True)
print(f"[诊断] 标签格==runtime格 {routematch}/30 | 格值≈真OV {match}/30 | readout cos{cossum/30:.3f}",flush=True)
# w2增益扫:放大PKM值压过输入残差x (权重层readout修复)
print("[w2增益扫]",flush=True)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
import copy
for gain in [1,5,20,50,100]:
    pkm.w2.weight.data=torch.eye(d,dtype=torch.float64)*gain/gv
    ok=0; cs=0
    for i in idxs:
        lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        with torch.no_grad(): o=m(torch.tensor([READ[i]]),ctx,window=128)
        h=o["h"][0,-1].numpy(); hn=h/(np.linalg.norm(h)+1e-9)
        c_direct=float(hn@VALn[i])  # 正确度量:life残差h vs 专家OV方向
        cs+=c_direct; ok+=(c_direct>0.5)
    print(f"  gain{gain}: 残差复现OV {ok}/30 cos{cs/30:.3f}",flush=True)
