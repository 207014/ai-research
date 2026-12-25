# OV权重方向批量整体编译:read签名去重+6层PCA路由+部分forward快速捕获+全量评估
# 多模态专家全保留. CPU float64已证法(编译数学LAPACK必需). GPU OV方向已提取(ov_directions.npy)
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import psi_life_primitives as P
torch.manual_seed(0)
ROOT=r"C:\权重研究"
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(f"{ROOT}/transfer_35b_9b/life_emb_str.npy").astype(np.float64)
prog=json.load(open(f"{ROOT}/reverse_35b/complete_program.json",encoding='utf-8'))
OVarr=np.load(f"{ROOT}/transfer_35b_9b/ov_directions.npy").astype(np.float64)  # [40,256,512]
seen=set(); READIDS=[]; VAL=[]; META=[]
for L,experts in prog.items():
    for eid,e in experts.items():
        rids=[]
        for t in e.get('read',[]):
            if not t.startswith('[PAD'):
                ids=lv.encode(t.strip())
                if ids: rids+=ids
        if not rids: continue
        sig=tuple(rids[:8])
        if sig in seen: continue
        seen.add(sig)
        READIDS.append(list(sig)); VAL.append(OVarr[int(L),int(eid)]); META.append((L,eid))
VAL=np.stack(VAL); N=len(VAL)
print(f"[配对去重] 10240专家 → {N}独立read签名→OV权重值",flush=True)
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,chunk=8,window_max=128,
           card_dim=512,k_ret=4,ret_rounds=2,cand_m=16,unit_cap=24,min_gap=3,fan=4,
           hl_base=2.0,pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H,dk,dv=cfg.heads,cfg.dk,cfg.dv
GL=[0,1,2,4,5,6]
for li in GL: P.setup_gdn(m.blocks[li].mix,d,H,dk,dv,wo_scale=0.0)
for li in [3,7]:
    swa=m.blocks[li].mix
    swa.wq.weight.data.zero_(); swa.wk.weight.data.zero_()
    swa.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
    swa.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)*(0.5 if li==3 else 0.0)
    swa.sink_k.data.zero_(); swa.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
R=[]
with torch.no_grad():
    for j,rids in enumerate(READIDS):
        lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
        ids=torch.tensor([rids]); T=ids.shape[1]
        pos=ctx.pos+torch.arange(T)[None]
        x=m.emb(ids)
        for l in range(cfg.n_lo): x,ctx.gdn[l]=m.blocks[l](x,ctx.gdn.get(l))
        plan,info,offs=m._read_write(x,ids,ctx,128,{})
        kv=m.mem_kv(plan["h"]) if plan is not None else None
        qadd=m.pq(offs.clamp(max=cfg.unit_cap))
        for l in range(cfg.n_lo,4):
            blk=m.blocks[l]
            if blk.kind=="G": x,ctx.gdn[l]=blk(x,ctx.gdn.get(l))
            else: x,ctx.kv[l]=blk(x,ctx.kv.get(l),pos,min(128,cfg.window_max),plan,kv,qadd)
        R.append(x[0,-1].numpy())
        if j%500==0: print(f"  捕获{j}/{N}",flush=True)
R=np.stack(R)
print(f"[捕获] {R.shape} rank{np.linalg.matrix_rank(R)}",flush=True)
lab=P.pca_router(R,6)
print(f"[路由] 6层{[int((lab==g).sum()) for g in range(6)]}",flush=True)
S_dict={}
for gi,li in enumerate(GL):
    idx=np.where(lab==gi)[0]
    if len(idx)==0: continue
    S,codes=P.orthogonal_recall(m,li,R[idx],VAL[idx],emb,scale=5.0)
    S_dict[li]=S.clone(); P.inject_recall(m,li,S)
print(f"[编译] {N}专家OV函数→life 6层",flush=True)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)
VALn=VAL/np.linalg.norm(VAL,axis=1,keepdims=True)
def recall(rids):
    lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([rids]),ctx,window=128)
    h=o["h"][0,-1].numpy(); h=h/(np.linalg.norm(h)+1e-9)
    return int(np.argmax(en@h))
ok=0; cs=0.0
for i in range(N):
    top=recall(READIDS[i]); c=float(en[top]@VALn[i]); cs+=c; ok+=(c>0.5)
    if i%500==0: print(f"  评估{i}/{N} 当前{ok/(i+1)*100:.1f}%",flush=True)
print(f"[全量评估] {N}专家OV复现{ok}/{N}={ok/N*100:.1f}% 平均cos{cs/N:.3f}",flush=True)
torch.save({"state_dict":m.state_dict(),"S_dict":S_dict,"cfg":cfg,"VAL":VAL,"READIDS":READIDS,"META":META},
           f"{ROOT}/transfer_35b_9b/life_wholesale_ov.pt")
print("[交付] life_wholesale_ov.pt",flush=True)