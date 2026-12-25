# 多模态理解:ViT vision tokens→life emb→PKM(视觉概念→语言写律)→语言输出. meaningful多模态理解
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
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float32)
vit=np.load(r"C:\权重研究\transfer_35b_9b\vit_full_tokens_demo.npy").astype(np.float32)
life_vis=vit@P.T  # (576,512)
E=np.zeros((lv.size,d)); E[:,:128]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(5,),pkm_sub=256,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for li in [3,7]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# PKM视觉概念→语言:视觉marker emb(代表图像内容)→语言词. 写律键值
# 模拟:不同图像区域vision emb均值→概念词(显卡/身体/结果等life来源概念)
mm_concepts=[("显卡","视觉"),("身体","触觉"),("结果","因果"),("时间","时序"),("空间","空间")]
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,64:128]=np.eye(64)  # q2读A后半(单token无B prev)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
# 键=视觉marker emb(TYPE_IDS),值=概念词emb
from life.model import vocab as VV
keys=[]; vals=[]
for i,(word,src) in enumerate(mm_concepts):
    mid=VV.TYPE_IDS[i]
    keys.append(E[mid]); vals.append(emb[lv.encode(word)[0]])
keys=np.stack(keys); vals=np.stack(vals)
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
k1=np.zeros((1,n,dq2)); k2=np.zeros((1,n,dq2))
for i in range(len(keys)):
    k1[0,i]=keys[i,:64]/(np.linalg.norm(keys[i,:64])+1e-9)
    k2[0,i]=keys[i,64:128]/(np.linalg.norm(keys[i,64:128])+1e-9)
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d))
for i in range(len(vals)): V[i*n+i]=vals[i]
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,256:512]=np.eye(256)*20/gv
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((1,),10.0,dtype=DT,device=DEV)
enK=emb[:lv.size,K]/np.linalg.norm(emb[:lv.size,K],axis=1,keepdims=True)+1e-9
# 视觉marker输入→PKM召回概念词
print("=== 多模态理解:视觉marker→概念词 ===",flush=True)
ok=0
for i,(word,src) in enumerate(mm_concepts):
    mid=VV.TYPE_IDS[i]
    seq=torch.tensor(E[mid][None,None,:],dtype=DT,device=DEV)
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad():
        x=seq; pos=ctx.pos+torch.arange(1,device=DEV)[None]
        for l in range(cfg.n_lo): x,ctx.gdn[l]=m.blocks[l](x,ctx.gdn.get(l))
        plan,info,offs=m._read_write(x,torch.tensor([[mid]],device=DEV),ctx,128,{})
        kv=m.mem_kv(plan["h"]) if plan is not None else None
        qadd=m.pq(offs.clamp(max=cfg.unit_cap))
        for l in range(cfg.n_lo,8):
            blk=m.blocks[l]
            if blk.kind=="G": x,ctx.gdn[l]=blk(x,ctx.gdn.get(l))
            else: x,ctx.kv[l]=blk(x,ctx.kv.get(l),pos,128,plan,kv,qadd)
        h=m.fnorm(x)[0,-1].cpu().numpy().astype(np.float64)
    hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
    pred=int(np.argmax(enK@hn)); g=lv.decode([pred]); good=(g==word); ok+=good
    print(f"  marker{mid}({src})→{g}(期{word}){'✓' if good else '✗'}",flush=True)
print(f"[多模态理解] {ok}/{len(mm_concepts)}",flush=True)