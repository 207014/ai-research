# 主线程序+软件配套life原生编译:GDN conv shift捕获主语程序+FFN写律知识软件(非背句子),测自然格式召回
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
d=512; HD=512; A=slice(0,128); K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
# GDN程序:G0G1G2 conv shift捕获主语+delta写态+wo输出主语上下文进A区
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.eye(HD,d,dtype=DT,device=DEV)
    g.wk.weight.data=torch.eye(HD,d,dtype=DT,device=DEV)
    g.wv.weight.data=torch.eye(HD,d,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,0]=1.0  # shift kk-1=3捕获3-back主语
    g.conv.weight.data=cw
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),2.0,dtype=DT,device=DEV))  # beta sigmoid~0.88写
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((H,),-3.0,dtype=DT,device=DEV)
    g.wg.weight.data.zero_(); g.wg.bias=torch.nn.Parameter(torch.full((H*HD,),3.0,dtype=DT,device=DEV)) if g.wg.bias is not None else None
    wo=torch.zeros(d,HD,dtype=DT,device=DEV); wo[A,:128]=torch.eye(128,dtype=DT,device=DEV)*0.5  # 主语上下文进A区
    g.wo.weight.data=wo
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# FFN软件:批量干净概念关联写律(contextual_knowledge 69条干净a→b,K=emb[a]V=emb[b],非rank-2混均值非背句子)
import json
ck=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge.json",encoding="utf-8"))
def te(w):
    ids=lv.encode(w)
    if not ids: return None
    if len(ids)==1: return emb[ids[0]]
    return emb[ids].mean(0)  # 多token概念方向=均值
pairs=[]
for a,b,dom in ck:
    if a in ('X','Y') or b in ('X','Y'): continue  # 滤占位噪声对(X键激发8-9淹真概念,诊断实证)
    ka=te(a); ids_b=lv.encode(b)
    if ka is None or np.linalg.norm(ka)<1e-6: continue
    if len(ids_b)==1:
        vb=emb[ids_b[0]]
        if np.linalg.norm(vb)>1e-6: pairs.append((ka,vb))
    elif len(ids_b)>=2:
        # 多token目标:首token对(a→b[0])+续接对(b[i]→b[i+1])写序列
        vb0=emb[ids_b[0]]
        if np.linalg.norm(vb0)>1e-6: pairs.append((ka,vb0))
        for i in range(len(ids_b)-1):
            kc=emb[ids_b[i]]; vc=emb[ids_b[i+1]]
            if np.linalg.norm(kc)>1e-6 and np.linalg.norm(vc)>1e-6: pairs.append((kc,vc))
h=len(pairs); ffn=m.blocks[5].ffn
gateL=np.zeros((h,d)); upL=np.zeros((h,d)); downL=np.zeros((d,h))
for i,(k,v) in enumerate(pairs):
    kn=k/(np.linalg.norm(k)+1e-9); gateL[i]=kn; upL[i]=kn; downL[:,i]=v/(np.linalg.norm(v)+1e-9)
print(f"批量干净概念关联{h}条",flush=True)
ffn.w1.weight.data=torch.tensor(gateL,dtype=DT,device=DEV)
ffn.w2.weight.data=torch.tensor(upL,dtype=DT,device=DEV)
ffn.w3.weight.data=torch.tensor(downL*8.0,dtype=DT,device=DEV)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def gen(prompt,n=4):
    ids=lv.encode(prompt)
    if not ids: return ""
    seq=list(ids); out=[]
    with torch.no_grad():
        for _ in range(n):
            lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
            o=m(torch.tensor([seq],device=DEV),ctx,window=128)
            hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
            t=int(np.argmax(en@hh))
            if t in lv.end_ids: break
            out.append(t); seq.append(t)
    return lv.decode(out)
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("熊猫吃","竹子"),
 ("中国的首都是北京。法国的首都是巴黎。中国的首都是","北京"),
 ("熊猫吃竹子。老虎吃肉。熊猫吃","竹子"),
 ("日本的首都是东京。请问日本的首都是哪里？日本的首都是","东京"),
 ("法国的首都是巴黎。德国的首都是柏林。法国的首都是","巴黎"),
 ("老虎吃肉。兔子吃草。老虎吃","肉")]
ok=0
for p,exp in tests:
    g=gen(p); good=(exp in g or g.startswith(exp)); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'OK' if good else 'XX'}",flush=True)
print(f"[GDN主语程序+FFN写律软件配套] {ok}/{len(tests)}",flush=True)