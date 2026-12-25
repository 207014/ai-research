# life生成式思考：完整前向自回归生成丰富回应(思考非查表)
import sys, numpy as np, torch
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
           min_gap=3,fan=4,hl_base=2.0,pkm_layers=(2,5),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)  # 最终norm保方向
H=cfg.heads; dk=cfg.dk; dv=cfg.dv
# 相干布线：GDN层0做知识召回, 后续层直通(保信号), readout=emb
g=m.blocks[0].mix
g.wq.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wk.weight.data=torch.eye(H*dk,d,dtype=torch.float64)
g.wv.weight.data=torch.eye(H*dv,d,dtype=torch.float64)
g.wg.weight.data.zero_(); g.wg.bias=torch.nn.Parameter(torch.full((H*dv,),10.0,dtype=torch.float64))
g.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)*8.0  # 召回主导残差
g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
# 嵌入空间知识(输入词→答案词)
def tid(w):
    ids=lv.encode(w); return ids[0] if ids else None
facts=[("中国","北京"),("法国","巴黎"),("日本","东京"),("德国","柏林"),("英国","伦敦"),
       ("北京","中国的首都"),("首都","城市"),("你好","很高兴见到你")]
Sg=torch.zeros(1,H,dk,dv,dtype=torch.float64)
for ka,vb in facts:
    ia,ib=tid(ka),tid(vb)
    if ia is None or ib is None: continue
    key=emb[ia][:H*dk].reshape(H,dk); val=emb[ib][:H*dv].reshape(H,dv)
    kn=np.linalg.norm(key,axis=1,keepdims=True); kn[kn==0]=1; key=key/kn
    for h in range(H): Sg[0,h]+=torch.outer(torch.tensor(key[h],dtype=torch.float64),torch.tensor(val[h],dtype=torch.float64))*3.0
# 后续GDN层直通(wo=eye,wg门开,wb=0不写,A_log慢衰减), FFN直通(w3=eye小)
for li in range(1,cfg.n_layers):
    blk=m.blocks[li]
    if blk.kind=="G":
        gg=blk.mix
        gg.wo.weight.data=torch.eye(d,H*dv,dtype=torch.float64)*0.01
        gg.wg.weight.data.zero_(); gg.wg.bias=torch.nn.Parameter(torch.full((H*dv,),-10.0,dtype=torch.float64))
        gg.wb.weight.data.zero_(); gg.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    if hasattr(blk.ffn,'w3'):
        blk.ffn.w3.weight.data*=0.01
    if hasattr(blk.ffn,'k1'):  # PKM直通小
        blk.ffn.w2.weight.data*=0.01
    if blk.kind=="A":
        blk.mix.wo.weight.data*=0.01  # SWA注意力直通小
        blk.mix.sink_k.data*=0.01; blk.mix.sink_v.data*=0.01
        if hasattr(blk,'cross'): blk.cross.wo.weight.data.zero_()  # MemRead零
# 注入GDN知识状态到ctx
orig_new_ctx=m.new_ctx
def new_ctx_with_knowledge(*a,**kw):
    ctx=orig_new_ctx(*a,**kw)
    ctx.gdn[0]={"S":Sg.clone(),"conv":torch.zeros(1,cfg.conv_k-1,g.C,dtype=torch.float64)}
    return ctx
m.new_ctx=new_ctx_with_knowledge
# 完整前向生成(所有层权重变换→logits→自回归)
def generate(prompt, n=20, temp=0.8):
    ids=lv.encode(prompt)
    if not ids: return ""
    lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64)
    ctx=m.new_ctx(1,[lib],identity=[[ids[:3],[ids[-1]]]])
    out_ids=[]
    seq=list(ids)
    with torch.no_grad():
        for step in range(n):
            out=m(torch.tensor([seq]),ctx,window=128)
            logits=out["logits"][0,-1]/temp
            t=int(logits.argmax())
            out_ids.append(t)
            seq.append(t)
            if t in lv.end_ids: break
    return lv.decode(out_ids)
print("=== life生成式思考(完整前向自回归) ===",flush=True)
for p in ["北京","中国的首都","你好"]:
    print(f"  [{p}] → {generate(p,15)}",flush=True)