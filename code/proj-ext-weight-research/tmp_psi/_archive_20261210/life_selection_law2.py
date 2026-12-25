# 挑选律批量转移v2:partial RoPE匹配35B(head_dim256,rope64,base1e7)+Q/K度量→life SWA softmax
# 律=softmax(内容相似度),度量提取自35B(训练好RoPE-aware). 验证peaked非线性挑选
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import life.model.attn as attn
torch.manual_seed(0)
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
d=512; HD=256; RD=64  # 35B head_dim256, rope64
# partial RoPE匹配35B: 前64维roped(base1e7), 余192非roped(位置不变内容挑选)
def rope_partial(x,pos,base=1e7):
    half=RD//2  # 32
    freqs=base**(-torch.arange(half,device=x.device,dtype=torch.float64)/half)
    ang=pos[...,None].double()*freqs
    cos,sin=ang.cos()[:,:,None,:].to(x.dtype),ang.sin()[:,:,None,:].to(x.dtype)
    x1,x2=x[...,:half],x[...,half:RD]
    xr=torch.cat([x1*cos-x2*sin,x1*sin+x2*cos],-1)
    return torch.cat([xr,x[...,RD:]],-1)  # 余维不变
attn.rope=rope_partial
cfg=Config(vocab_size=lv.size,d=d,heads=2,dk=HD,dv=HD,ffn=512,chunk=8,window_max=128,
           card_dim=512,pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=2
def ld(n): return np.load(f"{W}/{n}.npy").astype(np.float64)
L=3
q=ld(f"blk_{L}_attn_q_weight")  # [8192,2048]
k=ld(f"blk_{L}_attn_k_weight")  # [512,2048] 2KV×256
v=ld(f"blk_{L}_attn_v_weight")
o=ld(f"blk_{L}_attn_output_weight")  # [2048,4096]
swa=m.blocks[3].mix
# life2头×256: q取head0,1(前512行), k/v 2KV直接, o取head0,1列
swa.wq.weight.data=torch.tensor(q[:H*HD,:]@P.T,dtype=torch.float64)
swa.wk.weight.data=torch.tensor(k[:H*HD,:]@P.T,dtype=torch.float64)
swa.wv.weight.data=torch.tensor(v[:H*HD,:]@P.T,dtype=torch.float64)
swa.wo.weight.data=torch.tensor(P@o[:,:H*HD],dtype=torch.float64)
swa.sink_k.data.zero_(); swa.sink_v.data.zero_()
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wq.weight.data=torch.eye(H*HD,d,dtype=torch.float64); g.wk.weight.data=torch.eye(H*HD,d,dtype=torch.float64)
    g.wv.weight.data=torch.eye(H*HD,d,dtype=torch.float64)
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0; g.onorm.weight.data=torch.ones(HD,dtype=torch.float64)
swa7=m.blocks[7].mix
swa7.wq.weight.data.zero_(); swa7.wk.weight.data.zero_(); swa7.wv.weight.data.zero_(); swa7.wo.weight.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
cap={}; _orig=torch.nn.functional.scaled_dot_product_attention
def cap_sdpa(qq,kk,vv,attn_mask=None,**kw):
    sc=(qq@kk.transpose(-1,-2))/np.sqrt(qq.shape[-1])
    if attn_mask is not None:
        am=attn_mask[:,None] if attn_mask.dim()==3 else attn_mask
        sc=sc.masked_fill(~am,-1e9)
    w=torch.softmax(sc,-1); cap['w']=w.detach().clone(); return w@vv
torch.nn.functional.scaled_dot_product_attention=cap_sdpa
ids=lv.encode("中国的首都是北京。中国的首都是")
lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): m(torch.tensor([ids]),ctx,window=128)
torch.nn.functional.scaled_dot_product_attention=_orig
w=cap['w'][0]  # [H,T,T]
T=len(ids)
print(f"序列{[lv.decode([i]) for i in ids]}",flush=True)
for h in range(H):
    last=w[h,-1]; ent=-float((last*torch.log(last+1e-9)).sum())
    top=torch.topk(last,3)
    tops=[(int(p),round(float(wt),3)) for wt,p in zip(top.values,top.indices)]
    print(f"头{h} 末位熵{ent:.3f} top3{tops}",flush=True)
print(f"(熵<ln{T}={np.log(T):.2f}=peaked非线性挑选; =均匀)",flush=True)