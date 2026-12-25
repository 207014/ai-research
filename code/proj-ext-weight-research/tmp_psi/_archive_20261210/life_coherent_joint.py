# 相干组合joint P:35B GDN0-2→life G0-2(产出层3残差)+L3 attn→SWA3(挑选律)
# 验证挑选peaked+生成. 跨架构相干组合concrete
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
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_joint.npy").astype(np.float64)
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_joint.npy").astype(np.float64)
def rope_partial(x,pos,base=1e7):
    half=32; freqs=base**(-torch.arange(half,device=x.device,dtype=torch.float64)/half)
    ang=pos[...,None].double()*freqs
    cos,sin=ang.cos()[:,:,None,:].to(x.dtype),ang.sin()[:,:,None,:].to(x.dtype)
    x1,x2=x[...,:half],x[...,half:64]
    return torch.cat([torch.cat([x1*cos-x2*sin,x1*sin+x2*cos],-1),x[...,64:]],-1)
attn.rope=rope_partial
d=512; HD=256
cfg=Config(vocab_size=lv.size,d=d,heads=2,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=2
def ld(n): return np.load(f"{W}/{n}.npy").astype(np.float64)
# 35B GDN0-2→life G0-2 (joint P)
for li in [0,1,2]:
    g=m.blocks[li].mix
    qkv=ld(f"blk_{li}_attn_qkv_gate_weight")  # [12288,2048]
    g.wq.weight.data=torch.tensor(qkv[:H*HD,:]@P.T,dtype=torch.float64)
    g.wk.weight.data=torch.tensor(qkv[4096:4096+H*HD,:]@P.T,dtype=torch.float64)
    g.wv.weight.data=torch.tensor(qkv[8192:8192+H*HD,:]@P.T,dtype=torch.float64)
    so=ld(f"blk_{li}_ssm_out_weight")
    g.wo.weight.data=torch.tensor(P@so[:,:H*HD],dtype=torch.float64)
    g.wg.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),0.0,dtype=torch.float64))
    g.A_log.data=torch.full((H,),-2.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
    g.onorm.weight.data=torch.ones(HD,dtype=torch.float64)
# 35B L3 attn→life SWA3 (joint P, 挑选律)
swa=m.blocks[3].mix
swa.wq.weight.data=torch.tensor(ld("blk_3_attn_q_weight")[:H*HD,:]@P.T,dtype=torch.float64)
swa.wk.weight.data=torch.tensor(ld("blk_3_attn_k_weight")[:H*HD,:]@P.T,dtype=torch.float64)
swa.wv.weight.data=torch.tensor(ld("blk_3_attn_v_weight")[:H*HD,:]@P.T,dtype=torch.float64)
swa.wo.weight.data=torch.tensor(P@ld("blk_3_attn_output_weight")[:,:H*HD],dtype=torch.float64)
swa.sink_k.data.zero_(); swa.sink_v.data.zero_()
for li in [4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
swa7=m.blocks[7].mix
swa7.wq.weight.data.zero_(); swa7.wk.weight.data.zero_(); swa7.wv.weight.data.zero_(); swa7.wo.weight.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
cap={}; _o=torch.nn.functional.scaled_dot_product_attention
def cs(qq,kk,vv,attn_mask=None,**kw):
    sc=(qq@kk.transpose(-1,-2))/np.sqrt(qq.shape[-1])
    if attn_mask is not None: sc=sc.masked_fill(~(attn_mask[:,None] if attn_mask.dim()==3 else attn_mask),-1e9)
    w=torch.softmax(sc,-1); cap['w']=w.detach().clone(); return w@vv
torch.nn.functional.scaled_dot_product_attention=cs
ids=lv.encode("中国的首都是北京。中国的首都是")
lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
torch.nn.functional.scaled_dot_product_attention=_o
w=cap['w'][0]; T=len(ids)
print("序列",[lv.decode([i]) for i in ids],flush=True)
for h in range(H):
    last=w[h,-1]; ent=-float((last*torch.log(last+1e-9)).sum())
    top=torch.topk(last,3); tops=[(int(p),round(float(wt),3)) for wt,p in zip(top.values,top.indices)]
    print(f"头{h} 熵{ent:.3f} top3{tops}",flush=True)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)
lg=o["logits"][0,-1].numpy(); top=int(np.argmax(lg))
print(f"生成top1={lv.decode([top])} (熵<ln{T+1}={np.log(T+1):.2f}=peaked挑选律生效)",flush=True)