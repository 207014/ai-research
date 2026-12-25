# 非线性挑选律批量转移:35B注意Q/K度量(训练好的RoPE-aware)→life SWA→softmax挑选
# 律=softmax(QKᵀ/√d)普适,life本有;提取35B学出的度量批量写. 验证非线性挑选(非均匀)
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
d=512
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,chunk=8,window_max=128,
           card_dim=512,pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H,dk,dv=1,512,512
def ld(n): return np.load(f"{W}/{n}.npy").astype(np.float64)
# 35B层3注意Q/K/V/O→life SWA3 (P映射)
L=3
q=ld(f"blk_{L}_attn_q_weight"); k=ld(f"blk_{L}_attn_k_weight")
v=ld(f"blk_{L}_attn_v_weight"); o=ld(f"blk_{L}_attn_output_weight")
print(f"35B attn q{q.shape} k{k.shape} v{v.shape} o{o.shape}",flush=True)
swa=m.blocks[3].mix
swa.wq.weight.data=torch.tensor(q[:dk,:]@P.T,dtype=torch.float64)
swa.wk.weight.data=torch.tensor(np.tile(k[:dk,:],(H,1))[:dk,:]@P.T,dtype=torch.float64)
swa.wv.weight.data=torch.tensor(np.tile(v[:dv,:],(H,1))[:dv,:]@P.T,dtype=torch.float64)
swa.wo.weight.data=torch.tensor(P@o[:,:dv],dtype=torch.float64)
swa.sink_k.data.zero_(); swa.sink_v.data.zero_()
# 其余层零(隔离挑选律)
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wq.weight.data=torch.eye(dk,d,dtype=torch.float64); g.wk.weight.data=torch.eye(dk,d,dtype=torch.float64)
    g.wv.weight.data=torch.eye(dv,d,dtype=torch.float64)
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0; g.onorm.weight.data=torch.ones(dv,dtype=torch.float64)
swa7=m.blocks[7].mix
swa7.wq.weight.data.zero_(); swa7.wk.weight.data.zero_(); swa7.wv.weight.data.zero_(); swa7.wo.weight.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# 捕获SWA3注意权重验证非线性挑选
cap={}
_orig_sdpa=torch.nn.functional.scaled_dot_product_attention
def cap_sdpa(qq,kk,vv,attn_mask=None,**kw):
    sc=(qq@kk.transpose(-1,-2))/np.sqrt(qq.shape[-1])
    if attn_mask is not None: sc=sc.masked_fill(~attn_mask[:,None] if attn_mask.dim()==3 else ~attn_mask,-1e9)
    w=torch.softmax(sc,-1); cap['w']=w.detach().clone()
    return w@vv
torch.nn.functional.scaled_dot_product_attention=cap_sdpa
ids=lv.encode("中国的首都是北京。中国的首都是")
lib=TorchLibrary(card_dim=cfg.card_dim,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o2=m(torch.tensor([ids]),ctx,window=128)
torch.nn.functional.scaled_dot_product_attention=_orig_sdpa
w=cap['w'][0,0]  # [T,T]头0注意权重
T=len(ids)
print(f"序列{[lv.decode([i]) for i in ids]}",flush=True)
print(f"末位注意权重top5位置:",flush=True)
last=w[-1]
top=torch.topk(last,5)
for wt,pos in zip(top.values.tolist(),top.indices.tolist()):
    print(f"  pos{pos}({lv.decode([ids[pos]]) if pos<T else 'sink'}) w={wt:.3f}",flush=True)
# 非线性度:注意熵(低= peaked挑选)
ent=-float((last*torch.log(last+1e-9)).sum())
print(f"末位注意熵{ent:.3f} (低=非线性peaked挑选,高=均匀)",flush=True)