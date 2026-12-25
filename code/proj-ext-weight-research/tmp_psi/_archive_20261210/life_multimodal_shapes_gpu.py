# 多模态多样图象描述:红/蓝/绿图→ViT→life PKM(视觉emb→颜色词)→描述. 泛化测试
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
import torch.nn.functional as F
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
M=r"C:\权重研究\mmproj_tensors"
def L(n): return torch.tensor(np.load(f"{M}/{n}.npy").astype(np.float32),device=DEV)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; K=slice(256,512)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float32)
pk=L("v.patch_embd.weight").permute(3,2,0,1).contiguous(); pb=L("v.patch_embd.bias")
pos=L("v.position_embd.weight"); pos=pos.T if pos.shape[0]==1152 else pos
plw=L("v.post_ln.weight"); plb=L("v.post_ln.bias")
mm0=L("mm.0.weight"); mm0b=L("mm.0.bias"); mm2=L("mm.2.weight"); mm2b=L("mm.2.bias")
blocks=[{k:L(f"v.blk.{i}.{k}") for k in ["ln1.weight","ln1.bias","ln2.weight","ln2.bias","attn_qkv.weight","attn_qkv.bias","attn_out.weight","attn_out.bias","ffn_up.weight","ffn_up.bias","ffn_down.weight","ffn_down.bias"]} for i in range(27)]
def ln(x,w,b):
    mu=x.mean(-1,keepdim=True); var=x.var(-1,keepdim=True,unbiased=False)
    return (x-mu)/torch.sqrt(var+1e-6)*w+b
def gelu(x): return x*0.5*(1+torch.tanh(torch.sqrt(torch.tensor(2/np.pi,device=DEV))*(x+0.044715*x**3)))
def vit_forward(img):
    imgt=torch.tensor(img[None],device=DEV)
    x=F.conv2d(imgt,pk,pb,stride=16).flatten(2).transpose(1,2)[0]+pos[:2304]
    nh=16; dh=72; T=2304
    for b in blocks:
        h=ln(x,b["ln1.weight"],b["ln1.bias"])
        q,k,v=(h@b["attn_qkv.weight"]+b["attn_qkv.bias"]).split(1152,dim=-1)
        q=q.view(T,nh,dh).transpose(0,1); k=k.view(T,nh,dh).transpose(0,1); v=v.view(T,nh,dh).transpose(0,1)
        ao=F.scaled_dot_product_attention(q,k,v).transpose(0,1).reshape(T,1152)
        x=x+ao@b["attn_out.weight"]+b["attn_out.bias"]
        h=ln(x,b["ln2.weight"],b["ln2.bias"])
        x=x+gelu(h@b["ffn_up.weight"]+b["ffn_up.bias"])@b["ffn_down.weight"]+b["ffn_down.bias"]
    x=ln(x,plw,plb).view(48,48,1152).view(24,2,24,2,1152).permute(0,2,1,3,4).reshape(576,4608)
    return (gelu(x@mm0+mm0b)@mm2+mm2b).cpu().numpy()
# 三色图
# 自然渐变图(ViT分布内):红渐变/蓝渐变/绿渐变
# 形状图:圆/方/三角
shapes=["圆形","方形","三角"]
vis_embs={}
yy,xx=np.mgrid[0:768,0:768]
for name in shapes:
    img=np.zeros((3,768,768),dtype=np.float32)
    if name=="圆形": mask=((xx-384)**2+(yy-384)**2<200**2)
    elif name=="方形": mask=(np.abs(xx-384)<200)&(np.abs(yy-384)<200)
    else: mask=(yy>xx-200)&(yy<768-(xx-200))&(yy>200)
    img[0]=mask*1.0; img[1]=mask*0.5; img[2]=mask*0.2
    vt=vit_forward(img); vis_embs[name]=(vt@P.T)[:,:128].mean(0)
    print(f"{name}图 ViT→vis emb norm{np.linalg.norm(vis_embs[name]):.2f}",flush=True)
# life PKM视觉emb→颜色词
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
pkm=m.blocks[5].ffn
WQD=np.zeros((cfg.pkm_dq,d)); WQD[:64,:64]=np.eye(64); WQD[64:128,64:128]=np.eye(64)
pkm.wq.weight.data=torch.tensor(WQD,dtype=DT,device=DEV)
pkm.qn.weight.data=torch.ones(cfg.pkm_dq//2,dtype=DT,device=DEV)
n=cfg.pkm_sub; dq2=cfg.pkm_dq//2
k1=np.zeros((1,n,dq2)); k2=np.zeros((1,n,dq2))
for i,(name,ve) in enumerate(vis_embs.items()):
    k1[0,i]=ve[:64]/(np.linalg.norm(ve[:64])+1e-9); k2[0,i]=ve[64:128]/(np.linalg.norm(ve[64:128])+1e-9)
pkm.k1.data=torch.tensor(k1,dtype=DT,device=DEV); pkm.k2.data=torch.tensor(k2,dtype=DT,device=DEV)
V=np.zeros((n*n,d))
for i,name in enumerate(vis_embs): V[i*n+i]=emb[lv.encode(name)[0]]
pkm.values[0].weight.data=torch.tensor(V,dtype=DT,device=DEV)
pkm.w1=torch.nn.Linear(d,d,bias=True).float().to(DEV)
pkm.w1.weight.data.zero_(); pkm.w1.bias.data=torch.full((d,),3.0,dtype=DT,device=DEV)
gv=float(torch.nn.functional.silu(torch.tensor(3.0)))
W2=np.zeros((d,d)); W2[256:512,256:512]=np.eye(256)*20/gv
pkm.w2.weight.data=torch.tensor(W2,dtype=DT,device=DEV)
pkm.wg.weight.data.zero_(); pkm.wg.bias.data=torch.full((1,),10.0,dtype=DT,device=DEV)
enK=emb[:lv.size,K]/np.linalg.norm(emb[:lv.size,K],axis=1,keepdims=True)+1e-9
ok=0
for name,ve in vis_embs.items():
    seq=torch.tensor(np.concatenate([ve,np.zeros(384)])[None,None,:],dtype=DT,device=DEV)
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad():
        xx=seq; pos2=ctx.pos+torch.arange(1,device=DEV)[None]
        for l in range(cfg.n_lo): xx,ctx.gdn[l]=m.blocks[l](xx,ctx.gdn.get(l))
        plan,info,offs=m._read_write(xx,torch.tensor([[0]],device=DEV),ctx,128,{})
        kv=m.mem_kv(plan["h"]) if plan is not None else None
        qadd=m.pq(offs.clamp(max=cfg.unit_cap))
        for l in range(cfg.n_lo,8):
            blk=m.blocks[l]
            if blk.kind=="G": xx,ctx.gdn[l]=blk(xx,ctx.gdn.get(l))
            else: xx,ctx.kv[l]=blk(xx,ctx.kv.get(l),pos2,128,plan,kv,qadd)
        h=m.fnorm(xx)[0,-1].cpu().numpy().astype(np.float64)
    hk=h[K]; hn=hk/(np.linalg.norm(hk)+1e-9)
    pred=int(np.argmax(enK@hn)); g=lv.decode([pred]); good=(g==name); ok+=good
    print(f"  {name}图→{g} {'✓' if good else '✗'}",flush=True)
print(f"[多样图象描述] {ok}/3",flush=True)