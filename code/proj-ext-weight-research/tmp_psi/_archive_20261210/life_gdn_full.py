# 整套GDN程序编译:35B全GDN权重(q/k/v/beta/alpha/conv/out)权重导出基底投影→life GDN配套+知识软件,测自然格式
import sys, json, numpy as np, torch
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
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
qkv=np.load(f"{W}/blk_0_attn_qkv_gate_weight.npy").astype(np.float64)
q35=qkv[0:2048]; k35=qkv[2048:4096]; v35=qkv[4096:8192]
ba=np.load(f"{W}/blk_0_ssm_beta_alpha_weight.npy").astype(np.float64)
a35=np.load(f"{W}/blk_0_ssm_a.npy").astype(np.float64)
conv35=np.load(f"{W}/blk_0_ssm_conv1d_weight.npy").astype(np.float64)
out35=np.load(f"{W}/blk_0_ssm_out_weight.npy").astype(np.float64)
d=512; HD=512; A=slice(0,128)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
# 权重导出基底:GDN输入(q/k/v stack)SVD + 输出SVD
gist=np.vstack([q35,k35,v35]); _,_,Vin=np.linalg.svd(gist,full_matrices=False); Pin=Vin[:512]
gost=np.vstack([q35.T,k35.T]); _,_,Vout=np.linalg.svd(gost,full_matrices=False); Pout=Vout[:512]
_,_,Voutv=np.linalg.svd(v35.T,full_matrices=False); Poutv=Voutv[:512]  # (512,4096)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2]:
    g=m.blocks[li].mix
    g.wq.weight.data=torch.tensor(Pout@q35@Pin.T,dtype=DT,device=DEV)*0.3
    g.wk.weight.data=torch.tensor(Pout@k35@Pin.T,dtype=DT,device=DEV)*0.3
    g.wv.weight.data=torch.tensor(Poutv@v35@Pin.T,dtype=DT,device=DEV)*0.3
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]
    cw=torch.zeros(C,1,kk,dtype=DT,device=DEV)
    ck=conv35.mean(0); ck=ck/(np.abs(ck).max()+1e-9)
    for j in range(min(kk,4)): cw[:,0,j]=float(ck[j])
    g.conv.weight.data=cw
    g.wb.weight.data=torch.tensor((Pout@ba[:32].T).mean(1).reshape(1,d)*0.3,dtype=DT,device=DEV); g.wb.bias=torch.nn.Parameter(torch.zeros(H,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((H,),float(np.log(np.exp(-a35.mean()).clip(1e-3,10))),dtype=DT,device=DEV)
    g.wg.weight.data.zero_()
    g.wo.weight.data=torch.tensor(Pout@out35@Poutv.T,dtype=DT,device=DEV)*0.3
for li in [4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_(); g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV); g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_(); sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
ckj=json.load(open(r"C:\权重研究\reverse_35b\contextual_knowledge_scale.json",encoding="utf-8"))
def te(w):
    ids=lv.encode(w); return emb[ids[0]] if len(ids)==1 else None
pairs=[(te(a),te(b)) for a,b,dom in ckj if te(a) is not None and te(b) is not None]
h=len(pairs); ffn=m.blocks[5].ffn
gateL=np.zeros((h,d)); upL=np.zeros((h,d)); downL=np.zeros((d,h))
for i,(k,v) in enumerate(pairs):
    kn=k/(np.linalg.norm(k)+1e-9); gateL[i]=kn*20; upL[i]=kn*20; downL[:,i]=v/(np.linalg.norm(v)+1e-9)
ffn.w1.weight.data=torch.tensor(gateL,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(upL,dtype=DT,device=DEV); ffn.w3.weight.data=torch.tensor(downL*8.0,dtype=DT,device=DEV)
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
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("日本的首都是","东京"),("熊猫吃","竹子"),("沙子可以制成","玻璃")]
ok=0
for p,exp in tests:
    g=gen(p); good=(exp in g or g.startswith(exp)); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'✓' if good else '✗'}",flush=True)
print(f"[整套GDN程序编译+知识软件] {ok}/{len(tests)}",flush=True)