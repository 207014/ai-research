# B验整前向行为:忠实转移35B知识专家235(中国/国家)进life FFN,残差对齐自然基Pin,测life整前向知识涌现
import sys, numpy as np, torch, json
sys.path.insert(0,r"D:\研究\life"); sys.path.insert(0,r"C:\aimodels\llama.cpp\gguf-py")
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
_orig_rope=AT.rope; AT.rope=lambda x,pos,base=1e7:_orig_rope(x,pos,base=1e7)
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
OW=np.load(f"{W}/output_weight.npy").astype(np.float64)  # (248320,2048)
gate=np.load(f"{W}/blk_39_ffn_gate_exps_weight.npy").astype(np.float64)
up=np.load(f"{W}/blk_39_ffn_up_exps_weight.npy").astype(np.float64)
down=np.load(f"{W}/blk_39_ffn_down_exps_weight.npy").astype(np.float64)
d=512
# 专家235自然基
E_ID=235
gu=np.vstack([gate[E_ID],up[E_ID]]); _,_,Vgu=np.linalg.svd(gu,full_matrices=False); Pin=Vgu[:512]
Ud,_,_=np.linalg.svd(down[E_ID],full_matrices=False); Pout=Ud[:,:512].T
# life emb对齐:用surface map匹配35B token→OW行→Pin投影
m=np.load(r"C:\权重研究\transfer_35b_9b\surface_life_map.npz",allow_pickle=True)
surfaces=list(m['surfaces']); semb=m['emb'].astype(np.float64)  # P_str空间512
# life vocab每个token的surface→P_str emb→反推35B emb近似:用emb_str(P_str)再Pin@P_str伪逆对齐
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
# life emb = emb_str @ (Pin@Pstr.T的伪逆) 近似对齐到Pin空间
T=Pin@Pstr.T  # (512,512) P_str→Pin
Tinv=np.linalg.pinv(T)
E=np.zeros((lv.size,d)); E[:]=emb@Tinv  # life emb对齐Pin空间
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
mm=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
mm.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); mm.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=mm.blocks[li].mix
    g.wq.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wk.weight.data=torch.eye(512,d,dtype=DT,device=DEV); g.wv.weight.data=torch.eye(512,d,dtype=DT,device=DEV)
    C=g.conv.weight.shape[0]; kk=g.conv.weight.shape[2]; cw=torch.zeros(C,1,kk,dtype=DT,device=DEV); cw[:,0,0]=1.0; g.conv.weight.data=cw
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((1,),4.0,dtype=DT,device=DEV))
    g.wa.weight.data.zero_(); g.A_log.data=torch.full((1,),-1.0,dtype=DT,device=DEV); g.wg.weight.data.zero_()
    wo=torch.zeros(d,512,dtype=DT,device=DEV); wo[:128,:128]=torch.eye(128,dtype=DT,device=DEV)*0.024; g.wo.weight.data=wo
for blk in mm.blocks:
    if hasattr(blk.ffn,'w3') and blk.ffn.__class__.__name__=='FFN': blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=mm.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_(); sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# 专家235写block5 FFN(自然基转移)
ffn=mm.blocks[5].ffn
ffn.w1.weight.data=torch.tensor(gate[E_ID]@Pin.T,dtype=DT,device=DEV)
ffn.w2.weight.data=torch.tensor(up[E_ID]@Pin.T,dtype=DT,device=DEV)
ffn.w3.weight.data=torch.tensor(Pout@down[E_ID],dtype=DT,device=DEV)
mm.blocks[5].n2.weight.data=torch.ones(512,dtype=DT,device=DEV)
en=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)+1e-9
def gen(prompt,n=4):
    ids=lv.encode(prompt); seq=list(ids); out=[]
    for _ in range(n):
        lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=mm.new_ctx(1,[lib],identity=[[]])
        with torch.no_grad(): o=mm(torch.tensor([seq],device=DEV),ctx,window=128)
        hh=o["h"][0,-1].cpu().numpy().astype(np.float64)
        t=int(np.argmax(en@hh))
        if t in lv.end_ids: break
        out.append(t); seq.append(t)
    return lv.decode(out)
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("熊猫吃","竹子"),("中国","北京")]
for p,exp in tests:
    g=gen(p); print(f"[{p}]→'{g}'(期{exp}){'OK' if exp in g or g.startswith(exp) else 'XX'}",flush=True)
print("[B验:转移专家235 life整前向知识涌现]",flush=True)