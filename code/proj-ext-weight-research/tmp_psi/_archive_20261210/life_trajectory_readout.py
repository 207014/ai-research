# 整前向readout生成:闭环轨迹FFN残差→readout en@hh,比35B output token,验生成能力
import sys, numpy as np, torch, json
sys.path.insert(0,r"D:\研究\life")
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
T=r"C:\权重研究\transfer_35b_9b"; W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
dd=np.load(f"{T}/trajectory_35b.npz"); traj=dd["traj"]
out=np.load(f"{W}/output_weight.npy").astype(np.float64)  # (248320,2048)
P=np.load(f"{T}/procrustes_P_str.npy").astype(np.float64)
# 35B output token: result_output dump
D=r"C:\权重研究\reverse_35b\activations_long"
mf=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding="utf-8")]
def get(name):
    for e in mf:
        if e["name"]==name:
            a=np.fromfile(f"{D}/{e['file']}",dtype=np.float32).astype(np.float64)
            return a.reshape(e["ne"][3],e["ne"][2],e["ne"][1],e["ne"][0])
    return None
ro=get("result_output")  # (1,1,27,248320)?
print("result_output",ro.shape if ro is not None else None,flush=True)
cfg=Config(vocab_size=lv.size,d=512,heads=1,dk=512,dv=512,ffn=27,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.fnorm.weight.data=torch.ones(512,dtype=DT,device=DEV)
E=np.zeros((lv.size,512)); E[:27]=traj[0]; m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
for li in [0,1,2,4,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
groups=np.array_split(np.arange(len(traj)),8)
ids=torch.tensor([list(range(27))],device=DEV)
# 闭环编译(同closedloop)
for j in range(8):
    cap={}
    blk=m.blocks[j]; orig=blk.forward
    def hook(x,st,pos=None,window=None,plan=None,kv=None,qadd=None):
        cap['x']=x.detach().clone(); return orig(x,st,pos,window,plan,kv,qadd)
    blk.forward=hook
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): m(ids,ctx,window=128)
    blk.forward=orig
    rin=cap['x'][0].cpu().numpy().astype(np.float64)
    target=traj[groups[j][-1]]-rin
    rin_n=rin/(np.linalg.norm(rin,axis=1,keepdims=True)+1e-9)
    ffn=m.blocks[j].ffn
    ffn.w1.weight.data=torch.tensor(rin_n,dtype=DT,device=DEV); ffn.w2.weight.data=torch.tensor(rin_n,dtype=DT,device=DEV)
    m.blocks[j].n2.weight.data=torch.ones(512,dtype=DT,device=DEV)
    G=rin@rin_n.T; H=(G/(1+np.exp(-G)))*G
    downL=target.T@np.linalg.pinv(H.T)
    ffn.w3.weight.data=torch.tensor(downL,dtype=DT,device=DEV)
    xt=torch.tensor(rin[None],dtype=DT,device=DEV)
    with torch.no_grad(): y0=ffn(m.blocks[j].n2(xt))
    scale=np.linalg.norm(target)/(np.linalg.norm(y0[0].cpu().numpy())+1e-9)
    ffn.w3.weight.data=torch.tensor(downL*scale,dtype=DT,device=DEV)
lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(ids,ctx,window=128)
hh=o["h"][0].cpu().numpy().astype(np.float64)
# readout:life残差→35B output空间→token
out_life=out@P.T  # (248320,512)
en=out_life/(np.linalg.norm(out_life,axis=1,keepdims=True)+1e-9)
pred=np.argmax(en@hh[-1])  # 最后位置预测token
print(f"life整前向readout预测token id{pred}",flush=True)
if ro is not None:
    ro35=ro.reshape(-1,ro.shape[-1])
    tok35=np.argmax(ro35[-1])
    print(f"35B output token id{tok35} life预测{pred} 匹配{pred==tok35}",flush=True)