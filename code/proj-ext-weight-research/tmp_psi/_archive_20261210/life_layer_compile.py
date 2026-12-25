# 整套whole-forward批量编译:35B dump残差对(K层入,V层增量)→写律编life8层→life前向复刻35B输出
import sys, numpy as np, torch, glob, re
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
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
ADIR=r"C:\权重研究\reverse_35b\activations"
Pstr=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
d=512; A=slice(0,128)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
# 载35B各层残差l_last_L (4prompt×4流×2048)
bylayer={}
for f in glob.glob(ADIR+"/*_l_last_*.f32"):
    m=re.search(r"_l_last_(\d+)\.f32",f)
    if not m or "__reshaped" in f: continue
    L=int(m.group(1)); a=np.fromfile(f,dtype=np.float32)
    if a.size%2048==0: bylayer.setdefault(L,[]).append(a.reshape(-1,2048).astype(np.float64))
layers=sorted(bylayer)
mapL=[0,5,10,15,20,25,30,35,39]
# 残差对投影life512: K=P@l_last_map[i], V=P@(l_last_map[i+1]-l_last_map[i])增量
Ks=[]; Vs=[]
for i in range(8):
    L0,L1=mapL[i],mapL[i+1]
    if L0 not in bylayer or L1 not in bylayer: continue
    X0=np.vstack(bylayer[L0]); X1=np.vstack(bylayer[L1])
    n=min(len(X0),len(X1)); X0=X0[:n]; X1=X1[:n]
    K=Pstr@X0.T; V=Pstr@(X1-X0).T  # (512,n)
    Ks.append(K.T); Vs.append(V.T)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=1,pkm_k=1,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV); m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
for li,blk in enumerate(m.blocks):
    if li in [3,7]:
        if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
        continue
    blk.mix.wo.weight.data.zero_(); blk.mix.wb.weight.data.zero_(); blk.mix.wb.bias=torch.nn.Parameter(torch.full((1,),-10.0,dtype=DT,device=DEV))
    blk.mix.wg.weight.data.zero_(); blk.mix.A_log.data=torch.full((1,),-10.0,dtype=DT,device=DEV); blk.mix.conv.weight.data.zero_(); blk.mix.conv.weight.data[:,0,-1]=1.0
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
for li in [3,7]:
    sw=m.blocks[li].mix; sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_(); sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# 写律编life8层FFN w3=增量映射W (h+=W@h via ffn)
for i in range(min(8,len(Ks))):
    K=Ks[i]; V=Vs[i]
    W=V.T@np.linalg.pinv(K.T)  # (512,512) W@K=V增量
    ffn=m.blocks[i].ffn
    if hasattr(ffn,'w3'):
        ffn.w1.weight.data=torch.eye(d,dtype=DT,device=DEV); ffn.w2.weight.data=torch.eye(d,dtype=DT,device=DEV)
        ffn.w3.weight.data=torch.tensor(W,dtype=DT,device=DEV)
print(f"whole-forward编译{len(Ks)}层 写律增量映射",flush=True)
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
tests=[("中国的首都是","北京"),("法国的首都是","巴黎"),("猫吃","鱼")]
ok=0
for p,exp in tests:
    g=gen(p); good=(exp in g or g.startswith(exp)); ok+=good
    print(f"[{p}]→'{g}'(期{exp}){'✓' if good else '✗'}",flush=True)
print(f"[whole-forward层编译] {ok}/{len(tests)}",flush=True)