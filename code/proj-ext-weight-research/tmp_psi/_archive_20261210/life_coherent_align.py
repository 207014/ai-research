# 跨架构相干:写律对齐life残差≈P@35B加工残差 (35B l_last增量→life层输出目标)
import sys, json, numpy as np, torch
sys.path.insert(0, r"D:\研究\life"); sys.path.insert(0, r"C:\权重研究\tools")
from life.model.vocab import BPEVocab
from life.model.config import Config
from life.model.lib import TorchLibrary
from life.model.model import LifeModel
import psi_life_primitives as P
torch.manual_seed(0)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
Pm=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)
D=r"C:\权重研究\reverse_35b\activations"
rows=[json.loads(l) for l in open(f"{D}/manifest.jsonl",encoding='utf-8') if l.strip()]
def ri(i):
    r=rows[i]; ne=r['ne']; return np.fromfile(f"{D}/{r['file']}",dtype=np.float32).reshape(ne[3],ne[2],ne[1],ne[0])
def fa(n): return [i for i,r in enumerate(rows) if r['name']==n]
# 35B l_last均值4流→[T,2048]
def layer_res(L):
    idx=fa(f"l_last-{L}")
    if not idx: return None
    a=ri(idx[0])[0]  # [T,4,2048]
    return a.mean(1).astype(np.float64)  # [T,2048]
emb35=layer_res(0)  # l_last-0作base
T=emb35.shape[0]
print(f"35B激活 T={T}",flush=True)
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=512,dv=512,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128)
m=LifeModel(cfg,lv.end_ids).eval().double()
m.emb.weight.data=torch.tensor(emb[:lv.size],dtype=torch.float64)
m.fnorm.weight.data=torch.ones(d,dtype=torch.float64)
H=1
for li in range(8):
    if m.blocks[li].kind!="G": continue
    g=m.blocks[li].mix
    g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=torch.float64))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
# life残差捕获(逐层输入)+35B增量目标→write law对齐
# 35B层L35=li*5增量=l_last[L35]-l_last[L35-5]
prompt="中国的首都是北京"
ids=lv.encode(prompt)
# 捕获life逐层输入残差
caps={}
for li in range(8):
    if m.blocks[li].kind!="G": continue
    g=m.blocks[li].mix; _o=g.forward
    def mkc(li,_o):
        def cf(x,st=None,impl="auto"): caps[li]=x.detach().clone(); return _o(x,st,impl)
        return cf
    g.forward=mkc(li,_o)
lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): m(torch.tensor([ids]),ctx,window=128)
# 对齐:life层li输出目标=Pm@35B增量. 用GDN wo write law(key=life输入残差,value=目标)
# token对齐:life T_life vs 35B T. 用末位对齐
Tl=len(ids)
for li in range(8):
    if m.blocks[li].kind!="G": continue
    L35=li*5
    r_cur=layer_res(L35); r_prev=layer_res(L35-5) if L35>=5 else None
    if r_cur is None: continue
    inc35=r_cur-r_prev if r_prev is not None else r_cur  # 增量
    # joint write law多位置: K=life输入残差[Tl,512], V=P@35B增量[T35,512], token对齐truncate
    Kcap=caps[li][0].numpy()  # [Tl,512]
    Vt=inc35@Pm.T  # [T35,512]
    Tm=min(len(Kcap),len(Vt))
    Kj=Kcap[:Tm]; Vj=Vt[:Tm]
    g=m.blocks[li].mix
    if hasattr(g,'wo') and g.wo.weight.shape==(d,512):
        Wj=Vj.T@np.linalg.pinv(Kj.T)  # [512,512] joint
        g.wo.weight.data=torch.tensor(Wj,dtype=torch.float64)
print("write law对齐life残差→P@35B增量",flush=True)
# 验证对齐:life末位残差 vs Pm@35B末位残差
for li in range(8):
    if m.blocks[li].kind!="G": continue
    g=m.blocks[li].mix; _o=g.forward
    def mkc2(li,_o):
        def cf(x,st=None,impl="auto"): caps[li]=x.detach().clone(); return _o(x,st,impl)
        return cf
    g.forward=mkc2(li,_o)
lib=TorchLibrary(card_dim=512,dtype=torch.float64); ctx=m.new_ctx(1,[lib],identity=[[]])
with torch.no_grad(): o=m(torch.tensor([ids]),ctx,window=128)
h_life=o["h"][0,-1].numpy()
r35=layer_res(35)
h_target=r35[-1]@Pm.T
cos=float(h_life@h_target/(np.linalg.norm(h_life)*np.linalg.norm(h_target)+1e-9))
print(f"life末位残差 vs P@35B残差 cos={cos:.3f} (1=完全相干)",flush=True)