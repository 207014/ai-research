# 指代生成律(纯权重,区别归纳copy):pronoun→最近subject绑定. 新句指代消解涌现测试
# wq映pronoun→referent方向r, wk映subject→r, 匹配+RoPE近因偏置选最近主语, value=subject emb
import sys, numpy as np, torch, random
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
torch.manual_seed(0); random.seed(5)
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
d=512; HD=512; A=slice(0,128); B=slice(128,256)
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_str.npy").astype(np.float64)
E=np.zeros((lv.size,d)); E[:,A]=emb[:,:128]*2.0
cfg=Config(vocab_size=lv.size,d=d,heads=1,dk=HD,dv=HD,ffn=512,card_dim=512,chunk=8,window_max=128,
           pkm_layers=(),pkm_sub=64,pkm_heads=2,pkm_k=4,pkm_dq=128,n_sink=1)
m=LifeModel(cfg,lv.end_ids).eval().float().to(DEV)
m.emb.weight.data=torch.tensor(E,dtype=DT,device=DEV)
m.fnorm.weight.data=torch.ones(d,dtype=DT,device=DEV)
H=1
for li in [0,1,2,4,5,6]:
    g=m.blocks[li].mix; g.wo.weight.data.zero_()
    g.wb.weight.data.zero_(); g.wb.bias=torch.nn.Parameter(torch.full((H,),-10.0,dtype=DT,device=DEV))
    g.wg.weight.data.zero_(); g.A_log.data=torch.full((H,),-10.0,dtype=DT,device=DEV)
    g.conv.weight.data.zero_(); g.conv.weight.data[:,0,-1]=1.0
for blk in m.blocks:
    if hasattr(blk.ffn,'w3'): blk.ffn.w3.weight.data.zero_()
for li in [3]:
    sw=m.blocks[li].mix
    sw.wq.weight.data.zero_(); sw.wk.weight.data.zero_(); sw.wv.weight.data.zero_(); sw.wo.weight.data.zero_()
    sw.sink_k.data.zero_(); sw.sink_v.data.zero_()
# A7指代头:subject/pronoun→referent r匹配
subjects=["小明","小红","小刚","小丽","老师","医生","猫","狗"]
pronouns=["他","她","它"]
swids=[lv.encode(s)[0] for s in subjects if lv.encode(s)]
pwids=[lv.encode(p)[0] for p in pronouns if lv.encode(p)]
r=np.zeros(128); r[127]=1.0  # referent放高i维(freq≈0 RoPE旋转≈恒等,内容匹配不受位置毁)
# wk映subject emb→r: wk=r@pinv(subject_embA). wq映pronoun→r
subjE=np.stack([E[i,A] for i in swids]); pronE=np.stack([E[i,A] for i in pwids])
WK=np.zeros((HD,d)); WQ=np.zeros((HD,d)); WV=np.zeros((HD,d)); WO=np.zeros((d,HD))
# 精确:wk[A,:]=r⊗(subject均值方向pinv),使wk@subject_emb=r
wk_dir=np.linalg.pinv(subjE)@np.ones((len(swids),1))  # [128,1]
WK[A,A]=np.outer(r,wk_dir[:,0])
wq_dir=np.linalg.pinv(pronE)@np.ones((len(pwids),1))
WQ[A,A]=np.outer(r,wq_dir[:,0])
WV[A,A]=np.eye(128); WO[A,A]=np.eye(128)*10  # value=匹配位置subject emb
swa7=m.blocks[7].mix
F=50.0*np.sqrt(HD)
swa7.wq.weight.data=torch.tensor(WQ*F,dtype=DT,device=DEV); swa7.wk.weight.data=torch.tensor(WK*F,dtype=DT,device=DEV)
swa7.wv.weight.data=torch.tensor(WV,dtype=DT,device=DEV); swa7.wo.weight.data=torch.tensor(WO,dtype=DT,device=DEV)
swa7.sink_k.data.zero_(); swa7.sink_v.data.zero_()
m.blocks[7].n1.weight.data[0:256]=2.0; m.blocks[7].n1.weight.data[256:512]=0.0
enA=E[:lv.size,A]/np.linalg.norm(E[:lv.size,A],axis=1,keepdims=True)+1e-9
def predict(ids):
    lib=TorchLibrary(card_dim=512,dtype=DT,device=DEV); ctx=m.new_ctx(1,[lib],identity=[[]])
    with torch.no_grad(): o=m(torch.tensor([ids],device=DEV),ctx,window=128)
    h=o["h"][0,-1].cpu().numpy(); ha=h[A]
    return int(np.argmax(enA@(ha/(np.linalg.norm(ha)+1e-9))))
# 指代测试:[subject,说,pronoun,累] query pronoun→subject
ok=0
for t in range(30):
    s=random.choice(swids); p=random.choice(pwids)
    verb=lv.encode("说")[0] if lv.encode("说") else swids[0]
    seq=[s,verb,p]
    pred=predict(seq); good=(pred==s); ok+=good
    if t<6: print(f"  {lv.decode([s])}说{lv.decode([p])}→{lv.decode([pred])} {'✓' if good else '✗'}",flush=True)
print(f"[指代律] {ok}/30={ok/30*100:.0f}%",flush=True)